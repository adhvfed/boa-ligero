//! Classical backtracking execution engine

use crate::api::Match;
use crate::bytesearch;
use crate::cursor;
use crate::cursor::{Backward, Direction, Forward};
use crate::exec;
use crate::indexing;
use crate::indexing::{AsciiInput, ElementType, InputIndexer, Utf8Input};
use crate::insn::StartPredicate;
use crate::insn::{CompiledRegex, Insn, LoopFields};
#[cfg(feature = "utf16")]
use crate::insn::{PlainLiteral, StartAnchor, StartChar};
use crate::matchers;
use crate::matchers::CharProperties;
#[cfg(feature = "utf16")]
use crate::position::IndexPosition;
use crate::position::PositionType;
use crate::scm;
use crate::scm::SingleCharMatcher;
use crate::steps::{NoCount, StepCounter};
use crate::types::{CaptureGroupID, GroupData, IP, LoopData, LoopID, MAX_CAPTURE_GROUPS};
use crate::util::DebugCheckIndex;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use core::ops::Range;

#[derive(Copy, Clone, Debug)]
enum BacktrackInsn<Position: PositionType> {
    /// Restore the IP and position.
    SetPosition { ip: IP, pos: Position },

    SetLoopData {
        id: LoopID,
        data: LoopData<Position>,
    },

    SetCaptureGroup {
        id: CaptureGroupID,
        data: GroupData<Position>,
    },

    EnterNonGreedyLoop {
        // The IP of the loop.
        // This is guaranteed to point to an EnterLoopInsn.
        ip: IP,
        // The input position of the loop before entering it.
        // This is used to set up backtracking that restores this position.
        orig_pos: Position,
        data: LoopData<Position>,
    },

    GreedyLoop1Char {
        continuation: IP,
        min: Position,
        max: Position,
    },

    NonGreedyLoop1Char {
        continuation: IP,
        min: Position,
        max: Position,
    },
}

type TakeBacktrackBuffer<Position> = Option<fn() -> Vec<BacktrackInsn<Position>>>;

#[derive(Debug)]
struct BacktrackStack<Position: PositionType> {
    inline: [Option<BacktrackInsn<Position>>; 2],
    inline_len: u8,
    overflow: Vec<BacktrackInsn<Position>>,
}

impl<Position: PositionType> BacktrackStack<Position> {
    const fn new() -> Self {
        Self {
            inline: [None, None],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.overflow.is_empty()
    }

    #[inline(always)]
    fn push(&mut self, bt: BacktrackInsn<Position>, take_bts: &mut TakeBacktrackBuffer<Position>) {
        match self.inline_len {
            0 => {
                self.inline[0] = Some(bt);
                self.inline_len = 1;
            }
            1 => {
                self.inline[1] = Some(bt);
                self.inline_len = 2;
            }
            _ => self.push_overflow(bt, take_bts),
        }
    }

    fn push_overflow(
        &mut self,
        bt: BacktrackInsn<Position>,
        take_bts: &mut TakeBacktrackBuffer<Position>,
    ) {
        if self.overflow.capacity() == 0
            && let Some(take_bts) = take_bts.take()
        {
            self.overflow = take_bts();
        }
        self.overflow.push(bt);
    }

    #[inline(always)]
    fn last_mut(&mut self) -> Option<&mut BacktrackInsn<Position>> {
        if !self.overflow.is_empty() {
            return self.overflow.last_mut();
        }
        match self.inline_len {
            0 => None,
            1 => self.inline[0].as_mut(),
            _ => self.inline[1].as_mut(),
        }
    }

    #[inline(always)]
    fn pop(&mut self) {
        if !self.overflow.is_empty() {
            self.overflow.pop();
        } else {
            debug_assert!(self.inline_len > 0);
            self.inline_len -= 1;
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.inline_len = 0;
        if !self.overflow.is_empty() {
            self.overflow.clear();
        }
    }
}

impl<Position: PositionType> Default for BacktrackStack<Position> {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
struct MatchScratch<Position: PositionType> {
    bts: BacktrackStack<Position>,
    loops: Vec<LoopData<Position>>,
    groups: Vec<GroupData<Position>>,
}

impl<Position: PositionType> MatchScratch<Position> {
    const fn new() -> Self {
        Self {
            bts: BacktrackStack::new(),
            loops: Vec::new(),
            groups: Vec::new(),
        }
    }
}

impl<Position: PositionType> Default for MatchScratch<Position> {
    fn default() -> Self {
        Self::new()
    }
}

/// The match buffers that a thread keeps between matches on byte or UCS-2 input.
///
/// Each buffer has its own cell, so a match takes and returns only the buffers
/// it uses.
#[cfg(all(feature = "utf16", feature = "std"))]
struct UnitScratch {
    bts: core::cell::Cell<Vec<BacktrackInsn<IndexPosition<'static>>>>,
    loops: core::cell::Cell<Vec<LoopData<IndexPosition<'static>>>>,
    groups: core::cell::Cell<Vec<GroupData<IndexPosition<'static>>>>,
}

#[cfg(all(feature = "utf16", feature = "std"))]
thread_local! {
    static UNIT_SCRATCH: UnitScratch = const {
        UnitScratch {
            bts: core::cell::Cell::new(Vec::new()),
            loops: core::cell::Cell::new(Vec::new()),
            groups: core::cell::Cell::new(Vec::new()),
        }
    };
}

#[cfg(all(feature = "utf16", feature = "std"))]
fn take_unit_bts() -> Vec<BacktrackInsn<IndexPosition<'static>>> {
    UNIT_SCRATCH
        .try_with(|scratch| scratch.bts.take())
        .unwrap_or_default()
}

/// Puts `buffer`, emptied, back into `cell` unless the cell holds a larger one.
#[cfg(all(feature = "utf16", feature = "std"))]
#[inline(always)]
fn return_buffer<T>(cell: &core::cell::Cell<Vec<T>>, mut buffer: Vec<T>) {
    if buffer.capacity() == 0 {
        return;
    }
    buffer.clear();
    let kept = cell.replace(buffer);
    if kept.capacity() > 0 {
        // A match that ran while this one held its buffers returned them first.
        let buffer = cell.replace(Vec::new());
        cell.set(if kept.capacity() > buffer.capacity() {
            kept
        } else {
            buffer
        });
    }
}

#[cfg(all(feature = "utf16", feature = "std"))]
fn recycle_unit_scratch(scratch: MatchScratch<IndexPosition<'static>>) {
    // Bound the amount of storage retained after unusually large matches.
    let retained = scratch.bts.overflow.capacity()
        * size_of::<BacktrackInsn<IndexPosition<'static>>>()
        + scratch.loops.capacity() * size_of::<LoopData<IndexPosition<'static>>>()
        + scratch.groups.capacity() * size_of::<GroupData<IndexPosition<'static>>>();
    if retained <= 64 * 1024 {
        let _ = UNIT_SCRATCH.try_with(|cells| {
            return_buffer(&cells.bts, scratch.bts.overflow);
            return_buffer(&cells.loops, scratch.loops);
            return_buffer(&cells.groups, scratch.groups);
        });
    }
}

// The last checked loop instruction and its inclusive range of valid starts.
type EndAnchoredLoopCache<Position> = (IP, Option<(Position, Position)>);

enum LoopContinuation {
    Goal,
    #[cfg(feature = "utf16")]
    Char(u32),
    Other,
}

#[derive(Debug)]
pub(crate) struct MatchAttempter<'a, Input: InputIndexer, Steps: StepCounter> {
    re: &'a CompiledRegex,
    insns: &'a [Insn],
    scratch: MatchScratch<Input::Position>,
    take_bts: TakeBacktrackBuffer<Input::Position>,
    end_anchored_loop: EndAnchoredLoopCache<Input::Position>,
    /// Counts the steps of the match. See `steps`.
    steps: Steps,
}

impl<'a, Input: InputIndexer, Steps: StepCounter> MatchAttempter<'a, Input, Steps> {
    #[inline(always)]
    fn new(
        re: &'a CompiledRegex,
        entry: Input::Position,
        track_captures: bool,
        mut scratch: MatchScratch<Input::Position>,
        take_bts: TakeBacktrackBuffer<Input::Position>,
        steps: Steps,
    ) -> Self {
        let groups = if track_captures {
            re.groups as usize
        } else {
            0
        };
        #[cfg(feature = "utf16")]
        let (insns, loops): (&'a [Insn], usize) =
            if !track_captures && let Some(stripped) = re.insns_no_captures.as_deref() {
                (stripped, re.loops_no_captures as usize)
            } else {
                (&re.insns, re.loops as usize)
            };
        #[cfg(not(feature = "utf16"))]
        let (insns, loops): (&'a [Insn], usize) = (&re.insns, re.loops as usize);
        if loops != 0 {
            scratch.loops.resize(loops, LoopData::new(entry));
        }
        if groups != 0 {
            scratch.groups.resize(groups, GroupData::new());
        }
        Self {
            re,
            insns,
            scratch,
            take_bts,
            end_anchored_loop: (IP::MAX, None),
            steps,
        }
    }

    #[inline(always)]
    fn continuation_hint(insns: &[Insn], mut ip: IP) -> LoopContinuation {
        loop {
            match insns.iat(ip) {
                Insn::BeginCaptureGroup(_) | Insn::EndCaptureGroup(_) => {
                    ip += 1;
                }
                Insn::Goal => return LoopContinuation::Goal,
                #[cfg(feature = "utf16")]
                &Insn::Char(c) => return LoopContinuation::Char(c),
                #[cfg(feature = "utf16")]
                &Insn::CharPair([c, _]) => return LoopContinuation::Char(c),
                _ => return LoopContinuation::Other,
            }
        }
    }

    /// The characters between two positions.
    #[inline(always)]
    fn distance(input: &Input, from: Input::Position, to: Input::Position) -> usize {
        input.pos_to_offset(from).abs_diff(input.pos_to_offset(to))
    }

    #[inline(always)]
    fn push_backtrack(&mut self, bt: BacktrackInsn<Input::Position>) {
        self.scratch.bts.push(bt, &mut self.take_bts);
    }

    #[inline(always)]
    fn pop_backtrack(&mut self) {
        debug_assert!(!self.scratch.bts.is_empty());
        self.scratch.bts.pop();
    }

    fn prepare_to_enter_loop(
        bts: &mut BacktrackStack<Input::Position>,
        take_bts: &mut TakeBacktrackBuffer<Input::Position>,
        pos: Input::Position,
        loop_fields: &LoopFields,
        loop_data: &mut LoopData<Input::Position>,
    ) {
        bts.push(
            BacktrackInsn::SetLoopData {
                id: loop_fields.loop_id,
                data: *loop_data,
            },
            take_bts,
        );
        loop_data.iters += 1;
        loop_data.entry = pos;
    }

    fn run_loop(
        &mut self,
        loop_fields: &'a LoopFields,
        pos: Input::Position,
        ip: IP,
    ) -> Option<IP> {
        let loop_data = &mut self.scratch.loops[loop_fields.loop_id as usize];
        let iteration = loop_data.iters;

        let do_taken = iteration < loop_fields.max_iters;
        let do_not_taken = iteration >= loop_fields.min_iters;

        let loop_taken_ip = ip + 1;
        let loop_not_taken_ip = loop_fields.exit as IP;

        // If we have looped more than the minimum number of iterations, reject empty
        // matches. ES6 21.2.2.5.1 Note 4: "once the minimum number of
        // repetitions has been satisfied, any more expansions of Atom that match the
        // empty character sequence are not considered for further repetitions."
        if loop_data.entry == pos && iteration > loop_fields.min_iters {
            return None;
        }

        match (do_taken, do_not_taken) {
            (false, false) => {
                // No arms viable.
                None
            }
            (false, true) => {
                // Only skipping is viable.
                Some(loop_not_taken_ip)
            }
            (true, false) => {
                // Only entering is viable.
                Self::prepare_to_enter_loop(
                    &mut self.scratch.bts,
                    &mut self.take_bts,
                    pos,
                    loop_fields,
                    loop_data,
                );
                Some(loop_taken_ip)
            }
            (true, true) if !loop_fields.greedy => {
                // Both arms are viable; backtrack into the loop.
                let orig_pos = loop_data.entry;
                loop_data.entry = pos;
                self.scratch.bts.push(
                    BacktrackInsn::EnterNonGreedyLoop {
                        ip,
                        orig_pos,
                        data: *loop_data,
                    },
                    &mut self.take_bts,
                );
                Some(loop_not_taken_ip)
            }
            (true, true) => {
                debug_assert!(loop_fields.greedy, "Should be greedy");
                // Both arms are viable; backtrack out of the loop.
                self.scratch.bts.push(
                    BacktrackInsn::SetPosition {
                        ip: loop_not_taken_ip,
                        pos,
                    },
                    &mut self.take_bts,
                );
                Self::prepare_to_enter_loop(
                    &mut self.scratch.bts,
                    &mut self.take_bts,
                    pos,
                    loop_fields,
                    loop_data,
                );
                Some(loop_taken_ip)
            }
        }
    }

    // Drive the loop up to \p max times.
    // \return the position (min, max), or None on failure.
    #[inline(always)]
    fn run_scm_loop_impl<Dir: Direction, Scm: SingleCharMatcher<Input, Dir>>(
        input: &Input,
        mut pos: Input::Position,
        min: usize,
        max: usize,
        dir: Dir,
        matcher: Scm,
    ) -> Option<(Input::Position, Input::Position)> {
        debug_assert!(min <= max, "min should be <= max");
        // Drive the iteration min times.
        // That tells us the min position.
        for _ in 0..min {
            if !matcher.matches(input, dir, &mut pos) {
                return None;
            }
        }
        let min_pos = pos;

        // Drive it up to the max.
        for _ in 0..(max - min) {
            let saved = pos;
            if !matcher.matches(input, dir, &mut pos) {
                pos = saved;
                break;
            }
        }
        let max_pos = pos;
        Some((min_pos, max_pos))
    }

    // Compute the maximum position from a starting position, up to a limit.
    // This is used for lazy computation in non-greedy loops.
    fn compute_max_pos<Dir: Direction, Scm: SingleCharMatcher<Input, Dir>>(
        input: &Input,
        mut pos: Input::Position,
        limit: usize,
        dir: Dir,
        matcher: Scm,
    ) -> Input::Position {
        for _ in 0..limit {
            let saved = pos;
            if !matcher.matches(input, dir, &mut pos) {
                pos = saved;
                break;
            }
        }
        pos
    }

    // Helper function to extract the duplicated match blocks that handle different instruction types
    // with different matcher functions. This significantly reduces code duplication and compile times.
    #[expect(
        clippy::too_many_arguments,
        reason = "shares explicit loop bounds and cursor state"
    )]
    fn with_scm_loop_impl<Dir: Direction>(
        re: &CompiledRegex,
        insns: &[Insn],
        input: &Input,
        pos: Input::Position,
        min: usize,
        max: usize,
        dir: Dir,
        ip: IP,
    ) -> Option<(Input::Position, Input::Position)> {
        match insns.iat(ip + 1) {
            &Insn::Char(c) => {
                #[cfg(feature = "utf16")]
                if Dir::FORWARD
                    && Input::FIXED_WIDTH
                    && let Some(max_pos) = input.scan_char(pos, max, c)
                {
                    return if max_pos - pos < min {
                        None
                    } else {
                        Some((pos + min, max_pos))
                    };
                }
                let c = <<Input as InputIndexer>::Element as ElementType>::try_from(c)?;
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::Char { c })
            }
            &Insn::CharICase(c) => {
                let c = <<Input as InputIndexer>::Element as ElementType>::try_from(c)?;
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::CharICase { c })
            }
            &Insn::Bracket(idx) => {
                let bc = &re.brackets[idx];
                #[cfg(feature = "utf16")]
                if Dir::FORWARD
                    && Input::FIXED_WIDTH
                    && let Some(max_pos) = input.scan_bracket(pos, max, bc)
                {
                    return if max_pos - pos < min {
                        None
                    } else {
                        Some((pos + min, max_pos))
                    };
                }
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::Bracket { bc })
            }
            Insn::AsciiBracket(bitmap) => {
                #[cfg(feature = "utf16")]
                if Dir::FORWARD
                    && Input::FIXED_WIDTH
                    && let Some(max_pos) = input.scan_ascii_bitmap(pos, max, bitmap)
                {
                    return if max_pos - pos < min {
                        None
                    } else {
                        Some((pos + min, max_pos))
                    };
                }
                Self::run_scm_loop_impl(
                    input,
                    pos,
                    min,
                    max,
                    dir,
                    scm::MatchByteSet { bytes: bitmap },
                )
            }
            Insn::MatchAny => {
                if Dir::FORWARD && Input::FIXED_WIDTH {
                    let avail = input.right_end() - pos;
                    let matched = max.min(avail);
                    return if matched < min {
                        None
                    } else {
                        Some((pos + min, pos + matched))
                    };
                }
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::MatchAny::new())
            }
            Insn::MatchAnyExceptLineTerminator => {
                #[cfg(feature = "utf16")]
                if Dir::FORWARD
                    && Input::FIXED_WIDTH
                    && let Some(max_pos) = input.scan_non_line_terminator(pos, max)
                {
                    return if max_pos - pos < min {
                        None
                    } else {
                        Some((pos + min, max_pos))
                    };
                }
                Self::run_scm_loop_impl(
                    input,
                    pos,
                    min,
                    max,
                    dir,
                    scm::MatchAnyExceptLineTerminator::new(),
                )
            }
            Insn::CharSet(chars) => {
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::CharSet { chars })
            }
            &Insn::ByteSet2(bytes) => {
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::MatchByteArraySet(bytes))
            }
            &Insn::ByteSet3(bytes) => {
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::MatchByteArraySet(bytes))
            }
            &Insn::ByteSet4(bytes) => {
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::MatchByteArraySet(bytes))
            }
            Insn::ByteSeq1(bytes) => {
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::MatchByteSeq(bytes))
            }
            Insn::ByteSeq2(bytes) => {
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::MatchByteSeq(bytes))
            }
            Insn::ByteSeq3(bytes) => {
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::MatchByteSeq(bytes))
            }
            Insn::ByteSeq4(bytes) => {
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::MatchByteSeq(bytes))
            }
            Insn::ByteSeq5(bytes) => {
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::MatchByteSeq(bytes))
            }
            Insn::ByteSeq6(bytes) => {
                Self::run_scm_loop_impl(input, pos, min, max, dir, scm::MatchByteSeq(bytes))
            }
            _ => {
                unreachable!("Missing SCM: {:?}", insns.iat(ip + 1));
            }
        }
    }

    // Helper function for compute_max_pos to avoid duplication
    fn with_scm_compute_max<Dir: Direction>(
        re: &CompiledRegex,
        insns: &[Insn],
        input: &Input,
        pos: Input::Position,
        limit: usize,
        dir: Dir,
        ip: IP,
    ) -> Option<Input::Position> {
        let result = match insns.iat(ip + 1) {
            &Insn::Char(c) => {
                #[cfg(feature = "utf16")]
                if Dir::FORWARD
                    && Input::FIXED_WIDTH
                    && let Some(max_pos) = input.scan_char(pos, limit, c)
                {
                    return Some(max_pos);
                }
                let c = <<Input as InputIndexer>::Element as ElementType>::try_from(c)?;
                Self::compute_max_pos(input, pos, limit, dir, scm::Char { c })
            }
            &Insn::CharICase(c) => {
                let c = <<Input as InputIndexer>::Element as ElementType>::try_from(c)?;
                Self::compute_max_pos(input, pos, limit, dir, scm::CharICase { c })
            }
            &Insn::Bracket(idx) => {
                let bc = &re.brackets[idx];
                #[cfg(feature = "utf16")]
                if Dir::FORWARD
                    && Input::FIXED_WIDTH
                    && let Some(max_pos) = input.scan_bracket(pos, limit, bc)
                {
                    return Some(max_pos);
                }
                Self::compute_max_pos(input, pos, limit, dir, scm::Bracket { bc })
            }
            Insn::AsciiBracket(bitmap) => {
                #[cfg(feature = "utf16")]
                if Dir::FORWARD
                    && Input::FIXED_WIDTH
                    && let Some(max_pos) = input.scan_ascii_bitmap(pos, limit, bitmap)
                {
                    return Some(max_pos);
                }
                Self::compute_max_pos(input, pos, limit, dir, scm::MatchByteSet { bytes: bitmap })
            }
            Insn::MatchAny => {
                if Dir::FORWARD && Input::FIXED_WIDTH {
                    return Some(pos + limit.min(input.right_end() - pos));
                }
                Self::compute_max_pos(input, pos, limit, dir, scm::MatchAny::new())
            }
            Insn::MatchAnyExceptLineTerminator => {
                #[cfg(feature = "utf16")]
                if Dir::FORWARD
                    && Input::FIXED_WIDTH
                    && let Some(max_pos) = input.scan_non_line_terminator(pos, limit)
                {
                    return Some(max_pos);
                }
                Self::compute_max_pos(
                    input,
                    pos,
                    limit,
                    dir,
                    scm::MatchAnyExceptLineTerminator::new(),
                )
            }
            Insn::CharSet(chars) => {
                Self::compute_max_pos(input, pos, limit, dir, scm::CharSet { chars })
            }
            &Insn::ByteSet2(bytes) => {
                Self::compute_max_pos(input, pos, limit, dir, scm::MatchByteArraySet(bytes))
            }
            &Insn::ByteSet3(bytes) => {
                Self::compute_max_pos(input, pos, limit, dir, scm::MatchByteArraySet(bytes))
            }
            &Insn::ByteSet4(bytes) => {
                Self::compute_max_pos(input, pos, limit, dir, scm::MatchByteArraySet(bytes))
            }
            Insn::ByteSeq1(bytes) => {
                Self::compute_max_pos(input, pos, limit, dir, scm::MatchByteSeq(bytes))
            }
            Insn::ByteSeq2(bytes) => {
                Self::compute_max_pos(input, pos, limit, dir, scm::MatchByteSeq(bytes))
            }
            Insn::ByteSeq3(bytes) => {
                Self::compute_max_pos(input, pos, limit, dir, scm::MatchByteSeq(bytes))
            }
            Insn::ByteSeq4(bytes) => {
                Self::compute_max_pos(input, pos, limit, dir, scm::MatchByteSeq(bytes))
            }
            Insn::ByteSeq5(bytes) => {
                Self::compute_max_pos(input, pos, limit, dir, scm::MatchByteSeq(bytes))
            }
            Insn::ByteSeq6(bytes) => {
                Self::compute_max_pos(input, pos, limit, dir, scm::MatchByteSeq(bytes))
            }
            _ => {
                unreachable!("Missing SCM: {:?}", insns.iat(ip + 1));
            }
        };
        Some(result)
    }

    fn end_anchored_loop_matches<Dir: Direction>(
        &mut self,
        input: &Input,
        pos: Input::Position,
        min: usize,
        max: usize,
        dir: Dir,
        ip: IP,
    ) -> bool {
        let end = input.right_end();
        if Dir::FORWARD && Input::FIXED_WIDTH {
            return self
                .fixed_width_end_starts(input, ip, min, max)
                .is_some_and(|(earliest, latest)| earliest <= pos && pos <= latest);
        }
        let Some((minimum, maximum)) =
            Self::with_scm_loop_impl(self.re, self.insns, input, pos, min, max, dir, ip)
        else {
            return false;
        };
        self.steps.add(Self::distance(input, pos, maximum));
        (if Dir::FORWARD { maximum } else { minimum }) == end
    }

    fn fixed_width_end_starts(
        &mut self,
        input: &Input,
        ip: IP,
        min: usize,
        max: usize,
    ) -> Option<(Input::Position, Input::Position)> {
        // In fixed-width input, scanning the suffix backwards determines
        // the inclusive range of possible starts.
        if self.end_anchored_loop.0 != ip {
            let starts = Self::with_scm_loop_impl(
                self.re,
                self.insns,
                input,
                input.right_end(),
                min,
                max,
                Backward::new(),
                ip,
            )
            .map(|(latest, earliest)| (earliest, latest));
            self.end_anchored_loop = (ip, starts);
        }
        self.end_anchored_loop.1
    }

    // Given that ip points at a loop whose body matches exactly one character, run
    // a "single character loop". The big idea here is that we don't need to save
    // our position every iteration: we know that our loop body matches a single
    // character so we can backtrack by matching a character backwards.
    // \return the next IP, or None if the loop failed.
    #[allow(clippy::too_many_arguments)]
    fn run_scm_loop<Dir: Direction>(
        &mut self,
        input: &Input,
        dir: Dir,
        pos: &mut Input::Position,
        min: usize,
        max: usize,
        ip: IP,
        greedy: bool,
        possessive: bool,
    ) -> Option<IP> {
        let continuation = ip + 2;

        // If the loop is provably possessive (infallible continuation, or greedy
        // followed by a disjoint character), we never need backtracking and
        // non-greedy loops do not need max_pos at all.
        if possessive {
            let (min_pos, max_pos) = if greedy {
                Self::with_scm_loop_impl(self.re, self.insns, input, *pos, min, max, dir, ip)?
            } else {
                Self::with_scm_loop_impl(self.re, self.insns, input, *pos, min, min, dir, ip)?
            };
            let target = if greedy { max_pos } else { min_pos };
            self.steps.add(if Dir::FORWARD {
                target - *pos
            } else {
                *pos - target
            });
            *pos = target;
            return Some(continuation);
        }

        let hint = Self::continuation_hint(self.insns, continuation);

        // If the continuation always succeeds immediately (e.g. Goal), we never need
        // backtracking and non-greedy loops do not need max_pos at all.
        if matches!(hint, LoopContinuation::Goal) {
            let (min_pos, max_pos) = if greedy {
                Self::with_scm_loop_impl(self.re, self.insns, input, *pos, min, max, dir, ip)?
            } else {
                Self::with_scm_loop_impl(self.re, self.insns, input, *pos, min, min, dir, ip)?
            };
            let target = if greedy { max_pos } else { min_pos };
            self.steps.add(if Dir::FORWARD {
                target - *pos
            } else {
                *pos - target
            });
            *pos = target;
            return Some(continuation);
        }

        // For non-greedy loops, we can avoid computing the maximum match eagerly.
        // We'll only compute it when we need to set up backtracking.
        let (min_pos, max_pos) = if greedy {
            // For greedy loops, compute both min and max positions
            Self::with_scm_loop_impl(self.re, self.insns, input, *pos, min, max, dir, ip)?
        } else {
            // For non-greedy loops, initially only compute the minimum position
            let (min_pos, _) =
                Self::with_scm_loop_impl(self.re, self.insns, input, *pos, min, min, dir, ip)?;

            // For non-greedy loops, we only compute the max position if we need to set up backtracking
            let max_pos = if min < max {
                // We need to compute the max for backtracking purposes
                Self::with_scm_compute_max(self.re, self.insns, input, min_pos, max - min, dir, ip)?
            } else {
                min_pos
            };
            (min_pos, max_pos)
        };

        debug_assert!(
            if Dir::FORWARD {
                min_pos <= max_pos
            } else {
                min_pos >= max_pos
            },
            "min should be <= (>=) max if cursor is tracking forwards (backwards)"
        );

        // A scan is linear in its length. It counts without a check, which
        // the next backtrack does.
        self.steps.add(if Dir::FORWARD {
            max_pos - *pos
        } else {
            *pos - max_pos
        });

        #[cfg(feature = "utf16")]
        if Dir::FORWARD
            && Input::FIXED_WIDTH
            && let LoopContinuation::Char(ch) = hint
        {
            if greedy {
                if let Some(found) = input.rfind_codepoint_in(min_pos, max_pos, ch) {
                    let target = found?;
                    if min_pos != target {
                        self.push_backtrack(BacktrackInsn::GreedyLoop1Char {
                            continuation,
                            min: min_pos,
                            max: target,
                        });
                    }
                    *pos = target;
                    return Some(continuation);
                }
            } else if let Some(found) = input.find_codepoint_in(min_pos, max_pos, ch) {
                let target = found?;
                if target != max_pos {
                    self.push_backtrack(BacktrackInsn::NonGreedyLoop1Char {
                        continuation,
                        min: target,
                        max: max_pos,
                    });
                }
                *pos = target;
                return Some(continuation);
            }
        }

        if min_pos != max_pos {
            // Backtracking is possible.
            let bti = if greedy {
                BacktrackInsn::GreedyLoop1Char {
                    continuation,
                    min: min_pos,
                    max: max_pos,
                }
            } else {
                BacktrackInsn::NonGreedyLoop1Char {
                    continuation,
                    min: min_pos,
                    max: max_pos,
                }
            };
            self.push_backtrack(bti);
        }

        // Start at the max (min) if greedy (nongreedy).
        *pos = if greedy { max_pos } else { min_pos };
        Some(continuation)
    }

    // Run a lookaround instruction, which is either forwards or backwards
    // (according to Direction). The half-open range
    // start_group..end_group is the range of contained capture groups.
    // \return whether we matched and negate was false, or did not match but negate
    // is true.
    fn run_lookaround<Dir: Direction>(
        &mut self,
        input: &Input,
        ip: IP,
        pos: Input::Position,
        start_group: CaptureGroupID,
        end_group: CaptureGroupID,
        negate: bool,
    ) -> bool {
        // Copy capture groups, because if the match fails (or if we are inverted)
        // we need to restore these.
        let range = if self.scratch.groups.is_empty() {
            0..0
        } else {
            (start_group as usize)..(end_group as usize)
        };
        // TODO: consider retaining storage here?
        // Temporarily defeat backtracking.
        let saved_groups = self.scratch.groups.iat(range.clone()).to_vec();

        let saved_bts = core::mem::take(&mut self.scratch.bts);

        // Enter into the lookaround's instruction stream.
        let matched = self.try_at_pos(*input, ip, pos, Dir::new()).is_some();

        // Put back our bts.
        self.scratch.bts = saved_bts;

        // If we are a positive lookahead that successfully matched, retain the
        // capture groups (but we need to set up backtracking). Otherwise restore
        // them.
        if matched && !negate {
            for (idx, cg) in saved_groups.iter().enumerate() {
                debug_assert!(idx + (start_group as usize) < MAX_CAPTURE_GROUPS);
                self.push_backtrack(BacktrackInsn::SetCaptureGroup {
                    id: (idx as CaptureGroupID) + start_group,
                    data: *cg,
                });
            }
        } else {
            self.scratch.groups.splice(range, saved_groups);
        }
        matched != negate
    }

    /// Attempt to backtrack.
    /// \return true if we backtracked, false if we exhaust the backtrack stack.
    fn try_backtrack<Dir: Direction>(
        &mut self,
        input: &Input,
        ip: &mut IP,
        pos: &mut Input::Position,
        _dir: Dir,
    ) -> bool {
        // Every backtrack counts a step, and checks the steps that the
        // forward run before it counted.
        if !self.steps.backtrack() {
            self.scratch.bts.clear();
            return false;
        }
        while let Some(bt) = self.scratch.bts.last_mut() {
            match bt {
                BacktrackInsn::SetPosition {
                    ip: saved_ip,
                    pos: saved_pos,
                } => {
                    *ip = *saved_ip;
                    *pos = *saved_pos;
                    self.pop_backtrack();
                    return true;
                }
                BacktrackInsn::SetLoopData { id, data } => {
                    *self.scratch.loops.mat(*id as usize) = *data;
                    self.pop_backtrack();
                }
                BacktrackInsn::SetCaptureGroup { id, data } => {
                    *self.scratch.groups.mat(*id as usize) = *data;
                    self.pop_backtrack();
                }

                &mut BacktrackInsn::EnterNonGreedyLoop {
                    ip: loop_ip,
                    orig_pos,
                    data,
                } => {
                    *ip = loop_ip + 1;
                    *pos = data.entry;
                    let loop_fields = match &self.insns.iat(loop_ip) {
                        Insn::EnterLoop(loop_fields) => loop_fields,
                        _ => rs_unreachable!("EnterNonGreedyLoop must point at a loop instruction"),
                    };
                    let loop_data = self.scratch.loops.mat(loop_fields.loop_id as usize);
                    // Need to restore the position should we backtrack out of the loop (#131).
                    *bt = BacktrackInsn::SetLoopData {
                        id: loop_fields.loop_id,
                        data: LoopData {
                            entry: orig_pos,
                            ..data
                        },
                    };
                    *loop_data = data;
                    Self::prepare_to_enter_loop(
                        &mut self.scratch.bts,
                        &mut self.take_bts,
                        *pos,
                        loop_fields,
                        loop_data,
                    );
                    return true;
                }

                BacktrackInsn::GreedyLoop1Char {
                    continuation,
                    min,
                    max,
                } => {
                    // The match failed at the max location.
                    debug_assert!(
                        if Dir::FORWARD { max >= min } else { max <= min },
                        "max should be >= min (or <= if tracking backwards)"
                    );
                    // If min is equal to max, there is no more backtracking to be done;
                    // otherwise move opposite the direction of the cursor.
                    if *max == *min {
                        // We have backtracked this loop as far as possible.
                        self.scratch.bts.pop();
                        continue;
                    }
                    #[cfg(feature = "utf16")]
                    if Dir::FORWARD
                        && Input::FIXED_WIDTH
                        && let LoopContinuation::Char(ch) =
                            Self::continuation_hint(self.insns, *continuation)
                    {
                        let prev_max = input
                            .next_left_pos(*max)
                            .unwrap_or_else(|| rs_unreachable!("min != max"));
                        if let Some(found) = input.rfind_codepoint_in(*min, prev_max, ch) {
                            if let Some(target) = found {
                                self.steps.add((*max - target).saturating_sub(1));
                                *pos = target;
                                *max = target;
                                *ip = *continuation;
                                return true;
                            }
                            self.steps.add(*max - *min);
                            self.scratch.bts.pop();
                            continue;
                        }
                    }
                    let newmax = if Dir::FORWARD {
                        input.next_left_pos(*max)
                    } else {
                        input.next_right_pos(*max)
                    };
                    if let Some(newmax) = newmax {
                        *pos = newmax;
                        *max = newmax;
                    } else {
                        rs_unreachable!("Should always be able to advance since min != max")
                    }
                    *ip = *continuation;
                    return true;
                }

                BacktrackInsn::NonGreedyLoop1Char {
                    continuation,
                    min,
                    max,
                } => {
                    // The match failed at the min location.
                    debug_assert!(
                        if Dir::FORWARD { max >= min } else { max <= min },
                        "max should be >= min (or <= if tracking backwards)"
                    );
                    if *max == *min {
                        // We have backtracked this loop as far as possible.
                        self.scratch.bts.pop();
                        continue;
                    }
                    #[cfg(feature = "utf16")]
                    if Dir::FORWARD
                        && Input::FIXED_WIDTH
                        && let LoopContinuation::Char(ch) =
                            Self::continuation_hint(self.insns, *continuation)
                    {
                        let next_min = input
                            .next_right_pos(*min)
                            .unwrap_or_else(|| rs_unreachable!("min != max"));
                        if let Some(found) = input.find_codepoint_in(next_min, *max, ch) {
                            if let Some(target) = found {
                                self.steps.add((target - *min).saturating_sub(1));
                                *pos = target;
                                *min = target;
                                *ip = *continuation;
                                return true;
                            }
                            self.steps.add(*max - *min);
                            self.scratch.bts.pop();
                            continue;
                        }
                    }
                    // Move in the direction of the cursor.
                    let newmin = if Dir::FORWARD {
                        input.next_right_pos(*min)
                    } else {
                        input.next_left_pos(*min)
                    };
                    if let Some(newmin) = newmin {
                        *pos = newmin;
                        *min = newmin;
                    } else {
                        rs_unreachable!("Should always be able to advance since min != max")
                    }
                    *ip = *continuation;
                    return true;
                }
            }
        }
        false
    }

    /// Attempt to match at a given IP and position.
    fn try_at_pos<Dir: Direction>(
        &mut self,
        inp: Input,
        mut ip: IP,
        mut pos: Input::Position,
        dir: Dir,
    ) -> Option<Input::Position> {
        debug_assert!(
            self.scratch.bts.is_empty(),
            "A match attempt starts with no backtrack entries"
        );
        // TODO: we are inconsistent about passing Input by reference or value.
        let input = &inp;
        let insns = self.insns;
        // These are not really loops, they are just labels that we effectively 'goto'
        // to.
        #[allow(clippy::never_loop)]
        'nextinsn: loop {
            'backtrack: loop {
                // Helper macro to either increment ip and go to the next insn, or backtrack.
                macro_rules! next_or_bt {
                    ($e:expr) => {
                        if $e {
                            ip += 1;
                            continue 'nextinsn;
                        } else {
                            break 'backtrack;
                        }
                    };
                }

                match insns.iat(ip) {
                    &Insn::Char(c) => {
                        let m = match <<Input as InputIndexer>::Element as ElementType>::try_from(c)
                        {
                            Some(c) => scm::Char { c }.matches(input, dir, &mut pos),
                            None => false,
                        };
                        next_or_bt!(m);
                    }

                    &Insn::CharPair(pair) => {
                        if cursor::try_match_char_pair(input, dir, &mut pos, pair) {
                            ip += 2;
                            continue 'nextinsn;
                        }
                        break 'backtrack;
                    }

                    Insn::CharSet(chars) => {
                        let m = scm::CharSet { chars }.matches(input, dir, &mut pos);
                        next_or_bt!(m);
                    }

                    &Insn::ByteSet2(bytes) => {
                        next_or_bt!(scm::MatchByteArraySet(bytes).matches(input, dir, &mut pos))
                    }
                    &Insn::ByteSet3(bytes) => {
                        next_or_bt!(scm::MatchByteArraySet(bytes).matches(input, dir, &mut pos))
                    }
                    &Insn::ByteSet4(bytes) => {
                        next_or_bt!(scm::MatchByteArraySet(bytes).matches(input, dir, &mut pos))
                    }

                    Insn::ByteSeq1(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq2(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq3(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq4(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq5(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq6(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq7(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq8(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq9(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq10(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq11(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq12(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq13(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq14(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq15(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }
                    Insn::ByteSeq16(v) => {
                        next_or_bt!(cursor::try_match_lit(input, dir, &mut pos, v))
                    }

                    &Insn::CharICase(c) => {
                        let m = match <<Input as indexing::InputIndexer>::Element as indexing::ElementType>::try_from(c) {
                            Some(c) => scm::CharICase { c }.matches(input, dir, &mut pos),
                            None => false,
                        };
                        next_or_bt!(m)
                    }

                    Insn::AsciiBracket(bitmap) => next_or_bt!(
                        scm::MatchByteSet { bytes: bitmap }.matches(input, dir, &mut pos)
                    ),

                    &Insn::Bracket(idx) => {
                        next_or_bt!(
                            scm::Bracket {
                                bc: &self.re.brackets[idx]
                            }
                            .matches(input, dir, &mut pos)
                        )
                    }

                    Insn::MatchAny => {
                        next_or_bt!(scm::MatchAny::new().matches(input, dir, &mut pos))
                    }

                    Insn::MatchAnyExceptLineTerminator => {
                        next_or_bt!(
                            scm::MatchAnyExceptLineTerminator::new().matches(input, dir, &mut pos)
                        )
                    }

                    &Insn::WordBoundary { invert } => {
                        // Copy the positions since these destructively move them.
                        let prev_wordchar = input
                            .peek_left(pos)
                            .is_some_and(Input::CharProps::is_word_char);
                        let curr_wordchar = input
                            .peek_right(pos)
                            .is_some_and(Input::CharProps::is_word_char);
                        let is_boundary = prev_wordchar != curr_wordchar;
                        next_or_bt!(is_boundary != invert)
                    }

                    &Insn::WordBoundaryUnicodeICase { invert } => {
                        let prev_wordchar = input
                            .peek_left(pos)
                            .is_some_and(Input::CharProps::is_word_char_unicode_icase);
                        let curr_wordchar = input
                            .peek_right(pos)
                            .is_some_and(Input::CharProps::is_word_char_unicode_icase);
                        let is_boundary = prev_wordchar != curr_wordchar;
                        next_or_bt!(is_boundary != invert)
                    }

                    Insn::StartOfLine { multiline } => {
                        let multiline = *multiline;
                        let matches = match input.peek_left(pos) {
                            None => true,
                            Some(c) if multiline && Input::CharProps::is_line_terminator(c) => true,
                            _ => false,
                        };
                        next_or_bt!(matches)
                    }
                    Insn::EndBeforeFinalTerminator => {
                        next_or_bt!(matchers::at_end_or_final_terminator(input, pos))
                    }
                    Insn::EndOfLine { multiline } => {
                        let multiline = *multiline;
                        let matches = match input.peek_right(pos) {
                            None => true, // we're at the right of the string
                            Some(c) if multiline && Input::CharProps::is_line_terminator(c) => true,
                            _ => false,
                        };
                        next_or_bt!(matches)
                    }

                    &Insn::Jump { target } => {
                        ip = target as usize;
                        continue 'nextinsn;
                    }

                    &Insn::BeginCaptureGroup(cg_idx) => {
                        let Some(cg) = self.scratch.groups.get_mut(cg_idx as usize) else {
                            ip += 1;
                            continue 'nextinsn;
                        };
                        self.scratch.bts.push(
                            BacktrackInsn::SetCaptureGroup {
                                id: cg_idx,
                                data: *cg,
                            },
                            &mut self.take_bts,
                        );
                        if Dir::FORWARD {
                            cg.start = Some(pos);
                            debug_assert!(
                                cg.end.is_none(),
                                "Should not have already exited capture group we are entering"
                            )
                        } else {
                            cg.end = Some(pos);
                            debug_assert!(
                                cg.start.is_none(),
                                "Should not have already exited capture group we are entering"
                            )
                        }
                        next_or_bt!(true)
                    }

                    &Insn::EndCaptureGroup(cg_idx) => {
                        let Some(cg) = self.scratch.groups.get_mut(cg_idx as usize) else {
                            ip += 1;
                            continue 'nextinsn;
                        };
                        if Dir::FORWARD {
                            debug_assert!(
                                cg.start_matched(),
                                "Capture group should have been entered"
                            );
                            cg.end = Some(pos);
                        } else {
                            debug_assert!(
                                cg.end_matched(),
                                "Capture group should have been entered"
                            );
                            cg.start = Some(pos)
                        }
                        next_or_bt!(true)
                    }

                    &Insn::ResetCaptureGroup(cg_idx) => {
                        let Some(cg) = self.scratch.groups.get_mut(cg_idx as usize) else {
                            ip += 1;
                            continue 'nextinsn;
                        };
                        self.scratch.bts.push(
                            BacktrackInsn::SetCaptureGroup {
                                id: cg_idx,
                                data: *cg,
                            },
                            &mut self.take_bts,
                        );
                        cg.reset();
                        next_or_bt!(true)
                    }

                    &Insn::BackRef {
                        group: cg_idx,
                        icase,
                    } => {
                        let cg = self.scratch.groups.mat(cg_idx as usize);
                        // Backreferences to a capture group that did not match always succeed (ES5
                        // 15.10.2.9).
                        // Note we may be in the capture group we are examining, e.g. /(abc\1)/.
                        let matched;
                        if let Some(orig_range) = cg.as_range() {
                            self.steps
                                .add(Self::distance(input, orig_range.start, orig_range.end));
                            if icase {
                                matched = matchers::backref_icase(input, dir, orig_range, &mut pos);
                            } else {
                                matched = matchers::backref(input, dir, orig_range, &mut pos);
                            }
                        } else {
                            // This group has not been exited and so the match succeeds (ES6
                            // 21.2.2.9).
                            matched = true;
                        }
                        next_or_bt!(matched)
                    }
                    Insn::DuplicateNamedBackRef { groups, icase } => {
                        // At most one capture with this name participates. An
                        // unmatched group is ignored unless all are unmatched.
                        let range = groups
                            .iter()
                            .find_map(|&group| self.scratch.groups.mat(group as usize).as_range());
                        if let Some(range) = &range {
                            self.steps
                                .add(Self::distance(input, range.start, range.end));
                        }
                        let matched = range.is_none_or(|range| {
                            if *icase {
                                matchers::backref_icase(input, dir, range, &mut pos)
                            } else {
                                matchers::backref(input, dir, range, &mut pos)
                            }
                        });
                        next_or_bt!(matched)
                    }

                    &Insn::Lookahead {
                        negate,
                        start_group,
                        end_group,
                        continuation,
                    } => {
                        let matched = self.run_lookaround::<Forward>(
                            input,
                            ip + 1,
                            pos,
                            start_group,
                            end_group,
                            negate,
                        );
                        if self.steps.stopped() {
                            self.scratch.bts.clear();
                            return None;
                        }
                        if matched {
                            ip = continuation as IP;
                            continue 'nextinsn;
                        } else {
                            break 'backtrack;
                        }
                    }

                    &Insn::Lookbehind {
                        negate,
                        start_group,
                        end_group,
                        continuation,
                    } => {
                        let matched = self.run_lookaround::<Backward>(
                            input,
                            ip + 1,
                            pos,
                            start_group,
                            end_group,
                            negate,
                        );
                        if self.steps.stopped() {
                            self.scratch.bts.clear();
                            return None;
                        }
                        if matched {
                            ip = continuation as IP;
                            continue 'nextinsn;
                        } else {
                            break 'backtrack;
                        }
                    }

                    &Insn::Alt { secondary } => {
                        self.push_backtrack(BacktrackInsn::SetPosition {
                            ip: secondary as IP,
                            pos,
                        });
                        next_or_bt!(true);
                    }

                    &Insn::AltIfChar {
                        ch,
                        secondary,
                        infallible,
                    } => {
                        let saved = pos;
                        let m =
                            match <<Input as InputIndexer>::Element as ElementType>::try_from(ch) {
                                Some(c) => scm::Char { c }.matches(input, dir, &mut pos),
                                None => false,
                            };
                        if m {
                            if !infallible {
                                self.push_backtrack(BacktrackInsn::SetPosition {
                                    ip: secondary as IP,
                                    pos: saved,
                                });
                            }
                            ip += 2;
                            continue 'nextinsn;
                        }
                        pos = saved;
                        ip = secondary as IP;
                        continue 'nextinsn;
                    }

                    &Insn::AltIfCharPair {
                        pair,
                        secondary,
                        infallible,
                    } => {
                        let saved = pos;
                        if cursor::try_match_char_pair(input, dir, &mut pos, pair) {
                            if !infallible {
                                self.push_backtrack(BacktrackInsn::SetPosition {
                                    ip: secondary as IP,
                                    pos: saved,
                                });
                            }
                            ip += 3;
                            continue 'nextinsn;
                        }
                        pos = saved;
                        ip = secondary as IP;
                        continue 'nextinsn;
                    }

                    Insn::EnterLoop(fields) => {
                        // Entering a loop, not re-entering it. A loop inside another one
                        // still holds the count of its previous run, which the choices
                        // made in that run need when the match backtracks into it.
                        let data = *self.scratch.loops.mat(fields.loop_id as usize);
                        if data.iters != 0 {
                            self.scratch.bts.push(
                                BacktrackInsn::SetLoopData {
                                    id: fields.loop_id,
                                    data,
                                },
                                &mut self.take_bts,
                            );
                            self.scratch.loops.mat(fields.loop_id as usize).iters = 0;
                        }
                        match self.run_loop(fields, pos, ip) {
                            Some(next_ip) => {
                                ip = next_ip;
                                continue 'nextinsn;
                            }
                            None => {
                                break 'backtrack;
                            }
                        }
                    }

                    &Insn::LoopAgain { begin } => {
                        let act = match insns.iat(begin as IP) {
                            Insn::EnterLoop(fields) => self.run_loop(fields, pos, begin as IP),
                            _ => rs_unreachable!("EnterLoop should always refer to loop field"),
                        };
                        match act {
                            Some(next_ip) => {
                                ip = next_ip;
                                continue 'nextinsn;
                            }
                            None => break 'backtrack,
                        }
                    }

                    &Insn::Loop1CharBody {
                        min_iters,
                        max_iters,
                        greedy,
                        possessive,
                    } => {
                        if let Some(next_ip) = self.run_scm_loop(
                            input, dir, &mut pos, min_iters, max_iters, ip, greedy, possessive,
                        ) {
                            ip = next_ip;
                            continue 'nextinsn;
                        } else {
                            break 'backtrack;
                        }
                    }

                    &Insn::EndAnchoredCharLoop {
                        min_iters,
                        max_iters,
                    } => {
                        if self.end_anchored_loop_matches(input, pos, min_iters, max_iters, dir, ip)
                        {
                            pos = input.right_end();
                            ip += 3;
                            continue 'nextinsn;
                        }
                        break 'backtrack;
                    }

                    Insn::Goal => {
                        self.scratch.bts.clear();
                        return Some(pos);
                    }

                    Insn::JustFail => {
                        break 'backtrack;
                    }
                }
            }

            // This after the backtrack loop.
            // A break 'backtrack will jump here.
            if self.try_backtrack(input, &mut ip, &mut pos, dir) {
                continue 'nextinsn;
            } else {
                // We have exhausted the backtracking stack.
                debug_assert!(
                    self.scratch.bts.is_empty(),
                    "Should have exhausted backtrack stack"
                );
                return None;
            }
        }

        // This is outside the nextinsn loop.
        // It is an error to get here.
        // Every instruction should either continue 'nextinsn, or break 'backtrack.
        {
            #![allow(unreachable_code)]
            rs_unreachable!("Should not fall to end of nextinsn loop")
        }
    }
}

#[derive(Debug)]
pub struct BacktrackExecutor<'r, Input: InputIndexer, Steps: StepCounter = NoCount> {
    input: Input,
    matcher: MatchAttempter<'r, Input, Steps>,
    capture_results: bool,
    recycle: Option<fn(MatchScratch<Input::Position>)>,
}

impl<'r, Input: InputIndexer, Steps: StepCounter> BacktrackExecutor<'r, Input, Steps> {
    pub(crate) fn with_input(input: Input, re: &'r CompiledRegex, steps: Steps) -> Self {
        Self::with_scratch(input, re, true, MatchScratch::new(), None, None, steps)
    }

    #[inline(always)]
    fn with_scratch(
        input: Input,
        re: &'r CompiledRegex,
        capture_results: bool,
        scratch: MatchScratch<Input::Position>,
        take_bts: TakeBacktrackBuffer<Input::Position>,
        recycle: Option<fn(MatchScratch<Input::Position>)>,
        steps: Steps,
    ) -> Self {
        // Backreferences still need capture state for range-only consumers.
        let track_captures = capture_results || re.has_backreference;
        Self {
            input,
            matcher: MatchAttempter::new(
                re,
                input.left_end(),
                track_captures,
                scratch,
                take_bts,
                steps,
            ),
            capture_results,
            recycle,
        }
    }

    #[cfg(feature = "utf16")]
    pub(crate) fn match_at(&mut self, offset: usize) -> Option<Match> {
        let input = self.input;
        let start = input.try_move_right(input.left_end(), offset)?;
        if let Some(literal) = &self.matcher.re.plain_literal {
            let end = self.match_literal_at(start, literal)?;
            return Some(self.successful_match(start, end));
        }
        let end = self.matcher.try_at_pos(input, 0, start, Forward::new())?;
        Some(self.successful_match(start, end))
    }

    #[cfg(feature = "utf16")]
    pub(crate) fn find_first(&mut self, offset: usize) -> Option<Match> {
        use crate::exec::MatchProducer;
        let pos = self.initial_position(offset)?;
        let mut next_start = None;
        self.next_match(pos, &mut next_start)
    }

    #[cfg(feature = "utf16")]
    pub(crate) fn find_first_range(&mut self, offset: usize) -> Option<Range<usize>> {
        let pos = self.input.try_move_right(self.input.left_end(), offset)?;
        let span = self.next_span(pos, &mut None)?;
        Some(self.input.pos_to_offset(span.start)..self.input.pos_to_offset(span.end))
    }

    #[cfg(feature = "utf16")]
    pub(crate) fn match_range_at(&mut self, offset: usize) -> Option<Range<usize>> {
        let start = self.input.try_move_right(self.input.left_end(), offset)?;
        let span = self.try_match(start, &mut None)?;
        Some(self.input.pos_to_offset(span.start)..self.input.pos_to_offset(span.end))
    }

    #[cfg(feature = "utf16")]
    pub(crate) fn ranges(mut self, start: usize) -> impl Iterator<Item = Range<usize>> {
        let mut position = self.input.try_move_right(self.input.left_end(), start);
        core::iter::from_fn(move || {
            let start = position.take()?;
            let span = self.next_span(start, &mut position)?;
            // For a backreference, the next match starts with fresh captures.
            self.matcher.scratch.groups.fill(GroupData::new());
            Some(self.input.pos_to_offset(span.start)..self.input.pos_to_offset(span.end))
        })
    }
}

#[cfg(feature = "utf16")]
impl<'r, Input: InputIndexer<Position = IndexPosition<'static>>, Steps: StepCounter>
    BacktrackExecutor<'r, Input, Steps>
{
    pub(crate) fn with_unit_input(
        input: Input,
        re: &'r CompiledRegex,
        capture_results: bool,
        steps: Steps,
    ) -> Self {
        #[cfg(feature = "std")]
        if re.plain_literal.is_none() {
            let track_captures = capture_results || re.has_backreference;
            let loops = if !track_captures && re.insns_no_captures.is_some() {
                re.loops_no_captures
            } else {
                re.loops
            };
            let needs_groups = track_captures && re.groups != 0;
            let needs_upfront = loops != 0 || needs_groups;
            let mut scratch = MatchScratch::new();
            if needs_upfront {
                let _ = UNIT_SCRATCH.try_with(|cells| {
                    scratch.bts.overflow = cells.bts.take();
                    if loops != 0 {
                        scratch.loops = cells.loops.take();
                    }
                    if needs_groups {
                        scratch.groups = cells.groups.take();
                    }
                });
            }
            let take_bts: Option<fn() -> _> = if needs_upfront {
                None
            } else {
                Some(take_unit_bts)
            };
            return Self::with_scratch(
                input,
                re,
                capture_results,
                scratch,
                take_bts,
                Some(recycle_unit_scratch),
                steps,
            );
        }

        Self::with_scratch(
            input,
            re,
            capture_results,
            MatchScratch::new(),
            None,
            None,
            steps,
        )
    }
}

impl<Input: InputIndexer, Steps: StepCounter> Drop for BacktrackExecutor<'_, Input, Steps> {
    fn drop(&mut self) {
        if let Some(recycle) = self.recycle {
            let s = &self.matcher.scratch;
            if s.bts.overflow.capacity() != 0 || s.loops.capacity() != 0 || s.groups.capacity() != 0
            {
                recycle(core::mem::take(&mut self.matcher.scratch));
            }
        }
    }
}

impl<Input: InputIndexer, Steps: StepCounter> BacktrackExecutor<'_, Input, Steps> {
    #[cfg(feature = "utf16")]
    fn match_literal_at(
        &self,
        pos: Input::Position,
        literal: &PlainLiteral,
    ) -> Option<Input::Position> {
        if literal.anchored && pos != self.input.left_end() {
            return None;
        }
        self.input.match_literal(pos, &literal.codepoints)
    }

    fn successful_match(&mut self, start: Input::Position, end: Input::Position) -> Match {
        let range = self.input.pos_to_offset(start)..self.input.pos_to_offset(end);
        if !self.capture_results {
            if !self.matcher.scratch.groups.is_empty() {
                self.matcher.scratch.groups.fill(GroupData::new());
            }
            return Match {
                range,
                captures: Vec::new(),
                group_names: Box::new([]),
            };
        }

        // We want to simultaneously map our groups to offsets, and clear the groups.
        // A for loop is the easiest way to do this while satisfying the borrow checker.
        // TODO: avoid allocating so much.
        let mut captures = Vec::new();
        captures.reserve_exact(self.matcher.scratch.groups.len());
        for gd in self.matcher.scratch.groups.iter_mut() {
            captures.push(match gd.as_range() {
                Some(r) => Some(Range {
                    start: self.input.pos_to_offset(r.start),
                    end: self.input.pos_to_offset(r.end),
                }),
                None => None,
            });
            gd.start = None;
            gd.end = None;
        }
        Match {
            range,
            captures,
            group_names: self.matcher.re.group_names.clone(),
        }
    }

    /// Try one position and update the iterator's cursor on success.
    fn try_match(
        &mut self,
        pos: Input::Position,
        next_start: &mut Option<Input::Position>,
    ) -> Option<Range<Input::Position>> {
        self.try_match_from(pos, 0, pos, next_start)
    }

    fn try_match_from(
        &mut self,
        start: Input::Position,
        ip: IP,
        pos: Input::Position,
        next_start: &mut Option<Input::Position>,
    ) -> Option<Range<Input::Position>> {
        let inp = self.input;
        let end = self.matcher.try_at_pos(inp, ip, pos, Forward::new())?;
        *next_start = if end != start {
            Some(end)
        } else {
            inp.next_right_pos(end)
        };
        Some(start..end)
    }

    #[cfg(feature = "utf16")]
    fn next_match_with_char_prefix(
        &mut self,
        mut pos: Input::Position,
        next_start: &mut Option<Input::Position>,
        matches_prefix: impl Fn(u32) -> bool,
    ) -> Option<Range<Input::Position>> {
        let input = self.input;
        // An initial set instruction has no state to restore after the scan.
        let at_start = matches!(
            self.matcher.insns.first(),
            Some(Insn::CharSet(_) | Insn::AsciiBracket(_))
        );
        loop {
            let start = pos;
            let ch = input.next_right(&mut pos)?;
            let (ip, entry) = if at_start { (1, pos) } else { (0, start) };
            if matches_prefix(ch.as_u32())
                && let Some(matched) = self.try_match_from(start, ip, entry, next_start)
            {
                return Some(matched);
            }
            if self.matcher.steps.stopped() {
                return None;
            }
        }
    }

    #[cfg(feature = "utf16")]
    fn next_match_with_finder(
        &mut self,
        mut pos: Input::Position,
        next_start: &mut Option<Input::Position>,
        at_start: bool,
        find: impl Fn(Input::Position) -> Option<Input::Position>,
    ) -> Option<Range<Input::Position>> {
        let input = self.input;
        loop {
            let start = find(pos)?;
            let next = input.next_right_pos(start);
            let (ip, entry) = if at_start { (1, next?) } else { (0, start) };
            if let Some(matched) = self.try_match_from(start, ip, entry, next_start) {
                return Some(matched);
            }
            if self.matcher.steps.stopped() {
                return None;
            }
            pos = next?;
        }
    }

    #[cfg(feature = "utf16")]
    fn next_match_with_literal_prefix(
        &mut self,
        mut pos: Input::Position,
        next_start: &mut Option<Input::Position>,
        literal: &PlainLiteral,
        consumed: IP,
    ) -> Option<Range<Input::Position>> {
        let input = self.input;
        loop {
            let prefix = input.find_literal(pos, literal)?;
            let entry = if consumed == 0 {
                prefix.start
            } else {
                prefix.end
            };
            if let Some(matched) = self.try_match_from(prefix.start, consumed, entry, next_start) {
                return Some(matched);
            }
            if self.matcher.steps.stopped() {
                return None;
            }
            // The next candidate can overlap the current one.
            pos = input.next_right_pos(prefix.start)?;
        }
    }

    #[cfg(feature = "utf16")]
    fn next_match_with_bounded_literal(
        &mut self,
        mut next_try: Input::Position,
        next_start: &mut Option<Input::Position>,
        literal: &PlainLiteral,
        max_prefix: usize,
    ) -> Option<Range<Input::Position>> {
        let input = self.input;
        loop {
            let lit = input.find_literal(next_try, literal)?;
            let mut candidate = if Input::FIXED_WIDTH {
                let lit_off = input.pos_to_offset(lit.start);
                let min_off = input.pos_to_offset(next_try);
                let back = max_prefix.min(lit_off - min_off);
                input.try_move_left(lit.start, back).unwrap_or(next_try)
            } else {
                let mut start = lit.start;
                for _ in 0..max_prefix {
                    if start <= next_try {
                        break;
                    }
                    let Some(prev) = input.next_left_pos(start) else {
                        break;
                    };
                    if prev < next_try {
                        start = next_try;
                        break;
                    }
                    start = prev;
                }
                start
            };

            loop {
                if let Some(matched) = self.try_match(candidate, next_start) {
                    return Some(matched);
                }
                if self.matcher.steps.stopped() {
                    return None;
                }
                if candidate == lit.start {
                    break;
                }
                candidate = input.next_right_pos(candidate)?;
            }

            next_try = input.next_right_pos(lit.start)?;
        }
    }

    #[cfg(feature = "utf16")]
    fn first_anchored_start(
        &mut self,
        pos: Input::Position,
        anchors: &[StartAnchor],
    ) -> Option<Input::Position> {
        let input = self.input;
        if pos == input.left_end()
            && anchors
                .iter()
                .any(|anchor| matches!(anchor, StartAnchor::AbsoluteStart))
        {
            return Some(pos);
        }
        anchors
            .iter()
            .filter_map(|anchor| match *anchor {
                StartAnchor::AbsoluteStart => None,
                StartAnchor::EndLoop {
                    ip,
                    min_iters,
                    max_iters,
                } => {
                    let (earliest, latest) = self
                        .matcher
                        .fixed_width_end_starts(&input, ip, min_iters, max_iters)?;
                    (pos <= latest).then_some(pos.max(earliest))
                }
            })
            .min()
    }

    #[cfg(feature = "utf16")]
    fn contains_required_literal(&self, pos: Input::Position) -> bool {
        self.matcher
            .re
            .required_literal
            .as_ref()
            .is_none_or(|literal| self.input.find_literal(pos, literal).is_some())
    }

    /// \return the next match, searching the remaining bytes using the given
    /// prefix searcher to quickly find the first potential match location.
    fn next_match_with_prefix_search<PrefixSearch: bytesearch::ByteSearcher>(
        &mut self,
        mut pos: Input::Position,
        next_start: &mut Option<Input::Position>,
        prefix_search: &PrefixSearch,
    ) -> Option<Range<Input::Position>> {
        let inp = self.input;
        loop {
            // Find the next start location, or None if none.
            // Don't try this unless CODE_UNITS_ARE_BYTES - i.e. don't do byte searches
            // on UTF-16 or UCS2.
            if Input::CODE_UNITS_ARE_BYTES {
                pos = inp.find_bytes(pos, prefix_search)?;
            }
            if let Some(matched) = self.try_match(pos, next_start) {
                return Some(matched);
            }
            if self.matcher.steps.stopped() {
                return None;
            }
            // Didn't find it at this position, try the next one.
            pos = inp.next_right_pos(pos)?;
        }
    }
    // The `utf16` block returns early, and without `utf16` the match below it is
    // the result, so the `return` is needed in one configuration only.
    #[allow(clippy::needless_return)]
    fn next_span(
        &mut self,
        pos: Input::Position,
        next_start: &mut Option<Input::Position>,
    ) -> Option<Range<Input::Position>> {
        #[cfg(feature = "utf16")]
        {
            if let Some(literal) = &self.matcher.re.plain_literal {
                let range = if literal.anchored {
                    pos..self.match_literal_at(pos, literal)?
                } else {
                    self.input.find_literal(pos, literal)?
                };
                *next_start = Some(range.end);
                return Some(range);
            }
            if matches!(self.matcher.re.start_pred, StartPredicate::StartAnchored) {
                return self.try_match(pos, next_start);
            }
            let re = self.matcher.re;
            let insns = self.matcher.insns;
            let input = self.input;
            return match &re.start_char {
                Some(StartChar::Single(ch)) => {
                    let ch = *ch;
                    let at_start = matches!(insns.first(), Some(Insn::Char(_)));
                    self.next_match_with_finder(pos, next_start, at_start, |p| {
                        input.find_codepoint(p, ch)
                    })
                }
                Some(StartChar::Pair(pair)) => {
                    let pair = *pair;
                    let at_start = matches!(insns.first(), Some(Insn::CharSet(_)));
                    self.next_match_with_finder(pos, next_start, at_start, |p| {
                        input.find_codepoint_pair(p, pair)
                    })
                }
                Some(StartChar::Triple(triple)) => {
                    let triple = *triple;
                    let at_start = matches!(insns.first(), Some(Insn::CharSet(_)));
                    self.next_match_with_finder(pos, next_start, at_start, |p| {
                        input.find_codepoint_triple(p, triple)
                    })
                }
                Some(StartChar::Set(set)) => {
                    self.next_match_with_char_prefix(pos, next_start, |cp| {
                        bytesearch::charset_contains(set, cp)
                    })
                }
                Some(StartChar::AsciiBracket(bitmap)) => {
                    let at_start = matches!(insns.first(), Some(Insn::AsciiBracket(_)));
                    self.next_match_with_finder(pos, next_start, at_start, |p| {
                        input.find_ascii_bitmap(p, bitmap)
                    })
                }
                Some(StartChar::Bracket(bracket)) => {
                    let at_start = matches!(insns.first(), Some(Insn::Bracket(_)));
                    self.next_match_with_finder(pos, next_start, at_start, |p| {
                        input.find_bracket(p, bracket)
                    })
                }
                Some(StartChar::Literal { literal, consumed }) => {
                    self.next_match_with_literal_prefix(pos, next_start, literal, *consumed)
                }
                Some(StartChar::BoundedLiteral {
                    literal,
                    max_prefix,
                }) => self.next_match_with_bounded_literal(pos, next_start, literal, *max_prefix),
                Some(StartChar::Anchors(anchors)) if Input::FIXED_WIDTH => {
                    let mut cand = self.first_anchored_start(pos, anchors)?;
                    loop {
                        if let Some(matched) = self.try_match(cand, next_start) {
                            return Some(matched);
                        }
                        if self.matcher.steps.stopped() {
                            return None;
                        }
                        let next = input.next_right_pos(cand)?;
                        cand = self.first_anchored_start(next, anchors)?;
                    }
                }
                Some(StartChar::Anchors(_)) | None => {
                    if self.contains_required_literal(pos) {
                        self.next_match_with_prefix_search(
                            pos,
                            next_start,
                            &bytesearch::EmptyString {},
                        )
                    } else {
                        None
                    }
                }
            };
        }

        #[cfg(not(feature = "utf16"))]
        match &self.matcher.re.start_pred {
            StartPredicate::Arbitrary => {
                self.next_match_with_prefix_search(pos, next_start, &bytesearch::EmptyString {})
            }
            StartPredicate::StartAnchored => self.try_match(pos, next_start),
            StartPredicate::ByteSet1(bytes) => {
                self.next_match_with_prefix_search(pos, next_start, bytes)
            }
            StartPredicate::ByteSet2(bytes) => {
                self.next_match_with_prefix_search(pos, next_start, bytes)
            }
            StartPredicate::ByteSet3(bytes) => {
                self.next_match_with_prefix_search(pos, next_start, bytes)
            }
            StartPredicate::ByteSeq(bytes) => {
                self.next_match_with_prefix_search(pos, next_start, bytes.as_ref())
            }
            StartPredicate::ByteBracket(bitmap) => {
                self.next_match_with_prefix_search(pos, next_start, bitmap)
            }
        }
    }
}

impl<Input: InputIndexer, Steps: StepCounter> exec::MatchProducer
    for BacktrackExecutor<'_, Input, Steps>
{
    type Position = Input::Position;

    fn initial_position(&self, offset: usize) -> Option<Self::Position> {
        self.input.try_move_right(self.input.left_end(), offset)
    }

    fn next_match(
        &mut self,
        pos: Input::Position,
        next_start: &mut Option<Input::Position>,
    ) -> Option<Match> {
        let span = self.next_span(pos, next_start)?;
        Some(self.successful_match(span.start, span.end))
    }
}

impl<'r, 't> exec::Executor<'r, 't> for BacktrackExecutor<'r, Utf8Input<'t>> {
    type AsAscii = BacktrackExecutor<'r, AsciiInput<'t>>;

    fn new(re: &'r CompiledRegex, text: &'t str) -> Self {
        Self::with_input(Utf8Input::new(text, re.flags.unicode_mode()), re, NoCount)
    }
}

impl<'r, 't> exec::Executor<'r, 't> for BacktrackExecutor<'r, AsciiInput<'t>> {
    type AsAscii = BacktrackExecutor<'r, AsciiInput<'t>>;

    fn new(re: &'r CompiledRegex, text: &'t str) -> Self {
        Self::with_input(AsciiInput::new(text, re.flags.unicode_mode()), re, NoCount)
    }
}
