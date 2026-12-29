//! Range matching for small, forward-only programs on fixed-width input.

use crate::{
    api::Range,
    bytesearch::{AsciiBitmap, ByteSet, charset_contains},
    indexing::FixedWidthUnit,
    insn::{CompiledRegex, Insn, PlainLiteral, StartAnchor, StartChar, StartPredicate},
};
#[cfg(not(feature = "std"))]
use alloc::{boxed::Box, vec::Vec};

mod dispatch;

const MAX_ALTERNATIVES: usize = 4;

#[derive(Clone, Debug)]
enum Atom {
    Char(u32),
    Set([u32; 4]),
    Ascii(AsciiBitmap),
    Bracket(usize),
    Any,
    NonLineTerminator,
}

impl Atom {
    fn from_insn(insn: &Insn) -> Option<Self> {
        Some(match *insn {
            Insn::Char(ch) => Self::Char(ch),
            Insn::CharSet(chars) => Self::Set(chars),
            Insn::AsciiBracket(bitmap) => Self::Ascii(bitmap),
            Insn::Bracket(index) => Self::Bracket(index),
            Insn::MatchAny => Self::Any,
            Insn::MatchAnyExceptLineTerminator => Self::NonLineTerminator,
            _ => return None,
        })
    }

    #[inline]
    fn contains(&self, re: &CompiledRegex, ch: u32) -> bool {
        match *self {
            Self::Char(expected) => expected == ch,
            Self::Set(chars) => charset_contains(&chars, ch),
            Self::Ascii(bitmap) => ch < 128 && bitmap.contains(ch as u8),
            Self::Bracket(index) => re.brackets[index].matches(ch),
            Self::Any => true,
            Self::NonLineTerminator => !matches!(ch, 0xA | 0xD | 0x2028 | 0x2029),
        }
    }

    #[inline]
    fn scan<Unit: FixedWidthUnit>(&self, re: &CompiledRegex, text: &[Unit]) -> usize {
        match *self {
            Self::Char(ch) => Unit::scan_char(text, ch),
            Self::Ascii(bitmap) => Unit::scan_ascii_bitmap(text, &bitmap),
            Self::Bracket(index) => Unit::scan_bracket(text, &re.brackets[index]),
            Self::Any => text.len(),
            Self::NonLineTerminator => Unit::scan_non_line_terminator(text),
            Self::Set(chars) => text
                .iter()
                .position(|&ch| !charset_contains(&chars, ch.into()))
                .unwrap_or(text.len()),
        }
    }
}

#[derive(Clone, Debug)]
enum Op {
    Consume(Atom),
    Pair([u32; 2]),
    Run {
        atom: Atom,
        min: usize,
        max: usize,
        skip: usize,
    },
    Fork {
        next: usize,
        alternate: usize,
        prefix: Option<([u32; 2], usize)>,
        save: bool,
    },
    Jump(usize),
    EndRun {
        atom: Atom,
        min: usize,
        max: usize,
    },
    Start,
    End,
    Boundary(bool),
    Accept,
}

#[derive(Clone, Debug)]
pub(crate) struct FixedSpan(Program);

#[derive(Clone, Debug)]
enum Program {
    Linear(Box<[Op]>),
    Dispatch(Box<dispatch::Dispatch>),
}

impl FixedSpan {
    pub(crate) fn compile(re: &CompiledRegex) -> Option<Self> {
        if re.plain_literal.is_some()
            || re.has_backreference
            || matches!(re.start_char, Some(StartChar::Set(_)))
        {
            return None;
        }
        if let Some(StartChar::Anchors(anchors)) = &re.start_char
            && (anchors.len() > MAX_ALTERNATIVES + 1 || re.insns_no_captures.is_some())
        {
            return None;
        }
        let insns = re.insns_no_captures.as_deref().unwrap_or(&re.insns);
        if !re.flags.icase
            && matches!(re.start_char, Some(StartChar::AsciiBracket(_)))
            && let Some(table) = dispatch::Dispatch::compile(re, insns)
        {
            return Some(Self(Program::Dispatch(table)));
        }
        if !(2..=64).contains(&insns.len()) {
            return None;
        }
        let mut alternatives = 0;
        let mut ops = Vec::with_capacity(insns.len());
        for (ip, insn) in insns.iter().enumerate() {
            let op = match *insn {
                Insn::CharPair(chars) => Op::Pair(chars),
                Insn::Loop1CharBody {
                    min_iters,
                    max_iters,
                    greedy,
                    possessive: true,
                } => Op::Run {
                    atom: Atom::from_insn(insns.get(ip + 1)?)?,
                    min: min_iters,
                    max: if greedy { max_iters } else { min_iters },
                    skip: 2,
                },
                Insn::Alt { secondary } => Op::Fork {
                    next: ip + 1,
                    alternate: secondary as usize,
                    prefix: None,
                    save: true,
                },
                Insn::AltIfChar {
                    ch,
                    secondary,
                    infallible,
                } => Op::Fork {
                    next: ip + 2,
                    alternate: secondary as usize,
                    prefix: Some(([ch, 0], 1)),
                    save: !infallible,
                },
                Insn::AltIfCharPair {
                    pair,
                    secondary,
                    infallible,
                } => Op::Fork {
                    next: ip + 3,
                    alternate: secondary as usize,
                    prefix: Some((pair, 2)),
                    save: !infallible,
                },
                Insn::Jump { target } if target as usize > ip => Op::Jump(target as usize),
                Insn::EndAnchoredCharLoop {
                    min_iters,
                    max_iters,
                } => Op::EndRun {
                    atom: Atom::from_insn(insns.get(ip + 1)?)?,
                    min: min_iters,
                    max: max_iters,
                },
                Insn::StartOfLine { multiline: false } => Op::Start,
                Insn::EndOfLine { multiline: false } => Op::End,
                Insn::WordBoundary { invert } => Op::Boundary(invert),
                Insn::Goal => Op::Accept,
                _ => {
                    let atom = Atom::from_insn(insn)?;
                    // A mandatory atom and its identical possessive run can
                    // scan together. Keep both targets for other branches.
                    if let Some(Insn::Loop1CharBody {
                        min_iters,
                        max_iters,
                        greedy: true,
                        possessive: true,
                    }) = insns.get(ip + 1)
                        && insns.get(ip + 2).is_some_and(|body| same_atom(insn, body))
                    {
                        Op::Run {
                            atom,
                            min: min_iters.saturating_add(1),
                            max: max_iters.saturating_add(1),
                            skip: 3,
                        }
                    } else {
                        Op::Consume(atom)
                    }
                }
            };
            if let Op::Fork {
                alternate, save, ..
            } = &op
            {
                alternatives += usize::from(*save);
                if *alternate <= ip {
                    return None;
                }
            }
            if alternatives > MAX_ALTERNATIVES {
                return None;
            }
            ops.push(op);
        }
        Some(Self(Program::Linear(ops.into_boxed_slice())))
    }

    pub(crate) fn dispatch(&self) -> Option<&dispatch::Dispatch> {
        match &self.0 {
            Program::Dispatch(table) => Some(table),
            Program::Linear(_) => None,
        }
    }

    fn linear(&self) -> &[Op] {
        match &self.0 {
            Program::Linear(ops) => ops,
            Program::Dispatch(_) => &[],
        }
    }

    /// An entire program consisting of one non-empty character run has
    /// no continuation to backtrack into. Scan each maximal run once, even
    /// when a short run fails the minimum. Keep empty matches on the normal
    /// path so that advancement stays with the executor.
    #[inline]
    pub(crate) fn visit_runs_latin1(
        &self,
        re: &CompiledRegex,
        text: &[u8],
        found: &mut impl FnMut(Range),
    ) -> bool {
        let Some(Op::Run {
            atom,
            min,
            max,
            skip,
        }) = self.linear().first()
        else {
            return false;
        };
        if *min == 0 || !matches!(&self.linear()[*skip..], [Op::Accept]) {
            return false;
        }
        // Dispatch once per search. A single contiguous ASCII class
        // needs only one unsigned range comparison per input byte.
        if let Atom::Ascii(bitmap) = atom {
            let bits = u128::from_le_bytes(bitmap.0);
            let start = bits.trailing_zeros();
            let width = bits.count_ones();
            if width > 0 && start + width + bits.leading_zeros() == 128 {
                Self::visit_runs(text, *min, *max, found, |byte| {
                    byte.wrapping_sub(start as u8) < width as u8
                });
            } else {
                Self::visit_runs(text, *min, *max, found, |byte| bitmap.contains(byte));
            }
        } else {
            Self::visit_runs(text, *min, *max, found, |byte| {
                atom.contains(re, u32::from(byte))
            });
        }
        true
    }

    #[inline]
    fn visit_runs(
        text: &[u8],
        min: usize,
        max: usize,
        found: &mut impl FnMut(Range),
        matches: impl Fn(u8) -> bool,
    ) {
        let mut pos = 0;
        while pos < text.len() {
            if !matches(text[pos]) {
                pos += 1;
                continue;
            }
            let start = pos;
            let limit = start.saturating_add(max).min(text.len());
            pos += 1;
            while pos < limit && matches(text[pos]) {
                pos += 1;
            }
            if pos - start >= min {
                found(start..pos);
            }
        }
    }

    pub(crate) fn find<Unit: FixedWidthUnit>(
        &self,
        re: &CompiledRegex,
        text: &[Unit],
        mut start: usize,
    ) -> Option<Range> {
        if let Some(dispatch) = self.dispatch() {
            return dispatch.find(re, text, start, false);
        }
        let tail = text.get(start..)?;
        if let [Op::Consume(atom), Op::Accept] = self.linear() {
            let offset = match atom {
                Atom::Ascii(bitmap) => Unit::find_ascii_bitmap(tail, bitmap)?,
                Atom::Bracket(index) => Unit::find_bracket(tail, &re.brackets[*index])?,
                Atom::Char(ch) => Unit::find(tail, *ch)?,
                _ => tail.iter().position(|&ch| atom.contains(re, ch.into()))?,
            };
            let position = start + offset;
            return Some(position..position + 1);
        }
        if matches!(re.start_pred, StartPredicate::StartAnchored) {
            return self.match_at(re, text, start);
        }
        match &re.start_char {
            Some(StartChar::Anchors(anchors)) => {
                return self.find_from_anchors(re, text, start, anchors);
            }
            Some(StartChar::BoundedLiteral {
                literal,
                max_prefix,
            }) => {
                return self.find_with_bounded_literal(re, text, start, literal, *max_prefix);
            }
            _ => {}
        }
        if let Some(required) = &re.required_literal {
            Unit::find_literal(tail, required)?;
        }
        loop {
            let tail = &text[start..];
            let (offset, consumed) = match &re.start_char {
                Some(StartChar::Single(ch)) => (Unit::find(tail, *ch)?, 0),
                Some(StartChar::Pair(pair)) => (Unit::find_pair(tail, *pair)?, 0),
                Some(StartChar::Triple(triple)) => (Unit::find_triple(tail, *triple)?, 0),
                Some(StartChar::AsciiBracket(bitmap)) => {
                    (Unit::find_ascii_bitmap(tail, bitmap)?, 0)
                }
                Some(StartChar::Bracket(bracket)) => (Unit::find_bracket(tail, bracket)?, 0),
                Some(StartChar::Literal { literal, consumed }) => {
                    (Unit::find_literal(tail, literal)?, *consumed)
                }
                None => (0, 0),
                _ => unreachable!("unsupported fixed-width start predicate"),
            };
            start += offset;
            if let Some(span) = self.run(re, text, start, start + consumed, consumed) {
                return Some(span);
            }
            if start == text.len() {
                return None;
            }
            start += 1;
        }
    }

    fn find_with_bounded_literal<Unit: FixedWidthUnit>(
        &self,
        re: &CompiledRegex,
        text: &[Unit],
        mut start: usize,
        literal: &PlainLiteral,
        max_prefix: usize,
    ) -> Option<Range> {
        while let Some(offset) = Unit::find_literal(&text[start..], literal) {
            let anchor = start + offset;
            let first = start.max(anchor.saturating_sub(max_prefix));
            for candidate in first..=anchor {
                if let Some(span) = self.run(re, text, candidate, candidate, 0) {
                    return Some(span);
                }
            }
            start = anchor + 1;
        }
        None
    }

    fn find_from_anchors<Unit: FixedWidthUnit>(
        &self,
        re: &CompiledRegex,
        text: &[Unit],
        mut start: usize,
        anchors: &[StartAnchor],
    ) -> Option<Range> {
        if start == 0
            && anchors
                .iter()
                .any(|a| matches!(a, StartAnchor::AbsoluteStart))
        {
            if let Some(span) = self.run(re, text, 0, 0, 0) {
                return Some(span);
            }
            if text.is_empty() {
                return None;
            }
            start = 1;
        }
        let suffix = self.suffix_starts(re, text, anchors);
        loop {
            let candidate = suffix
                .iter()
                .flatten()
                .filter_map(|&(lo, hi)| (start <= hi).then_some(start.max(lo)))
                .min()?;
            if let Some(span) = self.run(re, text, candidate, candidate, 0) {
                return Some(span);
            }
            start = candidate + 1;
        }
    }

    fn suffix_starts<Unit: FixedWidthUnit>(
        &self,
        re: &CompiledRegex,
        text: &[Unit],
        anchors: &[StartAnchor],
    ) -> [Option<(usize, usize)>; MAX_ALTERNATIVES + 1] {
        let mut starts = [None; MAX_ALTERNATIVES + 1];
        for (slot, anchor) in starts.iter_mut().zip(anchors) {
            let StartAnchor::EndLoop { ip, .. } = *anchor else {
                continue;
            };
            let Op::EndRun { atom, min, max } = &self.linear()[ip] else {
                unreachable!("end anchor must point to its run");
            };
            let length = text
                .iter()
                .rev()
                .take(*max)
                .take_while(|&&ch| atom.contains(re, ch.into()))
                .count();
            if length >= *min {
                *slot = Some((text.len() - length, text.len() - min));
            }
        }
        starts
    }

    pub(crate) fn match_at<Unit: FixedWidthUnit>(
        &self,
        re: &CompiledRegex,
        text: &[Unit],
        start: usize,
    ) -> Option<Range> {
        if let Some(dispatch) = self.dispatch() {
            return dispatch.find(re, text, start, true);
        }
        if start > text.len() {
            return None;
        }
        self.run(re, text, start, start, 0)
    }

    fn run<Unit: FixedWidthUnit>(
        &self,
        re: &CompiledRegex,
        text: &[Unit],
        start: usize,
        mut pos: usize,
        mut ip: usize,
    ) -> Option<Range> {
        let mut stack = [(0, 0); MAX_ALTERNATIVES];
        let mut depth = 0;
        let ops = self.linear();
        loop {
            match &ops[ip] {
                Op::Accept => return Some(start..pos),
                Op::Consume(atom)
                    if text
                        .get(pos)
                        .is_some_and(|&ch| atom.contains(re, ch.into())) =>
                {
                    pos += 1;
                    ip += 1;
                    continue;
                }
                Op::Pair(pair) if prefix_matches(text, pos, *pair, 2) => {
                    pos += 2;
                    ip += 2;
                    continue;
                }
                Op::Run {
                    atom,
                    min,
                    max,
                    skip,
                } => {
                    let limit = (*max).min(text.len() - pos);
                    let length = atom.scan(re, &text[pos..pos + limit]);
                    if length >= *min {
                        pos += length;
                        ip += skip;
                        continue;
                    }
                }
                Op::Fork {
                    next,
                    alternate,
                    prefix,
                    save,
                } => {
                    if let Some((prefix, count)) = prefix
                        && !prefix_matches(text, pos, *prefix, *count)
                    {
                        ip = *alternate;
                        continue;
                    }
                    if *save {
                        stack[depth] = (*alternate, pos);
                        depth += 1;
                    }
                    pos += prefix.map_or(0, |(_, count)| count);
                    ip = *next;
                    continue;
                }
                Op::EndRun { atom, min, max } => {
                    let tail = &text[pos..];
                    if (*min..=*max).contains(&tail.len()) && atom.scan(re, tail) == tail.len() {
                        pos = text.len();
                        ip += 3;
                        continue;
                    }
                }
                Op::Jump(target) => {
                    ip = *target;
                    continue;
                }
                Op::Start if pos == 0 => {
                    ip += 1;
                    continue;
                }
                Op::End if pos == text.len() => {
                    ip += 1;
                    continue;
                }
                Op::Boundary(invert) => {
                    let left = pos != 0 && is_word(text[pos - 1].into());
                    let right = pos < text.len() && is_word(text[pos].into());
                    if (left != right) != *invert {
                        ip += 1;
                        continue;
                    }
                }
                _ => {}
            }
            if depth == 0 {
                return None;
            }
            depth -= 1;
            (ip, pos) = stack[depth];
        }
    }
}

fn same_atom(left: &Insn, right: &Insn) -> bool {
    match (left, right) {
        (Insn::Char(a), Insn::Char(b)) => a == b,
        (Insn::CharSet(a), Insn::CharSet(b)) => a == b,
        (Insn::AsciiBracket(a), Insn::AsciiBracket(b)) => a.0 == b.0,
        (Insn::Bracket(a), Insn::Bracket(b)) => a == b,
        (Insn::MatchAny, Insn::MatchAny)
        | (Insn::MatchAnyExceptLineTerminator, Insn::MatchAnyExceptLineTerminator) => true,
        _ => false,
    }
}

#[inline]
fn prefix_matches<Unit: FixedWidthUnit>(
    text: &[Unit],
    pos: usize,
    [first, second]: [u32; 2],
    count: usize,
) -> bool {
    let tail = &text[pos..];
    tail.len() >= count && tail[0].into() == first && (count == 1 || tail[1].into() == second)
}

#[inline]
fn is_word(ch: u32) -> bool {
    matches!(ch, 48..=57 | 65..=90 | 95 | 97..=122)
}
