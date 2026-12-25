//! Regex compiler back-end: transforms IR into a CompiledRegex

use crate::bytesearch::{AsciiBitmap, ByteArraySet, ByteSet, charset_contains};
use crate::insn::{CompiledRegex, Insn, LoopFields, MAX_BYTE_SEQ_LENGTH, MAX_CHAR_SET_LENGTH};
use crate::ir;
use crate::ir::Node;
use crate::startpredicate;
use crate::types::{BracketContents, CaptureGroupID, CompiledBracket, LoopID};
use crate::unicode;
use core::convert::TryInto;
#[cfg(not(feature = "std"))]
use {alloc::vec::Vec, hashbrown::HashMap};

/// \return an anchor instruction for a given IR anchor.
fn make_anchor(anchor_type: ir::AnchorType, multiline: bool) -> Insn {
    match anchor_type {
        ir::AnchorType::StartOfLine => Insn::StartOfLine { multiline },
        ir::AnchorType::EndOfLine => Insn::EndOfLine { multiline },
        ir::AnchorType::EndBeforeFinalTerminator => Insn::EndBeforeFinalTerminator,
    }
}

/// Weirdly placed optimization.
/// If the given bracket can be represented as ASCII contents, return the
/// bitmap. Otherwise nothing.
fn bracket_as_ascii(bc: &BracketContents) -> Option<AsciiBitmap> {
    let mut result = AsciiBitmap::default();
    // We just assume that inverted brackets contain non-ASCII characters.
    if bc.invert {
        return None;
    }
    for r in bc.cps.intervals() {
        debug_assert!(r.first <= r.last);
        if r.last >= 128 {
            return None;
        }
        for bit in r.first..=r.last {
            result.set(bit as u8)
        }
    }
    Some(result)
}

/// Type which wraps up the context needed to emit a CompiledRegex.
struct Emitter {
    result: CompiledRegex,

    // Number of loops seen so far.
    next_loop_id: LoopID,

    // List of group names, in order, with empties for unnamed groups.
    group_names: Vec<Box<str>>,

    // Whether the current node is within a lookbehind.
    in_lookbehind: bool,
}

impl Emitter {
    /// Emit a ByteSet instruction.
    /// We awkwardly optimize it like so.
    fn emit_byte_set_insn(&mut self, bytes: &[u8]) {
        let insn = match bytes.len() {
            0 => Insn::JustFail,
            1 => Insn::ByteSeq1(bytes.try_into().unwrap()),
            2 => Insn::ByteSet2(ByteArraySet(bytes.try_into().unwrap())),
            3 => Insn::ByteSet3(ByteArraySet(bytes.try_into().unwrap())),
            4 => Insn::ByteSet4(ByteArraySet(bytes.try_into().unwrap())),
            _ => panic!("Byte set is too long"),
        };
        self.emit_insn(insn);
    }

    // Emit a nonempty byte sequence instruction. The sequence must be at most MAX_BYTE_SEQ_LENGTH bytes.
    fn emit_byte_sequence_insn(&mut self, seq: &[u8]) {
        const {
            assert!(
                MAX_BYTE_SEQ_LENGTH == 16,
                "Need to update our emitting logic"
            );
        };
        let insn = match seq.len() {
            1 => Insn::ByteSeq1(seq.try_into().unwrap()),
            2 => Insn::ByteSeq2(seq.try_into().unwrap()),
            3 => Insn::ByteSeq3(seq.try_into().unwrap()),
            4 => Insn::ByteSeq4(seq.try_into().unwrap()),
            5 => Insn::ByteSeq5(seq.try_into().unwrap()),
            6 => Insn::ByteSeq6(seq.try_into().unwrap()),
            7 => Insn::ByteSeq7(seq.try_into().unwrap()),
            8 => Insn::ByteSeq8(seq.try_into().unwrap()),
            9 => Insn::ByteSeq9(seq.try_into().unwrap()),
            10 => Insn::ByteSeq10(seq.try_into().unwrap()),
            11 => Insn::ByteSeq11(seq.try_into().unwrap()),
            12 => Insn::ByteSeq12(seq.try_into().unwrap()),
            13 => Insn::ByteSeq13(seq.try_into().unwrap()),
            14 => Insn::ByteSeq14(seq.try_into().unwrap()),
            15 => Insn::ByteSeq15(seq.try_into().unwrap()),
            16 => Insn::ByteSeq16(seq.try_into().unwrap()),
            _ => panic!("Unexpected chunk size"),
        };
        self.emit_insn(insn);
    }

    /// Emit an instruction.
    /// Return the "instruction" as an index.
    fn emit_insn(&mut self, insn: Insn) {
        self.result.insns.push(insn);
    }

    /// Get an instruction at a given index.
    fn get_insn(&mut self, idx: u32) -> &mut Insn {
        &mut self.result.insns[idx as usize]
    }

    /// \return the offset of the next instruction emitted.
    fn next_offset(&self) -> u32 {
        self.result.insns.len() as u32
    }

    fn emit_insn_offset(&mut self, insn: Insn) -> u32 {
        let ret = self.next_offset();
        self.emit_insn(insn);
        ret
    }

    /// Emit instructions corresponding to a given node.
    fn emit_node(&mut self, node: &Node) {
        enum Emitter<'a> {
            Node(&'a Node),
            NodeLoopFinish {
                loop_instruction_index: u32,
            },
            NodeLookaroundAssertionFinish {
                lookaround_instruction_index: u32,
                prev_in_lookbehind: bool,
            },
            NodeAltMiddle {
                alt_instruction_index: u32,
                right_node: &'a Node,
            },
            NodeAltFinish {
                alt_instruction_index: u32,
                jump_instruction_index: u32,
                right_branch_index: u32,
            },
            EndCaptureGroup {
                group: CaptureGroupID,
            },
        }

        // The groups whose end is still on the stack are the ones around the
        // node. A backreference to one of those reads a group that has not
        // matched yet, so it always matches the empty string.
        let is_open = |stack: &[Emitter<'_>], id: CaptureGroupID| {
            stack
                .iter()
                .any(|entry| matches!(entry, Emitter::EndCaptureGroup { group } if *group == id))
        };

        let mut stack = vec![Emitter::Node(node)];

        while let Some(inst) = stack.pop() {
            match inst {
                Emitter::NodeLoopFinish {
                    loop_instruction_index,
                } => {
                    self.emit_insn(Insn::LoopAgain {
                        begin: loop_instruction_index,
                    });
                    // Fix up our loop exit.
                    let exit = self.next_offset();
                    match self.get_insn(loop_instruction_index) {
                        Insn::EnterLoop(fields) => fields.exit = exit,
                        _ => panic!("Should be an EnterLoop instruction"),
                    }
                }
                Emitter::NodeLookaroundAssertionFinish {
                    lookaround_instruction_index,
                    prev_in_lookbehind,
                } => {
                    self.emit_insn(Insn::Goal);
                    // Fix up the continuation.
                    let next_insn = self.next_offset();
                    match self.get_insn(lookaround_instruction_index) {
                        Insn::Lookbehind { continuation, .. } => *continuation = next_insn,
                        Insn::Lookahead { continuation, .. } => *continuation = next_insn,
                        _ => panic!("Should be a Lookaround instruction"),
                    }
                    self.in_lookbehind = prev_in_lookbehind;
                }
                Emitter::NodeAltMiddle {
                    alt_instruction_index,
                    right_node,
                } => {
                    let jump_insn = self.emit_insn_offset(Insn::Jump { target: 0 });
                    let right_branch = self.next_offset();
                    stack.push(Emitter::NodeAltFinish {
                        alt_instruction_index,
                        jump_instruction_index: jump_insn,
                        right_branch_index: right_branch,
                    });
                    stack.push(Emitter::Node(right_node));
                }
                Emitter::NodeAltFinish {
                    alt_instruction_index,
                    jump_instruction_index,
                    right_branch_index,
                } => {
                    let exit = self.next_offset();
                    // Fix up our jump targets.
                    match self.get_insn(alt_instruction_index) {
                        Insn::Alt { secondary } => *secondary = right_branch_index,
                        _ => panic!("Should be an Alt instruction"),
                    }
                    match self.get_insn(jump_instruction_index) {
                        Insn::Jump { target } => *target = exit,
                        _ => panic!("Should be a Jump instruction"),
                    }
                }
                Emitter::EndCaptureGroup { group } => self.emit_insn(Insn::EndCaptureGroup(group)),
                Emitter::Node(node) => match node {
                    Node::Empty => {}
                    Node::Goal => self.emit_insn(Insn::Goal),
                    Node::Char { c, icase } => {
                        let c = *c;
                        if !*icase {
                            self.emit_insn(Insn::Char(c))
                        } else {
                            core::debug_assert!(
                                unicode::fold_code_point(c, self.result.flags.unicode_mode()) == c,
                                "Char {:x} should be folded",
                                c
                            );
                            self.emit_insn(Insn::CharICase(c))
                        }
                    }
                    Node::Cat(children) => {
                        for nn in children.iter().rev() {
                            stack.push(Emitter::Node(nn));
                        }
                    }
                    Node::Alt(left, right) => {
                        // Alternation is followed by the primary branch and has a jump to secondary
                        // branch. After primary branch, jump to the continuation.
                        let alt_insn = self.emit_insn_offset(Insn::Alt { secondary: 0 });
                        stack.push(Emitter::NodeAltMiddle {
                            alt_instruction_index: alt_insn,
                            right_node: right,
                        });
                        stack.push(Emitter::Node(left));
                    }
                    Node::Bracket(contents) => {
                        if let Some(ascii_contents) = bracket_as_ascii(contents) {
                            self.emit_insn(Insn::AsciiBracket(ascii_contents))
                        } else {
                            let idx = self.result.brackets.len();
                            self.result.brackets.push(CompiledBracket::new(contents));
                            self.emit_insn(Insn::Bracket(idx))
                        }
                    }
                    Node::MatchAny => self.emit_insn(Insn::MatchAny),
                    Node::MatchAnyExceptLineTerminator => {
                        self.emit_insn(Insn::MatchAnyExceptLineTerminator)
                    }
                    Node::Anchor {
                        anchor_type,
                        multiline,
                    } => self.emit_insn(make_anchor(*anchor_type, *multiline)),
                    Node::Loop {
                        loopee,
                        quant,
                        enclosed_groups,
                    } => {
                        let loop_id = self.next_loop_id;
                        self.next_loop_id += 1;
                        let loop_insn = self.emit_insn_offset(Insn::EnterLoop(LoopFields {
                            loop_id,
                            min_iters: quant.min,
                            // If the loop is unbounded, just emit usize::MAX,
                            // as we cannot match more characters than that.
                            max_iters: quant.max.unwrap_or(usize::MAX),
                            greedy: quant.greedy,
                            exit: 0,
                        }));
                        self.result.loops += 1;
                        // Emit a sequence of ResetCaptureGroup for any contained groups.
                        for gid in enclosed_groups.start..enclosed_groups.end {
                            self.emit_insn(Insn::ResetCaptureGroup(gid))
                        }
                        stack.push(Emitter::NodeLoopFinish {
                            loop_instruction_index: loop_insn,
                        });
                        stack.push(Emitter::Node(loopee));
                    }
                    Node::Loop1CharBody { loopee, quant } => {
                        self.emit_insn(Insn::Loop1CharBody {
                            min_iters: quant.min,
                            max_iters: quant.max.unwrap_or(usize::MAX),
                            greedy: quant.greedy,
                            possessive: false,
                        });
                        stack.push(Emitter::Node(loopee));
                    }
                    Node::CaptureGroup { id, contents, name } => {
                        let group = *id;
                        self.result.groups += 1;
                        self.group_names.push(name.as_deref().unwrap_or("").into());
                        self.emit_insn(Insn::BeginCaptureGroup(group));
                        stack.push(Emitter::EndCaptureGroup { group });
                        stack.push(Emitter::Node(contents));
                    }
                    Node::LookaroundAssertion {
                        negate,
                        backwards,
                        start_group,
                        end_group,
                        contents,
                    } => {
                        let lookaround = if *backwards {
                            self.emit_insn_offset(Insn::Lookbehind {
                                negate: *negate,
                                start_group: *start_group,
                                end_group: *end_group,
                                continuation: 0,
                            })
                        } else {
                            self.emit_insn_offset(Insn::Lookahead {
                                negate: *negate,
                                start_group: *start_group,
                                end_group: *end_group,
                                continuation: 0,
                            })
                        };
                        let prev_in_lookbehind = self.in_lookbehind;
                        self.in_lookbehind = *backwards;
                        stack.push(Emitter::NodeLookaroundAssertionFinish {
                            lookaround_instruction_index: lookaround,
                            prev_in_lookbehind,
                        });
                        stack.push(Emitter::Node(contents));
                    }
                    &Node::WordBoundary { invert, icase } => {
                        if self.result.flags.unicode_mode() && icase {
                            self.emit_insn(Insn::WordBoundaryUnicodeICase { invert })
                        } else {
                            self.emit_insn(Insn::WordBoundary { invert })
                        }
                    }
                    &Node::BackRef { group, icase } => {
                        self.result.has_backreference = true;
                        debug_assert!(group >= 1, "Group should not be zero");
                        // -1 because \1 matches the first capture group, which has index 0.
                        let group = group - 1;
                        if !is_open(&stack, group as CaptureGroupID) {
                            self.emit_insn(Insn::BackRef { group, icase })
                        }
                    }
                    Node::DuplicateNamedBackRef { groups, icase } => {
                        self.result.has_backreference = true;
                        self.emit_insn(Insn::DuplicateNamedBackRef {
                            groups: groups
                                .iter()
                                .copied()
                                .filter(|&group| !is_open(&stack, group as CaptureGroupID))
                                .collect(),
                            icase: *icase,
                        })
                    }

                    Node::ByteSet(bytes) => self.emit_byte_set_insn(bytes),

                    Node::CharSet(chars) => {
                        debug_assert!(chars.len() <= MAX_CHAR_SET_LENGTH);
                        if chars.is_empty() {
                            self.emit_insn(Insn::JustFail);
                        } else {
                            let mut arr = [chars[0]; MAX_CHAR_SET_LENGTH];
                            arr[..chars.len()].copy_from_slice(chars.as_slice());
                            self.emit_insn(Insn::CharSet(arr))
                        }
                    }

                    Node::ByteSequence(bytes) => {
                        // In a lookbehind, instruction order is reversed, but ByteSequence contents are not,
                        // to take advantage of optimized memcmp. For example, `(?<=abcd)` may be emitted
                        // as "d", "c", "b", "a" char matches (traversing input from right to left), or
                        // optimized to a single forwards ByteSequence("abcd"), which matches left-to-right.
                        // Therefore if we split a byte sequence into multiple instructions,
                        // we need to emit them in reverse order iff in a lookbehind.
                        let chunks = bytes.as_slice().chunks(MAX_BYTE_SEQ_LENGTH);
                        if self.in_lookbehind {
                            for chunk in chunks.rev() {
                                self.emit_byte_sequence_insn(chunk);
                            }
                        } else {
                            for chunk in chunks {
                                self.emit_byte_sequence_insn(chunk);
                            }
                        }
                    }
                },
            }
        }
    }
}

/// Compile the given IR to a CompiledRegex.
pub fn emit(n: &ir::Regex) -> CompiledRegex {
    let mut emitter = Emitter {
        next_loop_id: 0,
        group_names: Vec::new(),
        in_lookbehind: false,
        result: CompiledRegex {
            insns: Vec::new(),
            #[cfg(feature = "utf16")]
            fixed_span: None,
            #[cfg(feature = "utf16")]
            unconditional_match: false,
            #[cfg(feature = "utf16")]
            insns_no_captures: None,
            #[cfg(feature = "utf16")]
            loops_no_captures: 0,
            brackets: Vec::new(),
            loops: 0,
            groups: 0,
            has_backreference: false,
            group_names: Box::new([]),
            flags: n.flags,
            start_pred: startpredicate::predicate_for_re(n),
            #[cfg(feature = "utf16")]
            start_char: None,
            #[cfg(feature = "utf16")]
            required_literal: None,
            #[cfg(feature = "utf16")]
            plain_literal: None,
        },
    };
    emitter.emit_node(&n.node);
    let mut result = emitter.result;
    if !n.flags.no_opt {
        fold_end_anchored_char_loops(&mut result.insns);
    }
    #[cfg(feature = "utf16")]
    {
        result.plain_literal = crate::insn::PlainLiteral::from_insns(&result.insns);
        if result.plain_literal.is_none()
            && !matches!(
                result.start_pred,
                crate::insn::StartPredicate::StartAnchored
            )
        {
            let insn_start = crate::insn::StartChar::from_insns(&result.insns, &result.brackets);
            let ir_start = if insn_start
                .as_ref()
                .is_some_and(crate::insn::StartChar::is_fast_simd)
            {
                None
            } else {
                startpredicate::start_char_from_ir(&n.node)
            };
            let chosen_start = match (insn_start, ir_start) {
                (Some(s), _) if s.is_fast_simd() => Some(s),
                (_, Some(s)) if s.is_fast_simd() => Some(s),
                (Some(s), _) => Some(s),
                (None, Some(s)) => Some(s),
                (None, None) => None,
            };
            if chosen_start
                .as_ref()
                .is_some_and(crate::insn::StartChar::is_fast_simd)
            {
                result.start_char = chosen_start;
            } else {
                let (bounded, unbounded) = startpredicate::required_literal_info(&n.node);
                if let Some((lit, max_prefix)) = bounded {
                    result.start_char = Some(crate::insn::StartChar::BoundedLiteral {
                        literal: Box::new(crate::insn::PlainLiteral::new(lit, false)),
                        max_prefix,
                    });
                } else {
                    result.start_char = chosen_start;
                    if let Some(lit) = unbounded {
                        result.required_literal = Some(crate::insn::PlainLiteral::new(lit, false));
                    }
                }
            }
        }
    }
    // Populate group names, unless all are empty.
    debug_assert!(
        result.group_names.is_empty(),
        "Group names should not be set"
    );
    if emitter.group_names.iter().any(|s| !s.is_empty()) {
        result.group_names = emitter.group_names.into_boxed_slice();
    }
    #[cfg(feature = "utf16")]
    if !n.flags.no_opt
        && (result.groups > 0 || result.loops > 0)
        && !result.has_backreference
        && result.plain_literal.is_none()
        && !matches!(result.start_char, Some(crate::insn::StartChar::Anchors(_)))
    {
        let mut stripped = strip_captures(&result.insns);
        let (stripped_loops, lowered_any) = lower_zero_one_loops(&mut stripped);
        if result.groups > 0 || lowered_any {
            fold_end_anchored_char_loops(&mut stripped);
            fold_char_pairs(&mut stripped);
            fold_alt_guards(&mut stripped);
            result.unconditional_match = fold_possessive_loops(&mut stripped, &result.brackets);
            result.insns_no_captures = Some(stripped.into_boxed_slice());
            result.loops_no_captures = stripped_loops;
        }
    }
    if !n.flags.no_opt {
        fold_char_pairs(&mut result.insns);
        fold_alt_guards(&mut result.insns);
        let infallible = fold_possessive_loops(&mut result.insns, &result.brackets);
        #[cfg(feature = "utf16")]
        if result.insns_no_captures.is_none() {
            result.unconditional_match = infallible;
        }
        #[cfg(not(feature = "utf16"))]
        let _ = infallible;
    }
    #[cfg(feature = "utf16")]
    if !n.flags.no_opt {
        result.fixed_span = crate::fixed_span::FixedSpan::compile(&result);
    }
    debug_assert!(
        result.group_names.is_empty() || result.group_names.len() == result.groups as usize
    );
    result
}

#[cfg(feature = "utf16")]
fn strip_captures(insns: &[Insn]) -> Vec<Insn> {
    let mut old_to_new = Vec::with_capacity(insns.len() + 1);
    let mut new_ip = 0u32;
    for insn in insns {
        old_to_new.push(new_ip);
        if !matches!(
            insn,
            Insn::BeginCaptureGroup(_) | Insn::EndCaptureGroup(_) | Insn::ResetCaptureGroup(_)
        ) {
            new_ip += 1;
        }
    }
    old_to_new.push(new_ip);

    let mut out = Vec::with_capacity(new_ip as usize);
    for insn in insns {
        match insn {
            Insn::BeginCaptureGroup(_) | Insn::EndCaptureGroup(_) | Insn::ResetCaptureGroup(_) => {
                continue;
            }
            Insn::EnterLoop(fields) => {
                let mut fields = fields.clone();
                fields.exit = old_to_new[fields.exit as usize];
                out.push(Insn::EnterLoop(fields));
            }
            &Insn::LoopAgain { begin } => {
                out.push(Insn::LoopAgain {
                    begin: old_to_new[begin as usize],
                });
            }
            &Insn::Jump { target } => {
                out.push(Insn::Jump {
                    target: old_to_new[target as usize],
                });
            }
            &Insn::Alt { secondary } => {
                out.push(Insn::Alt {
                    secondary: old_to_new[secondary as usize],
                });
            }
            &Insn::Lookahead {
                negate,
                start_group,
                end_group,
                continuation,
            } => {
                out.push(Insn::Lookahead {
                    negate,
                    start_group,
                    end_group,
                    continuation: old_to_new[continuation as usize],
                });
            }
            &Insn::Lookbehind {
                negate,
                start_group,
                end_group,
                continuation,
            } => {
                out.push(Insn::Lookbehind {
                    negate,
                    start_group,
                    end_group,
                    continuation: old_to_new[continuation as usize],
                });
            }
            other => out.push(other.clone()),
        }
    }
    out
}

/// Returns true if every path through `insns[start..end]` that reaches `end`
/// is guaranteed to consume at least one character.
#[cfg(feature = "utf16")]
fn min_consumes_one(insns: &[Insn], start: usize, end: usize, depth: u8) -> bool {
    let mut p = start;
    let mut steps = 0usize;
    while p < end && steps < 64 {
        steps += 1;
        match &insns[p] {
            Insn::Char(_)
            | Insn::CharPair(_)
            | Insn::CharICase(_)
            | Insn::Bracket(_)
            | Insn::AsciiBracket(_)
            | Insn::CharSet(_)
            | Insn::ByteSet2(_)
            | Insn::ByteSet3(_)
            | Insn::ByteSet4(_)
            | Insn::MatchAny
            | Insn::MatchAnyExceptLineTerminator => return true,
            Insn::Loop1CharBody { min_iters, .. } | Insn::EndAnchoredCharLoop { min_iters, .. } => {
                if *min_iters >= 1 {
                    return true;
                }
                p += 2;
            }
            Insn::BeginCaptureGroup(_)
            | Insn::EndCaptureGroup(_)
            | Insn::ResetCaptureGroup(_)
            | Insn::StartOfLine { .. }
            | Insn::EndOfLine { .. }
            | Insn::EndBeforeFinalTerminator
            | Insn::WordBoundary { .. }
            | Insn::WordBoundaryUnicodeICase { .. } => {
                p += 1;
            }
            Insn::Lookahead { continuation, .. } | Insn::Lookbehind { continuation, .. } => {
                let next = *continuation as usize;
                if next <= p {
                    return false;
                }
                p = next;
            }
            Insn::Alt { secondary } => {
                let sec = *secondary as usize;
                if depth >= 4 || sec <= p || sec > end {
                    return false;
                }
                return min_consumes_one(insns, p + 1, end, depth + 1)
                    && min_consumes_one(insns, sec, end, depth + 1);
            }
            Insn::EnterLoop(lf) => {
                let exit = lf.exit as usize;
                if exit <= p + 1 || exit > end {
                    return false;
                }
                if lf.min_iters >= 1
                    && depth < 4
                    && min_consumes_one(insns, p + 1, exit - 1, depth + 1)
                {
                    return true;
                }
                p = exit;
            }
            Insn::Jump { target } => {
                let next = *target as usize;
                if next <= p || next > end {
                    return false;
                }
                p = next;
            }
            _ => return false,
        }
    }
    false
}

/// Lower greedy `0..=1` `EnterLoop` instructions whose body is guaranteed to consume at least
/// one character into `Insn::Alt { secondary: exit }`, removing their matching `LoopAgain`.
/// Returns `(remaining_loop_count, lowered_any)`.
#[cfg(feature = "utf16")]
fn lower_zero_one_loops(insns: &mut Vec<Insn>) -> (u32, bool) {
    let len = insns.len();
    let mut lowered = vec![false; len];
    let mut removed = vec![false; len];
    let mut lowered_any = false;
    let mut total_loops = 0u32;

    for (ip, insn) in insns.iter().enumerate() {
        if let Insn::EnterLoop(lf) = insn {
            total_loops += 1;
            let exit = lf.exit as usize;
            if lf.min_iters == 0
                && lf.max_iters == 1
                && lf.greedy
                && exit >= ip + 2
                && exit <= len
                && matches!(insns[exit - 1], Insn::LoopAgain { begin } if begin as usize == ip)
                && min_consumes_one(insns, ip + 1, exit - 1, 0)
            {
                lowered[ip] = true;
                removed[exit - 1] = true;
                lowered_any = true;
            }
        }
    }

    if !lowered_any {
        return (total_loops, false);
    }

    let mut old_to_new = Vec::with_capacity(len + 1);
    let mut new_ip = 0u32;
    for &is_removed in &removed {
        old_to_new.push(new_ip);
        if !is_removed {
            new_ip += 1;
        }
    }
    old_to_new.push(new_ip);

    let mut out = Vec::with_capacity(new_ip as usize);
    let mut next_loop_id = 0u16;
    for (ip, insn) in insns.iter().enumerate() {
        if removed[ip] {
            continue;
        }
        if lowered[ip] {
            if let Insn::EnterLoop(lf) = insn {
                out.push(Insn::Alt {
                    secondary: old_to_new[lf.exit as usize],
                });
            }
            continue;
        }
        match insn {
            Insn::EnterLoop(fields) => {
                let mut fields = fields.clone();
                fields.loop_id = next_loop_id;
                next_loop_id += 1;
                fields.exit = old_to_new[fields.exit as usize];
                out.push(Insn::EnterLoop(fields));
            }
            &Insn::LoopAgain { begin } => {
                out.push(Insn::LoopAgain {
                    begin: old_to_new[begin as usize],
                });
            }
            &Insn::Jump { target } => {
                out.push(Insn::Jump {
                    target: old_to_new[target as usize],
                });
            }
            &Insn::Alt { secondary } => {
                out.push(Insn::Alt {
                    secondary: old_to_new[secondary as usize],
                });
            }
            &Insn::Lookahead {
                negate,
                start_group,
                end_group,
                continuation,
            } => {
                out.push(Insn::Lookahead {
                    negate,
                    start_group,
                    end_group,
                    continuation: old_to_new[continuation as usize],
                });
            }
            &Insn::Lookbehind {
                negate,
                start_group,
                end_group,
                continuation,
            } => {
                out.push(Insn::Lookbehind {
                    negate,
                    start_group,
                    end_group,
                    continuation: old_to_new[continuation as usize],
                });
            }
            other => out.push(other.clone()),
        }
    }
    *insns = out;
    (u32::from(next_loop_id), true)
}

fn fold_char_pairs(insns: &mut [Insn]) {
    for index in 0..insns.len().saturating_sub(1) {
        // A single-character loop dispatches its body independently.
        if index != 0 && matches!(insns[index - 1], Insn::Loop1CharBody { .. }) {
            continue;
        }
        if let (Insn::Char(first), Insn::Char(second)) = (&insns[index], &insns[index + 1]) {
            // Keep the second instruction for control flow that enters there.
            insns[index] = Insn::CharPair([*first, *second]);
        }
    }
}

fn fold_alt_guards(insns: &mut [Insn]) {
    for index in 0..insns.len().saturating_sub(1) {
        if let Insn::Alt { secondary } = insns[index] {
            match insns[index + 1] {
                Insn::Char(ch) => {
                    insns[index] = Insn::AltIfChar {
                        ch,
                        secondary,
                        infallible: false,
                    };
                }
                Insn::CharPair(pair) => {
                    insns[index] = Insn::AltIfCharPair {
                        pair,
                        secondary,
                        infallible: false,
                    };
                }
                _ => {}
            }
        }
    }
}

/// Returns true if a single-character loop body instruction can never match `ch`.
fn body_disjoint_from_char(body: &Insn, ch: u32, brackets: &[CompiledBracket]) -> bool {
    match body {
        Insn::Char(c) => *c != ch,
        Insn::AsciiBracket(bitmap) => ch > 127 || !bitmap.contains(ch as u8),
        Insn::Bracket(idx) => !brackets[*idx].matches(ch),
        Insn::CharSet(chars) => !charset_contains(chars, ch),
        Insn::ByteSet2(bs) => ch <= 127 && !bs.contains(ch as u8),
        Insn::ByteSet3(bs) => ch <= 127 && !bs.contains(ch as u8),
        Insn::ByteSet4(bs) => ch <= 127 && !bs.contains(ch as u8),
        Insn::MatchAnyExceptLineTerminator => matches!(ch, 0x0A | 0x0D | 0x2028 | 0x2029),
        _ => false,
    }
}

/// Annotate `Loop1CharBody` instructions that can never backtrack (`possessive = true`)
/// and `AltIfChar`/`AltIfCharPair` instructions whose primary continuation always succeeds
/// (`infallible = true`).
fn fold_possessive_loops(insns: &mut [Insn], brackets: &[CompiledBracket]) -> bool {
    let len = insns.len();
    if len == 0 {
        return false;
    }
    let mut infallible = Vec::new();
    infallible.resize(len, false);

    // Bottom-up pass over strictly forward control-flow edges to find instructions
    // that are guaranteed to reach `Insn::Goal` without backtracking past entry.
    for ip in (0..len).rev() {
        infallible[ip] = match &insns[ip] {
            Insn::Goal => true,
            Insn::BeginCaptureGroup(_) | Insn::EndCaptureGroup(_) | Insn::ResetCaptureGroup(_) => {
                ip + 1 < len && infallible[ip + 1]
            }
            Insn::Jump { target } => {
                let target = *target as usize;
                target > ip && target < len && infallible[target]
            }
            Insn::Alt { secondary } => {
                let sec = *secondary as usize;
                (ip + 1 < len && infallible[ip + 1]) || (sec > ip && sec < len && infallible[sec])
            }
            Insn::AltIfChar { secondary, .. } | Insn::AltIfCharPair { secondary, .. } => {
                let sec = *secondary as usize;
                sec > ip && sec < len && infallible[sec]
            }
            Insn::Loop1CharBody { min_iters: 0, .. } => ip + 2 < len && infallible[ip + 2],
            Insn::EnterLoop(lf) if lf.min_iters == 0 => {
                let exit = lf.exit as usize;
                exit > ip && exit < len && infallible[exit]
            }
            _ => false,
        };
    }

    for ip in 0..len {
        match insns[ip] {
            Insn::AltIfChar {
                ch,
                secondary,
                infallible: _,
            } => {
                if ip + 2 < len && infallible[ip + 2] {
                    insns[ip] = Insn::AltIfChar {
                        ch,
                        secondary,
                        infallible: true,
                    };
                }
            }
            Insn::AltIfCharPair {
                pair,
                secondary,
                infallible: _,
            } => {
                if ip + 3 < len && infallible[ip + 3] {
                    insns[ip] = Insn::AltIfCharPair {
                        pair,
                        secondary,
                        infallible: true,
                    };
                }
            }
            Insn::Loop1CharBody {
                min_iters,
                max_iters,
                greedy,
                possessive: false,
            } if ip + 2 < len => {
                let mut is_possessive = infallible[ip + 2];
                if !is_possessive && greedy {
                    let mut next = ip + 2;
                    while next < len
                        && matches!(
                            insns[next],
                            Insn::BeginCaptureGroup(_)
                                | Insn::EndCaptureGroup(_)
                                | Insn::ResetCaptureGroup(_)
                        )
                    {
                        next += 1;
                    }
                    let next_char = match insns.get(next) {
                        Some(&Insn::Char(ch)) | Some(&Insn::CharPair([ch, _])) => Some(ch),
                        _ => None,
                    };
                    if let Some(ch) = next_char
                        && body_disjoint_from_char(&insns[ip + 1], ch, brackets)
                    {
                        is_possessive = true;
                    }
                }
                if is_possessive {
                    insns[ip] = Insn::Loop1CharBody {
                        min_iters,
                        max_iters,
                        greedy,
                        possessive: true,
                    };
                }
            }
            _ => {}
        }
    }
    infallible[0]
}

fn fold_end_anchored_char_loops(insns: &mut [Insn]) {
    for index in 0..insns.len().saturating_sub(2) {
        if matches!(insns[index + 2], Insn::EndOfLine { multiline: false })
            && let Insn::Loop1CharBody {
                min_iters,
                max_iters,
                ..
            } = insns[index]
        {
            insns[index] = Insn::EndAnchoredCharLoop {
                min_iters,
                max_iters,
            };
        }
    }
}
