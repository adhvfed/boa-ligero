//! Bytecode instructions for a compiled regex

#[cfg(not(feature = "std"))]
use {
    alloc::{boxed::Box, string::String, vec::Vec},
    hashbrown::HashMap,
};

use crate::api;
use crate::bytesearch::{AsciiBitmap, ByteArraySet, ByteBitmap};
use crate::types::{CaptureGroupID, CompiledBracket, LoopID};
extern crate memchr;
use memchr::memmem;

type JumpTarget = u32;

/// The maximum size of a byte sequence instruction.
pub const MAX_BYTE_SEQ_LENGTH: usize = 16;

/// The maximum size of an array-type-byteset instruction.
pub const MAX_BYTE_SET_LENGTH: usize = 4;

/// The maximum size of an array-type-charset instruction.
/// This also happens to be the maximum number of characters in case-insensitive
/// equivalence classes.
pub const MAX_CHAR_SET_LENGTH: usize = 4;

#[derive(Debug, Clone)]
pub struct LoopFields {
    pub loop_id: LoopID,
    pub min_iters: usize,
    pub max_iters: usize,
    pub greedy: bool,
    pub exit: JumpTarget,
}

#[derive(Debug, Clone)]
/// The list of bytecode instructions.
pub enum Insn {
    /// The match was successful.
    Goal,

    /// Match a single char.
    Char(u32),

    /// Match two characters and advance past both instructions on success.
    CharPair([u32; 2]),

    /// Match a single char, case-insensitive.
    CharICase(u32),

    /// Match the start of a line (if multiline); emitted by '^'
    StartOfLine {
        multiline: bool,
    },

    /// Match the end of a line; emitted by '$'
    EndOfLine {
        multiline: bool,
    },

    /// Match the end of the input or just before its final line terminator sequence.
    EndBeforeFinalTerminator,

    /// Match any character except a line terminator; emitted by '.' only when
    /// the dot_all flag is set to true.
    MatchAny,

    /// Match any character except a line terminator; emitted by '.'
    MatchAnyExceptLineTerminator,

    /// Enter a loop from "outside".
    EnterLoop(LoopFields),

    /// Re-enter a loop.
    LoopAgain {
        begin: JumpTarget,
    },

    /// The next instruction is a "1Char" instruction which always matches one
    /// character. Attempt to match it [min, max] times.
    Loop1CharBody {
        min_iters: usize,
        max_iters: usize,
        greedy: bool,
        possessive: bool,
    },

    /// Match a single-character loop up to an absolute end anchor.
    EndAnchoredCharLoop {
        min_iters: usize,
        max_iters: usize,
    },

    /// Set the IP to a new value.
    Jump {
        target: JumpTarget,
    },

    /// The next instruction is the primary branch.
    /// If it fails to match, jump to secondary.
    Alt {
        secondary: JumpTarget,
    },

    /// Fused `Alt { secondary }` followed by `Char(ch)`.
    /// Jumps straight to `secondary` on mismatch without touching the backtrack stack.
    AltIfChar {
        ch: u32,
        secondary: JumpTarget,
        infallible: bool,
    },

    /// Fused `Alt { secondary }` followed by `CharPair(pair)`.
    /// Jumps straight to `secondary` on mismatch without touching the backtrack stack.
    AltIfCharPair {
        pair: [u32; 2],
        secondary: JumpTarget,
        infallible: bool,
    },

    /// Enter a capture group.
    BeginCaptureGroup(CaptureGroupID),

    /// Exit a capture group.
    EndCaptureGroup(CaptureGroupID),

    /// Clear a capture group.
    ResetCaptureGroup(CaptureGroupID),

    /// Perform a backreference match.
    BackRef {
        group: u32,
        icase: bool,
    },

    /// Match the participating capture with this name, or empty if none did.
    DuplicateNamedBackRef {
        groups: Box<[u32]>,
        icase: bool,
    },

    /// Match the next character against the bracket contents, stored at the given index in the CompiledRegex.
    Bracket(usize),

    /// A simple bitmap bracket for ASCII.
    /// It contains a bitmap of the range [0, 127].
    AsciiBracket(AsciiBitmap),

    /// Perform a lookahead assertion.
    Lookahead {
        negate: bool,
        start_group: CaptureGroupID,
        end_group: CaptureGroupID,
        continuation: JumpTarget,
    },

    /// Perform a lookbehind assertion.
    Lookbehind {
        negate: bool,
        start_group: CaptureGroupID,
        end_group: CaptureGroupID,
        continuation: JumpTarget,
    },

    /// \w or \W word boundaries.
    WordBoundary {
        invert: bool,
    },

    /// \w or \W word boundaries in Unicode case-insensitive mode.
    /// This considers characters that fold to ASCII word chars as word chars,
    /// per ES9 21.2.2.6.1.
    WordBoundaryUnicodeICase {
        invert: bool,
    },

    /// Match any of the contained chars
    /// There is no length field; characters are simply duplicated as necessary.
    CharSet([u32; MAX_CHAR_SET_LENGTH]),

    /// Match the next byte against some possibilities.
    ByteSet2(ByteArraySet<[u8; 2]>),
    ByteSet3(ByteArraySet<[u8; 3]>),
    ByteSet4(ByteArraySet<[u8; 4]>),

    /// Match a sequence of literal bytes.
    ByteSeq1([u8; 1]),
    ByteSeq2([u8; 2]),
    ByteSeq3([u8; 3]),
    ByteSeq4([u8; 4]),
    ByteSeq5([u8; 5]),
    ByteSeq6([u8; 6]),
    ByteSeq7([u8; 7]),
    ByteSeq8([u8; 8]),
    ByteSeq9([u8; 9]),
    ByteSeq10([u8; 10]),
    ByteSeq11([u8; 11]),
    ByteSeq12([u8; 12]),
    ByteSeq13([u8; 13]),
    ByteSeq14([u8; 14]),
    ByteSeq15([u8; 15]),
    ByteSeq16([u8; 16]),

    /// An instruction that always fails, which may be produced in weird cases
    /// like an inverted bracket which matches everything.
    JustFail,
}

/// The peeled prefix start predicate.
/// This is a fast way of locating the first potential match.
#[derive(Debug, Clone)]
pub enum StartPredicate {
    /// May match an arbitrary sequence.
    Arbitrary,

    /// Look for the first instance of any of the given bytes.
    ByteSet1([u8; 1]),
    ByteSet2([u8; 2]),
    ByteSet3([u8; 3]),

    /// Look for a byte sequence.
    ByteSeq(Box<memmem::Finder<'static>>),

    /// Look for a byte which matches the bitmap.
    ByteBracket(ByteBitmap),

    /// The regex is anchored to the start of the line/string.
    /// This avoids string searching entirely and only tries matching at the beginning.
    StartAnchored,
}

#[cfg(feature = "utf16")]
#[derive(Debug, Clone)]
pub(crate) enum StartChar {
    Single(u32),
    Pair([u32; 2]),
    Triple([u32; 3]),
    Set([u32; MAX_CHAR_SET_LENGTH]),
    AsciiBracket(AsciiBitmap),
    Bracket(Box<CompiledBracket>),
    Literal {
        literal: Box<PlainLiteral>,
        consumed: usize,
    },
    BoundedLiteral {
        literal: Box<PlainLiteral>,
        max_prefix: usize,
    },
    Anchors(Box<[StartAnchor]>),
}

#[cfg(feature = "utf16")]
#[derive(Debug, Clone, Copy)]
pub(crate) enum StartAnchor {
    AbsoluteStart,
    EndLoop {
        ip: usize,
        min_iters: usize,
        max_iters: usize,
    },
}

/// A program consisting of a nonempty literal and an optional absolute start anchor.
#[cfg(feature = "utf16")]
#[derive(Debug, Clone)]
pub struct PlainLiteral {
    pub(crate) anchored: bool,
    pub(crate) codepoints: Box<[u32]>,
    pub(crate) latin1_bytes: Option<Box<[u8]>>,
    pub(crate) latin1: Option<memmem::Finder<'static>>,
    /// The offset in `latin1_bytes` of the byte that is likely rarest in text.
    pub(crate) latin1_rare: usize,
    pub(crate) wide: Option<WideLiteral>,
}

#[cfg(feature = "utf16")]
#[derive(Debug, Clone)]
pub(crate) struct WideLiteral {
    pub(crate) units: Box<[u16]>,
    pub(crate) unicode_safe: bool,
}

/// Compares two byte slices. A loop costs less than the call to `memcmp` for
/// the short literals of typical patterns.
#[cfg(feature = "utf16")]
#[inline(always)]
pub(crate) fn short_bytes_equal(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x == y)
}

/// Ranks how often a byte appears in typical text: lower is rarer. In prose and
/// code, spaces and lowercase letters are the most common bytes, then digits and
/// uppercase letters. Punctuation and other bytes are the rarest.
#[cfg(feature = "utf16")]
fn byte_frequency_rank(byte: u8) -> u8 {
    match byte {
        b' ' | b'a' | b'e' | b'i' | b'n' | b'o' | b'r' | b's' | b't' => 4,
        b'a'..=b'z' => 3,
        b'0'..=b'9' => 2,
        b'A'..=b'Z' => 1,
        _ => 0,
    }
}

#[cfg(feature = "utf16")]
impl PlainLiteral {
    pub(crate) fn from_insns(insns: &[Insn]) -> Option<Self> {
        let (anchored, insns) = match insns {
            [Insn::StartOfLine { multiline: false }, rest @ ..] => (true, rest),
            _ => (false, insns),
        };
        let [literal @ .., Insn::Goal] = insns else {
            return None;
        };
        if literal.is_empty() {
            return None;
        }
        let codepoints = literal
            .iter()
            .map(|insn| match insn {
                Insn::Char(cp) => Some(*cp),
                _ => None,
            })
            .collect::<Option<Box<[u32]>>>()?;
        Some(Self::new(codepoints, anchored))
    }

    pub(crate) fn new(codepoints: Box<[u32]>, anchored: bool) -> Self {
        let latin1_bytes = codepoints
            .iter()
            .map(|&cp| u8::try_from(cp).ok())
            .collect::<Option<Box<[u8]>>>();
        let latin1 = latin1_bytes
            .as_deref()
            .filter(|bytes| bytes.len() > 1)
            .map(|bytes| memmem::Finder::new(bytes).into_owned());
        let latin1_rare = latin1_bytes.as_deref().map_or(0, |bytes| {
            (0..bytes.len())
                .min_by_key(|&index| byte_frequency_rank(bytes[index]))
                .unwrap_or(0)
        });
        let wide = codepoints
            .iter()
            .map(|&cp| u16::try_from(cp).ok())
            .collect::<Option<Box<[u16]>>>()
            .map(|units| {
                let unicode_safe = units.iter().all(|unit| !(0xd800..=0xdfff).contains(unit));
                WideLiteral {
                    units,
                    unicode_safe,
                }
            });
        Self {
            anchored,
            codepoints,
            latin1_bytes,
            latin1,
            latin1_rare,
            wide,
        }
    }

    #[inline]
    pub(crate) fn match_latin1_at(&self, text: &[u8], start: usize) -> Option<usize> {
        if self.anchored && start != 0 {
            return None;
        }
        let bytes = self.latin1_bytes.as_deref()?;
        let end = start.checked_add(bytes.len())?;
        text.get(start..end)
            .is_some_and(|candidate| short_bytes_equal(candidate, bytes))
            .then_some(end)
    }

    #[inline]
    pub(crate) fn find_latin1_from(&self, text: &[u8], start: usize) -> Option<api::Range> {
        if start > text.len() {
            return None;
        }
        if self.anchored {
            let end = self.match_latin1_at(text, start)?;
            return Some(start..end);
        }
        let bytes = self.latin1_bytes.as_deref()?;
        let tail = &text[start..];
        let offset = match *bytes {
            [b0] => memchr::memchr(b0, tail)?,
            [b0, b1] => {
                if tail.len() < 2 {
                    return None;
                }
                let mut pos = 0;
                loop {
                    let off = memchr::memchr(b0, &tail[pos..tail.len() - 1])?;
                    let idx = pos + off;
                    if tail[idx + 1] == b1 {
                        break idx;
                    }
                    pos = idx + 1;
                    if pos + 2 > tail.len() {
                        return None;
                    }
                }
            }
            _ => self.latin1.as_ref()?.find(tail)?,
        };
        let pos = start + offset;
        Some(pos..pos + bytes.len())
    }

    #[inline]
    pub(crate) fn match_ucs2_at(&self, text: &[u16], start: usize) -> Option<usize> {
        if self.anchored && start != 0 {
            return None;
        }
        let wide = self.wide.as_ref()?;
        text.get(start..)
            .is_some_and(|tail| tail.starts_with(&wide.units))
            .then_some(start + wide.units.len())
    }

    #[inline]
    pub(crate) fn find_ucs2_from(&self, text: &[u16], start: usize) -> Option<api::Range> {
        if start > text.len() {
            return None;
        }
        if self.anchored {
            let end = self.match_ucs2_at(text, start)?;
            return Some(start..end);
        }
        let wide = self.wide.as_ref()?;
        let tail = &text[start..];
        let offset = if wide.units.len() == 1 {
            crate::indexing::find_u16(tail, wide.units[0])?
        } else {
            crate::indexing::find_u16_literal(tail, &wide.units)?
        };
        let pos = start + offset;
        Some(pos..pos + wide.units.len())
    }

    #[inline]
    pub(crate) fn match_utf16_at(&self, text: &[u16], start: usize) -> Option<usize> {
        if self.anchored && start != 0 {
            return None;
        }
        if let Some(wide) = self.wide.as_ref()
            && wide.unicode_safe
        {
            return text
                .get(start..)
                .is_some_and(|tail| tail.starts_with(&wide.units))
                .then_some(start + wide.units.len());
        }
        let input = crate::indexing::Utf16Input::new(text, true);
        let pos = crate::indexing::InputIndexer::try_move_right(
            &input,
            crate::indexing::InputIndexer::left_end(&input),
            start,
        )?;
        let end = crate::indexing::InputIndexer::match_literal(&input, pos, &self.codepoints)?;
        Some(crate::indexing::InputIndexer::pos_to_offset(&input, end))
    }

    #[inline]
    pub(crate) fn find_utf16_from(&self, text: &[u16], start: usize) -> Option<api::Range> {
        if start > text.len() {
            return None;
        }
        if self.anchored {
            let end = self.match_utf16_at(text, start)?;
            return Some(start..end);
        }
        if let Some(wide) = self.wide.as_ref()
            && wide.unicode_safe
        {
            let tail = &text[start..];
            let offset = if wide.units.len() == 1 {
                crate::indexing::find_u16(tail, wide.units[0])?
            } else {
                crate::indexing::find_u16_literal(tail, &wide.units)?
            };
            let pos = start + offset;
            return Some(pos..pos + wide.units.len());
        }
        let input = crate::indexing::Utf16Input::new(text, true);
        let pos = crate::indexing::InputIndexer::try_move_right(
            &input,
            crate::indexing::InputIndexer::left_end(&input),
            start,
        )?;
        let range = crate::indexing::InputIndexer::find_literal(&input, pos, self)?;
        Some(
            crate::indexing::InputIndexer::pos_to_offset(&input, range.start)
                ..crate::indexing::InputIndexer::pos_to_offset(&input, range.end),
        )
    }
}

#[cfg(feature = "utf16")]
impl StartChar {
    /// Find a literal prefix or required first character after any zero-width instructions.
    pub(crate) fn from_insns(insns: &[Insn], brackets: &[CompiledBracket]) -> Option<Self> {
        let mut ip = 0;
        while let Some(insn) = insns.get(ip) {
            match insn {
                Insn::Char(_) if matches!(insns.get(ip + 1), Some(Insn::Char(_))) => {
                    let codepoints = insns[ip..]
                        .iter()
                        .take(16)
                        .map_while(|insn| match insn {
                            Insn::Char(cp) => Some(*cp),
                            _ => None,
                        })
                        .collect::<Box<[_]>>();
                    // A zero-width instruction before the prefix must still run.
                    let consumed = if ip == 0 { codepoints.len() } else { 0 };
                    return Some(Self::Literal {
                        literal: Box::new(PlainLiteral::new(codepoints, false)),
                        consumed,
                    });
                }
                Insn::BeginCaptureGroup(_)
                | Insn::EndCaptureGroup(_)
                | Insn::StartOfLine { .. }
                | Insn::EndOfLine { .. }
                | Insn::EndBeforeFinalTerminator
                | Insn::WordBoundary { .. }
                | Insn::WordBoundaryUnicodeICase { .. } => ip += 1,
                Insn::Loop1CharBody { min_iters: 1.., .. } => {
                    // Only the loop body's character is guaranteed at the start.
                    return Self::from_single_insn(insns.get(ip + 1)?, brackets);
                }
                Insn::Lookahead { continuation, .. } | Insn::Lookbehind { continuation, .. } => {
                    ip = *continuation as usize;
                }
                Insn::Alt { .. } | Insn::EndAnchoredCharLoop { .. } => {
                    return Self::from_anchored_branches(insns, ip);
                }
                _ => return Self::from_single_insn(insn, brackets),
            }
        }
        None
    }

    fn from_anchored_branches(insns: &[Insn], first: usize) -> Option<Self> {
        let mut pending = vec![first];
        let mut anchors = Vec::new();
        while let Some(mut ip) = pending.pop() {
            let anchor = loop {
                match insns.get(ip)? {
                    Insn::StartOfLine { multiline: false } => break StartAnchor::AbsoluteStart,
                    &Insn::EndAnchoredCharLoop {
                        min_iters,
                        max_iters,
                    } => {
                        break StartAnchor::EndLoop {
                            ip,
                            min_iters,
                            max_iters,
                        };
                    }
                    &Insn::Alt { secondary } => {
                        pending.push(secondary as usize);
                        ip += 1;
                    }
                    Insn::BeginCaptureGroup(_)
                    | Insn::EndCaptureGroup(_)
                    | Insn::StartOfLine { multiline: true }
                    | Insn::EndOfLine { .. }
                    | Insn::EndBeforeFinalTerminator
                    | Insn::WordBoundary { .. }
                    | Insn::WordBoundaryUnicodeICase { .. } => ip += 1,
                    Insn::Lookahead { continuation, .. }
                    | Insn::Lookbehind { continuation, .. } => ip = *continuation as usize,
                    _ => return None,
                }
            };
            anchors.push(anchor);
        }
        anchors
            .iter()
            .any(|anchor| matches!(anchor, StartAnchor::EndLoop { .. }))
            .then(|| Self::Anchors(anchors.into_boxed_slice()))
    }

    pub(crate) fn from_charset(set: [u32; MAX_CHAR_SET_LENGTH]) -> Self {
        let mut unique = [0u32; MAX_CHAR_SET_LENGTH];
        let mut len = 0usize;
        for &c in &set {
            if !unique[..len].contains(&c) {
                unique[len] = c;
                len += 1;
            }
        }
        match len {
            1 => Self::Single(unique[0]),
            2 => Self::Pair([unique[0], unique[1]]),
            3 => Self::Triple([unique[0], unique[1], unique[2]]),
            _ => Self::Set(set),
        }
    }

    fn from_single_insn(insn: &Insn, brackets: &[CompiledBracket]) -> Option<Self> {
        match insn {
            Insn::Char(ch) => Some(Self::Single(*ch)),
            Insn::CharSet(set) => Some(Self::from_charset(*set)),
            Insn::AsciiBracket(bitmap) => Some(Self::AsciiBracket(*bitmap)),
            &Insn::Bracket(idx) => Some(Self::Bracket(Box::new(brackets[idx].clone()))),
            _ => None,
        }
    }

    pub(crate) fn is_fast_simd(&self) -> bool {
        matches!(
            self,
            Self::Single(_)
                | Self::Pair(_)
                | Self::Triple(_)
                | Self::Literal { .. }
                | Self::Anchors(_)
        )
    }
}

#[derive(Debug, Clone)]
pub struct CompiledRegex {
    #[cfg(feature = "utf16")]
    pub(crate) fixed_span: Option<crate::fixed_span::FixedSpan>,
    #[cfg(feature = "utf16")]
    pub(crate) unconditional_match: bool,

    // Sequence of instructions.
    pub insns: Vec<Insn>,

    // Capture-stripped instruction stream for range-only execution when no backrefs exist.
    #[cfg(feature = "utf16")]
    pub(crate) insns_no_captures: Option<Box<[Insn]>>,

    // Number of remaining EnterLoop instructions in `insns_no_captures`.
    #[cfg(feature = "utf16")]
    pub(crate) loops_no_captures: u32,

    // The bracket contents, indexed by the value of the `Bracket` instruction.
    pub brackets: Vec<CompiledBracket>,

    // Predicate to rapidly find the first potential match.
    pub start_pred: StartPredicate,

    #[cfg(feature = "utf16")]
    pub(crate) start_char: Option<StartChar>,

    #[cfg(feature = "utf16")]
    pub(crate) required_literal: Option<PlainLiteral>,

    #[cfg(feature = "utf16")]
    pub(crate) plain_literal: Option<PlainLiteral>,

    // Number of loops, used to populate loop data.
    pub loops: u32,

    // Number of capture groups, used to populate capture group data.
    pub groups: u32,

    pub(crate) has_backreference: bool,

    // A list of capture group names. This is either:
    //   - Empty, if there were no named capture groups.
    //   - A list of names with length `groups`, corresponding to the capture
    //     group names in order. Groups without names have an empty string.
    pub group_names: Box<[Box<str>]>,

    // Flags controlling matching.
    pub flags: api::Flags,
}
