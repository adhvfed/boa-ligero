use crate::bytesearch::ByteBitmap;
use crate::codepointset::CodePointSet;
use crate::position::PositionType;
#[cfg(not(feature = "std"))]
use alloc::string::String;
use core::ops;

/// A group index is u16.
/// CaptureGroupID 0 corresponds to the first capture group.
pub type CaptureGroupID = u16;

/// The name of a named capture group.
pub type CaptureGroupName = String;

/// The maximum number of capture groups supported.
pub const MAX_CAPTURE_GROUPS: usize = 65535;

/// The maximum number of loops supported.
pub const MAX_LOOPS: usize = 65535;
pub type LoopID = u16;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum CharacterClassType {
    Digits,
    Spaces,
    Words,
}

/// The stuff in a bracket.
#[derive(Debug, Clone, Default)]
pub struct BracketContents {
    pub invert: bool,
    pub cps: CodePointSet,
}

impl BracketContents {
    // Return true if the bracket is empty.
    pub fn is_empty(&self) -> bool {
        match self.invert {
            false => self.cps.is_empty(),
            true => self.cps.contains_all_codepoints(),
        }
    }
}

/// Complement of a bracket's Latin-1 byte set when at most three bytes are excluded.
#[cfg(feature = "utf16")]
#[derive(Debug, Clone, Copy)]
pub(crate) enum Latin1Excluded {
    None,
    One(u8),
    Two(u8, u8),
    Three(u8, u8, u8),
    Other,
}

/// Membership data for an emitted character class.
#[derive(Debug, Clone)]
pub struct CompiledBracket {
    latin1: ByteBitmap,
    #[cfg(feature = "utf16")]
    latin1_excluded: Latin1Excluded,
    contents: BracketContents,
}

impl CompiledBracket {
    pub(crate) fn new(contents: &BracketContents) -> Self {
        let mut latin1 = ByteBitmap::default();
        for interval in contents.cps.intervals() {
            for cp in interval.first..=interval.last.min(u32::from(u8::MAX)) {
                latin1.set(cp as u8);
            }
        }
        if contents.invert {
            latin1.bitnot();
        }
        #[cfg(feature = "utf16")]
        let latin1_excluded = {
            let mut excluded = [0u8; 3];
            let mut count = 0usize;
            for b in 0u8..=u8::MAX {
                if !latin1.contains(b) {
                    if count < 3 {
                        excluded[count] = b;
                    }
                    count += 1;
                    if count > 3 {
                        break;
                    }
                }
            }
            match count {
                0 => Latin1Excluded::None,
                1 => Latin1Excluded::One(excluded[0]),
                2 => Latin1Excluded::Two(excluded[0], excluded[1]),
                3 => Latin1Excluded::Three(excluded[0], excluded[1], excluded[2]),
                _ => Latin1Excluded::Other,
            }
        };
        Self {
            latin1,
            #[cfg(feature = "utf16")]
            latin1_excluded,
            contents: contents.clone(),
        }
    }

    #[inline(always)]
    pub(crate) fn matches(&self, cp: u32) -> bool {
        if cp <= u32::from(u8::MAX) {
            return self.latin1.contains(cp as u8);
        }
        self.contents.cps.contains(cp) != self.contents.invert
    }

    #[cfg(feature = "utf16")]
    #[inline(always)]
    pub(crate) fn latin1(&self) -> &ByteBitmap {
        &self.latin1
    }

    #[cfg(feature = "utf16")]
    #[inline(always)]
    pub(crate) fn latin1_excluded(&self) -> Latin1Excluded {
        self.latin1_excluded
    }
}

/// An instruction pointer.
pub type IP = usize;

/// Representation of a loop.
#[derive(Debug, Copy, Clone)]
pub struct LoopData<Position: PositionType> {
    pub iters: usize,
    pub entry: Position,
}

impl<Position: PositionType> LoopData<Position> {
    pub fn new(entry: Position) -> LoopData<Position> {
        LoopData { iters: 0, entry }
    }
}

/// Representation of a capture group.
#[derive(Debug, Copy, Clone)]
pub struct GroupData<Position: PositionType> {
    pub start: Option<Position>,
    pub end: Option<Position>,
}

impl<Position: PositionType> GroupData<Position> {
    pub fn new() -> GroupData<Position> {
        GroupData {
            start: None,
            end: None,
        }
    }

    pub fn start_matched(&self) -> bool {
        self.start.is_some()
    }

    pub fn end_matched(&self) -> bool {
        self.end.is_some()
    }

    pub fn as_range(&self) -> Option<ops::Range<Position>> {
        // Note: we may have only start_matched (if forwards) or end_matched (if
        // backwards) set.
        match (self.start, self.end) {
            (Some(start), Some(end)) => Some(ops::Range { start, end }),
            _ => None,
        }
    }

    /// Reset the group to "not entered."
    pub fn reset(&mut self) {
        self.start = None;
        self.end = None;
    }
}
