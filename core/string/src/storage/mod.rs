//! Storage layouts for owned JavaScript strings.

use crate::{JsStr, JsStringKind};
use std::cell::Cell;

mod growable;
pub(crate) use growable::GrowableString;

mod sequence;
pub(crate) use sequence::{
    SequenceString, alloc_sequence_raw, copy_short_bytes, copy_short_bytes_le64,
    dealloc_sequence_raw,
};

mod slice;
pub(crate) use slice::SliceString;

mod r#static;
pub use r#static::StaticString;

/// The first field of every string allocation. Its low bits describe the
/// storage and code unit width; the remaining bits hold the code unit count.
#[derive(Debug, Clone, Copy)]
#[repr(C, align(8))]
pub(crate) struct StringHeader(u64);

impl StringHeader {
    pub(crate) const UTF16: u64 = 1;
    const SLICE: u64 = 2;
    pub(crate) const STATIC: u64 = 4;
    pub(crate) const GROWABLE: u64 = 8;
    const GROWTH_CANDIDATE: u64 = 16;
    pub(crate) const INTERNED: u64 = 32;
    pub(crate) const NON_SIMPLE_MASK: u64 = Self::SLICE | Self::GROWABLE;
    pub(crate) const NON_SIMPLE_LATIN1_MASK: u64 = Self::SLICE | Self::GROWABLE | Self::UTF16;
    pub(crate) const TAG_BITS: u32 = 6;
    pub(crate) const MAX_LEN: usize = (u64::MAX >> Self::TAG_BITS) as usize;

    #[inline]
    pub(crate) const fn new(len: usize, kind: JsStringKind, latin1: bool) -> Self {
        assert!(
            len <= Self::MAX_LEN,
            "string length does not fit in the header"
        );
        let storage = match kind {
            JsStringKind::Latin1Sequence | JsStringKind::Utf16Sequence => 0,
            JsStringKind::Slice => Self::SLICE,
            JsStringKind::Static => Self::STATIC,
            JsStringKind::Growable => Self::GROWABLE,
        };
        let encoding = if latin1 { 0 } else { Self::UTF16 };
        Self(((len as u64) << Self::TAG_BITS) | storage | encoding)
    }

    #[inline]
    pub(crate) const fn new_interned(len: usize, latin1: bool) -> Self {
        let base = Self::new(len, JsStringKind::Static, latin1);
        Self(base.0 | Self::INTERNED)
    }

    #[inline]
    pub(crate) const fn len(self) -> usize {
        (self.0 >> Self::TAG_BITS) as usize
    }

    #[inline]
    pub(crate) const fn is_static(self) -> bool {
        self.0 & Self::STATIC != 0
    }

    #[inline]
    pub(crate) const fn is_interned(self) -> bool {
        self.0 & Self::INTERNED != 0
    }

    #[inline]
    pub(crate) const fn both_interned(self, other: Self) -> bool {
        (self.0 & other.0 & Self::INTERNED) != 0
    }

    #[inline]
    pub(crate) const fn is_latin1_sequence(self) -> bool {
        self.0 & (Self::STATIC | Self::SLICE | Self::GROWABLE | Self::UTF16) == 0
    }

    #[inline]
    pub(crate) const fn expects_growth(self) -> bool {
        self.0 & (Self::GROWABLE | Self::GROWTH_CANDIDATE) != 0
    }

    #[inline]
    pub(crate) const fn with_growth_candidate(self) -> Self {
        Self(self.0 | Self::GROWTH_CANDIDATE)
    }

    #[inline]
    pub(crate) const fn kind(self) -> JsStringKind {
        if self.is_static() {
            JsStringKind::Static
        } else if self.0 & Self::SLICE != 0 {
            JsStringKind::Slice
        } else if self.0 & Self::GROWABLE != 0 {
            JsStringKind::Growable
        } else if self.0 & Self::UTF16 != 0 {
            JsStringKind::Utf16Sequence
        } else {
            JsStringKind::Latin1Sequence
        }
    }

    /// Reconstructs the view from a pointer to this string's code units.
    ///
    /// # Safety
    /// The data must be aligned and valid for reads of the length and encoding
    /// described by this header, and remain live and immutable for `'a`.
    #[inline]
    pub(crate) const unsafe fn view<'a>(self, data: *const u8) -> JsStr<'a> {
        if self.0 & Self::UTF16 == 0 {
            // SAFETY: The caller guarantees valid Latin1 storage for this header.
            JsStr::latin1(unsafe { std::slice::from_raw_parts(data, self.len()) })
        } else {
            // SAFETY: The caller guarantees valid UTF-16 storage for this header.
            JsStr::utf16(unsafe { std::slice::from_raw_parts(data.cast(), self.len()) })
        }
    }
}

/// The common prefix of the reference-counted storage kinds.
#[repr(C, align(8))]
pub(crate) struct HeapHeader {
    header: StringHeader,
    pub(crate) refcount: Cell<usize>,
}

impl HeapHeader {
    #[inline]
    const fn new(header: StringHeader) -> Self {
        Self {
            header,
            refcount: Cell::new(1),
        }
    }
}

static_assertions::assert_eq_size!(SequenceString<crate::Latin1>, HeapHeader);
static_assertions::assert_eq_size!(SequenceString<crate::Utf16>, HeapHeader);
#[cfg(target_pointer_width = "64")]
static_assertions::assert_eq_size!(HeapHeader, [u8; 16]);
#[cfg(target_pointer_width = "64")]
static_assertions::assert_eq_size!(SliceString, [u8; 32]);
