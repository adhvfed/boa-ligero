use super::StringHeader;
use crate::{JsStr, JsStrVariant, JsStringKind};
use std::hash::{Hash, Hasher};

/// A string backed by immutable data with a static lifetime.
#[derive(Debug, Clone, Copy)]
#[repr(C, align(8))]
pub struct StaticString {
    header: StringHeader,
    pub(crate) data: *const u8,
    pub(crate) str: JsStr<'static>,
}

// SAFETY: `data` points into the immutable `'static` slice owned by `str`.
unsafe impl Sync for StaticString {}

// SAFETY: `data` points into the immutable `'static` slice owned by `str`.
unsafe impl Send for StaticString {}

impl StaticString {
    /// Create a new static string.
    #[must_use]
    pub const fn new(str: JsStr<'static>) -> Self {
        let data = match str.variant() {
            JsStrVariant::Latin1(bytes) => bytes.as_ptr(),
            JsStrVariant::Utf16(units) => units.as_ptr().cast(),
        };
        Self {
            header: StringHeader::new(str.len(), JsStringKind::Static, str.is_latin1()),
            data,
            str,
        }
    }

    /// Create a new canonical interned static string.
    ///
    /// Callers must guarantee that no two distinct `StaticString` instances
    /// marked `INTERNED` ever hold equal code unit sequences.
    #[must_use]
    pub(crate) const fn new_interned(str: JsStr<'static>) -> Self {
        let data = match str.variant() {
            JsStrVariant::Latin1(bytes) => bytes.as_ptr(),
            JsStrVariant::Utf16(units) => units.as_ptr().cast(),
        };
        Self {
            header: StringHeader::new_interned(str.len(), str.is_latin1()),
            data,
            str,
        }
    }

    /// Marks a canonical static string as `INTERNED`.
    #[must_use]
    pub(crate) const fn into_interned(self) -> Self {
        Self {
            header: StringHeader::new_interned(self.str.len(), self.str.is_latin1()),
            data: self.data,
            str: self.str,
        }
    }
}

impl Hash for StaticString {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.str.hash(state);
    }
}

impl PartialEq for StaticString {
    fn eq(&self, other: &Self) -> bool {
        self.str == other.str
    }
}

impl Eq for StaticString {}

impl std::borrow::Borrow<JsStr<'static>> for &'static StaticString {
    fn borrow(&self) -> &JsStr<'static> {
        &self.str
    }
}
