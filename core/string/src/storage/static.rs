use super::StringHeader;
use crate::{JsStr, JsStringKind};
use std::hash::{Hash, Hasher};

/// A string backed by immutable data with a static lifetime.
#[derive(Debug, Clone, Copy)]
#[repr(C, align(8))]
pub struct StaticString {
    header: StringHeader,
    pub(crate) str: JsStr<'static>,
}

impl StaticString {
    /// Create a new static string.
    #[must_use]
    pub const fn new(str: JsStr<'static>) -> Self {
        Self {
            header: StringHeader::new(str.len(), JsStringKind::Static, str.is_latin1()),
            str,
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
