use super::{HeapHeader, StringHeader};
use crate::{JsStr, JsStrVariant, JsString, JsStringKind};

/// A view into an existing string, which keeps the backing allocation alive.
#[repr(C, align(8))]
pub(crate) struct SliceString {
    header: HeapHeader,
    data: *const u8,
    owned: JsString,
}

impl SliceString {
    /// # Safety
    /// The bounds must satisfy `start <= end <= owned.len()`.
    #[inline]
    pub(crate) unsafe fn new(owned: &JsString, start: usize, end: usize) -> Self {
        // SAFETY: The caller guarantees both bounds.
        let view = unsafe { owned.as_str().get_unchecked(start..end) };
        let data = match view.variant() {
            JsStrVariant::Latin1(bytes) => bytes.as_ptr(),
            JsStrVariant::Utf16(units) => units.as_ptr().cast(),
        };
        Self {
            header: HeapHeader::new(StringHeader::new(
                view.len(),
                JsStringKind::Slice,
                view.is_latin1(),
            )),
            data,
            owned: owned.clone(),
        }
    }

    #[inline]
    pub(crate) fn as_str(&self) -> JsStr<'_> {
        // SAFETY: The data and header describe the same range, and self.owned
        // keeps the data live for the lifetime of this borrow.
        unsafe { self.header.header.view(self.data) }
    }

    #[inline]
    pub(crate) fn owned(&self) -> &JsString {
        &self.owned
    }
}
