use super::{HeapHeader, StringHeader};
use crate::{JsStr, JsStrVariant, JsString, JsStringKind};
use std::{
    alloc::Layout,
    cell::{Cell, UnsafeCell},
    mem::MaybeUninit,
    ptr,
    rc::Rc,
};

/// An immutable string range in an allocation with room to grow at either end.
/// Older ranges retain their addresses and lengths when the buffer grows.
#[repr(C, align(8))]
pub(crate) struct GrowableString {
    header: HeapHeader,
    pub(crate) start: usize,
    backing: Backing,
    // The JIT cannot depend on the layouts of Backing, Rc, or Box. Both
    // pointers refer into immutable allocations owned by the Latin1 Rc.
    // The end Cell is shared by every range, even after a prepend.
    pub(crate) latin1_data: *mut u8,
    pub(crate) latin1_end: *const Cell<usize>,
    pub(crate) latin1_capacity: usize,
}

#[derive(Clone)]
enum Backing {
    Latin1(Rc<Buffer<u8>>),
    Utf16(Rc<Buffer<u16>>),
}

struct Buffer<T> {
    units: Box<[UnsafeCell<MaybeUninit<T>>]>,
    start: Cell<usize>,
    end: Cell<usize>,
}

enum CodeUnits<'a, T> {
    SameWidth(&'a [T]),
    WidenLatin1(&'a [u8]),
}

impl<T: Copy + From<u8>> CodeUnits<'_, T> {
    fn len(&self) -> usize {
        match self {
            Self::SameWidth(units) => units.len(),
            Self::WidenLatin1(units) => units.len(),
        }
    }

    /// # Safety
    /// `out` must point to a writable span for the whole input, disjoint from the input.
    unsafe fn write(self, out: *mut T) {
        match self {
            // SAFETY: The caller guarantees that these ranges are disjoint and valid.
            Self::SameWidth(units) => unsafe {
                ptr::copy_nonoverlapping(units.as_ptr(), out, units.len());
            },
            Self::WidenLatin1(units) => {
                for (i, unit) in units.iter().copied().enumerate() {
                    // SAFETY: Each index is within the destination range guaranteed by the caller.
                    unsafe { out.add(i).write(T::from(unit)) };
                }
            }
        }
    }
}

impl<T: Copy + From<u8>> Buffer<T> {
    fn new(capacity: usize, start: usize) -> Self {
        debug_assert!(start <= capacity);
        Self {
            units: std::iter::repeat_with(|| UnsafeCell::new(MaybeUninit::uninit()))
                .take(capacity)
                .collect(),
            start: Cell::new(start),
            end: Cell::new(start),
        }
    }

    fn data(&self) -> *mut T {
        UnsafeCell::raw_get(self.units.as_ptr()).cast()
    }

    fn try_append(&self, offset: usize, units: CodeUnits<'_, T>) -> Option<()> {
        if offset != self.end.get() {
            return None;
        }
        let end = offset.checked_add(units.len())?;
        if end > self.units.len() {
            return None;
        }
        // SAFETY: The new span is within the allocation and lies past the initialized end.
        // No existing string range or input can refer to those uninitialized code units.
        unsafe { units.write(self.data().add(offset)) };
        self.end.set(end);
        Some(())
    }

    fn try_prepend(&self, offset: usize, units: CodeUnits<'_, T>) -> Option<usize> {
        if offset != self.start.get() {
            return None;
        }
        let start = offset.checked_sub(units.len())?;
        // SAFETY: The new span is within the allocation and lies before the initialized start.
        // No existing string range or input can refer to those uninitialized code units.
        unsafe { units.write(self.data().add(start)) };
        self.start.set(start);
        Some(start)
    }

    /// # Safety
    /// The range must belong to the initialized portion of the buffer.
    unsafe fn view(&self, start: usize, length: usize) -> &[T] {
        debug_assert!(start >= self.start.get() && start + length <= self.end.get());
        // SAFETY: The caller guarantees initialized code units. The allocation is fixed,
        // and `try_append`/`try_prepend` only write outside all initialized ranges.
        unsafe { std::slice::from_raw_parts(self.data().add(start), length) }
    }
}

fn utf16_units(value: JsStr<'_>) -> CodeUnits<'_, u16> {
    match value.variant() {
        JsStrVariant::Latin1(bytes) => CodeUnits::WidenLatin1(bytes),
        JsStrVariant::Utf16(units) => CodeUnits::SameWidth(units),
    }
}

impl GrowableString {
    fn into_string(backing: Backing, start: usize, length: usize) -> JsString {
        let latin1 = matches!(backing, Backing::Latin1(_));
        let (latin1_data, latin1_end, latin1_capacity) = match &backing {
            Backing::Latin1(buffer) => (
                buffer.data(),
                ptr::from_ref(&buffer.end),
                buffer.units.len(),
            ),
            Backing::Utf16(_) => (ptr::null_mut(), ptr::null(), 0),
        };
        let string = Box::new(Self {
            header: HeapHeader::new(StringHeader::new(length, JsStringKind::Growable, latin1)),
            start,
            backing,
            latin1_data,
            latin1_end,
            latin1_capacity,
        });
        JsString {
            ptr: ptr::NonNull::from(Box::leak(string)).cast(),
        }
    }

    pub(crate) fn concat(left: JsStr<'_>, right: JsStr<'_>) -> Option<JsString> {
        const MAX_HEADROOM_BYTES: usize = 1 << 20;

        let length = left.len().checked_add(right.len())?;
        let bytes_per_unit = if left.is_latin1() && right.is_latin1() {
            1
        } else {
            size_of::<u16>()
        };
        let headroom = length.min(MAX_HEADROOM_BYTES / bytes_per_unit);
        let capacity = length.checked_add(headroom)?;
        let start = (capacity - length) / 2;
        let right_start = start + left.len();
        let backing = if let (Some(left), Some(right)) = (left.as_latin1(), right.as_latin1()) {
            Layout::array::<u8>(capacity).ok()?;
            let buffer = Buffer::new(capacity, start);
            buffer.try_append(start, CodeUnits::SameWidth(left))?;
            buffer.try_append(right_start, CodeUnits::SameWidth(right))?;
            Backing::Latin1(Rc::new(buffer))
        } else {
            Layout::array::<u16>(capacity).ok()?;
            let buffer = Buffer::new(capacity, start);
            buffer.try_append(start, utf16_units(left))?;
            buffer.try_append(right_start, utf16_units(right))?;
            Backing::Utf16(Rc::new(buffer))
        };
        Some(Self::into_string(backing, start, length))
    }

    fn extend_backing(&self, piece: JsStr<'_>) -> Option<usize> {
        let length = self.header.header.len();
        let end = self.start + length;
        match &self.backing {
            Backing::Latin1(buffer) => {
                buffer.try_append(end, CodeUnits::SameWidth(piece.as_latin1()?))?;
            }
            Backing::Utf16(buffer) => buffer.try_append(end, utf16_units(piece))?,
        }
        Some(length + piece.len())
    }

    pub(crate) fn try_append(&self, piece: JsStr<'_>) -> Option<JsString> {
        let length = self.extend_backing(piece)?;
        Some(Self::into_string(self.backing.clone(), self.start, length))
    }

    pub(crate) fn append_unique(&mut self, piece: JsStr<'_>) -> bool {
        let Some(length) = self.extend_backing(piece) else {
            return false;
        };
        self.header.header = StringHeader::new(
            length,
            JsStringKind::Growable,
            matches!(self.backing, Backing::Latin1(_)),
        );
        true
    }

    pub(crate) fn try_prepend(&self, piece: JsStr<'_>) -> Option<JsString> {
        let start = match &self.backing {
            Backing::Latin1(buffer) => {
                buffer.try_prepend(self.start, CodeUnits::SameWidth(piece.as_latin1()?))?
            }
            Backing::Utf16(buffer) => buffer.try_prepend(self.start, utf16_units(piece))?,
        };
        let length = self.header.header.len() + piece.len();
        Some(Self::into_string(self.backing.clone(), start, length))
    }

    pub(crate) fn as_str(&self) -> JsStr<'_> {
        let length = self.header.header.len();
        // SAFETY: Construction initializes the range before exposing the string, and the
        // buffer only grows outside its initialized portions.
        unsafe {
            match &self.backing {
                Backing::Latin1(buffer) => JsStr::latin1(buffer.view(self.start, length)),
                Backing::Utf16(buffer) => JsStr::utf16(buffer.view(self.start, length)),
            }
        }
    }
}
