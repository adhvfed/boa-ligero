use super::{HeapHeader, StringHeader};
use crate::alloc_overflow;
use crate::r#type::InternalStringType;
use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::marker::PhantomData;
use std::ptr::{self, NonNull};

/// An allocation header followed by contiguous `T::Byte` code units.
#[repr(C, align(8))]
pub(crate) struct SequenceString<T: InternalStringType> {
    header: HeapHeader,
    marker: PhantomData<T>,
}

impl<T: InternalStringType> SequenceString<T> {
    const ALIGN: usize = align_of::<Self>();
    const UNIT_SIZE: usize = size_of::<T::Byte>();
    const MAX_CAP: usize =
        ((isize::MAX as usize & !(Self::ALIGN - 1)) - size_of::<Self>()) / Self::UNIT_SIZE;

    #[inline]
    pub(crate) fn new(len: usize) -> Self {
        Self {
            header: HeapHeader::new(StringHeader::new(len, T::KIND, Self::UNIT_SIZE == 1)),
            marker: PhantomData,
        }
    }

    /// Exact allocation layout used by both sequences and builders.
    #[inline]
    pub(crate) fn layout(cap: usize) -> Layout {
        if cap > Self::MAX_CAP {
            alloc_overflow();
        }
        // SAFETY: The capacity check bounds the padded size by isize::MAX.
        unsafe { Self::layout_unchecked(cap) }
    }

    /// # Safety
    /// The padded allocation size for `cap` must fit in an `isize`.
    #[inline]
    unsafe fn layout_unchecked(cap: usize) -> Layout {
        let size = (size_of::<Self>() + cap * Self::UNIT_SIZE).next_multiple_of(Self::ALIGN);
        // SAFETY: The caller bounds the size, and ALIGN is the alignment of Self.
        unsafe { Layout::from_size_align_unchecked(size, Self::ALIGN) }
    }

    /// Allocates a sequence with room for `len` code units.
    #[inline]
    pub(crate) fn allocate(len: usize) -> NonNull<Self> {
        let header = Self::new(len);
        let layout = Self::layout(len);
        // SAFETY: The fixed header makes this layout non-zero.
        let ptr = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(ptr) else {
            handle_alloc_error(layout);
        };
        let ptr = ptr.cast::<Self>();
        // SAFETY: The allocation is aligned and large enough for the header.
        unsafe { ptr.as_ptr().write(header) };
        ptr
    }

    #[inline]
    pub(crate) fn from_slice(units: &[T::Byte]) -> NonNull<Self> {
        let ptr = Self::allocate(units.len());
        // SAFETY: The new allocation is disjoint from units and has capacity
        // for every code unit in the slice.
        unsafe { ptr::copy_nonoverlapping(units.as_ptr(), Self::data(ptr), units.len()) };
        ptr
    }

    /// # Safety
    /// `ptr` must point to a live sequence allocation, and the caller must own
    /// its final reference. `len` must be the length used for its layout.
    #[inline]
    pub(crate) unsafe fn deallocate(ptr: NonNull<Self>, len: usize) {
        // SAFETY: The caller provides the length used to allocate this sequence.
        let layout = unsafe { Self::layout_unchecked(len) };
        // SAFETY: The caller owns the allocation and supplies its original layout.
        unsafe { dealloc(ptr.as_ptr().cast(), layout) };
    }

    /// # Safety
    /// `ptr` must point to the start of a sequence allocation.
    #[inline]
    pub(crate) const unsafe fn data(ptr: NonNull<Self>) -> *mut T::Byte {
        // SAFETY: The header fits in the allocation. The bytes after it are
        // aligned for both Latin1 and UTF-16 code units.
        unsafe { ptr.as_ptr().add(1).cast() }
    }
}
