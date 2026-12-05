//! Auxiliary storage in the same arena slot as a GC box. The box and the storage have
//! independent lifetimes: moving the storage owner out of the box does not move its bytes.

use std::{
    cell::Cell,
    marker::PhantomData,
    mem::MaybeUninit,
    ptr::{self, NonNull},
    rc::Rc,
};

use crate::{Allocator, GcBox, GcErasedPointer, Trace, internals::DropStorage, raw};

#[repr(C)]
pub(crate) struct ExtendedBox<T: Trace + 'static, S> {
    head: GcBox<T>,
    tail: Tail<S>,
}

#[repr(C)]
struct Tail<S> {
    // Zero means the lease was dropped. Otherwise this is the offset back to the box,
    // with its low bit set once the box is dropped. Every arena box is 8-byte aligned.
    owner: Cell<usize>,
    value: MaybeUninit<S>,
}

impl<T: Trace + 'static, S: 'static> ExtendedBox<T, S> {
    #[inline]
    pub(crate) fn allocate(
        value: T,
        count: usize,
    ) -> Result<(NonNull<GcBox<T>>, TrailingStorage<S>), T> {
        let offset = std::mem::offset_of!(Self, tail);
        let storage_offset = offset + std::mem::offset_of!(Tail<S>, value);
        let size = storage_offset.saturating_add(size_of::<S>().saturating_mul(count));
        if count == 0 || size > raw::MAX_BYTES || align_of::<Self>() > crate::arena::BOX_ALIGNMENT {
            return Err(value);
        }

        // The owner word aligns the tail, so its offset leaves the low bit available.
        debug_assert!(offset > 0 && offset & 1 == 0);
        // Like raw property blocks, the trailing bytes do not spend the tracing budget.
        let slot = Allocator::alloc_arena_slot(
            size.div_ceil(crate::arena::BOX_ALIGNMENT),
            size_of::<GcBox<T>>(),
        );
        let allocation = slot.cast::<Self>().as_ptr();
        // SAFETY: The arena slot fits Self. The head and tail are separately initialized,
        // and neither write can invoke the collector.
        unsafe {
            ptr::addr_of_mut!((*allocation).head).write(GcBox::new_extended::<S>(value));
            let tail = NonNull::new_unchecked(ptr::addr_of_mut!((*allocation).tail));
            tail.as_ptr().write(Tail {
                owner: Cell::new(offset),
                value: MaybeUninit::uninit(),
            });
            Ok((
                slot.cast(),
                TrailingStorage {
                    tail,
                    marker: PhantomData,
                },
            ))
        }
    }

    /// Drops the head and reports whether the whole slot can go back to the arena.
    pub(crate) unsafe fn drop_head(node: GcErasedPointer) -> DropStorage {
        let allocation = node.cast::<Self>().as_ptr();
        // SAFETY: This vtable is only installed in an initialized ExtendedBox<T, S>.
        // Drop only the head. A lease may still use the disjoint tail.
        unsafe {
            ptr::drop_in_place(ptr::addr_of_mut!((*allocation).head));
            let owner = &*ptr::addr_of!((*allocation).tail.owner);
            let state = owner.get();
            if state == 0 {
                return DropStorage::Release;
            }
            owner.set(state | 1);
        }
        DropStorage::Leased
    }
}

/// An exclusive lease for uninitialized bytes stored after an arena GC box.
///
/// The lease can outlive the box, and retains the same address when moved. Dropping the
/// lease releases its bytes without dropping their contents.
#[derive(Debug)]
pub struct TrailingStorage<S> {
    tail: NonNull<Tail<S>>,
    marker: PhantomData<Rc<S>>,
}

impl<S> TrailingStorage<S> {
    /// Transfers the lease to a pointer to its bytes.
    #[inline]
    #[must_use]
    pub fn into_raw(self) -> NonNull<MaybeUninit<S>> {
        // SAFETY: The tail is allocated for the lifetime of the lease.
        let ptr = unsafe { NonNull::new_unchecked(ptr::addr_of_mut!((*self.tail.as_ptr()).value)) };
        std::mem::forget(self);
        ptr
    }

    /// Reconstructs a lease from its raw pointer.
    ///
    /// # Safety
    ///
    /// The pointer must come from [`Self::into_raw`] on this thread and may be converted back
    /// only once. Any references to its bytes must expire before the lease is dropped.
    #[inline]
    #[must_use]
    pub unsafe fn from_raw(ptr: NonNull<MaybeUninit<S>>) -> Self {
        Self {
            // SAFETY: The caller obtained this pointer from `into_raw` of a live lease.
            tail: unsafe { ptr.cast::<u8>().sub(std::mem::offset_of!(Tail<S>, value)) }.cast(),
            marker: PhantomData,
        }
    }
}

impl<S> Drop for TrailingStorage<S> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: The lease keeps its tail allocated. Only the owner word is borrowed here,
        // so it is valid even when the tail's value is uninitialized.
        let owner = unsafe { &*ptr::addr_of!((*self.tail.as_ptr()).owner) };
        let state = owner.replace(0);
        if state & 1 != 0 {
            // SAFETY: The recorded offset goes back to the start of the same arena slot.
            // The head was already dropped and this is the last lease.
            let slot = unsafe { self.tail.cast::<u8>().sub(state & !1) };
            // SAFETY: Neither part of the slot is in use now.
            unsafe { raw::defer_box_release(slot) };
        }
    }
}
