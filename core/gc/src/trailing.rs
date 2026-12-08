//! Auxiliary storage in the same arena slot as a GC box. The box and the storage have
//! independent lifetimes: moving the storage owner out of the box does not move its bytes.

use std::{cell::Cell, marker::PhantomData, mem::MaybeUninit, ptr::NonNull, rc::Rc};

use crate::{Allocator, GcBox, GcErasedPointer, Trace, arena, internals::DropStorage, raw};

/// Byte offset of the 8-byte-aligned trailing payload from the start of the arena slot.
pub(crate) const fn payload_offset<T: Trace + 'static>() -> usize {
    let min_end = size_of::<GcBox<T>>() + size_of::<Cell<usize>>();
    min_end.next_multiple_of(arena::BOX_ALIGNMENT)
}

/// Byte offset of the `owner` header word from the start of the arena slot.
///
/// Always sits immediately before the payload (`payload_offset::<T>() - size_of::<Cell<usize>>()`),
/// aligned to `align_of::<Cell<usize>>()`, disjoint from `GcBox<T>`, non-zero, and even so its
/// low bit is free to record that the GC box head has been dropped.
pub(crate) const fn owner_offset<T: Trace + 'static>() -> usize {
    payload_offset::<T>() - size_of::<Cell<usize>>()
}

/// Releases an extended box slot whose head value was already dropped, or marks the head
/// dropped if a trailing-storage lease is still alive.
///
/// # Safety
///
/// `node` must point to an extended arena box whose value has already been dropped once,
/// and `owner_offset` must be its `owner_offset::<T>()`.
#[inline]
pub(crate) unsafe fn release_dropped_head(
    node: GcErasedPointer,
    owner_offset: usize,
) -> DropStorage {
    // SAFETY: The owner word sits at `owner_offset`, is still initialized, and is disjoint
    // from any live trailing payload.
    unsafe {
        let owner = &*node
            .cast::<u8>()
            .byte_add(owner_offset)
            .cast::<Cell<usize>>()
            .as_ptr();
        let state = owner.get();
        if state == 0 {
            return DropStorage::Release;
        }
        owner.set(state | 1);
    }
    DropStorage::Leased
}

/// Releases an extended box slot whose head value was already dropped, given its own trailing
/// payload pointer (`own_payload`), or marks the head dropped if a trailing-storage lease is
/// still alive.
///
/// # Safety
///
/// `own_payload` must be the exact trailing payload pointer of an extended arena box whose value
/// has already been dropped once during GC sweep.
#[doc(hidden)]
#[inline]
#[must_use]
pub unsafe fn release_dropped_head_from_payload(own_payload: NonNull<u8>) -> DropStorage {
    // SAFETY: The owner word sits immediately before `own_payload` (`owner_offset =
    // payload_offset - size_of::<Cell<usize>>()`), is still initialized, and is disjoint from any
    // live trailing payload.
    unsafe {
        let owner = &*own_payload
            .byte_sub(size_of::<Cell<usize>>())
            .cast::<Cell<usize>>()
            .as_ptr();
        let state = owner.get();
        if state == 0 {
            return DropStorage::Release;
        }
        owner.set(state | 1);
    }
    DropStorage::Leased
}

pub(crate) struct ExtendedBox<T: Trace + 'static>(PhantomData<T>);

impl<T: Trace + 'static> ExtendedBox<T> {
    /// Whether `T` plus `bytes` of 8-byte-aligned trailing storage fits in a single arena slot.
    #[inline]
    pub(crate) const fn fits_bytes(bytes: usize) -> bool {
        if align_of::<GcBox<T>>() > arena::BOX_ALIGNMENT {
            return false;
        }
        let Some(size) = payload_offset::<T>().checked_add(bytes) else {
            return false;
        };
        size <= raw::MAX_BYTES
    }

    /// Allocates an extended arena slot with initialized GC header and trailing owner word,
    /// returning `(box_ptr, uninit_value_ptr, trailing_lease)` without capturing values in a
    /// closure across `alloc_arena_slot`.
    ///
    /// # Safety
    ///
    /// - [`Self::fits_bytes`]`(bytes)` must be `true`.
    /// - The caller must completely initialize `*uninit_value_ptr` before panicking or triggering
    ///   garbage collection.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn allocate_bytes_uninit(
        bytes: usize,
        non_resurrecting: bool,
    ) -> (NonNull<GcBox<T>>, *mut T, RawTrailingStorage) {
        debug_assert!(Self::fits_bytes(bytes));
        let payload_off = payload_offset::<T>();
        let owner_off = owner_offset::<T>();
        let size = payload_off + bytes;

        debug_assert!(owner_off >= size_of::<GcBox<T>>());
        debug_assert!(owner_off > 0 && owner_off & 1 == 0);
        debug_assert!(owner_off.is_multiple_of(align_of::<Cell<usize>>()));
        debug_assert!(payload_off.is_multiple_of(arena::BOX_ALIGNMENT));

        let can_resurrect = !non_resurrecting && T::needs_finalize_resurrection_check();
        // Like raw property blocks, the trailing bytes do not spend the tracing budget.
        let slot = Allocator::alloc_arena_slot(
            size.div_ceil(arena::BOX_ALIGNMENT),
            size_of::<GcBox<T>>(),
            can_resurrect,
        );
        // SAFETY: The arena slot has at least `size` bytes, aligned to `BOX_ALIGNMENT`.
        // The head, owner word, and payload are disjoint.
        unsafe {
            let head = slot.cast::<GcBox<T>>();
            let value_ptr = GcBox::write_header_in_extended(head, non_resurrecting);
            let owner_ptr = slot.byte_add(owner_off).cast::<Cell<usize>>();
            owner_ptr.as_ptr().write(Cell::new(owner_off));
            let payload = slot.byte_add(payload_off);
            (
                head,
                value_ptr,
                RawTrailingStorage {
                    payload,
                    marker: PhantomData,
                },
            )
        }
    }

    /// Allocates a non-resurrecting extended arena slot whose GC vtable function pointers are
    /// shared with `C` while retaining `T`'s own [`TypeId`](std::any::TypeId).
    ///
    /// # Safety
    ///
    /// - [`Self::fits_bytes`]`(bytes)` must be `true`.
    /// - `GcBox<T>` must have identical layout, trailing offsets, and GC trace/finalize/drop
    ///   semantics to `GcBox<C>`, and must be non-resurrecting.
    /// - The caller must completely initialize `*uninit_value_ptr` before panicking or triggering
    ///   garbage collection.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn allocate_bytes_uninit_canonical<C: Trace + 'static>(
        bytes: usize,
    ) -> (NonNull<GcBox<T>>, *mut T, RawTrailingStorage) {
        debug_assert!(Self::fits_bytes(bytes));
        let payload_off = payload_offset::<T>();
        let owner_off = owner_offset::<T>();
        let size = payload_off + bytes;

        let slot = Allocator::alloc_arena_slot(
            size.div_ceil(arena::BOX_ALIGNMENT),
            size_of::<GcBox<T>>(),
            false,
        );
        // SAFETY: The arena slot has at least `size` bytes, aligned to `BOX_ALIGNMENT`.
        // The head, owner word, and payload are disjoint.
        unsafe {
            let head = slot.cast::<GcBox<T>>();
            let value_ptr = GcBox::write_header_in_extended_canonical::<C>(head);
            let owner_ptr = slot.byte_add(owner_off).cast::<Cell<usize>>();
            owner_ptr.as_ptr().write(Cell::new(owner_off));
            let payload = slot.byte_add(payload_off);
            (
                head,
                value_ptr,
                RawTrailingStorage {
                    payload,
                    marker: PhantomData,
                },
            )
        }
    }

    /// Allocates an extended arena slot and initializes `T` directly at its `*mut T` address.
    ///
    /// # Safety
    ///
    /// - [`Self::fits_bytes`]`(bytes)` must be `true`.
    /// - `init` must completely initialize `*dst` without panicking or triggering GC.
    #[inline]
    pub(crate) unsafe fn allocate_bytes_init(
        bytes: usize,
        non_resurrecting: bool,
        init: impl FnOnce(*mut T, RawTrailingStorage),
    ) -> NonNull<GcBox<T>> {
        // SAFETY: Forwarded to caller's contract.
        unsafe {
            let (head, value_ptr, slots) = Self::allocate_bytes_uninit(bytes, non_resurrecting);
            init(value_ptr, slots);
            head
        }
    }

    /// Allocates an extended arena slot and constructs `T` in place with its trailing lease.
    ///
    /// # Safety
    ///
    /// - [`Self::fits_bytes`]`(bytes)` must be `true`.
    /// - `build` must not panic or trigger garbage collection.
    #[inline]
    pub(crate) unsafe fn allocate_bytes_in_place(
        bytes: usize,
        non_resurrecting: bool,
        build: impl FnOnce(RawTrailingStorage) -> T,
    ) -> NonNull<GcBox<T>> {
        // SAFETY: Forwarded to caller's contract.
        unsafe {
            Self::allocate_bytes_init(bytes, non_resurrecting, move |dst, slots| {
                dst.write(build(slots));
            })
        }
    }

    #[inline]
    pub(crate) fn allocate_bytes(
        value: T,
        bytes: usize,
        non_resurrecting: bool,
    ) -> Result<(NonNull<GcBox<T>>, RawTrailingStorage), T> {
        if !Self::fits_bytes(bytes) {
            return Err(value);
        }
        let payload_off = payload_offset::<T>();
        let owner_off = owner_offset::<T>();
        let size = payload_off + bytes;

        debug_assert!(owner_off >= size_of::<GcBox<T>>());
        debug_assert!(owner_off > 0 && owner_off & 1 == 0);
        debug_assert!(owner_off.is_multiple_of(align_of::<Cell<usize>>()));
        debug_assert!(payload_off.is_multiple_of(arena::BOX_ALIGNMENT));

        let can_resurrect = !non_resurrecting && T::needs_finalize_resurrection_check();
        // Like raw property blocks, the trailing bytes do not spend the tracing budget.
        let slot = Allocator::alloc_arena_slot(
            size.div_ceil(arena::BOX_ALIGNMENT),
            size_of::<GcBox<T>>(),
            can_resurrect,
        );
        // SAFETY: The arena slot has at least `size` bytes, aligned to `BOX_ALIGNMENT`.
        // The head, owner word, and payload are disjoint, and none of these writes can invoke
        // the collector.
        unsafe {
            let head = slot.cast::<GcBox<T>>();
            GcBox::write_in_extended(head, non_resurrecting, value);
            let owner_ptr = slot.byte_add(owner_off).cast::<Cell<usize>>();
            owner_ptr.as_ptr().write(Cell::new(owner_off));
            let payload = slot.byte_add(payload_off);
            Ok((
                head,
                RawTrailingStorage {
                    payload,
                    marker: PhantomData,
                },
            ))
        }
    }

    #[inline]
    pub(crate) fn allocate<S: 'static>(
        value: T,
    ) -> Result<(NonNull<GcBox<T>>, TrailingStorage<S>), T> {
        if align_of::<S>() > arena::BOX_ALIGNMENT {
            return Err(value);
        }
        Self::allocate_bytes(value, size_of::<S>(), false).map(|(head, raw)| {
            (
                head,
                TrailingStorage {
                    raw,
                    marker: PhantomData,
                },
            )
        })
    }
}

/// An exclusive lease for uninitialized 8-byte-aligned bytes stored after an arena GC box.
///
/// The lease can outlive the box, and retains the same address when moved. Dropping the
/// lease releases its bytes without dropping their contents.
#[derive(Debug)]
pub struct RawTrailingStorage {
    payload: NonNull<u8>,
    marker: PhantomData<Rc<u8>>,
}

impl RawTrailingStorage {
    /// Transfers the lease to a pointer to its 8-byte-aligned payload bytes.
    #[inline]
    #[must_use]
    pub fn into_raw(self) -> NonNull<u8> {
        let ptr = self.payload;
        std::mem::forget(self);
        ptr
    }

    /// Reconstructs a lease from its raw payload pointer.
    ///
    /// # Safety
    ///
    /// The pointer must come from [`Self::into_raw`] on this thread and may be converted back
    /// only once. Any references to its bytes must expire before the lease is dropped.
    #[inline]
    #[must_use]
    pub const unsafe fn from_raw(payload: NonNull<u8>) -> Self {
        Self {
            payload,
            marker: PhantomData,
        }
    }
    /// Releases an inline trailing lease if its owning box head has not already dropped.
    ///
    /// Returns `0` when the fast path completed (the common case during sweep), or the non-zero
    /// deferred `state` word that the caller must pass to [`Self::finish_deferred_release`].
    ///
    /// # Safety
    ///
    /// `payload` must come from [`Self::into_raw`] on this thread and must not be released again.
    #[doc(hidden)]
    #[must_use]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub unsafe fn try_release_raw_fast(payload: NonNull<u8>) -> usize {
        // SAFETY: The lease keeps its owner word and trailing bytes allocated.
        let owner_ptr = unsafe { payload.byte_sub(size_of::<Cell<usize>>()) };
        // SAFETY: Only the owner word is borrowed here, disjoint from the box head and payload.
        let owner = unsafe { &*owner_ptr.cast::<Cell<usize>>().as_ptr() };
        let state = owner.replace(0);
        if state & 1 == 0 { 0 } else { state }
    }

    /// Completes a deferred slot release after [`Self::try_release_raw_fast`] returned non-zero.
    ///
    /// # Safety
    ///
    /// `payload` and `state` must come from a preceding [`Self::try_release_raw_fast`] call that
    /// returned a non-zero `state`.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub unsafe fn finish_deferred_release(payload: NonNull<u8>, state: usize) {
        // SAFETY: Same owner_ptr as `try_release_raw_fast`.
        let owner_ptr = unsafe { payload.byte_sub(size_of::<Cell<usize>>()) };
        // SAFETY: The head was already dropped and this is the last lease.
        unsafe { release_deferred_slot(owner_ptr, state) };
    }
}

#[cold]
#[inline(never)]
unsafe fn release_deferred_slot(owner_ptr: NonNull<u8>, state: usize) {
    // SAFETY: The recorded offset goes back to the start of the same arena slot.
    // The head was already dropped and this is the last lease.
    let slot = unsafe { owner_ptr.byte_sub(state & !1) };
    // SAFETY: Neither part of the slot is in use now.
    unsafe { raw::defer_box_release(slot) };
}

impl Drop for RawTrailingStorage {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: The lease owns `self.payload` and drops once.
        let deferred = unsafe { Self::try_release_raw_fast(self.payload) };
        if deferred != 0 {
            // SAFETY: `deferred` came from `try_release_raw_fast`.
            unsafe { Self::finish_deferred_release(self.payload, deferred) };
        }
    }
}

/// An exclusive lease for uninitialized bytes stored after an arena GC box.
///
/// The lease can outlive the box, and retains the same address when moved. Dropping the
/// lease releases its bytes without dropping their contents.
#[derive(Debug)]
pub struct TrailingStorage<S> {
    raw: RawTrailingStorage,
    marker: PhantomData<Rc<S>>,
}

impl<S> TrailingStorage<S> {
    /// Transfers the lease to a pointer to its bytes.
    #[inline]
    #[must_use]
    pub fn into_raw(self) -> NonNull<MaybeUninit<S>> {
        self.raw.into_raw().cast()
    }

    /// Reconstructs a lease from its raw pointer.
    ///
    /// # Safety
    ///
    /// The pointer must come from [`Self::into_raw`] on this thread and may be converted back
    /// only once. Any references to its bytes must expire before the lease is dropped.
    #[inline]
    #[must_use]
    pub const unsafe fn from_raw(ptr: NonNull<MaybeUninit<S>>) -> Self {
        Self {
            // SAFETY: Forwarded to caller's contract.
            raw: unsafe { RawTrailingStorage::from_raw(ptr.cast()) },
            marker: PhantomData,
        }
    }
}
