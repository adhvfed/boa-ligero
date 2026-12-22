use std::any::TypeId;

use crate::{GcBox, GcErasedPointer, Trace, Tracer};

// Workaround: https://users.rust-lang.org/t/custom-vtables-with-integers/78508
#[inline]
pub(crate) fn vtable_of<T: Trace + 'static>() -> &'static VTable {
    if T::needs_finalize_resurrection_check() {
        <T as HasVTable>::VTABLE
    } else {
        <T as HasVTable>::NON_RESURRECTING_VTABLE
    }
}

pub(crate) const fn vtable_of_non_resurrecting<T: Trace + 'static>() -> &'static VTable {
    <T as HasVTable>::NON_RESURRECTING_VTABLE
}

#[inline]
pub(crate) fn arena_vtable_of<T: Trace + 'static>() -> &'static VTable {
    if T::needs_finalize_resurrection_check() {
        <T as HasVTable>::ARENA_VTABLE
    } else {
        <T as HasVTable>::NON_RESURRECTING_ARENA_VTABLE
    }
}

pub(crate) const fn arena_vtable_of_non_resurrecting<T: Trace + 'static>() -> &'static VTable {
    <T as HasVTable>::NON_RESURRECTING_ARENA_VTABLE
}

#[inline]
pub(crate) fn extended_vtable_of<T: Trace + 'static>() -> &'static VTable {
    if T::needs_finalize_resurrection_check() {
        <T as HasVTable>::EXTENDED_VTABLE
    } else {
        <T as HasVTable>::NON_RESURRECTING_EXTENDED_VTABLE
    }
}

pub(crate) const fn extended_vtable_of_non_resurrecting<T: Trace + 'static>() -> &'static VTable {
    <T as HasVTable>::NON_RESURRECTING_EXTENDED_VTABLE
}

/// Returns a non-resurrecting extended vtable for `T` whose GC function pointers come from `C`
/// when `GcBox<T>` and `GcBox<C>` have identical size, alignment, and trailing offsets, keeping
/// `T`'s own [`TypeId`]. Falls back to `T`'s own vtable if layouts differ.
#[inline]
pub(crate) const fn extended_vtable_of_canonical<T: Trace + 'static, C: Trace + 'static>()
-> &'static VTable {
    if size_of::<GcBox<T>>() == size_of::<GcBox<C>>()
        && align_of::<GcBox<T>>() == align_of::<GcBox<C>>()
        && crate::trailing::payload_offset::<T>() == crate::trailing::payload_offset::<C>()
        && crate::trailing::owner_offset::<T>() == crate::trailing::owner_offset::<C>()
    {
        <T as HasCanonicalVTable<C>>::NON_RESURRECTING_EXTENDED_VTABLE
    } else {
        <T as HasVTable>::NON_RESURRECTING_EXTENDED_VTABLE
    }
}

/// Returns a non-resurrecting arena vtable for `T` whose GC function pointers come from `C`
/// when `GcBox<T>` and `GcBox<C>` have identical size and alignment, keeping `T`'s own [`TypeId`].
#[inline]
pub(crate) const fn arena_vtable_of_canonical<T: Trace + 'static, C: Trace + 'static>()
-> &'static VTable {
    if size_of::<GcBox<T>>() == size_of::<GcBox<C>>()
        && align_of::<GcBox<T>>() == align_of::<GcBox<C>>()
    {
        <T as HasCanonicalVTable<C>>::NON_RESURRECTING_ARENA_VTABLE
    } else {
        <T as HasVTable>::NON_RESURRECTING_ARENA_VTABLE
    }
}

trait HasVTable: Trace + Sized + 'static {
    const VTABLE: &'static VTable;
    const NON_RESURRECTING_VTABLE: &'static VTable;
    const ARENA_VTABLE: &'static VTable;
    const NON_RESURRECTING_ARENA_VTABLE: &'static VTable;
    const EXTENDED_VTABLE: &'static VTable;
    const NON_RESURRECTING_EXTENDED_VTABLE: &'static VTable;

    unsafe fn trace_fn(this: GcErasedPointer, tracer: &mut Tracer) {
        // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`,
        // and the implementor must ensure `trace_batch` is correctly implemented.
        unsafe {
            <Self as Trace>::trace_batch(this, tracer);
        }
    }

    unsafe fn trace_non_roots_fn(this: GcErasedPointer) {
        // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`.
        let value = unsafe { this.cast::<GcBox<Self>>().as_ref().value() };

        // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
        unsafe {
            Self::trace_non_roots(value);
        }
    }

    unsafe fn run_finalizer_fn(this: GcErasedPointer) {
        // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`.
        let value = unsafe { this.cast::<GcBox<Self>>().as_ref().value() };

        Self::run_finalizer(value);
    }

    unsafe fn finalize_and_drop_boxed_fn(
        this: GcErasedPointer,
        cascade: &crate::CascadeSink,
    ) -> DropStorage {
        // SAFETY: The caller ensures `this` is an unreachable boxed `GcBox<Self>` being finalized
        // and dropped during sweep (`!finalizer_safe()`), and its memory will be released via
        // `dealloc_boxed_fn`.
        unsafe {
            let value_ptr = GcBox::value_mut_ptr(this.cast::<GcBox<Self>>().as_ptr());
            Self::finalize_and_drop_in_sweep(value_ptr, cascade);
        }
        DropStorage::Boxed
    }

    unsafe fn finalize_and_drop_arena_fn(
        this: GcErasedPointer,
        cascade: &crate::CascadeSink,
    ) -> DropStorage {
        // SAFETY: The caller ensures `this` is an unreachable plain arena `GcBox<Self>` being
        // finalized and dropped during sweep (`!finalizer_safe()`).
        unsafe {
            let value_ptr = GcBox::value_mut_ptr(this.cast::<GcBox<Self>>().as_ptr());
            Self::finalize_and_drop_in_sweep(value_ptr, cascade);
        }
        DropStorage::Release
    }

    unsafe fn finalize_and_drop_arena_batch_fn(
        first_slot: *mut u8,
        stride: usize,
        dead_ntd: &mut [u64; 4],
        _leased: &mut [u64; 4],
        _leased_count: &mut u32,
        expected_vtable: *const VTable,
        cascade: &crate::CascadeSink,
    ) {
        for (w, word) in dead_ntd.iter_mut().enumerate() {
            let mut bits = *word;
            if bits == 0 {
                continue;
            }
            // SAFETY: Every set bit in `dead_ntd[w]` lies within this page's slots.
            let word_base = unsafe { first_slot.add((w << 6) * stride) };
            let mut remaining = 0u64;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                // SAFETY: Caller guarantees every set bit in `dead_ntd` is an unmarked dead box.
                let slot = unsafe { word_base.add(b * stride) };
                let node: GcErasedPointer =
                    unsafe { std::ptr::NonNull::new_unchecked(slot) }.cast();
                let vtable_ptr = unsafe { (*node.as_ptr()).vtable_ptr() };
                if !std::ptr::eq(vtable_ptr, expected_vtable) {
                    remaining |= 1u64 << b;
                    continue;
                }
                debug_assert!(unsafe { !(*node.as_ptr()).header.is_trivial_drop() });
                // SAFETY: `node` is an unreachable plain arena `GcBox<Self>` being swept while
                // `!finalizer_safe()`.
                unsafe {
                    let value_ptr = GcBox::value_mut_ptr(node.cast::<GcBox<Self>>().as_ptr());
                    Self::finalize_and_drop_in_sweep(value_ptr, cascade);
                }
            }
            *word = remaining;
        }
    }

    unsafe fn finalize_and_drop_extended_fn(
        this: GcErasedPointer,
        cascade: &crate::CascadeSink,
    ) -> DropStorage {
        // SAFETY: The caller ensures `this` is an unreachable extended arena `GcBox<Self>` being
        // finalized and dropped during sweep (`!finalizer_safe()`).
        unsafe {
            let value_ptr = GcBox::value_mut_ptr(this.cast::<GcBox<Self>>().as_ptr());
            let own_payload = this
                .cast::<u8>()
                .byte_add(crate::trailing::payload_offset::<Self>());
            Self::finalize_and_drop_extended_in_sweep(value_ptr, own_payload, cascade)
        }
    }

    unsafe fn finalize_and_drop_extended_batch_fn(
        first_slot: *mut u8,
        stride: usize,
        dead_ntd: &mut [u64; 4],
        leased: &mut [u64; 4],
        leased_count: &mut u32,
        expected_vtable: *const VTable,
        cascade: &crate::CascadeSink,
    ) {
        let payload_off = crate::trailing::payload_offset::<Self>();
        for w in 0..4 {
            let mut bits = dead_ntd[w];
            if bits == 0 {
                continue;
            }
            // SAFETY: Every set bit in `dead_ntd[w]` lies within this page's slots.
            let word_base = unsafe { first_slot.add((w << 6) * stride) };
            let mut remaining = 0u64;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                // SAFETY: Caller guarantees every set bit in `dead_ntd` is an unmarked dead box.
                let slot = unsafe { word_base.add(b * stride) };
                let node: GcErasedPointer =
                    unsafe { std::ptr::NonNull::new_unchecked(slot) }.cast();
                let vtable_ptr = unsafe { (*node.as_ptr()).vtable_ptr() };
                if !std::ptr::eq(vtable_ptr, expected_vtable) {
                    remaining |= 1u64 << b;
                    continue;
                }
                debug_assert!(unsafe { !(*node.as_ptr()).header.is_trivial_drop() });
                // SAFETY: `node` is an unreachable extended arena `GcBox<Self>` being swept while
                // `!finalizer_safe()`.
                let storage = unsafe {
                    let value_ptr = GcBox::value_mut_ptr(node.cast::<GcBox<Self>>().as_ptr());
                    let own_payload = node.cast::<u8>().byte_add(payload_off);
                    Self::finalize_and_drop_extended_in_sweep(value_ptr, own_payload, cascade)
                };
                debug_assert_ne!(storage, DropStorage::Boxed);
                if storage == DropStorage::Leased {
                    leased[w] |= 1u64 << b;
                    *leased_count += 1;
                }
            }
            dead_ntd[w] = remaining;
        }
    }

    unsafe fn drop_value_boxed_fn(this: GcErasedPointer) -> DropStorage {
        // SAFETY: The caller ensures `this` is an unreachable boxed `GcBox<Self>` whose value has
        // already been finalized while `!finalizer_safe()`.
        unsafe {
            let value_ptr = GcBox::value_mut_ptr(this.cast::<GcBox<Self>>().as_ptr());
            value_ptr.drop_in_place();
        }
        DropStorage::Boxed
    }

    unsafe fn drop_value_arena_fn(this: GcErasedPointer) -> DropStorage {
        // SAFETY: The caller ensures `this` is an unreachable plain arena `GcBox<Self>` whose value
        // has already been finalized while `!finalizer_safe()`.
        unsafe {
            let value_ptr = GcBox::value_mut_ptr(this.cast::<GcBox<Self>>().as_ptr());
            value_ptr.drop_in_place();
        }
        DropStorage::Release
    }

    unsafe fn drop_value_extended_fn(this: GcErasedPointer) -> DropStorage {
        // SAFETY: The caller ensures `this` is an unreachable extended arena `GcBox<Self>` whose
        // value has already been finalized while `!finalizer_safe()`.
        unsafe {
            let value_ptr = GcBox::value_mut_ptr(this.cast::<GcBox<Self>>().as_ptr());
            value_ptr.drop_in_place();
            crate::trailing::release_dropped_head(this, crate::trailing::owner_offset::<Self>())
        }
    }

    unsafe fn dealloc_boxed_fn(this: GcErasedPointer) {
        // SAFETY: `this` was allocated with `Box::into_raw(Box::new(GcBox<Self>))` and its
        // `value` field was already dropped by `finalize_and_drop_fn` or `drop_value_fn`.
        // `GcHeader` and `&'static VTable` have no `Drop` glue, so freeing as
        // `Box<MaybeUninit<GcBox<Self>>>` releases the exact allocation layout without
        // double-dropping `Self`.
        drop(unsafe { Box::from_raw(this.cast::<std::mem::MaybeUninit<GcBox<Self>>>().as_ptr()) });
    }
}

impl<T: Trace + 'static> HasVTable for T {
    const VTABLE: &'static VTable = &VTable {
        trace_fn: T::trace_fn,
        trace_non_roots_fn: T::trace_non_roots_fn,
        run_finalizer_fn: T::run_finalizer_fn,
        finalize_and_drop_fn: T::finalize_and_drop_boxed_fn,
        finalize_and_drop_batch_fn: T::finalize_and_drop_arena_batch_fn,
        drop_value_fn: T::drop_value_boxed_fn,
        dealloc_boxed_fn: T::dealloc_boxed_fn,
        type_id: TypeId::of::<T>(),
        size: size_of::<GcBox<T>>(),
        can_resurrect: true,
        #[cfg(test)]
        in_arena: false,
    };

    const NON_RESURRECTING_VTABLE: &'static VTable = &VTable {
        can_resurrect: false,
        ..*T::VTABLE
    };

    const ARENA_VTABLE: &'static VTable = &VTable {
        finalize_and_drop_fn: T::finalize_and_drop_arena_fn,
        drop_value_fn: T::drop_value_arena_fn,
        #[cfg(test)]
        in_arena: true,
        ..*T::VTABLE
    };

    const NON_RESURRECTING_ARENA_VTABLE: &'static VTable = &VTable {
        can_resurrect: false,
        ..*T::ARENA_VTABLE
    };

    const EXTENDED_VTABLE: &'static VTable = &VTable {
        finalize_and_drop_fn: T::finalize_and_drop_extended_fn,
        finalize_and_drop_batch_fn: T::finalize_and_drop_extended_batch_fn,
        drop_value_fn: T::drop_value_extended_fn,
        ..*T::ARENA_VTABLE
    };

    const NON_RESURRECTING_EXTENDED_VTABLE: &'static VTable = &VTable {
        can_resurrect: false,
        ..*T::EXTENDED_VTABLE
    };
}

trait HasCanonicalVTable<C: Trace + Sized + 'static>: Trace + Sized + 'static {
    const NON_RESURRECTING_ARENA_VTABLE: &'static VTable;
    const NON_RESURRECTING_EXTENDED_VTABLE: &'static VTable;
}

impl<T: Trace + 'static, C: Trace + 'static> HasCanonicalVTable<C> for T {
    const NON_RESURRECTING_ARENA_VTABLE: &'static VTable = &VTable {
        trace_fn: C::trace_fn,
        trace_non_roots_fn: C::trace_non_roots_fn,
        run_finalizer_fn: C::run_finalizer_fn,
        finalize_and_drop_fn: C::finalize_and_drop_arena_fn,
        finalize_and_drop_batch_fn: C::finalize_and_drop_arena_batch_fn,
        drop_value_fn: C::drop_value_arena_fn,
        dealloc_boxed_fn: T::dealloc_boxed_fn,
        type_id: TypeId::of::<T>(),
        size: size_of::<GcBox<T>>(),
        can_resurrect: false,
        #[cfg(test)]
        in_arena: true,
    };

    const NON_RESURRECTING_EXTENDED_VTABLE: &'static VTable = &VTable {
        finalize_and_drop_fn: C::finalize_and_drop_extended_fn,
        finalize_and_drop_batch_fn: C::finalize_and_drop_extended_batch_fn,
        drop_value_fn: C::drop_value_extended_fn,
        ..*<T as HasCanonicalVTable<C>>::NON_RESURRECTING_ARENA_VTABLE
    };
}

pub(crate) type TraceFn = unsafe fn(this: GcErasedPointer, tracer: &mut Tracer);
pub(crate) type TraceNonRootsFn = unsafe fn(this: GcErasedPointer);
pub(crate) type RunFinalizerFn = unsafe fn(this: GcErasedPointer);
pub(crate) type FinalizeAndDropFn =
    unsafe fn(this: GcErasedPointer, cascade: &crate::CascadeSink) -> DropStorage;
pub(crate) type FinalizeAndDropBatchFn = unsafe fn(
    first_slot: *mut u8,
    stride: usize,
    dead_ntd: &mut [u64; 4],
    leased: &mut [u64; 4],
    leased_count: &mut u32,
    expected_vtable: *const VTable,
    cascade: &crate::CascadeSink,
);
pub(crate) type DropValueFn = unsafe fn(this: GcErasedPointer) -> DropStorage;
pub(crate) type DeallocBoxedFn = unsafe fn(this: GcErasedPointer);

/// What remains of an allocation after its GC value is dropped.
#[doc(hidden)]
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropStorage {
    /// Arena slot can be released immediately.
    Release = 0,
    /// Trailing-storage lease is still alive; release is deferred until the lease ends.
    Leased = 1,
    /// Heap-boxed allocation; free box memory via `dealloc_boxed_fn`.
    Boxed = 2,
}

#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct VTable {
    trace_non_roots_fn: TraceNonRootsFn,
    trace_fn: TraceFn,
    finalize_and_drop_fn: FinalizeAndDropFn,
    finalize_and_drop_batch_fn: FinalizeAndDropBatchFn,
    size: usize,
    /// Whether running `run_finalizer_fn` on this type may invoke custom finalizer code capable
    /// of resurrecting an unreachable allocation.
    can_resurrect: bool,
    /// Whether the box sits in an arena slot, which the collector gives back after the drop.
    #[cfg(test)]
    in_arena: bool,
    dealloc_boxed_fn: DeallocBoxedFn,
    run_finalizer_fn: RunFinalizerFn,
    drop_value_fn: DropValueFn,
    type_id: TypeId,
}

impl VTable {
    pub(crate) fn trace_fn(&self) -> TraceFn {
        self.trace_fn
    }

    pub(crate) fn trace_non_roots_fn(&self) -> TraceNonRootsFn {
        self.trace_non_roots_fn
    }

    pub(crate) fn run_finalizer_fn(&self) -> RunFinalizerFn {
        self.run_finalizer_fn
    }

    #[inline]
    pub(crate) fn finalize_and_drop_fn(&self) -> FinalizeAndDropFn {
        self.finalize_and_drop_fn
    }

    #[inline]
    pub(crate) fn finalize_and_drop_batch_fn(&self) -> FinalizeAndDropBatchFn {
        self.finalize_and_drop_batch_fn
    }

    #[inline]
    pub(crate) fn drop_value_fn(&self) -> DropValueFn {
        self.drop_value_fn
    }

    #[inline]
    pub(crate) fn dealloc_boxed_fn(&self) -> DeallocBoxedFn {
        self.dealloc_boxed_fn
    }

    #[inline]
    pub(crate) const fn type_id(&self) -> TypeId {
        self.type_id
    }

    #[inline]
    pub(crate) fn size(&self) -> usize {
        self.size
    }

    #[inline]
    pub(crate) const fn can_resurrect(&self) -> bool {
        self.can_resurrect
    }

    #[cfg(test)]
    pub(crate) const fn in_arena(&self) -> bool {
        self.in_arena
    }
}
