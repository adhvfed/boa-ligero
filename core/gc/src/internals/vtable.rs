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

trait HasVTable: Trace + Sized + 'static {
    const VTABLE: &'static VTable;
    const NON_RESURRECTING_VTABLE: &'static VTable;
    const ARENA_VTABLE: &'static VTable;
    const NON_RESURRECTING_ARENA_VTABLE: &'static VTable;
    const EXTENDED_VTABLE: &'static VTable;
    const NON_RESURRECTING_EXTENDED_VTABLE: &'static VTable;

    unsafe fn trace_fn(this: GcErasedPointer, tracer: &mut Tracer) {
        // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`.
        let value = unsafe { this.cast::<GcBox<Self>>().as_ref().value() };

        // SAFETY: The implementor must ensure that `trace` is correctly implemented.
        unsafe {
            Trace::trace(value, tracer);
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

    unsafe fn finalize_and_drop_fn(this: GcErasedPointer) {
        // SAFETY: The caller ensures `this` is an unreachable `GcBox<Self>` being finalized and
        // dropped during sweep (`!finalizer_safe()`), and its memory will be released separately
        // without dropping `value` again.
        unsafe {
            let value_ptr = GcBox::value_mut_ptr(this.cast::<GcBox<Self>>().as_ptr());
            Self::finalize_and_drop_in_sweep(value_ptr);
        }
    }

    unsafe fn drop_value_fn(this: GcErasedPointer) {
        // SAFETY: The caller ensures `this` is an unreachable `GcBox<Self>` whose value has
        // already been finalized while `!finalizer_safe()`, and whose box memory will be released
        // separately without dropping `value` again.
        unsafe {
            let value_ptr = GcBox::value_mut_ptr(this.cast::<GcBox<Self>>().as_ptr());
            value_ptr.drop_in_place();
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
        finalize_and_drop_fn: T::finalize_and_drop_fn,
        drop_value_fn: T::drop_value_fn,
        dealloc_boxed_fn: T::dealloc_boxed_fn,
        type_id: TypeId::of::<T>(),
        size: size_of::<GcBox<T>>(),
        owner_offset: VTable::OWNER_BOXED,
        can_resurrect: true,
        #[cfg(test)]
        in_arena: false,
    };

    const NON_RESURRECTING_VTABLE: &'static VTable = &VTable {
        can_resurrect: false,
        ..*T::VTABLE
    };

    const ARENA_VTABLE: &'static VTable = &VTable {
        owner_offset: VTable::OWNER_ARENA,
        #[cfg(test)]
        in_arena: true,
        ..*T::VTABLE
    };

    const NON_RESURRECTING_ARENA_VTABLE: &'static VTable = &VTable {
        can_resurrect: false,
        ..*T::ARENA_VTABLE
    };

    const EXTENDED_VTABLE: &'static VTable = &VTable {
        owner_offset: crate::trailing::owner_offset::<T>(),
        ..*T::ARENA_VTABLE
    };

    const NON_RESURRECTING_EXTENDED_VTABLE: &'static VTable = &VTable {
        can_resurrect: false,
        ..*T::EXTENDED_VTABLE
    };
}

pub(crate) type TraceFn = unsafe fn(this: GcErasedPointer, tracer: &mut Tracer);
pub(crate) type TraceNonRootsFn = unsafe fn(this: GcErasedPointer);
pub(crate) type RunFinalizerFn = unsafe fn(this: GcErasedPointer);
pub(crate) type FinalizeAndDropFn = unsafe fn(this: GcErasedPointer);
pub(crate) type DropValueFn = unsafe fn(this: GcErasedPointer);
pub(crate) type DeallocBoxedFn = unsafe fn(this: GcErasedPointer);

/// What remains of an allocation after its GC value is dropped.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DropStorage {
    Release = 0,
    Leased = 1,
    Boxed = 2,
}

#[derive(Debug)]
#[repr(C)]
pub(crate) struct VTable {
    trace_non_roots_fn: TraceNonRootsFn,
    trace_fn: TraceFn,
    finalize_and_drop_fn: FinalizeAndDropFn,
    size: usize,
    /// Encodes the backing storage release strategy in a single word:
    /// - `0` (`OWNER_ARENA`): plain arena slot.
    /// - `1` (`OWNER_BOXED`): heap-boxed `Box<GcBox<T>>` (freed via `dealloc_boxed_fn`).
    /// - even `>= 2`: extended arena slot whose trailing lease owner word sits at this byte offset.
    owner_offset: usize,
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
    pub(crate) const OWNER_ARENA: usize = 0;
    pub(crate) const OWNER_BOXED: usize = 1;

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
    pub(crate) fn drop_value_fn(&self) -> DropValueFn {
        self.drop_value_fn
    }

    #[inline]
    pub(crate) fn dealloc_boxed_fn(&self) -> DeallocBoxedFn {
        self.dealloc_boxed_fn
    }

    pub(crate) const fn type_id(&self) -> TypeId {
        self.type_id
    }

    #[inline]
    pub(crate) fn size(&self) -> usize {
        self.size
    }

    #[inline]
    pub(crate) fn owner_offset(&self) -> usize {
        self.owner_offset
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
