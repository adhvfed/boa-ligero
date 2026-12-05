use std::any::TypeId;

use crate::{GcBox, GcErasedPointer, Trace, Tracer, trailing::ExtendedBox};

// Workaround: https://users.rust-lang.org/t/custom-vtables-with-integers/78508
pub(crate) const fn vtable_of<T: Trace + 'static>() -> &'static VTable {
    <T as HasVTable>::VTABLE
}

pub(crate) const fn arena_vtable_of<T: Trace + 'static>() -> &'static VTable {
    <T as HasVTable>::ARENA_VTABLE
}

pub(crate) const fn extended_vtable_of<T: Trace + 'static, S: 'static>() -> &'static VTable {
    &ExtendedVTable::<T, S>::VTABLE
}

struct ExtendedVTable<T, S>(std::marker::PhantomData<(T, S)>);

impl<T: Trace + 'static, S: 'static> ExtendedVTable<T, S> {
    const VTABLE: VTable = VTable {
        drop_fn: ExtendedBox::<T, S>::drop_head,
        ..*T::ARENA_VTABLE
    };
}

trait HasVTable: Trace + Sized + 'static {
    const VTABLE: &'static VTable;
    const ARENA_VTABLE: &'static VTable;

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

    unsafe fn run_finalizer_fn(this: GcErasedPointer) -> bool {
        // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`.
        let value = unsafe { this.cast::<GcBox<Self>>().as_ref().value() };

        Self::run_finalizer(value);
        value.may_resurrect()
    }

    // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`.
    unsafe fn drop_fn(this: GcErasedPointer) -> DropStorage {
        // SAFETY: The caller must ensure that the passed erased pointer is `GcBox<Self>`.
        let this = this.cast::<GcBox<Self>>();

        // SAFETY: The caller must ensure the erased pointer is not dropped or deallocated.
        drop(unsafe { Box::from_raw(this.as_ptr()) });
        DropStorage::Boxed
    }

    /// Drops the value of an arena box. The collector gives the slot back to the arena.
    unsafe fn drop_in_arena(this: GcErasedPointer) -> DropStorage {
        // SAFETY: The vtable belongs to the type stored in this arena box.
        unsafe { this.cast::<GcBox<Self>>().as_ptr().drop_in_place() };
        DropStorage::Release
    }
}

impl<T: Trace + 'static> HasVTable for T {
    const VTABLE: &'static VTable = &VTable {
        trace_fn: T::trace_fn,
        trace_non_roots_fn: T::trace_non_roots_fn,
        run_finalizer_fn: T::run_finalizer_fn,
        drop_fn: T::drop_fn,
        type_id: TypeId::of::<T>(),
        size: size_of::<GcBox<T>>(),
        #[cfg(test)]
        in_arena: false,
    };

    const ARENA_VTABLE: &'static VTable = &VTable {
        drop_fn: T::drop_in_arena,
        #[cfg(test)]
        in_arena: true,
        ..*T::VTABLE
    };
}

pub(crate) type TraceFn = unsafe fn(this: GcErasedPointer, tracer: &mut Tracer);
pub(crate) type TraceNonRootsFn = unsafe fn(this: GcErasedPointer);
pub(crate) type RunFinalizerFn = unsafe fn(this: GcErasedPointer) -> bool;
/// What remains of an allocation after its GC value is dropped.
pub(crate) enum DropStorage {
    Boxed,
    Release,
    Leased,
}

pub(crate) type DropFn = unsafe fn(this: GcErasedPointer) -> DropStorage;

#[derive(Debug)]
pub(crate) struct VTable {
    trace_fn: TraceFn,
    trace_non_roots_fn: TraceNonRootsFn,
    run_finalizer_fn: RunFinalizerFn,
    drop_fn: DropFn,
    type_id: TypeId,
    size: usize,
    /// Whether the box sits in an arena slot, which the collector gives back after the drop.
    #[cfg(test)]
    in_arena: bool,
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

    pub(crate) fn drop_fn(&self) -> DropFn {
        self.drop_fn
    }

    pub(crate) const fn type_id(&self) -> TypeId {
        self.type_id
    }

    pub(crate) fn size(&self) -> usize {
        self.size
    }

    #[cfg(test)]
    pub(crate) const fn in_arena(&self) -> bool {
        self.in_arena
    }
}
