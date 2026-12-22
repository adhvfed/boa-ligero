mod ephemeron_box;
mod gc_box;
mod gc_header;
mod vtable;
mod weak_map_box;

pub(crate) use self::ephemeron_box::{EphemeronBox, ErasedEphemeronBox};
pub(crate) use self::gc_header::{
    GcHeader, IN_UNCOUNTED_LIST_BIT, LEAF_TRACE_BIT, MARK_A, MARK_BITS, NEEDS_BARRIER_BIT,
    PreSweepState,
};
pub(crate) use self::weak_map_box::{ErasedWeakMapBox, WeakMapBox};
pub(crate) use vtable::{TraceFn, TraceNonRootsFn, arena_vtable_of, vtable_of};

pub use self::gc_box::GcBox;
pub use self::vtable::{DropStorage, VTable};
