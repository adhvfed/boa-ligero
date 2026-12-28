use crate::Trace;

use super::{
    GcHeader, TraceFn, TraceNonRootsFn, VTable, arena_vtable_of,
    vtable::{
        arena_vtable_of_canonical, arena_vtable_of_non_resurrecting, extended_vtable_of,
        extended_vtable_of_canonical, extended_vtable_of_non_resurrecting,
        vtable_of_non_resurrecting,
    },
    vtable_of,
};

/// A garbage collected allocation.
#[derive(Debug)]
#[repr(C)]
pub struct GcBox<T: Trace + ?Sized + 'static> {
    pub(crate) header: GcHeader,
    pub(crate) vtable: &'static VTable,
    value: T,
}

impl<T: Trace> GcBox<T> {
    #[doc(hidden)]
    pub const REF_COUNT_OFFSET: usize =
        std::mem::offset_of!(Self, header) + GcHeader::REF_COUNT_OFFSET;

    #[doc(hidden)]
    pub const REF_COUNT_MASK: u32 = crate::internals::gc_header::REF_COUNT_MASK;

    #[doc(hidden)]
    pub const NO_PRE_SWEEP_BIT: u32 = crate::internals::gc_header::NO_PRE_SWEEP_BIT;

    #[doc(hidden)]
    pub const NEEDS_BARRIER_BIT: u32 = crate::internals::gc_header::NEEDS_BARRIER_BIT;

    #[doc(hidden)]
    pub const TRIVIAL_DROP_BIT: u32 = crate::internals::gc_header::TRIVIAL_DROP_BIT;

    #[doc(hidden)]
    pub const IN_UNCOUNTED_LIST_BIT: u32 = crate::internals::gc_header::IN_UNCOUNTED_LIST_BIT;

    #[doc(hidden)]
    pub const IN_RC_CANDIDATES_BIT: u32 = crate::internals::gc_header::IN_RC_CANDIDATES_BIT;

    #[doc(hidden)]
    pub const NO_COUNTED_EDGES_BIT: u32 = crate::internals::gc_header::NO_COUNTED_EDGES_BIT;

    #[doc(hidden)]
    pub const LEAF_TRACE_BIT: u32 = crate::internals::gc_header::LEAF_TRACE_BIT;

    #[doc(hidden)]
    pub const VALUE_OFFSET: usize = std::mem::offset_of!(Self, value);

    /// Returns a new `GcBox` with a rooted `GcBoxHeader`.
    #[inline]
    pub(crate) fn new(value: T) -> Self {
        let vtable = vtable_of::<T>();
        Self {
            header: GcHeader::new_with_resurrect(vtable.can_resurrect()),
            vtable,
            value,
        }
    }

    /// Returns a new `GcBox` whose vtable marks the allocation as non-resurrecting.
    #[inline]
    pub(crate) fn new_non_resurrecting(value: T) -> Self {
        Self {
            header: GcHeader::new(),
            vtable: vtable_of_non_resurrecting::<T>(),
            value,
        }
    }

    /// Initializes the header and vtable of an uninitialized heap-boxed `GcBox<T>` and returns
    /// a raw pointer to its uninitialized `value` field.
    ///
    /// # Safety
    ///
    /// `slot` must point to properly aligned, uninitialized memory valid for a `GcBox<T>`.
    #[inline]
    pub(crate) unsafe fn write_header_boxed(slot: *mut Self, non_resurrecting: bool) -> *mut T {
        let vtable = if non_resurrecting {
            vtable_of_non_resurrecting::<T>()
        } else {
            vtable_of::<T>()
        };
        // SAFETY: Caller guarantees `slot` is valid for writes of `GcBox<T>`.
        unsafe {
            std::ptr::addr_of_mut!((*slot).header)
                .write(GcHeader::new_with_resurrect(vtable.can_resurrect()));
            std::ptr::addr_of_mut!((*slot).vtable).write(vtable);
            std::ptr::addr_of_mut!((*slot).value)
        }
    }

    /// Initializes an uninitialized arena slot with an arena-backed `GcBox<T>` in place.
    ///
    /// # Safety
    ///
    /// `slot` must point to properly aligned, uninitialized memory valid for a `GcBox<T>`.
    #[inline]
    pub(crate) unsafe fn write_in_arena(slot: std::ptr::NonNull<Self>, value: T) {
        let raw = slot.as_ptr();
        let vtable = arena_vtable_of::<T>();
        // SAFETY: Caller guarantees `slot` is valid for writes of `GcBox<T>`.
        unsafe {
            std::ptr::addr_of_mut!((*raw).header)
                .write(GcHeader::new_with_resurrect(vtable.can_resurrect()));
            std::ptr::addr_of_mut!((*raw).vtable).write(vtable);
            std::ptr::addr_of_mut!((*raw).value).write(value);
        }
    }

    /// Initializes an uninitialized arena slot with a non-resurrecting arena `GcBox<T>` in place.
    ///
    /// # Safety
    ///
    /// `slot` must point to properly aligned, uninitialized memory valid for a `GcBox<T>`.
    #[inline]
    pub(crate) unsafe fn write_in_arena_non_resurrecting(slot: std::ptr::NonNull<Self>, value: T) {
        let raw = slot.as_ptr();
        // SAFETY: Caller guarantees `slot` is valid for writes of `GcBox<T>`.
        unsafe {
            std::ptr::addr_of_mut!((*raw).header).write(GcHeader::new());
            std::ptr::addr_of_mut!((*raw).vtable).write(arena_vtable_of_non_resurrecting::<T>());
            std::ptr::addr_of_mut!((*raw).value).write(value);
        }
    }

    /// Initializes the header and vtable of an uninitialized arena `GcBox<T>` slot and returns
    /// a raw pointer to its uninitialized `value` field.
    ///
    /// # Safety
    ///
    /// `slot` must point to properly aligned, uninitialized memory valid for a `GcBox<T>`.
    #[inline]
    pub(crate) unsafe fn write_header_in_arena(
        slot: std::ptr::NonNull<Self>,
        non_resurrecting: bool,
    ) -> *mut T {
        let raw = slot.as_ptr();
        let vtable = if non_resurrecting {
            arena_vtable_of_non_resurrecting::<T>()
        } else {
            arena_vtable_of::<T>()
        };
        // SAFETY: Caller guarantees `slot` is valid for writes of `GcBox<T>`.
        unsafe {
            std::ptr::addr_of_mut!((*raw).header)
                .write(GcHeader::new_with_resurrect(vtable.can_resurrect()));
            std::ptr::addr_of_mut!((*raw).vtable).write(vtable);
            std::ptr::addr_of_mut!((*raw).value)
        }
    }

    /// Initializes the header and canonical non-resurrecting vtable of an uninitialized arena
    /// `GcBox<T>` slot using `C`'s GC function pointers, returning a pointer to its `value` field.
    ///
    /// # Safety
    ///
    /// `slot` must point to properly aligned, uninitialized memory valid for a `GcBox<T>`, and
    /// `GcBox<T>` must be layout- and GC-semantics-identical to `GcBox<C>`.
    #[inline]
    pub(crate) unsafe fn write_header_in_arena_canonical<C: Trace + 'static>(
        slot: std::ptr::NonNull<Self>,
    ) -> *mut T {
        let raw = slot.as_ptr();
        // SAFETY: Caller guarantees `slot` is valid for writes of `GcBox<T>`.
        unsafe {
            std::ptr::addr_of_mut!((*raw).header).write(GcHeader::new());
            std::ptr::addr_of_mut!((*raw).vtable).write(arena_vtable_of_canonical::<T, C>());
            std::ptr::addr_of_mut!((*raw).value)
        }
    }

    /// Initializes the header and vtable of an uninitialized extended arena `GcBox<T>` slot and
    /// returns a raw pointer to its uninitialized `value` field.
    ///
    /// # Safety
    ///
    /// `slot` must point to properly aligned, uninitialized memory valid for a `GcBox<T>`.
    #[inline]
    pub(crate) unsafe fn write_header_in_extended(
        slot: std::ptr::NonNull<Self>,
        non_resurrecting: bool,
    ) -> *mut T {
        let raw = slot.as_ptr();
        let vtable = if non_resurrecting {
            extended_vtable_of_non_resurrecting::<T>()
        } else {
            extended_vtable_of::<T>()
        };
        // SAFETY: Caller guarantees `slot` is valid for writes of `GcBox<T>`.
        unsafe {
            std::ptr::addr_of_mut!((*raw).header)
                .write(GcHeader::new_with_resurrect(vtable.can_resurrect()));
            std::ptr::addr_of_mut!((*raw).vtable).write(vtable);
            std::ptr::addr_of_mut!((*raw).value)
        }
    }

    /// Initializes the header and canonical non-resurrecting vtable of an uninitialized extended
    /// arena `GcBox<T>` slot using `C`'s GC function pointers, returning a pointer to its `value`.
    ///
    /// # Safety
    ///
    /// `slot` must point to properly aligned, uninitialized memory valid for a `GcBox<T>`, and
    /// `GcBox<T>` must be layout- and GC-semantics-identical to `GcBox<C>`.
    #[inline]
    pub(crate) unsafe fn write_header_in_extended_canonical<C: Trace + 'static>(
        slot: std::ptr::NonNull<Self>,
    ) -> *mut T {
        let raw = slot.as_ptr();
        // SAFETY: Caller guarantees `slot` is valid for writes of `GcBox<T>`.
        unsafe {
            std::ptr::addr_of_mut!((*raw).header).write(GcHeader::new());
            std::ptr::addr_of_mut!((*raw).vtable).write(extended_vtable_of_canonical::<T, C>());
            std::ptr::addr_of_mut!((*raw).value)
        }
    }

    /// Like [`Self::write_header_in_extended_canonical`], but initializes `ref_count` to 0
    /// (with `NO_PRE_SWEEP_BIT | YOUNG_BIT` and optional `TRIVIAL_DROP_BIT` /
    /// `NO_COUNTED_EDGES_BIT` flags) for a prototype header whose live instances are rooted
    /// directly in a `with_roots` table.
    ///
    /// # Safety
    ///
    /// `slot` must point to properly aligned, writable memory valid for a `GcBox<T>`, and
    /// `GcBox<T>` must be layout- and GC-semantics-identical to `GcBox<C>`.
    #[inline]
    pub(crate) unsafe fn write_header_in_extended_canonical_unrooted<C: Trace + 'static>(
        slot: std::ptr::NonNull<Self>,
        no_pre_sweep: bool,
        trivial_drop: bool,
        no_counted_edges: bool,
    ) -> *mut T {
        let raw = slot.as_ptr();
        // SAFETY: Caller guarantees `slot` is valid for writes of `GcBox<T>`.
        unsafe {
            std::ptr::addr_of_mut!((*raw).header).write(if no_pre_sweep {
                GcHeader::new_unrooted_no_pre_sweep(trivial_drop, no_counted_edges)
            } else {
                GcHeader::new_unrooted()
            });
            std::ptr::addr_of_mut!((*raw).vtable).write(extended_vtable_of_canonical::<T, C>());
            std::ptr::addr_of_mut!((*raw).value)
        }
    }

    /// Initializes an uninitialized extended arena slot with a `GcBox<T>` in place.
    ///
    /// # Safety
    ///
    /// `slot` must point to properly aligned, uninitialized memory valid for a `GcBox<T>`.
    #[inline]
    pub(crate) unsafe fn write_in_extended(
        slot: std::ptr::NonNull<Self>,
        non_resurrecting: bool,
        value: T,
    ) {
        // SAFETY: Caller guarantees `slot` is valid for writes of `GcBox<T>`.
        unsafe {
            Self::write_header_in_extended(slot, non_resurrecting).write(value);
        }
    }
}

impl<T: Trace + ?Sized> GcBox<T> {
    /// Returns a reference to the `GcBox`'s value.
    #[doc(hidden)]
    #[inline]
    pub const fn value(&self) -> &T {
        &self.value
    }

    /// Returns a mutable raw pointer to the `GcBox`'s value field without creating an
    /// intermediate reference to the header or vtable.
    #[inline]
    pub(crate) unsafe fn value_mut_ptr(this: *mut Self) -> *mut T {
        // SAFETY: Field projection within a valid `GcBox<T>`.
        unsafe { &raw mut (*this).value }
    }

    /// Returns `true` if the header is marked in the collection with `mark_bit`.
    #[inline]
    pub(crate) fn is_marked_with(&self, mark_bit: u32) -> bool {
        self.header.is_marked_with(mark_bit)
    }

    /// Returns `true` if the header carries either mark epoch bit (old generation outside GC).
    #[cfg(test)]
    #[inline]
    pub(crate) fn is_marked_any(&self) -> bool {
        self.header.is_marked_any()
    }

    #[inline]
    pub(crate) unsafe fn inc_ref_count_ptr(ptr: std::ptr::NonNull<Self>) {
        // SAFETY: Caller guarantees `ptr` points to a live `GcBox<T>` with full provenance.
        if unsafe { (*ptr.as_ptr()).header.inc_ref_count_needs_candidate() } {
            // SAFETY: `ptr` has full `GcBox` provenance and `IN_UNCOUNTED_LIST_BIT` is set.
            unsafe { crate::record_rc_candidate_cold(ptr.as_ptr().cast::<u8>()) };
        }
    }

    #[inline]
    pub(crate) fn dec_ref_count(&self) {
        self.header.dec_ref_count();
    }

    #[inline]
    pub(crate) fn inc_non_root_count(&self) {
        self.header.inc_non_root_count();
    }

    /// Check if the gc object is rooted.
    ///
    /// # Note
    ///
    /// This only gives valid result if the we have run through the
    /// tracing non roots phase.
    #[inline]
    pub(crate) fn is_rooted(&self) -> bool {
        self.header.is_rooted()
    }

    #[inline]
    pub(crate) fn trace_fn(&self) -> TraceFn {
        self.vtable.trace_fn()
    }

    /// Returns the raw static vtable pointer of this box.
    #[doc(hidden)]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    #[must_use]
    pub fn vtable_ptr(&self) -> *const VTable {
        std::ptr::from_ref(self.vtable)
    }

    #[inline]
    pub(crate) fn trace_non_roots_fn(&self) -> TraceNonRootsFn {
        self.vtable.trace_non_roots_fn()
    }
}
