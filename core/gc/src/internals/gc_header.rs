use std::{cell::Cell, fmt};

pub(crate) const MARK_A: u32 = 1 << (u32::BITS - 1);
pub(crate) const MARK_B: u32 = 1 << (u32::BITS - 2);
pub(crate) const MARK_BITS: u32 = MARK_A | MARK_B;
pub(crate) const NON_ROOTS_MASK: u32 = !MARK_BITS;

/// Sentinel bits in `non_root_count` indicating a box's value has already been finalized and
/// dropped during Phase 0.5 zero-RC cascade (and its arena slot already released or deferred).
/// No live box carries both mark epoch bits simultaneously.
pub(crate) const DROPPED_MASK: u32 = MARK_BITS;

/// Sentinel value in `non_root_count` indicating a heap-boxed allocation was already finalized
/// and dropped during Phase 0.5 zero-RC cascade and still needs its `Box` memory freed.
pub(crate) const DROPPED_BOXED_MASK: u32 = DROPPED_MASK | 1;

/// Bit 30 of `ref_count`: set iff this box's vtable has `can_resurrect() == true`.
/// Bit 29 of `ref_count`: set iff this box may carry uncounted GC-graph edges and therefore
/// must not be dropped by Phase 0.5 zero-RC pre-sweep or cascade-drop (collected only by full
/// mark-and-sweep or post-Phase-0 dead-young sweep).
/// Bit 28 of `ref_count`: set iff this box is in the old generation (`old_strongs`), has
/// `NO_PRE_SWEEP_BIT`, and is not yet recorded in the generational remembered set (`REMEMBERED`).
/// Any uncounted outgoing GC-edge write into a box with `NEEDS_BARRIER_BIT == 1` clears this bit
/// and pushes the owner box into `REMEMBERED` so the next minor (`young_only`) collection traces
/// its children as additional roots.
///
/// Leaving bit 31 clear keeps `ref_count` positive as signed `i32` for JIT inline `ref_count`
/// increments, while ensuring `raw_ref_count() == 0` holds iff `ref_count == 0 && !can_resurrect()
/// && !no_pre_sweep && !needs_barrier`.
pub(crate) const CAN_RESURRECT_BIT: u32 = 1 << (u32::BITS - 2);
pub(crate) const NO_PRE_SWEEP_BIT: u32 = 1 << (u32::BITS - 3);
pub(crate) const NEEDS_BARRIER_BIT: u32 = 1 << (u32::BITS - 4);
pub(crate) const REF_COUNT_MASK: u32 = NEEDS_BARRIER_BIT - 1;

/// Phase 0.5 classification of a `GcBox` header after Phase 0 root marking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreSweepState {
    Marked,
    UnmarkedZeroRc,
    UnmarkedKeep,
    AlreadyDropped,
    AlreadyDroppedBoxed,
}

/// The reference counts and mark state of a GC box or ephemeron.
///
/// `ref_count` is the number of Gc instances in bits `0..30`, plus `CAN_RESURRECT_BIT` in bit 30.
/// `non_root_count` is the number of Gc instances in the heap in bits `0..30`, plus the 2-bit
/// alternating Mark Epoch flag in bits `30..32`.
#[repr(C)]
pub(crate) struct GcHeader {
    ref_count: Cell<u32>,
    non_root_count: Cell<u32>,
}

impl GcHeader {
    pub(crate) const REF_COUNT_OFFSET: usize = std::mem::offset_of!(Self, ref_count);

    /// Borrow only the header, even after an arena free-list link has
    /// replaced the vtable or the value has been dropped.
    ///
    /// # Safety
    /// The header must remain initialized and accessible for the lifetime
    /// of the returned reference. Sweep defers chunk release for this reason.
    #[inline]
    pub(crate) unsafe fn from_erased(node: &crate::GcErasedPointer) -> &Self {
        // SAFETY: GcBox is repr(C) with GcHeader first. The caller guarantees
        // access to that prefix, independently of the rest of the slot.
        unsafe { node.cast::<Self>().as_ref() }
    }

    /// Creates a new non-resurrecting [`GcHeader`] with a ref count of 1.
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            ref_count: Cell::new(1),
            non_root_count: Cell::new(0),
        }
    }

    /// Creates a new non-resurrecting [`GcHeader`] with a ref count of 0 (for an allocation
    /// rooted solely by an external `with_roots` table such as JIT `ObjectRoots`).
    #[inline]
    pub(crate) const fn new_unrooted() -> Self {
        Self {
            ref_count: Cell::new(0),
            non_root_count: Cell::new(0),
        }
    }

    /// Creates a new non-resurrecting [`GcHeader`] with a ref count of 0 and `NO_PRE_SWEEP_BIT`
    /// set (for JIT-allocated objects with uncounted GC-graph edges).
    #[inline]
    pub(crate) const fn new_unrooted_no_pre_sweep() -> Self {
        Self {
            ref_count: Cell::new(NO_PRE_SWEEP_BIT),
            non_root_count: Cell::new(0),
        }
    }

    /// Creates a new [`GcHeader`] with a ref count of 1 and `CAN_RESURRECT_BIT` set iff
    /// `can_resurrect` is `true`.
    #[inline]
    pub(crate) const fn new_with_resurrect(can_resurrect: bool) -> Self {
        Self {
            ref_count: Cell::new(if can_resurrect {
                CAN_RESURRECT_BIT | 1
            } else {
                1
            }),
            non_root_count: Cell::new(0),
        }
    }

    /// Marks this header as exempt from Phase 0.5 zero-RC pre-sweep and cascade-drop.
    #[inline]
    pub(crate) fn set_no_pre_sweep(&self) {
        self.ref_count.set(self.ref_count.get() | NO_PRE_SWEEP_BIT);
    }

    /// Returns whether writing an uncounted outgoing edge into this box must record it in the
    /// generational remembered set.
    #[inline]
    pub(crate) fn needs_barrier(&self) -> bool {
        self.ref_count.get() & NEEDS_BARRIER_BIT != 0
    }

    /// Arms the generational write barrier on this old box.
    #[inline]
    pub(crate) fn set_needs_barrier(&self) {
        debug_assert!(self.ref_count.get() & NO_PRE_SWEEP_BIT != 0);
        self.ref_count.set(self.ref_count.get() | NEEDS_BARRIER_BIT);
    }

    /// Disarms the generational write barrier on this box (called when recording it in
    /// `REMEMBERED` or when demoting a young survivor back into the nursery).
    #[inline]
    pub(crate) fn clear_needs_barrier(&self) {
        let rc = self.ref_count.get();
        let cleared = rc & !NEEDS_BARRIER_BIT;
        if rc != cleared {
            self.ref_count.set(cleared);
        }
    }

    /// Arms `NEEDS_BARRIER_BIT` iff `NO_PRE_SWEEP_BIT` is set when promoting a young box into
    /// `old_strongs`.
    #[inline]
    pub(crate) fn promote_to_old_barrier(&self) {
        const _: () = assert!((NO_PRE_SWEEP_BIT >> 1) == NEEDS_BARRIER_BIT);
        let rc = self.ref_count.get();
        let next = rc | ((rc & NO_PRE_SWEEP_BIT) >> 1);
        if next != rc {
            self.ref_count.set(next);
        }
    }

    /// Clears mark bits, `non_root_count`, and `NEEDS_BARRIER_BIT` when retaining a young
    /// survivor back in the nursery.
    #[inline]
    pub(crate) fn clear_mark_and_barrier(&self) {
        self.clear_mark_and_non_root_count();
        self.clear_needs_barrier();
    }

    /// Returns whether this box's finalizer may resurrect dead allocations.
    #[inline]
    pub(crate) fn can_resurrect(&self) -> bool {
        self.ref_count.get() & CAN_RESURRECT_BIT != 0
    }

    /// Returns the [`GcHeader`]'s current ref count.
    #[inline]
    pub(crate) fn ref_count(&self) -> u32 {
        self.ref_count.get() & REF_COUNT_MASK
    }

    /// Returns the raw `non_root_count` word (including the 2-bit mark epoch).
    #[inline]
    pub(crate) fn raw_non_root_count(&self) -> u32 {
        self.non_root_count.get()
    }

    /// Returns the [`GcHeader`]'s current non-roots count
    #[inline]
    pub(crate) fn non_root_count(&self) -> u32 {
        self.non_root_count.get() & NON_ROOTS_MASK
    }

    /// Increments [`GcHeader`]'s non-roots count.
    #[inline]
    pub(crate) fn inc_non_root_count(&self) {
        let non_root_count = self.non_root_count.get();
        let ref_count = self.ref_count.get() & REF_COUNT_MASK;

        // A marked object already lives through the collection. Both mark bits
        // (`MARK_A` and `MARK_B`) exceed every valid reference count (`<= REF_COUNT_MASK`),
        // so only unmarked targets (which have `non_root_count` cleared to 0 before
        // `trace_non_roots`) are counted.
        if non_root_count < ref_count {
            self.non_root_count.set(non_root_count + 1);
        } else {
            debug_assert!(
                non_root_count & MARK_BITS != 0 || non_root_count == ref_count,
                "non_root_count exceeded ref_count: state corruption detected \
                 (only reachable via direct field writes that bypass the saturation cap)"
            );
        }
    }

    /// Decreases [`GcHeader`]'s current non-roots count.
    #[inline]
    pub(crate) fn reset_non_root_count(&self) {
        let val = self.non_root_count.get();
        let cleared = val & !NON_ROOTS_MASK;
        if val != cleared {
            self.non_root_count.set(cleared);
        }
    }

    /// Returns whether [`GcHeader`] is marked in the collection with `mark_bit`.
    #[inline]
    pub(crate) fn is_marked_with(&self, mark_bit: u32) -> bool {
        debug_assert!(mark_bit == MARK_A || mark_bit == MARK_B);
        self.non_root_count.get() & mark_bit != 0
    }

    /// Returns whether [`GcHeader`] carries either mark epoch bit.
    ///
    /// Outside of a collection, a box carries a mark bit if and only if it is old.
    #[inline]
    pub(crate) fn is_marked_any(&self) -> bool {
        self.non_root_count.get() & MARK_BITS != 0
    }

    /// Classifies a header during Phase 0.5 pre-sweep in a single check, clearing any stale
    /// previous-epoch mark bit on unmarked boxes kept for `trace_non_roots`.
    ///
    /// Because resurrecting boxes carry `CAN_RESURRECT_BIT` in `ref_count`, `self.ref_count.get() == 0`
    /// holds if and only if `ref_count == 0 && !can_resurrect()`.
    ///
    /// Must only be called after Phase 0 marking and before `trace_non_roots`.
    #[inline]
    pub(crate) fn pre_sweep_state(&self, mark_bit: u32) -> PreSweepState {
        debug_assert!(mark_bit == MARK_A || mark_bit == MARK_B);
        let rc = self.ref_count.get();
        let nrc = self.non_root_count.get();
        if nrc == mark_bit {
            PreSweepState::Marked
        } else if nrc >= DROPPED_MASK {
            if nrc == DROPPED_MASK {
                PreSweepState::AlreadyDropped
            } else {
                PreSweepState::AlreadyDroppedBoxed
            }
        } else if rc == 0 {
            PreSweepState::UnmarkedZeroRc
        } else {
            if nrc != 0 {
                self.non_root_count.set(0);
            }
            PreSweepState::UnmarkedKeep
        }
    }

    /// Marks this header as already finalized and dropped during Phase 0.5 zero-RC cascade.
    /// `boxed` is `true` only for heap-boxed allocations whose `Box` memory is freed when their
    /// tracking vector entry is removed; arena-backed boxes are released or lease-deferred inline.
    #[inline]
    pub(crate) fn set_dropped(&self, boxed: bool) {
        self.non_root_count.set(if boxed {
            DROPPED_BOXED_MASK
        } else {
            DROPPED_MASK
        });
    }

    /// Returns `Some(is_boxed)` if this header was already finalized and dropped during Phase 0.5
    /// zero-RC cascade.
    #[inline]
    pub(crate) fn dropped_boxed(&self) -> Option<bool> {
        let nrc = self.non_root_count.get();
        if nrc >= DROPPED_MASK {
            Some(nrc != DROPPED_MASK)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn inc_ref_count(&self) {
        // Mark this as `cold` since the ref count will
        // (almost) never overflow.
        #[cold]
        #[inline(never)]
        fn overflow_panic() {
            panic!("too many references to a gc allocation");
        }

        let next = self.ref_count.get().wrapping_add(1);

        // `ref_count` uses bits `0..30` (matching `NON_ROOTS_MASK`), with `CAN_RESURRECT_BIT` in
        // bit 30. Wrapping bits `0..30` from `REF_COUNT_MASK` to `0` would either corrupt
        // `CAN_RESURRECT_BIT` or exceed `NON_ROOTS_MASK`, so panic before writing.
        if (next & REF_COUNT_MASK) == 0 {
            overflow_panic();
        }

        self.ref_count.set(next);
    }

    #[inline]
    pub(crate) fn dec_ref_count(&self) {
        debug_assert_ne!(self.ref_count.get() & REF_COUNT_MASK, 0);
        self.ref_count.set(self.ref_count.get() - 1);
    }

    /// Decrements the reference count when `raw_ref_count > 1` (shared or resurrecting) and
    /// returns `true`. Returns `false` without modifying `ref_count` when `raw_ref_count == 1`
    /// (last reference to a non-resurrecting box), allowing callers to defer the final decrement.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn try_dec_shared_ref_count(&self) -> bool {
        let rc = self.ref_count.get();
        debug_assert_ne!(rc & REF_COUNT_MASK, 0);
        if rc > 1 {
            self.ref_count.set(rc - 1);
            true
        } else {
            false
        }
    }

    /// Decrements the reference count and returns `(is_zero, raw_non_root_count)` using adjacent
    /// header reads so codegen can pair them into a single load-pair instruction.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn dec_ref_count_with_non_root_count(&self) -> (bool, u32) {
        let rc = self.ref_count.get();
        let nrc = self.non_root_count.get();
        debug_assert_ne!(rc & REF_COUNT_MASK, 0);
        let next = rc - 1;
        self.ref_count.set(next);
        (next == 0, nrc)
    }

    /// Check if the gc object is rooted.
    ///
    /// # Note
    ///
    /// This only gives valid result if we have run through the
    /// tracing non roots phase.
    #[inline]
    pub(crate) fn is_rooted(&self) -> bool {
        self.non_root_count() < self.ref_count()
    }

    /// Sets [`GcHeader`]'s mark bit for `mark_bit` while preserving `non_root_count`.
    #[inline]
    #[cfg(test)]
    pub(crate) fn mark(&self) {
        self.non_root_count.set(self.non_root_count.get() | MARK_A);
    }

    /// Sets [`GcHeader`]'s mark bit to `mark_bit` and resets its non-root count (and any previous
    /// epoch bit) to 0 in a single store.
    #[inline]
    pub(crate) fn mark_and_reset_with(&self, mark_bit: u32) {
        debug_assert!(mark_bit == MARK_A || mark_bit == MARK_B);
        self.non_root_count.set(mark_bit);
    }

    /// Clears all mark bits while preserving `non_root_count`.
    #[inline]
    #[cfg(test)]
    pub(crate) fn unmark(&self) {
        self.non_root_count
            .set(self.non_root_count.get() & !MARK_BITS);
    }

    /// Clears both mark epoch bits and the non-root count in a single zero store.
    #[inline]
    pub(crate) fn clear_mark_and_non_root_count(&self) {
        debug_assert_eq!(self.non_root_count(), 0);
        self.non_root_count.set(0);
    }
}

impl fmt::Debug for GcHeader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GcHeader")
            .field("marked", &self.is_marked_any())
            .field("can_resurrect", &self.can_resurrect())
            .field("ref_count", &self.ref_count())
            .field("non_root_count", &self.non_root_count())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sweep_header_does_not_borrow_the_free_list_link() {
        use crate::{GcErasedPointer, arena};
        use std::ptr::NonNull;

        #[repr(C)]
        struct ReleasedSlot {
            header: GcHeader,
            link: Option<arena::Slot>,
        }

        assert_eq!(std::mem::offset_of!(ReleasedSlot, link), arena::LINK_OFFSET);
        let mut slot = ReleasedSlot {
            header: GcHeader::new(),
            link: Some(NonNull::dangling()),
        };
        slot.header.set_dropped(false);
        let node: GcErasedPointer = NonNull::from(&mut slot).cast();
        // Simulate the arena replacing the vtable through its own pointer.
        // Miri checks that subsequent reads through `node` skip this word.
        slot.link = None;
        // SAFETY: The slot still contains its initialized header at offset zero.
        let header = unsafe { GcHeader::from_erased(&node) };
        assert_eq!(
            header.pre_sweep_state(MARK_A),
            PreSweepState::AlreadyDropped
        );
        header.dec_ref_count();
        assert_eq!(header.ref_count(), 0);
        assert!(slot.link.is_none());
    }

    #[test]
    fn non_root_count_skips_marked_objects() {
        let header = GcHeader::new();
        header.mark();

        header.inc_non_root_count();
        assert!(header.is_marked_with(MARK_A));
        assert_eq!(header.non_root_count(), 0);

        header.unmark();
        header.inc_non_root_count();
        assert_eq!(header.non_root_count(), 1);
    }

    #[test]
    fn reset_preserves_mark() {
        let header = GcHeader::new();
        header.inc_non_root_count();
        header.mark();

        header.reset_non_root_count();
        assert_eq!(header.non_root_count(), 0);
        assert!(header.is_marked_with(MARK_A));
    }

    #[test]
    #[should_panic(expected = "too many references to a gc allocation")]
    fn inc_ref_panics() {
        let header = GcHeader::new();
        header.ref_count.set(REF_COUNT_MASK);

        header.inc_ref_count();
    }

    #[test]
    #[should_panic(expected = "too many references to a gc allocation")]
    fn inc_ref_panics_resurrecting() {
        let header = GcHeader::new_with_resurrect(true);
        header.ref_count.set(CAN_RESURRECT_BIT | REF_COUNT_MASK);

        header.inc_ref_count();
    }

    #[test]
    fn is_rooted_before_saturation() {
        let header = GcHeader::new();
        header.inc_ref_count();

        header.inc_non_root_count();
        assert!(header.is_rooted());

        header.inc_non_root_count();
        assert!(!header.is_rooted());
    }

    #[test]
    fn saturation_at_higher_ref_count() {
        let header = GcHeader::new();
        header.inc_ref_count();
        header.inc_ref_count();

        header.inc_non_root_count();
        header.inc_non_root_count();
        header.inc_non_root_count(); // saturates at ref_count
        header.inc_non_root_count(); // no-op
        assert_eq!(header.non_root_count(), 3);
        assert!(!header.is_rooted());
    }

    #[test]
    fn unmark_preserves_non_root_count() {
        let header = GcHeader::new();
        header.inc_ref_count();
        header.inc_non_root_count();
        header.mark();
        header.unmark();
        assert_eq!(header.non_root_count(), 1);
    }

    #[test]
    #[should_panic(expected = "too many references to a gc allocation")]
    fn inc_ref_panics_no_pre_sweep() {
        let header = GcHeader::new();
        header.ref_count.set(NO_PRE_SWEEP_BIT | REF_COUNT_MASK);

        header.inc_ref_count();
    }

    #[test]
    fn no_pre_sweep_skips_pre_sweep_and_cascade_without_resurrecting() {
        let header = GcHeader::new();
        header.set_no_pre_sweep();
        assert!(!header.can_resurrect());
        assert_eq!(header.ref_count(), 1);
        assert!(header.is_rooted());

        // Decrementing the last counted reference succeeds inline and never signals zero-RC cascade.
        assert!(header.try_dec_shared_ref_count());
        assert_eq!(header.ref_count(), 0);
        assert!(!header.is_rooted());
        assert_eq!(header.pre_sweep_state(MARK_A), PreSweepState::UnmarkedKeep);

        // Re-acquiring from zero RC works and dec_ref_count_with_non_root_count also never signals zero.
        header.inc_ref_count();
        assert_eq!(header.ref_count(), 1);
        let (is_zero, nrc) = header.dec_ref_count_with_non_root_count();
        assert!(!is_zero);
        assert_eq!(nrc, 0);
        assert_eq!(header.ref_count(), 0);
    }

    #[test]
    #[should_panic(expected = "too many references to a gc allocation")]
    fn inc_ref_panics_needs_barrier() {
        let header = GcHeader::new();
        header
            .ref_count
            .set(NO_PRE_SWEEP_BIT | NEEDS_BARRIER_BIT | REF_COUNT_MASK);

        header.inc_ref_count();
    }

    #[test]
    fn needs_barrier_tracks_promotion_and_demotion() {
        // Plain box (without NO_PRE_SWEEP_BIT) never gets NEEDS_BARRIER_BIT on promotion.
        let plain = GcHeader::new();
        plain.promote_to_old_barrier();
        assert!(!plain.needs_barrier());

        // Box with NO_PRE_SWEEP_BIT arms NEEDS_BARRIER_BIT on promotion and clears it on demotion.
        let header = GcHeader::new();
        header.set_no_pre_sweep();
        assert!(!header.needs_barrier());
        header.promote_to_old_barrier();
        assert!(header.needs_barrier());
        assert_eq!(header.ref_count(), 1);
        assert!(!header.can_resurrect());
        assert_eq!(header.pre_sweep_state(MARK_A), PreSweepState::UnmarkedKeep);

        header.mark_and_reset_with(MARK_A);
        header.clear_mark_and_barrier();
        assert!(!header.is_marked_any());
        assert!(!header.needs_barrier());
        assert_eq!(header.ref_count(), 1);
    }

    /// Verifies `debug_assert!` panics if `inc_non_root_count` exceeds `ref_count`.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "non_root_count exceeded ref_count: state corruption detected")]
    fn debug_assert_fires_when_non_root_exceeds_ref_count() {
        let header = GcHeader::new();
        // Corrupt the state to bypass the cap.
        header.non_root_count.set(2);
        header.inc_non_root_count(); // triggers debug_assert_eq!
    }
}
