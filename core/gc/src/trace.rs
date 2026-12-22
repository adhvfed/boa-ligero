use std::{
    any::TypeId,
    borrow::{Cow, ToOwned},
    cell::{Cell, OnceCell},
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, LinkedList, VecDeque},
    hash::{BuildHasher, Hash},
    marker::PhantomData,
    num::{
        NonZeroI8, NonZeroI16, NonZeroI32, NonZeroI64, NonZeroI128, NonZeroIsize, NonZeroU8,
        NonZeroU16, NonZeroU32, NonZeroU64, NonZeroU128, NonZeroUsize,
    },
    path::{Path, PathBuf},
    ptr::NonNull,
    rc::Rc,
    sync::atomic,
    time::{Instant, SystemTime},
};

use crate::GcErasedPointer;

const PREFETCH_DISTANCE: usize = 16;

#[allow(clippy::inline_always)]
#[inline(always)]
fn on_marked_node(node: GcErasedPointer, header: &crate::internals::GcHeader, rc: u32) {
    if (rc & crate::internals::IN_UNCOUNTED_LIST_BIT) != 0 {
        let is_young = (rc & crate::internals::NEEDS_BARRIER_BIT) == 0;
        if is_young {
            header.promote_to_old_barrier();
        }
        // SAFETY: Every `IN_UNCOUNTED_LIST_BIT` box lives in a live arena `Page`.
        unsafe { crate::arena::Arena::mark_uncounted_slot(node.cast(), is_young) };
    }
}

#[allow(clippy::inline_always, clippy::cast_ptr_alignment)]
#[inline(always)]
unsafe fn can_skip_leaf_push(
    node: GcErasedPointer,
    rc: u32,
    mark_bit: u32,
    leaf_edge_offset: usize,
    leaf_edge_mask: usize,
) -> bool {
    if (rc & crate::internals::LEAF_TRACE_BIT) != 0 && leaf_edge_offset != 0 {
        // SAFETY: Boxes carrying `LEAF_TRACE_BIT` guarantee a single live `GcBox` pointer
        // at `leaf_edge_offset` (masked with `!leaf_edge_mask`) as their sole outgoing GC edge.
        let raw = unsafe {
            *node
                .as_ptr()
                .cast::<u8>()
                .add(leaf_edge_offset)
                .cast::<usize>()
        };
        let edge = (raw & !leaf_edge_mask) as *const crate::GcBox<crate::pointers::NonTraceable>;
        // SAFETY: `edge` is a live `GcBox` in the current heap.
        if !edge.is_null() && unsafe { (*edge).header.raw_non_root_count() } == mark_bit {
            return true;
        }
    }
    false
}

/// A stack used to trace [`crate::Gc<T>`] non-recursively.
#[doc(hidden)]
#[allow(missing_debug_implementations)]
#[repr(C)]
pub struct Tracer {
    cur: *mut GcErasedPointer,
    end: *mut GcErasedPointer,
    mark_bit: u32,
    base: *mut GcErasedPointer,
    marked_count: usize,
    leaf_edge_offset: usize,
    leaf_edge_mask: usize,
    // Delay cold header checks until other edges have been visited. Entries
    // fill from index zero, then overwrite the oldest in circular order.
    // Each displaced pointer goes through the ordinary mark-once check.
    pending: [Option<GcErasedPointer>; PREFETCH_DISTANCE],
    next_pending: usize,
    prefetch: bool,
}

/// Register-resident write cursor into [`Tracer`]'s mark stack.
///
/// Keeps the current write pointer, prefetch ring index, leaf mark count, and active mark epoch
/// bit in local variables across a batch of unchecked enqueues so LLVM does not reload or store
/// them back to [`Tracer`] after every pushed edge, writing them back once when finished.
#[doc(hidden)]
#[allow(missing_debug_implementations)]
pub struct MarkCursor<'a> {
    tracer: &'a mut Tracer,
    cur: *mut GcErasedPointer,
    next_pending: usize,
    leaf_marked: usize,
    mark_bit: u32,
}

impl MarkCursor<'_> {
    /// Schedules a strong edge for marking, prefetching the target before checking its header.
    ///
    /// # Safety
    ///
    /// The cursor must have capacity for one entry.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub unsafe fn enqueue_prefetched_unchecked<T: Trace + ?Sized>(&mut self, gc: &crate::Gc<T>) {
        let node = gc.as_erased_pointer();
        if !self.tracer.prefetch {
            // SAFETY: Forwarded to the caller.
            unsafe { self.enqueue_erased_ptr_unchecked(node) };
            return;
        }
        const { assert!(PREFETCH_DISTANCE.is_power_of_two()) };
        crate::prefetch_header_and_payload(node);
        let slot = self.next_pending & (PREFETCH_DISTANCE - 1);
        self.next_pending = (slot + 1) & (PREFETCH_DISTANCE - 1);
        if let Some(ready) = self.tracer.pending[slot].replace(node) {
            // SAFETY: Each replacement pushes at most one entry.
            unsafe { self.enqueue_erased_ptr_unchecked(ready) };
        }
    }

    /// Marks `gc`'s box if unmarked and pushes it onto the mark stack without a capacity check.
    ///
    /// # Safety
    ///
    /// The caller must ensure `self.cur < self.tracer.end` before calling this method.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub unsafe fn enqueue_gc_unchecked<T: Trace + ?Sized>(&mut self, gc: &crate::Gc<T>) {
        // SAFETY: Forwarded to caller's contract.
        unsafe { self.enqueue_erased_ptr_unchecked(gc.as_erased_pointer()) };
    }

    /// Marks `gc`'s box if unmarked and pushes it onto the mark stack without a capacity check.
    ///
    /// # Safety
    ///
    /// The caller must ensure `self.cur < self.tracer.end` before calling this method.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub unsafe fn enqueue_gc_erased_unchecked(&mut self, gc: &crate::GcErased) {
        // SAFETY: Forwarded to caller's contract.
        unsafe { self.enqueue_erased_ptr_unchecked(gc.as_erased_pointer()) };
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    unsafe fn enqueue_erased_ptr_unchecked(&mut self, node: GcErasedPointer) {
        // SAFETY: All enqueued nodes are live GC boxes belonging to the current heap.
        let node_ref = unsafe { node.as_ref() };
        let prev_nrc = node_ref.header.raw_non_root_count();
        if prev_nrc != self.mark_bit {
            node_ref.header.mark_and_reset_with(self.mark_bit);
            let rc = node_ref.header.raw_ref_count();
            if (prev_nrc & self.mark_bit) == 0 {
                on_marked_node(node, &node_ref.header, rc);
            }
            // SAFETY: Forwarded to `LEAF_TRACE_BIT` invariant.
            if unsafe {
                can_skip_leaf_push(
                    node,
                    rc,
                    self.mark_bit,
                    self.tracer.leaf_edge_offset,
                    self.tracer.leaf_edge_mask,
                )
            } {
                self.leaf_marked += 1;
                return;
            }
            // SAFETY: Caller guarantees `self.cur < self.tracer.end`.
            unsafe {
                debug_assert!(self.cur < self.tracer.end);
                self.cur.write(node);
                self.cur = self.cur.add(1);
            }
        }
    }

    /// Number of mark-stack slots currently available without reallocating.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    #[must_use]
    pub fn remaining_capacity(&self) -> usize {
        // SAFETY: `self.cur <= self.tracer.end` within the same `Vec` allocation.
        unsafe { self.tracer.end.offset_from(self.cur).cast_unsigned() }
    }

    /// Pops the top node from the mark stack if non-empty and its vtable matches
    /// `expected_vtable`, issuing the same lookahead prefetches as `Tracer::trace_stack`
    /// and crediting `marked_count`.
    ///
    /// # Safety
    ///
    /// All queued pointers in the mark stack must be valid live `GcBox` allocations.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub unsafe fn pop_same_vtable(
        &mut self,
        expected_vtable: *const crate::internals::VTable,
    ) -> Option<GcErasedPointer> {
        let base = self.tracer.base;
        if self.cur > base {
            // SAFETY: `self.cur > base`, so `self.cur.sub(1)` holds an initialized queued pointer.
            let next = unsafe { *self.cur.sub(1) };
            // SAFETY: Every queued pointer is a valid live `GcBox`.
            if std::ptr::eq(unsafe { next.as_ref() }.vtable, expected_vtable) {
                // SAFETY: `self.cur > base`, so decrementing stays within the allocation.
                self.cur = unsafe { self.cur.sub(1) };
                self.leaf_marked += 1;
                if self.cur > base {
                    // SAFETY: `self.cur > base`, so `self.cur.sub(1)` is initialized.
                    let peek = unsafe { (*self.cur.sub(1)).as_ptr().cast::<u8>() };
                    crate::prefetch_read(peek);
                    #[cfg(not(target_vendor = "apple"))]
                    crate::prefetch_read(peek.wrapping_add(64));
                    // SAFETY: `self.cur` and `base` lie within the same allocation.
                    if unsafe { self.cur.offset_from(base) } >= 3 {
                        // SAFETY: At least 3 elements remain.
                        crate::prefetch_read(unsafe { (*self.cur.sub(3)).as_ptr() });
                    }
                }
                return Some(next);
            }
        }
        None
    }

    /// Commits the updated mark-stack cursor back to the owning [`Tracer`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn finish(self) {
        self.tracer.cur = self.cur;
        self.tracer.next_pending = self.next_pending;
        self.tracer.marked_count += self.leaf_marked;
    }
}

impl Drop for Tracer {
    fn drop(&mut self) {
        // SAFETY: `base <= cur <= end` within the same `Vec` allocation (or all equal dangling).
        let cap = unsafe { self.end.offset_from(self.base).cast_unsigned() };
        if cap != 0 {
            let len = unsafe { self.cur.offset_from(self.base).cast_unsigned() };
            // SAFETY: `base`, `len`, `cap` originated from `Vec<GcErasedPointer>`.
            drop(unsafe { Vec::from_raw_parts(self.base, len, cap) });
        }
    }
}

impl Tracer {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::from_vec(Vec::new(), crate::internals::MARK_A, true, 0, 0)
    }

    pub(crate) fn from_vec(
        mut stack: Vec<GcErasedPointer>,
        mark_bit: u32,
        prefetch: bool,
        leaf_edge_offset: usize,
        leaf_edge_mask: usize,
    ) -> Self {
        stack.clear();
        let mut stack = std::mem::ManuallyDrop::new(stack);
        let base = stack.as_mut_ptr();
        let cap = stack.capacity();
        // SAFETY: `base.add(cap)` is the one-past-the-end pointer of `stack`.
        let end = unsafe { base.add(cap) };
        Self {
            cur: base,
            end,
            mark_bit,
            base,
            marked_count: 0,
            leaf_edge_offset,
            leaf_edge_mask,
            pending: [None; PREFETCH_DISTANCE],
            next_pending: 0,
            prefetch,
        }
    }

    #[inline]
    pub(crate) const fn mark_bit(&self) -> u32 {
        self.mark_bit
    }

    fn take_raw_vec(&mut self) -> Vec<GcErasedPointer> {
        // SAFETY: `base <= cur <= end` within the same `Vec` allocation (or all equal dangling).
        let cap = unsafe { self.end.offset_from(self.base).cast_unsigned() };
        let len = unsafe { self.cur.offset_from(self.base).cast_unsigned() };
        let base = self.base;
        let dangling = NonNull::dangling().as_ptr();
        self.base = dangling;
        self.cur = dangling;
        self.end = dangling;
        if cap == 0 {
            Vec::new()
        } else {
            // SAFETY: `base`, `len`, `cap` originated from `Vec<GcErasedPointer>`.
            unsafe { Vec::from_raw_parts(base, len, cap) }
        }
    }

    fn store_raw_vec(&mut self, stack: Vec<GcErasedPointer>) {
        let mut stack = std::mem::ManuallyDrop::new(stack);
        let base = stack.as_mut_ptr();
        let len = stack.len();
        let cap = stack.capacity();
        self.base = base;
        // SAFETY: `len <= cap` for a valid `Vec`.
        self.cur = unsafe { base.add(len) };
        self.end = unsafe { base.add(cap) };
    }

    pub(crate) fn into_vec(mut self) -> Vec<GcErasedPointer> {
        let vec = self.take_raw_vec();
        std::mem::forget(self);
        vec
    }

    pub(crate) fn take_stack(&mut self) -> Vec<GcErasedPointer> {
        debug_assert!(self.is_empty());
        self.take_raw_vec()
    }

    pub(crate) fn restore_stack(&mut self, mut stack: Vec<GcErasedPointer>) {
        drop(self.take_raw_vec());
        stack.clear();
        self.store_raw_vec(stack);
    }

    #[inline]
    pub(crate) fn marked_count(&self) -> usize {
        self.marked_count
    }

    #[cold]
    #[inline(never)]
    fn push_slow(&mut self, node: GcErasedPointer) {
        let mut vec = self.take_raw_vec();
        vec.push(node);
        self.store_raw_vec(vec);
    }

    /// Returns how many additional nodes can be enqueued without reallocating the mark stack.
    #[doc(hidden)]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    #[must_use]
    pub fn remaining_capacity(&self) -> usize {
        // SAFETY: `self.cur <= self.end` within the same backing allocation.
        unsafe { self.end.offset_from(self.cur).cast_unsigned() }
    }

    /// Ensures the mark stack can hold at least `additional` more nodes without reallocating.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub fn reserve(&mut self, additional: usize) {
        let mut vec = self.take_raw_vec();
        vec.reserve(additional);
        self.store_raw_vec(vec);
    }

    /// Opens a register-resident write cursor into the mark stack for batch unchecked enqueues.
    #[doc(hidden)]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn unchecked_cursor(&mut self) -> MarkCursor<'_> {
        let cur = self.cur;
        let next_pending = self.next_pending;
        let mark_bit = self.mark_bit;
        MarkCursor {
            tracer: self,
            cur,
            next_pending,
            leaf_marked: 0,
            mark_bit,
        }
    }

    /// Marks `gc`'s box if unmarked and pushes it onto the mark stack without a capacity check.
    ///
    /// # Safety
    ///
    /// The caller must ensure `self.remaining_capacity() >= 1` before calling this method.
    #[doc(hidden)]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub unsafe fn enqueue_gc_unchecked<T: Trace + ?Sized>(&mut self, gc: &crate::Gc<T>) {
        let node = gc.as_erased_pointer();
        // SAFETY: All enqueued nodes are live GC boxes belonging to the current heap.
        let node_ref = unsafe { node.as_ref() };
        let prev_nrc = node_ref.header.raw_non_root_count();
        if prev_nrc != self.mark_bit {
            node_ref.header.mark_and_reset_with(self.mark_bit);
            let rc = node_ref.header.raw_ref_count();
            if (prev_nrc & self.mark_bit) == 0 {
                on_marked_node(node, &node_ref.header, rc);
            }
            // SAFETY: Forwarded to `LEAF_TRACE_BIT` invariant.
            if unsafe {
                can_skip_leaf_push(
                    node,
                    rc,
                    self.mark_bit,
                    self.leaf_edge_offset,
                    self.leaf_edge_mask,
                )
            } {
                self.marked_count += 1;
                return;
            }
            debug_assert!(self.cur < self.end);
            // SAFETY: Caller guarantees `self.cur < self.end`.
            unsafe {
                self.cur.write(node);
                self.cur = self.cur.add(1);
            }
        }
    }

    #[inline]
    pub(crate) fn enqueue(&mut self, node: GcErasedPointer) {
        // SAFETY: All enqueued nodes are live GC boxes belonging to the current heap.
        let node_ref = unsafe { node.as_ref() };
        let prev_nrc = node_ref.header.raw_non_root_count();
        if prev_nrc != self.mark_bit {
            node_ref.header.mark_and_reset_with(self.mark_bit);
            let rc = node_ref.header.raw_ref_count();
            if (prev_nrc & self.mark_bit) == 0 {
                on_marked_node(node, &node_ref.header, rc);
            }
            // SAFETY: Forwarded to `LEAF_TRACE_BIT` invariant.
            if unsafe {
                can_skip_leaf_push(
                    node,
                    rc,
                    self.mark_bit,
                    self.leaf_edge_offset,
                    self.leaf_edge_mask,
                )
            } {
                self.marked_count += 1;
                return;
            }
            if self.cur < self.end {
                // SAFETY: `self.cur < self.end`, so the slot is within the allocated buffer.
                unsafe {
                    self.cur.write(node);
                    self.cur = self.cur.add(1);
                }
            } else {
                self.push_slow(node);
            }
        }
    }

    /// Marks `node` directly and traces its descendants without pushing `node` itself onto the
    /// work stack. Returns `true` if tracing `node` discovered and marked any other node.
    ///
    /// # Safety
    ///
    /// `node` must point to a valid, unmarked GC box belonging to the current heap.
    #[inline]
    pub(crate) unsafe fn trace_single_root(&mut self, node: GcErasedPointer) -> bool {
        debug_assert!(self.is_empty());
        // SAFETY: Caller guarantees `node` is a valid, unmarked GC box.
        let node_ref = unsafe { node.as_ref() };
        node_ref.header.mark_and_reset_with(self.mark_bit);
        let rc = node_ref.header.raw_ref_count();
        on_marked_node(node, &node_ref.header, rc);
        self.marked_count += 1;
        let before = self.marked_count;
        let trace_fn = node_ref.trace_fn();
        // SAFETY: `trace_fn` comes from `node`'s own vtable.
        unsafe { trace_fn(node, self) };
        if !self.is_empty() {
            // SAFETY: All pointers enqueued by `trace_fn` are valid live GC boxes.
            unsafe { self.trace_until_empty() };
        }
        self.marked_count > before
    }

    /// Traces through all queued nodes until the stack is empty.
    ///
    /// # Safety
    ///
    /// All pointers inside the stack must point to valid memory.
    pub(crate) unsafe fn trace_until_empty(&mut self) {
        loop {
            // SAFETY: Every marked entry was enqueued from a live strong edge.
            unsafe { self.trace_stack() };
            if self.pending[0].is_none() {
                return;
            }
            // Partial batches always occupy a contiguous prefix. Once full,
            // the ring stays full until this drain. No trace callbacks run
            // while draining, and enqueue checks capacity for every entry.
            self.next_pending = 0;
            for slot in 0..self.pending.len() {
                let Some(node) = self.pending[slot].take() else {
                    break;
                };
                self.enqueue(node);
            }
        }
    }

    /// Traces already marked nodes. Callers must finish processing pending
    /// edges before using the marked count or handing off the stack.
    #[inline]
    unsafe fn trace_stack(&mut self) {
        let mut count = 0usize;
        let mut cur = self.cur;
        let mut base = self.base;
        while cur > base {
            // SAFETY: `cur > base`, so `cur.sub(1)` holds an initialized queued pointer.
            let node = unsafe {
                cur = cur.sub(1);
                let node = *cur;
                self.cur = cur;
                if cur > base {
                    let next = (*cur.sub(1)).as_ptr().cast::<u8>();
                    crate::prefetch_read(next);
                    #[cfg(not(target_vendor = "apple"))]
                    crate::prefetch_read(next.wrapping_add(64));
                    if cur.offset_from(base) >= 3 {
                        crate::prefetch_read((*cur.sub(3)).as_ptr());
                    }
                }
                node
            };
            count += 1;
            // SAFETY: The caller guarantees all queued pointers are valid.
            let trace_fn = unsafe { node.as_ref() }.trace_fn();

            // SAFETY: The function pointer is appropriate for this node type because we extract it from its VTable.
            // Additionally, the node pointer is valid per the caller's guarantee.
            unsafe { trace_fn(node, self) };
            cur = self.cur;
            base = self.base;
        }
        self.marked_count += count;
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.cur == self.base && self.pending[0].is_none()
    }
}

/// Substitute for the [`Drop`] trait for garbage collected types.
pub trait Finalize {
    /// Cleanup logic for a type.
    fn finalize(&self) {}
}

/// The Trace trait, which needs to be implemented on garbage-collected objects.
///
/// # Safety
///
/// - An incorrect implementation of the trait can result in heap overflows, data corruption,
///   use-after-free, or Undefined Behaviour in general.
///
/// - Calling any of the functions marked as `unsafe` outside of the context of the garbage collector
///   can result in Undefined Behaviour.
pub unsafe trait Trace: Finalize {
    /// Whether running finalizers on this type or any contained field may run custom code
    /// capable of resurrecting an unreachable allocation.
    ///
    /// Defaults to `true` so unknown or derived types conservatively run the post-finalize
    /// resurrection pass.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn needs_finalize_resurrection_check() -> bool
    where
        Self: Sized,
    {
        true
    }

    /// Finalizes and drops `*this` during GC sweep (`!crate::finalizer_safe()`) when no
    /// unreachable object in the collection can resurrect.
    ///
    /// # Safety
    ///
    /// - `this` must point to a valid, initialized `Self` inside a `GcBox<Self>`.
    /// - Must be called at most once, only while `!crate::finalizer_safe()`, and `*this`
    ///   must not be read or dropped afterwards.
    #[doc(hidden)]
    #[inline]
    unsafe fn finalize_and_drop_in_sweep(this: *mut Self, _cascade: &crate::CascadeSink)
    where
        Self: Sized,
    {
        // SAFETY: Caller guarantees `this` points to an initialized `Self` during sweep
        // and will not be used or dropped afterwards.
        unsafe {
            Self::run_finalizer(&*this);
            std::ptr::drop_in_place(this);
        }
    }

    /// Finalizes and drops `self` in place during GC sweep (`!crate::finalizer_safe()`) when no
    /// unreachable object in the collection can resurrect.
    ///
    /// Unlike [`Self::finalize_and_drop_in_sweep`], this method does not require `Self: Sized`,
    /// allowing unsized wrapper types such as `ObjectData<T: ?Sized>` to forward sweep drop
    /// specialization to `T`.
    ///
    /// # Safety
    ///
    /// - Must be called at most once, only while `!crate::finalizer_safe()`.
    /// - `self` must not be read or dropped afterwards.
    #[doc(hidden)]
    #[inline]
    unsafe fn finalize_and_drop_in_sweep_in_place(&mut self, _cascade: &crate::CascadeSink) {
        // SAFETY: Caller guarantees `self` is initialized during sweep and will not be used or
        // dropped afterwards.
        unsafe {
            Self::run_finalizer(self);
            std::ptr::drop_in_place(self);
        }
    }

    /// Finalizes and drops `*this` inside an extended arena `GcBox<Self>` whose trailing
    /// payload sits at `own_payload`, returning what remains of the slot.
    ///
    /// When `*this` still exclusively owned the [`crate::RawTrailingStorage`] lease at
    /// `own_payload`, an implementation can consume it without touching the trailing owner header
    /// word and return [`crate::DropStorage::Release`] directly. Otherwise it must release its
    /// own storage normally and return [`crate::release_dropped_head_from_payload`]`(own_payload)`.
    ///
    /// # Safety
    ///
    /// Same as [`Self::finalize_and_drop_in_sweep`]; additionally, `own_payload` must be the
    /// exact trailing payload address of `this`'s owning extended `GcBox<Self>`.
    #[doc(hidden)]
    #[inline]
    unsafe fn finalize_and_drop_extended_in_sweep(
        this: *mut Self,
        own_payload: NonNull<u8>,
        cascade: &crate::CascadeSink,
    ) -> crate::internals::DropStorage
    where
        Self: Sized,
    {
        // SAFETY: Forwarded to caller's contract.
        unsafe {
            Self::finalize_and_drop_in_sweep(this, cascade);
            crate::trailing::release_dropped_head_from_payload(own_payload)
        }
    }

    /// Optional fast batch-trace hook called by `VTable::trace_fn` when `Self` can trace
    /// consecutive same-vtable boxes on the mark stack in a single tight loop without
    /// returning through indirect dispatch.
    ///
    /// # Safety
    ///
    /// `first` must point to a valid live `GcBox<Self>`, and every pointer on `tracer`'s
    /// mark stack must point to a valid live `GcBox`.
    #[doc(hidden)]
    #[inline]
    unsafe fn trace_batch(first: GcErasedPointer, tracer: &mut Tracer)
    where
        Self: Sized + 'static,
    {
        // SAFETY: Caller guarantees `first` is `GcBox<Self>`.
        let value = unsafe { first.cast::<crate::GcBox<Self>>().as_ref().value() };
        // SAFETY: Forwarded to `Trace::trace`.
        unsafe { Self::trace(value, tracer) };
    }

    /// Marks all contained `Gc`s.
    ///
    /// # Safety
    ///
    /// See [`Trace`].
    unsafe fn trace(&self, tracer: &mut Tracer);

    /// Trace handles located in GC heap, and mark them as non root.
    ///
    /// # Safety
    ///
    /// See [`Trace`].
    unsafe fn trace_non_roots(&self);

    /// Runs [`Finalize::finalize`] on this object and all
    /// contained subobjects.
    fn run_finalizer(&self);
}

/// Utility macro to define an empty implementation of [`Trace`].
///
/// Use this for marking types as not containing any `Trace` types.
#[macro_export]
macro_rules! empty_trace {
    () => {
        #[inline]
        unsafe fn trace(&self, _tracer: &mut $crate::Tracer) {}
        #[inline]
        unsafe fn trace_non_roots(&self) {}
        #[inline]
        fn run_finalizer(&self) {
            $crate::Finalize::finalize(self)
        }
    };
}

/// Utility macro to manually implement [`Trace`] on a type.
///
/// You define a `this` parameter name and pass in a body, which should call `mark` on every
/// traceable element inside the body. The mark implementation will automatically delegate to the
/// correct method on the argument.
///
/// # Safety
///
/// Misusing the `mark` function may result in Undefined Behaviour.
#[macro_export]
macro_rules! custom_trace {
    ($this:ident, $marker:ident, $body:expr) => {
        #[inline]
        unsafe fn trace(&self, tracer: &mut $crate::Tracer) {
            let mut $marker = |it: &dyn $crate::Trace| {
                // SAFETY: The implementor must ensure that `trace` is correctly implemented.
                unsafe {
                    $crate::Trace::trace(it, tracer);
                }
            };
            let $this = self;
            $body
        }
        #[inline]
        unsafe fn trace_non_roots(&self) {
            fn $marker<T: $crate::Trace + ?Sized>(it: &T) {
                // SAFETY: The implementor must ensure that `trace` is correctly implemented.
                unsafe {
                    $crate::Trace::trace_non_roots(it);
                }
            }
            let $this = self;
            $body
        }
        #[inline]
        fn run_finalizer(&self) {
            fn $marker<T: $crate::Trace + ?Sized>(it: &T) {
                $crate::Trace::run_finalizer(it);
            }
            $crate::Finalize::finalize(self);
            let $this = self;
            $body
        }
    };
}

impl<T: ?Sized> Finalize for &'static T {}
// SAFETY: 'static references don't need to be traced, since they live indefinitely.
unsafe impl<T: ?Sized> Trace for &'static T {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }
    empty_trace!();
}

macro_rules! simple_empty_finalize_trace {
    ($($T:ty),*) => {
        $(
            impl Finalize for $T {}

            // SAFETY:
            // Primitive types and string types don't have inner nodes that need to be marked.
            unsafe impl Trace for $T {
                #[inline]
                fn needs_finalize_resurrection_check() -> bool {
                    false
                }
                empty_trace!();
            }
        )*
    }
}

simple_empty_finalize_trace![
    (),
    bool,
    isize,
    usize,
    i8,
    u8,
    i16,
    u16,
    i32,
    u32,
    i64,
    u64,
    i128,
    u128,
    f32,
    f64,
    char,
    TypeId,
    String,
    Rc<str>,
    PathBuf,
    Instant,
    SystemTime,
    NonZeroIsize,
    NonZeroUsize,
    NonZeroI8,
    NonZeroU8,
    NonZeroI16,
    NonZeroU16,
    NonZeroI32,
    NonZeroU32,
    NonZeroI64,
    NonZeroU64,
    NonZeroI128,
    NonZeroU128
];

impl Finalize for str {}
// SAFETY: `str` does not contain any traceable data.
unsafe impl Trace for str {
    empty_trace!();
}

impl Finalize for Path {}
// SAFETY: `Path` does not contain any traceable data.
unsafe impl Trace for Path {
    empty_trace!();
}

#[cfg(not(target_family = "wasm"))]
simple_empty_finalize_trace![
    std::fs::File,
    std::fs::FileType,
    std::net::TcpStream,
    std::net::UdpSocket
];

#[cfg(target_has_atomic = "8")]
simple_empty_finalize_trace![atomic::AtomicBool, atomic::AtomicI8, atomic::AtomicU8];

#[cfg(target_has_atomic = "16")]
simple_empty_finalize_trace![atomic::AtomicI16, atomic::AtomicU16];

#[cfg(target_has_atomic = "32")]
simple_empty_finalize_trace![atomic::AtomicI32, atomic::AtomicU32];

#[cfg(target_has_atomic = "64")]
simple_empty_finalize_trace![atomic::AtomicI64, atomic::AtomicU64];

#[cfg(target_has_atomic = "ptr")]
simple_empty_finalize_trace![atomic::AtomicIsize, atomic::AtomicUsize];

macro_rules! iter_trace {
    () => {
        #[inline]
        unsafe fn trace(&self, tracer: &mut $crate::Tracer) {
            for e in self.iter() {
                // SAFETY: The implementor must ensure that `trace` is correctly implemented.
                unsafe {
                    $crate::Trace::trace(e, tracer);
                }
            }
        }
        #[inline]
        unsafe fn trace_non_roots(&self) {
            for e in self.iter() {
                // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
                unsafe {
                    $crate::Trace::trace_non_roots(e);
                }
            }
        }
        #[inline]
        fn run_finalizer(&self) {
            $crate::Finalize::finalize(self);
            for e in self.iter() {
                $crate::Trace::run_finalizer(e);
            }
        }
    };
}

macro_rules! map_iter_trace {
    () => {
        #[inline]
        unsafe fn trace(&self, tracer: &mut $crate::Tracer) {
            for (k, v) in self {
                // SAFETY: The implementor must ensure that `trace` is correctly implemented.
                unsafe {
                    $crate::Trace::trace(k, tracer);
                    $crate::Trace::trace(v, tracer);
                }
            }
        }
        #[inline]
        unsafe fn trace_non_roots(&self) {
            for (k, v) in self {
                // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
                unsafe {
                    $crate::Trace::trace_non_roots(k);
                    $crate::Trace::trace_non_roots(v);
                }
            }
        }
        #[inline]
        fn run_finalizer(&self) {
            $crate::Finalize::finalize(self);
            for (k, v) in self {
                $crate::Trace::run_finalizer(k);
                $crate::Trace::run_finalizer(v);
            }
        }
    };
}

impl<T: Trace, const N: usize> Finalize for [T; N] {}
// SAFETY:
// All elements inside the array are correctly marked.
unsafe impl<T: Trace, const N: usize> Trace for [T; N] {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

macro_rules! fn_finalize_trace_one {
    ($ty:ty $(,$args:ident)*) => {
        impl<Ret $(,$args)*> Finalize for $ty {}
        // SAFETY:
        // Function pointers don't have inner nodes that need to be marked.
        unsafe impl<Ret $(,$args)*> Trace for $ty {
            #[inline]
            fn needs_finalize_resurrection_check() -> bool {
                false
            }
            empty_trace!();
        }
    }
}
macro_rules! fn_finalize_trace_group {
    () => {
        fn_finalize_trace_one!(extern "Rust" fn () -> Ret);
        fn_finalize_trace_one!(extern "C" fn () -> Ret);
        fn_finalize_trace_one!(unsafe extern "Rust" fn () -> Ret);
        fn_finalize_trace_one!(unsafe extern "C" fn () -> Ret);
    };
    ($($args:ident),*) => {
        fn_finalize_trace_one!(extern "Rust" fn ($($args),*) -> Ret, $($args),*);
        fn_finalize_trace_one!(extern "C" fn ($($args),*) -> Ret, $($args),*);
        fn_finalize_trace_one!(extern "C" fn ($($args),*, ...) -> Ret, $($args),*);
        fn_finalize_trace_one!(unsafe extern "Rust" fn ($($args),*) -> Ret, $($args),*);
        fn_finalize_trace_one!(unsafe extern "C" fn ($($args),*) -> Ret, $($args),*);
        fn_finalize_trace_one!(unsafe extern "C" fn ($($args),*, ...) -> Ret, $($args),*);
    }
}

macro_rules! tuple_finalize_trace {
    () => {}; // This case is handled above, by simple_finalize_empty_trace!().
    ($($args:ident),*) => {
        impl<$($args),*> Finalize for ($($args,)*) {}
        // SAFETY:
        // All elements inside the tuple are correctly marked.
        unsafe impl<$($args: $crate::Trace),*> Trace for ($($args,)*) {
            #[inline]
            fn needs_finalize_resurrection_check() -> bool {
                false $(|| $args::needs_finalize_resurrection_check())*
            }

            #[inline]
            #[allow(non_snake_case)]
            unsafe fn trace(&self, tracer: &mut $crate::Tracer) {
                let ($(ref $args,)*) = *self;
                // SAFETY: All elements inside the tuple are correctly marked.
                unsafe {
                    $($crate::Trace::trace($args, tracer);)*
                }
            }
            #[inline]
            #[allow(non_snake_case)]
            unsafe fn trace_non_roots(&self) {
                let ($(ref $args,)*) = *self;
                // SAFETY: All elements inside the tuple are correctly marked.
                unsafe {
                    $($crate::Trace::trace_non_roots($args);)*
                }
            }
            #[inline]
            #[allow(non_snake_case)]
            fn run_finalizer(&self) {
                $crate::Finalize::finalize(self);
                let ($(ref $args,)*) = *self;
                $($crate::Trace::run_finalizer($args);)*
            }
        }
    }
}

macro_rules! type_arg_tuple_based_finalize_trace_impls {
    ($(($($args:ident),*);)*) => {
        $(
            fn_finalize_trace_group!($($args),*);
            tuple_finalize_trace!($($args),*);
        )*
    }
}

type_arg_tuple_based_finalize_trace_impls![
    ();
    (A);
    (A, B);
    (A, B, C);
    (A, B, C, D);
    (A, B, C, D, E);
    (A, B, C, D, E, F);
    (A, B, C, D, E, F, G);
    (A, B, C, D, E, F, G, H);
    (A, B, C, D, E, F, G, H, I);
    (A, B, C, D, E, F, G, H, I, J);
    (A, B, C, D, E, F, G, H, I, J, K);
    (A, B, C, D, E, F, G, H, I, J, K, L);
];

impl<T: Trace + ?Sized> Finalize for Box<T> {}
// SAFETY: The inner value of the `Box` is correctly marked.
unsafe impl<T: Trace + ?Sized> Trace for Box<T> {
    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: The implementor must ensure that `trace` is correctly implemented.
        unsafe {
            Trace::trace(&**self, tracer);
        }
    }
    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
        unsafe {
            Trace::trace_non_roots(&**self);
        }
    }
    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        Trace::run_finalizer(&**self);
    }
}

impl<T: Trace> Finalize for Box<[T]> {}
// SAFETY: All the inner elements of the `Box` array are correctly marked.
unsafe impl<T: Trace> Trace for Box<[T]> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<T: Trace> Finalize for Vec<T> {}
// SAFETY: All the inner elements of the `Vec` are correctly marked.
unsafe impl<T: Trace> Trace for Vec<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

#[cfg(feature = "thin-vec")]
impl<T: Trace> Finalize for thin_vec::ThinVec<T> {}

#[cfg(feature = "thin-vec")]
// SAFETY: All the inner elements of the `ThinVec` are correctly marked.
unsafe impl<T: Trace> Trace for thin_vec::ThinVec<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

#[cfg(feature = "arrayvec")]
impl<T: Trace, const N: usize> Finalize for arrayvec::ArrayVec<T, N> {}

#[cfg(feature = "arrayvec")]
// SAFETY: All the inner elements of the `ArrayVec` are correctly marked.
unsafe impl<T: Trace, const N: usize> Trace for arrayvec::ArrayVec<T, N> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<T: Trace> Finalize for Option<T> {}
// SAFETY: The inner value of the `Option` is correctly marked.
unsafe impl<T: Trace> Trace for Option<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        if let Some(ref v) = *self {
            // SAFETY: The implementor must ensure that `trace` is correctly implemented.
            unsafe {
                Trace::trace(v, tracer);
            }
        }
    }
    #[inline]
    unsafe fn trace_non_roots(&self) {
        if let Some(ref v) = *self {
            // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
            unsafe {
                Trace::trace_non_roots(v);
            }
        }
    }
    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        if let Some(ref v) = *self {
            Trace::run_finalizer(v);
        }
    }
}

impl<T: Trace, E: Trace> Finalize for Result<T, E> {}
// SAFETY: Both inner values of the `Result` are correctly marked.
unsafe impl<T: Trace, E: Trace> Trace for Result<T, E> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check() || E::needs_finalize_resurrection_check()
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: The implementor must ensure that `trace` is correctly implemented.
        unsafe {
            match *self {
                Ok(ref v) => Trace::trace(v, tracer),
                Err(ref v) => Trace::trace(v, tracer),
            }
        }
    }
    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
        unsafe {
            match *self {
                Ok(ref v) => Trace::trace_non_roots(v),
                Err(ref v) => Trace::trace_non_roots(v),
            }
        }
    }
    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        match *self {
            Ok(ref v) => Trace::run_finalizer(v),
            Err(ref v) => Trace::run_finalizer(v),
        }
    }
}

impl<T: Ord + Trace> Finalize for BinaryHeap<T> {}
// SAFETY: All the elements of the `BinaryHeap` are correctly marked.
unsafe impl<T: Ord + Trace> Trace for BinaryHeap<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<K: Trace, V: Trace> Finalize for BTreeMap<K, V> {}
// SAFETY: All the elements of the `BTreeMap` are correctly marked.
unsafe impl<K: Trace, V: Trace> Trace for BTreeMap<K, V> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        K::needs_finalize_resurrection_check() || V::needs_finalize_resurrection_check()
    }
    map_iter_trace!();
}

impl<T: Trace> Finalize for BTreeSet<T> {}
// SAFETY: All the elements of the `BTreeSet` are correctly marked.
unsafe impl<T: Trace> Trace for BTreeSet<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<K: Eq + Hash + Trace, V: Trace, S: BuildHasher> Finalize
    for hashbrown::hash_map::HashMap<K, V, S>
{
}
// SAFETY: All the elements of the `HashMap` are correctly marked.
unsafe impl<K: Eq + Hash + Trace, V: Trace, S: BuildHasher> Trace
    for hashbrown::hash_map::HashMap<K, V, S>
{
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        K::needs_finalize_resurrection_check() || V::needs_finalize_resurrection_check()
    }
    map_iter_trace!();
}

impl<K: Eq + Hash + Trace, V: Trace, S: BuildHasher> Finalize for HashMap<K, V, S> {}
// SAFETY: All the elements of the `HashMap` are correctly marked.
unsafe impl<K: Eq + Hash + Trace, V: Trace, S: BuildHasher> Trace for HashMap<K, V, S> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        K::needs_finalize_resurrection_check() || V::needs_finalize_resurrection_check()
    }
    map_iter_trace!();
}

impl<T: Eq + Hash + Trace, S: BuildHasher> Finalize for HashSet<T, S> {}
// SAFETY: All the elements of the `HashSet` are correctly marked.
unsafe impl<T: Eq + Hash + Trace, S: BuildHasher> Trace for HashSet<T, S> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<T: Eq + Hash + Trace> Finalize for LinkedList<T> {}
// SAFETY: All the elements of the `LinkedList` are correctly marked.
unsafe impl<T: Eq + Hash + Trace> Trace for LinkedList<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<T> Finalize for PhantomData<T> {}
// SAFETY: A `PhantomData` doesn't have inner data that needs to be marked.
unsafe impl<T> Trace for PhantomData<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }
    empty_trace!();
}

impl<T: Trace> Finalize for VecDeque<T> {}
// SAFETY: All the elements of the `VecDeque` are correctly marked.
unsafe impl<T: Trace> Trace for VecDeque<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<T: ToOwned + Trace + ?Sized> Finalize for Cow<'static, T> {}
// SAFETY: 'static references don't need to be traced, since they live indefinitely, and the owned
// variant is correctly marked.
unsafe impl<T: ToOwned + Trace + ?Sized> Trace for Cow<'static, T>
where
    T::Owned: Trace,
{
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::Owned::needs_finalize_resurrection_check()
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        if let Cow::Owned(v) = self {
            // SAFETY: The implementor must ensure that `trace` is correctly implemented.
            unsafe {
                Trace::trace(v, tracer);
            }
        }
    }
    #[inline]
    unsafe fn trace_non_roots(&self) {
        if let Cow::Owned(v) = self {
            // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
            unsafe {
                Trace::trace_non_roots(v);
            }
        }
    }
    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        if let Cow::Owned(v) = self {
            Trace::run_finalizer(v);
        }
    }
}

impl<T: Trace + Default> Finalize for Cell<T> {}
// SAFETY: Taking and setting is done in a single action, and recursive traces should find a default
// value instead of the original `T`, making this safe.
unsafe impl<T: Trace + Default> Trace for Cell<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        let v = self.take();
        // SAFETY: The implementor must ensure that `trace` is correctly implemented.
        unsafe {
            Trace::trace(&v, tracer);
        }
        self.set(v);
    }
    #[inline]
    unsafe fn trace_non_roots(&self) {
        let v = self.take();
        // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
        unsafe {
            Trace::trace_non_roots(&v);
        }
        self.set(v);
    }
    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        let v = self.take();
        Trace::run_finalizer(&v);
        self.set(v);
    }
}

impl<T: Trace> Finalize for OnceCell<T> {}
// SAFETY: We only trace the inner cell if the cell has a value.
unsafe impl<T: Trace> Trace for OnceCell<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        if let Some(v) = self.get() {
            // SAFETY: The implementor must ensure that `trace` is correctly implemented.
            unsafe {
                Trace::trace(v, tracer);
            }
        }
    }
    #[inline]
    unsafe fn trace_non_roots(&self) {
        if let Some(v) = self.get() {
            // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
            unsafe {
                Trace::trace_non_roots(v);
            }
        }
    }
    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        if let Some(v) = self.get() {
            Trace::run_finalizer(v);
        }
    }
}

#[cfg(feature = "icu")]
mod icu {
    use icu_locale_core::{LanguageIdentifier, Locale};

    use crate::{Finalize, Trace};

    impl Finalize for LanguageIdentifier {}

    // SAFETY: `LanguageIdentifier` doesn't have any traceable data.
    unsafe impl Trace for LanguageIdentifier {
        #[inline]
        fn needs_finalize_resurrection_check() -> bool {
            false
        }
        empty_trace!();
    }

    impl Finalize for Locale {}

    // SAFETY: `LanguageIdentifier` doesn't have any traceable data.
    unsafe impl Trace for Locale {
        #[inline]
        fn needs_finalize_resurrection_check() -> bool {
            false
        }
        empty_trace!();
    }
}

#[cfg(feature = "boa_string")]
mod boa_string_trace {
    use crate::{Finalize, Trace};

    // SAFETY: `boa_string::JsString` doesn't have any traceable data.
    unsafe impl Trace for boa_string::JsString {
        #[inline]
        fn needs_finalize_resurrection_check() -> bool {
            false
        }
        empty_trace!();
    }

    impl Finalize for boa_string::JsString {}
}
#[cfg(feature = "either")]
mod either_trace {
    use crate::{Finalize, Trace, Tracer};

    impl<L: Trace, R: Trace> Finalize for either::Either<L, R> {}

    unsafe impl<L: Trace, R: Trace> Trace for either::Either<L, R> {
        #[inline]
        fn needs_finalize_resurrection_check() -> bool {
            L::needs_finalize_resurrection_check() || R::needs_finalize_resurrection_check()
        }

        #[inline]
        unsafe fn trace(&self, tracer: &mut Tracer) {
            // SAFETY: The implementor must ensure that `trace` is correctly implemented.
            unsafe {
                match self {
                    either::Either::Left(l) => Trace::trace(l, tracer),
                    either::Either::Right(r) => Trace::trace(r, tracer),
                }
            }
        }
        #[inline]
        unsafe fn trace_non_roots(&self) {
            // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
            unsafe {
                match self {
                    either::Either::Left(l) => Trace::trace_non_roots(l),
                    either::Either::Right(r) => Trace::trace_non_roots(r),
                }
            }
        }
        #[inline]
        fn run_finalizer(&self) {
            Finalize::finalize(self);
            match self {
                either::Either::Left(l) => Trace::run_finalizer(l),
                either::Either::Right(r) => Trace::run_finalizer(r),
            }
        }
    }
}
