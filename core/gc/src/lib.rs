//! Boa's **`boa_gc`** crate implements a garbage collector.
//!
//! # Crate Overview
//! **`boa_gc`** is a mark-sweep garbage collector that implements a [`Trace`] and [`Finalize`] trait
//! for garbage collected values.
//!
//! Build with `gc-stress` and set `BOA_GC_STRESS` to a positive allocation
//! interval to alternate minor and full collections on each thread. For
//! example, `BOA_GC_STRESS=128` collects before every 128th strong or ephemeron
//! allocation. The process reads the setting when its first GC heap initializes.
#![doc = include_str!("../ABOUT.md")]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/boa-dev/boa/main/assets/logo_black.svg",
    html_favicon_url = "https://raw.githubusercontent.com/boa-dev/boa/main/assets/logo_black.svg"
)]
#![cfg_attr(not(test), forbid(clippy::unwrap_used))]
#![allow(
    clippy::module_name_repetitions,
    clippy::redundant_pub_crate,
    clippy::let_unit_value
)]

extern crate self as boa_gc;

mod arena;
mod cell;
mod heap_cell;
mod pointers;
pub mod raw;
mod roots;
#[cfg(feature = "gc-stress")]
mod stress;
mod trace;
mod trailing;

pub(crate) mod internals;

use arena::{Arena, ReleaseBatch};
use heap_cell::HeapCell;
use internals::{
    EphemeronBox, ErasedEphemeronBox, ErasedWeakMapBox, GcHeader, PreSweepState, WeakMapBox,
};
use pointers::RawWeakMap;
use std::{cell::Cell, mem, ptr::NonNull};

pub use crate::trace::{Finalize, MarkCursor, Trace, Tracer};
pub use boa_macros::{Finalize, Trace};
pub use cell::{GcRef, GcRefCell, GcRefMut};
pub use internals::GcBox;
#[doc(hidden)]
pub use internals::{DropStorage, VTable};
#[doc(hidden)]
pub use pointers::NonTraceable;
pub use pointers::{Ephemeron, Gc, GcErased, WeakGc, WeakMap};
pub use roots::with_roots;
#[doc(hidden)]
pub use trailing::release_dropped_head_from_payload;
pub use trailing::{RawTrailingStorage, TrailingStorage};

/// Low-level GC layout constants and prototype helpers for JIT fast-path allocation.
#[doc(hidden)]
pub mod jit {
    use std::{cell::Cell, ptr::NonNull};

    use crate::{BoaGc, GcBox, Trace, arena, cell, trailing};

    pub use cell::{JitBorrowScope, SuspendedJitBorrowScope};

    /// Returns `true` if any `GcRefCell` borrow is currently active on this thread.
    #[must_use]
    #[inline]
    pub fn has_active_borrows() -> bool {
        cell::has_active_borrows()
    }

    /// Marks the start of an optimizing JIT execution scope that assumes zero active
    /// `GcRefCell` borrows on this thread.
    #[must_use]
    #[inline]
    pub fn enter_borrow_scope() -> JitBorrowScope {
        JitBorrowScope::enter()
    }

    /// Suspends active optimizing-JIT borrow tracking across a call-out boundary into
    /// arbitrary Rust/JS code.
    #[must_use]
    #[inline]
    pub fn suspend_borrow_scope() -> SuspendedJitBorrowScope {
        SuspendedJitBorrowScope::suspend()
    }

    /// Alignment of arena box slots, in bytes.
    pub const BOX_ALIGNMENT: usize = arena::BOX_ALIGNMENT;
    /// Minimum box size class backed by per-page free bitmaps instead of free lists.
    pub const BITMAP_MIN_CLASS: usize = arena::BITMAP_MIN_CLASS;
    /// Size (and alignment) of an arena `Page`, in bytes.
    pub const PAGE_SIZE: usize = arena::PAGE_SIZE;
    /// Byte offset of slot 0 inside an arena `Page`.
    pub const PAGE_FIRST_SLOT: usize = arena::Page::FIRST_SLOT;
    /// Byte offset of `Page::has_non_trivial_drop` (`bool`, 1 byte).
    pub const PAGE_HAS_NON_TRIVIAL_DROP_OFFSET: usize = arena::Page::HAS_NON_TRIVIAL_DROP_OFFSET;
    /// Byte offset of `Page::non_trivial_drop_bits` (`[u64; 4]`).
    pub const PAGE_NON_TRIVIAL_DROP_BITS_OFFSET: usize = arena::Page::NON_TRIVIAL_DROP_BITS_OFFSET;
    /// Shift applied after multiplying slot offset by `slot_recip(class)`.
    pub const SLOT_RECIP_SHIFT: u32 = arena::SLOT_RECIP_SHIFT;
    /// Byte offset of `GcHeader::ref_count` (`u32`) inside a `GcBox`.
    pub const GC_HEADER_REF_COUNT_OFFSET: usize = crate::internals::GcHeader::REF_COUNT_OFFSET;
    /// `GcHeader::ref_count` flag bit marking trivial drop.
    pub const TRIVIAL_DROP_BIT: u32 = GcBox::<()>::TRIVIAL_DROP_BIT;
    /// `GcHeader::ref_count` flag bit marking leaf single-edge trace.
    pub const LEAF_TRACE_BIT: u32 = GcBox::<()>::LEAF_TRACE_BIT;
    /// `GcHeader::ref_count` flag bit marking uncounted young/old arena boxes.
    pub const IN_UNCOUNTED_LIST_BIT: u32 = GcBox::<()>::IN_UNCOUNTED_LIST_BIT;

    /// Returns the fixed-point reciprocal multiplier for `class >= BITMAP_MIN_CLASS`.
    #[inline]
    #[must_use]
    pub const fn slot_recip(class: usize) -> u32 {
        arena::slot_recip(class)
    }
    /// Byte offset of `Arena::nursery_alloc` from a `fast_gc_ptr()`.
    pub const NURSERY_ALLOC_OFFSET: usize =
        std::mem::offset_of!(BoaGc, arena) + std::mem::offset_of!(arena::Arena, nursery_alloc);
    /// Byte stride of one `NurseryAlloc` entry inside `Arena::nursery_alloc`.
    pub const NURSERY_ALLOC_STRIDE: usize = size_of::<arena::NurseryAlloc>();
    /// Byte offset of `NurseryAlloc::ptr`.
    pub const NURSERY_PTR_OFFSET: usize = std::mem::offset_of!(arena::NurseryAlloc, ptr);
    /// Byte offset of `NurseryAlloc::end`.
    pub const NURSERY_END_OFFSET: usize = std::mem::offset_of!(arena::NurseryAlloc, end);
    /// Byte offset of `NurseryAlloc::head_size`.
    pub const NURSERY_HEAD_SIZE_OFFSET: usize =
        std::mem::offset_of!(arena::NurseryAlloc, head_size);
    /// Byte offset of `NurseryAlloc::bits`.
    pub const NURSERY_BITS_OFFSET: usize = std::mem::offset_of!(arena::NurseryAlloc, bits);

    pub use crate::trailing::{ExtendedBoxLayout, extended_box_layout};

    /// Returns a raw pointer to the calling thread's `BoaGc` state for JIT inline arena
    /// allocation, or null if GC stress mode is active or the heap is currently borrowed.
    #[inline]
    #[must_use]
    pub fn fast_gc_ptr() -> *mut u8 {
        crate::with_gc(|state| {
            #[cfg(feature = "gc-stress")]
            {
                // SAFETY: Reading `stress.is_some()` does not allocate or reenter the collector.
                let stressed = unsafe { state.try_with_unchecked(|gc| gc.stress.is_some()) };
                if stressed != Some(false) {
                    return std::ptr::null_mut();
                }
            }
            state.value_ptr_if_unborrowed().cast::<u8>()
        })
    }

    /// Monotonic per-thread collection counter incremented at the start of every GC cycle
    /// (both minor and full, including `gc-stress`). Used by JIT inline caches to detect
    /// collection boundaries without strongly rooting ephemeral closures.
    #[inline]
    #[must_use]
    pub fn collection_epoch() -> u64 {
        crate::GC_EPOCH.with(Cell::get)
    }

    /// Returns a stable pointer to the calling thread's monotonic GC collection epoch counter.
    ///
    /// The returned pointer remains valid for the lifetime of the current thread.
    #[inline]
    #[must_use]
    pub fn collection_epoch_ptr() -> *const u64 {
        crate::GC_EPOCH.with(|cell| cell.as_ptr().cast_const())
    }

    #[cold]
    #[inline(never)]
    fn alloc_fast_slot_refill_no_gc(
        gc: &mut BoaGc,
        class: usize,
        element_size: usize,
    ) -> Option<NonNull<u8>> {
        if class >= arena::BITMAP_MIN_CLASS
            && gc.arena.has_uncounted_current_words(class, element_size)
        {
            let refunded = gc.arena.close_uncounted_word(class);
            gc.runtime.bytes_allocated -= refunded;
            if gc.runtime.bytes_allocated > gc.config.threshold {
                gc.arena.release_uncounted_current(class);
                return None;
            }
            let budget_slots = ((gc.config.threshold - gc.runtime.bytes_allocated) / element_size)
                .saturating_add(1);
            if let Some((slot, charged_bytes)) =
                gc.arena
                    .refill_uncounted_current_word(class, element_size, budget_slots)
            {
                let _ = slot.as_ptr().expose_provenance();
                gc.runtime.bytes_allocated += charged_bytes;
                return Some(slot);
            }
        }
        let refunded = gc.arena.close_nursery_class(class);
        gc.runtime.bytes_allocated -= refunded;
        if gc.runtime.bytes_allocated > gc.config.threshold {
            return None;
        }
        let budget_slots =
            ((gc.config.threshold - gc.runtime.bytes_allocated) / element_size).saturating_add(1);
        if let Some((slot, charged_bytes)) =
            gc.arena
                .refill_nursery_class(class, element_size, budget_slots)
        {
            let _ = slot.as_ptr().expose_provenance();
            gc.runtime.bytes_allocated += charged_bytes;
            return Some(slot);
        }
        // Fallback for `class < BITMAP_MIN_CLASS` when no free page exists in existing chunks
        // and `class` has recyclable sparse partial pages: reuse them via `box_alloc` +
        // `uncounted_young` so memory stays strictly bounded without mapping a new chunk.
        let slot = gc.arena.reserve_box_class(class);
        let _ = slot.as_ptr().expose_provenance();
        gc.uncounted_young.push(slot.cast());
        gc.runtime.bytes_allocated += element_size;
        Some(slot)
    }

    /// Pure inline fast-path reservation for a non-resurrecting extended pure-tracing box
    /// (`IN_UNCOUNTED_LIST_BIT`), with zero out-of-line calls so hot callers stay leaf functions.
    ///
    /// Serves directly from the budget-capped nursery/uncounted cursor (`ptr < end` bump or
    /// `bits != 0` bitmap word, single cache line, no `bytes_allocated` or `uncounted_young`
    /// traffic) or, for `class < BITMAP_MIN_CLASS`, from delegated recycled partial pages in
    /// `box_alloc[class]`. Returns `None` when a page refill or collection is required.
    ///
    /// # Safety
    ///
    /// Same safety contract as [`try_alloc_fast_slot`].
    #[allow(clippy::inline_always, clippy::cast_ptr_alignment)]
    #[inline(always)]
    #[must_use]
    pub unsafe fn try_alloc_fast_slot_inline<T: Trace + 'static>(
        gc_ptr: *mut u8,
        layout: &ExtendedBoxLayout<T>,
    ) -> Option<NonNull<u8>> {
        // SAFETY: Caller guarantees `gc_ptr` points to this thread's unborrowed `BoaGc`.
        let gc = unsafe { &mut *gc_ptr.cast::<BoaGc>() };
        let class = layout.class();
        let head_size = size_of::<GcBox<T>>();
        if let Some(slot) = gc.arena.try_reserve_nursery_class(class, head_size) {
            let _ = slot.as_ptr().expose_provenance();
            return Some(slot);
        }
        if class < arena::BITMAP_MIN_CLASS && gc.arena.nursery_class_is_delegated(class) {
            let bytes = gc.runtime.bytes_allocated;
            if bytes <= gc.config.threshold {
                let cur = gc.uncounted_young.cur;
                let end = gc.uncounted_young.end;
                if cur != end
                    && let Some(slot) = gc.arena.try_reserve_box_class(class)
                {
                    let _ = slot.as_ptr().expose_provenance();
                    // SAFETY: `cur < end` was verified above.
                    unsafe {
                        cur.write(slot.cast());
                        gc.uncounted_young.cur = cur.add(1);
                    }
                    gc.runtime.bytes_allocated = bytes + head_size;
                    return Some(slot);
                }
            }
        }
        None
    }

    /// Reserve a slot for a non-resurrecting extended pure-tracing box (`IN_UNCOUNTED_LIST_BIT`).
    ///
    /// Allocates directly from the class's bump-only nursery page without pushing to
    /// `uncounted_young`. Like the ordinary allocator, charges `size_of::<GcBox<T>>()` to the
    /// collector's allocation budget. Returns `None` only when `bytes_allocated > threshold` (so
    /// a collection is due); nursery page refills happen inline without triggering GC.
    ///
    /// # Safety
    ///
    /// `gc_ptr` must be a non-null pointer returned by [`fast_gc_ptr`] on the current thread,
    /// and the thread-local `BOA_GC` must not be borrowed. On success the caller must initialize
    /// the matching box (with `NO_PRE_SWEEP_BIT | IN_UNCOUNTED_LIST_BIT`) and root it before any
    /// operation that can unwind or trigger collection. If the initialized box does not carry
    /// `TRIVIAL_DROP_BIT`, the caller must invoke [`crate::clear_trivial_drop_raw`] on the slot
    /// before any collection.
    #[allow(clippy::inline_always, clippy::cast_ptr_alignment)]
    #[inline(always)]
    #[must_use]
    pub unsafe fn try_alloc_fast_slot<T: Trace + 'static>(
        gc_ptr: *mut u8,
        layout: &ExtendedBoxLayout<T>,
    ) -> Option<NonNull<u8>> {
        // SAFETY: Forwarded from caller.
        if let Some(slot) = unsafe { try_alloc_fast_slot_inline(gc_ptr, layout) } {
            return Some(slot);
        }
        // SAFETY: Caller guarantees `gc_ptr` points to this thread's unborrowed `BoaGc`.
        let gc = unsafe { &mut *gc_ptr.cast::<BoaGc>() };
        alloc_fast_slot_refill_no_gc(gc, layout.class(), size_of::<GcBox<T>>())
    }

    /// Writes the canonical unrooted extended `GcBox<T>` header, vtable, and trailing `owner_word`
    /// into a prototype buffer of at least `payload_offset::<T>()` bytes aligned to `BOX_ALIGNMENT`,
    /// returning a pointer to the uninitialized `T` field inside `buf`.
    ///
    /// # Safety
    ///
    /// - `buf` must be aligned to `BOX_ALIGNMENT` and valid for writes of `payload_offset::<T>()`
    ///   bytes.
    /// - `GcBox<T>` must be layout- and GC-semantics-identical to `GcBox<C>`.
    #[must_use]
    pub unsafe fn write_extended_prototype_header_canonical_unrooted<
        T: Trace + 'static,
        C: Trace + 'static,
    >(
        buf: NonNull<u8>,
        no_pre_sweep: bool,
        trivial_drop: bool,
        no_counted_edges: bool,
    ) -> *mut T {
        let owner_off = trailing::owner_offset::<T>();
        // SAFETY: Caller guarantees `buf` is valid for writes of `payload_offset::<T>()` bytes.
        unsafe {
            let head = buf.cast::<GcBox<T>>();
            let value_ptr = GcBox::write_header_in_extended_canonical_unrooted::<C>(
                head,
                no_pre_sweep,
                trivial_drop,
                no_counted_edges,
            );
            let owner_ptr = buf.byte_add(owner_off).cast::<Cell<usize>>();
            owner_ptr.as_ptr().write(Cell::new(owner_off));
            value_ptr
        }
    }
}

/// Type-erased pointer to a `GcBox`.
#[doc(hidden)]
pub type GcErasedPointer = NonNull<GcBox<NonTraceable>>;
type EphemeronPointer = NonNull<dyn ErasedEphemeronBox>;
type ErasedWeakMapBoxPointer = NonNull<dyn ErasedWeakMapBox>;

/// Returns a unique, non-zero, 8-byte-aligned (even) identifier for the current thread on Apple
/// Silicon without calling dyld's `_tlv_get_addr`.
#[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
#[inline]
pub(crate) fn apple_thread_token() -> usize {
    let raw: usize;
    // SAFETY: `tpidrro_el0` is the read-only user thread-ID register on ARM64 Darwin.
    // Bits [2:0] hold the CPU number; masking them yields the thread's fixed, 8-byte-aligned
    // pthread TSD base address (always non-zero and even).
    unsafe {
        std::arch::asm!(
            "mrs {}, tpidrro_el0",
            out(reg) raw,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    raw & !7
}

#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn prefetch_read<T: ?Sized>(ptr: *const T) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: `prfm` is a non-faulting memory prefetch hint.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr.cast::<u8>(),
            options(nostack, preserves_flags, readonly),
        );
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: x86-64 includes SSE. PREFETCHT0 only hints that the cache
    // line will be used soon and does not read the pointed-to value.
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch::<_MM_HINT_T0>(ptr.cast());
    }
    #[cfg(any(miri, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
    let _ = ptr;
}

#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) fn prefetch_write<T: ?Sized>(ptr: *const T) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: `prfm` is a non-faulting memory prefetch hint.
    unsafe {
        std::arch::asm!(
            "prfm pstl1keep, [{ptr}]",
            ptr = in(reg) ptr.cast::<u8>(),
            options(nostack, preserves_flags, readonly),
        );
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    prefetch_read(ptr);
}

/// Full marking and cascade finalization buffer edges before updating the
/// header and potentially visiting the payload. Fetch both while processing
/// the parent. The second hint may point past a small box and is never dereferenced.
#[inline]
fn prefetch_header_and_payload(node: GcErasedPointer) {
    let header = node.as_ptr().cast::<u8>();
    prefetch_write(header);
    #[cfg(target_arch = "x86_64")]
    prefetch_read(header.wrapping_add(64));
}

// On Apple Silicon, track the sole active sweeper by its even `apple_thread_token()` so
// `finalizer_safe()` avoids `_tlv_get_addr` both outside AND inside single-threaded sweep.
// States:
//   - `0`: no thread is sweeping.
//   - even non-zero (`token`): exactly one thread (`token`) is sweeping.
//   - odd (`(count << 1) | 1`, `count >= 1`): multi-sweeper mode; fall back to `GC_DROPPING` TLS.
#[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
static SWEEP_OWNER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// Thread-local access on Apple targets calls dyld. A process-wide zero count
// lets reference-counted handles skip that call outside collection.
#[cfg(all(target_vendor = "apple", not(all(target_arch = "aarch64", not(miri)))))]
static ACTIVE_SWEEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
mod fast_gc {
    use super::{BoaGc, HeapCell};
    use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

    // 0 = unclaimed, 1 = transitioning, even non-zero = owning thread's `apple_thread_token()`.
    #[repr(C)]
    struct FastSlot {
        owner: AtomicUsize,
        ptr: AtomicPtr<HeapCell<BoaGc>>,
    }

    static SLOT: FastSlot = FastSlot {
        owner: AtomicUsize::new(0),
        ptr: AtomicPtr::new(std::ptr::null_mut()),
    };

    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) fn try_get_fast() -> Option<*const HeapCell<BoaGc>> {
        let token = crate::apple_thread_token();
        let owner = SLOT.owner.load(Ordering::Relaxed);
        let ptr = SLOT.ptr.load(Ordering::Relaxed);
        if owner == token {
            return Some(ptr);
        }
        None
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) fn with_gc<R>(f: impl FnOnce(&HeapCell<BoaGc>) -> R) -> R {
        let token = crate::apple_thread_token();
        let owner = SLOT.owner.load(Ordering::Relaxed);
        let ptr = SLOT.ptr.load(Ordering::Relaxed);
        if owner == token {
            // SAFETY: `owner == token` guarantees this is the owning thread and `BoaGc::drop`
            // has not run yet (`BoaGc::drop` calls `unregister()` first).
            return f(unsafe { &*ptr });
        }
        with_gc_slow(token, f)
    }

    #[cold]
    #[inline(never)]
    fn with_gc_slow<R>(token: usize, f: impl FnOnce(&HeapCell<BoaGc>) -> R) -> R {
        super::BOA_GC.with(|gc| {
            if SLOT.owner.load(Ordering::Relaxed) == 0
                && SLOT
                    .owner
                    .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            {
                SLOT.ptr
                    .store(std::ptr::from_ref(gc).cast_mut(), Ordering::Relaxed);
                SLOT.owner.store(token, Ordering::Release);
            }
            f(gc)
        })
    }

    pub(super) fn unregister() {
        let token = crate::apple_thread_token();
        if SLOT.owner.load(Ordering::Relaxed) == token {
            SLOT.ptr.store(std::ptr::null_mut(), Ordering::Relaxed);
            SLOT.owner.store(0, Ordering::Release);
        }
    }
}

#[inline]
pub(crate) fn with_gc<R>(f: impl FnOnce(&HeapCell<BoaGc>) -> R) -> R {
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    {
        fast_gc::with_gc(f)
    }
    #[cfg(not(all(target_vendor = "apple", target_arch = "aarch64", not(miri))))]
    {
        BOA_GC.with(f)
    }
}

thread_local!(static GC_DROPPING: Cell<bool> = const { Cell::new(false) });
thread_local!(static GC_EPOCH: Cell<u64> = const { Cell::new(1) });
thread_local!(static BOA_GC: HeapCell<BoaGc> = HeapCell::new(BoaGc {
    config: GcConfig::default(),
    runtime: GcRuntimeData::default(),
    #[cfg(feature = "gc-stress")]
    stress: stress::Stress::from_env(),
    arena: Arena::default(),
    has_resurrecting_young: false,
    has_resurrecting_old: false,
    strongs: StrongBuf::new(),
    old_strongs: Vec::default(),
    uncounted_young: StrongBuf::new(),
    uncounted_old: Vec::default(),
    rc_candidates: Vec::default(),
    extra_counted: Vec::default(),
    weaks: Vec::default(),
    old_weaks: Vec::default(),
    remembered_weaks: Vec::default(),
    weak_maps: Vec::default(),
    free_weak_maps: Vec::default(),
    young_weak_maps: Vec::default(),
    weak_maps_to_clear: Vec::default(),
    mark_stack: Vec::default(),
    dead_scratch: Vec::default(),
    resurrecting_dead: Vec::default(),
    pending_ephemerons: Vec::default(),
    cleared_entries: Vec::default(),
    promoted_uncounted_scratch: Vec::default(),
    mark_bit: internals::MARK_A,
    leaf_edge_offset: 0,
    leaf_edge_mask: 0,
    defer_collect: 0,
}));

/// Cursor-based young-generation strong-box buffer (`cur, end, base`) with the exact same
/// 24-byte footprint as `Vec<GcErasedPointer>`, allowing `alloc_arena_slot` to load `(cur, end)`
/// with a single `ldp` and append with a post-indexed store.
#[derive(Debug)]
#[repr(C)]
struct StrongBuf {
    cur: *mut GcErasedPointer,
    end: *mut GcErasedPointer,
    base: *mut GcErasedPointer,
}

impl StrongBuf {
    const fn new() -> Self {
        Self {
            cur: std::ptr::null_mut(),
            end: std::ptr::null_mut(),
            base: std::ptr::null_mut(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        if self.base.is_null() {
            0
        } else {
            // SAFETY: `base <= cur <= end` within the same `Vec` allocation.
            unsafe { self.cur.offset_from_unsigned(self.base) }
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.cur == self.base
    }

    #[inline]
    fn clear(&mut self) {
        self.cur = self.base;
    }

    #[inline]
    fn as_slice(&self) -> &[GcErasedPointer] {
        if self.base.is_null() {
            &[]
        } else {
            // SAFETY: `[base, cur)` holds initialized `GcErasedPointer` entries.
            unsafe { std::slice::from_raw_parts(self.base, self.len()) }
        }
    }

    #[inline]
    fn take_vec(&mut self) -> Vec<GcErasedPointer> {
        let base = self.base;
        if base.is_null() {
            return Vec::new();
        }
        // SAFETY: `base <= cur <= end` came from `Vec<GcErasedPointer>` with non-zero capacity.
        let (len, cap) = unsafe {
            (
                self.cur.offset_from_unsigned(base),
                self.end.offset_from_unsigned(base),
            )
        };
        self.base = std::ptr::null_mut();
        self.cur = std::ptr::null_mut();
        self.end = std::ptr::null_mut();
        // SAFETY: `base`, `len`, `cap` came directly from `Vec<GcErasedPointer>`.
        unsafe { Vec::from_raw_parts(base, len, cap) }
    }

    #[inline]
    fn put_vec(&mut self, vec: Vec<GcErasedPointer>) {
        debug_assert!(self.base.is_null());
        if vec.capacity() == 0 {
            mem::forget(vec);
            return;
        }
        let mut vec = mem::ManuallyDrop::new(vec);
        let base = vec.as_mut_ptr();
        let len = vec.len();
        let cap = vec.capacity();
        self.base = base;
        // SAFETY: `len <= cap` within `vec`'s allocation.
        unsafe {
            self.cur = base.add(len);
            self.end = base.add(cap);
        }
    }

    #[inline]
    fn with_vec<R>(&mut self, f: impl FnOnce(&mut Vec<GcErasedPointer>) -> R) -> R {
        struct PutBack<'a> {
            buf: &'a mut StrongBuf,
            vec: Vec<GcErasedPointer>,
        }
        impl Drop for PutBack<'_> {
            #[inline]
            fn drop(&mut self) {
                self.buf.put_vec(mem::take(&mut self.vec));
            }
        }
        let mut guard = PutBack {
            vec: self.take_vec(),
            buf: self,
        };
        f(&mut guard.vec)
    }

    #[inline]
    fn pop(&mut self) -> Option<GcErasedPointer> {
        if self.cur == self.base {
            return None;
        }
        // SAFETY: `cur > base` within the owned allocation.
        unsafe {
            self.cur = self.cur.sub(1);
            Some(self.cur.read())
        }
    }

    #[inline]
    fn push(&mut self, ptr: GcErasedPointer) {
        let cur = self.cur;
        if cur != self.end {
            // SAFETY: `cur < end` within the owned allocation.
            unsafe {
                cur.write(ptr);
                self.cur = cur.add(1);
            }
            return;
        }
        self.with_vec(|vec| vec.push(ptr));
    }
}

impl Drop for StrongBuf {
    fn drop(&mut self) {
        drop(self.take_vec());
    }
}

// Start with room for a burst of long-lived allocations. When most objects
// die young, a smaller working set lets allocation and reclamation reuse
// the same cache lines.
const SMALL_NURSERY_STEP: usize = 2 * 1024 * 1024;
const NURSERY_CAPACITY: usize = 24 * 1024 * 1024;
const INITIAL_MAJOR_THRESHOLD: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct GcConfig {
    /// The threshold at which the garbage collector will trigger a collection.
    threshold: usize,
    /// High-water mark for collections that visit both generations.
    major_threshold: usize,
    /// Allocation budget until the next collection, adjusted for young survival.
    nursery_step: usize,
    /// The percentage of used space at which the garbage collector will trigger a collection.
    used_space_percentage: usize,
}

impl GcConfig {
    fn adjust_nursery(&mut self, allocated: usize, survived: usize) {
        self.nursery_step = if allocated < 1024 {
            // A small sample (for example a forced collection) is not predictive.
            NURSERY_CAPACITY
        } else if survived >= allocated - allocated / 4 {
            // Avoid repeatedly scanning a mostly live generation. Bound the
            // next allocation interval by the existing full collection limit.
            self.nursery_step
                .saturating_mul(4)
                .max(NURSERY_CAPACITY)
                .min(self.major_threshold)
        } else if survived <= allocated / 8 {
            SMALL_NURSERY_STEP
        } else if survived <= allocated / 2 {
            // A small interval repeatedly scans live objects and can promote
            // them just before their last owner disappears. Give this cohort
            // one growth step while staying below the normal nursery budget.
            SMALL_NURSERY_STEP * 4
        } else {
            NURSERY_CAPACITY
        };
    }
}

impl Default for GcConfig {
    fn default() -> Self {
        Self {
            threshold: NURSERY_CAPACITY,
            major_threshold: INITIAL_MAJOR_THRESHOLD,
            nursery_step: NURSERY_CAPACITY,
            used_space_percentage: 25,
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
#[repr(C)]
struct GcRuntimeData {
    collections: usize,
    bytes_allocated: usize,
}

#[derive(Debug)]
#[repr(C)]
struct BoaGc {
    /// Strong allocations made since the last collection.
    strongs: StrongBuf,
    runtime: GcRuntimeData,
    config: GcConfig,
    #[cfg(feature = "gc-stress")]
    stress: Option<stress::Stress>,
    arena: Arena,
    /// Whether `strongs` may contain any box whose vtable has `can_resurrect() == true`.
    has_resurrecting_young: bool,
    /// Whether `old_strongs` may contain any box whose vtable has `can_resurrect() == true`.
    has_resurrecting_old: bool,
    /// Survivors that stay marked between full collections.
    old_strongs: Vec<GcErasedPointer>,
    /// Young pure-tracing boxes (`NO_PRE_SWEEP_BIT | IN_UNCOUNTED_LIST_BIT`, `!can_resurrect()`).
    /// Skipped in Phase 0.5, Phase 1 (`trace_non_roots`), and Phase 2 (`mark_heap`), and swept in
    /// one linear pass in Phase 3.
    uncounted_young: StrongBuf,
    /// Old pure-tracing boxes promoted from `uncounted_young`. Skipped in Phase 0.5, Phase 1, and
    /// Phase 2, and swept in one linear pass on full collections.
    uncounted_old: Vec<GcErasedPointer>,
    /// Subset of `uncounted_young U uncounted_old` carrying `IN_RC_CANDIDATES_BIT` (boxes whose
    /// `ref_count` transitioned `0 -> 1`). Checked as potential external roots in Phase 2.
    rc_candidates: Vec<GcErasedPointer>,
    /// Subset of `uncounted_young U uncounted_old` whose `NO_COUNTED_EDGES_BIT` was cleared (e.g.
    /// via `JsObject::try_borrow_mut`). Traced in Phase 1 (`trace_non_roots`).
    extra_counted: Vec<GcErasedPointer>,
    /// Ephemerons allocated since the last collection.
    weaks: Vec<EphemeronPointer>,
    /// Ephemerons that survived a collection. Like `old_strongs`, they stay marked between full
    /// collections.
    old_weaks: Vec<EphemeronPointer>,
    /// Old ephemerons that got a key since the last collection. See `remember_old_ephemeron`.
    remembered_weaks: Vec<EphemeronPointer>,
    /// The weak maps, indexed by their id minus one. `None` is a free id, or an id whose map is
    /// still being made.
    weak_maps: Vec<Option<ErasedWeakMapBoxPointer>>,
    /// Ids in `weak_maps` that are free.
    free_weak_maps: Vec<usize>,
    /// Ids of the weak maps made since the last collection.
    young_weak_maps: Vec<usize>,
    /// Ids of the weak maps that may hold cleared entries, because they were borrowed when the
    /// collector tried to remove them.
    weak_maps_to_clear: Vec<usize>,
    /// Scratch stack for `Tracer`, reused across collections.
    mark_stack: Vec<GcErasedPointer>,
    /// Scratch buffer for dead old-generation strong boxes during full-GC sweep, reused across collections.
    dead_scratch: Vec<GcErasedPointer>,
    /// Scratch buffer for unreachable strong boxes whose finalizer may resurrect, reused across collections.
    resurrecting_dead: Vec<GcErasedPointer>,
    /// Scratch buffer for unreachable ephemerons, reused across collections.
    pending_ephemerons: Vec<EphemeronPointer>,
    /// Scratch buffer for cleared weak-map entries, reused across collections.
    cleared_entries: Vec<ClearedEntry>,
    /// Scratch buffer recording `(page, young_survived_bits)` for dedicated uncounted bitmap
    /// pages promoted during a minor sweep so `retained_young` can demote them in O(pages).
    promoted_uncounted_scratch: Vec<(NonNull<arena::Page>, [u64; 4])>,
    /// Active mark epoch bit (`MARK_A` or `MARK_B`); flipped on every full collection so
    /// surviving old boxes never need an eager mark-clearing pass before Phase 0.
    mark_bit: u32,
    /// Registered byte offset (0 = disabled) of the single outgoing `GcBox` pointer on boxes
    /// carrying `LEAF_TRACE_BIT`.
    leaf_edge_offset: usize,
    /// Low-bit tag mask stripped from the single outgoing `GcBox` pointer at `leaf_edge_offset`.
    leaf_edge_mask: usize,
    /// Re-entrant counter deferring automatic collections during cold JIT deopt materialization.
    defer_collect: u32,
}

impl Drop for BoaGc {
    fn drop(&mut self) {
        #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
        fast_gc::unregister();
        Collector::dump(self);
    }
}

// Whether or not the thread is currently in the sweep phase of garbage collection.
// During this phase, attempts to dereference a `Gc<T>` pointer will trigger a panic.
/// `DropGuard` flags whether the Collector is currently running `Collector::sweep()` or `Collector::dump()`
///
/// While the `DropGuard` is active, all `GcBox`s must not be dereferenced or accessed as it could cause Undefined Behavior
#[derive(Debug, Clone)]
struct DropGuard;

impl DropGuard {
    fn new() -> Self {
        GC_DROPPING.with(|dropping| dropping.set(true));
        #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
        {
            use std::sync::atomic::Ordering;
            let token = apple_thread_token();
            let mut cur = SWEEP_OWNER.load(Ordering::Relaxed);
            loop {
                let next = if cur == 0 {
                    token
                } else if cur & 1 == 0 {
                    (2usize << 1) | 1
                } else {
                    cur + 2
                };
                match SWEEP_OWNER.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }
        }
        #[cfg(all(target_vendor = "apple", not(all(target_arch = "aarch64", not(miri)))))]
        ACTIVE_SWEEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}

impl Drop for DropGuard {
    fn drop(&mut self) {
        GC_DROPPING.with(|dropping| dropping.set(false));
        #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
        {
            use std::sync::atomic::Ordering;
            let mut cur = SWEEP_OWNER.load(Ordering::Relaxed);
            loop {
                let next = if cur & 1 == 0 {
                    0
                } else {
                    let count = cur >> 1;
                    debug_assert!(count >= 1);
                    if count == 1 {
                        0
                    } else {
                        ((count - 1) << 1) | 1
                    }
                };
                match SWEEP_OWNER.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }
        }
        #[cfg(all(target_vendor = "apple", not(all(target_arch = "aarch64", not(miri)))))]
        ACTIVE_SWEEPS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Zero-RC cascade sink passed directly in a register through `finalize_and_drop_*_in_sweep`.
///
/// Using [`Cell`] fields lets both direct callers ([`Self::finalize_gc`]) and fallback
/// `Trace::run_finalizer` -> `Gc::finalize` -> `try_defer_final_decrement` calls push onto the same
/// FIFO buffer through a shared `&CascadeSink` without aliasing UB.
#[doc(hidden)]
#[derive(Debug)]
#[repr(C)]
pub struct CascadeSink {
    cur: Cell<*mut GcErasedPointer>,
    end: *mut GcErasedPointer,
    mark_bit: u32,
    base: *mut GcErasedPointer,
    cap: usize,
}

impl CascadeSink {
    /// Minimum pre-reserved cascade buffer capacity (32 `KiB`, reused across collections).
    ///
    /// If an extreme fan-out ever fills this buffer, excess children fall back to eager
    /// refcount decrement without allocation or spilling on the hot drop path.
    const MIN_CAPACITY: usize = 4096;

    #[inline]
    pub(crate) const fn disabled() -> Self {
        Self {
            cur: Cell::new(std::ptr::null_mut()),
            end: std::ptr::null_mut(),
            mark_bit: 0,
            base: std::ptr::null_mut(),
            cap: 0,
        }
    }

    #[inline]
    pub(crate) fn from_vec(mut vec: Vec<GcErasedPointer>, mark_bit: u32) -> Self {
        debug_assert_eq!(vec.len(), 0);
        debug_assert_ne!(mark_bit, 0);
        if vec.capacity() < Self::MIN_CAPACITY {
            vec.reserve(Self::MIN_CAPACITY);
        }
        let mut vec = mem::ManuallyDrop::new(vec);
        let cap = vec.capacity();
        let base = vec.as_mut_ptr();
        // SAFETY: `base` is valid for `cap >= MIN_CAPACITY` elements.
        let end = unsafe { base.add(cap) };
        Self {
            cur: Cell::new(base),
            end,
            mark_bit,
            base,
            cap,
        }
    }

    #[inline]
    pub(crate) fn into_vec(self) -> Vec<GcErasedPointer> {
        let base = self.base;
        let cur = self.cur.get();
        let cap = self.cap;
        mem::forget(self);
        if cap == 0 {
            Vec::new()
        } else {
            // SAFETY: `base..cur` is initialized and `base` has capacity `cap`.
            let len = unsafe { cur.offset_from(base).cast_unsigned() };
            unsafe { Vec::from_raw_parts(base, len, cap) }
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.cur.get() == self.base
    }

    /// Each entry holds one live reference until the drain consumes it.
    /// Return false when the caller must decrement it immediately.
    #[inline]
    fn try_enqueue(&self, node: GcErasedPointer) -> bool {
        let cur = self.cur.get();
        if cur >= self.end {
            return false;
        }
        // SAFETY: Disabled sinks have cur == end. Otherwise cur points to
        // the first free slot of the preallocated queue.
        unsafe {
            cur.write(node);
            self.cur.set(cur.add(1));
        }
        true
    }

    /// Queues a deferred reference-count decrement (with write prefetch) during Phase 0.5, or
    /// decrements directly when cascading is disabled (`fused_sweep`) or the buffer is full.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn finalize_gc<T: Trace + ?Sized>(&self, gc: &Gc<T>) {
        let node: GcErasedPointer = gc.inner_ptr.cast();
        if self.try_enqueue(node) {
            prefetch_header_and_payload(node);
        } else {
            // SAFETY: `gc` retains a mapped header throughout sweep.
            unsafe { GcHeader::from_erased(&node) }.dec_ref_count();
        }
    }

    /// Opens a register-resident write cursor into this cascade sink for leaf batch finalization.
    ///
    /// Callers MUST invoke [`CascadeCursor::finish`] before calling any helper that may also push
    /// onto this [`CascadeSink`] or returning from the vtable drop function.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn cursor(&self) -> CascadeCursor<'_> {
        CascadeCursor {
            sink: self,
            #[cfg(debug_assertions)]
            start: self.cur.get(),
            cur: self.cur.get(),
            end: self.end,
        }
    }
}

/// Register-resident write cursor into [`CascadeSink`].
///
/// Keeps `cur` and `end` in registers across a leaf object's `shape` and inline property
/// finalization loop so LLVM does not reload/store `CascadeSink`'s fields after every child,
/// writing `cur` back once on [`Self::finish`].
#[doc(hidden)]
#[allow(missing_debug_implementations)]
#[must_use = "commit queued decrements with CascadeCursor::finish"]
pub struct CascadeCursor<'a> {
    sink: &'a CascadeSink,
    #[cfg(debug_assertions)]
    start: *mut GcErasedPointer,
    cur: *mut GcErasedPointer,
    end: *mut GcErasedPointer,
}

impl CascadeCursor<'_> {
    /// Queues a deferred decrement (with write prefetch) during Phase 0.5, or decrements directly
    /// when cascading is disabled or the buffer is full.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn finalize_gc<T: Trace + ?Sized>(&mut self, gc: &Gc<T>) {
        self.finalize_erased_ptr(gc.inner_ptr.cast());
    }

    /// Queues a deferred decrement for an erased [`GcErased`] handle via the register-resident
    /// cursor.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn finalize_gc_erased(&mut self, gc: &GcErased) {
        self.finalize_erased_ptr(gc.as_erased_pointer());
    }

    /// Decrements a likely-shared [`GcErased`] handle (such as a `Shape`) eagerly when
    /// `raw_ref_count > 1`, deferring only the rare final-reference decrement (`raw_ref_count == 1`)
    /// onto the cascade queue so shared L1-hot metadata never enters the FIFO.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn finalize_likely_shared_erased(&mut self, gc: &GcErased) {
        self.finalize_likely_shared_ptr(gc.as_erased_pointer());
    }

    /// Decrements a likely-shared [`Gc`] handle (such as `CodeBlock`, `Realm`, `Script`) eagerly
    /// when `raw_ref_count > 1`, deferring only the rare final-reference decrement.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn finalize_likely_shared_gc<T: Trace + ?Sized>(&mut self, gc: &Gc<T>) {
        self.finalize_likely_shared_ptr(gc.inner_ptr.cast());
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn finalize_likely_shared_ptr(&mut self, node: GcErasedPointer) {
        // SAFETY: `node` retains a mapped header throughout sweep.
        let header = unsafe { GcHeader::from_erased(&node) };
        if !header.try_dec_shared_ref_count() {
            if self.cur < self.end {
                // SAFETY: `self.cur < self.end` means `*self.cur` lies within the cascade buffer;
                // `node`'s refcount remains `1` until popped by the cascade drain.
                unsafe {
                    self.cur.write(node);
                    self.cur = self.cur.add(1);
                }
            } else {
                header.dec_ref_count();
            }
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn finalize_erased_ptr(&mut self, node: GcErasedPointer) {
        if self.cur < self.end {
            prefetch_header_and_payload(node);
            // SAFETY: `self.cur < self.end` means `*self.cur` lies within the cascade buffer.
            unsafe {
                self.cur.write(node);
                self.cur = self.cur.add(1);
            }
        } else {
            // SAFETY: `node` retains a mapped header throughout sweep.
            unsafe { GcHeader::from_erased(&node) }.dec_ref_count();
        }
    }

    /// Commits the updated cursor pointer back to the owning [`CascadeSink`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn finish(self) {
        #[cfg(debug_assertions)]
        debug_assert_eq!(
            self.sink.cur.get(),
            self.start,
            "another finalizer wrote to the cascade queue while a cursor was open"
        );
        self.sink.cur.set(self.cur);
    }
}

impl Drop for CascadeSink {
    fn drop(&mut self) {
        if self.cap != 0 {
            let cur = self.cur.get();
            // SAFETY: `base..cur` is initialized with `Copy` pointers and capacity `cap`.
            let len = unsafe { cur.offset_from(self.base).cast_unsigned() };
            drop(unsafe { Vec::from_raw_parts(self.base, len, self.cap) });
        }
    }
}

thread_local! {
    static CASCADE_TLS: Cell<*const CascadeSink> = const { Cell::new(std::ptr::null()) };
    /// Old-generation `GcBox`es whose `NEEDS_BARRIER_BIT` was cleared when an uncounted
    /// outgoing GC-graph edge was written into them. Kept outside `BoaGc` so a custom
    /// resurrecting finalizer running during `Collector::collect` cannot hit a `RefCell`
    /// borrow conflict if it mutates an old object.
    static REMEMBERED: std::cell::RefCell<Vec<GcErasedPointer>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// `IN_UNCOUNTED_LIST_BIT` boxes whose `ref_count` transitioned `0 -> 1` since the last
    /// collection (guarded by `IN_RC_CANDIDATES_BIT` to prevent duplicates). Kept in TLS outside
    /// `BoaGc` so `inc_ref_count` never borrows `BOA_GC` (even during resurrecting finalizers).
    static RC_CANDIDATES: std::cell::RefCell<Vec<GcErasedPointer>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// `IN_UNCOUNTED_LIST_BIT` boxes whose `NO_COUNTED_EDGES_BIT` transitioned `1 -> 0` since the
    /// last collection (e.g. via `JsObject::try_borrow_mut`). Kept in TLS outside `BoaGc`.
    static EXTRA_COUNTED: std::cell::RefCell<Vec<GcErasedPointer>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn drain_rc_candidates(dst: &mut Vec<GcErasedPointer>) {
    let _ = RC_CANDIDATES.try_with(|slot| {
        let mut src = slot.borrow_mut();
        if !src.is_empty() {
            dst.append(&mut src);
        }
    });
}

#[inline]
fn drain_extra_counted(dst: &mut Vec<GcErasedPointer>) {
    let _ = EXTRA_COUNTED.try_with(|slot| {
        let mut src = slot.borrow_mut();
        if !src.is_empty() {
            dst.append(&mut src);
        }
    });
}

/// Cold slow path invoked when an `IN_UNCOUNTED_LIST_BIT` box transitions `ref_count: 0 -> 1`
/// (callable from both Rust and JIT `retain_gc_box` / rooted fast allocation).
///
/// # Safety
///
/// `owner` must be a non-null pointer with full `GcBox` provenance to a live
/// `IN_UNCOUNTED_LIST_BIT` box allocated on the current thread.
#[doc(hidden)]
#[cold]
#[inline(never)]
pub unsafe extern "C" fn record_rc_candidate_cold(owner: *mut u8) {
    // SAFETY: Caller guarantees `owner` is a non-null live `GcBox` pointer with full provenance.
    let node: GcErasedPointer = unsafe { NonNull::new_unchecked(owner) }.cast();
    // SAFETY: `node` is a live `GcBox`.
    let header = unsafe { GcHeader::from_erased(&node) };
    if header.in_rc_candidates() {
        return;
    }
    header.set_in_rc_candidates();
    let _ = RC_CANDIDATES.try_with(|slot| slot.borrow_mut().push(node));
}

/// Cold slow path invoked when an `IN_UNCOUNTED_LIST_BIT` box clears `NO_COUNTED_EDGES_BIT`.
///
/// # Safety
///
/// `owner` must be a non-null pointer with full `GcBox` provenance to a live
/// `IN_UNCOUNTED_LIST_BIT` box allocated on the current thread.
#[cold]
#[inline(never)]
pub(crate) unsafe fn record_extra_counted_cold(owner: *mut u8) {
    // SAFETY: Caller guarantees `owner` is a non-null live `GcBox` pointer with full provenance.
    let node: GcErasedPointer = unsafe { NonNull::new_unchecked(owner) }.cast();
    let _ = EXTRA_COUNTED.try_with(|slot| slot.borrow_mut().push(node));
}

/// Clears `TRIVIAL_DROP_BIT` (and `LEAF_TRACE_BIT`) on the live `GcBox` pointed to by `owner`.
///
/// # Safety
///
/// `owner` must point to a live `GcBox` allocated on the current thread.
#[doc(hidden)]
#[inline]
pub unsafe fn clear_trivial_drop_raw(owner: NonNull<u8>) {
    let node: GcErasedPointer = owner.cast();
    // SAFETY: Caller guarantees `owner` points to a live `GcBox`.
    let header = unsafe { GcHeader::from_erased(&node) };
    header.clear_trivial_drop();
    if header.in_uncounted_list() {
        // SAFETY: Every `IN_UNCOUNTED_LIST_BIT` box lives in a live arena `Page`.
        unsafe { Arena::mark_nursery_non_trivial(owner) };
    }
}

/// Registers the byte offset and low-bit tag mask of the sole outgoing `GcBox` pointer for
/// boxes carrying `LEAF_TRACE_BIT` on the current thread.
///
/// # Safety
///
/// Every box on the current thread that carries `LEAF_TRACE_BIT` during any GC must have no
/// outgoing GC edges other than a single live `GcBox` pointer stored as a `usize` at `offset`
/// whose address with `mask` cleared points to that live `GcBox`.
#[doc(hidden)]
#[inline]
pub unsafe fn register_leaf_single_edge(offset: usize, mask: usize) {
    debug_assert_ne!(offset, 0);
    debug_assert!(offset.is_multiple_of(align_of::<usize>()));
    BOA_GC.with(|current| {
        let mut gc = current.borrow_mut();
        debug_assert!(
            gc.leaf_edge_offset == 0
                || (gc.leaf_edge_offset == offset && gc.leaf_edge_mask == mask),
            "conflicting leaf_single_edge registration"
        );
        gc.leaf_edge_offset = offset;
        gc.leaf_edge_mask = mask;
    });
}

/// Sets `LEAF_TRACE_BIT` on the `GcHeader` at `owner` (e.g. a prototype header buffer).
///
/// # Safety
///
/// `owner` must point to an initialized `GcHeader` whose box satisfies the
/// [`register_leaf_single_edge`] invariant.
#[doc(hidden)]
#[inline]
pub unsafe fn set_leaf_trace_raw(owner: NonNull<u8>) {
    let node: GcErasedPointer = owner.cast();
    // SAFETY: Caller guarantees `owner` points to an initialized `GcHeader`.
    let header = unsafe { GcHeader::from_erased(&node) };
    header.set_leaf_trace();
}

#[inline]
fn take_remembered() -> Vec<GcErasedPointer> {
    REMEMBERED.with(|slot| mem::take(&mut *slot.borrow_mut()))
}

#[inline]
fn restore_remembered(mut prev: Vec<GcErasedPointer>) {
    if prev.is_empty() {
        return;
    }
    REMEMBERED.with(|slot| {
        let mut cur = slot.borrow_mut();
        if cur.is_empty() {
            *cur = prev;
        } else {
            prev.append(&mut cur);
            *cur = prev;
        }
    });
}

/// Generational write barrier for an uncounted outgoing GC-graph edge written into `owner`.
///
/// # Safety
///
/// `owner` must point to a live `GcBox` allocated on the current thread with `NO_PRE_SWEEP_BIT`
/// set.
#[doc(hidden)]
#[inline]
pub unsafe fn write_barrier_raw(owner: NonNull<u8>) {
    let node: GcErasedPointer = owner.cast();
    // SAFETY: Caller guarantees `owner` points to a live `GcBox`.
    let header = unsafe { GcHeader::from_erased(&node) };
    if header.needs_barrier() {
        // SAFETY: Same contract.
        unsafe { record_remembered_cold(owner.as_ptr()) };
    }
}

/// Cold generational write-barrier slow path callable from both Rust and JIT code.
///
/// # Safety
///
/// `owner` must be a non-null pointer to a live `GcBox` allocated on the current thread with
/// `NO_PRE_SWEEP_BIT` set.
#[doc(hidden)]
#[cold]
#[inline(never)]
pub unsafe extern "C" fn record_remembered_cold(owner: *mut u8) {
    // SAFETY: Caller guarantees `owner` is a non-null live `GcBox` pointer.
    let node: GcErasedPointer = unsafe { NonNull::new_unchecked(owner) }.cast();
    // SAFETY: `node` is a live `GcBox`.
    let header = unsafe { GcHeader::from_erased(&node) };
    if !header.needs_barrier() {
        return;
    }
    header.clear_needs_barrier();
    REMEMBERED.with(|slot| slot.borrow_mut().push(node));
}

// Fast single-thread cascade dispatch on Apple Silicon (avoiding dyld `_tlv_get_addr`):
//   - `0`: no thread is in Phase 0.5 cascade.
//   - `1`: locked during single-thread registration/unregistration (readers fall back to TLS).
//   - even `>= 2` (`token`): sole active thread's `apple_thread_token()`; `CASCADE_CTX` holds its
//     `CascadeSink`.
//   - odd `>= 3` (`(count << 1) | 1`, `count >= 1`): multi-thread fallback via `CASCADE_TLS`.
#[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
static CASCADE_OWNER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
static CASCADE_CTX: std::sync::atomic::AtomicPtr<CascadeSink> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

struct CascadeGuard {
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    token: usize,
}

impl CascadeGuard {
    fn new(sink: &CascadeSink) -> Self {
        let ptr: *const CascadeSink = sink;
        CASCADE_TLS.with(|slot| slot.set(ptr));
        #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
        let token = {
            use std::sync::atomic::Ordering;
            let token = apple_thread_token();
            loop {
                let cur = CASCADE_OWNER.load(Ordering::Acquire);
                if cur == 0 {
                    if CASCADE_OWNER
                        .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
                        .is_ok()
                    {
                        CASCADE_CTX.store(ptr.cast_mut(), Ordering::Relaxed);
                        CASCADE_OWNER.store(token, Ordering::Release);
                        break;
                    }
                } else if cur == 1 {
                    std::hint::spin_loop();
                } else {
                    let next = if cur & 1 == 0 {
                        (2usize << 1) | 1
                    } else {
                        cur + 2
                    };
                    if CASCADE_OWNER
                        .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
                        .is_ok()
                    {
                        break;
                    }
                }
            }
            token
        };
        Self {
            #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
            token,
        }
    }
}

impl Drop for CascadeGuard {
    fn drop(&mut self) {
        #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
        {
            use std::sync::atomic::Ordering;
            loop {
                let cur = CASCADE_OWNER.load(Ordering::Acquire);
                if cur == 1 {
                    std::hint::spin_loop();
                } else if cur == self.token {
                    if CASCADE_OWNER
                        .compare_exchange_weak(self.token, 1, Ordering::Acquire, Ordering::Relaxed)
                        .is_ok()
                    {
                        CASCADE_CTX.store(std::ptr::null_mut(), Ordering::Relaxed);
                        CASCADE_OWNER.store(0, Ordering::Release);
                        break;
                    }
                } else {
                    debug_assert!(cur >= 3 && cur & 1 == 1);
                    let count = cur >> 1;
                    let next = if count == 1 {
                        0
                    } else {
                        ((count - 1) << 1) | 1
                    };
                    if CASCADE_OWNER
                        .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
                        .is_ok()
                    {
                        break;
                    }
                }
            }
        }
        CASCADE_TLS.with(|slot| slot.set(std::ptr::null()));
    }
}

/// Transfer the last reference of a non-resurrecting box to the active
/// cascade. Outside pre-sweep, or if the queue is full, the caller releases
/// the reference directly.
///
/// # Safety
/// `node` must hold the live reference being finalized.
#[inline(never)]
pub(crate) unsafe fn try_defer_final_decrement(node: GcErasedPointer) -> bool {
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    {
        use std::sync::atomic::Ordering;
        let owner = CASCADE_OWNER.load(Ordering::Relaxed);
        if owner == 0 {
            return false;
        }
        if owner == apple_thread_token() {
            let sink = CASCADE_CTX.load(Ordering::Relaxed);
            // SAFETY: `owner == token` guarantees this thread owns `CascadeSink` on its stack.
            return unsafe { (*sink).try_enqueue(node) };
        }
        if owner & 1 == 0 {
            // Another single thread is cascading; this thread is not.
            return false;
        }
    }
    let sink = CASCADE_TLS.with(Cell::get);
    // SAFETY: A non-null `CASCADE_TLS` points to the active sink on this thread.
    !sink.is_null() && unsafe { (*sink).try_enqueue(node) }
}

/// A snapshot of this thread's collector state.
///
/// The collector is otherwise invisible from outside the crate, which makes it
/// impossible to tell a slow *program* from a program that is collecting
/// constantly — the two look identical in a wall-clock measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcStats {
    /// Collections run on this thread since it started.
    pub collections: usize,
    /// Bytes in live GC values and their headers, excluding raw and trailing storage.
    pub bytes_allocated: usize,
    /// Allocation high-water mark that triggers the next collection.
    pub threshold: usize,
    /// Memory that the collector mapped for pages of small boxes.
    pub arena_mapped_bytes: usize,
    /// The part of `arena_mapped_bytes` in pages that hold boxes.
    pub arena_live_bytes: usize,
    /// The part of `arena_mapped_bytes` in free pages that the collector keeps for the next boxes.
    pub arena_free_bytes: usize,
    /// Bytes in raw slots that are in use, such as the property values of objects.
    pub raw_bytes: usize,
}

/// Read this thread's collector state.
#[must_use]
pub fn stats() -> GcStats {
    with_gc(|gc| {
        let gc = gc.borrow();
        let arena = gc.arena.usage();
        GcStats {
            collections: gc.runtime.collections,
            bytes_allocated: gc
                .runtime
                .bytes_allocated
                .saturating_sub(gc.arena.nursery_unused_bytes()),
            threshold: gc.config.threshold,
            arena_mapped_bytes: arena.mapped,
            arena_live_bytes: arena.live,
            arena_free_bytes: arena.free,
            raw_bytes: raw::bytes_in_use(),
        }
    })
}

/// Defers automatic garbage collection on the current thread for the duration of `f`.
///
/// Used around cold JIT deopt virtual-object materialization so unrooted `no_gc_object`
/// registers remain alive until `finish_exit` roots them in the interpreter frame.
pub fn with_gc_deferred<R>(f: impl FnOnce() -> R) -> R {
    struct DeferGuard;
    impl Drop for DeferGuard {
        fn drop(&mut self) {
            let _ = BOA_GC.try_with(|gc| {
                if let Some(mut gc) = gc.try_borrow_mut() {
                    gc.defer_collect = gc.defer_collect.saturating_sub(1);
                }
            });
        }
    }
    with_gc(|gc| {
        let mut gc = gc.borrow_mut();
        gc.defer_collect += 1;
    });
    let _guard = DeferGuard;
    f()
}

/// Runs `f`, which creates values that live long, without a collection of the young generation.
///
/// Such a collection, during `f` or right after it, visits all of these values and frees next to
/// none. The next one waits until the program has allocated its normal budget after `f`. The heap
/// still gets a full collection when it has grown enough for one.
pub fn with_long_lived_allocations<R>(f: impl FnOnce() -> R) -> R {
    with_gc(|gc| {
        let config = &mut gc.borrow_mut().config;
        config.threshold = config.threshold.max(config.major_threshold);
    });
    let result = f();
    with_gc(|gc| {
        let mut gc = gc.borrow_mut();
        let budget_end = gc
            .runtime
            .bytes_allocated
            .saturating_add(gc.config.nursery_step);
        gc.config.threshold = budget_end.min(gc.config.major_threshold);
    });
    result
}

/// Returns `true` if it is safe for a type to run [`Finalize::finalize`].
#[must_use]
#[inline]
pub fn finalizer_safe() -> bool {
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    {
        let owner = SWEEP_OWNER.load(std::sync::atomic::Ordering::Relaxed);
        if owner == 0 {
            return true;
        }
        if owner & 1 == 0 {
            return owner != apple_thread_token();
        }
        finalizer_safe_during_collection()
    }
    #[cfg(all(target_vendor = "apple", not(all(target_arch = "aarch64", not(miri)))))]
    {
        // The sweep counter tracks this thread's own increment in the atomic
        // modification order. Other threads' increments can only force a TLS
        // check, which remains authoritative for the current thread.
        if ACTIVE_SWEEPS.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            return true;
        }
        finalizer_safe_during_collection()
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        finalizer_safe_during_collection()
    }
}

#[cfg_attr(target_vendor = "apple", cold, inline(never))]
#[cfg_attr(not(target_vendor = "apple"), inline(always))]
#[allow(clippy::inline_always)]
fn finalizer_safe_during_collection() -> bool {
    GC_DROPPING.with(|dropping| !dropping.get())
}

/// The Allocator handles allocation of garbage collected values.
///
/// The allocator can trigger a garbage collection.
#[derive(Debug, Clone, Copy)]
struct Allocator;

impl Allocator {
    /// Reserves an arena slot for a box of size class `class`, registers it in `strongs`, and
    /// accounts for `element_size` bytes. Shared non-generic fast path across all arena-sized `T`.
    #[inline]
    fn alloc_arena_slot(class: usize, element_size: usize, can_resurrect: bool) -> NonNull<u8> {
        #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
        {
            if let Some(state_ptr) = fast_gc::try_get_fast() {
                // SAFETY: `try_get_fast()` succeeded, so `state_ptr` points to this thread's
                // live `HeapCell<BoaGc>`. Neither the arena free-list pop nor `strongs` append
                // allocates or invokes user code.
                let state = unsafe { &*state_ptr };
                let slot = unsafe {
                    state.try_with_unchecked(|gc| {
                        #[cfg(feature = "gc-stress")]
                        if gc.stress.is_some() {
                            return None;
                        }
                        let cur = gc.strongs.cur;
                        let end = gc.strongs.end;
                        if gc.runtime.bytes_allocated > gc.config.threshold || cur == end {
                            return None;
                        }
                        let slot = gc.arena.try_reserve_box_class(class)?;
                        // SAFETY: `cur < end` was just verified.
                        cur.write(slot.cast());
                        gc.strongs.cur = cur.add(1);
                        gc.runtime.bytes_allocated += element_size;
                        if can_resurrect {
                            gc.has_resurrecting_young = true;
                        }
                        Some(slot)
                    })
                };
                if let Some(Some(slot)) = slot {
                    return slot;
                }
                // SAFETY: `state_ptr` points to this thread's live `HeapCell<BoaGc>` and
                // `alloc_arena_slot_slow` returns a non-null arena slot.
                return unsafe {
                    NonNull::new_unchecked(Self::alloc_arena_slot_slow(
                        state_ptr,
                        class,
                        element_size,
                        can_resurrect,
                    ))
                };
            }
            // SAFETY: `alloc_arena_slot_slow_unclaimed` returns a non-null arena slot.
            unsafe {
                NonNull::new_unchecked(Self::alloc_arena_slot_slow_unclaimed(
                    class,
                    element_size,
                    can_resurrect,
                ))
            }
        }
        #[cfg(not(all(target_vendor = "apple", target_arch = "aarch64", not(miri))))]
        {
            with_gc(|state| {
                // SAFETY: This callback neither allocates nor invokes user code. Both the arena
                // free-list pop and the `strongs` append use storage that has already been reserved.
                let slot = unsafe {
                    state.try_with_unchecked(|gc| {
                        #[cfg(feature = "gc-stress")]
                        if gc.stress.is_some() {
                            return None;
                        }
                        let cur = gc.strongs.cur;
                        let end = gc.strongs.end;
                        if gc.runtime.bytes_allocated > gc.config.threshold || cur == end {
                            return None;
                        }
                        let slot = gc.arena.try_reserve_box_class(class)?;
                        // SAFETY: `cur < end` was just verified.
                        cur.write(slot.cast());
                        gc.strongs.cur = cur.add(1);
                        gc.runtime.bytes_allocated += element_size;
                        if can_resurrect {
                            gc.has_resurrecting_young = true;
                        }
                        Some(slot)
                    })
                };
                slot.flatten().unwrap_or_else(|| {
                    // SAFETY: `state` is a valid reference and `alloc_arena_slot_slow` returns a
                    // non-null arena slot.
                    unsafe {
                        NonNull::new_unchecked(Self::alloc_arena_slot_slow(
                            std::ptr::from_ref(state),
                            class,
                            element_size,
                            can_resurrect,
                        ))
                    }
                })
            })
        }
    }

    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    #[cold]
    #[inline(never)]
    extern "C" fn alloc_arena_slot_slow_unclaimed(
        class: usize,
        size: usize,
        can_resurrect: bool,
    ) -> *mut u8 {
        with_gc(|state| {
            // SAFETY: `state` is a valid reference for this thread's `HeapCell<BoaGc>`.
            unsafe {
                Self::alloc_arena_slot_slow(std::ptr::from_ref(state), class, size, can_resurrect)
            }
        })
    }

    #[cold]
    #[inline(never)]
    unsafe extern "C" fn alloc_arena_slot_slow(
        state: *const HeapCell<BoaGc>,
        class: usize,
        size: usize,
        can_resurrect: bool,
    ) -> *mut u8 {
        // SAFETY: Caller passes a valid pointer to this thread's `HeapCell<BoaGc>`.
        let mut gc = unsafe { &*state }.borrow_mut();
        Self::manage_state(&mut gc);
        let slot = gc.arena.reserve_box_class(class);
        gc.strongs.push(slot.cast());
        gc.runtime.bytes_allocated += size;
        if can_resurrect {
            gc.has_resurrecting_young = true;
        }
        slot.as_ptr()
    }

    #[cold]
    #[inline(never)]
    fn alloc_boxed<T: Trace>(value: GcBox<T>, can_resurrect: bool) -> NonNull<GcBox<T>> {
        let element_size = size_of::<GcBox<T>>();
        with_gc(|st| {
            let mut gc = st.borrow_mut();

            Self::manage_state(&mut gc);
            let ptr =
                NonNull::new(Box::into_raw(Box::new(value))).expect("Box pointers are non-null");
            gc.strongs.push(ptr.cast());
            gc.runtime.bytes_allocated += element_size;
            if can_resurrect {
                gc.has_resurrecting_young = true;
            }

            ptr
        })
    }

    /// Allocate a new garbage collected value to the Garbage Collector's heap.
    #[inline]
    fn alloc_gc_value<T: Trace>(value: T) -> NonNull<GcBox<T>> {
        let can_resurrect = T::needs_finalize_resurrection_check();
        if Arena::fits::<T>() {
            let ptr: NonNull<GcBox<T>> = Self::alloc_arena_slot(
                Arena::class_of::<T>(),
                size_of::<GcBox<T>>(),
                can_resurrect,
            )
            .cast();
            // SAFETY: `ptr` is an exclusive, properly aligned uninitialized arena slot of
            // `size_of::<GcBox<T>>()`. No GC can run between `alloc_arena_slot` and this write.
            unsafe { GcBox::write_in_arena(ptr, value) };
            ptr
        } else {
            Self::alloc_boxed(GcBox::new(value), can_resurrect)
        }
    }

    /// Moves a freshly allocated non-resurrecting box from the tip of `strongs` directly into
    /// `old_strongs` with `NO_PRE_SWEEP_BIT` and the current old-gen `mark_bit` set.
    ///
    /// # Safety
    ///
    /// `node` must be the box most recently allocated into `strongs` with no intervening
    /// collection or allocation, and its vtable must have `can_resurrect() == false`.
    pub(crate) unsafe fn promote_fresh_to_old_no_pre_sweep(node: GcErasedPointer) {
        with_gc(|gc| {
            let mut gc = gc.borrow_mut();
            let popped = gc.strongs.pop();
            debug_assert_eq!(popped, Some(node));
            // SAFETY: `node` is a freshly allocated, live `GcBox`.
            let header = unsafe { GcHeader::from_erased(&node) };
            header.set_no_pre_sweep();
            header.promote_to_old_barrier();
            header.mark_and_reset_with(gc.mark_bit);
            gc.old_strongs.push(node);
        });
    }

    /// Allocate a new non-resurrecting garbage collected value to the Garbage Collector's heap.
    #[inline]
    fn alloc_gc_value_non_resurrecting<T: Trace>(value: T) -> NonNull<GcBox<T>> {
        if Arena::fits::<T>() {
            let ptr: NonNull<GcBox<T>> =
                Self::alloc_arena_slot(Arena::class_of::<T>(), size_of::<GcBox<T>>(), false).cast();
            // SAFETY: `ptr` is an exclusive, properly aligned uninitialized arena slot of
            // `size_of::<GcBox<T>>()`. No GC can run between `alloc_arena_slot` and this write.
            unsafe { GcBox::write_in_arena_non_resurrecting(ptr, value) };
            ptr
        } else {
            Self::alloc_boxed(GcBox::new_non_resurrecting(value), false)
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn alloc_boxed_init<T: Trace>(
        non_resurrecting: bool,
        can_resurrect: bool,
        init: impl FnOnce(*mut T),
    ) -> NonNull<GcBox<T>> {
        let element_size = size_of::<GcBox<T>>();
        // Run any pending collection before `init` executes so counted handles
        // converted into uncounted GC edges inside `init` (such as `ObjectShape`)
        // stay rooted across collection, matching the arena allocation path.
        with_gc(|st| {
            let mut gc = st.borrow_mut();
            Self::manage_state(&mut gc);
        });

        let mut boxed = Box::<GcBox<T>>::new_uninit();
        // SAFETY: `boxed` owns properly aligned uninitialized memory for `GcBox<T>`.
        // `init` completely initializes `*value_ptr` without panicking or invoking the collector.
        let ptr = unsafe {
            let value_ptr = GcBox::write_header_boxed(boxed.as_mut_ptr(), non_resurrecting);
            init(value_ptr);
            NonNull::new_unchecked(Box::into_raw(boxed.assume_init()))
        };

        with_gc(|st| {
            let mut gc = st.borrow_mut();
            gc.strongs.push(ptr.cast());
            gc.runtime.bytes_allocated += element_size;
            if can_resurrect {
                gc.has_resurrecting_young = true;
            }
        });

        ptr
    }

    /// Allocates a `GcBox<T>` and initializes `T` directly into its value slot.
    ///
    /// Any collection triggered by this allocation completes before `init` runs.
    ///
    /// # Safety
    ///
    /// `init` must completely initialize `*dst` without panicking or triggering GC.
    #[inline]
    unsafe fn alloc_gc_init<T: Trace>(
        non_resurrecting: bool,
        init: impl FnOnce(*mut T),
    ) -> NonNull<GcBox<T>> {
        let can_resurrect = !non_resurrecting && T::needs_finalize_resurrection_check();
        if Arena::fits::<T>() {
            let ptr: NonNull<GcBox<T>> = Self::alloc_arena_slot(
                Arena::class_of::<T>(),
                size_of::<GcBox<T>>(),
                can_resurrect,
            )
            .cast();
            // SAFETY: `ptr` is an exclusive, properly aligned uninitialized arena slot of
            // `size_of::<GcBox<T>>()`. `init` initializes `*value_ptr` without panicking or GC.
            unsafe {
                let value_ptr = GcBox::write_header_in_arena(ptr, non_resurrecting);
                init(value_ptr);
            }
            ptr
        } else {
            // SAFETY: Forwarded to caller's contract.
            unsafe { Self::alloc_boxed_init(non_resurrecting, can_resurrect, init) }
        }
    }

    /// Allocates a non-resurrecting `GcBox<T>` whose GC vtable functions come from canonical type
    /// `C` when `T` fits in the arena, initializing `T` directly into its value slot.
    ///
    /// Any collection triggered by this allocation completes before `init` runs.
    ///
    /// # Safety
    ///
    /// - `init` must completely initialize `*dst` without panicking or triggering GC.
    /// - `T` must be non-resurrecting and have identical GC trace/finalize/drop semantics and
    ///   memory layout to `C`.
    #[inline]
    unsafe fn alloc_gc_init_canonical<T: Trace, C: Trace + 'static>(
        init: impl FnOnce(*mut T),
    ) -> NonNull<GcBox<T>> {
        if Arena::fits::<T>() {
            let ptr: NonNull<GcBox<T>> =
                Self::alloc_arena_slot(Arena::class_of::<T>(), size_of::<GcBox<T>>(), false).cast();
            // SAFETY: `ptr` is an exclusive, properly aligned uninitialized arena slot of
            // `size_of::<GcBox<T>>()`. `init` initializes `*value_ptr` without panicking or GC.
            unsafe {
                let value_ptr = GcBox::write_header_in_arena_canonical::<C>(ptr);
                init(value_ptr);
            }
            ptr
        } else {
            // SAFETY: Forwarded to caller's contract.
            unsafe { Self::alloc_boxed_init(true, false, init) }
        }
    }

    fn alloc_ephemeron<K: Trace + ?Sized, V: Trace>(
        value: EphemeronBox<K, V>,
    ) -> NonNull<EphemeronBox<K, V>> {
        let element_size = size_of_val::<EphemeronBox<K, V>>(&value);
        with_gc(|st| {
            let mut gc = st.borrow_mut();

            Self::manage_state(&mut gc);
            // Safety: value cannot be a null pointer, since `Box` cannot return null pointers.
            let ptr = unsafe { NonNull::new_unchecked(Box::into_raw(Box::new(value))) };
            let erased: NonNull<dyn ErasedEphemeronBox> = ptr;

            gc.weaks.push(erased);
            gc.runtime.bytes_allocated += element_size;

            ptr
        })
    }

    fn alloc_weak_map<K: Trace + ?Sized, V: Trace>() -> WeakMap<K, V> {
        // The id is reserved first, so that every entry of the map can carry it. Until the map is
        // registered below, its slot is `None`, which every user of `weak_maps` skips.
        let id = with_gc(|st| {
            let mut gc = st.borrow_mut();
            if let Some(index) = gc.free_weak_maps.pop() {
                index + 1
            } else {
                gc.weak_maps.push(None);
                gc.weak_maps.len()
            }
        });

        let weak_map = WeakMap {
            inner: Gc::new(GcRefCell::new(RawWeakMap::new(id))),
        };
        let weak = WeakGc::new(&weak_map.inner);

        with_gc(|st| {
            let mut gc = st.borrow_mut();

            let weak_box = WeakMapBox { map: weak };

            // Safety: value cannot be a null pointer, since `Box` cannot return null pointers.
            let ptr = unsafe { NonNull::new_unchecked(Box::into_raw(Box::new(weak_box))) };
            let erased: ErasedWeakMapBoxPointer = ptr;

            gc.weak_maps[id - 1] = Some(erased);
            gc.young_weak_maps.push(id);

            weak_map
        })
    }

    #[inline]
    fn manage_state(gc: &mut BoaGc) {
        #[cfg(feature = "gc-stress")]
        if let Some(stress) = &mut gc.stress {
            if gc.defer_collect == 0
                && !cell::has_active_mut_borrows()
                && let Some(young_only) = stress.on_allocation()
            {
                Collector::collect(gc, young_only, false);
            }
            return;
        }

        if gc.runtime.bytes_allocated > gc.config.threshold && !cell::has_active_mut_borrows() {
            Self::trigger_collect(gc);
        }
    }

    #[cold]
    #[inline(never)]
    fn trigger_collect(gc: &mut BoaGc) {
        if gc.defer_collect != 0 {
            return;
        }
        let young_only = gc.runtime.bytes_allocated <= gc.config.major_threshold;
        Collector::collect(gc, young_only, false);
    }
}

/// An entry of a weak map that the collector cleared because its key died.
///
/// It holds addresses only, so it stays valid to use after the ephemeron or its key is freed.
#[derive(Debug)]
struct ClearedEntry {
    map: usize,
    ephemeron: usize,
    key: usize,
}

/// The ephemerons that one collection visits.
///
/// A full collection visits all of them. A collection of the young generation visits the young
/// ones and the remembered old ones, so that its cost does not grow with the old ones. Skipping
/// an old ephemeron that is not remembered is sound because of these rules:
///
/// - I1. Outside a collection, an ephemeron is marked if and only if it is old. It is allocated
///   unmarked, the sweep keeps the mark of every survivor, and a full collection unmarks the old
///   ones before it marks again.
/// - I2. The key of an old ephemeron that is not remembered is old. A key is written only by
///   `EphemeronBox::new`, which makes a young ephemeron, and by `EphemeronBox::set`, which
///   remembers the ephemeron when it is marked (old). A young key that survives becomes old in
///   the same collection as its young ephemerons.
/// - I3. Only a full collection frees old boxes, strong or ephemeron. So the key of a skipped
///   ephemeron stays allocated, and the ephemeron needs no clearing.
/// - I7. The value of an ephemeron is written only by `EphemeronBox::new` and
///   `EphemeronBox::set`. `WeakMap::insert` with a key that the map holds replaces the
///   ephemeron with a young one. A skipped ephemeron's value is not traced for non-roots, so
///   every edge from it, including an edge that interior mutability in the value adds later,
///   counts as a reference from outside the heap and makes its young target a root. That is
///   what a collection of the young generation must do, because the key is old and is
///   treated as live.
#[derive(Clone, Copy)]
struct Ephemerons<'a> {
    old: &'a [EphemeronPointer],
    young: &'a [EphemeronPointer],
}

impl<'a> Ephemerons<'a> {
    fn iter(self) -> impl Iterator<Item = &'a EphemeronPointer> {
        self.old.iter().chain(self.young)
    }

    fn is_empty(self) -> bool {
        self.old.is_empty() && self.young.is_empty()
    }
}

fn address_of(ephemeron: EphemeronPointer) -> usize {
    ephemeron.cast::<u8>().as_ptr().addr()
}

/// This collector currently functions in four main phases
///
/// Mark -> Finalize -> Mark -> Sweep
///
/// 1. Mark nodes as reachable.
/// 2. Finalize the unreachable nodes.
/// 3. Mark again because `Finalize::finalize` can potentially resurrect dead nodes.
/// 4. Sweep and drop all dead nodes.
///
/// A better approach in a more concurrent structure may be to reorder.
///
/// Mark -> Sweep -> Finalize
#[derive(Default)]
struct PreSweepStats {
    freed_bytes: usize,
    total_cascades: usize,
    reclaimed_cascades: usize,
    unreclaimed_boxed: usize,
}

#[repr(C)]
struct PreSweepCtx<'a> {
    batch: ReleaseBatch,
    cascade: &'a CascadeSink,
    arena: &'a mut Arena,
    stats: PreSweepStats,
}

struct Collector;

impl Collector {
    /// Even an empty heap can still have spare chunks from a large collection.
    fn force_collect(gc: &mut BoaGc) {
        if gc.runtime.bytes_allocated > 0 {
            Self::collect(gc, false, true);
        } else {
            gc.arena.set_reuse_budget(NURSERY_CAPACITY);
        }
    }

    /// Collect the young generation or the full heap.
    fn collect(gc: &mut BoaGc, young_only: bool, tight_trim: bool) {
        let borrows_before = cell::active_borrow_count();
        Self::collect_inner(gc, young_only, tight_trim);
        assert!(
            !(cell::in_active_jit_frame() && borrows_before == 0 && cell::has_active_borrows()),
            "GC finalizer or destructor leaked an active GcRefCell borrow during JIT execution"
        );
    }

    #[allow(clippy::too_many_lines)]
    fn collect_inner(gc: &mut BoaGc, young_only: bool, tight_trim: bool) {
        gc.runtime.collections += 1;
        GC_EPOCH.with(|epoch| epoch.set(epoch.get().wrapping_add(1)));
        let (nursery_count, nursery_unused) = gc.arena.seal_nursery();
        gc.runtime.bytes_allocated -= nursery_unused;
        let young_count_before = gc.strongs.len() + gc.uncounted_young.len() + nursery_count;
        drain_rc_candidates(&mut gc.rc_candidates);
        drain_extra_counted(&mut gc.extra_counted);
        if !young_only {
            // After high survival, the allocator can consume several nurseries
            // before the next full collection. Avoid unmapping and faulting in
            // that working set on every cycle. Bound idle memory per thread.
            let budget = if tight_trim {
                NURSERY_CAPACITY
            } else {
                gc.config.nursery_step.min(3 * INITIAL_MAJOR_THRESHOLD)
            };
            gc.arena.set_reuse_budget(budget);
        }

        let mut remembered = if young_only {
            // I4. Visiting an ephemeron traces its value for non-roots, which counts each edge
            // from the value as an edge inside the heap. Visiting it twice would count an edge
            // twice, and a target that a root still holds could look unreachable. So each
            // ephemeron is visited once: the remembered list holds old ephemerons only (I1), and
            // a key can be set more than once.
            if gc.remembered_weaks.len() > 1 {
                gc.remembered_weaks
                    .sort_unstable_by_key(|eph| address_of(*eph));
                gc.remembered_weaks.dedup_by_key(|eph| address_of(*eph));
            }
            take_remembered()
        } else {
            // A full collection visits every old box and ephemeron anyway. Re-arm
            // `NEEDS_BARRIER_BIT` on every remembered old box before sweep while all old boxes
            // are still allocated.
            gc.remembered_weaks.clear();
            for node in take_remembered() {
                // SAFETY: Every remembered box is a live old box until full sweep.
                unsafe { GcHeader::from_erased(&node) }.set_needs_barrier();
            }
            // Flip the active mark epoch so every surviving old strong box (carrying the previous
            // epoch bit) is immediately treated as unmarked without an eager O(old) clearing pass.
            gc.mark_bit ^= internals::MARK_BITS;
            // Clear per-page mark bitmaps on dedicated pure-uncounted bitmap pages before Phase 0.
            gc.arena.clear_uncounted_mark_bits();
            // Old ephemerons keep their marks between full collections (I1); `old_weaks` is tiny
            // so clear them eagerly for `trace_non_roots` / `mark_heap`.
            for eph in &gc.old_weaks {
                // SAFETY: All old ephemerons are still allocated.
                unsafe { eph.as_ref() }
                    .header()
                    .clear_mark_and_non_root_count();
            }
            Vec::new()
        };

        let mark_bit = gc.mark_bit;
        // Delay header loads on full traversals and on large minor collections whose young heap
        // exceeds L2 cache (e.g. `earley-boyer` cons graphs).
        let mut tracer = Tracer::from_vec(
            mem::take(&mut gc.mark_stack),
            mark_bit,
            !young_only || young_count_before >= 4096,
            gc.leaf_edge_offset,
            gc.leaf_edge_mask,
        );
        let mut unmarked_old = mem::take(&mut gc.dead_scratch);
        let mut resurrecting_dead = mem::take(&mut gc.resurrecting_dead);
        let mut pending_ephemerons = mem::take(&mut gc.pending_ephemerons);
        let mut cleared = mem::take(&mut gc.cleared_entries);
        unmarked_old.clear();
        resurrecting_dead.clear();
        pending_ephemerons.clear();
        cleared.clear();

        let has_resurrecting_young = gc.has_resurrecting_young;
        let may_have_resurrecting =
            has_resurrecting_young || (!young_only && gc.has_resurrecting_old);
        let ephemerons_empty = gc.weaks.is_empty()
            && if young_only {
                gc.remembered_weaks.is_empty()
            } else {
                gc.old_weaks.is_empty()
            };

        // Pin active ephemeron keys via `inc_ref_count()` during pre-sweep so zero-RC pre-sweep
        // can run unconditionally even when ephemerons exist without ever reclaiming an
        // ephemeron's key (or anything reachable from it).
        if !ephemerons_empty {
            let old_ephs = if young_only {
                gc.remembered_weaks.as_slice()
            } else {
                gc.old_weaks.as_slice()
            };
            for eph in old_ephs.iter().chain(gc.weaks.iter()) {
                // SAFETY: All tracked ephemerons and their live keys remain allocated until sweep.
                if let Some(hdr) = unsafe { eph.as_ref().key_header() } {
                    hdr.inc_ref_count();
                }
            }
        }

        let has_active_roots = roots::has_active_roots();

        // Phase 0: Mark every object reachable from active root areas (JIT/VM stacks,
        // `with_roots`) and (for minor collections) old-generation remembered boxes carrying
        // uncounted outgoing edges, before partitioning/pre-sweeping zero-RC boxes or counting
        // non-root edges. Any object marked here has all of its strong descendants marked as well.
        if has_active_roots {
            roots::enqueue(&mut tracer);
            // SAFETY: the active root areas contain live handles.
            unsafe { tracer.trace_until_empty() };
        }
        if young_only && !remembered.is_empty() {
            for &old_node in &remembered {
                // SAFETY: Every box in `remembered` is a live old box whose children may include
                // unmarked young allocations reachable only via uncounted edges.
                let trace_fn = unsafe { old_node.as_ref() }.trace_fn();
                unsafe { trace_fn(old_node, &mut tracer) };
            }
            // SAFETY: All enqueued children are valid live allocations.
            unsafe { tracer.trace_until_empty() };
        }

        // Phase 0.5: Partition Phase-0 marked boxes out of `old_strongs` (full GC, when Phase 0
        // marked a significant fraction of `old_strongs`) and `strongs` (all GCs), reclaiming
        // every acyclic unmarked zero-RC non-resurrecting subgraph in a single backward pass via
        // immediate FIFO cascade (`CascadeSink` + `pre_sweep_drain_cascade`).
        //
        // Pure-tracing lists (`uncounted_young` and `uncounted_old`) are NOT scanned here: every
        // box in them carries `NO_PRE_SWEEP_BIT` and `!can_resurrect()`, so they are swept in a
        // single linear pass in Phase 3 (`fused_sweep`).
        let has_counted_phase05 =
            !gc.strongs.is_empty() || (!young_only && !gc.old_strongs.is_empty());
        let old_partitioned = !young_only
            && has_active_roots
            && tracer.marked_count() > 0
            && !gc.old_strongs.is_empty()
            && tracer.marked_count() >= gc.old_strongs.len() / 4;
        let (
            saw_resurrecting_old_marked,
            saw_resurrecting_young_marked,
            young_promoted_phase05,
            mut deferred_remaining,
            mut deferred_remaining_boxed,
        ) = if has_counted_phase05 {
            let _guard = DropGuard::new();
            gc.arena.set_defer_chunk_free(true);
            let cascade_sink = CascadeSink::from_vec(tracer.take_stack(), mark_bit);
            {
                let cascade_guard = CascadeGuard::new(&cascade_sink);
                let mut ctx = PreSweepCtx {
                    cascade: &cascade_sink,
                    arena: &mut gc.arena,
                    batch: ReleaseBatch::new(),
                    stats: PreSweepStats::default(),
                };

                // Scan young boxes (`gc.strongs`) BEFORE old boxes (`gc.old_strongs`) in
                // newest-to-oldest order across generations: dead young objects drop first and
                // cascade dead old targets before `old_strongs` is scanned, so those old targets
                // are skipped in O(1) as `AlreadyDropped` instead of being pushed to `unmarked_old`.
                let old_len_initial = gc.old_strongs.len();
                // SAFETY: Ephemeron keys are pinned, `DropGuard` and `CascadeGuard` are active,
                // and resurrecting boxes carry `CAN_RESURRECT_BIT` in `ref_count`. Marked young
                // boxes are promoted onto `gc.old_strongs[old_len_initial..]` in allocation order.
                let saw_young = gc.strongs.with_vec(|strongs| unsafe {
                    Self::pre_sweep_young_backward(
                        strongs,
                        &mut gc.old_strongs,
                        mark_bit,
                        has_resurrecting_young,
                        &mut ctx,
                    )
                });
                let young_promoted = gc.old_strongs.len() - old_len_initial;
                if young_promoted > 1 {
                    gc.old_strongs[old_len_initial..].reverse();
                }

                let saw_old = if young_only || old_len_initial == 0 {
                    false
                } else if old_partitioned {
                    // SAFETY: Same preconditions as above; scans only `0..old_len_initial` and
                    // shifts promoted young boxes `old_len_initial..` down behind live old boxes.
                    unsafe {
                        Self::partition_and_pre_sweep_old_backward(
                            &mut gc.old_strongs,
                            old_len_initial,
                            &mut unmarked_old,
                            mark_bit,
                            gc.has_resurrecting_old,
                            &mut ctx,
                        )
                    }
                } else {
                    // SAFETY: Same preconditions as above.
                    unsafe {
                        Self::pre_sweep_unmarked_old_backward(
                            &mut gc.old_strongs,
                            old_len_initial,
                            mark_bit,
                            &mut ctx,
                        );
                    }
                    false
                };

                // Remove tracking entries for boxes that were visited and kept before a later
                // cascade dropped them. Arena slots were already released (or lease-deferred)
                // inline in `pre_sweep_drain_cascade`, so when every remaining entry across `gc.strongs`
                // and `unmarked_old` is a non-boxed cascade (true for all acyclic heaps), both
                // vectors clear in O(1) without touching a single header.
                let mut remaining = ctx.stats.total_cascades - ctx.stats.reclaimed_cascades;
                let mut remaining_boxed = ctx.stats.unreclaimed_boxed;
                let mut defer_rem = 0usize;
                let mut defer_rem_boxed = 0usize;
                if remaining > 0 {
                    let old_scan_len = if young_only {
                        0
                    } else if old_partitioned {
                        unmarked_old.len()
                    } else {
                        gc.old_strongs.len()
                    };
                    if remaining_boxed == 0
                        && (young_only || old_partitioned)
                        && remaining == gc.strongs.len() + unmarked_old.len()
                    {
                        debug_assert!(gc.strongs.as_slice().iter().chain(unmarked_old.iter()).all(
                            |node| {
                                // SAFETY: `defer_chunk_free` keeps all dropped arena headers readable.
                                unsafe { GcHeader::from_erased(node) }.dropped_boxed()
                                    == Some(false)
                            }
                        ));
                        gc.strongs.clear();
                        unmarked_old.clear();
                    } else if remaining < gc.strongs.len() + old_scan_len {
                        // Surviving unmarked boxes exist, so Phase 1 (`trace_non_roots`) will
                        // scan these vectors anyway. Keep `defer_chunk_free` active and fuse
                        // dropped-entry compaction into `trace_non_roots` to avoid a separate
                        // full pass over `strongs` / `old`.
                        defer_rem = remaining;
                        defer_rem_boxed = remaining_boxed;
                    } else {
                        // SAFETY: `gc.strongs` contains valid pointers while `defer_chunk_free` is active.
                        gc.strongs.with_vec(|strongs| unsafe {
                            Self::compact_dropped(strongs, &mut remaining, &mut remaining_boxed);
                        });
                        if remaining > 0 && !young_only {
                            if remaining_boxed == 0
                                && old_partitioned
                                && remaining == unmarked_old.len()
                            {
                                debug_assert!(unmarked_old.iter().all(|node| {
                                    // SAFETY: `defer_chunk_free` keeps all dropped arena headers readable.
                                    unsafe { GcHeader::from_erased(node) }.dropped_boxed()
                                        == Some(false)
                                }));
                                unmarked_old.clear();
                                remaining = 0;
                            } else {
                                let old_vec = if old_partitioned {
                                    &mut unmarked_old
                                } else {
                                    &mut gc.old_strongs
                                };
                                // SAFETY: Same preconditions as above.
                                unsafe {
                                    Self::compact_dropped(
                                        old_vec,
                                        &mut remaining,
                                        &mut remaining_boxed,
                                    );
                                }
                            }
                        }
                        debug_assert_eq!(
                            remaining, 0,
                            "every cascaded box must be reclaimed from strongs or old_strongs"
                        );
                        debug_assert_eq!(
                            remaining_boxed, 0,
                            "every cascaded boxed allocation must be freed"
                        );
                    }
                }

                // SAFETY: All buffered slots belong to `ctx.arena` (`gc.arena`).
                unsafe { ctx.batch.flush(ctx.arena) };
                let stats = ctx.stats;

                if defer_rem == 0 {
                    gc.arena.set_defer_chunk_free(false);
                }
                gc.runtime.bytes_allocated -= stats.freed_bytes;
                drop(cascade_guard);
                tracer.restore_stack(cascade_sink.into_vec());
                (
                    saw_old,
                    saw_young,
                    young_promoted,
                    defer_rem,
                    defer_rem_boxed,
                )
            }
        } else {
            (false, false, 0, 0, 0)
        };

        if !ephemerons_empty {
            let old_ephs = if young_only {
                gc.remembered_weaks.as_slice()
            } else {
                gc.old_weaks.as_slice()
            };
            for eph in old_ephs.iter().chain(gc.weaks.iter()) {
                // SAFETY: Every ephemeron key that was pinned above had `ref_count >= 1` throughout
                // pre-sweep, so it is still allocated and its refcount restores cleanly.
                if let Some(hdr) = unsafe { eph.as_ref().key_header() } {
                    hdr.dec_ref_count();
                }
            }
        }

        // Fast exit when Phase 0 + 0.5 already marked or reclaimed every box across both counted
        // and pure-tracing lists and there are no ephemerons to process.
        let old_remaining_empty = if young_only || old_partitioned {
            unmarked_old.is_empty()
        } else {
            gc.old_strongs.is_empty()
        };
        let uncounted_active_empty = gc.uncounted_young.is_empty()
            && !gc.arena.has_nursery_pages()
            && !gc.arena.has_dirty_uncounted_pages()
            && (young_only || (gc.uncounted_old.is_empty() && !gc.arena.has_uncounted_pages()));
        if ephemerons_empty
            && gc.strongs.is_empty()
            && old_remaining_empty
            && gc.rc_candidates.is_empty()
            && gc.extra_counted.is_empty()
            && uncounted_active_empty
        {
            debug_assert_eq!(deferred_remaining, 0);
            if young_only {
                gc.has_resurrecting_old |= saw_resurrecting_young_marked;
            } else {
                gc.has_resurrecting_old =
                    saw_resurrecting_old_marked | saw_resurrecting_young_marked;
            }
            gc.has_resurrecting_young = false;
            raw::trim_after_collection(&mut gc.arena, tight_trim);
            gc.mark_stack = tracer.into_vec();
            gc.dead_scratch = unmarked_old;
            gc.resurrecting_dead = resurrecting_dead;
            gc.pending_ephemerons = pending_ephemerons;
            if young_only {
                if !gc.young_weak_maps.is_empty() {
                    for id in mem::take(&mut gc.young_weak_maps) {
                        Self::free_weak_map_if_dead(gc, id);
                    }
                }
            } else {
                gc.young_weak_maps.clear();
                for id in 1..=gc.weak_maps.len() {
                    Self::free_weak_map_if_dead(gc, id);
                }
            }
            Self::remove_cleared_entries(gc, &cleared);
            gc.cleared_entries = cleared;
            Self::finish_collection(
                gc,
                young_only,
                young_count_before,
                young_promoted_phase05,
                0,
                0,
                Vec::new(),
                !has_resurrecting_young && ephemerons_empty,
                remembered,
            );
            return;
        }

        // On full collections, clear stale previous-epoch mark bits on unmarked `rc_candidates`
        // and `extra_counted` boxes before `trace_non_roots` / `mark_heap` so `inc_non_root_count`
        // and `is_rooted` treat them accurately (we never scan `uncounted_old` in Phase 0.5).
        if !young_only {
            for &node in &gc.rc_candidates {
                // SAFETY: Every box in `rc_candidates` is still allocated until Phase 3 sweep.
                let hdr = unsafe { GcHeader::from_erased(&node) };
                if !hdr.is_marked_with(mark_bit) {
                    hdr.clear_mark_and_non_root_count();
                }
            }
            for &node in &gc.extra_counted {
                // SAFETY: Every box in `extra_counted` is still allocated until Phase 3 sweep.
                let hdr = unsafe { GcHeader::from_erased(&node) };
                if !hdr.is_marked_with(mark_bit) {
                    hdr.clear_mark_and_non_root_count();
                }
            }
        }

        let skip_phase12 = ephemerons_empty
            && gc.strongs.is_empty()
            && old_remaining_empty
            && gc.rc_candidates.is_empty()
            && gc.extra_counted.is_empty();

        let (has_strong_dead, has_weak_dead, ran_resurrecting_pass) = if skip_phase12 {
            debug_assert_eq!(deferred_remaining, 0);
            (false, false, false)
        } else {
            if deferred_remaining > 0 {
                // SAFETY: `defer_chunk_free` keeps all dropped arena headers mapped and readable
                // until `compact_and_trace_non_roots` finishes removing them from `strongs` / `old`.
                gc.strongs.with_vec(|strongs| unsafe {
                    Self::compact_and_trace_non_roots::<false>(
                        strongs,
                        mark_bit,
                        &mut deferred_remaining,
                        &mut deferred_remaining_boxed,
                    );
                });
                if !young_only {
                    if deferred_remaining > 0 {
                        if deferred_remaining_boxed == 0
                            && old_partitioned
                            && deferred_remaining == unmarked_old.len()
                        {
                            debug_assert!(unmarked_old.iter().all(|node| {
                                // SAFETY: `defer_chunk_free` keeps all dropped arena headers readable.
                                unsafe { GcHeader::from_erased(node) }.dropped_boxed()
                                    == Some(false)
                            }));
                            unmarked_old.clear();
                            deferred_remaining = 0;
                        } else if old_partitioned {
                            // SAFETY: Every live box in `unmarked_old` is unmarked.
                            unsafe {
                                Self::compact_and_trace_non_roots::<false>(
                                    &mut unmarked_old,
                                    mark_bit,
                                    &mut deferred_remaining,
                                    &mut deferred_remaining_boxed,
                                );
                            }
                        } else {
                            // SAFETY: `gc.old_strongs` may contain both marked and unmarked boxes.
                            unsafe {
                                Self::compact_and_trace_non_roots::<true>(
                                    &mut gc.old_strongs,
                                    mark_bit,
                                    &mut deferred_remaining,
                                    &mut deferred_remaining_boxed,
                                );
                            }
                        }
                    } else {
                        let old_slice: &[GcErasedPointer] = if old_partitioned {
                            &unmarked_old
                        } else {
                            &gc.old_strongs
                        };
                        Self::trace_non_roots_slice::<true>(old_slice, mark_bit);
                    }
                }
                debug_assert_eq!(
                    deferred_remaining, 0,
                    "every cascaded box must be reclaimed from strongs or old_strongs"
                );
                debug_assert_eq!(
                    deferred_remaining_boxed, 0,
                    "every cascaded boxed allocation must be freed"
                );
                gc.arena.set_defer_chunk_free(false);
                Self::trace_non_roots_slice::<true>(&gc.extra_counted, mark_bit);
                let ephemerons = Ephemerons {
                    old: if young_only {
                        &gc.remembered_weaks
                    } else {
                        &gc.old_weaks
                    },
                    young: &gc.weaks,
                };
                for eph in ephemerons.iter() {
                    // SAFETY: Every ephemeron remains valid until sweep.
                    let eph_ref = unsafe { eph.as_ref() };
                    eph_ref.trace_non_roots();
                }
            } else {
                let ephemerons = Ephemerons {
                    old: if young_only {
                        &gc.remembered_weaks
                    } else {
                        &gc.old_weaks
                    },
                    young: &gc.weaks,
                };
                let old_slice: &[GcErasedPointer] = if young_only {
                    &[]
                } else if old_partitioned {
                    &unmarked_old
                } else {
                    &gc.old_strongs
                };
                Self::trace_non_roots(gc, old_slice, ephemerons, mark_bit);
            }

            let ephemerons = Ephemerons {
                old: if young_only {
                    &gc.remembered_weaks
                } else {
                    &gc.old_weaks
                },
                young: &gc.weaks,
            };

            let old_slice: &[GcErasedPointer] = if young_only {
                &[]
            } else if old_partitioned {
                &unmarked_old
            } else {
                &gc.old_strongs
            };

            let has_strong_dead = Self::mark_heap(
                &mut tracer,
                old_slice,
                gc.strongs.as_slice(),
                &gc.rc_candidates,
                ephemerons,
                may_have_resurrecting,
                &mut resurrecting_dead,
                &mut pending_ephemerons,
            );

            debug_assert!(tracer.is_empty(), "The mark stack should be empty");

            let has_weak_dead = !pending_ephemerons.is_empty();
            let has_resurrecting_ephemeron = has_weak_dead
                && pending_ephemerons
                    .iter()
                    // SAFETY: All pointers in `pending_ephemerons` remain valid until sweep.
                    .any(|eph| unsafe { eph.as_ref() }.can_resurrect());
            let ran_resurrecting_pass = !resurrecting_dead.is_empty() || has_resurrecting_ephemeron;
            if ran_resurrecting_pass {
                // Finalize only allocations that may run custom finalizer code (plus pending
                // ephemerons). Non-resurrecting dead allocations remain untouched until resurrection
                // checks complete so any custom finalizer can safely inspect or revive them.
                // SAFETY: All passed pointers are valid, since we won't drop or deallocate until
                // `Self::fused_sweep`.
                unsafe { Self::finalize(&resurrecting_dead, &pending_ephemerons, &mut cleared) };

                drain_rc_candidates(&mut gc.rc_candidates);
                drain_extra_counted(&mut gc.extra_counted);
                if young_only {
                    let mut newly_remembered = take_remembered();
                    if !newly_remembered.is_empty() {
                        remembered.append(&mut newly_remembered);
                    }
                } else {
                    for node in take_remembered() {
                        // SAFETY: All old boxes remain mapped until `fused_sweep`.
                        unsafe { GcHeader::from_erased(&node) }.set_needs_barrier();
                    }
                }

                let old_slice: &[GcErasedPointer] = if young_only {
                    &[]
                } else if old_partitioned {
                    &unmarked_old
                } else {
                    &gc.old_strongs
                };
                Self::mark_heap_after_finalize(
                    &mut tracer,
                    old_slice,
                    gc.strongs.as_slice(),
                    &gc.rc_candidates,
                    &gc.extra_counted,
                    &pending_ephemerons,
                    &remembered,
                );
            } else if has_weak_dead {
                // None of the pending ephemerons can resurrect (e.g. `WeakGc<T>` where `V = ()`).
                // Clear their key/value slots and record weak-map removals without rescanning strongs.
                // SAFETY: All pointers in `pending_ephemerons` are valid until `Self::fused_sweep`.
                unsafe { Self::finalize(&[], &pending_ephemerons, &mut cleared) };
            }

            (has_strong_dead, has_weak_dead, ran_resurrecting_pass)
        };

        // Prune auxiliary pure-tracing sets BEFORE Phase 3 sweep frees dead boxes so neither
        // `rc_candidates` nor `extra_counted` can ever retain a dangling pointer.
        if !gc.rc_candidates.is_empty() {
            gc.rc_candidates.retain(|&node| {
                // SAFETY: Every box in `rc_candidates` is still allocated until `fused_sweep`.
                let header = unsafe { GcHeader::from_erased(&node) };
                debug_assert!(header.in_uncounted_list());
                if !header.is_marked_with(mark_bit) {
                    false
                } else if header.ref_count() == 0 {
                    header.clear_in_rc_candidates();
                    false
                } else {
                    true
                }
            });
        }
        if !gc.extra_counted.is_empty() {
            gc.extra_counted.retain(|&node| {
                // SAFETY: Every box in `extra_counted` is still allocated until `fused_sweep`.
                let header = unsafe { GcHeader::from_erased(&node) };
                debug_assert!(header.in_uncounted_list());
                header.is_marked_with(mark_bit)
            });
        }

        let mut promoted_uncounted = mem::take(&mut gc.promoted_uncounted_scratch);
        promoted_uncounted.clear();

        // SAFETY: All heap vectors contain valid allocations, and every unmarked box with
        // `can_resurrect() == true` was finalized above if `ran_resurrecting_pass`.
        let (
            surviving_resurrecting,
            young_promoted_sweep,
            uncounted_promoted_vec,
            uncounted_promoted_bitmap,
        ) = gc.strongs.with_vec(|strongs| {
            gc.uncounted_young.with_vec(|uncounted_young| unsafe {
                Self::fused_sweep(
                    has_strong_dead,
                    ran_resurrecting_pass,
                    has_weak_dead,
                    young_only,
                    old_partitioned,
                    has_resurrecting_young,
                    may_have_resurrecting,
                    mark_bit,
                    &mut unmarked_old,
                    strongs,
                    &mut gc.old_strongs,
                    uncounted_young,
                    &mut gc.uncounted_old,
                    &mut promoted_uncounted,
                    &mut gc.weaks,
                    (!young_only).then_some(&mut gc.old_weaks),
                    &mut gc.runtime.bytes_allocated,
                    &mut gc.arena,
                    tight_trim,
                )
            })
        });
        if young_only {
            gc.has_resurrecting_old |= saw_resurrecting_young_marked | surviving_resurrecting;
        } else {
            gc.has_resurrecting_old = saw_resurrecting_old_marked
                | saw_resurrecting_young_marked
                | surviving_resurrecting;
        }
        gc.has_resurrecting_young = false;

        unmarked_old.clear();
        resurrecting_dead.clear();
        pending_ephemerons.clear();
        gc.mark_stack = tracer.into_vec();
        gc.dead_scratch = unmarked_old;
        gc.resurrecting_dead = resurrecting_dead;
        gc.pending_ephemerons = pending_ephemerons;

        // Weak maps have to be cleared after the sweep, since the process dereferences GcBoxes.
        // I3: only a full collection can free an old map.
        if young_only {
            for id in mem::take(&mut gc.young_weak_maps) {
                Self::free_weak_map_if_dead(gc, id);
            }
        } else {
            gc.young_weak_maps.clear();
            for id in 1..=gc.weak_maps.len() {
                Self::free_weak_map_if_dead(gc, id);
            }
        }
        Self::remove_cleared_entries(gc, &cleared);
        cleared.clear();
        gc.cleared_entries = cleared;

        gc.remembered_weaks.clear();
        gc.old_weaks.append(&mut gc.weaks);

        Self::finish_collection(
            gc,
            young_only,
            young_count_before,
            young_promoted_phase05 + young_promoted_sweep,
            uncounted_promoted_vec,
            uncounted_promoted_bitmap,
            promoted_uncounted,
            !has_resurrecting_young && ephemerons_empty,
            remembered,
        );
    }

    fn demote_uncounted_pages(
        arena: &mut Arena,
        promoted_uncounted: &mut Vec<(NonNull<arena::Page>, [u64; 4])>,
    ) {
        for (page, surv_bits) in promoted_uncounted.drain(..) {
            // SAFETY: `page` is an active dedicated uncounted bitmap page owned by
            // `arena`, and `surv_bits` marks its surviving young slots.
            let (stride, first_slot) = unsafe { arena.demote_uncounted_survivors(page, surv_bits) };
            for (w, mut bits) in surv_bits.into_iter().enumerate() {
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let idx = (w << 6) | b;
                    // SAFETY: `idx < capacity` lies inside `page` and holds a live box.
                    let slot = unsafe { first_slot.add(idx * stride) };
                    let node: GcErasedPointer = unsafe { NonNull::new_unchecked(slot) }.cast();
                    unsafe { GcHeader::from_erased(&node) }.demote_to_young();
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_collection(
        gc: &mut BoaGc,
        young_only: bool,
        young_count_before: usize,
        counted_promoted: usize,
        uncounted_promoted_vec: usize,
        uncounted_promoted_bitmap: usize,
        mut promoted_uncounted: Vec<(NonNull<arena::Page>, [u64; 4])>,
        can_retain_young: bool,
        remembered: Vec<GcErasedPointer>,
    ) {
        let young_survived = counted_promoted + uncounted_promoted_vec + uncounted_promoted_bitmap;
        if young_only {
            // Keep a small surviving cohort in the nursery. A collection can interrupt a
            // burst of temporary allocations while their last owner is still on the stack.
            // Promoting that entire cohort would pin it until the next full collection.
            // Weak boxes that have been promoted can assume their surviving keys are old.
            // Prior old ephemerons already have old keys, except for remembered ephemerons.
            // A collection that visited any ephemerons promotes every surviving key.
            let retained_young = can_retain_young
                && young_survived != 0
                && young_count_before >= 1024
                && young_survived <= young_count_before / 4;
            if retained_young {
                let demote_tail = |old_vec: &mut Vec<GcErasedPointer>,
                                   young_buf: &mut StrongBuf,
                                   promoted: usize| {
                    if promoted == 0 {
                        return;
                    }
                    let start = old_vec.len() - promoted;
                    let slice = &old_vec[start..];
                    let len = slice.len();
                    let prefetch_limit = len.saturating_sub(Self::PREFETCH_DIST);
                    for i in 0..prefetch_limit {
                        prefetch_write(slice[i + Self::PREFETCH_DIST].as_ptr().cast::<u8>());
                        // SAFETY: These are still allocated, marked survivors of this collection.
                        unsafe { slice[i].as_ref() }.header.demote_to_young();
                    }
                    for &node in &slice[prefetch_limit..] {
                        // SAFETY: These are still allocated, marked survivors of this collection.
                        unsafe { node.as_ref() }.header.demote_to_young();
                    }
                    young_buf.with_vec(|vec| vec.extend_from_slice(slice));
                    old_vec.truncate(start);
                };
                demote_tail(&mut gc.old_strongs, &mut gc.strongs, counted_promoted);
                demote_tail(
                    &mut gc.uncounted_old,
                    &mut gc.uncounted_young,
                    uncounted_promoted_vec,
                );
                Self::demote_uncounted_pages(&mut gc.arena, &mut promoted_uncounted);
                // Demoted young boxes may still be referenced by old boxes in `remembered`, so
                // keep those old boxes remembered (with `NEEDS_BARRIER_BIT == 0`) for the next
                // minor collection.
                restore_remembered(remembered);
            } else {
                // Every surviving young box was promoted to old (`strongs` and `uncounted_young`
                // are now empty), so no old->young edges remain; re-arm `NEEDS_BARRIER_BIT` on
                // every remembered box.
                for node in remembered {
                    // SAFETY: Every box in `remembered` is a live old box (`young_only` never
                    // sweeps old boxes).
                    unsafe { GcHeader::from_erased(&node) }.set_needs_barrier();
                }
            }
            promoted_uncounted.clear();
            if promoted_uncounted.capacity() > 0 {
                gc.promoted_uncounted_scratch = promoted_uncounted;
            }
            gc.config.adjust_nursery(young_count_before, young_survived);
        } else {
            promoted_uncounted.clear();
            if promoted_uncounted.capacity() > 0 {
                gc.promoted_uncounted_scratch = promoted_uncounted;
            }
            if gc.old_strongs.capacity() > gc.old_strongs.len().saturating_mul(2).max(4096) {
                gc.old_strongs.shrink_to_fit();
            }
            if gc.uncounted_old.capacity() > gc.uncounted_old.len().saturating_mul(2).max(4096) {
                gc.uncounted_old.shrink_to_fit();
            }
            if gc.rc_candidates.capacity() > gc.rc_candidates.len().saturating_mul(2).max(256) {
                gc.rc_candidates.shrink_to_fit();
            }
            if gc.extra_counted.capacity() > gc.extra_counted.len().saturating_mul(2).max(256) {
                gc.extra_counted.shrink_to_fit();
            }
            if gc.old_weaks.capacity() > gc.old_weaks.len().saturating_mul(2).max(256) {
                gc.old_weaks.shrink_to_fit();
            }
            let live = gc.runtime.bytes_allocated;
            let shrunk_major =
                live < gc.config.major_threshold / 200 * gc.config.used_space_percentage;
            if live > gc.config.major_threshold / 100 * gc.config.used_space_percentage
                || shrunk_major
            {
                gc.config.major_threshold = (live / gc.config.used_space_percentage)
                    .saturating_mul(100)
                    .max(INITIAL_MAJOR_THRESHOLD);
            }
            if !shrunk_major
                && gc.config.major_threshold > INITIAL_MAJOR_THRESHOLD
                && gc.config.nursery_step > NURSERY_CAPACITY
            {
                // Preserve the signal of an earlier high-survival collection in a large heap.
                gc.config.nursery_step = gc.config.major_threshold;
            } else if shrunk_major {
                gc.config.nursery_step = NURSERY_CAPACITY;
            } else {
                gc.config.adjust_nursery(young_count_before, young_survived);
            }
        }
        gc.config.threshold = gc.config.major_threshold.min(
            gc.runtime
                .bytes_allocated
                .saturating_add(gc.config.nursery_step),
        );
    }

    /// Frees the weak map with id `id` if its map died.
    fn free_weak_map_if_dead(gc: &mut BoaGc, id: usize) {
        let Some(map) = gc.weak_maps[id - 1] else {
            return;
        };
        // SAFETY: A registered weak map box is valid until this function frees it.
        if unsafe { map.as_ref() }.is_live() {
            return;
        }
        gc.weak_maps[id - 1] = None;
        gc.free_weak_maps.push(id - 1);
        // SAFETY:
        // The `Allocator` must always ensure its start node is a valid, non-null pointer that
        // was allocated by `Box::from_raw(Box::new(..))`.
        let _unmarked_node = unsafe { Box::from_raw(map.as_ptr()) };
    }

    /// Removes the entries whose keys died from their maps.
    ///
    /// I5. This never dereferences a cleared ephemeron or its key. It finds an entry by the
    /// hash of the key's address and compares the ephemeron's address. All of it happens in the
    /// collection that cleared the entries, and the collector allocates nothing in between, so
    /// no address can belong to a new allocation yet. An ephemeron that is not in its map's
    /// table, because the entry was removed or the map is another one with a reused id, is
    /// simply not found.
    ///
    /// I6. When the table of a map that survived the sweep holds an ephemeron, that ephemeron
    /// survived the sweep too: tracing the table marks it, and a table that is not traced belongs
    /// to an old map, which counts as a reference from outside the heap for each young entry and
    /// keeps its mark on each old one (I1). So dropping a removed entry only touches live
    /// ephemerons.
    fn remove_cleared_entries(gc: &mut BoaGc, cleared: &[ClearedEntry]) {
        if cleared.is_empty() && gc.weak_maps_to_clear.is_empty() {
            return;
        }

        let map_of =
            |gc: &BoaGc, id: usize| gc.weak_maps.get(id.wrapping_sub(1)).copied().flatten();

        // A map that was borrowed in an earlier collection may have been resized since, which
        // hashes its cleared entries differently, so it gets one pass over all its entries.
        let mut retry = mem::take(&mut gc.weak_maps_to_clear);
        retry.retain(|&id| {
            map_of(gc, id).is_some_and(|map| {
                // SAFETY: A registered weak map box is valid during the collection.
                !unsafe { map.as_ref() }.clear_dead_entries()
            })
        });

        for entry in cleared {
            let Some(map) = map_of(gc, entry.map) else {
                continue;
            };
            // SAFETY: A registered weak map box is valid during the collection.
            if !unsafe { map.as_ref() }.remove_cleared(entry.ephemeron, entry.key) {
                retry.push(entry.map);
            }
        }

        retry.sort_unstable();
        retry.dedup();
        gc.weak_maps_to_clear = retry;
    }

    const PREFETCH_DIST: usize = 32;

    /// Frees the `Box` memory of a heap-boxed allocation whose value was already finalized and
    /// dropped during Phase 0.5 zero-RC cascade.
    #[cold]
    #[inline(never)]
    unsafe fn dealloc_already_dropped_boxed(node: GcErasedPointer) {
        // SAFETY: Heap-boxed allocations are never placed on an arena free list, so
        // `node`'s vtable remains valid until `dealloc_boxed_fn` frees the box memory.
        let dealloc = unsafe { node.as_ref() }.vtable.dealloc_boxed_fn();
        // SAFETY: `node`'s value was already dropped by `pre_sweep_drop_and_drain`.
        unsafe { dealloc(node) };
    }

    /// Consume queued references in FIFO order, including those queued by
    /// dropping a node. Thread teardown keeps arena slots until the heap is
    /// unmapped, so it passes no release batch.
    ///
    /// # Safety
    /// The sink and drop guard must be active. The arena must keep chunks
    /// mapped until the caller has removed all dropped tracking entries.
    #[inline]
    unsafe fn drain_cascade(
        cascade: &CascadeSink,
        arena: &mut Arena,
        mut batch: Option<&mut ReleaseBatch>,
        stats: &mut PreSweepStats,
    ) -> (usize, bool) {
        let base = cascade.base;
        debug_assert!(cascade.cap >= CascadeSink::MIN_CAPACITY);
        // SAFETY: `cascade.cap >= MIN_CAPACITY (4096)`, so `end - 512` and `base + cap / 2` are in bounds.
        let compact_limit = unsafe { cascade.end.sub(512) };
        let half = unsafe { base.add(cascade.cap / 2) };
        let mark_bit = cascade.mark_bit;

        let mut head = base;
        let mut cur = cascade.cur.get();
        let mut count = 0usize;
        let mut boxed = 0usize;
        let mut freed = 0usize;

        while head < cur {
            // Prefetch upcoming cascade entries (cache line 0 for header/vtable/shape and
            // cache line 1 for inline property slots) to hide L2/L3 miss latency when draining
            // dead object trees.
            let ahead = unsafe { head.add(4) };
            if ahead < cur {
                // SAFETY: `ahead < cur` is an initialized pointer in the cascade ring.
                let p = unsafe { (*ahead).as_ptr().cast::<u8>() };
                prefetch_read(p);
                #[cfg(not(target_vendor = "apple"))]
                prefetch_read(p.wrapping_add(64));
            }
            // SAFETY: `head < cur <= end` is initialized.
            let node = unsafe { *head };
            head = unsafe { head.add(1) };
            // SAFETY: Every queue entry holds one reference until this point.
            let header = unsafe { GcHeader::from_erased(&node) };
            let (is_zero, nrc) = header.dec_ref_count_with_non_root_count();
            if !is_zero || nrc == mark_bit {
                continue;
            }

            // SAFETY: Only unmarked, non-resurrecting boxes with no live
            // references reach this point. Dropping one can queue more edges.
            let vtable = unsafe { node.as_ref() }.vtable;
            debug_assert!(!vtable.can_resurrect());
            debug_assert!(header.dropped_boxed().is_none());
            let storage = unsafe { (vtable.finalize_and_drop_fn())(node, cascade) };
            freed += vtable.size();
            header.set_dropped(storage == DropStorage::Boxed);
            match storage {
                DropStorage::Release => {
                    if let Some(batch) = batch.as_deref_mut() {
                        // SAFETY: This arena slot has just been dropped.
                        unsafe {
                            if !batch.try_release_fast(node) {
                                batch.release_miss(arena, node);
                            }
                        }
                    }
                }
                DropStorage::Leased => arena.defer_box_release(),
                DropStorage::Boxed => boxed += 1,
            }
            count += 1;

            cur = cascade.cur.get();
            if cur >= compact_limit && head >= half {
                // SAFETY: `base <= half <= head <= cur <= end`; shift active tail back to `base`.
                let remaining = unsafe { cur.offset_from(head).cast_unsigned() };
                unsafe {
                    std::ptr::copy(head, base, remaining);
                }
                head = base;
                cur = unsafe { base.add(remaining) };
                cascade.cur.set(cur);
            }
        }

        cascade.cur.set(base);
        if count != 0 {
            stats.total_cascades += count;
            stats.unreclaimed_boxed += boxed;
        }
        (freed, count != 0)
    }

    /// Outline the drain so dropping leaf boxes needs fewer registers.
    #[inline(never)]
    unsafe fn pre_sweep_drain_cascade(
        ctx: &mut PreSweepCtx<'_>,
        root_freed: usize,
    ) -> (usize, bool) {
        // SAFETY: Pre-sweep holds the drop guard and defers chunk release.
        let (freed, cascaded) = unsafe {
            Self::drain_cascade(ctx.cascade, ctx.arena, Some(&mut ctx.batch), &mut ctx.stats)
        };
        (root_freed + freed, cascaded)
    }

    /// Drops and releases one unmarked zero-RC non-resurrecting box in Phase 0.5, then drains
    /// the resulting FIFO deferred-decrement cascade queue until empty while objects stay hot in cache.
    ///
    /// Returns `(freed_bytes, had_cascades)` in registers so leaf zero-RC roots skip all `stats`
    /// memory updates and cascade loop overhead, while keeping the backward pre-sweep loops
    /// spill-free.
    #[inline(never)]
    unsafe fn pre_sweep_drop_and_drain(
        root: GcErasedPointer,
        ctx: &mut PreSweepCtx<'_>,
    ) -> (usize, bool) {
        let (finalize_and_drop_fn, size) = {
            // SAFETY: `root` is an unmarked, non-resurrecting, zero-RC box not yet dropped.
            let vtable = unsafe { root.as_ref() }.vtable;
            debug_assert!(!vtable.can_resurrect());
            (vtable.finalize_and_drop_fn(), vtable.size())
        };
        // SAFETY: `root` has zero live handles anywhere; dropping its value queues deferred
        // decrements on children that still have `ref_count >= 1` and are still allocated.
        let storage = unsafe { finalize_and_drop_fn(root, ctx.cascade) };
        if storage == DropStorage::Release {
            // SAFETY: `root`'s value was dropped and its slot belongs to `ctx.arena`.
            if !unsafe { ctx.batch.try_release_fast(root) } {
                // SAFETY: Same contract; only loads `ctx.arena` on the cold slot-miss path.
                unsafe { ctx.batch.release_miss(ctx.arena, root) };
            }
        } else {
            // SAFETY: Non-arena dead boxes have not had their vtable overwritten by free links.
            let vtable = unsafe { root.as_ref() }.vtable;
            // SAFETY: `root`'s value was dropped and `storage` matches its backing kind.
            unsafe { Self::release_non_arena_dead(root, vtable, storage, ctx.arena) };
        }

        if ctx.cascade.is_empty() {
            return (size, false);
        }

        // SAFETY: Tail-call drains cascade and returns `(size + cascaded_freed, had_cascades)`.
        unsafe { Self::pre_sweep_drain_cascade(ctx, size) }
    }

    /// Single-pass backward Phase 0.5 partition + zero-RC cascade pre-sweep for young boxes
    /// (`gc.strongs`).
    ///
    /// Already-marked boxes are pushed to `marked_out` (caller reverses the promoted tail to
    /// preserve allocation order), already-cascaded arena boxes are skipped in O(1), unmarked
    /// zero-RC non-resurrecting boxes are dropped and released immediately with cascade, and
    /// remaining unmarked boxes are compacted to `strongs[0..kept]`.
    /// Returns `saw_resurrecting_marked`.
    #[inline(never)]
    unsafe fn pre_sweep_young_backward(
        strongs: &mut Vec<GcErasedPointer>,
        marked_out: &mut Vec<GcErasedPointer>,
        mark_bit: u32,
        has_resurrecting_young: bool,
        ctx: &mut PreSweepCtx<'_>,
    ) -> bool {
        let len = strongs.len();
        if len == 0 {
            return false;
        }
        let ptr = strongs.as_mut_ptr();
        let mut check_resurrecting = has_resurrecting_young;
        let mut write = len;
        let mut local_reclaimed = 0usize;
        let mut local_freed = 0usize;

        macro_rules! step {
            ($i:expr) => {{
                // SAFETY: `$i < len`, and every element in `strongs[0..=$i]` is mapped.
                let node = unsafe { *ptr.add($i) };
                let header = unsafe { GcHeader::from_erased(&node) };
                match header.pre_sweep_state(mark_bit) {
                    PreSweepState::Marked => {
                        if check_resurrecting && header.can_resurrect() {
                            check_resurrecting = false;
                        }
                        header.promote_to_old_barrier();
                        marked_out.push(node);
                    }
                    PreSweepState::AlreadyDropped => {
                        local_reclaimed += 1;
                    }
                    PreSweepState::AlreadyDroppedBoxed => {
                        // SAFETY: `node` was finalized and dropped by an earlier cascade.
                        unsafe { Self::dealloc_already_dropped_boxed(node) };
                        local_reclaimed += 1;
                        ctx.stats.unreclaimed_boxed -= 1;
                    }
                    PreSweepState::UnmarkedZeroRc => {
                        // SAFETY: Forwarded to caller's contract.
                        let (freed, cascaded) = unsafe { Self::pre_sweep_drop_and_drain(node, ctx) };
                        local_freed += freed;
                        if cascaded {
                            while write < len {
                                // SAFETY: `write < len`, and `defer_chunk_free` keeps headers readable.
                                let tip = unsafe { *ptr.add(write) };
                                let Some(is_boxed) = unsafe { GcHeader::from_erased(&tip) }.dropped_boxed()
                                else {
                                    break;
                                };
                                if is_boxed {
                                    // SAFETY: `tip` was finalized and dropped by `pre_sweep_drop_and_drain`.
                                    unsafe { Self::dealloc_already_dropped_boxed(tip) };
                                    ctx.stats.unreclaimed_boxed -= 1;
                                }
                                write += 1;
                                local_reclaimed += 1;
                            }
                        }
                    }
                    PreSweepState::UnmarkedKeep => {
                        write -= 1;
                        if write != $i {
                            // SAFETY: `$i < write < len`.
                            unsafe { ptr.add(write).write(node) };
                        }
                    }
                }
            }};
        }

        let mut i = len;
        while i > Self::PREFETCH_DIST {
            i -= 1;
            // SAFETY: `i >= PREFETCH_DIST`, and every element in `ptr[0..=i]` is mapped.
            let ahead = unsafe { *ptr.add(i - Self::PREFETCH_DIST) };
            prefetch_read(ahead.as_ptr());
            step!(i);
        }
        while i > 0 {
            i -= 1;
            step!(i);
        }

        let kept = len - write;
        if write > 0 {
            if kept > 0 {
                // SAFETY: `write..len` holds `kept` valid surviving unmarked young pointers.
                unsafe { std::ptr::copy(ptr.add(write), ptr, kept) };
            }
            // SAFETY: `0..kept` holds valid surviving unmarked young pointers.
            unsafe { strongs.set_len(kept) };
        }

        ctx.stats.freed_bytes += local_freed;
        ctx.stats.reclaimed_cascades += local_reclaimed;
        has_resurrecting_young && !check_resurrecting
    }

    /// Single-pass backward zero-RC cascade pre-sweep over `old_strongs[..scan_len]` after Phase 0
    /// when `old_strongs` was not partitioned.
    ///
    /// Skips already-cascaded arena boxes, drops unmarked zero-RC non-resurrecting boxes with
    /// immediate cascade, compacts surviving old boxes to `old_strongs[0..kept]`, and shifts any
    /// already-promoted young boxes in `old_strongs[scan_len..]` down behind them.
    #[inline(never)]
    unsafe fn pre_sweep_unmarked_old_backward(
        old_strongs: &mut Vec<GcErasedPointer>,
        scan_len: usize,
        mark_bit: u32,
        ctx: &mut PreSweepCtx<'_>,
    ) {
        if scan_len == 0 {
            return;
        }
        let total_len = old_strongs.len();
        let promoted = total_len - scan_len;
        let ptr = old_strongs.as_mut_ptr();
        let mut write = scan_len;
        let mut local_reclaimed = 0usize;
        let mut local_freed = 0usize;

        macro_rules! step {
            ($i:expr) => {{
                // SAFETY: `$i < scan_len`, and every element in `old_strongs[0..=$i]` is mapped.
                let node = unsafe { *ptr.add($i) };
                let header = unsafe { GcHeader::from_erased(&node) };
                match header.pre_sweep_state(mark_bit) {
                    PreSweepState::Marked | PreSweepState::UnmarkedKeep => {
                        write -= 1;
                        if write != $i {
                            // SAFETY: `$i < write < scan_len`.
                            unsafe { ptr.add(write).write(node) };
                        }
                    }
                    PreSweepState::AlreadyDropped => {
                        local_reclaimed += 1;
                    }
                    PreSweepState::AlreadyDroppedBoxed => {
                        // SAFETY: `node` was finalized and dropped by an earlier cascade.
                        unsafe { Self::dealloc_already_dropped_boxed(node) };
                        local_reclaimed += 1;
                        ctx.stats.unreclaimed_boxed -= 1;
                    }
                    PreSweepState::UnmarkedZeroRc => {
                        // SAFETY: Forwarded to caller's contract.
                        let (freed, cascaded) = unsafe { Self::pre_sweep_drop_and_drain(node, ctx) };
                        local_freed += freed;
                        if cascaded {
                            while write < scan_len {
                                // SAFETY: `write < scan_len`, and `defer_chunk_free` keeps headers readable.
                                let tip = unsafe { *ptr.add(write) };
                                let Some(is_boxed) = unsafe { GcHeader::from_erased(&tip) }.dropped_boxed()
                                else {
                                    break;
                                };
                                if is_boxed {
                                    // SAFETY: `tip` was finalized and dropped by `pre_sweep_drop_and_drain`.
                                    unsafe { Self::dealloc_already_dropped_boxed(tip) };
                                    ctx.stats.unreclaimed_boxed -= 1;
                                }
                                write += 1;
                                local_reclaimed += 1;
                            }
                        }
                    }
                }
            }};
        }

        let mut i = scan_len;
        while i > Self::PREFETCH_DIST {
            i -= 1;
            // SAFETY: `i >= PREFETCH_DIST`, and every element in `ptr[0..=i]` is mapped.
            let ahead = unsafe { *ptr.add(i - Self::PREFETCH_DIST) };
            prefetch_read(ahead.as_ptr());
            step!(i);
        }
        while i > 0 {
            i -= 1;
            step!(i);
        }

        let kept = scan_len - write;
        if write > 0 {
            if kept > 0 {
                // SAFETY: `write..scan_len` holds `kept` valid surviving old pointers.
                unsafe { std::ptr::copy(ptr.add(write), ptr, kept) };
            }
            if promoted > 0 {
                // SAFETY: `scan_len..total_len` holds `promoted` valid promoted young pointers.
                unsafe { std::ptr::copy(ptr.add(scan_len), ptr.add(kept), promoted) };
            }
            // SAFETY: `0..kept + promoted` holds valid surviving old + promoted young pointers.
            unsafe { old_strongs.set_len(kept + promoted) };
        }

        ctx.stats.freed_bytes += local_freed;
        ctx.stats.reclaimed_cascades += local_reclaimed;
    }

    /// Single-pass backward partition + zero-RC cascade pre-sweep over `old_strongs[..scan_len]`
    /// after Phase 0.
    ///
    /// Phase-0 marked old boxes are compacted in-place preserving allocation order (with any
    /// already-promoted young boxes in `old_strongs[scan_len..]` shifted behind them),
    /// already-cascaded arena boxes are skipped in O(1), unmarked zero-RC non-resurrecting
    /// boxes are dropped and released immediately with cascade, and remaining unmarked old boxes
    /// are moved into `unmarked_old`.
    /// Returns `saw_resurrecting_marked`.
    #[inline(never)]
    unsafe fn partition_and_pre_sweep_old_backward(
        old_strongs: &mut Vec<GcErasedPointer>,
        scan_len: usize,
        unmarked_old: &mut Vec<GcErasedPointer>,
        mark_bit: u32,
        has_resurrecting_old: bool,
        ctx: &mut PreSweepCtx<'_>,
    ) -> bool {
        if scan_len == 0 {
            return false;
        }
        let total_len = old_strongs.len();
        let promoted = total_len - scan_len;
        let ptr = old_strongs.as_mut_ptr();
        let mut live_write = scan_len;
        let mut check_resurrecting = has_resurrecting_old;
        let mut local_reclaimed = 0usize;
        let mut local_freed = 0usize;

        macro_rules! step {
            ($i:expr) => {{
                // SAFETY: `$i < scan_len`, and every element in `old_strongs[0..=$i]` is mapped.
                let node = unsafe { *ptr.add($i) };
                let header = unsafe { GcHeader::from_erased(&node) };
                match header.pre_sweep_state(mark_bit) {
                    PreSweepState::Marked => {
                        if check_resurrecting && header.can_resurrect() {
                            check_resurrecting = false;
                        }
                        live_write -= 1;
                        if live_write != $i {
                            // SAFETY: `$i < live_write < scan_len`.
                            unsafe { ptr.add(live_write).write(node) };
                        }
                    }
                    PreSweepState::AlreadyDropped => {
                        local_reclaimed += 1;
                    }
                    PreSweepState::AlreadyDroppedBoxed => {
                        // SAFETY: `node` was finalized and dropped by an earlier cascade.
                        unsafe { Self::dealloc_already_dropped_boxed(node) };
                        local_reclaimed += 1;
                        ctx.stats.unreclaimed_boxed -= 1;
                    }
                    PreSweepState::UnmarkedZeroRc => {
                        // SAFETY: Forwarded to caller's contract.
                        let (freed, cascaded) = unsafe { Self::pre_sweep_drop_and_drain(node, ctx) };
                        local_freed += freed;
                        if cascaded {
                            while let Some(&tip) = unmarked_old.last() {
                                // SAFETY: `tip` was kept in `unmarked_old`, and `defer_chunk_free` keeps headers readable.
                                let Some(is_boxed) = unsafe { GcHeader::from_erased(&tip) }.dropped_boxed()
                                else {
                                    break;
                                };
                                unmarked_old.pop();
                                if is_boxed {
                                    // SAFETY: `tip` was finalized and dropped by `pre_sweep_drop_and_drain`.
                                    unsafe { Self::dealloc_already_dropped_boxed(tip) };
                                    ctx.stats.unreclaimed_boxed -= 1;
                                }
                                local_reclaimed += 1;
                            }
                        }
                    }
                    PreSweepState::UnmarkedKeep => {
                        unmarked_old.push(node);
                    }
                }
            }};
        }

        let mut i = scan_len;
        while i > Self::PREFETCH_DIST {
            i -= 1;
            // SAFETY: `i >= PREFETCH_DIST`, and every element in `ptr[0..=i]` is mapped.
            let ahead = unsafe { *ptr.add(i - Self::PREFETCH_DIST) };
            prefetch_read(ahead.as_ptr());
            step!(i);
        }
        while i > 0 {
            i -= 1;
            step!(i);
        }

        let live_kept = scan_len - live_write;
        if live_write > 0 {
            if live_kept > 0 {
                // SAFETY: `live_write..scan_len` holds `live_kept` valid Phase-0 marked old pointers.
                unsafe { std::ptr::copy(ptr.add(live_write), ptr, live_kept) };
            }
            if promoted > 0 {
                // SAFETY: `scan_len..total_len` holds `promoted` valid promoted young pointers.
                unsafe { std::ptr::copy(ptr.add(scan_len), ptr.add(live_kept), promoted) };
            }
            // SAFETY: `0..live_kept + promoted` holds valid marked old + promoted young pointers.
            unsafe { old_strongs.set_len(live_kept + promoted) };
        }

        ctx.stats.freed_bytes += local_freed;
        ctx.stats.reclaimed_cascades += local_reclaimed;
        has_resurrecting_old && !check_resurrecting
    }

    /// Removes any boxes from `nodes` that were finalized and dropped by a later Phase 0.5
    /// zero-RC cascade, freeing any deferred heap-boxed allocations and preserving relative order
    /// of survivors. Stops scanning headers as soon as `remaining` reaches `0`.
    #[inline(never)]
    unsafe fn compact_dropped(
        nodes: &mut Vec<GcErasedPointer>,
        remaining: &mut usize,
        remaining_boxed: &mut usize,
    ) {
        let len = nodes.len();
        let mut rem = *remaining;
        if len == 0 || rem == 0 {
            return;
        }
        let mut rem_boxed = *remaining_boxed;
        let ptr = nodes.as_mut_ptr();
        let prefetch_limit = len.saturating_sub(Self::PREFETCH_DIST);
        let mut write = 0usize;
        let mut read = 0usize;

        macro_rules! step {
            () => {{
                // SAFETY: `read < len`, and every element in `ptr[read..len]` is mapped.
                let node = unsafe { *ptr.add(read) };
                if let Some(is_boxed) = unsafe { GcHeader::from_erased(&node) }.dropped_boxed() {
                    if is_boxed {
                        // SAFETY: `node` was finalized and dropped by `pre_sweep_drain_cascade`.
                        unsafe { Self::dealloc_already_dropped_boxed(node) };
                        rem_boxed -= 1;
                    }
                    rem -= 1;
                    if rem == 0 {
                        let tail = len - (read + 1);
                        if tail > 0 && write != read + 1 {
                            // SAFETY: `write <= read`, so `write + tail < len`.
                            unsafe { std::ptr::copy(ptr.add(read + 1), ptr.add(write), tail) };
                        }
                        write += tail;
                        break;
                    }
                } else {
                    if write != read {
                        // SAFETY: `write < read < len`.
                        unsafe { ptr.add(write).write(node) };
                    }
                    write += 1;
                }
                read += 1;
            }};
        }

        while read < prefetch_limit {
            // SAFETY: `read + PREFETCH_DIST < len`, and every element in `ptr[read..len]` is mapped.
            let ahead = unsafe { *ptr.add(read + Self::PREFETCH_DIST) };
            prefetch_read(ahead.as_ptr());
            step!();
        }
        if rem != 0 {
            while read < len {
                step!();
            }
        }

        *remaining = rem;
        *remaining_boxed = rem_boxed;
        if write != len {
            // SAFETY: `0..write` holds valid surviving pointers.
            unsafe { nodes.set_len(write) };
        }
    }

    /// Fuses `compact_dropped` into `trace_non_roots` for `nodes`, removing boxes finalized by a
    /// Phase 0.5 cascade while tracing surviving unmarked boxes in a single pass.
    ///
    /// When `CHECK_MARK` is `false` (`gc.strongs` or `unmarked_old`), every live box is unmarked.
    /// When `CHECK_MARK` is `true` (`gc.old_strongs` unpartitioned), marked boxes are skipped.
    #[inline(never)]
    unsafe fn compact_and_trace_non_roots<const CHECK_MARK: bool>(
        nodes: &mut Vec<GcErasedPointer>,
        mark_bit: u32,
        remaining: &mut usize,
        remaining_boxed: &mut usize,
    ) {
        const PREFETCH_DIST: usize = 32;
        let len = nodes.len();
        if len == 0 {
            return;
        }
        let mut rem = *remaining;
        let mut rem_boxed = *remaining_boxed;
        let ptr = nodes.as_mut_ptr();
        let prefetch_limit = len.saturating_sub(PREFETCH_DIST);
        let mut write = 0usize;
        let mut read = 0usize;

        while read < len {
            if read < prefetch_limit {
                // SAFETY: `read + PREFETCH_DIST < len`.
                let p = unsafe { (*ptr.add(read + PREFETCH_DIST)).as_ptr().cast::<u8>() };
                prefetch_read(p);
                #[cfg(not(target_vendor = "apple"))]
                prefetch_read(p.wrapping_add(64));
            }
            // SAFETY: `read < len`, and `defer_chunk_free` keeps dropped headers mapped.
            let node = unsafe { *ptr.add(read) };
            if rem > 0
                && let Some(is_boxed) = unsafe { GcHeader::from_erased(&node) }.dropped_boxed()
            {
                if is_boxed {
                    // SAFETY: `node` was finalized and dropped by `pre_sweep_drain_cascade`.
                    unsafe { Self::dealloc_already_dropped_boxed(node) };
                    rem_boxed -= 1;
                }
                rem -= 1;
                read += 1;
                if rem == 0 {
                    let tail = len - read;
                    if tail > 0 && write != read {
                        // SAFETY: `write < read`, so `write + tail < len`.
                        unsafe { std::ptr::copy(ptr.add(read), ptr.add(write), tail) };
                    }
                    let new_len = write + tail;
                    // SAFETY: `0..new_len` holds surviving pointers.
                    unsafe { nodes.set_len(new_len) };
                    Self::trace_non_roots_slice::<CHECK_MARK>(&nodes[write..new_len], mark_bit);
                    *remaining = 0;
                    *remaining_boxed = rem_boxed;
                    return;
                }
                continue;
            }
            if write != read {
                // SAFETY: `write < read < len`.
                unsafe { ptr.add(write).write(node) };
            }
            write += 1;
            read += 1;
            // SAFETY: `node` is a valid live box.
            let node_ref = unsafe { node.as_ref() };
            if (!CHECK_MARK || !node_ref.is_marked_with(mark_bit))
                && !node_ref.header.has_no_counted_edges()
            {
                debug_assert!(!node_ref.header.is_marked_any());
                let trace_non_roots_fn = node_ref.trace_non_roots_fn();
                unsafe { trace_non_roots_fn(node) };
            }
        }

        *remaining = rem;
        *remaining_boxed = rem_boxed;
        if write != len {
            // SAFETY: `0..write` holds valid surviving pointers.
            unsafe { nodes.set_len(write) };
        }
    }

    fn trace_non_roots_slice<const CHECK_MARK: bool>(nodes: &[GcErasedPointer], mark_bit: u32) {
        const PREFETCH_DIST: usize = 32;
        for (i, &node) in nodes.iter().enumerate() {
            if i + PREFETCH_DIST < nodes.len() {
                let p = nodes[i + PREFETCH_DIST].as_ptr().cast::<u8>();
                prefetch_read(p);
                #[cfg(not(target_vendor = "apple"))]
                prefetch_read(p.wrapping_add(64));
            }
            // SAFETY: node must be valid as this phase cannot drop any node.
            let node_ref = unsafe { node.as_ref() };
            if (!CHECK_MARK || !node_ref.is_marked_with(mark_bit))
                && !node_ref.header.has_no_counted_edges()
            {
                debug_assert!(!node_ref.header.is_marked_any());
                let trace_non_roots_fn = node_ref.trace_non_roots_fn();
                // SAFETY: The function pointer is appropriate for this node type because we extract it from its VTable.
                unsafe {
                    trace_non_roots_fn(node);
                }
            }
        }
    }

    fn trace_non_roots(
        gc: &BoaGc,
        old: &[GcErasedPointer],
        ephemerons: Ephemerons<'_>,
        mark_bit: u32,
    ) {
        // Count all the handles located in the unmarked portion of the GC heap (`old`,
        // `gc.strongs`, and `gc.extra_counted`). Pure-tracing boxes in `uncounted_young` /
        // `uncounted_old` still carrying `NO_COUNTED_EDGES_BIT` have zero counted outgoing edges
        // and are skipped completely.
        Self::trace_non_roots_slice::<true>(old, mark_bit);
        Self::trace_non_roots_slice::<false>(gc.strongs.as_slice(), mark_bit);
        Self::trace_non_roots_slice::<true>(&gc.extra_counted, mark_bit);

        // The values of the ephemerons that this collection skips count as references from
        // outside the heap (I7).
        for eph in ephemerons.iter() {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let eph_ref = unsafe { eph.as_ref() };
            eph_ref.trace_non_roots();
        }
    }

    /// Walk the heap and mark any nodes deemed reachable, collecting unreachable resurrecting
    /// strong boxes into `resurrecting_dead` and unreachable/key-dead ephemerons into
    /// `pending_ephemerons`. Returns `true` if any counted box in `old` or `strongs` may be
    /// unreachable.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn mark_heap(
        tracer: &mut Tracer,
        old: &[GcErasedPointer],
        strongs: &[GcErasedPointer],
        rc_candidates: &[GcErasedPointer],
        ephemerons: Ephemerons<'_>,
        may_have_resurrecting: bool,
        resurrecting_dead: &mut Vec<GcErasedPointer>,
        pending_ephemerons: &mut Vec<EphemeronPointer>,
    ) -> bool {
        let mark_bit = tracer.mark_bit();
        let mut any_unmarked_counted = false;
        let mut marked_after_resurrecting_dead = false;

        if may_have_resurrecting {
            for slice in [old, strongs] {
                let len = slice.len();
                let prefetch_limit = len.saturating_sub(Self::PREFETCH_DIST);
                macro_rules! visit_resurrecting {
                    ($node:expr) => {{
                        let node = $node;
                        // SAFETY: node must be valid as this phase cannot drop any node.
                        let node_ref = unsafe { node.as_ref() };
                        if node_ref.is_marked_with(mark_bit) {
                            continue;
                        }
                        if node_ref.is_rooted() {
                            // SAFETY: `node` is a valid unmarked GC box belonging to the current heap.
                            let marked_descendants = unsafe { tracer.trace_single_root(node) };
                            if marked_descendants && !resurrecting_dead.is_empty() {
                                marked_after_resurrecting_dead = true;
                            }
                        } else {
                            any_unmarked_counted = true;
                            if node_ref.header.can_resurrect() {
                                resurrecting_dead.push(node);
                            }
                        }
                    }};
                }
                for i in 0..prefetch_limit {
                    prefetch_read(slice[i + Self::PREFETCH_DIST].as_ptr());
                    visit_resurrecting!(slice[i]);
                }
                for &node in &slice[prefetch_limit..] {
                    visit_resurrecting!(node);
                }
            }
        } else {
            for slice in [old, strongs] {
                let len = slice.len();
                let prefetch_limit = len.saturating_sub(Self::PREFETCH_DIST);
                macro_rules! visit_plain {
                    ($node:expr) => {{
                        let node = $node;
                        // SAFETY: node must be valid as this phase cannot drop any node.
                        let node_ref = unsafe { node.as_ref() };
                        if node_ref.is_marked_with(mark_bit) {
                            continue;
                        }
                        if node_ref.is_rooted() {
                            // SAFETY: `node` is a valid unmarked GC box belonging to the current heap.
                            unsafe { tracer.trace_single_root(node) };
                        } else {
                            any_unmarked_counted = true;
                            debug_assert!(!node_ref.vtable.can_resurrect());
                        }
                    }};
                }
                for i in 0..prefetch_limit {
                    prefetch_read(slice[i + Self::PREFETCH_DIST].as_ptr());
                    visit_plain!(slice[i]);
                }
                for &node in &slice[prefetch_limit..] {
                    visit_plain!(node);
                }
            }
        }

        // Check externally rooted pure-tracing boxes (`rc_candidates`, all non-resurrecting).
        if !rc_candidates.is_empty() {
            let len = rc_candidates.len();
            let prefetch_limit = len.saturating_sub(Self::PREFETCH_DIST);
            macro_rules! visit_candidate {
                ($node:expr) => {{
                    let node = $node;
                    // SAFETY: Every box in `rc_candidates` is valid until Phase 3 sweep.
                    let node_ref = unsafe { node.as_ref() };
                    debug_assert!(node_ref.header.in_uncounted_list());
                    debug_assert!(!node_ref.vtable.can_resurrect());
                    if !node_ref.is_marked_with(mark_bit) && node_ref.is_rooted() {
                        // SAFETY: `node` is a valid unmarked GC box belonging to the current heap.
                        let marked_descendants = unsafe { tracer.trace_single_root(node) };
                        if marked_descendants && !resurrecting_dead.is_empty() {
                            marked_after_resurrecting_dead = true;
                        }
                    }
                }};
            }
            for i in 0..prefetch_limit {
                prefetch_read(rc_candidates[i + Self::PREFETCH_DIST].as_ptr());
                visit_candidate!(rc_candidates[i]);
            }
            for &node in &rc_candidates[prefetch_limit..] {
                visit_candidate!(node);
            }
        }

        // 0.1. Early return if there are no ephemerons in the GC
        if ephemerons.is_empty() {
            if !any_unmarked_counted {
                resurrecting_dead.clear();
            } else if marked_after_resurrecting_dead {
                resurrecting_dead.retain(|node| {
                    // SAFETY: node must be valid as this phase cannot drop any node.
                    unsafe { !node.as_ref().is_marked_with(mark_bit) }
                });
            }
            return any_unmarked_counted;
        }

        // === Weak mark phase ===
        //
        //
        // 1. Get the naive list of ephemerons that are supposedly dead or their key is dead and
        // trace all the ephemerons that have roots and their keys are live. Also remove from
        // this list the ephemerons that are marked but their value is dead.
        //
        // The ephemeron of the weak pointer in each weak map box is marked here too: the box
        // belongs to the collector, so no handle in the heap counts toward that ephemeron, and it
        // is always rooted. An old one keeps its mark (I1).
        for eph in ephemerons.iter() {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let eph_ref = unsafe { eph.as_ref() };
            let header = eph_ref.header();
            if !header.is_marked_with(mark_bit) && header.is_rooted() {
                header.mark_and_reset_with(mark_bit);
            }
            // SAFETY: the garbage collector ensures `eph_ref` always points to valid data.
            if unsafe { !eph_ref.trace(tracer) } {
                pending_ephemerons.push(*eph);
            }

            if !tracer.is_empty() {
                if !resurrecting_dead.is_empty() {
                    marked_after_resurrecting_dead = true;
                }
                // SAFETY: all nodes must be valid as this phase cannot drop any node.
                unsafe {
                    tracer.trace_until_empty();
                }
            }
        }

        // 2. Iterate through all pending ephemerons, removing the ones which have been successfully
        // traced. If there are no changes in the pending ephemerons list, it means that there are no
        // more reachable ephemerons from the remaining ephemeron values.
        let mut previous_len = pending_ephemerons.len();
        loop {
            pending_ephemerons.retain_mut(|eph| {
                // SAFETY: node must be valid as this phase cannot drop any node.
                let eph_ref = unsafe { eph.as_ref() };

                // SAFETY: the garbage collector ensures `eph_ref` always points to valid data.
                let is_key_marked = unsafe { !eph_ref.trace(tracer) };

                if !tracer.is_empty() {
                    if !resurrecting_dead.is_empty() {
                        marked_after_resurrecting_dead = true;
                    }
                    // SAFETY: all nodes must be valid as this phase cannot drop any node.
                    unsafe {
                        tracer.trace_until_empty();
                    }
                }

                is_key_marked
            });

            if previous_len == pending_ephemerons.len() {
                break;
            }

            previous_len = pending_ephemerons.len();
        }

        // 3. The remaining list should contain the ephemerons that are either unreachable or its key
        // is dead. Cleanup resurrecting dead boxes only if marking occurred after they were recorded.
        if !any_unmarked_counted {
            resurrecting_dead.clear();
        } else if marked_after_resurrecting_dead {
            resurrecting_dead.retain(|node| {
                // SAFETY: node must be valid as this phase cannot drop any node.
                unsafe { !node.as_ref().is_marked_with(mark_bit) }
            });
        }
        any_unmarked_counted
    }

    /// Re-mark any previously unreachable nodes that were resurrected by `Finalize::finalize`.
    ///
    /// Live ephemerons were already traced in `mark_heap`, and every ephemeron in `weak_dead`
    /// already had its key/value cleared by `finalize_and_clear`, so only root checks on `old`,
    /// `strongs`, `rc_candidates`, and `weak_dead` (plus active root areas) can mark additional
    /// nodes.
    #[allow(clippy::too_many_arguments)]
    fn mark_heap_after_finalize(
        tracer: &mut Tracer,
        old: &[GcErasedPointer],
        strongs: &[GcErasedPointer],
        rc_candidates: &[GcErasedPointer],
        extra_counted: &[GcErasedPointer],
        weak_dead: &[EphemeronPointer],
        remembered: &[GcErasedPointer],
    ) {
        let mark_bit = tracer.mark_bit();

        // Boxes in `resurrecting_dead` (every unmarked box with `can_resurrect() == true`) have
        // already run `run_finalizer`, decrementing `ref_count` on their `Gc`/`Ephemeron` fields,
        // and every ephemeron in `weak_dead` has already been cleared. Recompute `non_root_count`
        // from only the remaining unfinalized unmarked boxes (`!can_resurrect()`) so `is_rooted()`
        // accurately sees any object resurrected by a finalizer.
        for slice in [old, strongs, rc_candidates, extra_counted] {
            for &node in slice {
                // SAFETY: node must be valid as this phase cannot drop any node.
                let node_ref = unsafe { node.as_ref() };
                if !node_ref.is_marked_with(mark_bit) {
                    node_ref.header.reset_mark_and_non_root_count();
                }
            }
        }
        for &eph in weak_dead {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let header = unsafe { eph.as_ref() }.header();
            if !header.is_marked_with(mark_bit) {
                header.reset_non_root_count();
            }
        }
        for slice in [old, strongs, extra_counted] {
            for &node in slice {
                // SAFETY: node must be valid as this phase cannot drop any node.
                let node_ref = unsafe { node.as_ref() };
                if !node_ref.is_marked_with(mark_bit)
                    && !node_ref.header.can_resurrect()
                    && !node_ref.header.has_no_counted_edges()
                {
                    let trace_non_roots_fn = node_ref.trace_non_roots_fn();
                    // SAFETY: The function pointer matches `node`'s concrete `GcBox<T>`.
                    unsafe { trace_non_roots_fn(node) };
                }
            }
        }

        roots::enqueue(tracer);
        for &old_node in remembered {
            // SAFETY: Every remembered box is a live old box whose children may include
            // newly resurrected young allocations stored during `Finalize::finalize`.
            let trace_fn = unsafe { old_node.as_ref() }.trace_fn();
            unsafe { trace_fn(old_node, tracer) };
        }
        // SAFETY: the active root areas contain live handles.
        unsafe { tracer.trace_until_empty() };

        for slice in [old, strongs, rc_candidates] {
            for &node in slice {
                // SAFETY: node must be valid as this phase cannot drop any node.
                let node_ref = unsafe { node.as_ref() };
                if !node_ref.is_marked_with(mark_bit) && node_ref.is_rooted() {
                    tracer.enqueue(node);
                    // SAFETY: all nodes must be valid as this phase cannot drop any node.
                    unsafe {
                        tracer.trace_until_empty();
                    }
                }
            }
        }

        for &eph in weak_dead {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let header = unsafe { eph.as_ref() }.header();
            if !header.is_marked_with(mark_bit) && header.is_rooted() {
                header.mark_and_reset_with(mark_bit);
            }
        }
    }

    /// Runs the finalizers of unreachable nodes that may resurrect, and clears the unreachable
    /// ephemerons and ephemerons whose keys died. Records each cleared ephemeron of a weak map
    /// in `cleared`.
    ///
    /// # Safety
    ///
    /// Passing a `resurrecting_dead` or `weak_dead` slice with invalid pointers will result in
    /// Undefined Behaviour.
    unsafe fn finalize(
        resurrecting_dead: &[GcErasedPointer],
        weak_dead: &[EphemeronPointer],
        cleared: &mut Vec<ClearedEntry>,
    ) {
        for &node in resurrecting_dead {
            // SAFETY: The caller must ensure all pointers inside `resurrecting_dead` are valid.
            let run_finalizer_fn = unsafe { node.as_ref() }.vtable.run_finalizer_fn();

            // SAFETY: The function pointer is appropriate for this node type because we extract it from its VTable.
            unsafe {
                run_finalizer_fn(node);
            }
        }
        for &node in weak_dead {
            // SAFETY: The caller must ensure all pointers inside `weak_dead` are valid.
            let node_ref = unsafe { node.as_ref() };
            let map = node_ref.owner();
            if map != 0
                && let Some(key) = node_ref.key_address()
            {
                cleared.push(ClearedEntry {
                    map,
                    ephemeron: address_of(node),
                    key,
                });
            }
            node_ref.finalize_and_clear();
        }
    }

    /// Sweeps all dead non-trivial-drop boxes on a bitmap-class nursery or pure-uncounted page
    /// in per-vtable batches, returning `(leased_bitmap, leased_count)`.
    ///
    /// # Safety
    ///
    /// Every set bit in `dead` must identify an unmarked, non-resurrecting, uncounted-list box
    /// at `first_slot + idx * stride`, while `!finalizer_safe()`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sweep_non_trivial_bitmap(
        first_slot: *mut u8,
        stride: usize,
        dead: [u64; 4],
        ntd_bits: [u64; 4],
        #[cfg(debug_assertions)] mark_bit: u32,
        #[cfg(debug_assertions)] expected_head_size: Option<usize>,
        disabled_cascade: &CascadeSink,
        arena: &mut Arena,
    ) -> ([u64; 4], u32) {
        #[cfg(debug_assertions)]
        for w in 0..4 {
            let mut skipped = dead[w] & !ntd_bits[w];
            while skipped != 0 {
                let b = skipped.trailing_zeros() as usize;
                skipped &= skipped - 1;
                let idx = (w << 6) | b;
                let slot = unsafe { first_slot.add(idx * stride) };
                let node: GcErasedPointer = unsafe { NonNull::new_unchecked(slot) }.cast();
                let node_ref = unsafe { node.as_ref() };
                if let Some(head_size) = expected_head_size {
                    debug_assert_eq!(node_ref.vtable.size(), head_size);
                }
                debug_assert!(!node_ref.is_marked_with(mark_bit));
                debug_assert!(
                    node_ref.header.is_trivial_drop(),
                    "bitmap sweep skipped non-trivial dead box"
                );
            }
            let mut visited = dead[w] & ntd_bits[w];
            while visited != 0 {
                let b = visited.trailing_zeros() as usize;
                visited &= visited - 1;
                let idx = (w << 6) | b;
                let slot = unsafe { first_slot.add(idx * stride) };
                let node: GcErasedPointer = unsafe { NonNull::new_unchecked(slot) }.cast();
                let node_ref = unsafe { node.as_ref() };
                if let Some(head_size) = expected_head_size {
                    debug_assert_eq!(node_ref.vtable.size(), head_size);
                }
                debug_assert!(!node_ref.is_marked_with(mark_bit));
                debug_assert!(
                    !node_ref.header.is_trivial_drop(),
                    "non_trivial_drop_bits marked trivial dead box"
                );
            }
        }

        let mut dead_ntd = [
            dead[0] & ntd_bits[0],
            dead[1] & ntd_bits[1],
            dead[2] & ntd_bits[2],
            dead[3] & ntd_bits[3],
        ];
        let mut leased = [0u64; 4];
        let mut leased_count = 0u32;
        loop {
            let first = if dead_ntd[0] != 0 {
                Some((0usize, dead_ntd[0].trailing_zeros() as usize))
            } else if dead_ntd[1] != 0 {
                Some((1usize, dead_ntd[1].trailing_zeros() as usize))
            } else if dead_ntd[2] != 0 {
                Some((2usize, dead_ntd[2].trailing_zeros() as usize))
            } else if dead_ntd[3] != 0 {
                Some((3usize, dead_ntd[3].trailing_zeros() as usize))
            } else {
                None
            };
            let Some((w, b)) = first else {
                break;
            };
            let idx = (w << 6) | b;
            // SAFETY: `(w, b)` is set in `dead_ntd`, which is a subset of `dead`.
            let slot = unsafe { first_slot.add(idx * stride) };
            let node: GcErasedPointer = unsafe { NonNull::new_unchecked(slot) }.cast();
            let vtable = unsafe { (*node.as_ptr()).vtable };
            let batch_fn = vtable.finalize_and_drop_batch_fn();
            // SAFETY: `batch_fn` drops every matching-vtable slot in `dead_ntd` (including
            // `(w, b)`) while `!finalizer_safe()`, clearing each processed bit.
            unsafe {
                batch_fn(
                    first_slot,
                    stride,
                    &mut dead_ntd,
                    &mut leased,
                    &mut leased_count,
                    std::ptr::from_ref(vtable),
                    disabled_cascade,
                );
            }
        }
        if leased_count != 0 {
            for _ in 0..leased_count {
                arena.defer_box_release();
            }
        }
        (leased, leased_count)
    }

    #[cold]
    #[inline(never)]
    unsafe fn release_non_arena_dead(
        node: GcErasedPointer,
        vtable: &'static VTable,
        storage: DropStorage,
        arena: &mut Arena,
    ) {
        match storage {
            DropStorage::Release => unreachable!(),
            DropStorage::Leased => arena.defer_box_release(),
            DropStorage::Boxed => {
                // SAFETY: `node`'s value was already dropped; free box memory only.
                unsafe { (vtable.dealloc_boxed_fn())(node) };
            }
        }
    }

    /// Unified single-pass sweep phase.
    ///
    /// Partitions live survivors (compacting `old_strongs` in place on full GC and promoting live
    /// young boxes from `strong` to `old_strongs`) while finalizing and dropping every dead value
    /// in one fused indirect call and immediately batch-releasing arena slots while still hot in
    /// L1 cache. Deferred chunk unmapping keeps all `GcHeader`s mapped so subsequent dead drops'
    /// refcount decrements remain sound (offset `0` is disjoint from arena free-list `LINK_OFFSET`
    /// at offset `8`). Rare dead boxed allocations are deferred to `dead_boxed` and freed after
    /// all dead values have dropped.
    ///
    /// Returns whether any surviving box visited by this sweep has `can_resurrect() == true`.
    ///
    /// # Safety
    ///
    /// - All heap vectors must contain valid allocations.
    /// - If `ran_resurrecting_pass`, every unmarked box with `can_resurrect() == true` must
    ///   already have been finalized by [`Self::finalize`].
    /// - If `!has_weak_dead`, every ephemeron in `weak` and `old_weak` must be marked.
    #[inline(never)]
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools
    )]
    unsafe fn fused_sweep(
        has_strong_dead: bool,
        ran_resurrecting_pass: bool,
        has_weak_dead: bool,
        young_only: bool,
        old_partitioned: bool,
        has_resurrecting_young: bool,
        may_have_resurrecting: bool,
        mark_bit: u32,
        unmarked_old: &mut Vec<GcErasedPointer>,
        strong: &mut Vec<GcErasedPointer>,
        old_strongs: &mut Vec<GcErasedPointer>,
        uncounted_young: &mut Vec<GcErasedPointer>,
        uncounted_old: &mut Vec<GcErasedPointer>,
        promoted_uncounted: &mut Vec<(NonNull<arena::Page>, [u64; 4])>,
        weak: &mut Vec<EphemeronPointer>,
        old_weak: Option<&mut Vec<EphemeronPointer>>,
        total_allocated: &mut usize,
        arena: &mut Arena,
        tight_trim: bool,
    ) -> (bool, usize, usize, usize) {
        let _guard = DropGuard::new();

        let mut surviving_resurrecting = false;
        let mut freed_bytes = 0usize;
        let young_promoted;
        let mut uncounted_promoted_vec = 0usize;
        let mut uncounted_promoted_bitmap = 0usize;

        let need_sweep_uncounted = !uncounted_young.is_empty()
            || arena.has_nursery_pages()
            || arena.has_dirty_uncounted_pages()
            || (!young_only && (!uncounted_old.is_empty() || arena.has_uncounted_pages()));

        if has_strong_dead || need_sweep_uncounted {
            let mut batch = ReleaseBatch::new();
            let mut dead_boxed: Vec<GcErasedPointer> = Vec::new();
            let disabled_cascade = CascadeSink::disabled();
            arena.set_defer_chunk_free(true);

            macro_rules! release_dead {
                ($node:expr, $storage:expr) => {
                    if $storage == DropStorage::Release {
                        // SAFETY: `$node`'s value was dropped, `defer_chunk_free` keeps its chunk
                        // mapped, and `LINK_OFFSET` (offset 8) is disjoint from `GcHeader` (0..8).
                        if !unsafe { batch.try_release_fast($node) } {
                            unsafe { batch.release_miss(arena, $node) };
                        }
                    } else if $storage == DropStorage::Boxed {
                        dead_boxed.push($node);
                    } else {
                        arena.defer_box_release();
                    }
                };
            }

            macro_rules! drop_non_resurrecting_dead {
                ($node:expr, $node_ref:expr) => {
                    let vtable = $node_ref.vtable;
                    freed_bytes += vtable.size();
                    if $node_ref.header.is_trivial_drop() {
                        if !unsafe { batch.try_release_fast($node) } {
                            unsafe { batch.release_miss(arena, $node) };
                        }
                    } else {
                        let finalize_and_drop_fn = vtable.finalize_and_drop_fn();
                        // SAFETY: Function pointer matches `$node`'s concrete `GcBox<T>`, and `!finalizer_safe()`.
                        let storage = unsafe { finalize_and_drop_fn($node, &disabled_cascade) };
                        release_dead!($node, storage);
                    }
                };
            }

            macro_rules! for_each_prefetched {
                ($ptr:expr, $len:expr, |$idx:ident, $node:ident| $body:block) => {{
                    let ptr = $ptr;
                    let len = $len;
                    let prefetch_limit = len.saturating_sub(Self::PREFETCH_DIST);
                    for $idx in 0..prefetch_limit {
                        // SAFETY: `$idx + PREFETCH_DIST < len`, and all chunks stay mapped until
                        // `set_defer_chunk_free(false)`.
                        prefetch_read(unsafe { *ptr.add($idx + Self::PREFETCH_DIST) }.as_ptr());
                        // SAFETY: `$idx < len`, and all chunks stay mapped until `set_defer_chunk_free(false)`.
                        let $node = unsafe { *ptr.add($idx) };
                        $body
                    }
                    for $idx in prefetch_limit..len {
                        // SAFETY: `$idx < len`, and all chunks stay mapped until `set_defer_chunk_free(false)`.
                        let $node = unsafe { *ptr.add($idx) };
                        $body
                    }
                }};
            }

            if has_strong_dead {
                let strong_len = strong.len();
                let strong_ptr = strong.as_ptr();
                if ran_resurrecting_pass {
                    if old_partitioned {
                        let old_len = unmarked_old.len();
                        let old_ptr = unmarked_old.as_ptr();
                        for_each_prefetched!(old_ptr, old_len, |_read, node| {
                            let node_ref = unsafe { node.as_ref() };
                            if node_ref.is_marked_with(mark_bit) {
                                debug_assert_eq!(node_ref.header.non_root_count(), 0);
                                if !surviving_resurrecting && node_ref.header.can_resurrect() {
                                    surviving_resurrecting = true;
                                }
                                old_strongs.push(node);
                            } else {
                                let vtable = node_ref.vtable;
                                freed_bytes += vtable.size();
                                if node_ref.header.is_trivial_drop() {
                                    if !unsafe { batch.try_release_fast(node) } {
                                        unsafe { batch.release_miss(arena, node) };
                                    }
                                } else {
                                    let storage = if vtable.can_resurrect() {
                                        let drop_value_fn = vtable.drop_value_fn();
                                        // SAFETY: `node` was already finalized and `!finalizer_safe()`.
                                        unsafe { drop_value_fn(node) }
                                    } else {
                                        let finalize_and_drop_fn = vtable.finalize_and_drop_fn();
                                        // SAFETY: Function pointer matches `node`'s concrete `GcBox<T>`, and `!finalizer_safe()`.
                                        unsafe { finalize_and_drop_fn(node, &disabled_cascade) }
                                    };
                                    release_dead!(node, storage);
                                }
                            }
                        });
                    } else if !young_only {
                        debug_assert_eq!(unmarked_old.as_slice(), []);
                        let old_len = old_strongs.len();
                        let old_ptr = old_strongs.as_mut_ptr();
                        let mut live_write = 0usize;
                        for_each_prefetched!(old_ptr, old_len, |read, node| {
                            let node_ref = unsafe { node.as_ref() };
                            if node_ref.is_marked_with(mark_bit) {
                                debug_assert_eq!(node_ref.header.non_root_count(), 0);
                                if !surviving_resurrecting && node_ref.header.can_resurrect() {
                                    surviving_resurrecting = true;
                                }
                                if live_write != read {
                                    // SAFETY: `live_write < read < old_len`.
                                    unsafe { old_ptr.add(live_write).write(node) };
                                }
                                live_write += 1;
                            } else {
                                let vtable = node_ref.vtable;
                                freed_bytes += vtable.size();
                                if node_ref.header.is_trivial_drop() {
                                    if !unsafe { batch.try_release_fast(node) } {
                                        unsafe { batch.release_miss(arena, node) };
                                    }
                                } else {
                                    let storage = if vtable.can_resurrect() {
                                        let drop_value_fn = vtable.drop_value_fn();
                                        // SAFETY: `node` was already finalized and `!finalizer_safe()`.
                                        unsafe { drop_value_fn(node) }
                                    } else {
                                        let finalize_and_drop_fn = vtable.finalize_and_drop_fn();
                                        // SAFETY: Function pointer matches `node`'s concrete `GcBox<T>`, and `!finalizer_safe()`.
                                        unsafe { finalize_and_drop_fn(node, &disabled_cascade) }
                                    };
                                    release_dead!(node, storage);
                                }
                            }
                        });
                        // SAFETY: `0..live_write` holds valid surviving old pointers.
                        unsafe { old_strongs.set_len(live_write) };
                    }

                    let old_before_young = old_strongs.len();
                    for_each_prefetched!(strong_ptr, strong_len, |_read, node| {
                        let node_ref = unsafe { node.as_ref() };
                        if node_ref.is_marked_with(mark_bit) {
                            debug_assert_eq!(node_ref.header.non_root_count(), 0);
                            if !surviving_resurrecting && node_ref.header.can_resurrect() {
                                surviving_resurrecting = true;
                            }
                            node_ref.header.promote_to_old_barrier();
                            old_strongs.push(node);
                        } else {
                            let vtable = node_ref.vtable;
                            freed_bytes += vtable.size();
                            let storage = if vtable.can_resurrect() {
                                let drop_value_fn = vtable.drop_value_fn();
                                // SAFETY: `node` was already finalized and `!finalizer_safe()`.
                                unsafe { drop_value_fn(node) }
                            } else {
                                let finalize_and_drop_fn = vtable.finalize_and_drop_fn();
                                // SAFETY: Function pointer matches `node`'s concrete `GcBox<T>`, and `!finalizer_safe()`.
                                unsafe { finalize_and_drop_fn(node, &disabled_cascade) }
                            };
                            release_dead!(node, storage);
                        }
                    });
                    young_promoted = old_strongs.len() - old_before_young;
                } else {
                    if old_partitioned {
                        let old_len = unmarked_old.len();
                        let old_ptr = unmarked_old.as_ptr();
                        for_each_prefetched!(old_ptr, old_len, |_read, node| {
                            let node_ref = unsafe { node.as_ref() };
                            if node_ref.is_marked_with(mark_bit) {
                                debug_assert_eq!(node_ref.header.non_root_count(), 0);
                                if !surviving_resurrecting
                                    && may_have_resurrecting
                                    && node_ref.header.can_resurrect()
                                {
                                    surviving_resurrecting = true;
                                }
                                old_strongs.push(node);
                            } else {
                                drop_non_resurrecting_dead!(node, node_ref);
                            }
                        });
                    } else if !young_only {
                        debug_assert_eq!(unmarked_old.as_slice(), []);
                        let old_len = old_strongs.len();
                        let old_ptr = old_strongs.as_mut_ptr();
                        let mut live_write = 0usize;
                        for_each_prefetched!(old_ptr, old_len, |read, node| {
                            let node_ref = unsafe { node.as_ref() };
                            if node_ref.is_marked_with(mark_bit) {
                                debug_assert_eq!(node_ref.header.non_root_count(), 0);
                                if !surviving_resurrecting
                                    && may_have_resurrecting
                                    && node_ref.header.can_resurrect()
                                {
                                    surviving_resurrecting = true;
                                }
                                if live_write != read {
                                    // SAFETY: `live_write < read < old_len`.
                                    unsafe { old_ptr.add(live_write).write(node) };
                                }
                                live_write += 1;
                            } else {
                                drop_non_resurrecting_dead!(node, node_ref);
                            }
                        });
                        // SAFETY: `0..live_write` holds valid surviving old pointers.
                        unsafe { old_strongs.set_len(live_write) };
                    }

                    let old_before_young = old_strongs.len();
                    for_each_prefetched!(strong_ptr, strong_len, |_read, node| {
                        let node_ref = unsafe { node.as_ref() };
                        if node_ref.is_marked_with(mark_bit) {
                            debug_assert_eq!(node_ref.header.non_root_count(), 0);
                            if !surviving_resurrecting
                                && has_resurrecting_young
                                && node_ref.header.can_resurrect()
                            {
                                surviving_resurrecting = true;
                            }
                            node_ref.header.promote_to_old_barrier();
                            old_strongs.push(node);
                        } else {
                            drop_non_resurrecting_dead!(node, node_ref);
                        }
                    });
                    young_promoted = old_strongs.len() - old_before_young;
                }
                unmarked_old.clear();
                strong.clear();
            } else {
                surviving_resurrecting = if young_only {
                    has_resurrecting_young
                } else {
                    may_have_resurrecting
                };
                if old_partitioned {
                    old_strongs.append(unmarked_old);
                }
                for &node in strong.iter() {
                    // SAFETY: Every surviving young box is live and being promoted to `old_strongs`.
                    unsafe { GcHeader::from_erased(&node) }.promote_to_old_barrier();
                }
                young_promoted = strong.len();
                old_strongs.append(strong);
            }

            // Single linear pass over pure-tracing old boxes (`uncounted_old`, full GC only) and
            // pure-tracing young boxes (`uncounted_young`, all GCs). Every box here is
            // non-resurrecting (`NO_PRE_SWEEP_BIT | IN_UNCOUNTED_LIST_BIT`).
            if !young_only && !uncounted_old.is_empty() {
                let u_old_len = uncounted_old.len();
                let u_old_ptr = uncounted_old.as_mut_ptr();
                let mut live_write = 0usize;
                for_each_prefetched!(u_old_ptr, u_old_len, |read, node| {
                    let node_ref = unsafe { node.as_ref() };
                    debug_assert!(node_ref.header.in_uncounted_list());
                    debug_assert!(!node_ref.vtable.can_resurrect());
                    if node_ref.is_marked_with(mark_bit) {
                        debug_assert_eq!(node_ref.header.non_root_count(), 0);
                        if live_write != read {
                            // SAFETY: `live_write < read < u_old_len`.
                            unsafe { u_old_ptr.add(live_write).write(node) };
                        }
                        live_write += 1;
                    } else {
                        drop_non_resurrecting_dead!(node, node_ref);
                    }
                });
                // SAFETY: `0..live_write` holds valid surviving old pointers.
                unsafe { uncounted_old.set_len(live_write) };
            }

            if !uncounted_young.is_empty() {
                let u_old_before = uncounted_old.len();
                let u_young_len = uncounted_young.len();
                let u_young_ptr = uncounted_young.as_ptr();
                for_each_prefetched!(u_young_ptr, u_young_len, |_read, node| {
                    let node_ref = unsafe { node.as_ref() };
                    debug_assert!(node_ref.header.in_uncounted_list());
                    debug_assert!(!node_ref.vtable.can_resurrect());
                    if node_ref.is_marked_with(mark_bit) {
                        debug_assert_eq!(node_ref.header.non_root_count(), 0);
                        node_ref.header.promote_to_old_barrier();
                        uncounted_old.push(node);
                    } else {
                        drop_non_resurrecting_dead!(node, node_ref);
                    }
                });
                uncounted_promoted_vec += uncounted_old.len() - u_old_before;
                uncounted_young.clear();
            }

            // Sweep dedicated pure-uncounted bitmap pages BEFORE adopting newly swept nursery
            // pages so each page is visited at most once per collection.
            if young_only {
                if arena.has_dirty_uncounted_pages() {
                    let dirty = arena.take_dirty_uncounted_pages();
                    for &(page, old_mark) in &dirty {
                        // SAFETY: `page` is a sealed dedicated uncounted page owned by `arena`.
                        let arena::UncountedPageMeta {
                            class,
                            capacity,
                            head_size,
                            released,
                            has_non_trivial_drop,
                            free_bits,
                            mark_bits,
                            non_trivial_drop_bits,
                            first_slot,
                        } = unsafe { Arena::uncounted_page_meta(page) };
                        let stride = class * arena::BOX_ALIGNMENT;
                        let cap_mask = arena::slot_mask(capacity);
                        let mut dead = [0u64; 4];
                        let mut young_surv = [0u64; 4];
                        let mut dead_count = 0u32;
                        let mut young_surv_count = 0u32;
                        for w in 0..4 {
                            dead[w] = cap_mask[w] & !free_bits[w] & !mark_bits[w];
                            young_surv[w] = mark_bits[w] & !old_mark[w];
                            dead_count += dead[w].count_ones();
                            young_surv_count += young_surv[w].count_ones();
                        }

                        #[cfg(debug_assertions)]
                        if young_surv_count > 0 {
                            for (w, mut bits) in young_surv.into_iter().enumerate() {
                                while bits != 0 {
                                    let b = bits.trailing_zeros() as usize;
                                    bits &= bits - 1;
                                    let idx = (w << 6) | b;
                                    // SAFETY: `idx < capacity` holds a newly-marked young box.
                                    let slot = unsafe { first_slot.add(idx * stride) };
                                    let node: GcErasedPointer =
                                        unsafe { NonNull::new_unchecked(slot) }.cast();
                                    let node_ref = unsafe { node.as_ref() };
                                    debug_assert!(node_ref.is_marked_with(mark_bit));
                                    debug_assert_eq!(node_ref.header.non_root_count(), 0);
                                    debug_assert!(node_ref.header.needs_barrier());
                                }
                            }
                        }

                        if dead_count == 0 {
                            if young_surv_count > 0 {
                                uncounted_promoted_bitmap += young_surv_count as usize;
                                promoted_uncounted.push((page, young_surv));
                            }
                            continue;
                        }

                        freed_bytes += (dead_count as usize) * head_size;
                        if has_non_trivial_drop {
                            // SAFETY: Every bit in `dead` is an unmarked dead young box on `page`.
                            let (leased, leased_count) = unsafe {
                                Self::sweep_non_trivial_bitmap(
                                    first_slot,
                                    stride,
                                    dead,
                                    non_trivial_drop_bits,
                                    #[cfg(debug_assertions)]
                                    mark_bit,
                                    #[cfg(debug_assertions)]
                                    None,
                                    &disabled_cascade,
                                    arena,
                                )
                            };
                            if leased_count == 0 {
                                let new_released = released + dead_count;
                                if new_released as usize == capacity {
                                    debug_assert_eq!(young_surv_count, 0);
                                    // SAFETY: Every slot on `page` is free and none has a lease.
                                    unsafe { arena.retire_uncounted_page(page) };
                                } else {
                                    let new_free = [
                                        free_bits[0] | dead[0],
                                        free_bits[1] | dead[1],
                                        free_bits[2] | dead[2],
                                        free_bits[3] | dead[3],
                                    ];
                                    // SAFETY: `new_free` marks exactly `new_released` free slots.
                                    unsafe {
                                        arena.update_uncounted_page_free(
                                            page,
                                            new_free,
                                            new_released,
                                        );
                                    }
                                    if young_surv_count > 0 {
                                        uncounted_promoted_bitmap += young_surv_count as usize;
                                        promoted_uncounted.push((page, young_surv));
                                    }
                                }
                            } else {
                                // Cold fallback: evacuate page to `box_pages` and track live boxes
                                // in `uncounted_old` (push `old_mark` before `young_surv` so any
                                // `retained_young` tail demotion only touches `young_surv`).
                                for (w, mut bits) in old_mark.into_iter().enumerate() {
                                    while bits != 0 {
                                        let b = bits.trailing_zeros() as usize;
                                        bits &= bits - 1;
                                        let idx = (w << 6) | b;
                                        let slot = unsafe { first_slot.add(idx * stride) };
                                        uncounted_old
                                            .push(unsafe { NonNull::new_unchecked(slot) }.cast());
                                    }
                                }
                                for (w, mut bits) in young_surv.into_iter().enumerate() {
                                    while bits != 0 {
                                        let b = bits.trailing_zeros() as usize;
                                        bits &= bits - 1;
                                        let idx = (w << 6) | b;
                                        let slot = unsafe { first_slot.add(idx * stride) };
                                        uncounted_old
                                            .push(unsafe { NonNull::new_unchecked(slot) }.cast());
                                    }
                                }
                                uncounted_promoted_vec += young_surv_count as usize;
                                let new_free = [
                                    free_bits[0] | (dead[0] & !leased[0]),
                                    free_bits[1] | (dead[1] & !leased[1]),
                                    free_bits[2] | (dead[2] & !leased[2]),
                                    free_bits[3] | (dead[3] & !leased[3]),
                                ];
                                let new_released = released + dead_count - leased_count;
                                // SAFETY: `new_free` excludes live and leased slots.
                                unsafe {
                                    arena.evacuate_uncounted_page_to_box(
                                        page,
                                        new_free,
                                        new_released,
                                    );
                                }
                            }
                        } else {
                            let new_released = released + dead_count;
                            if new_released as usize == capacity {
                                debug_assert_eq!(young_surv_count, 0);
                                // SAFETY: Every slot on `page` is free and none has a lease.
                                unsafe { arena.retire_uncounted_page(page) };
                            } else {
                                let new_free = [
                                    free_bits[0] | dead[0],
                                    free_bits[1] | dead[1],
                                    free_bits[2] | dead[2],
                                    free_bits[3] | dead[3],
                                ];
                                // SAFETY: `new_free` marks exactly `new_released` free slots.
                                unsafe {
                                    arena.update_uncounted_page_free(page, new_free, new_released);
                                }
                                if young_surv_count > 0 {
                                    uncounted_promoted_bitmap += young_surv_count as usize;
                                    promoted_uncounted.push((page, young_surv));
                                }
                            }
                        }
                    }
                    arena.restore_dirty_uncounted_pages(dirty);
                }
            } else {
                arena.clear_dirty_uncounted_pages();
                let mut i = arena.uncounted_all_len();
                while i > 0 {
                    i -= 1;
                    if i >= 8 {
                        let pf = arena.uncounted_all_get(i - 8).as_ptr().cast::<u8>();
                        prefetch_read(pf);
                    }
                    let page = arena.uncounted_all_get(i);
                    // SAFETY: `page` is a sealed dedicated uncounted page owned by `arena`.
                    let arena::UncountedPageMeta {
                        class,
                        capacity,
                        head_size,
                        released,
                        has_non_trivial_drop,
                        free_bits,
                        mark_bits,
                        non_trivial_drop_bits,
                        first_slot,
                    } = unsafe { Arena::uncounted_page_meta(page) };
                    let stride = class * arena::BOX_ALIGNMENT;
                    let cap_mask = arena::slot_mask(capacity);
                    let mut dead = [0u64; 4];
                    let mut dead_count = 0u32;
                    for w in 0..4 {
                        dead[w] = cap_mask[w] & !free_bits[w] & !mark_bits[w];
                        dead_count += dead[w].count_ones();
                    }

                    #[cfg(debug_assertions)]
                    for (w, mut bits) in mark_bits.into_iter().enumerate() {
                        while bits != 0 {
                            let b = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let idx = (w << 6) | b;
                            // SAFETY: `idx < capacity` holds a live box on `page`.
                            let slot = unsafe { first_slot.add(idx * stride) };
                            let node: GcErasedPointer =
                                unsafe { NonNull::new_unchecked(slot) }.cast();
                            let node_ref = unsafe { node.as_ref() };
                            debug_assert!(node_ref.is_marked_with(mark_bit));
                            debug_assert!(node_ref.header.needs_barrier());
                        }
                    }

                    if dead_count == 0 {
                        continue;
                    }

                    freed_bytes += (dead_count as usize) * head_size;
                    if has_non_trivial_drop {
                        // SAFETY: Every bit in `dead` is an unmarked dead box on `page`.
                        let (leased, leased_count) = unsafe {
                            Self::sweep_non_trivial_bitmap(
                                first_slot,
                                stride,
                                dead,
                                non_trivial_drop_bits,
                                #[cfg(debug_assertions)]
                                mark_bit,
                                #[cfg(debug_assertions)]
                                None,
                                &disabled_cascade,
                                arena,
                            )
                        };
                        if leased_count == 0 {
                            let new_released = released + dead_count;
                            if new_released as usize == capacity {
                                // SAFETY: Every slot on `page` is free and none has a lease.
                                unsafe { arena.retire_uncounted_page(page) };
                            } else {
                                let new_free = [
                                    free_bits[0] | dead[0],
                                    free_bits[1] | dead[1],
                                    free_bits[2] | dead[2],
                                    free_bits[3] | dead[3],
                                ];
                                // SAFETY: `new_free` marks exactly `new_released` free slots.
                                unsafe {
                                    arena.update_uncounted_page_free(page, new_free, new_released);
                                }
                            }
                        } else {
                            for (w, mut bits) in mark_bits.into_iter().enumerate() {
                                while bits != 0 {
                                    let b = bits.trailing_zeros() as usize;
                                    bits &= bits - 1;
                                    let idx = (w << 6) | b;
                                    let slot = unsafe { first_slot.add(idx * stride) };
                                    uncounted_old
                                        .push(unsafe { NonNull::new_unchecked(slot) }.cast());
                                }
                            }
                            let new_free = [
                                free_bits[0] | (dead[0] & !leased[0]),
                                free_bits[1] | (dead[1] & !leased[1]),
                                free_bits[2] | (dead[2] & !leased[2]),
                                free_bits[3] | (dead[3] & !leased[3]),
                            ];
                            let new_released = released + dead_count - leased_count;
                            // SAFETY: `new_free` excludes live and leased slots.
                            unsafe {
                                arena.evacuate_uncounted_page_to_box(page, new_free, new_released);
                            }
                        }
                    } else {
                        let new_released = released + dead_count;
                        if new_released as usize == capacity {
                            // SAFETY: Every slot on `page` is free and none has a lease.
                            unsafe { arena.retire_uncounted_page(page) };
                        } else {
                            let new_free = [
                                free_bits[0] | dead[0],
                                free_bits[1] | dead[1],
                                free_bits[2] | dead[2],
                                free_bits[3] | dead[3],
                            ];
                            // SAFETY: `new_free` marks exactly `new_released` free slots.
                            unsafe {
                                arena.update_uncounted_page_free(page, new_free, new_released);
                            }
                        }
                    }
                }
            }

            // Sweep dedicated bump-allocated nursery pages (`PageState::Nursery`).
            // Every box on a given page carries `NO_PRE_SWEEP_BIT | IN_UNCOUNTED_LIST_BIT`,
            // `!can_resurrect()`, and uniform head size `head_size == vtable.size()`.
            let mut nursery_page = arena.take_nursery_pages();
            while let Some(page) = nursery_page {
                // SAFETY: `page` is a sealed `PageState::Nursery` page owned by `arena`.
                let (
                    next,
                    class,
                    capacity,
                    allocated,
                    head_size,
                    has_survivors,
                    has_non_trivial_drop,
                    first_slot,
                ) = unsafe { Arena::nursery_page_meta(page) };
                nursery_page = next;
                let stride = class * arena::BOX_ALIGNMENT;
                freed_bytes += allocated * head_size;

                if !has_survivors {
                    if !has_non_trivial_drop {
                        #[cfg(debug_assertions)]
                        {
                            let mut slot = first_slot;
                            for _ in 0..allocated {
                                // SAFETY: `slot` is an initialized nursery box on `page`.
                                let node: GcErasedPointer =
                                    unsafe { NonNull::new_unchecked(slot) }.cast();
                                let node_ref = unsafe { node.as_ref() };
                                debug_assert_eq!(node_ref.vtable.size(), head_size);
                                debug_assert!(
                                    !node_ref.is_marked_with(mark_bit),
                                    "nursery page marked !has_survivors held a live box"
                                );
                                debug_assert!(
                                    node_ref.header.is_trivial_drop(),
                                    "nursery page marked !has_non_trivial_drop held a non-trivial box"
                                );
                                slot = unsafe { slot.add(stride) };
                            }
                        }
                        // O(1) whole-page reset: zero dead objects touched, zero free-list writes.
                        // SAFETY: No live boxes and no non-trivial drops (hence no trailing leases).
                        unsafe { arena.retire_nursery_page(page) };
                        continue;
                    }

                    // 100%-dead page with non-trivial drops: for bitmap classes, batch-sweep only
                    // slots recorded in `non_trivial_drop_bits` so dead trivial boxes are never read.
                    let mut leased_slots: Option<Vec<*mut u8>> = None;
                    if class >= arena::BITMAP_MIN_CLASS {
                        // SAFETY: `page` is a valid sealed `PageState::Nursery` page.
                        let ntd_bits = unsafe { Arena::page_non_trivial_drop_bits(page) };
                        let alloc_mask = arena::slot_mask(allocated);
                        // SAFETY: Every slot in `0..allocated` is an unmarked dead nursery box.
                        let (leased, leased_count) = unsafe {
                            Self::sweep_non_trivial_bitmap(
                                first_slot,
                                stride,
                                alloc_mask,
                                ntd_bits,
                                #[cfg(debug_assertions)]
                                mark_bit,
                                #[cfg(debug_assertions)]
                                Some(head_size),
                                &disabled_cascade,
                                arena,
                            )
                        };
                        if leased_count != 0 {
                            let mut vec = Vec::with_capacity(leased_count as usize);
                            for (w, mut bits) in leased.into_iter().enumerate() {
                                while bits != 0 {
                                    let b = bits.trailing_zeros() as usize;
                                    bits &= bits - 1;
                                    let idx = (w << 6) | b;
                                    // SAFETY: `idx < allocated` holds a leased slot on `page`.
                                    vec.push(unsafe { first_slot.add(idx * stride) });
                                }
                            }
                            leased_slots = Some(vec);
                        }
                    } else {
                        let mut slot = first_slot;
                        for _ in 0..allocated {
                            // SAFETY: `slot` is an initialized unmarked nursery box on `page`.
                            let node: GcErasedPointer =
                                unsafe { NonNull::new_unchecked(slot) }.cast();
                            let node_ref = unsafe { node.as_ref() };
                            debug_assert_eq!(node_ref.vtable.size(), head_size);
                            debug_assert!(
                                !node_ref.is_marked_with(mark_bit),
                                "nursery page marked !has_survivors held a live box"
                            );
                            if !node_ref.header.is_trivial_drop() {
                                let finalize_and_drop_fn = node_ref.vtable.finalize_and_drop_fn();
                                // SAFETY: `!finalizer_safe()`, box is unmarked and non-resurrecting.
                                let storage =
                                    unsafe { finalize_and_drop_fn(node, &disabled_cascade) };
                                debug_assert_ne!(storage, DropStorage::Boxed);
                                if storage == DropStorage::Leased {
                                    arena.defer_box_release();
                                    leased_slots.get_or_insert_with(Vec::new).push(slot);
                                }
                            }
                            slot = unsafe { slot.add(stride) };
                        }
                    }
                    if let Some(leased) = leased_slots {
                        // SAFETY: `leased` lists every leased slot on `page` in ascending order.
                        unsafe {
                            arena.adopt_nursery_page_with_leased(
                                page, first_slot, stride, capacity, &leased,
                            );
                        }
                    } else {
                        // SAFETY: Every box on `page` was dropped and none holds a live lease.
                        unsafe { arena.retire_nursery_page(page) };
                    }
                    continue;
                }

                // Page has at least one survivor: for `class >= BITMAP_MIN_CLASS`, use `Page::mark_bits`
                // directly so dead trivial-drop slots are never read and surviving pages enter the
                // dedicated pure-uncounted bitmap pool (zero `uncounted_old` pushes).
                if class >= arena::BITMAP_MIN_CLASS {
                    // SAFETY: `page` is a valid sealed `PageState::Nursery` page.
                    let mark_bits = unsafe { Arena::page_mark_bits(page) };
                    let alloc_mask = arena::slot_mask(allocated);
                    let cap_mask = arena::slot_mask(capacity);
                    let mut live_count = 0u32;
                    for w in 0..4 {
                        debug_assert_eq!(mark_bits[w] & !alloc_mask[w], 0);
                        live_count += mark_bits[w].count_ones();
                    }
                    debug_assert!(live_count >= 1);
                    #[cfg(debug_assertions)]
                    for (w, mut bits) in mark_bits.into_iter().enumerate() {
                        while bits != 0 {
                            let b = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let idx = (w << 6) | b;
                            // SAFETY: `idx < allocated` holds a marked live nursery box.
                            let slot = unsafe { first_slot.add(idx * stride) };
                            let node: GcErasedPointer =
                                unsafe { NonNull::new_unchecked(slot) }.cast();
                            let node_ref = unsafe { node.as_ref() };
                            debug_assert!(node_ref.header.in_uncounted_list());
                            debug_assert!(!node_ref.vtable.can_resurrect());
                            debug_assert_eq!(node_ref.vtable.size(), head_size);
                            debug_assert!(node_ref.is_marked_with(mark_bit));
                            debug_assert_eq!(node_ref.header.non_root_count(), 0);
                            debug_assert!(node_ref.header.needs_barrier());
                        }
                    }
                    freed_bytes -= (live_count as usize) * head_size;

                    if has_non_trivial_drop {
                        // SAFETY: `page` is a valid sealed `PageState::Nursery` page.
                        let ntd_bits = unsafe { Arena::page_non_trivial_drop_bits(page) };
                        let dead = [
                            alloc_mask[0] & !mark_bits[0],
                            alloc_mask[1] & !mark_bits[1],
                            alloc_mask[2] & !mark_bits[2],
                            alloc_mask[3] & !mark_bits[3],
                        ];
                        // SAFETY: Every bit in `dead` is an unmarked dead nursery box on `page`.
                        let (leased, leased_count) = unsafe {
                            Self::sweep_non_trivial_bitmap(
                                first_slot,
                                stride,
                                dead,
                                ntd_bits,
                                #[cfg(debug_assertions)]
                                mark_bit,
                                #[cfg(debug_assertions)]
                                None,
                                &disabled_cascade,
                                arena,
                            )
                        };
                        if leased_count == 0 {
                            let free_bits = [
                                cap_mask[0] & !mark_bits[0],
                                cap_mask[1] & !mark_bits[1],
                                cap_mask[2] & !mark_bits[2],
                                cap_mask[3] & !mark_bits[3],
                            ];
                            #[allow(clippy::cast_possible_truncation)]
                            let free_count = (capacity as u32) - live_count;
                            // SAFETY: `free_bits` is the exact complement of `mark_bits`.
                            unsafe {
                                arena.adopt_nursery_page_uncounted(page, free_bits, free_count);
                            }
                            if young_only {
                                uncounted_promoted_bitmap += live_count as usize;
                                promoted_uncounted.push((page, mark_bits));
                            }
                        } else {
                            for (w, mut bits) in mark_bits.into_iter().enumerate() {
                                while bits != 0 {
                                    let b = bits.trailing_zeros() as usize;
                                    bits &= bits - 1;
                                    let idx = (w << 6) | b;
                                    let slot = unsafe { first_slot.add(idx * stride) };
                                    uncounted_old
                                        .push(unsafe { NonNull::new_unchecked(slot) }.cast());
                                }
                            }
                            uncounted_promoted_vec += live_count as usize;
                            let free_bits = [
                                cap_mask[0] & !(mark_bits[0] | leased[0]),
                                cap_mask[1] & !(mark_bits[1] | leased[1]),
                                cap_mask[2] & !(mark_bits[2] | leased[2]),
                                cap_mask[3] & !(mark_bits[3] | leased[3]),
                            ];
                            #[allow(clippy::cast_possible_truncation)]
                            let free_count = (capacity as u32) - live_count - leased_count;
                            // SAFETY: `free_bits` marks every free slot on `page`.
                            unsafe { arena.adopt_nursery_page_bitmap(page, free_bits, free_count) };
                        }
                    } else {
                        let free_bits = [
                            cap_mask[0] & !mark_bits[0],
                            cap_mask[1] & !mark_bits[1],
                            cap_mask[2] & !mark_bits[2],
                            cap_mask[3] & !mark_bits[3],
                        ];
                        #[allow(clippy::cast_possible_truncation)]
                        let free_count = (capacity as u32) - live_count;
                        // SAFETY: `free_bits` is the exact complement of `mark_bits` in `0..capacity`.
                        unsafe { arena.adopt_nursery_page_uncounted(page, free_bits, free_count) };
                        if young_only {
                            uncounted_promoted_bitmap += live_count as usize;
                            promoted_uncounted.push((page, mark_bits));
                        }
                    }
                } else {
                    let mut free_head: Option<arena::Slot> = None;
                    let mut free_count = 0u32;
                    let mut live_or_leased = 0u32;
                    let mut slot = first_slot;
                    for _ in 0..allocated {
                        // SAFETY: `slot` is an initialized nursery box on `page`.
                        let node: GcErasedPointer = unsafe { NonNull::new_unchecked(slot) }.cast();
                        let node_ref = unsafe { node.as_ref() };
                        debug_assert!(node_ref.header.in_uncounted_list());
                        debug_assert!(!node_ref.vtable.can_resurrect());
                        debug_assert_eq!(node_ref.vtable.size(), head_size);
                        if node_ref.is_marked_with(mark_bit) {
                            debug_assert_eq!(node_ref.header.non_root_count(), 0);
                            node_ref.header.promote_to_old_barrier();
                            uncounted_old.push(node);
                            freed_bytes -= head_size;
                            uncounted_promoted_vec += 1;
                            live_or_leased += 1;
                        } else if node_ref.header.is_trivial_drop() {
                            // SAFETY: Dead trivial-drop slot belongs to `page`.
                            let s = unsafe { NonNull::new_unchecked(slot) };
                            unsafe { arena::set_next_free(s, free_head) };
                            free_head = Some(s);
                            free_count += 1;
                        } else {
                            let finalize_and_drop_fn = node_ref.vtable.finalize_and_drop_fn();
                            // SAFETY: `!finalizer_safe()`, box is unmarked and non-resurrecting.
                            let storage = unsafe { finalize_and_drop_fn(node, &disabled_cascade) };
                            debug_assert_ne!(storage, DropStorage::Boxed);
                            if storage == DropStorage::Leased {
                                arena.defer_box_release();
                                live_or_leased += 1;
                            } else {
                                // SAFETY: Dead dropped slot belongs to `page`.
                                let s = unsafe { NonNull::new_unchecked(slot) };
                                unsafe { arena::set_next_free(s, free_head) };
                                free_head = Some(s);
                                free_count += 1;
                            }
                        }
                        slot = unsafe { slot.add(stride) };
                    }
                    if live_or_leased == 0 {
                        // SAFETY: No survivors or leases on `page`.
                        unsafe { arena.retire_nursery_page(page) };
                    } else {
                        // Link unallocated tail slots so `released + live_or_leased == capacity` (A2/A3).
                        for _ in allocated..capacity {
                            // SAFETY: Unallocated tail slot lies within `page`.
                            let s = unsafe { NonNull::new_unchecked(slot) };
                            unsafe { arena::set_next_free(s, free_head) };
                            free_head = Some(s);
                            free_count += 1;
                            slot = unsafe { slot.add(stride) };
                        }
                        debug_assert_eq!(free_count as usize + live_or_leased as usize, capacity);
                        // SAFETY: `free_head` links exactly `free_count` free slots of `page`.
                        unsafe { arena.adopt_nursery_page(page, free_head, free_count) };
                    }
                }
            }

            // SAFETY: All buffered slots belong to `arena`.
            unsafe { batch.flush(arena) };
            arena.set_defer_chunk_free(false);
            for node in dead_boxed {
                // SAFETY: `node` is a boxed dead allocation whose value was dropped above.
                let dealloc = unsafe { node.as_ref() }.vtable.dealloc_boxed_fn();
                unsafe { dealloc(node) };
            }
        } else {
            surviving_resurrecting = if young_only {
                has_resurrecting_young
            } else {
                may_have_resurrecting
            };
            #[cfg(debug_assertions)]
            {
                if old_partitioned {
                    for &node in unmarked_old.iter() {
                        // SAFETY: Every box in the heap vectors is live when no strong boxes died.
                        let node_ref = unsafe { node.as_ref() };
                        debug_assert!(node_ref.is_marked_with(mark_bit));
                        debug_assert_eq!(node_ref.header.non_root_count(), 0);
                    }
                } else if !young_only {
                    for &node in old_strongs.iter() {
                        // SAFETY: Every box in the heap vectors is live when no strong boxes died.
                        let node_ref = unsafe { node.as_ref() };
                        debug_assert!(node_ref.is_marked_with(mark_bit));
                        debug_assert_eq!(node_ref.header.non_root_count(), 0);
                    }
                }
                for &node in strong.iter() {
                    // SAFETY: Every box in the heap vectors is live when no strong boxes died.
                    let node_ref = unsafe { node.as_ref() };
                    debug_assert!(node_ref.is_marked_with(mark_bit));
                    debug_assert_eq!(node_ref.header.non_root_count(), 0);
                }
            }
            if old_partitioned {
                old_strongs.append(unmarked_old);
            }
            for &node in strong.iter() {
                // SAFETY: Every surviving young box is live and being promoted to `old_strongs`.
                unsafe { GcHeader::from_erased(&node) }.promote_to_old_barrier();
            }
            young_promoted = strong.len();
            old_strongs.append(strong);
        }

        // Pass 3: compact survivor ephemerons and free dead ephemeron boxes.
        if has_weak_dead {
            for weak in old_weak.into_iter().chain([weak]) {
                if weak.is_empty() {
                    continue;
                }
                weak.retain(|eph| {
                    // SAFETY: The caller must ensure the validity of every node of `heap_start`.
                    let eph_ref = unsafe { eph.as_ref() };
                    let header = eph_ref.header();
                    if header.is_marked_with(mark_bit) {
                        // Survivors stay marked in the old generation (I1), and marking already
                        // cleared their non-root count.
                        debug_assert_eq!(header.non_root_count(), 0);

                        true
                    } else {
                        // SAFETY: The algorithm ensures only unmarked/unreachable pointers are dropped.
                        // The caller must ensure all pointers were allocated by `Box::into_raw(Box::new(..))`.
                        let unmarked_eph = unsafe { Box::from_raw(eph.as_ptr()) };
                        freed_bytes += size_of_val(&*unmarked_eph);

                        false
                    }
                });
            }
        } else {
            #[cfg(debug_assertions)]
            for weak in old_weak.into_iter().chain([weak]) {
                for &eph in weak.iter() {
                    // SAFETY: Every ephemeron is live when `pending_ephemerons` is empty.
                    let header = unsafe { eph.as_ref() }.header();
                    debug_assert!(header.is_marked_with(mark_bit));
                    debug_assert_eq!(header.non_root_count(), 0);
                }
            }
        }

        *total_allocated -= freed_bytes;

        // A10: return trimmed raw slots from the cache to the arena so empty chunks can unmap.
        raw::trim_after_collection(arena, tight_trim);

        (
            surviving_resurrecting,
            young_promoted,
            uncounted_promoted_vec,
            uncounted_promoted_bitmap,
        )
    }

    /// Drops a zero-RC non-resurrecting box and drains its immediate FIFO cascade during
    /// [`Collector::dump`] without releasing arena slots (the arena is either unmapped whole on
    /// shutdown or leaked whole if external handles survive).
    #[inline(never)]
    unsafe fn dump_drop_and_drain(
        root: GcErasedPointer,
        cascade: &CascadeSink,
        arena: &mut Arena,
        stats: &mut PreSweepStats,
    ) {
        {
            // SAFETY: `root` is a non-resurrecting, zero-RC box not yet dropped.
            let vtable = unsafe { root.as_ref() }.vtable;
            debug_assert!(!vtable.can_resurrect());
            let finalize_and_drop_fn = vtable.finalize_and_drop_fn();
            // SAFETY: `root` has zero live handles anywhere; dropping its value queues deferred
            // decrements on children that still have `ref_count >= 1` and are still allocated.
            let storage = unsafe { finalize_and_drop_fn(root, cascade) };
            match storage {
                DropStorage::Release => {}
                DropStorage::Boxed => {
                    // SAFETY: `root` is a boxed allocation whose value was just dropped.
                    unsafe { (vtable.dealloc_boxed_fn())(root) };
                }
                DropStorage::Leased => arena.defer_box_release(),
            }
        }

        if cascade.is_empty() {
            return;
        }
        // SAFETY: Teardown holds the drop guard and keeps the arena mapped.
        unsafe { Self::drain_cascade(cascade, arena, None, stats) };
    }

    /// Single-pass backward zero-RC cascade pre-drop over one heap vector during
    /// [`Collector::dump`].
    #[inline(never)]
    unsafe fn dump_pre_sweep_vec_backward(
        vec: &mut Vec<GcErasedPointer>,
        unused_mark_bit: u32,
        cascade: &CascadeSink,
        arena: &mut Arena,
        stats: &mut PreSweepStats,
    ) {
        let len = vec.len();
        if len == 0 {
            return;
        }
        let ptr = vec.as_mut_ptr();
        let mut write = len;
        let mut local_reclaimed = 0usize;

        let mut i = len;
        while i > 0 {
            i -= 1;
            if i >= Self::PREFETCH_DIST {
                // SAFETY: `i >= PREFETCH_DIST`, and every element in `ptr[0..=i]` is mapped.
                let ahead = unsafe { *ptr.add(i - Self::PREFETCH_DIST) };
                prefetch_read(ahead.as_ptr());
            }
            // SAFETY: `i < len`, and every element in `vec[0..=i]` is mapped.
            let node = unsafe { *ptr.add(i) };
            let entry_state =
                unsafe { GcHeader::from_erased(&node) }.pre_sweep_state(unused_mark_bit);
            match entry_state {
                PreSweepState::Marked | PreSweepState::UnmarkedKeep => {
                    debug_assert!(!matches!(entry_state, PreSweepState::Marked));
                    write -= 1;
                    if write != i {
                        // SAFETY: `i < write < len`.
                        unsafe { ptr.add(write).write(node) };
                    }
                }
                PreSweepState::AlreadyDropped => {
                    local_reclaimed += 1;
                }
                PreSweepState::AlreadyDroppedBoxed => {
                    // SAFETY: `node` was finalized and dropped by an earlier cascade.
                    unsafe { Self::dealloc_already_dropped_boxed(node) };
                    local_reclaimed += 1;
                    stats.unreclaimed_boxed -= 1;
                }
                PreSweepState::UnmarkedZeroRc => {
                    let prev_cascades = stats.total_cascades;
                    // SAFETY: Forwarded to caller's contract.
                    unsafe {
                        Self::dump_drop_and_drain(node, cascade, arena, stats);
                    }
                    if stats.total_cascades != prev_cascades {
                        while write < len {
                            // SAFETY: `write < len`, and arena chunks stay mapped during dump.
                            let tip = unsafe { *ptr.add(write) };
                            let Some(is_boxed) =
                                unsafe { GcHeader::from_erased(&tip) }.dropped_boxed()
                            else {
                                break;
                            };
                            if is_boxed {
                                // SAFETY: `tip` was finalized and dropped by `dump_drop_and_drain`.
                                unsafe { Self::dealloc_already_dropped_boxed(tip) };
                                stats.unreclaimed_boxed -= 1;
                            }
                            write += 1;
                            local_reclaimed += 1;
                        }
                    }
                }
            }
        }

        let kept = len - write;
        if write > 0 {
            if kept > 0 {
                // SAFETY: `write..len` holds `kept` valid surviving pointers.
                unsafe { std::ptr::copy(ptr.add(write), ptr, kept) };
            }
            // SAFETY: `0..kept` holds valid surviving pointers.
            unsafe { vec.set_len(kept) };
        }

        stats.reclaimed_cascades += local_reclaimed;
    }

    /// Reclaims acyclic zero-RC non-resurrecting boxes in a single backward cascade pass at the
    /// start of [`Collector::dump`] before [`Self::has_external_handles`].
    ///
    /// Every box with an external handle (or transitively reachable from one) has `ref_count >= 1`,
    /// every ephemeron key (including weak-map targets) is pinned for the duration of this pass,
    /// and every resurrecting box carries `CAN_RESURRECT_BIT` in `ref_count`. Dropping a zero-RC
    /// box removes both its vector entry and its internal `Gc`/`Ephemeron` reference counts on
    /// targets, preserving `ref_count - non_root_count` identically for every surviving box and
    /// ephemeron so [`Self::has_external_handles`] returns the exact same result while skipping
    /// all acyclic dead garbage.
    fn dump_pre_drop_zero_rc(gc: &mut BoaGc) {
        if gc.strongs.is_empty() && gc.old_strongs.is_empty() {
            return;
        }

        let ephemerons_empty = gc.old_weaks.is_empty() && gc.weaks.is_empty();
        if !ephemerons_empty {
            for eph in gc.old_weaks.iter().chain(gc.weaks.iter()) {
                // SAFETY: All ephemerons and their live keys are allocated until dump finishes.
                if let Some(hdr) = unsafe { eph.as_ref().key_header() } {
                    hdr.inc_ref_count();
                }
            }
        }

        // Neither young boxes (`nrc == 0`) nor old boxes (`nrc == gc.mark_bit`) match the unused
        // epoch bit, so `pre_sweep_state` classifies every non-dropped box by `ref_count == 0`.
        let unused_mark_bit = gc.mark_bit ^ internals::MARK_BITS;
        let mut stats = PreSweepStats::default();
        {
            let _guard = DropGuard::new();
            let cascade_sink =
                CascadeSink::from_vec(mem::take(&mut gc.mark_stack), unused_mark_bit);
            {
                let _cascade_guard = CascadeGuard::new(&cascade_sink);
                // SAFETY: Ephemeron keys are pinned, `DropGuard` and `CascadeGuard` are active,
                // arena chunks stay mapped, and resurrecting boxes have `CAN_RESURRECT_BIT` set.
                gc.strongs.with_vec(|strongs| unsafe {
                    Self::dump_pre_sweep_vec_backward(
                        strongs,
                        unused_mark_bit,
                        &cascade_sink,
                        &mut gc.arena,
                        &mut stats,
                    );
                });
                unsafe {
                    Self::dump_pre_sweep_vec_backward(
                        &mut gc.old_strongs,
                        unused_mark_bit,
                        &cascade_sink,
                        &mut gc.arena,
                        &mut stats,
                    );
                }

                let mut remaining = stats.total_cascades - stats.reclaimed_cascades;
                let mut remaining_boxed = stats.unreclaimed_boxed;
                if remaining > 0 {
                    if remaining_boxed == 0 && remaining == gc.strongs.len() + gc.old_strongs.len()
                    {
                        debug_assert!(
                            gc.strongs
                                .as_slice()
                                .iter()
                                .chain(gc.old_strongs.iter())
                                .all(|node| {
                                    // SAFETY: Arena chunks stay mapped during dump.
                                    unsafe { GcHeader::from_erased(node) }.dropped_boxed()
                                        == Some(false)
                                })
                        );
                        gc.strongs.clear();
                        gc.old_strongs.clear();
                    } else {
                        // SAFETY: Surviving pointers are valid and dropped headers stay mapped.
                        gc.strongs.with_vec(|strongs| unsafe {
                            Self::compact_dropped(strongs, &mut remaining, &mut remaining_boxed);
                        });
                        if remaining > 0 {
                            // SAFETY: Same preconditions as above.
                            unsafe {
                                Self::compact_dropped(
                                    &mut gc.old_strongs,
                                    &mut remaining,
                                    &mut remaining_boxed,
                                );
                            }
                        }
                        debug_assert_eq!(
                            remaining, 0,
                            "every cascaded box must be reclaimed from strongs or old_strongs"
                        );
                        debug_assert_eq!(
                            remaining_boxed, 0,
                            "every cascaded boxed allocation must be freed"
                        );
                    }
                }
            }
            gc.mark_stack = cascade_sink.into_vec();
        }

        if !ephemerons_empty {
            for eph in gc.old_weaks.iter().chain(gc.weaks.iter()) {
                // SAFETY: Every pinned ephemeron key had `ref_count >= 1` throughout pre-drop.
                if let Some(hdr) = unsafe { eph.as_ref().key_header() } {
                    hdr.dec_ref_count();
                }
            }
        }
    }

    // Clean up the heap when BoaGc is dropped
    fn dump(gc: &mut BoaGc) {
        let _ = REMEMBERED.try_with(|slot| slot.borrow_mut().clear());
        drain_rc_candidates(&mut gc.rc_candidates);
        drain_extra_counted(&mut gc.extra_counted);
        // Each registration owns a WeakGc, hence an ephemeron handle outside
        // the traced boxes. Release these collector-owned handles before
        // testing for roots that really do outlive the thread heap.
        for node in mem::take(&mut gc.weak_maps).into_iter().flatten() {
            // SAFETY: The registry uniquely owns each Box::into_raw allocation.
            // Its weak handle drops while all ephemerons are still allocated.
            drop(unsafe { Box::from_raw(node.as_ptr()) });
        }

        Self::dump_pre_drop_zero_rc(gc);
        if Self::has_external_handles(gc) {
            // A handle outside the heap outlives it: for example, a `Context` kept in a
            // thread-local that is destroyed after `BOA_GC`. Its `Gc` and `Ephemeron` handles
            // still drop later, and each drop writes the reference count in its box. So the heap
            // is leaked whole: no remaining box or ephemeron is dropped or freed, and the arena's
            // chunks stay mapped. Those later drops then touch only boxes that are still
            // allocated. Each remaining drop only changes counts, since nothing collects anymore.
            mem::forget(mem::take(&mut gc.arena));
            mem::forget(gc.strongs.take_vec());
            mem::forget(mem::take(&mut gc.old_strongs));
            mem::forget(gc.uncounted_young.take_vec());
            mem::forget(mem::take(&mut gc.uncounted_old));
            mem::forget(mem::take(&mut gc.rc_candidates));
            mem::forget(mem::take(&mut gc.extra_counted));
            mem::forget(mem::take(&mut gc.weaks));
            mem::forget(mem::take(&mut gc.old_weaks));
            raw::heap_is_gone();
            return;
        }

        // Not initializing a dropguard since this should only be invoked when BOA_GC is being dropped.
        let _guard = DropGuard::new();
        gc.arena.begin_shutdown();
        let _ = gc.arena.seal_nursery();

        let mut nursery_page = gc.arena.take_nursery_pages();
        while let Some(page) = nursery_page {
            // SAFETY: `page` is a sealed nursery page owned by `gc.arena`.
            let (
                next,
                class,
                _capacity,
                allocated,
                _head_size,
                _has_survivors,
                has_non_trivial_drop,
                first_slot,
            ) = unsafe { Arena::nursery_page_meta(page) };
            nursery_page = next;
            if !has_non_trivial_drop {
                continue;
            }
            let stride = class * arena::BOX_ALIGNMENT;
            let mut slot = first_slot;
            for _ in 0..allocated {
                // SAFETY: `slot` is an initialized nursery box and the heap is shutting down.
                let node: GcErasedPointer = unsafe { NonNull::new_unchecked(slot) }.cast();
                let node_ref = unsafe { node.as_ref() };
                if !node_ref.header.is_trivial_drop() {
                    let vtable = node_ref.vtable;
                    // SAFETY: `node`'s value is dropped once while `!finalizer_safe()`.
                    let storage = unsafe { (vtable.drop_value_fn())(node) };
                    debug_assert_ne!(storage, DropStorage::Boxed);
                    if storage == DropStorage::Leased {
                        gc.arena.defer_box_release();
                    }
                }
                slot = unsafe { slot.add(stride) };
            }
        }

        Self::dump_uncounted_pages(&mut gc.arena);

        for node in mem::take(&mut gc.old_strongs)
            .into_iter()
            .chain(gc.strongs.take_vec())
            .chain(mem::take(&mut gc.uncounted_old))
            .chain(gc.uncounted_young.take_vec())
        {
            // SAFETY: All heap vectors contain valid allocations, and the heap is shutting down.
            let node_ref = unsafe { node.as_ref() };
            if node_ref.header.is_trivial_drop() {
                continue;
            }
            let vtable = node_ref.vtable;
            // SAFETY: `node`'s value is dropped once while `!finalizer_safe()`.
            let storage = unsafe { (vtable.drop_value_fn())(node) };
            match storage {
                DropStorage::Release => {}
                DropStorage::Boxed => {
                    // SAFETY: `node` is a boxed allocation whose value was just dropped.
                    unsafe { (vtable.dealloc_boxed_fn())(node) };
                }
                DropStorage::Leased => gc.arena.defer_box_release(),
            }
        }

        for node in mem::take(&mut gc.old_weaks)
            .into_iter()
            .chain(mem::take(&mut gc.weaks))
        {
            // SAFETY:
            // The `Allocator` must always ensure its start node is a valid, non-null pointer that
            // was allocated by `Box::from_raw(Box::new(..))`.
            let _unmarked_node = unsafe { Box::from_raw(node.as_ptr()) };
        }

        // A10: every cached raw slot goes back to the arena, so that the arena can unmap its
        // chunks. A slot that an owner outside the heap still holds keeps them mapped.
        raw::trim(&mut gc.arena, 0);
        raw::heap_is_gone();
    }
}

impl Collector {
    /// Drops all non-trivial-drop boxes residing on dedicated pure-uncounted bitmap pages during
    /// heap shutdown (`Collector::dump`).
    fn dump_uncounted_pages(arena: &mut Arena) {
        for page in arena.take_uncounted_all_pages() {
            // SAFETY: `page` is a sealed dedicated uncounted page owned by `arena`.
            let arena::UncountedPageMeta {
                class,
                capacity,
                has_non_trivial_drop,
                free_bits,
                non_trivial_drop_bits,
                first_slot,
                ..
            } = unsafe { Arena::uncounted_page_meta(page) };
            if !has_non_trivial_drop {
                continue;
            }
            let stride = class * arena::BOX_ALIGNMENT;
            let cap_mask = arena::slot_mask(capacity);
            for w in 0..4 {
                let live_all = cap_mask[w] & !free_bits[w];
                #[cfg(debug_assertions)]
                {
                    let mut skipped = live_all & !non_trivial_drop_bits[w];
                    while skipped != 0 {
                        let b = skipped.trailing_zeros() as usize;
                        skipped &= skipped - 1;
                        let idx = (w << 6) | b;
                        let slot = unsafe { first_slot.add(idx * stride) };
                        let node: GcErasedPointer = unsafe { NonNull::new_unchecked(slot) }.cast();
                        let node_ref = unsafe { node.as_ref() };
                        debug_assert!(
                            node_ref.header.is_trivial_drop(),
                            "dump_uncounted_pages skipped non-trivial live box"
                        );
                    }
                }
                let mut live_w = live_all & non_trivial_drop_bits[w];
                while live_w != 0 {
                    let b = live_w.trailing_zeros() as usize;
                    live_w &= live_w - 1;
                    let idx = (w << 6) | b;
                    // SAFETY: `idx < capacity` holds an initialized box and the heap is shutting down.
                    let slot = unsafe { first_slot.add(idx * stride) };
                    let node: GcErasedPointer = unsafe { NonNull::new_unchecked(slot) }.cast();
                    let node_ref = unsafe { node.as_ref() };
                    if !node_ref.header.is_trivial_drop() {
                        let vtable = node_ref.vtable;
                        // SAFETY: `node`'s value is dropped once while `!finalizer_safe()`.
                        let storage = unsafe { (vtable.drop_value_fn())(node) };
                        debug_assert_ne!(storage, DropStorage::Boxed);
                        if storage == DropStorage::Leased {
                            arena.defer_box_release();
                        }
                    }
                }
            }
        }
    }

    /// Whether a box or an ephemeron of the heap has a handle outside the heap. Counts the handles
    /// inside the heap as a full collection does, and compares them with the reference counts.
    fn has_external_handles(gc: &BoaGc) -> bool {
        // Old boxes and ephemerons keep their marks between full collections, and a mark hides
        // the count. Clear them, as a full collection does.
        for node in gc
            .old_strongs
            .iter()
            .chain(&gc.rc_candidates)
            .chain(&gc.extra_counted)
        {
            // SAFETY: All boxes of the heap vectors are still allocated.
            unsafe { node.as_ref() }
                .header
                .clear_mark_and_non_root_count();
        }
        for eph in &gc.old_weaks {
            // SAFETY: All ephemerons of the heap vectors are still allocated.
            unsafe { eph.as_ref() }
                .header()
                .clear_mark_and_non_root_count();
        }
        let ephemerons = Ephemerons {
            old: &gc.old_weaks,
            young: &gc.weaks,
        };
        Self::trace_non_roots(gc, &gc.old_strongs, ephemerons, gc.mark_bit);
        gc.old_strongs
            .iter()
            .chain(gc.strongs.as_slice())
            .chain(&gc.rc_candidates)
            // SAFETY: See above.
            .any(|node| unsafe { node.as_ref() }.is_rooted())
            || ephemerons
                .iter()
                // SAFETY: See above.
                .any(|eph| unsafe { eph.as_ref() }.header().is_rooted())
    }
}

/// Records an old ephemeron that got a key, for the next collection of the young generation.
/// See `EphemeronBox::set` and I2.
pub(crate) fn remember_old_ephemeron(ephemeron: EphemeronPointer) {
    with_gc(|gc| gc.borrow_mut().remembered_weaks.push(ephemeron));
}

/// Forcefully runs a garbage collection of all inaccessible nodes.
pub fn force_collect() {
    with_gc(|current| {
        let mut gc = current.borrow_mut();

        Collector::force_collect(&mut gc);
    });
}

#[cfg(test)]
mod test;

/// Memory that [`release_free_memory`] gave back to the system, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReleasedMemory {
    /// Free pages of the collector's small boxes. They stay mapped and are reused for the next
    /// boxes.
    pub arena_bytes: usize,
    /// Memory that the system allocator reported as given back. Only macOS reports a number.
    /// glibc on Linux trims its heap but does not say how much, and other systems do nothing.
    pub malloc_bytes: usize,
}

/// Gives the memory that this thread's heap does not use back to the system, for example when a
/// page goes idle or into the background.
///
/// This runs a full collection, releases the memory of all free pages of the collector's small
/// boxes without unmapping them, and asks the system allocator to give back the free memory
/// that it can. Later allocations take the released pages again, so this costs page faults when
/// the heap grows again. The collector releases nothing on platforms where it does not map its
/// own memory (Windows, wasm and Miri).
#[allow(clippy::must_use_candidate)]
pub fn release_free_memory() -> ReleasedMemory {
    let arena_bytes = with_gc(|current| {
        let mut gc = current.borrow_mut();
        Collector::force_collect(&mut gc);
        gc.old_strongs.shrink_to_fit();
        gc.uncounted_old.shrink_to_fit();
        gc.rc_candidates.shrink_to_fit();
        gc.extra_counted.shrink_to_fit();
        gc.old_weaks.shrink_to_fit();
        gc.mark_stack.shrink_to_fit();
        gc.dead_scratch.shrink_to_fit();
        gc.resurrecting_dead.shrink_to_fit();
        gc.pending_ephemerons.shrink_to_fit();
        gc.cleared_entries.shrink_to_fit();
        raw::trim(&mut gc.arena, 0);
        gc.arena.release_free_pages()
    });
    ReleasedMemory {
        arena_bytes,
        malloc_bytes: release_malloc_memory(),
    }
}

/// Asks the system allocator to give back its free memory. Returns the bytes it reports.
fn release_malloc_memory() -> usize {
    #[cfg(all(target_vendor = "apple", not(miri)))]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        // SAFETY: A null zone means all zones, and a goal of zero asks for as much as possible.
        unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) }
    }
    #[cfg(all(target_os = "linux", target_env = "gnu", not(miri)))]
    {
        // SAFETY: `malloc_trim` only returns free memory of the allocator to the system.
        unsafe { libc::malloc_trim(0) };
        0
    }
    #[cfg(not(any(
        all(target_vendor = "apple", not(miri)),
        all(target_os = "linux", target_env = "gnu", not(miri))
    )))]
    {
        0
    }
}

/// Runs a collection of the young generation: the allocations made since the last collection.
///
/// Tests use it to check what such a collection keeps. Programs have no reason to call it.
#[doc(hidden)]
pub fn force_collect_young() {
    with_gc(|current| {
        let mut gc = current.borrow_mut();

        if gc.runtime.bytes_allocated > 0 {
            Collector::collect(&mut gc, true, false);
        }
    });
}

/// Returns `true` is any weak maps are currently allocated.
#[cfg(test)]
#[must_use]
pub fn has_weak_maps() -> bool {
    with_gc(|current| {
        let gc = current.borrow();

        gc.weak_maps.iter().any(Option::is_some)
    })
}
