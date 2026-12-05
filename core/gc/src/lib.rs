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
    DropStorage, EphemeronBox, ErasedEphemeronBox, ErasedWeakMapBox, ReleaseStrategy, WeakMapBox,
};
use pointers::{NonTraceable, RawWeakMap};
use std::{cell::Cell, mem, ptr::NonNull};

pub use crate::trace::{Finalize, Trace, Tracer};
pub use boa_macros::{Finalize, Trace};
pub use cell::{GcRef, GcRefCell, GcRefMut};
pub use internals::GcBox;
pub use pointers::{Ephemeron, Gc, GcErased, WeakGc, WeakMap};
pub use roots::with_roots;
pub use trailing::{RawTrailingStorage, TrailingStorage};

type GcErasedPointer = NonNull<GcBox<NonTraceable>>;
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
    static OWNER: AtomicUsize = AtomicUsize::new(0);
    static PTR: AtomicPtr<HeapCell<BoaGc>> = AtomicPtr::new(std::ptr::null_mut());

    #[inline]
    pub(super) fn with_gc<R>(f: impl FnOnce(&HeapCell<BoaGc>) -> R) -> R {
        let token = crate::apple_thread_token();
        if OWNER.load(Ordering::Relaxed) == token {
            let ptr = PTR.load(Ordering::Relaxed);
            // SAFETY: `OWNER == token` guarantees this is the owning thread and `BoaGc::drop`
            // has not run yet (`BoaGc::drop` calls `unregister()` first).
            return f(unsafe { &*ptr });
        }
        with_gc_slow(token, f)
    }

    #[cold]
    #[inline(never)]
    fn with_gc_slow<R>(token: usize, f: impl FnOnce(&HeapCell<BoaGc>) -> R) -> R {
        super::BOA_GC.with(|gc| {
            if OWNER.load(Ordering::Relaxed) == 0
                && OWNER
                    .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            {
                PTR.store(std::ptr::from_ref(gc).cast_mut(), Ordering::Relaxed);
                OWNER.store(token, Ordering::Release);
            }
            f(gc)
        })
    }

    pub(super) fn unregister() {
        let token = crate::apple_thread_token();
        if OWNER.load(Ordering::Relaxed) == token {
            PTR.store(std::ptr::null_mut(), Ordering::Relaxed);
            OWNER.store(0, Ordering::Release);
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
thread_local!(static BOA_GC: HeapCell<BoaGc> = HeapCell::new(BoaGc {
    config: GcConfig::default(),
    runtime: GcRuntimeData::default(),
    #[cfg(feature = "gc-stress")]
    stress: stress::Stress::from_env(),
    arena: Arena::default(),
    strongs: Vec::default(),
    old_strongs: Vec::default(),
    weaks: Vec::default(),
    old_weaks: Vec::default(),
    remembered_weaks: Vec::default(),
    weak_maps: Vec::default(),
    free_weak_maps: Vec::default(),
    young_weak_maps: Vec::default(),
    weak_maps_to_clear: Vec::default(),
    mark_stack: Vec::default(),
    non_resurrecting_dead: Vec::default(),
    resurrecting_dead: Vec::default(),
    pending_ephemerons: Vec::default(),
    cleared_entries: Vec::default(),
}));

const NURSERY_CAPACITY: usize = 16 * 1024 * 1024;
const INITIAL_MAJOR_THRESHOLD: usize = 4 * NURSERY_CAPACITY;

#[derive(Debug, Clone, Copy)]
struct GcConfig {
    /// The threshold at which the garbage collector will trigger a collection.
    threshold: usize,
    /// High-water mark for collections that visit both generations.
    major_threshold: usize,
    /// The percentage of used space at which the garbage collector will trigger a collection.
    used_space_percentage: usize,
}

// Setting the defaults to an arbitrary value currently.
//
// TODO: Add a configure later
impl Default for GcConfig {
    fn default() -> Self {
        Self {
            threshold: NURSERY_CAPACITY,
            major_threshold: INITIAL_MAJOR_THRESHOLD,
            used_space_percentage: 50,
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
struct GcRuntimeData {
    collections: usize,
    bytes_allocated: usize,
}

#[derive(Debug)]
struct BoaGc {
    config: GcConfig,
    runtime: GcRuntimeData,
    #[cfg(feature = "gc-stress")]
    stress: Option<stress::Stress>,
    arena: Arena,
    /// Strong allocations made since the last collection.
    strongs: Vec<GcErasedPointer>,
    /// Survivors that stay marked between full collections.
    old_strongs: Vec<GcErasedPointer>,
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
    /// Scratch buffer for unreachable strong boxes that cannot resurrect, reused across collections.
    non_resurrecting_dead: Vec<GcErasedPointer>,
    /// Scratch buffer for unreachable strong boxes whose finalizer may resurrect, reused across collections.
    resurrecting_dead: Vec<GcErasedPointer>,
    /// Scratch buffer for unreachable ephemerons, reused across collections.
    pending_ephemerons: Vec<EphemeronPointer>,
    /// Scratch buffer for cleared weak-map entries, reused across collections.
    cleared_entries: Vec<ClearedEntry>,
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
            bytes_allocated: gc.runtime.bytes_allocated,
            threshold: gc.config.threshold,
            arena_mapped_bytes: arena.mapped,
            arena_live_bytes: arena.live,
            arena_free_bytes: arena.free,
            raw_bytes: raw::bytes_in_use(),
        }
    })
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
    fn alloc_arena_slot(class: usize, element_size: usize) -> NonNull<u8> {
        with_gc(|state| {
            // SAFETY: This callback neither allocates nor invokes user code. Both the arena
            // free-list pop and the Vec push use storage that has already been reserved.
            let slot = unsafe {
                state.try_with_unchecked(|gc| {
                    #[cfg(feature = "gc-stress")]
                    if gc.stress.is_some() {
                        return None;
                    }
                    if gc.runtime.bytes_allocated > gc.config.threshold
                        || gc.strongs.len() == gc.strongs.capacity()
                    {
                        return None;
                    }
                    let slot = gc.arena.try_reserve_box_class(class)?;
                    gc.strongs.push(slot.cast());
                    gc.runtime.bytes_allocated += element_size;
                    Some(slot)
                })
            };
            slot.flatten()
                .unwrap_or_else(|| Self::alloc_arena_slot_slow(state, class, element_size))
        })
    }

    #[cold]
    #[inline(never)]
    fn alloc_arena_slot_slow(state: &HeapCell<BoaGc>, class: usize, size: usize) -> NonNull<u8> {
        let mut gc = state.borrow_mut();
        Self::manage_state(&mut gc);
        let slot = gc.arena.reserve_box_class(class);
        gc.strongs.push(slot.cast());
        gc.runtime.bytes_allocated += size;
        slot
    }

    #[cold]
    #[inline(never)]
    fn alloc_boxed<T: Trace>(value: GcBox<T>) -> NonNull<GcBox<T>> {
        let element_size = size_of::<GcBox<T>>();
        with_gc(|st| {
            let mut gc = st.borrow_mut();

            Self::manage_state(&mut gc);
            let ptr =
                NonNull::new(Box::into_raw(Box::new(value))).expect("Box pointers are non-null");
            gc.strongs.push(ptr.cast());
            gc.runtime.bytes_allocated += element_size;

            ptr
        })
    }

    /// Allocate a new garbage collected value to the Garbage Collector's heap.
    #[inline]
    fn alloc_gc_value<T: Trace>(value: T) -> NonNull<GcBox<T>> {
        if Arena::fits::<T>() {
            let ptr: NonNull<GcBox<T>> =
                Self::alloc_arena_slot(Arena::class_of::<T>(), size_of::<GcBox<T>>()).cast();
            // SAFETY: `ptr` is an exclusive, properly aligned uninitialized arena slot of
            // `size_of::<GcBox<T>>()`. No GC can run between `alloc_arena_slot` and this write.
            unsafe { GcBox::write_in_arena(ptr, value) };
            ptr
        } else {
            Self::alloc_boxed(GcBox::new(value))
        }
    }

    /// Allocate a new non-resurrecting garbage collected value to the Garbage Collector's heap.
    #[inline]
    fn alloc_gc_value_non_resurrecting<T: Trace>(value: T) -> NonNull<GcBox<T>> {
        if Arena::fits::<T>() {
            let ptr: NonNull<GcBox<T>> =
                Self::alloc_arena_slot(Arena::class_of::<T>(), size_of::<GcBox<T>>()).cast();
            // SAFETY: `ptr` is an exclusive, properly aligned uninitialized arena slot of
            // `size_of::<GcBox<T>>()`. No GC can run between `alloc_arena_slot` and this write.
            unsafe { GcBox::write_in_arena_non_resurrecting(ptr, value) };
            ptr
        } else {
            Self::alloc_boxed(GcBox::new_non_resurrecting(value))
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
            if let Some(young_only) = stress.on_allocation() {
                Collector::collect(gc, young_only, false);
            }
            return;
        }

        if gc.runtime.bytes_allocated > gc.config.threshold {
            Self::trigger_collect(gc);
        }
    }

    #[cold]
    #[inline(never)]
    fn trigger_collect(gc: &mut BoaGc) {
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
struct Collector;

impl Collector {
    /// Collect the young generation or the full heap.
    #[allow(clippy::too_many_lines)]
    fn collect(gc: &mut BoaGc, young_only: bool, tight_raw_trim: bool) {
        gc.runtime.collections += 1;

        if young_only {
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
        } else {
            // A full collection visits every old ephemeron anyway.
            gc.remembered_weaks.clear();
            // Old ephemerons keep their marks between full collections (I1), like old strong
            // boxes. Clear them so tracing can test reachability.
            for eph in &gc.old_weaks {
                // SAFETY: All old ephemerons are still allocated.
                unsafe { eph.as_ref() }
                    .header()
                    .clear_mark_and_non_root_count();
            }
        }

        let old = if young_only {
            &[]
        } else {
            // Old objects keep their marks between full collections. Clear
            // them so tracing can count incoming edges and test reachability.
            for node in &gc.old_strongs {
                // SAFETY: All nodes in the old generation are still allocated.
                unsafe { node.as_ref() }
                    .header
                    .clear_mark_and_non_root_count();
            }
            gc.old_strongs.as_slice()
        };

        let ephemerons = Ephemerons {
            old: if young_only {
                &gc.remembered_weaks
            } else {
                &gc.old_weaks
            },
            young: &gc.weaks,
        };

        Self::trace_non_roots(gc, old, ephemerons);

        let mut tracer = Tracer::from_vec(mem::take(&mut gc.mark_stack));
        let mut non_resurrecting_dead = mem::take(&mut gc.non_resurrecting_dead);
        let mut resurrecting_dead = mem::take(&mut gc.resurrecting_dead);
        let mut pending_ephemerons = mem::take(&mut gc.pending_ephemerons);
        let mut cleared = mem::take(&mut gc.cleared_entries);
        non_resurrecting_dead.clear();
        resurrecting_dead.clear();
        pending_ephemerons.clear();
        cleared.clear();

        Self::mark_heap(
            &mut tracer,
            old,
            &gc.strongs,
            ephemerons,
            &mut non_resurrecting_dead,
            &mut resurrecting_dead,
            &mut pending_ephemerons,
        );

        debug_assert!(tracer.is_empty(), "The mark stack should be empty");

        let ran_resurrecting_pass = !resurrecting_dead.is_empty() || !pending_ephemerons.is_empty();
        if ran_resurrecting_pass {
            // Finalize only allocations that may run custom finalizer code (plus pending
            // ephemerons). Non-resurrecting dead allocations remain untouched until resurrection
            // checks complete so any custom finalizer can safely inspect or revive them.
            // SAFETY: All passed pointers are valid, since we won't drop or deallocate until
            // `Self::fused_sweep`.
            unsafe { Self::finalize(&resurrecting_dead, &pending_ephemerons, &mut cleared) };

            Self::mark_heap_after_finalize(
                &mut tracer,
                &resurrecting_dead,
                &non_resurrecting_dead,
                &pending_ephemerons,
            );
        }

        let has_weak_dead = !pending_ephemerons.is_empty();

        // SAFETY: `non_resurrecting_dead` and `resurrecting_dead` together cover every unmarked
        // strong box in `old` and `strongs`, and all heap vectors contain valid allocations.
        unsafe {
            Self::fused_sweep(
                &non_resurrecting_dead,
                &resurrecting_dead,
                ran_resurrecting_pass,
                has_weak_dead,
                &mut gc.strongs,
                (!young_only).then_some(&mut gc.old_strongs),
                &mut gc.weaks,
                (!young_only).then_some(&mut gc.old_weaks),
                &mut gc.runtime.bytes_allocated,
                &mut gc.arena,
                tight_raw_trim,
            );
        }

        non_resurrecting_dead.clear();
        resurrecting_dead.clear();
        pending_ephemerons.clear();
        gc.mark_stack = tracer.into_vec();
        gc.non_resurrecting_dead = non_resurrecting_dead;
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

        gc.old_strongs.append(&mut gc.strongs);
        if !young_only {
            if gc.old_strongs.capacity() > gc.old_strongs.len().saturating_mul(2).max(4096) {
                gc.old_strongs.shrink_to_fit();
            }
            if gc.old_weaks.capacity() > gc.old_weaks.len().saturating_mul(2).max(256) {
                gc.old_weaks.shrink_to_fit();
            }
            let live = gc.runtime.bytes_allocated;
            if live > gc.config.major_threshold / 100 * gc.config.used_space_percentage
                || live < gc.config.major_threshold / 4
            {
                gc.config.major_threshold = (live / gc.config.used_space_percentage)
                    .saturating_mul(100)
                    .max(INITIAL_MAJOR_THRESHOLD);
            }
        }
        gc.config.threshold = gc
            .config
            .major_threshold
            .min(gc.runtime.bytes_allocated.saturating_add(NURSERY_CAPACITY));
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

    fn trace_non_roots(gc: &BoaGc, old: &[GcErasedPointer], ephemerons: Ephemerons<'_>) {
        // Count all the handles located in GC heap.
        // Then, we can find whether there is a reference from other places, and they are the roots.
        // In a minor collection, incoming strong references from unscanned
        // old objects contribute to the root count of their young targets.
        for slice in [old, gc.strongs.as_slice()] {
            for &node in slice {
                // SAFETY: node must be valid as this phase cannot drop any node.
                let trace_non_roots_fn = unsafe { node.as_ref() }.trace_non_roots_fn();

                // SAFETY: The function pointer is appropriate for this node type because we extract it from its VTable.
                unsafe {
                    trace_non_roots_fn(node);
                }
            }
        }

        // The values of the ephemerons that this collection skips count as references from
        // outside the heap (I7).
        for eph in ephemerons.iter() {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let eph_ref = unsafe { eph.as_ref() };
            eph_ref.trace_non_roots();
        }
    }

    /// Walk the heap and mark any nodes deemed reachable, partitioning unreachable strong boxes
    /// into `non_resurrecting_dead` and `resurrecting_dead` and unreachable/key-dead ephemerons
    /// into `pending_ephemerons`.
    fn mark_heap(
        tracer: &mut Tracer,
        old: &[GcErasedPointer],
        strongs: &[GcErasedPointer],
        ephemerons: Ephemerons<'_>,
        non_resurrecting_dead: &mut Vec<GcErasedPointer>,
        resurrecting_dead: &mut Vec<GcErasedPointer>,
        pending_ephemerons: &mut Vec<EphemeronPointer>,
    ) {
        // === Preliminary mark phase ===
        //
        roots::enqueue(tracer);
        // SAFETY: the active root areas contain live handles.
        unsafe { tracer.trace_until_empty() };

        // 0. Get the naive list of possibly dead nodes.
        let mut marked_after_dead = false;
        for slice in [old, strongs] {
            for &node in slice {
                // SAFETY: node must be valid as this phase cannot drop any node.
                let node_ref = unsafe { node.as_ref() };
                if node_ref.is_marked() {
                    continue;
                }
                if node_ref.is_rooted() {
                    if !non_resurrecting_dead.is_empty() || !resurrecting_dead.is_empty() {
                        marked_after_dead = true;
                    }
                    tracer.enqueue(node);

                    // SAFETY: all nodes must be valid as this phase cannot drop any node.
                    unsafe {
                        tracer.trace_until_empty();
                    }
                } else if node_ref.vtable.can_resurrect() {
                    resurrecting_dead.push(node);
                } else {
                    non_resurrecting_dead.push(node);
                }
            }
        }

        // 0.1. Early return if there are no ephemerons in the GC
        if ephemerons.is_empty() {
            if marked_after_dead {
                non_resurrecting_dead.retain(|node| {
                    // SAFETY: node must be valid as this phase cannot drop any node.
                    unsafe { !node.as_ref().is_marked() }
                });
                resurrecting_dead.retain(|node| {
                    // SAFETY: node must be valid as this phase cannot drop any node.
                    unsafe { !node.as_ref().is_marked() }
                });
            }
            return;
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
            if !header.is_marked() && header.is_rooted() {
                header.mark_and_reset_non_root_count();
            }
            // SAFETY: the garbage collector ensures `eph_ref` always points to valid data.
            if unsafe { !eph_ref.trace(tracer) } {
                pending_ephemerons.push(*eph);
            }

            // SAFETY: all nodes must be valid as this phase cannot drop any node.
            unsafe {
                tracer.trace_until_empty();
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

                // SAFETY: all nodes must be valid as this phase cannot drop any node.
                unsafe {
                    tracer.trace_until_empty();
                }

                is_key_marked
            });

            if previous_len == pending_ephemerons.len() {
                break;
            }

            previous_len = pending_ephemerons.len();
        }

        // 3. The remaining list should contain the ephemerons that are either unreachable or its key
        // is dead. Cleanup the strong pointers since this procedure could have marked some more strong
        // pointers.
        non_resurrecting_dead.retain(|node| {
            // SAFETY: node must be valid as this phase cannot drop any node.
            unsafe { !node.as_ref().is_marked() }
        });
        resurrecting_dead.retain(|node| {
            // SAFETY: node must be valid as this phase cannot drop any node.
            unsafe { !node.as_ref().is_marked() }
        });
    }

    /// Re-mark any previously unreachable nodes that were resurrected by `Finalize::finalize`.
    ///
    /// Live ephemerons were already traced in `mark_heap`, and every ephemeron in `weak_dead`
    /// already had its key/value cleared by `finalize_and_clear`, so only root checks on
    /// `resurrecting_dead`, `non_resurrecting_dead`, and `weak_dead` (plus active root areas) can
    /// mark additional nodes.
    fn mark_heap_after_finalize(
        tracer: &mut Tracer,
        resurrecting_dead: &[GcErasedPointer],
        non_resurrecting_dead: &[GcErasedPointer],
        weak_dead: &[EphemeronPointer],
    ) {
        roots::enqueue(tracer);
        // SAFETY: the active root areas contain live handles.
        unsafe { tracer.trace_until_empty() };

        for slice in [resurrecting_dead, non_resurrecting_dead] {
            for &node in slice {
                // SAFETY: node must be valid as this phase cannot drop any node.
                let node_ref = unsafe { node.as_ref() };
                if !node_ref.is_marked() && node_ref.is_rooted() {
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
            if !header.is_marked() && header.is_rooted() {
                header.mark_and_reset_non_root_count();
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

    #[inline]
    unsafe fn drop_dead_values(
        non_resurrecting_dead: &[GcErasedPointer],
        resurrecting_dead: &[GcErasedPointer],
        ran_resurrecting_pass: bool,
    ) {
        // Pass 1a: finalize children's refcounts and drop non-GC resources of every dead
        // non-resurrecting value in one call while keeping every `GcBox` header valid.
        if !non_resurrecting_dead.is_empty() {
            if ran_resurrecting_pass {
                for &node in non_resurrecting_dead {
                    // SAFETY: Every pointer is valid and no box memory is freed until Pass 2.
                    let node_ref = unsafe { node.as_ref() };
                    if !node_ref.is_marked() {
                        let finalize_and_drop_fn = node_ref.vtable.finalize_and_drop_fn();
                        // SAFETY: Function pointer matches `node`'s concrete `GcBox<T>`, and `!finalizer_safe()`.
                        unsafe { finalize_and_drop_fn(node) };
                    }
                }
            } else {
                for &node in non_resurrecting_dead {
                    // SAFETY: Caller guarantees every pointer is an unmarked, initialized,
                    // non-resurrecting allocation, and no box memory is freed until Pass 2.
                    let node_ref = unsafe { node.as_ref() };
                    debug_assert!(!node_ref.is_marked());
                    let finalize_and_drop_fn = node_ref.vtable.finalize_and_drop_fn();
                    // SAFETY: Function pointer matches `node`'s concrete `GcBox<T>`, and `!finalizer_safe()`.
                    unsafe { finalize_and_drop_fn(node) };
                }
            }
        }

        // Pass 1b: drop non-GC resources of every dead resurrecting value (already finalized in
        // `Self::finalize`) while keeping `GcBox` headers valid until Pass 2.
        for &node in resurrecting_dead {
            // SAFETY: Every pointer is valid and no box memory is freed until Pass 2.
            let node_ref = unsafe { node.as_ref() };
            if !node_ref.is_marked() {
                let drop_value_fn = node_ref.vtable.drop_value_fn();
                // SAFETY: `node` was already finalized and `!finalizer_safe()`.
                unsafe { drop_value_fn(node) };
            }
        }
    }

    /// Unified sweep phase.
    ///
    /// Pass 1 finalizes and drops every still-unmarked value in `non_resurrecting_dead` (in one
    /// fused indirect call per object) and drops every still-unmarked value in `resurrecting_dead`
    /// (already finalized in [`Self::finalize`]), while keeping all `GcBox` headers valid so
    /// refcount decrements remain sound.
    ///
    /// Pass 2 compacts the survivor vectors and releases every unmarked box's storage inline via
    /// [`ReleaseStrategy`] with zero indirect calls for arena and extended boxes.
    ///
    /// # Safety
    ///
    /// - `non_resurrecting_dead` and `resurrecting_dead` must contain only valid pointers
    ///   belonging to `old` or `strong`, and together must include every unmarked strong box.
    /// - Every box in `resurrecting_dead` must already have been finalized by [`Self::finalize`].
    /// - If `!has_weak_dead`, every ephemeron in `weak` and `old_weak` must be marked.
    #[allow(clippy::too_many_arguments)]
    unsafe fn fused_sweep(
        non_resurrecting_dead: &[GcErasedPointer],
        resurrecting_dead: &[GcErasedPointer],
        ran_resurrecting_pass: bool,
        has_weak_dead: bool,
        strong: &mut Vec<GcErasedPointer>,
        old: Option<&mut Vec<GcErasedPointer>>,
        weak: &mut Vec<EphemeronPointer>,
        old_weak: Option<&mut Vec<EphemeronPointer>>,
        total_allocated: &mut usize,
        arena: &mut Arena,
        tight_raw_trim: bool,
    ) {
        let _guard = DropGuard::new();

        // SAFETY: Forwarded to caller's contract, and `DropGuard` is active (`!finalizer_safe()`).
        unsafe {
            Self::drop_dead_values(
                non_resurrecting_dead,
                resurrecting_dead,
                ran_resurrecting_pass,
            );
        }

        // Pass 2: compact survivor vectors and release box storage with zero value destructors.
        let has_strong_dead = !non_resurrecting_dead.is_empty() || !resurrecting_dead.is_empty();
        let mut freed_bytes = 0usize;
        if has_strong_dead {
            let mut batch = ReleaseBatch::new();

            for strong in old.into_iter().chain([strong]) {
                strong.retain(|node| {
                    // SAFETY: Every box's header and vtable are still valid until released below.
                    let node_ref = unsafe { node.as_ref() };
                    if node_ref.is_marked() {
                        debug_assert_eq!(node_ref.header.non_root_count(), 0);
                        true
                    } else {
                        let vtable = node_ref.vtable;
                        freed_bytes += vtable.size();
                        match vtable.release_strategy() {
                            ReleaseStrategy::Arena => {
                                // SAFETY: `node`'s value was dropped in Pass 1 and it sits in `arena`.
                                unsafe { batch.release(arena, *node) };
                            }
                            ReleaseStrategy::Extended { owner_offset } => {
                                // SAFETY: `node` is an extended arena box whose value was dropped in Pass 1.
                                match unsafe { trailing::release_dropped_head(*node, owner_offset) }
                                {
                                    DropStorage::Release => {
                                        // SAFETY: Both box head and trailing lease are gone.
                                        unsafe { batch.release(arena, *node) };
                                    }
                                    DropStorage::Leased => arena.defer_box_release(),
                                    DropStorage::Boxed => unreachable!(),
                                }
                            }
                            ReleaseStrategy::Boxed(dealloc) => {
                                // SAFETY: `node`'s value was dropped in Pass 1; free box memory only.
                                unsafe { dealloc(*node) };
                            }
                        }
                        false
                    }
                });
            }
            // SAFETY: All buffered slots belong to `arena`.
            unsafe { batch.flush(arena) };
        } else {
            #[cfg(debug_assertions)]
            for strong in old.into_iter().chain([strong]) {
                for &node in strong.iter() {
                    // SAFETY: Every box in the heap vectors is live when no strong boxes died.
                    let node_ref = unsafe { node.as_ref() };
                    debug_assert!(node_ref.is_marked());
                    debug_assert_eq!(node_ref.header.non_root_count(), 0);
                }
            }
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
                    if header.is_marked() {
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
                    debug_assert!(header.is_marked());
                    debug_assert_eq!(header.non_root_count(), 0);
                }
            }
        }

        *total_allocated -= freed_bytes;

        // A10: return trimmed raw slots from the cache to the arena so empty chunks can unmap.
        raw::trim_after_collection(arena, tight_raw_trim);
    }

    /// # Safety
    /// The node is a live allocation from this collector, unreachable by any reader.
    #[inline]
    unsafe fn drop_strong(arena: &mut Arena, batch: &mut ReleaseBatch, node: GcErasedPointer) {
        // SAFETY: The caller guarantees the node and its vtable are still live.
        let drop_fn = unsafe { node.as_ref() }.drop_fn();
        // SAFETY: Forwarded to caller's contract.
        unsafe { Self::drop_strong_with_fn(arena, batch, node, drop_fn) };
    }

    /// # Safety
    /// The node is a live allocation from this collector, unreachable by any reader, and
    /// `drop_fn` matches its vtable.
    #[inline]
    unsafe fn drop_strong_with_fn(
        arena: &mut Arena,
        batch: &mut ReleaseBatch,
        node: GcErasedPointer,
        drop_fn: internals::DropFn,
    ) {
        // SAFETY: The vtable function drops the type installed in this node.
        match unsafe { drop_fn(node) } {
            DropStorage::Boxed => {}
            DropStorage::Release => {
                // SAFETY: Both the GC box and any trailing storage are gone.
                unsafe { batch.release(arena, node) };
            }
            DropStorage::Leased => arena.defer_box_release(),
        }
    }

    // Clean up the heap when BoaGc is dropped
    fn dump(gc: &mut BoaGc) {
        if Self::has_external_handles(gc) {
            // A handle outside the heap outlives it: for example, a `Context` kept in a
            // thread-local that is destroyed after `BOA_GC`. Its `Gc` and `Ephemeron` handles
            // still drop later, and each drop writes the reference count in its box. So the heap
            // is leaked whole: no box, ephemeron or weak map is dropped or freed, and the arena's
            // chunks stay mapped. Those later drops then touch only boxes that are still
            // allocated. Each remaining drop only changes counts, since nothing collects anymore.
            mem::forget(mem::take(&mut gc.arena));
            mem::forget(mem::take(&mut gc.strongs));
            mem::forget(mem::take(&mut gc.old_strongs));
            mem::forget(mem::take(&mut gc.weaks));
            mem::forget(mem::take(&mut gc.old_weaks));
            mem::forget(mem::take(&mut gc.weak_maps));
            raw::heap_is_gone();
            return;
        }

        // Weak maps have to be dropped first, since the process dereferences GcBoxes.
        // This can be done without initializing a dropguard since no GcBox's are being dropped.
        for node in mem::take(&mut gc.weak_maps).into_iter().flatten() {
            // SAFETY:
            // The `Allocator` must always ensure its start node is a valid, non-null pointer that
            // was allocated by `Box::from_raw(Box::new(..))`.
            let _unmarked_node = unsafe { Box::from_raw(node.as_ptr()) };
        }

        // Not initializing a dropguard since this should only be invoked when BOA_GC is being dropped.
        let _guard = DropGuard::new();
        let mut batch = ReleaseBatch::new();

        for node in mem::take(&mut gc.old_strongs)
            .into_iter()
            .chain(mem::take(&mut gc.strongs))
        {
            // SAFETY: Both heap vectors contain valid allocations, and the heap is shutting down.
            unsafe { Self::drop_strong(&mut gc.arena, &mut batch, node) };
        }
        // SAFETY: All buffered slots belong to `gc.arena`.
        unsafe { batch.flush(&mut gc.arena) };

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
    /// Whether a box or an ephemeron of the heap has a handle outside the heap. Counts the handles
    /// inside the heap as a full collection does, and compares them with the reference counts.
    fn has_external_handles(gc: &BoaGc) -> bool {
        // Old boxes and ephemerons keep their marks between full collections, and a mark hides
        // the count. Clear them, as a full collection does.
        for node in &gc.old_strongs {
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
        Self::trace_non_roots(gc, &gc.old_strongs, ephemerons);
        gc.old_strongs
            .iter()
            .chain(&gc.strongs)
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

        if gc.runtime.bytes_allocated > 0 {
            Collector::collect(&mut gc, false, true);
        }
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
        if gc.runtime.bytes_allocated > 0 {
            Collector::collect(&mut gc, false, true);
        }
        gc.old_strongs.shrink_to_fit();
        gc.old_weaks.shrink_to_fit();
        gc.mark_stack.shrink_to_fit();
        gc.non_resurrecting_dead.shrink_to_fit();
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
