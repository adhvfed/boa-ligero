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
mod pointers;
mod roots;
#[cfg(feature = "gc-stress")]
mod stress;
mod trace;

pub(crate) mod internals;

use arena::Arena;
use internals::{EphemeronBox, ErasedEphemeronBox, ErasedWeakMapBox, WeakMapBox};
use pointers::{NonTraceable, RawWeakMap};
use std::{
    cell::{Cell, RefCell},
    mem,
    ptr::NonNull,
};

pub use crate::trace::{Finalize, Trace, Tracer};
pub use boa_macros::{Finalize, Trace};
pub use cell::{GcRef, GcRefCell, GcRefMut};
pub use internals::GcBox;
pub use pointers::{Ephemeron, Gc, GcErased, WeakGc, WeakMap};
pub use roots::with_roots;

type GcErasedPointer = NonNull<GcBox<NonTraceable>>;
type EphemeronPointer = NonNull<dyn ErasedEphemeronBox>;
type ErasedWeakMapBoxPointer = NonNull<dyn ErasedWeakMapBox>;

// Thread-local access on Apple targets calls dyld. A process-wide zero count
// lets reference-counted handles skip that call outside collection.
#[cfg(target_vendor = "apple")]
static ACTIVE_SWEEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local!(static GC_DROPPING: Cell<bool> = const { Cell::new(false) });
thread_local!(static BOA_GC: RefCell<BoaGc> = RefCell::new( BoaGc {
    config: GcConfig::default(),
    runtime: GcRuntimeData::default(),
    #[cfg(feature = "gc-stress")]
    stress: stress::Stress::from_env(),
    arena: Arena::default(),
    strongs: Vec::default(),
    old_strongs: Vec::default(),
    weaks: Vec::default(),
    weak_maps: Vec::default(),
}));

const NURSERY_CAPACITY: usize = 8 * 1024 * 1024;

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
            major_threshold: 4 * NURSERY_CAPACITY,
            used_space_percentage: 70,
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
    weaks: Vec<EphemeronPointer>,
    weak_maps: Vec<ErasedWeakMapBoxPointer>,
}

impl Drop for BoaGc {
    fn drop(&mut self) {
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
        #[cfg(target_vendor = "apple")]
        ACTIVE_SWEEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        GC_DROPPING.with(|dropping| dropping.set(true));
        Self
    }
}

impl Drop for DropGuard {
    fn drop(&mut self) {
        GC_DROPPING.with(|dropping| dropping.set(false));
        #[cfg(target_vendor = "apple")]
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
    /// Bytes currently held by live GC allocations.
    pub bytes_allocated: usize,
    /// Allocation high-water mark that triggers the next collection.
    pub threshold: usize,
}

/// Read this thread's collector state.
#[must_use]
pub fn stats() -> GcStats {
    BOA_GC.with(|gc| {
        let gc = gc.borrow();
        GcStats {
            collections: gc.runtime.collections,
            bytes_allocated: gc.runtime.bytes_allocated,
            threshold: gc.config.threshold,
        }
    })
}

/// Returns `true` if it is safe for a type to run [`Finalize::finalize`].
#[must_use]
#[inline]
pub fn finalizer_safe() -> bool {
    // The sweep counter tracks this thread's own increment in the atomic
    // modification order. Other threads' increments can only force a TLS
    // check, which remains authoritative for the current thread.
    #[cfg(target_vendor = "apple")]
    if ACTIVE_SWEEPS.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return true;
    }
    finalizer_safe_during_collection()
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
    /// Allocate a new garbage collected value to the Garbage Collector's heap.
    fn alloc_gc<T: Trace>(mut value: GcBox<T>) -> NonNull<GcBox<T>> {
        let element_size = size_of_val::<GcBox<T>>(&value);
        BOA_GC.with(|st| {
            let mut gc = st.borrow_mut();

            Self::manage_state(&mut gc);
            let ptr = if Arena::fits::<T>()
                && let Some(ptr) = gc.arena.reserve::<T>()
            {
                value.vtable = internals::arena_vtable_of::<T>();
                // SAFETY: The reservation is aligned, uninitialized and exclusive.
                unsafe { ptr.write(value) };
                ptr
            } else {
                NonNull::new(Box::into_raw(Box::new(value))).expect("Box pointers are non-null")
            };
            let erased = ptr.cast();

            gc.strongs.push(erased);
            gc.runtime.bytes_allocated += element_size;

            ptr
        })
    }

    fn alloc_ephemeron<K: Trace + ?Sized, V: Trace>(
        value: EphemeronBox<K, V>,
    ) -> NonNull<EphemeronBox<K, V>> {
        let element_size = size_of_val::<EphemeronBox<K, V>>(&value);
        BOA_GC.with(|st| {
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
        let weak_map = WeakMap {
            inner: Gc::new(GcRefCell::new(RawWeakMap::new())),
        };
        let weak = WeakGc::new(&weak_map.inner);

        BOA_GC.with(|st| {
            let mut gc = st.borrow_mut();

            let weak_box = WeakMapBox { map: weak };

            // Safety: value cannot be a null pointer, since `Box` cannot return null pointers.
            let ptr = unsafe { NonNull::new_unchecked(Box::into_raw(Box::new(weak_box))) };
            let erased: ErasedWeakMapBoxPointer = ptr;

            gc.weak_maps.push(erased);

            weak_map
        })
    }

    fn manage_state(gc: &mut BoaGc) {
        #[cfg(feature = "gc-stress")]
        if let Some(stress) = &mut gc.stress {
            if let Some(young_only) = stress.on_allocation() {
                Collector::collect(gc, young_only);
            }
            return;
        }

        if gc.runtime.bytes_allocated > gc.config.threshold {
            let young_only = gc.runtime.bytes_allocated <= gc.config.major_threshold;
            Collector::collect(gc, young_only);
        }
    }
}

struct Unreachables {
    strong: Vec<GcErasedPointer>,
    weak: Vec<NonNull<dyn ErasedEphemeronBox>>,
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
    fn collect(gc: &mut BoaGc, young_only: bool) {
        gc.runtime.collections += 1;

        let old = if young_only {
            &[]
        } else {
            // Old objects keep their marks between full collections. Clear
            // them so tracing can count incoming edges and test reachability.
            for node in &gc.old_strongs {
                // SAFETY: All nodes in the old generation are still allocated.
                unsafe { node.as_ref() }.header.unmark();
            }
            gc.old_strongs.as_slice()
        };

        Self::trace_non_roots(gc, old);

        let mut tracer = Tracer::new();

        let unreachables =
            Self::mark_heap::<true>(&mut tracer, old, &gc.strongs, &gc.weaks, &gc.weak_maps);

        assert!(tracer.is_empty(), "The queue should be empty");

        // Only finalize if there are any unreachable nodes.
        if !unreachables.strong.is_empty() || !unreachables.weak.is_empty() {
            // Finalize all the unreachable nodes.
            // SAFETY: All passed pointers are valid, since we won't deallocate until `Self::sweep`.
            unsafe { Self::finalize(&unreachables) };

            // Only previously unmarked objects need a root check after
            // finalization.
            Self::mark_heap::<false>(
                &mut tracer,
                &[],
                &unreachables.strong,
                &gc.weaks,
                &gc.weak_maps,
            );
        }

        // SAFETY: The heap vectors contain only valid allocations.
        unsafe {
            Self::sweep(
                &mut gc.strongs,
                (!young_only).then_some(&mut gc.old_strongs),
                &mut gc.weaks,
                &mut gc.runtime.bytes_allocated,
            );
        }

        // Weak maps have to be cleared after the sweep, since the process dereferences GcBoxes.
        gc.weak_maps.retain(|w| {
            // SAFETY: The caller must ensure the validity of every node of `heap_start`.
            let node_ref = unsafe { w.as_ref() };

            if node_ref.is_live() {
                node_ref.clear_dead_entries();

                true
            } else {
                // SAFETY:
                // The `Allocator` must always ensure its start node is a valid, non-null pointer that
                // was allocated by `Box::from_raw(Box::new(..))`.
                let _unmarked_node = unsafe { Box::from_raw(w.as_ptr()) };

                false
            }
        });

        gc.arena.recycle_empty_pages();
        gc.old_strongs.append(&mut gc.strongs);
        if !young_only {
            gc.old_strongs.shrink_to_fit();
            if gc.runtime.bytes_allocated
                > gc.config.major_threshold / 100 * gc.config.used_space_percentage
            {
                gc.config.major_threshold =
                    gc.runtime.bytes_allocated / gc.config.used_space_percentage * 100;
            }
        }
        gc.config.threshold = gc
            .config
            .major_threshold
            .min(gc.runtime.bytes_allocated.saturating_add(NURSERY_CAPACITY));
        gc.weaks.shrink_to(gc.weaks.len() >> 2);
        gc.weak_maps.shrink_to(gc.weak_maps.len() >> 2);
    }

    fn trace_non_roots(gc: &BoaGc, old: &[GcErasedPointer]) {
        // Count all the handles located in GC heap.
        // Then, we can find whether there is a reference from other places, and they are the roots.
        // In a minor collection, incoming strong references from unscanned
        // old objects contribute to the root count of their young targets.
        for node in old.iter().chain(&gc.strongs) {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let trace_non_roots_fn = unsafe { node.as_ref() }.trace_non_roots_fn();

            // SAFETY: The function pointer is appropriate for this node type because we extract it from it's VTable.
            unsafe {
                trace_non_roots_fn(*node);
            }
        }

        for eph in &gc.weaks {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let eph_ref = unsafe { eph.as_ref() };
            eph_ref.trace_non_roots();
        }
    }

    /// Walk the heap and mark any nodes deemed reachable
    fn mark_heap<const FIND_DEAD: bool>(
        tracer: &mut Tracer,
        old: &[GcErasedPointer],
        strongs: &[GcErasedPointer],
        weaks: &[EphemeronPointer],
        weak_maps: &[ErasedWeakMapBoxPointer],
    ) -> Unreachables {
        // Walk the list, tracing and marking the nodes
        let mut strong_dead = Vec::new();
        let mut pending_ephemerons = Vec::new();

        // === Preliminary mark phase ===
        //
        roots::enqueue(tracer);
        // SAFETY: the active root areas contain live handles.
        unsafe { tracer.trace_until_empty() };

        // 0. Get the naive list of possibly dead nodes.
        for node in old.iter().chain(strongs) {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let node_ref = unsafe { node.as_ref() };
            if node_ref.is_rooted() {
                tracer.enqueue(*node);

                // SAFETY: all nodes must be valid as this phase cannot drop any node.
                unsafe {
                    tracer.trace_until_empty();
                }
            } else if FIND_DEAD && !node_ref.is_marked() {
                strong_dead.push(*node);
            }
        }

        // 0.1. Early return if there are no ephemerons in the GC
        if weaks.is_empty() {
            if FIND_DEAD {
                strong_dead.retain_mut(|node| {
                    // SAFETY: node must be valid as this phase cannot drop any node.
                    unsafe { !node.as_ref().is_marked() }
                });
            }
            return Unreachables {
                strong: strong_dead,
                weak: Vec::new(),
            };
        }

        // === Weak mark phase ===
        //
        //
        // 1. Get the naive list of ephemerons that are supposedly dead or their key is dead and
        // trace all the ephemerons that have roots and their keys are live. Also remove from
        // this list the ephemerons that are marked but their value is dead.
        for eph in weaks {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let eph_ref = unsafe { eph.as_ref() };
            let header = eph_ref.header();
            if header.is_rooted() {
                header.mark();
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

        // 2. Trace all the weak pointers in the live weak maps to make sure they do not get swept.
        for w in weak_maps {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let node_ref = unsafe { w.as_ref() };

            // SAFETY: The garbage collector ensures that all nodes are valid.
            unsafe { node_ref.trace(tracer) };

            // SAFETY: all nodes must be valid as this phase cannot drop any node.
            unsafe {
                tracer.trace_until_empty();
            }
        }

        // 3. Iterate through all pending ephemerons, removing the ones which have been successfully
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

        // 4. The remaining list should contain the ephemerons that are either unreachable or its key
        // is dead. Cleanup the strong pointers since this procedure could have marked some more strong
        // pointers.
        if FIND_DEAD {
            strong_dead.retain_mut(|node| {
                // SAFETY: node must be valid as this phase cannot drop any node.
                unsafe { !node.as_ref().is_marked() }
            });
        }

        Unreachables {
            strong: strong_dead,
            weak: pending_ephemerons,
        }
    }

    /// # Safety
    ///
    /// Passing a `strong` or a `weak` vec with invalid pointers will result in Undefined Behaviour.
    unsafe fn finalize(unreachables: &Unreachables) {
        for &node in &unreachables.strong {
            // SAFETY: The caller must ensure all pointers inside `unreachables.strong` are valid.
            let node_ref = unsafe { node.as_ref() };
            let run_finalizer_fn = node_ref.run_finalizer_fn();

            // SAFETY: The function pointer is appropriate for this node type because we extract it from it's VTable.
            unsafe {
                run_finalizer_fn(node);
            }
        }
        for &node in &unreachables.weak {
            // SAFETY: The caller must ensure all pointers inside `unreachables.weak` are valid.
            let node = unsafe { node.as_ref() };
            node.finalize_and_clear();
        }
    }

    /// # Safety
    ///
    /// - Providing an invalid pointer in the `heap_start` or in any of the headers of each
    ///   node will result in Undefined Behaviour.
    /// - Every pointer must refer to an allocation made by the collector with
    ///   a vtable matching its allocation strategy.
    unsafe fn sweep(
        strong: &mut Vec<GcErasedPointer>,
        old: Option<&mut Vec<GcErasedPointer>>,
        weak: &mut Vec<EphemeronPointer>,
        total_allocated: &mut usize,
    ) {
        let _guard = DropGuard::new();

        for strong in old.into_iter().chain([strong]) {
            strong.retain(|node| {
                // SAFETY: The caller must ensure the validity of every node of `heap_start`.
                let node_ref = unsafe { node.as_ref() };
                if node_ref.is_marked() {
                    // Strong survivors stay marked in the old generation.
                    node_ref.reset_non_root_count();

                    true
                } else {
                    // SAFETY: The algorithm ensures only unmarked/unreachable pointers are dropped.
                    let drop_fn = node_ref.drop_fn();
                    let size = node_ref.size();
                    *total_allocated -= size;

                    // SAFETY: The function pointer is appropriate for this node type because we extract it from it's VTable.
                    unsafe {
                        drop_fn(*node);
                    }

                    false
                }
            });
        }

        weak.retain(|eph| {
            // SAFETY: The caller must ensure the validity of every node of `heap_start`.
            let eph_ref = unsafe { eph.as_ref() };
            let header = eph_ref.header();
            if header.is_marked() {
                header.unmark();
                header.reset_non_root_count();

                true
            } else {
                // SAFETY: The algorithm ensures only unmarked/unreachable pointers are dropped.
                // The caller must ensure all pointers were allocated by `Box::into_raw(Box::new(..))`.
                let unmarked_eph = unsafe { Box::from_raw(eph.as_ptr()) };
                let unallocated_bytes = size_of_val(&*unmarked_eph);
                *total_allocated -= unallocated_bytes;

                false
            }
        });
    }

    // Clean up the heap when BoaGc is dropped
    fn dump(gc: &mut BoaGc) {
        // Weak maps have to be dropped first, since the process dereferences GcBoxes.
        // This can be done without initializing a dropguard since no GcBox's are being dropped.
        for node in mem::take(&mut gc.weak_maps) {
            // SAFETY:
            // The `Allocator` must always ensure its start node is a valid, non-null pointer that
            // was allocated by `Box::from_raw(Box::new(..))`.
            let _unmarked_node = unsafe { Box::from_raw(node.as_ptr()) };
        }

        // Not initializing a dropguard since this should only be invoked when BOA_GC is being dropped.
        let _guard = DropGuard::new();

        for node in mem::take(&mut gc.old_strongs)
            .into_iter()
            .chain(mem::take(&mut gc.strongs))
        {
            // SAFETY: Both heap vectors contain valid collector allocations.
            let drop_fn = unsafe { node.as_ref() }.drop_fn();

            // SAFETY: The function pointer is appropriate for this node type because we extract it from it's VTable.
            unsafe {
                drop_fn(node);
            }
        }

        for node in mem::take(&mut gc.weaks) {
            // SAFETY:
            // The `Allocator` must always ensure its start node is a valid, non-null pointer that
            // was allocated by `Box::from_raw(Box::new(..))`.
            let _unmarked_node = unsafe { Box::from_raw(node.as_ptr()) };
        }
    }
}

/// Forcefully runs a garbage collection of all inaccessible nodes.
pub fn force_collect() {
    BOA_GC.with(|current| {
        let mut gc = current.borrow_mut();

        if gc.runtime.bytes_allocated > 0 {
            Collector::collect(&mut gc, false);
        }
    });
}

#[cfg(test)]
mod test;

/// Returns `true` is any weak maps are currently allocated.
#[cfg(test)]
#[must_use]
pub fn has_weak_maps() -> bool {
    BOA_GC.with(|current| {
        let gc = current.borrow();

        !gc.weak_maps.is_empty()
    })
}
