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
pub mod raw;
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
    old_weaks: Vec::default(),
    remembered_weaks: Vec::default(),
    weak_maps: Vec::default(),
    free_weak_maps: Vec::default(),
    young_weak_maps: Vec::default(),
    weak_maps_to_clear: Vec::default(),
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
    BOA_GC.with(|gc| {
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
            let ptr = if Arena::fits::<T>() {
                let ptr = gc.arena.reserve::<T>();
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
        // The id is reserved first, so that every entry of the map can carry it. Until the map is
        // registered below, its slot is `None`, which every user of `weak_maps` skips.
        let id = BOA_GC.with(|st| {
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

        BOA_GC.with(|st| {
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
    weak: Vec<EphemeronPointer>,
}

/// An entry of a weak map that the collector cleared because its key died.
///
/// It holds addresses only, so it stays valid to use after the ephemeron or its key is freed.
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
    fn collect(gc: &mut BoaGc, young_only: bool) {
        gc.runtime.collections += 1;

        if young_only {
            // I4. Visiting an ephemeron traces its value for non-roots, which counts each edge
            // from the value as an edge inside the heap. Visiting it twice would count an edge
            // twice, and a target that a root still holds could look unreachable. So each
            // ephemeron is visited once: the remembered list holds old ephemerons only (I1), and
            // a key can be set more than once.
            gc.remembered_weaks
                .sort_unstable_by_key(|eph| address_of(*eph));
            gc.remembered_weaks.dedup_by_key(|eph| address_of(*eph));
        } else {
            // A full collection visits every old ephemeron anyway.
            gc.remembered_weaks.clear();
            // Old ephemerons keep their marks between full collections (I1), like old strong
            // boxes. Clear them so tracing can test reachability.
            for eph in &gc.old_weaks {
                // SAFETY: All old ephemerons are still allocated.
                unsafe { eph.as_ref() }.header().unmark();
            }
        }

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

        let ephemerons = Ephemerons {
            old: if young_only {
                &gc.remembered_weaks
            } else {
                &gc.old_weaks
            },
            young: &gc.weaks,
        };

        Self::trace_non_roots(gc, old, ephemerons);

        let mut tracer = Tracer::new();

        let unreachables = Self::mark_heap::<true>(&mut tracer, old, &gc.strongs, ephemerons);

        assert!(tracer.is_empty(), "The queue should be empty");

        let mut cleared = Vec::new();

        // Only finalize if there are any unreachable nodes.
        if !unreachables.strong.is_empty() || !unreachables.weak.is_empty() {
            // Finalize all the unreachable nodes.
            // SAFETY: All passed pointers are valid, since we won't deallocate until `Self::sweep`.
            unsafe { Self::finalize(&unreachables, &mut cleared) };

            // Only previously unmarked objects need a root check after
            // finalization.
            Self::mark_heap::<false>(&mut tracer, &[], &unreachables.strong, ephemerons);
        }

        // SAFETY: The heap vectors contain only valid allocations.
        unsafe {
            Self::sweep(
                &mut gc.strongs,
                (!young_only).then_some(&mut gc.old_strongs),
                &mut gc.weaks,
                (!young_only).then_some(&mut gc.old_weaks),
                &mut gc.runtime.bytes_allocated,
                &mut gc.arena,
            );
        }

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

        gc.remembered_weaks.clear();
        gc.old_weaks.append(&mut gc.weaks);

        gc.old_strongs.append(&mut gc.strongs);
        if !young_only {
            gc.old_strongs.shrink_to_fit();
            gc.old_weaks.shrink_to_fit();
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
        for node in old.iter().chain(&gc.strongs) {
            // SAFETY: node must be valid as this phase cannot drop any node.
            let trace_non_roots_fn = unsafe { node.as_ref() }.trace_non_roots_fn();

            // SAFETY: The function pointer is appropriate for this node type because we extract it from it's VTable.
            unsafe {
                trace_non_roots_fn(*node);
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

    /// Walk the heap and mark any nodes deemed reachable
    fn mark_heap<const FIND_DEAD: bool>(
        tracer: &mut Tracer,
        old: &[GcErasedPointer],
        strongs: &[GcErasedPointer],
        ephemerons: Ephemerons<'_>,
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
        if ephemerons.is_empty() {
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
        //
        // The ephemeron of the weak pointer in each weak map box is marked here too: the box
        // belongs to the collector, so no handle in the heap counts toward that ephemeron, and it
        // is always rooted. An old one keeps its mark (I1).
        for eph in ephemerons.iter() {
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

    /// Runs the finalizers of the unreachable nodes, and clears the unreachable ephemerons and
    /// the ephemerons whose keys died. Records each cleared ephemeron of a weak map in `cleared`.
    ///
    /// # Safety
    ///
    /// Passing a `strong` or a `weak` vec with invalid pointers will result in Undefined Behaviour.
    unsafe fn finalize(unreachables: &Unreachables, cleared: &mut Vec<ClearedEntry>) {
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
        old_weak: Option<&mut Vec<EphemeronPointer>>,
        total_allocated: &mut usize,
        arena: &mut Arena,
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
                    let in_arena = node_ref.vtable.in_arena();
                    *total_allocated -= size;

                    // SAFETY: The function pointer is appropriate for this node type because we extract it from it's VTable.
                    unsafe {
                        drop_fn(*node);
                    }
                    if in_arena {
                        // SAFETY: The value is dropped, the box leaves the heap vectors here,
                        // and it was unmarked, so no live box refers to it (A4 in `arena`).
                        unsafe { arena.release(*node) };
                    }

                    false
                }
            });
        }

        for weak in old_weak.into_iter().chain([weak]) {
            weak.retain(|eph| {
                // SAFETY: The caller must ensure the validity of every node of `heap_start`.
                let eph_ref = unsafe { eph.as_ref() };
                let header = eph_ref.header();
                if header.is_marked() {
                    // Survivors stay marked in the old generation (I1).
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
        // A10: the owners dropped above gave their raw slots to the cache. Most go back to the
        // arena here, so that their pages can be freed.
        raw::trim_after_collection(arena);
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

        for node in mem::take(&mut gc.old_strongs)
            .into_iter()
            .chain(mem::take(&mut gc.strongs))
        {
            // SAFETY: Both heap vectors contain valid collector allocations.
            let node_ref = unsafe { node.as_ref() };
            let drop_fn = node_ref.drop_fn();
            let in_arena = node_ref.vtable.in_arena();

            // SAFETY: The function pointer is appropriate for this node type because we extract it from it's VTable.
            unsafe {
                drop_fn(node);
            }
            if in_arena {
                // SAFETY: The value is dropped, and every box of the heap is dropped here, so
                // no box will refer to it again. The arena then frees its pages.
                unsafe { gc.arena.release(node) };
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
    /// Whether a box or an ephemeron of the heap has a handle outside the heap. Counts the handles
    /// inside the heap as a full collection does, and compares them with the reference counts.
    fn has_external_handles(gc: &BoaGc) -> bool {
        // Old boxes and ephemerons keep their marks between full collections, and a mark hides
        // the count. Clear them, as a full collection does.
        for node in &gc.old_strongs {
            // SAFETY: All boxes of the heap vectors are still allocated.
            unsafe { node.as_ref() }.header.unmark();
        }
        for eph in &gc.old_weaks {
            // SAFETY: All ephemerons of the heap vectors are still allocated.
            unsafe { eph.as_ref() }.header().unmark();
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
    BOA_GC.with(|gc| gc.borrow_mut().remembered_weaks.push(ephemeron));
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
    let arena_bytes = BOA_GC.with(|current| {
        let mut gc = current.borrow_mut();
        if gc.runtime.bytes_allocated > 0 {
            Collector::collect(&mut gc, false);
        }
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
    BOA_GC.with(|current| {
        let mut gc = current.borrow_mut();

        if gc.runtime.bytes_allocated > 0 {
            Collector::collect(&mut gc, true);
        }
    });
}

/// Returns `true` is any weak maps are currently allocated.
#[cfg(test)]
#[must_use]
pub fn has_weak_maps() -> bool {
    BOA_GC.with(|current| {
        let gc = current.borrow();

        gc.weak_maps.iter().any(Option::is_some)
    })
}
