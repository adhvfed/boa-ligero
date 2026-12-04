//! Untraced memory from the collector's arena, for an owner outside the collector that frees it
//! itself, such as the property values of an object. A small block of `malloc` stays in the
//! system allocator's zone after it is freed, and such zones are not given back to the system.
//! Raw slots instead live in the arena's pages, which go back with their chunks. See A10 in
//! `arena`.

use std::{cell::Cell, ptr::NonNull};

use crate::{
    BOA_GC,
    arena::{self, Arena, CLASSES, Slot},
};

/// The largest size that [`allocate`] serves, in bytes.
pub const MAX_BYTES: usize = arena::MAX_RAW_SIZE;

/// The slots that a cache miss takes from the arena at once.
const BATCH: usize = 16;

/// The bytes of free slots of each class that the cache keeps after a collection.
const KEEP_BYTES: usize = 8 * 1024;

/// Free raw slots of this thread, by class (A10). They are reserved in the arena, so the arena
/// is not needed to hand them out or to take them back, which also works while the collector
/// sweeps and holds the arena. It has no destructor, so it stays usable while the thread's
/// other thread-locals are destroyed.
struct Cache {
    /// The free slots of each class, linked through the slots at `LINK_OFFSET`.
    lists: [Cell<Option<Slot>>; CLASSES],
    /// The length of each list.
    counts: [Cell<usize>; CLASSES],
    /// The bytes of the slots that owners hold, for [`crate::stats`].
    in_use: Cell<usize>,
    /// Set when the heap of the thread is gone (A10).
    gone: Cell<bool>,
}

thread_local! {
    static CACHE: Cache = const {
        Cache {
            lists: [const { Cell::new(None) }; CLASSES],
            counts: [const { Cell::new(0) }; CLASSES],
            in_use: Cell::new(0),
            gone: Cell::new(false),
        }
    };
}

/// The size of the slot that [`allocate`] returns for `bytes`. The owner may use all of it.
#[must_use]
pub const fn slot_size(bytes: usize) -> usize {
    Arena::raw_class(bytes) * arena::BOX_ALIGNMENT
}

/// Returns uninitialized memory of [`slot_size`]`(bytes)` bytes, aligned to 8. It never starts a
/// collection, so it is safe while a `GcRefCell` is borrowed.
///
/// # Panics
///
/// If `bytes` is 0 or larger than [`MAX_BYTES`], or after the collector of this thread was
/// dropped at the end of the thread.
#[must_use]
#[inline]
pub fn allocate(bytes: usize) -> NonNull<u8> {
    debug_assert!(
        bytes > 0 && bytes <= MAX_BYTES,
        "a raw slot holds 1 to {MAX_BYTES} bytes"
    );
    let class = Arena::raw_class(bytes);
    CACHE.with(|cache| {
        cache
            .in_use
            .set(cache.in_use.get() + class * arena::BOX_ALIGNMENT);
        if let Some(slot) = cache.lists[class].get() {
            // SAFETY: A slot in the cache is free and holds its link.
            cache.lists[class].set(unsafe { arena::next_free(slot) });
            cache.counts[class].set(cache.counts[class].get() - 1);
            slot
        } else {
            refill(cache, class)
        }
    })
}

/// Takes a batch of slots of a class from the arena, and returns one of them.
#[cold]
#[inline(never)]
fn refill(cache: &Cache, class: usize) -> Slot {
    assert!(
        !cache.gone.get(),
        "raw memory was requested after the collector of this thread was dropped"
    );
    BOA_GC.with(|gc| {
        let mut gc = gc
            .try_borrow_mut()
            .expect("raw memory was requested while the collector runs");
        let slot = gc.arena.reserve_raw(class);
        for _ in 1..BATCH {
            let spare = gc.arena.reserve_raw(class);
            push(cache, class, spare);
        }
        slot
    })
}

/// Gives back memory from [`allocate`].
///
/// # Safety
///
/// `slot` must come from [`allocate`] on this thread with the same `bytes`, and nothing may use
/// it afterwards. Each slot is given back once.
#[inline]
pub unsafe fn deallocate(slot: NonNull<u8>, bytes: usize) {
    let class = Arena::raw_class(bytes);
    CACHE.with(|cache| {
        cache
            .in_use
            .set(cache.in_use.get() - class * arena::BOX_ALIGNMENT);
        // A10: after the heap is gone, the slot stays in the cache, in a chunk that stays mapped.
        push(cache, class, slot);
    });
}

fn push(cache: &Cache, class: usize, slot: Slot) {
    // SAFETY: Nothing else uses the slot, and a raw slot has room for the link
    // (`Arena::raw_class`).
    unsafe { arena::set_next_free(slot, cache.lists[class].get()) };
    cache.lists[class].set(Some(slot));
    cache.counts[class].set(cache.counts[class].get() + 1);
}

/// Releases the cached slots beyond `keep` bytes of each class into the arena (A10). The collector
/// calls it after each sweep with the arena it holds.
pub(crate) fn trim(arena: &mut Arena, keep: usize) {
    CACHE.with(|cache| {
        for class in 1..CLASSES {
            while cache.counts[class].get() * class * arena::BOX_ALIGNMENT > keep {
                let slot = cache.lists[class]
                    .get()
                    .expect("the count matches the list");
                // SAFETY: A slot in the cache is free and holds its link.
                cache.lists[class].set(unsafe { arena::next_free(slot) });
                cache.counts[class].set(cache.counts[class].get() - 1);
                // SAFETY: The slot came from this arena (`refill`), and the cache held it once.
                unsafe { arena.release_raw(slot) };
            }
        }
    });
}

/// Trims the cache to what it keeps between collections.
pub(crate) fn trim_after_collection(arena: &mut Arena) {
    trim(arena, KEEP_BYTES);
}

/// The bytes of the slots that owners hold.
pub(crate) fn bytes_in_use() -> usize {
    CACHE.with(|cache| cache.in_use.get())
}

/// Marks the heap of the thread as gone (A10): a cache miss then panics.
pub(crate) fn heap_is_gone() {
    CACHE.with(|cache| cache.gone.set(true));
}
