//! Untraced memory from the collector's arena, for an owner outside the collector that frees it
//! itself, such as the property values of an object. A small block of `malloc` stays in the
//! system allocator's zone after it is freed, and such zones are not given back to the system.
//! Raw slots instead live in the arena's pages, which go back with their chunks. See A10 in
//! `arena`.

use std::{cell::Cell, ptr::NonNull};

use crate::{
    arena::{self, Arena, CLASSES, ReleaseBatch, Slot},
    with_gc,
};

/// The largest size that [`allocate`] serves, in bytes.
pub const MAX_BYTES: usize = arena::MAX_RAW_SIZE;

/// The slots that a cache miss takes from the arena at once.
const BATCH: usize = 64;

/// The bytes of free slots of each class that the cache keeps after a forced collection.
const KEEP_BYTES_FORCE: usize = 8 * 1024;

/// The bytes of free slots of each class that the cache keeps after an automatic collection,
/// avoiding trim/refill churn for short-lived `ObjectStorage` blocks between nurseries.
const KEEP_BYTES_AUTO: usize = 16 * 1024 * 1024;

/// Free raw slots of this thread, by class (A10). They are reserved in the arena, so the arena
/// is not needed to hand them out or to take them back, which also works while the collector
/// sweeps and holds the arena. It has no destructor, so it stays usable while the thread's
/// other thread-locals are destroyed.
struct Cache {
    /// The free slots of each class, linked through the slots at `LINK_OFFSET`.
    lists: [Cell<Option<Slot>>; CLASSES],
    /// The length of each list.
    counts: [Cell<usize>; CLASSES],
    /// The bytes reserved from the arena, including slots in the free lists.
    reserved_bytes: Cell<usize>,
    /// Box slots that lost their last lease after the collector dropped their heads.
    deferred_boxes: Cell<Option<Slot>>,
    /// Set when the heap of the thread is gone (A10).
    gone: Cell<bool>,
}

thread_local! {
    static CACHE: Cache = const {
        Cache {
            lists: [const { Cell::new(None) }; CLASSES],
            counts: [const { Cell::new(0) }; CLASSES],
            reserved_bytes: Cell::new(0),
            deferred_boxes: Cell::new(None),
            gone: Cell::new(false),
        }
    };
}

#[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
mod fast_cache {
    use super::Cache;
    use std::{
        cell::OnceCell,
        sync::atomic::{AtomicPtr, AtomicUsize, Ordering},
    };

    // 0 = unclaimed, 1 = transitioning, even non-zero = owning thread's `apple_thread_token()`.
    static OWNER: AtomicUsize = AtomicUsize::new(0);
    static PTR: AtomicPtr<Cache> = AtomicPtr::new(std::ptr::null_mut());

    struct Guard {
        token: usize,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            if OWNER.load(Ordering::Relaxed) == self.token {
                PTR.store(std::ptr::null_mut(), Ordering::Relaxed);
                OWNER.store(0, Ordering::Release);
            }
        }
    }

    thread_local! {
        static UNREGISTER: OnceCell<Guard> = const { OnceCell::new() };
    }

    #[inline]
    pub(super) fn with_cache<R>(f: impl FnOnce(&Cache) -> R) -> R {
        let token = crate::apple_thread_token();
        if OWNER.load(Ordering::Relaxed) == token {
            let ptr = PTR.load(Ordering::Relaxed);
            // SAFETY: `OWNER == token` guarantees this is the owning thread and its `UNREGISTER`
            // guard has not been dropped yet, so `CACHE` is alive at `ptr`.
            return f(unsafe { &*ptr });
        }
        with_cache_slow(token, f)
    }

    #[cold]
    #[inline(never)]
    fn with_cache_slow<R>(token: usize, f: impl FnOnce(&Cache) -> R) -> R {
        super::CACHE.with(|cache| {
            if OWNER.load(Ordering::Relaxed) == 0 {
                // Only claim if `UNREGISTER` is still accessible (not torn down during thread exit).
                let _ = UNREGISTER.try_with(|cell| {
                    if cell.get().is_none()
                        && OWNER
                            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
                            .is_ok()
                    {
                        PTR.store(std::ptr::from_ref(cache).cast_mut(), Ordering::Relaxed);
                        cell.get_or_init(|| Guard { token });
                        OWNER.store(token, Ordering::Release);
                    }
                });
            }
            f(cache)
        })
    }
}

#[inline]
fn with_cache<R>(f: impl FnOnce(&Cache) -> R) -> R {
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    {
        fast_cache::with_cache(f)
    }
    #[cfg(not(all(target_vendor = "apple", target_arch = "aarch64", not(miri))))]
    {
        CACHE.with(f)
    }
}

/// The size of the slot that [`allocate`] returns for `bytes`. The owner may use all of it.
#[must_use]
#[inline]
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
    with_cache(|cache| {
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
    with_gc(|gc| {
        let mut gc = gc
            .try_borrow_mut()
            .expect("raw memory was requested while the collector runs");
        let slot = gc.arena.reserve_raw(class);
        let mut head = cache.lists[class].get();
        for _ in 1..BATCH {
            let spare = gc.arena.reserve_raw(class);
            // SAFETY: Nothing else uses the slot, and a raw slot has room for the link.
            unsafe { arena::set_next_free(spare, head) };
            head = Some(spare);
        }
        cache.lists[class].set(head);
        cache.counts[class].set(cache.counts[class].get() + (BATCH - 1));
        cache
            .reserved_bytes
            .set(cache.reserved_bytes.get() + BATCH * class * arena::BOX_ALIGNMENT);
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
    with_cache(|cache| {
        // A10: after the heap is gone, the slot stays in the cache, in a chunk that stays mapped.
        push(cache, class, slot);
    });
}

#[inline]
fn push(cache: &Cache, class: usize, slot: Slot) {
    // SAFETY: Nothing else uses the slot, and a raw slot has room for the link
    // (`Arena::raw_class`).
    unsafe { arena::set_next_free(slot, cache.lists[class].get()) };
    cache.lists[class].set(Some(slot));
    cache.counts[class].set(cache.counts[class].get() + 1);
}

/// Queues a box slot for release, including when called during sweep.
pub(crate) unsafe fn defer_box_release(slot: Slot) {
    with_cache(|cache| {
        if !cache.gone.get() {
            // SAFETY: Both the box and its trailing storage are dead.
            unsafe { arena::set_next_free(slot, cache.deferred_boxes.get()) };
            cache.deferred_boxes.set(Some(slot));
        }
    });
}

/// Releases the cached slots beyond `keep` bytes of each class into the arena (A10). The collector
/// calls it after each sweep with the arena it holds.
pub(crate) fn trim(arena: &mut Arena, keep: usize) {
    with_cache(|cache| {
        let mut batch = ReleaseBatch::new();
        let mut deferred = cache.deferred_boxes.take();
        while let Some(slot) = deferred {
            // SAFETY: The deferred queue contains unused box slots and owns their links.
            unsafe {
                deferred = arena::next_free(slot);
                batch.release_deferred_box(arena, slot);
            }
        }
        for class in 1..CLASSES {
            let max_keep = keep / (class * arena::BOX_ALIGNMENT);
            let mut count = cache.counts[class].get();
            if count <= max_keep {
                continue;
            }
            cache.reserved_bytes.set(
                cache.reserved_bytes.get() - (count - max_keep) * class * arena::BOX_ALIGNMENT,
            );
            let mut head = cache.lists[class].get();
            while count > max_keep {
                let slot = head.expect("the count matches the list");
                // SAFETY: A slot in the cache is free and holds its link.
                head = unsafe { arena::next_free(slot) };
                count -= 1;
                // SAFETY: The slot came from this arena (`refill`), and the cache held it once.
                unsafe { batch.release_raw(arena, slot) };
            }
            cache.lists[class].set(head);
            cache.counts[class].set(count);
        }
        // SAFETY: All buffered slots belong to `arena`.
        unsafe { batch.flush(arena) };
    });
}

/// Trims the cache to what it keeps between collections.
pub(crate) fn trim_after_collection(arena: &mut Arena, tight: bool) {
    trim(
        arena,
        if tight {
            KEEP_BYTES_FORCE
        } else {
            KEEP_BYTES_AUTO
        },
    );
}

/// The bytes of the slots that owners hold.
pub(crate) fn bytes_in_use() -> usize {
    with_cache(|cache| {
        let free = cache
            .counts
            .iter()
            .enumerate()
            .map(|(class, count)| count.get() * class * arena::BOX_ALIGNMENT)
            .sum::<usize>();
        cache.reserved_bytes.get() - free
    })
}

/// Marks the heap of the thread as gone (A10): a cache miss then panics.
pub(crate) fn heap_is_gone() {
    with_cache(|cache| cache.gone.set(true));
}
