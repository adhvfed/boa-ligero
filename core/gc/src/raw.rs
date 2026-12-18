//! Untraced memory from the collector's arena, for an owner outside the collector that frees it
//! itself, such as the property values of an object. A small block of `malloc` stays in the
//! system allocator's zone after it is freed, and such zones are not given back to the system.
//! Raw slots instead live in the arena's pages, which go back with their chunks. See A10 in
//! `arena`.

use std::{cell::Cell, ptr::NonNull};

use crate::{
    arena::{self, Arena, CLASSES, RawBatch, ReleaseBatch, Slot},
    with_gc,
};

/// The largest size that [`allocate`] serves, in bytes.
pub const MAX_BYTES: usize = arena::MAX_RAW_SIZE;

/// The slots that a cache miss takes from the arena at once.
const BATCH: usize = 256;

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
    /// The length of each free list.
    counts: [Cell<usize>; CLASSES],
    /// Contiguous bump cursor of unlinked spare slots reserved from the arena.
    bump_ptr: [Cell<*mut u8>; CLASSES],
    /// End of each class's contiguous bump slice.
    bump_end: [Cell<*mut u8>; CLASSES],
    /// Total bytes currently held across all free lists and bump slices in this cache.
    cached_bytes: Cell<usize>,
    /// The bytes of the slots that owners hold, for [`crate::stats`].
    in_use: Cell<usize>,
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
            bump_ptr: [const { Cell::new(std::ptr::null_mut()) }; CLASSES],
            bump_end: [const { Cell::new(std::ptr::null_mut()) }; CLASSES],
            cached_bytes: Cell::new(0),
            in_use: Cell::new(0),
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
    #[repr(C)]
    struct FastSlot {
        owner: AtomicUsize,
        ptr: AtomicPtr<Cache>,
    }

    static SLOT: FastSlot = FastSlot {
        owner: AtomicUsize::new(0),
        ptr: AtomicPtr::new(std::ptr::null_mut()),
    };

    struct Guard {
        token: usize,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            if SLOT.owner.load(Ordering::Relaxed) == self.token {
                SLOT.ptr.store(std::ptr::null_mut(), Ordering::Relaxed);
                SLOT.owner.store(0, Ordering::Release);
            }
        }
    }

    thread_local! {
        static UNREGISTER: OnceCell<Guard> = const { OnceCell::new() };
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) fn with_cache<R>(f: impl FnOnce(&Cache) -> R) -> R {
        let token = crate::apple_thread_token();
        if SLOT.owner.load(Ordering::Relaxed) == token {
            let ptr = SLOT.ptr.load(Ordering::Relaxed);
            // SAFETY: `owner == token` guarantees this is the owning thread and its `UNREGISTER`
            // guard has not been dropped yet, so `CACHE` is alive at `ptr`.
            return f(unsafe { &*ptr });
        }
        with_cache_slow(token, f)
    }

    #[cold]
    #[inline(never)]
    fn with_cache_slow<R>(token: usize, f: impl FnOnce(&Cache) -> R) -> R {
        super::CACHE.with(|cache| {
            if SLOT.owner.load(Ordering::Relaxed) == 0 {
                // Only claim if `UNREGISTER` is still accessible (not torn down during thread exit).
                let _ = UNREGISTER.try_with(|cell| {
                    if cell.get().is_none()
                        && SLOT
                            .owner
                            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
                            .is_ok()
                    {
                        SLOT.ptr
                            .store(std::ptr::from_ref(cache).cast_mut(), Ordering::Relaxed);
                        cell.get_or_init(|| Guard { token });
                        SLOT.owner.store(token, Ordering::Release);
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
        // Keep the TLS lookup inline even for larger allocation callbacks.
        CACHE.try_with(f).expect("raw cache has no destructor")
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
/// If `bytes` is 0 or larger than [`MAX_BYTES`], or if a cache miss requires
/// the arena while the collector is running or after it has been dropped.
#[must_use]
#[inline]
pub fn allocate(bytes: usize) -> NonNull<u8> {
    assert!(
        bytes > 0 && bytes <= MAX_BYTES,
        "a raw slot holds 1 to {MAX_BYTES} bytes"
    );
    let class = Arena::raw_class(bytes);
    with_cache(move |cache| {
        let slot_bytes = class * arena::BOX_ALIGNMENT;
        let slot = if let Some(slot) = cache.lists[class].get() {
            // SAFETY: A slot in the cache is free and holds its link.
            let next = unsafe { arena::next_free(slot) };
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if let Some(next_slot) = next {
                crate::prefetch_read(next_slot.as_ptr());
            }
            cache.lists[class].set(next);
            cache.counts[class].set(cache.counts[class].get() - 1);
            cache
                .cached_bytes
                .set(cache.cached_bytes.get() - slot_bytes);
            slot
        } else {
            let ptr = cache.bump_ptr[class].get();
            let end = cache.bump_end[class].get();
            if ptr.addr() < end.addr() {
                // SAFETY: `ptr < end` lies within the bump slice reserved from the arena.
                cache.bump_ptr[class].set(unsafe { ptr.add(slot_bytes) });
                cache
                    .cached_bytes
                    .set(cache.cached_bytes.get() - slot_bytes);
                // SAFETY: `ptr` is non-null and aligned to `BOX_ALIGNMENT`.
                unsafe { NonNull::new_unchecked(ptr) }
            } else {
                refill(cache, class)
            }
        };
        cache.in_use.set(cache.in_use.get() + slot_bytes);
        slot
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
        let slot_bytes = class * arena::BOX_ALIGNMENT;
        match gc.arena.reserve_raw_batch(class, BATCH) {
            RawBatch::Bump {
                first,
                spare_ptr,
                spare_end,
                cached,
            } => {
                if cached > 0 {
                    cache.bump_ptr[class].set(spare_ptr);
                    cache.bump_end[class].set(spare_end);
                    cache
                        .cached_bytes
                        .set(cache.cached_bytes.get() + cached * slot_bytes);
                }
                first
            }
            RawBatch::FreeList {
                first,
                head,
                cached,
            } => {
                if cached > 0 {
                    debug_assert!(cache.lists[class].get().is_none());
                    cache.lists[class].set(head);
                    cache.counts[class].set(cache.counts[class].get() + cached);
                    cache
                        .cached_bytes
                        .set(cache.cached_bytes.get() + cached * slot_bytes);
                }
                first
            }
        }
    })
}

/// Gives back memory from [`allocate`].
///
/// # Safety
///
/// `slot` must come from [`allocate`] on this thread. Pass the original request
/// or its rounded [`slot_size`] as `bytes`. Each slot is given back once, and
/// nothing may use it afterwards.
#[inline]
pub unsafe fn deallocate(slot: NonNull<u8>, bytes: usize) {
    let class = Arena::raw_class(bytes);
    with_cache(move |cache| {
        cache
            .in_use
            .set(cache.in_use.get() - class * arena::BOX_ALIGNMENT);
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
    cache
        .cached_bytes
        .set(cache.cached_bytes.get() + class * arena::BOX_ALIGNMENT);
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
        let mut deferred = cache.deferred_boxes.take();
        let total_cached = cache.cached_bytes.get();
        if deferred.is_none() && total_cached <= keep {
            return;
        }
        let mut batch = ReleaseBatch::new();
        while let Some(slot) = deferred {
            // SAFETY: The deferred queue contains unused box slots and owns their links.
            unsafe {
                deferred = arena::next_free(slot);
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if let Some(next_slot) = deferred {
                    crate::prefetch_read(next_slot.as_ptr());
                }
                batch.release_deferred_box(arena, slot);
            }
        }
        if total_cached > keep {
            let mut released_bytes = 0usize;
            for class in 1..CLASSES {
                let slot_bytes = class * arena::BOX_ALIGNMENT;
                let max_keep = keep / slot_bytes;
                let mut count = cache.counts[class].get();
                let mut bptr = cache.bump_ptr[class].get();
                let bend = cache.bump_end[class].get();
                let mut bump_count = (bend.addr() - bptr.addr()) / slot_bytes;
                if count + bump_count <= max_keep {
                    continue;
                }
                if count > max_keep {
                    let mut head = cache.lists[class].get();
                    let to_release = count - max_keep;
                    while count > max_keep {
                        let slot = head.expect("the count matches the list");
                        // SAFETY: A slot in the cache is free and holds its link.
                        head = unsafe { arena::next_free(slot) };
                        #[cfg(all(target_arch = "x86_64", not(miri)))]
                        if let Some(next_slot) = head {
                            crate::prefetch_read(next_slot.as_ptr());
                        }
                        count -= 1;
                        // SAFETY: The slot came from this arena (`refill`), and the cache held it once.
                        unsafe { batch.release_raw(arena, slot) };
                    }
                    cache.lists[class].set(head);
                    cache.counts[class].set(count);
                    released_bytes += to_release * slot_bytes;
                }
                let allowed_bump = max_keep.saturating_sub(count);
                if bump_count > allowed_bump {
                    let to_release = bump_count - allowed_bump;
                    while bump_count > allowed_bump {
                        // SAFETY: `bptr < bend` lies within the arena bump slice.
                        let slot = unsafe { NonNull::new_unchecked(bptr) };
                        bptr = unsafe { bptr.add(slot_bytes) };
                        bump_count -= 1;
                        // SAFETY: The slot came from this arena (`refill`), and the cache held it once.
                        unsafe { batch.release_raw(arena, slot) };
                    }
                    if bump_count == 0 {
                        cache.bump_ptr[class].set(std::ptr::null_mut());
                        cache.bump_end[class].set(std::ptr::null_mut());
                    } else {
                        cache.bump_ptr[class].set(bptr);
                    }
                    released_bytes += to_release * slot_bytes;
                }
            }
            cache.cached_bytes.set(total_cached - released_bytes);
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
    with_cache(|cache| cache.in_use.get())
}

/// Marks the heap of the thread as gone (A10): a cache miss then panics.
pub(crate) fn heap_is_gone() {
    with_cache(|cache| cache.gone.set(true));
}
