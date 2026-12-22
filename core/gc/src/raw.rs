//! Untraced memory from the collector's arena, for an owner outside the collector that frees it
//! itself, such as the property values of an object. A small block of `malloc` stays in the
//! system allocator's zone after it is freed, and such zones are not given back to the system.
//! Raw slots instead live in the arena's pages, which go back with their chunks. See A10 in
//! `arena`.

use std::{
    cell::{Cell, UnsafeCell},
    mem::ManuallyDrop,
    ptr::NonNull,
};

use crate::{
    arena::{self, Arena, CLASSES, RawBatch, ReleaseBatch, Slot},
    with_gc,
};

/// The largest size that [`allocate`] serves, in bytes.
pub const MAX_BYTES: usize = arena::MAX_RAW_SIZE;

/// The smallest valid size class returned by [`size_class`].
pub const MIN_SIZE_CLASS: usize = arena::MIN_RAW_CLASS;

/// The largest valid size class returned by [`size_class`].
pub const MAX_SIZE_CLASS: usize = CLASSES - 1;

/// The slots that a cache miss takes from the arena at once.
const BATCH: usize = 256;

/// The bytes of free slots of each class that the cache keeps after a forced collection.
const KEEP_BYTES_FORCE: usize = 8 * 1024;

/// The bytes of free slots of each class that the cache keeps after an automatic collection,
/// avoiding trim/refill churn for short-lived `ObjectStorage` blocks between nurseries.
const KEEP_BYTES_AUTO: usize = 16 * 1024 * 1024;

/// Free raw slots of this thread, by class (A10). They are reserved in the arena, so the arena
/// is not needed to hand them out or to take them back, which also works while the collector
/// sweeps and holds the arena. Free slots are stored in non-intrusive per-class stacks so neither
/// `deallocate` nor `allocate` dereferences cold recycled slots. `ManuallyDrop` keeps `Cache`
/// destructor-free (A10), while `heap_is_gone` / `trim(_, 0)` release the stack buffers.
struct Cache {
    /// Non-intrusive LIFO stacks of free slots per class.
    stacks: [UnsafeCell<ManuallyDrop<Vec<Slot>>>; CLASSES],
    /// Contiguous bump cursor of unlinked spare slots reserved from the arena.
    bump_ptr: [Cell<*mut u8>; CLASSES],
    /// End of each class's contiguous bump slice.
    bump_end: [Cell<*mut u8>; CLASSES],
    /// Total bytes currently held across all free stacks and bump slices in this cache.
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
            stacks: [const { UnsafeCell::new(ManuallyDrop::new(Vec::new())) }; CLASSES],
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

/// The raw size class for an allocation of `bytes` (`1..=MAX_BYTES`), in
/// `MIN_SIZE_CLASS..=MAX_SIZE_CLASS`.
#[must_use]
#[inline]
pub const fn size_class(bytes: usize) -> usize {
    Arena::raw_class(bytes)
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
        // SAFETY: `Cache` is thread-local and `pop` does not re-enter `CACHE`.
        let stack = unsafe { &mut *cache.stacks[class].get() };
        let popped = stack.pop();
        let slot = if let Some(slot) = popped {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            {
                let rem = stack.len();
                if rem >= 4 {
                    // SAFETY: `rem >= 4` guarantees `rem - 4 < stack.len()`.
                    crate::prefetch_read(unsafe { *stack.get_unchecked(rem - 4) }.as_ptr());
                }
            }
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
        // SAFETY: `Cache` is thread-local and `reserve_raw_batch` does not access `CACHE`.
        let stack = unsafe { &mut *cache.stacks[class].get() };
        match gc.arena.reserve_raw_batch(class, BATCH, stack) {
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
            RawBatch::Pushed { first, cached } => {
                if cached > 0 {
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
    // SAFETY: Forwarded to caller's contract.
    unsafe { deallocate_class(slot, class) };
}

/// Gives back memory from [`allocate`] with a precomputed [`size_class`].
///
/// # Safety
///
/// `slot` must come from [`allocate`] on this thread with size class `class`
/// (`MIN_SIZE_CLASS..=MAX_SIZE_CLASS`). Each slot is given back once, and nothing may use it
/// afterwards.
#[inline]
pub unsafe fn deallocate_class(slot: NonNull<u8>, class: usize) {
    debug_assert!((MIN_SIZE_CLASS..=MAX_SIZE_CLASS).contains(&class));
    with_cache(move |cache| {
        let slot_bytes = class * arena::BOX_ALIGNMENT;
        cache.in_use.set(cache.in_use.get() - slot_bytes);
        if cache.gone.get() {
            // A10: after the heap is gone, the chunk stays mapped and no further allocations can
            // happen on this thread; avoid growing stack buffers after teardown.
            return;
        }
        // SAFETY: `Cache` is thread-local and `Vec::push` does not re-enter `CACHE`.
        unsafe { (&mut *cache.stacks[class].get()).push(slot) };
        cache
            .cached_bytes
            .set(cache.cached_bytes.get() + slot_bytes);
    });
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
                // SAFETY: `Cache` is thread-local and `trim` does not re-enter `CACHE`.
                let stack = unsafe { &mut *cache.stacks[class].get() };
                let mut count = stack.len();
                let mut bptr = cache.bump_ptr[class].get();
                let bend = cache.bump_end[class].get();
                let mut bump_count = (bend.addr() - bptr.addr()) / slot_bytes;
                if count + bump_count <= max_keep {
                    continue;
                }
                if count > max_keep {
                    let to_release = count - max_keep;
                    for slot in stack.drain(max_keep..) {
                        // SAFETY: The slot came from this arena (`refill`), and the cache held it once.
                        unsafe { batch.release_raw(arena, slot) };
                    }
                    count = max_keep;
                    released_bytes += to_release * slot_bytes;
                }
                if keep <= KEEP_BYTES_FORCE
                    && stack.capacity() > max_keep.saturating_mul(2).max(256)
                {
                    stack.shrink_to(max_keep.max(256));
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

/// Marks the heap of the thread as gone (A10): a cache miss then panics, and all per-class
/// stack buffers are released so thread exit leaks no heap memory.
pub(crate) fn heap_is_gone() {
    with_cache(|cache| {
        cache.gone.set(true);
        cache.cached_bytes.set(0);
        for class in 0..CLASSES {
            cache.bump_ptr[class].set(std::ptr::null_mut());
            cache.bump_end[class].set(std::ptr::null_mut());
            // SAFETY: `Cache` is thread-local and `heap_is_gone` runs once during teardown.
            unsafe {
                let slot = &mut *cache.stacks[class].get();
                ManuallyDrop::drop(slot);
                *slot = ManuallyDrop::new(Vec::new());
            }
        }
    });
}
