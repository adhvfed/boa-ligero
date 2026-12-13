use super::{HeapHeader, StringHeader};
use crate::alloc_overflow;
use crate::r#type::InternalStringType;
use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::ptr::{self, NonNull};

const ALIGN: usize = 8;
const MIN_CACHED_SIZE: usize = 24;
const MAX_CACHED_SIZE: usize = 256;
const CLASS_STEP: usize = 8;
const NUM_CLASSES: usize = (MAX_CACHED_SIZE - MIN_CACHED_SIZE) / CLASS_STEP + 1;
const MAX_CACHED_BYTES: usize = 24 * 1024 * 1024;

#[cfg(not(miri))]
const CONCAT_ENTRIES: usize = 4;

#[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
#[inline]
fn apple_thread_token() -> usize {
    let raw: usize;
    // SAFETY: `tpidrro_el0` is the read-only user thread-ID register on ARM64 Darwin.
    // Masking the low 3 CPU-ID bits yields a non-zero, 8-byte-aligned (even) per-thread token.
    unsafe {
        std::arch::asm!(
            "mrs {}, tpidrro_el0",
            out(reg) raw,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    raw & !7
}

#[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
mod fast_cache {
    use super::{SequenceCache, apple_thread_token};
    use std::cell::UnsafeCell;
    use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

    // 0 = unclaimed, 1 = transitioning / multi-threaded, even non-zero = owning thread token.
    #[repr(C)]
    struct FastSlot {
        owner: AtomicUsize,
        ptr: AtomicPtr<UnsafeCell<SequenceCache>>,
    }

    static SLOT: FastSlot = FastSlot {
        owner: AtomicUsize::new(0),
        ptr: AtomicPtr::new(std::ptr::null_mut()),
    };

    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) fn try_get_fast() -> Option<*const UnsafeCell<SequenceCache>> {
        let token = apple_thread_token();
        let owner = SLOT.owner.load(Ordering::Relaxed);
        let ptr = SLOT.ptr.load(Ordering::Relaxed);
        if owner == token {
            return Some(ptr);
        }
        None
    }

    #[cold]
    #[inline(never)]
    pub(super) fn register(ptr: *const UnsafeCell<SequenceCache>) {
        let token = apple_thread_token();
        if SLOT
            .owner
            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            SLOT.ptr.store(ptr.cast_mut(), Ordering::Relaxed);
            SLOT.owner.store(token, Ordering::Release);
        }
    }

    pub(super) fn unregister() {
        let token = apple_thread_token();
        if SLOT
            .owner
            .compare_exchange(token, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            SLOT.ptr.store(std::ptr::null_mut(), Ordering::Relaxed);
            SLOT.owner.store(0, Ordering::Release);
        }
    }
}

struct SequenceCache {
    heads: [*mut u8; NUM_CLASSES],
    cached_bytes: usize,
    #[cfg(not(miri))]
    concat: [Option<crate::JsString>; CONCAT_ENTRIES],
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    registered: bool,
}

impl SequenceCache {
    const fn new() -> Self {
        Self {
            heads: [ptr::null_mut(); NUM_CLASSES],
            cached_bytes: 0,
            #[cfg(not(miri))]
            concat: [const { None }; CONCAT_ENTRIES],
            #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
            registered: false,
        }
    }

    #[inline]
    const fn class_index(size: usize) -> Option<usize> {
        let delta = size.wrapping_sub(MIN_CACHED_SIZE);
        if delta <= MAX_CACHED_SIZE - MIN_CACHED_SIZE {
            Some(delta >> 3)
        } else {
            None
        }
    }

    #[inline]
    fn pop(&mut self, idx: usize, size: usize) -> Option<NonNull<u8>> {
        let head = self.heads[idx];
        let ptr = NonNull::new(head)?;
        // SAFETY: `head` is a non-null 8-byte aligned allocation of at least `MIN_CACHED_SIZE`
        // bytes storing its next free-list pointer at offset 0.
        #[allow(clippy::cast_ptr_alignment)]
        let next = unsafe { *head.cast::<*mut u8>() };
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if !next.is_null() {
            // SAFETY: Read-only hardware prefetch hint on the next cached free-list node.
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                    next.cast::<i8>(),
                );
            }
        }
        self.heads[idx] = next;
        self.cached_bytes -= size;
        Some(ptr)
    }

    #[inline]
    fn push(&mut self, idx: usize, ptr: *mut u8, size: usize) -> bool {
        let new_bytes = self.cached_bytes + size;
        if new_bytes > MAX_CACHED_BYTES {
            return false;
        }
        // SAFETY: `ptr` is an owned 8-byte aligned allocation of `size >= MIN_CACHED_SIZE` bytes.
        #[allow(clippy::cast_ptr_alignment)]
        unsafe {
            ptr.cast::<*mut u8>().write(self.heads[idx]);
        }
        self.heads[idx] = ptr;
        self.cached_bytes = new_bytes;
        true
    }
}

impl Drop for SequenceCache {
    fn drop(&mut self) {
        #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
        fast_cache::unregister();

        for (idx, head_slot) in self.heads.iter_mut().enumerate() {
            let size = MIN_CACHED_SIZE + idx * CLASS_STEP;
            // SAFETY: `size` is a non-zero multiple of `ALIGN` (8) and `<= MAX_CACHED_SIZE`.
            let layout = unsafe { Layout::from_size_align_unchecked(size, ALIGN) };
            let mut cur = *head_slot;
            *head_slot = ptr::null_mut();
            while !cur.is_null() {
                // SAFETY: Each node was allocated with `layout` via `std::alloc::alloc` and
                // stores the next node pointer at offset 0.
                #[allow(clippy::cast_ptr_alignment)]
                let next = unsafe { *cur.cast::<*mut u8>() };
                // SAFETY: `cur` was allocated by `std::alloc::alloc` with `layout` and is owned
                // exclusively by this free list.
                unsafe { dealloc(cur, layout) };
                cur = next;
            }
        }
        self.cached_bytes = 0;
    }
}

thread_local! {
    static SEQ_CACHE: UnsafeCell<SequenceCache> = const { UnsafeCell::new(SequenceCache::new()) };
}

#[cold]
#[inline(never)]
fn with_cache_tls<R>(f: impl FnOnce(&mut SequenceCache) -> R) -> Option<R> {
    SEQ_CACHE
        .try_with(|cell| {
            // SAFETY: Thread-local and non-reentrant (`f` only manipulates intrusive pointers).
            let cache = unsafe { &mut *cell.get() };
            #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
            if !cache.registered {
                cache.registered = true;
                fast_cache::register(cell);
            }
            f(cache)
        })
        .ok()
}

#[cold]
#[inline(never)]
fn alloc_sequence_raw_slow(layout: Layout) -> *mut u8 {
    let size = layout.size();
    if let Some(idx) = SequenceCache::class_index(size)
        && let Some(Some(ptr)) = with_cache_tls(|cache| cache.pop(idx, size))
    {
        return ptr.as_ptr();
    }
    // SAFETY: Caller guarantees `layout.size() > 0`.
    unsafe { alloc(layout) }
}

#[cold]
#[inline(never)]
fn alloc_sequence_non_null_slow(layout: Layout) -> NonNull<u8> {
    let ptr = alloc_sequence_raw_slow(layout);
    NonNull::new(ptr).unwrap_or_else(|| handle_alloc_error(layout))
}

#[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
#[cold]
#[inline(never)]
unsafe fn dealloc_sequence_slow(ptr: *mut u8, layout: Layout) {
    let size = layout.size();
    if let Some(idx) = SequenceCache::class_index(size)
        && with_cache_tls(|cache| cache.push(idx, ptr, size)).unwrap_or(false)
    {
        return;
    }
    // SAFETY: Caller owns the allocation and supplies its exact original layout.
    unsafe { dealloc(ptr, layout) };
}

/// Allocates a sequence-string backing block with `layout` (align 8), reusing a thread-local
/// cached block of the exact same `Layout` when available.
#[inline]
pub(crate) fn alloc_sequence_raw(layout: Layout) -> *mut u8 {
    debug_assert_eq!(layout.align(), ALIGN);
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    {
        let size = layout.size();
        if let Some(idx) = SequenceCache::class_index(size)
            && let Some(cell_ptr) = fast_cache::try_get_fast()
        {
            // SAFETY: `cell_ptr` belongs exclusively to this thread and is live.
            let cache = unsafe { &mut *(*cell_ptr).get() };
            if let Some(ptr) = cache.pop(idx, size) {
                return ptr.as_ptr();
            }
            // SAFETY: Cache miss for this class; `layout.size() > 0`.
            return unsafe { alloc(layout) };
        }
        return alloc_sequence_raw_slow(layout);
    }
    #[cfg(not(all(target_vendor = "apple", target_arch = "aarch64", not(miri))))]
    {
        let size = layout.size();
        if let Some(idx) = SequenceCache::class_index(size)
            && let Ok(Some(ptr)) = SEQ_CACHE.try_with(|cell| {
                // SAFETY: Thread-local and non-reentrant (`pop` only manipulates intrusive pointers).
                unsafe { &mut *cell.get() }.pop(idx, size)
            })
        {
            return ptr.as_ptr();
        }
        // SAFETY: Caller guarantees `layout.size() > 0`.
        unsafe { alloc(layout) }
    }
}

/// Allocates a non-null sequence-string backing block with `layout` (align 8), handling OOM on the
/// cold slow path so cache hits stay branchless and spill-free.
#[inline]
fn alloc_sequence_non_null(layout: Layout) -> NonNull<u8> {
    debug_assert_eq!(layout.align(), ALIGN);
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    {
        let size = layout.size();
        if let Some(idx) = SequenceCache::class_index(size)
            && let Some(cell_ptr) = fast_cache::try_get_fast()
        {
            // SAFETY: `cell_ptr` belongs exclusively to this thread and is live.
            let cache = unsafe { &mut *(*cell_ptr).get() };
            if let Some(ptr) = cache.pop(idx, size) {
                return ptr;
            }
        }
        return alloc_sequence_non_null_slow(layout);
    }
    #[cfg(not(all(target_vendor = "apple", target_arch = "aarch64", not(miri))))]
    {
        let size = layout.size();
        if let Some(idx) = SequenceCache::class_index(size)
            && let Ok(Some(ptr)) = SEQ_CACHE.try_with(|cell| {
                // SAFETY: Thread-local and non-reentrant (`pop` only manipulates intrusive pointers).
                unsafe { &mut *cell.get() }.pop(idx, size)
            })
        {
            return ptr;
        }
        alloc_sequence_non_null_slow(layout)
    }
}

/// Returns a sequence-string backing block of `layout` (align 8) to the thread-local cache, or
/// frees it via `std::alloc::dealloc` if the size class is uncached or the cache is full.
///
/// # Safety
/// `ptr` must point to a live allocation obtained from `std::alloc::alloc(layout)` (or
/// `alloc_sequence_raw(layout)`), and the caller must own it exclusively.
#[inline]
pub(crate) unsafe fn dealloc_sequence_raw(ptr: *mut u8, layout: Layout) {
    debug_assert_eq!(layout.align(), ALIGN);
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
    {
        let size = layout.size();
        if let Some(idx) = SequenceCache::class_index(size)
            && let Some(cell_ptr) = fast_cache::try_get_fast()
        {
            // SAFETY: `cell_ptr` belongs exclusively to this thread and is live.
            let cache = unsafe { &mut *(*cell_ptr).get() };
            if cache.push(idx, ptr, size) {
                return;
            }
        }
        // SAFETY: Caller owns the allocation and supplies its exact original layout.
        unsafe { dealloc_sequence_slow(ptr, layout) };
        return;
    }
    #[cfg(not(all(target_vendor = "apple", target_arch = "aarch64", not(miri))))]
    {
        let size = layout.size();
        if let Some(idx) = SequenceCache::class_index(size)
            && SEQ_CACHE
                .try_with(|cell| {
                    // SAFETY: Thread-local and non-reentrant (`push` only manipulates intrusive pointers).
                    unsafe { &mut *cell.get() }.push(idx, ptr, size)
                })
                .unwrap_or(false)
        {
            return;
        }
        // SAFETY: Caller owns the allocation and supplies its exact original layout.
        unsafe { dealloc(ptr, layout) };
    }
}

#[cold]
#[inline(never)]
unsafe fn copy_long_bytes(src: *const u8, dst: *mut u8, len: usize) {
    // SAFETY: Caller guarantees `src` and `dst` are valid for `len` bytes and non-overlapping.
    unsafe { ptr::copy_nonoverlapping(src, dst, len) };
}

/// Copies `len <= 64` non-overlapping bytes from `src` to `dst` inline with overlapping unaligned
/// loads/stores and zero function calls.
///
/// # Safety
/// `len <= 64`, `src` must be valid for reads of `len` bytes, `dst` must be valid for writes of
/// `len` bytes, and the two regions must not overlap.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn copy_short_bytes_le64(src: *const u8, dst: *mut u8, len: usize) {
    debug_assert!(len <= 64);
    // SAFETY: Caller guarantees `len <= 64`, `src` and `dst` are valid for `len` bytes and
    // non-overlapping.
    unsafe {
        if len <= 16 {
            if len >= 8 {
                let lo = src.cast::<u64>().read_unaligned();
                let hi = src.add(len - 8).cast::<u64>().read_unaligned();
                dst.cast::<u64>().write_unaligned(lo);
                dst.add(len - 8).cast::<u64>().write_unaligned(hi);
            } else if len >= 4 {
                let lo = src.cast::<u32>().read_unaligned();
                let hi = src.add(len - 4).cast::<u32>().read_unaligned();
                dst.cast::<u32>().write_unaligned(lo);
                dst.add(len - 4).cast::<u32>().write_unaligned(hi);
            } else if len > 0 {
                *dst = *src;
                *dst.add(len >> 1) = *src.add(len >> 1);
                *dst.add(len - 1) = *src.add(len - 1);
            }
        } else if len <= 32 {
            let lo = src.cast::<u128>().read_unaligned();
            let hi = src.add(len - 16).cast::<u128>().read_unaligned();
            dst.cast::<u128>().write_unaligned(lo);
            dst.add(len - 16).cast::<u128>().write_unaligned(hi);
        } else {
            let a = src.cast::<u128>().read_unaligned();
            let b = src.add(16).cast::<u128>().read_unaligned();
            let c = src.add(len - 32).cast::<u128>().read_unaligned();
            let d = src.add(len - 16).cast::<u128>().read_unaligned();
            dst.cast::<u128>().write_unaligned(a);
            dst.add(16).cast::<u128>().write_unaligned(b);
            dst.add(len - 32).cast::<u128>().write_unaligned(c);
            dst.add(len - 16).cast::<u128>().write_unaligned(d);
        }
    }
}

/// Copies `len` non-overlapping bytes from `src` to `dst`, handling short lengths (`<= 64` bytes)
/// inline with overlapping unaligned loads/stores to avoid PLT calls into libc `memcpy`.
///
/// # Safety
/// `src` must be valid for reads of `len` bytes, `dst` must be valid for writes of `len` bytes,
/// and the two regions must not overlap.
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn copy_short_bytes(src: *const u8, dst: *mut u8, len: usize) {
    // SAFETY: Caller guarantees `src` and `dst` are valid for `len` bytes and non-overlapping.
    unsafe {
        if len <= 64 {
            copy_short_bytes_le64(src, dst, len);
        } else {
            copy_long_bytes(src, dst, len);
        }
    }
}

/// An allocation header followed by contiguous `T::Byte` code units.
#[repr(C, align(8))]
pub(crate) struct SequenceString<T: InternalStringType> {
    header: HeapHeader,
    marker: PhantomData<T>,
}

impl<T: InternalStringType> SequenceString<T> {
    const ALIGN: usize = align_of::<Self>();
    const UNIT_SIZE: usize = size_of::<T::Byte>();
    const MAX_CAP: usize =
        ((isize::MAX as usize & !(Self::ALIGN - 1)) - size_of::<Self>()) / Self::UNIT_SIZE;

    #[inline]
    pub(crate) fn new(len: usize) -> Self {
        Self {
            header: HeapHeader::new(StringHeader::new(len, T::KIND, Self::UNIT_SIZE == 1)),
            marker: PhantomData,
        }
    }

    /// Exact allocation layout used by both sequences and builders.
    #[inline]
    pub(crate) fn layout(cap: usize) -> Layout {
        if cap > Self::MAX_CAP {
            alloc_overflow();
        }
        // SAFETY: The capacity check bounds the padded size by isize::MAX.
        unsafe { Self::layout_unchecked(cap) }
    }

    /// # Safety
    /// The padded allocation size for `cap` must fit in an `isize`.
    #[inline]
    unsafe fn layout_unchecked(cap: usize) -> Layout {
        // `Self::ALIGN` is a power of two (8) and the padded size fits in `isize`, so adding
        // `Self::ALIGN - 1` cannot overflow `usize`.
        let size =
            (size_of::<Self>() + cap * Self::UNIT_SIZE + (Self::ALIGN - 1)) & !(Self::ALIGN - 1);
        // SAFETY: The caller bounds the size, and ALIGN is the alignment of Self.
        unsafe { Layout::from_size_align_unchecked(size, Self::ALIGN) }
    }

    /// Allocates a sequence with room for `len` code units.
    #[inline]
    pub(crate) fn allocate(len: usize) -> NonNull<Self> {
        let header = Self::new(len);
        let layout = Self::layout(len);
        let ptr = alloc_sequence_non_null(layout).cast::<Self>();
        // SAFETY: The allocation is aligned and large enough for the header.
        unsafe { ptr.as_ptr().write(header) };
        ptr
    }

    #[inline]
    pub(crate) fn from_slice(units: &[T::Byte]) -> NonNull<Self> {
        let ptr = Self::allocate(units.len());
        // SAFETY: The new allocation is disjoint from units and has capacity
        // for every code unit in the slice.
        unsafe {
            if Self::UNIT_SIZE == 1 {
                copy_short_bytes(units.as_ptr().cast(), Self::data(ptr).cast(), units.len());
            } else {
                ptr::copy_nonoverlapping(units.as_ptr(), Self::data(ptr), units.len());
            }
        }
        ptr
    }

    /// # Safety
    /// `ptr` must point to a live sequence allocation, and the caller must own
    /// its final reference. `len` must be the length used for its layout.
    #[inline]
    pub(crate) unsafe fn deallocate(ptr: NonNull<Self>, len: usize) {
        // SAFETY: The caller provides the length used to allocate this sequence.
        let layout = unsafe { Self::layout_unchecked(len) };
        // SAFETY: The caller owns the allocation and supplies its original layout.
        unsafe { dealloc_sequence_raw(ptr.as_ptr().cast(), layout) };
    }

    /// # Safety
    /// `ptr` must point to the start of a sequence allocation.
    #[inline]
    pub(crate) const unsafe fn data(ptr: NonNull<Self>) -> *mut T::Byte {
        // SAFETY: The header fits in the allocation. The bytes after it are
        // aligned for both Latin1 and UTF-16 code units.
        unsafe { ptr.as_ptr().add(1).cast() }
    }
}

/// Compares `len <= 64` bytes at `a` and `b` inline with overlapping unaligned loads and zero
/// function calls (avoiding PLT calls to libc `memcmp` on short strings).
///
/// # Safety
/// `len <= 64`, and both `a` and `b` must be valid for reads of `len` bytes.
#[cfg(any(test, not(miri)))]
#[allow(clippy::inline_always)]
#[inline(always)]
pub(crate) unsafe fn eq_short_bytes_le64(a: *const u8, b: *const u8, len: usize) -> bool {
    debug_assert!(len <= 64);
    // SAFETY: Caller guarantees `len <= 64` and both pointers are valid for `len` bytes.
    unsafe {
        if len <= 16 {
            if len >= 8 {
                let lo = a.cast::<u64>().read_unaligned() ^ b.cast::<u64>().read_unaligned();
                let hi = a.add(len - 8).cast::<u64>().read_unaligned()
                    ^ b.add(len - 8).cast::<u64>().read_unaligned();
                (lo | hi) == 0
            } else if len >= 4 {
                let lo = a.cast::<u32>().read_unaligned() ^ b.cast::<u32>().read_unaligned();
                let hi = a.add(len - 4).cast::<u32>().read_unaligned()
                    ^ b.add(len - 4).cast::<u32>().read_unaligned();
                (lo | hi) == 0
            } else if len > 0 {
                let d0 = *a ^ *b;
                let d1 = *a.add(len >> 1) ^ *b.add(len >> 1);
                let d2 = *a.add(len - 1) ^ *b.add(len - 1);
                (d0 | d1 | d2) == 0
            } else {
                true
            }
        } else if len <= 32 {
            let lo = a.cast::<u128>().read_unaligned() ^ b.cast::<u128>().read_unaligned();
            let hi = a.add(len - 16).cast::<u128>().read_unaligned()
                ^ b.add(len - 16).cast::<u128>().read_unaligned();
            (lo | hi) == 0
        } else {
            let d0 = a.cast::<u128>().read_unaligned() ^ b.cast::<u128>().read_unaligned();
            let d1 = a.add(16).cast::<u128>().read_unaligned()
                ^ b.add(16).cast::<u128>().read_unaligned();
            let d2 = a.add(len - 32).cast::<u128>().read_unaligned()
                ^ b.add(len - 32).cast::<u128>().read_unaligned();
            let d3 = a.add(len - 16).cast::<u128>().read_unaligned()
                ^ b.add(len - 16).cast::<u128>().read_unaligned();
            (d0 | d1 | d2 | d3) == 0
        }
    }
}

#[cfg(not(miri))]
impl SequenceString<crate::Latin1> {
    /// Concatenates two short Latin1 slices (`a.len() <= 64`, `b.len() <= 64`,
    /// `a.len() + b.len() > MAX_STATIC_LENGTH`), reusing recently concatenated results on the
    /// fast thread-local cache hit path without allocating a stack frame or spilling registers.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn concat_short_cached(a: &[u8], b: &[u8]) -> crate::JsString {
        #[cold]
        #[inline(never)]
        fn concat_short_unclaimed(a: &[u8], b: &[u8]) -> crate::JsString {
            let len = a.len() + b.len();
            // SAFETY: Caller guarantees `a.len() <= 64`, `b.len() <= 64`, and `len > 0`.
            unsafe {
                let ptr = SequenceString::<crate::Latin1>::allocate(len);
                let dst = SequenceString::<crate::Latin1>::data(ptr);
                copy_short_bytes_le64(a.as_ptr(), dst, a.len());
                copy_short_bytes_le64(b.as_ptr(), dst.add(a.len()), b.len());
                crate::JsString { ptr: ptr.cast() }
            }
        }

        #[cold]
        #[inline(never)]
        fn concat_cached_miss(
            cell_ptr: *const UnsafeCell<SequenceCache>,
            a: &[u8],
            b: &[u8],
            entry: usize,
            reuse: bool,
        ) -> crate::JsString {
            let len = a.len() + b.len();
            let layout = SequenceString::<crate::Latin1>::layout(len);
            let size = layout.size();
            let reused_slot = SequenceCache::class_index(size).and_then(|class| {
                // SAFETY: This thread owns the cell, and popping a slot does not reenter it.
                let cache = unsafe { &mut *(*cell_ptr).get() };
                cache.pop(class, size)
            });
            let ptr = match reused_slot {
                Some(slot) => slot.cast::<SequenceString<crate::Latin1>>(),
                None => {
                    alloc_sequence_non_null_slow(layout).cast::<SequenceString<crate::Latin1>>()
                }
            };
            // SAFETY: The allocation fits the header and `len` bytes, and both inputs are
            // disjoint from it.
            unsafe {
                ptr.as_ptr()
                    .write(SequenceString::<crate::Latin1>::new(len));
                let dst = SequenceString::<crate::Latin1>::data(ptr);
                copy_short_bytes_le64(a.as_ptr(), dst, a.len());
                copy_short_bytes_le64(b.as_ptr(), dst.add(a.len()), b.len());
            }
            let result = crate::JsString { ptr: ptr.cast() };
            if reuse {
                // SAFETY: The cell is still live on this thread. Drop the previous result after
                // releasing the exclusive borrow, since dropping a string can update the free list.
                let replaced =
                    unsafe { (*(*cell_ptr).get()).concat[entry].replace(result.clone()) };
                drop(replaced);
            }
            result
        }

        let len = a.len() + b.len();
        debug_assert!(a.len() <= 64 && b.len() <= 64);
        #[cfg(target_vendor = "apple")]
        let cell_ptr_opt = {
            #[cfg(target_arch = "aarch64")]
            {
                fast_cache::try_get_fast()
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                SEQ_CACHE.try_with(ptr::from_ref).ok()
            }
        };
        #[cfg(not(target_vendor = "apple"))]
        let cell_ptr_opt = SEQ_CACHE.try_with(ptr::from_ref).ok();
        let Some(cell_ptr) = cell_ptr_opt else {
            return concat_short_unclaimed(a, b);
        };
        let entry = len % CONCAT_ENTRIES;
        let reuse = a.len().min(b.len()) >= 8;
        if reuse {
            // SAFETY: The cell belongs to this thread. The borrow ends before allocating
            // or dropping anything that can access the sequence cache.
            if let Some(cached) = unsafe { &(*(*cell_ptr).get()).concat[entry] }.as_ref()
                && cached.len() == len
            {
                // SAFETY: This cache contains only short Latin1 sequence strings of length
                // `len == a.len() + b.len()`, with `a.len() <= 64` and `b.len() <= 64`.
                let data = unsafe { Self::data(cached.ptr.cast()) };
                // SAFETY: `data` points to `len == a.len() + b.len()` readable Latin1 bytes, and
                // both `a.len()` and `b.len()` are `<= 64`.
                if unsafe {
                    eq_short_bytes_le64(data, a.as_ptr(), a.len())
                        && eq_short_bytes_le64(data.add(a.len()), b.as_ptr(), b.len())
                } {
                    // SAFETY: `cache.concat` only stores heap `SequenceString<Latin1>` entries
                    // (`HeapHeader` prefix), never static strings.
                    let refcount = unsafe { &cached.ptr.cast::<HeapHeader>().as_ref().refcount };
                    let Some(count) = refcount.get().checked_add(1) else {
                        std::process::abort();
                    };
                    refcount.set(count);
                    return crate::JsString { ptr: cached.ptr };
                }
            }
        }
        concat_cached_miss(cell_ptr, a, b, entry, reuse)
    }
}

#[test]
fn short_byte_equality_checks_every_position() {
    let a = [42; 65];
    let mut b = a;
    for len in 0..=64 {
        let equal = |bytes: &[u8; 65]| {
            // SAFETY: Both slices have at least 64 readable bytes, including at offset 1.
            unsafe { eq_short_bytes_le64(a[1..].as_ptr(), bytes.as_ptr(), len) }
        };
        assert!(equal(&b));
        for i in 0..=len {
            b[i] ^= 1;
            assert_eq!(equal(&b), i == len, "length {len}, offset {i}");
            b[i] ^= 1;
        }
    }
}
