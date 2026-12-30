//! Allocation of small GC boxes from pages that each hold boxes of one size.
//!
//! A page serves one size class: boxes of the same size, rounded up to `BOX_ALIGNMENT`. A class
//! allocates by taking the first slot of its free list. The sweep puts the slot of each dead box
//! back on the free list of its page, so the space of a dead box is reused by the next box of
//! that size, also when other boxes in the page stay alive. The collector still traces and
//! promotes individual boxes, and never moves them.
//!
//! Where each page and each slot is, between allocations:
//!
//! - A1. A page is in exactly one place: the current page of its class, the list of its class's
//!   pages with free slots (`SizeClass::partial`), the free list of its chunk (`Chunk::free`),
//!   the clean pages of its chunk (`Chunk::clean`), or nowhere, because none of its slots is
//!   free (a full page). A page in the free list or among the clean pages is free, and a free
//!   page belongs to no class.
//! - A2. A slot of a page that is not free is in exactly one place: a live box, the free
//!   list of its class (`SizeClass::free`, only for slots of the current page), or the free list
//!   of its page (`Page::free`). `Page::released` is the length of the page's free list.
//! - A3. So a page that is not current holds `capacity - released` live boxes, and it holds none
//!   when `released == capacity`. Only then does it go back to its chunk. The current page is
//!   never emptied that way: its class may still hold some of its slots.
//! - A4. A box slot goes back on a free list after its value is dropped. Only dead boxes
//!   may still point to it. Until all tracking entries and dead edges have been processed,
//!   sweep keeps the chunk mapped and may access only the header of a released box.
//!   The free-list link replaces the vtable, leaving the header intact.
//! - A5. The collector allocates nothing while it collects. A released slot is therefore reused
//!   only after the collection ends, and the addresses that a collection records (I5 in
//!   `lib.rs`) belong to no new box until then.
//!
//! Pages come from chunks, so that memory goes back to the system in large pieces:
//!
//! - A6. A chunk is aligned to `CHUNK_SIZE`. Its first page holds the `Chunk` header, and the
//!   other pages serve the classes. `Chunk::free_count` counts its pages that are free: those in
//!   its free list and its clean pages, each once, because a free page is in exactly one of the
//!   two (A1). A chunk is in the arena's list of chunks with free pages if and only if
//!   `free_count > 0`.
//! - A7. A chunk goes back to the allocator only when all its pages are free, clean pages
//!   included. Then no class and no box refers to any of them (A1, A3), and it leaves the list
//!   first.
//!
//! Free pages give their memory back to the system without being unmapped:
//!
//! - A8. Nothing reads a clean page before it is handed out again. A clean page was never used,
//!   or its memory was released, so it may read as zeros, as its old contents or as anything
//!   else. `take_page` writes its header (`Page::init`) before it returns it, `fresh_page` sets
//!   every field of the header and the link of every slot, and a box is written whole before it
//!   is read. A free page in the free list is different: its header holds the link to the next
//!   free page, so it is released only after it left the free list.
//! - A9. The arena releases memory in whole pages of the system (`system::page_size`), and only
//!   a system page whose arena pages are all clean after the release. The system page that holds
//!   the chunk header is never released. `Chunk::released` marks the arena pages of released
//!   system pages. Before `take_page` hands out one of them, it tells the system that the whole
//!   system page is used again (`system::reuse`) and clears the marks of all its arena pages. A
//!   page that was never used and shares a system page with released ones is marked too, so it
//!   takes the same path.
//!
//! Raw slots are untraced memory that an owner outside the collector frees itself, such as the
//! property values of an object (`crate::raw`):
//!
//! - A10. Raw slots come from their own classes (`Arena::raw_classes`), so a page holds boxes or
//!   raw slots, never both (`Page::raw`). A1 to A3 hold for them as for boxes, with a reserved
//!   raw slot in the place of a live box. The collector never traces, marks or sweeps a raw
//!   slot. Only its owner gives it back, once. A reserved slot is held by its owner, or is free
//!   in the thread's cache (`raw::CACHE`), where it holds its link at `LINK_OFFSET`. Owners take
//!   slots from the cache and give them back to it without the arena, so an owner can be
//!   dropped while the collector sweeps or dumps and holds the arena. Only code that holds the
//!   arena moves slots between the cache and the pages: a cache miss outside the collector,
//!   and the trim after the boxes' drops of each sweep, dump and `release_free_memory`. So a
//!   slot is never released while a page is being changed for a box. A raw allocation never
//!   starts a collection. Raw slots are reserved only outside the collector (A5). The dump
//!   empties the cache and marks the heap as gone, so a later cache miss panics. The arena
//!   keeps all its chunks mapped while it still has reserved raw slots, so an owner that
//!   outlives the heap reads mapped memory, and a slot it gives back stays in the cache.
//!
//! A box with trailing storage shares the slot with a separate lease. After the box drops,
//! any surviving lease keeps the slot reserved. The last lease queues it for the next trim
//! (A10), so it cannot be reused during the sweep.

use std::{alloc::Layout, cell::Cell, num::NonZeroUsize, ptr::NonNull};

use crate::{GcBox, GcErasedPointer, NURSERY_CAPACITY, Trace, pointers::NonTraceable};

pub(crate) const PAGE_SIZE: usize = 16 * 1024;
pub(crate) const BOX_ALIGNMENT: usize = 8;
const MAX_BOX_SIZE: usize = 512;
/// One class for each multiple of `BOX_ALIGNMENT` up to `MAX_BOX_SIZE`, indexed by the slot size
/// divided by `BOX_ALIGNMENT`. The smallest indices stay unused, because every box has a header
/// and a vtable.
pub(crate) const CLASSES: usize = MAX_BOX_SIZE / BOX_ALIGNMENT + 1;
const CHUNK_SIZE: usize = 512 * 1024;
const CHUNK_PAGES: usize = CHUNK_SIZE / PAGE_SIZE;
/// Default number of free pages kept for reuse. A program that frees a nursery
/// between collections can allocate the next one without mapping more chunks.
const POOL_PAGES: usize = NURSERY_CAPACITY / PAGE_SIZE;
const CHUNK_LAYOUT: Layout = match Layout::from_size_align(CHUNK_SIZE, CHUNK_SIZE) {
    Ok(layout) => layout,
    Err(_) => panic!("invalid GC chunk layout"),
};

/// Memory for chunks. On Unix, chunks are mapped from the system and unmapped when freed, so a
/// heap that shrinks gives the memory back at once. `malloc` on macOS keeps freed blocks of this
/// size, and the memory of a page never went back.
#[cfg(all(unix, not(miri)))]
mod system {
    use super::{CHUNK_LAYOUT, CHUNK_SIZE};
    use std::{alloc::handle_alloc_error, ptr::NonNull};

    /// Maps a chunk aligned to `CHUNK_SIZE`.
    pub(super) fn map() -> NonNull<u8> {
        let length = 2 * CHUNK_SIZE;
        // SAFETY: An anonymous private mapping at an address the system chooses affects no
        // other memory.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            handle_alloc_error(CHUNK_LAYOUT);
        }
        let base = base.cast::<u8>();
        // The mapping is twice the chunk size, so an aligned chunk lies within it. The parts
        // before and after it go back to the system.
        let head = base.align_offset(CHUNK_SIZE);
        // SAFETY: Both parts lie within the mapping, and nothing uses them.
        unsafe {
            if head > 0 {
                libc::munmap(base.cast(), head);
            }
            let tail = length - head - CHUNK_SIZE;
            if tail > 0 {
                libc::munmap(base.add(head + CHUNK_SIZE).cast(), tail);
            }
            NonNull::new_unchecked(base.add(head))
        }
    }

    /// # Safety
    ///
    /// The chunk must come from `map`, and nothing may use it afterwards.
    pub(super) unsafe fn unmap(chunk: NonNull<u8>) {
        // SAFETY: The caller ensures the chunk is a mapping of `CHUNK_SIZE` bytes that is no
        // longer used.
        unsafe { libc::munmap(chunk.as_ptr().cast(), CHUNK_SIZE) };
    }

    /// The size of a page of the system, or `None` if the arena cannot release memory in pages
    /// of that size.
    pub(super) fn page_size() -> Option<usize> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SIZE: AtomicUsize = AtomicUsize::new(0);
        let mut size = SIZE.load(Ordering::Relaxed);
        if size == 0 {
            // SAFETY: `sysconf` reads a value of the system and has no other effect.
            size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(1);
            SIZE.store(size, Ordering::Relaxed);
        }
        (size.is_power_of_two() && size < CHUNK_SIZE).then(|| size.max(super::PAGE_SIZE))
    }

    /// Lets the system take back the memory of a range of a chunk. The range stays mapped, and
    /// reads as zeros or as its old contents (A8).
    ///
    /// # Safety
    ///
    /// The range must lie within a chunk from `map`, be aligned to `page_size`, and nothing may
    /// read it before writing it.
    pub(super) unsafe fn release(start: NonNull<u8>, length: usize) {
        // On macOS, `MADV_FREE_REUSABLE` takes the pages out of the footprint at once.
        // `MADV_FREE` would leave them in it until the system needs memory.
        #[cfg(target_vendor = "apple")]
        let advice = libc::MADV_FREE_REUSABLE;
        // On Linux, private anonymous pages read as zeros after `MADV_DONTNEED`, and the
        // resident size drops at once.
        #[cfg(not(target_vendor = "apple"))]
        let advice = libc::MADV_DONTNEED;
        // SAFETY: The caller ensures that the range is page aligned, mapped, and unused. If the
        // call fails, the memory stays with the process, which is also correct.
        unsafe { libc::madvise(start.as_ptr().cast(), length, advice) };
    }

    /// Tells the system that a released range is used again.
    ///
    /// # Safety
    ///
    /// The range must be one that `release` was called on, and not in use.
    pub(super) unsafe fn reuse(start: NonNull<u8>, length: usize) {
        // macOS counts a page released with `MADV_FREE_REUSABLE` as reusable until it gets
        // `MADV_FREE_REUSE`, and may then drop its contents. Linux needs no call.
        #[cfg(target_vendor = "apple")]
        // SAFETY: The caller ensures that the range is a page-aligned part of a mapping.
        unsafe {
            libc::madvise(start.as_ptr().cast(), length, libc::MADV_FREE_REUSE)
        };
        #[cfg(not(target_vendor = "apple"))]
        let _ = (start, length);
    }
}

/// Memory for chunks, from the global allocator.
#[cfg(not(all(unix, not(miri))))]
mod system {
    use super::CHUNK_LAYOUT;
    use std::{
        alloc::{alloc, dealloc, handle_alloc_error},
        ptr::NonNull,
    };

    pub(super) fn map() -> NonNull<u8> {
        // SAFETY: CHUNK_LAYOUT has nonzero size.
        let bytes = unsafe { alloc(CHUNK_LAYOUT) };
        NonNull::new(bytes).unwrap_or_else(|| handle_alloc_error(CHUNK_LAYOUT))
    }

    /// # Safety
    ///
    /// The chunk must come from `map`, and nothing may use it afterwards.
    pub(super) unsafe fn unmap(chunk: NonNull<u8>) {
        // SAFETY: `map` allocated the chunk with this layout.
        unsafe { dealloc(chunk.as_ptr(), CHUNK_LAYOUT) };
    }

    /// Memory from the global allocator cannot be released in parts.
    pub(super) const fn page_size() -> Option<usize> {
        None
    }

    /// # Safety
    ///
    /// Never called, because `page_size` is `None`.
    pub(super) unsafe fn release(_start: NonNull<u8>, _length: usize) {}

    /// # Safety
    ///
    /// Never called, because nothing is released.
    pub(super) unsafe fn reuse(_start: NonNull<u8>, _length: usize) {}
}

/// The link replaces the vtable. Header accesses during sweep must remain disjoint (A4).
pub(crate) const LINK_OFFSET: usize = std::mem::offset_of!(GcBox<NonTraceable>, vtable);
/// The smallest raw class: a free slot holds its link at `LINK_OFFSET`.
pub(crate) const MIN_RAW_CLASS: usize =
    (LINK_OFFSET + size_of::<Option<Slot>>()).div_ceil(BOX_ALIGNMENT);
/// The largest raw slot, in bytes.
pub(crate) const MAX_RAW_SIZE: usize = MAX_BOX_SIZE;

pub(crate) type Slot = NonNull<u8>;

/// Reads the link of a free slot.
///
/// # Safety
///
/// The slot must be a free slot of a page that the arena owns.
#[inline]
pub(crate) unsafe fn next_free(slot: Slot) -> Option<Slot> {
    // SAFETY: A slot is at least as large as a box with a vtable, and the link sits where the
    // vtable is, aligned like it. The caller ensures the slot is free, so the link is written.
    unsafe { slot.add(LINK_OFFSET).cast::<Option<Slot>>().read() }
}

/// Writes the link of a free slot.
///
/// # Safety
///
/// The slot must belong to a page that the arena owns, and must not hold a live box.
#[inline]
pub(crate) unsafe fn set_next_free(slot: Slot, next: Option<Slot>) {
    // SAFETY: See `next_free`. The caller ensures that no live box uses the slot.
    unsafe { slot.add(LINK_OFFSET).cast::<Option<Slot>>().write(next) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PageState {
    /// The current page of its class (`box_pages` or `raw_pages`).
    Current,
    /// Dedicated bump-allocated nursery page for pure-tracing young boxes.
    Nursery,
    /// Dedicated recycled pure-uncounted bitmap page currently backing `nursery_alloc[class]`.
    UncountedCurrent,
    /// In the list of its class's partial pages with at least 25% free slots.
    PartialSparse,
    /// In the list of its class's partial pages with fewer than 25% free slots.
    PartialDense,
    /// No free slot, and in no list.
    Full,
    /// In the pool of empty pages.
    Empty,
}

/// Returns a 4-word bitmask with bits `0..count` set (`count <= 256`).
#[inline]
pub(crate) const fn slot_mask(count: usize) -> [u64; 4] {
    let mut mask = [0u64; 4];
    let mut w = 0;
    while w < 4 {
        let start = w * 64;
        if count > start {
            let rem = count - start;
            mask[w] = if rem >= 64 {
                u64::MAX
            } else {
                (1u64 << rem) - 1
            };
        }
        w += 1;
    }
    mask
}

/// Minimum box size class that tracks recycled slots in a per-page 256-bit
/// bitmap (`Page::free_bits`) instead of an intrusive free list.
///
/// Every class `>= BITMAP_MIN_CLASS` holds at most `(16 KiB - 128) / 64 = 254 <= 256`
/// slots per page, eliminating both serial pointer-chasing on allocation and
/// dead-slot writes during sweep.
pub(crate) const BITMAP_MIN_CLASS: usize = 8;
pub(crate) const SLOT_RECIP_SHIFT: u32 = 20;
#[allow(clippy::cast_possible_truncation)]
const SLOT_RECIP: [u32; CLASSES] = {
    let mut table = [0u32; CLASSES];
    let mut class = BITMAP_MIN_CLASS;
    while class < CLASSES {
        let stride = (class * BOX_ALIGNMENT) as u64;
        let recip = (1u64 << SLOT_RECIP_SHIFT).div_ceil(stride);
        assert!(recip <= u32::MAX as u64);
        let cap = (PAGE_SIZE - Page::FIRST_SLOT) / (class * BOX_ALIGNMENT);
        assert!(cap <= 256);
        let mut i = 0;
        while i < cap {
            let off = (i * class * BOX_ALIGNMENT) as u64;
            assert!(((off * recip) >> SLOT_RECIP_SHIFT) as usize == i);
            i += 1;
        }
        table[class] = recip as u32;
        class += 1;
    }
    table
};

/// Returns the fixed-point reciprocal multiplier `(off * recip) >> SLOT_RECIP_SHIFT`
/// mapping byte offset from `Page::FIRST_SLOT` to slot index for `class`.
#[inline]
pub(crate) const fn slot_recip(class: usize) -> u32 {
    SLOT_RECIP[class]
}

#[derive(Debug)]
#[repr(C)]
pub(crate) struct Page {
    // === Cache line 0 (bytes 0..64): hot GC marking (`mark_uncounted_slot`) and page metadata ===
    /// 256-bit mark-slot bitmap for `Nursery` and dedicated `uncounted` bitmap pages (`class >= BITMAP_MIN_CLASS`).
    mark_bits: [Cell<u64>; 4],
    /// The size class of the page, unless it is empty.
    class: Cell<u8>,
    /// Set by `Tracer` if at least one box on this nursery page was marked live.
    has_survivors: Cell<bool>,
    /// Set if any box on this nursery / uncounted page may require `finalize_and_drop_fn` on sweep.
    has_non_trivial_drop: Cell<bool>,
    /// Whether the class is one of the raw classes, whose slots hold untraced memory (A10).
    raw: Cell<bool>,
    state: Cell<PageState>,
    /// Set while this page belongs to `Arena::uncounted_all_pages` (dedicated pure-uncounted bitmap page).
    uncounted: Cell<bool>,
    /// Set while this uncounted bitmap page is recorded in `Arena::dirty_uncounted_pages`.
    dirty_uncounted: Cell<bool>,
    _pad0: u8,
    /// `size_of::<GcBox<T>>()` charged per box on this nursery / uncounted bitmap page.
    nursery_head_size: Cell<u16>,
    _pad1: u16,
    /// The number of slots in `free` or `free_bits`.
    released: Cell<u32>,
    /// The number of slots in the page.
    capacity: Cell<u32>,
    /// Number of bump-allocated slots in this page while in `PageState::Nursery`.
    nursery_allocated: Cell<u32>,
    /// Index of this page in `Arena::uncounted_all_pages` while `uncounted == true`.
    uncounted_index: Cell<u32>,
    _pad2: u32,
    // === Cache line 1 (bytes 64..128): allocation & page-list links ===
    /// 256-bit free-slot bitmap for recycled box pages and uncounted bitmap pages (`class >= BITMAP_MIN_CLASS`).
    free_bits: [Cell<u64>; 4],
    /// Slots released since the class last took this page's free list (used for
    /// `raw` pages and box classes `< BITMAP_MIN_CLASS`).
    free: Cell<Option<Slot>>,
    /// The neighbours in the list of the class's pages with free slots. A free page or nursery
    /// page uses `next` for its singly-linked list (`Chunk::free` or `Arena::nursery_pages`).
    prev: Cell<Option<NonNull<Page>>>,
    next: Cell<Option<NonNull<Page>>>,
    _pad3: u64,
    // === Cache line 2 (bytes 128..160): non-trivial drop bitmap (untouched on trivial pages) ===
    /// 256-bit non-trivial-drop bitmap for `Nursery` and dedicated `uncounted` bitmap pages (`class >= BITMAP_MIN_CLASS`).
    non_trivial_drop_bits: [Cell<u64>; 4],
}

impl Page {
    #[cfg(target_vendor = "apple")]
    const SLOT_START_ALIGN: usize = 128;
    #[cfg(not(target_vendor = "apple"))]
    const SLOT_START_ALIGN: usize = 64;

    pub(crate) const FIRST_SLOT: usize = size_of::<Self>().next_multiple_of(Self::SLOT_START_ALIGN);
    pub(crate) const HAS_NON_TRIVIAL_DROP_OFFSET: usize =
        std::mem::offset_of!(Self, has_non_trivial_drop);
    pub(crate) const NON_TRIVIAL_DROP_BITS_OFFSET: usize =
        std::mem::offset_of!(Self, non_trivial_drop_bits);

    /// Writes the header of a page that was never used.
    ///
    /// # Safety
    ///
    /// The page must be a page of a chunk that the arena owns, and must not be in use.
    unsafe fn init(page: NonNull<Self>) {
        // SAFETY: The page is within its chunk, aligned, and unused.
        unsafe {
            page.write(Self {
                mark_bits: [const { Cell::new(0) }; 4],
                class: Cell::new(0),
                has_survivors: Cell::new(false),
                has_non_trivial_drop: Cell::new(false),
                raw: Cell::new(false),
                state: Cell::new(PageState::Empty),
                uncounted: Cell::new(false),
                dirty_uncounted: Cell::new(false),
                _pad0: 0,
                nursery_head_size: Cell::new(0),
                _pad1: 0,
                released: Cell::new(0),
                capacity: Cell::new(0),
                nursery_allocated: Cell::new(0),
                uncounted_index: Cell::new(0),
                _pad2: 0,
                free_bits: [const { Cell::new(0) }; 4],
                free: Cell::new(None),
                prev: Cell::new(None),
                next: Cell::new(None),
                _pad3: 0,
                non_trivial_drop_bits: [const { Cell::new(0) }; 4],
            });
        };
    }

    #[inline]
    fn clear_free_bits(&self) {
        for w in &self.free_bits {
            w.set(0);
        }
    }

    #[inline]
    fn clear_mark_bits(&self) {
        for w in &self.mark_bits {
            w.set(0);
        }
    }

    #[inline]
    fn clear_non_trivial_drop_bits(&self) {
        for w in &self.non_trivial_drop_bits {
            w.set(0);
        }
    }

    #[inline]
    fn get_non_trivial_drop_bits(&self) -> [u64; 4] {
        [
            self.non_trivial_drop_bits[0].get(),
            self.non_trivial_drop_bits[1].get(),
            self.non_trivial_drop_bits[2].get(),
            self.non_trivial_drop_bits[3].get(),
        ]
    }

    /// Clears `free_bits` from `non_trivial_drop_bits` and resets `has_non_trivial_drop` to
    /// `false` once no live slot on this page requires a non-trivial drop.
    #[inline]
    fn retain_live_non_trivial_drop_bits(&self, free_bits: [u64; 4]) {
        if !self.has_non_trivial_drop.get() {
            return;
        }
        let mut any = 0u64;
        for (dst, free_w) in self.non_trivial_drop_bits.iter().zip(free_bits) {
            let rem = dst.get() & !free_w;
            dst.set(rem);
            any |= rem;
        }
        if any == 0 {
            self.has_non_trivial_drop.set(false);
        }
    }

    #[inline]
    fn get_free_bits(&self) -> [u64; 4] {
        [
            self.free_bits[0].get(),
            self.free_bits[1].get(),
            self.free_bits[2].get(),
            self.free_bits[3].get(),
        ]
    }

    #[inline]
    fn set_free_bits(&self, bits: [u64; 4]) {
        for (dst, val) in self.free_bits.iter().zip(bits) {
            dst.set(val);
        }
    }

    #[inline]
    fn get_mark_bits(&self) -> [u64; 4] {
        [
            self.mark_bits[0].get(),
            self.mark_bits[1].get(),
            self.mark_bits[2].get(),
            self.mark_bits[3].get(),
        ]
    }

    /// Takes up to `max_slots` (`>= 1`) free slots from the next non-empty 64-slot bitmap word
    /// of `self`, returning `(first_slot, block_base, remaining_bits, word_idx, taken_count)`.
    #[inline]
    unsafe fn take_bitmap_word_capped(
        page: NonNull<Self>,
        class: usize,
        max_slots: usize,
    ) -> Option<(Slot, *mut u8, u64, u8, u8)> {
        let page_ref = unsafe { page.as_ref() };
        let stride = class * BOX_ALIGNMENT;
        let max_slots = max_slots.max(1);
        for (w, cell) in page_ref.free_bits.iter().enumerate() {
            let bits = cell.get();
            if bits != 0 {
                let avail = bits.count_ones() as usize;
                let (taken, leftover, taken_count) = if avail <= max_slots {
                    (bits, 0u64, avail)
                } else {
                    let mut rem = bits;
                    let mut taken = 0u64;
                    for _ in 0..max_slots {
                        let lowest = rem & rem.wrapping_neg();
                        taken |= lowest;
                        rem ^= lowest;
                    }
                    (taken, rem, max_slots)
                };
                cell.set(leftover);
                #[allow(clippy::cast_possible_truncation)]
                page_ref
                    .released
                    .set(page_ref.released.get() - (taken_count as u32));
                let bit = taken.trailing_zeros() as usize;
                let rest = taken & (taken - 1);
                let base = page.cast::<u8>().as_ptr();
                // SAFETY: `FIRST_SLOT + (w * 64 + bit) * stride < PAGE_SIZE`.
                let block_base = unsafe { base.add(Self::FIRST_SLOT + w * 64 * stride) };
                let first = unsafe { NonNull::new_unchecked(block_base.add(bit * stride)) };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                {
                    let mut pf_bits = rest;
                    for _ in 0..4 {
                        if pf_bits == 0 {
                            break;
                        }
                        let pb = pf_bits.trailing_zeros() as usize;
                        pf_bits &= pf_bits - 1;
                        let pf = unsafe { block_base.add(pb * stride) };
                        crate::prefetch_write(pf);
                        if class > 8 {
                            crate::prefetch_write(pf.wrapping_add(64));
                        }
                    }
                }
                #[allow(clippy::cast_possible_truncation)]
                return Some((first, block_base, rest, w as u8, taken_count as u8));
            }
        }
        None
    }

    /// Takes the next non-empty 64-slot bitmap word from `self`, returning
    /// `(first_slot, block_base, remaining_bits)`.
    #[inline]
    unsafe fn take_bitmap_word(page: NonNull<Self>, class: usize) -> Option<(Slot, *mut u8, u64)> {
        let page_ref = unsafe { page.as_ref() };
        let stride = class * BOX_ALIGNMENT;
        for (w, cell) in page_ref.free_bits.iter().enumerate() {
            let bits = cell.get();
            if bits != 0 {
                cell.set(0);
                page_ref
                    .released
                    .set(page_ref.released.get() - bits.count_ones());
                let bit = bits.trailing_zeros() as usize;
                let rest = bits & (bits - 1);
                let base = page.cast::<u8>().as_ptr();
                // SAFETY: `FIRST_SLOT + (w * 64 + bit) * stride < PAGE_SIZE`.
                let block_base = unsafe { base.add(Self::FIRST_SLOT + w * 64 * stride) };
                let first = unsafe { NonNull::new_unchecked(block_base.add(bit * stride)) };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                {
                    let mut pf_bits = rest;
                    for _ in 0..4 {
                        if pf_bits == 0 {
                            break;
                        }
                        let pb = pf_bits.trailing_zeros() as usize;
                        pf_bits &= pf_bits - 1;
                        let pf = unsafe { block_base.add(pb * stride) };
                        crate::prefetch_write(pf);
                        if class > 8 {
                            crate::prefetch_write(pf.wrapping_add(64));
                        }
                    }
                }
                return Some((first, block_base, rest));
            }
        }
        None
    }

    /// The page that holds a slot.
    #[inline]
    fn of(slot: Slot) -> NonNull<Self> {
        slot.map_addr(|address| {
            // SAFETY: A page is aligned to PAGE_SIZE and its base is non-null. Rounding the
            // address of one of its slots down gives that base.
            unsafe { NonZeroUsize::new_unchecked(address.get() & !(PAGE_SIZE - 1)) }
        })
        .cast()
    }
}

const _: () = assert!(size_of::<Page>() <= Page::FIRST_SLOT);
const _: () = assert!(std::mem::offset_of!(Page, mark_bits) == 0);
const _: () = assert!(std::mem::offset_of!(Page, class) < 64);
const _: () = assert!(std::mem::offset_of!(Page, has_survivors) < 64);
const _: () = assert!(std::mem::offset_of!(Page, has_non_trivial_drop) < 64);
const _: () = assert!(std::mem::offset_of!(Page, free_bits) == 64);
#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::offset_of!(Page, non_trivial_drop_bits) == 128);
const _: () = assert!(CLASSES <= u128::BITS as usize);

/// A set of the pages of a chunk, one bit for each page index.
type PageSet = u128;
const _: () = assert!(CHUNK_PAGES <= PageSet::BITS as usize);

#[derive(Debug)]
struct Chunk {
    /// Free pages whose headers are used, linked through `Page::next`.
    free: Cell<Option<NonNull<Page>>>,
    /// The number of free pages: those in `free`, and the clean pages.
    free_count: Cell<usize>,
    /// Free pages that were never used or whose memory was released (A8).
    clean: Cell<PageSet>,
    /// Pages in released system pages that were not used since (A9). A subset of `clean`.
    released: Cell<PageSet>,
    /// The neighbours in the arena's list of chunks with free pages.
    prev: Cell<Option<NonNull<Chunk>>>,
    next: Cell<Option<NonNull<Chunk>>>,
    /// The neighbours in the arena's list of all mapped chunks.
    all_prev: Cell<Option<NonNull<Chunk>>>,
    all_next: Cell<Option<NonNull<Chunk>>>,
}

impl Chunk {
    /// The pages of a chunk that serve classes. The first page holds the header.
    const PAGES: usize = CHUNK_PAGES - 1;
    /// The set of those pages.
    const ALL: PageSet = (PageSet::MAX >> (PageSet::BITS as usize - CHUNK_PAGES)) & !1;

    fn new() -> NonNull<Self> {
        let chunk = system::map().cast::<Self>();
        // SAFETY: The fresh allocation is large and aligned enough for Chunk.
        unsafe {
            chunk.write(Self {
                free: Cell::new(None),
                free_count: Cell::new(Self::PAGES),
                clean: Cell::new(Self::ALL),
                released: Cell::new(0),
                prev: Cell::new(None),
                next: Cell::new(None),
                all_prev: Cell::new(None),
                all_next: Cell::new(None),
            });
        };
        chunk
    }

    /// # Safety
    ///
    /// The arena must own the chunk, all its pages must be free, and it must be in no list.
    unsafe fn free(chunk: NonNull<Self>) {
        // SAFETY: Chunk::new mapped the chunk, and the header needs no drop.
        unsafe { system::unmap(chunk.cast()) };
    }

    /// The page with an index.
    #[inline]
    fn page(chunk: NonNull<Self>, index: usize) -> NonNull<Page> {
        debug_assert!(index < CHUNK_PAGES);
        // SAFETY: The index is within the chunk.
        unsafe { chunk.cast::<u8>().add(index * PAGE_SIZE) }.cast()
    }

    /// The index of a page in its chunk.
    #[inline]
    fn index_of(page: NonNull<Page>) -> usize {
        (page.addr().get() & (CHUNK_SIZE - 1)) / PAGE_SIZE
    }

    /// The chunk that holds a page.
    #[inline]
    fn of(page: NonNull<Page>) -> NonNull<Self> {
        page.map_addr(|address| {
            // SAFETY: A chunk is aligned to CHUNK_SIZE and its base is non-null. Rounding the
            // address of one of its pages down gives that base.
            unsafe { NonZeroUsize::new_unchecked(address.get() & !(CHUNK_SIZE - 1)) }
        })
        .cast()
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PageList {
    current: Option<NonNull<Page>>,
    /// Partial pages with at least 25% free slots (preferred on refill).
    partial_sparse: Option<NonNull<Page>>,
    /// Partial pages with fewer than 25% free slots.
    partial_dense: Option<NonNull<Page>>,
}

/// Sweep metadata snapshot for a dedicated pure-uncounted bitmap page.
pub(crate) struct UncountedPageMeta {
    pub(crate) class: usize,
    pub(crate) capacity: usize,
    pub(crate) head_size: usize,
    pub(crate) released: u32,
    pub(crate) has_non_trivial_drop: bool,
    pub(crate) free_bits: [u64; 4],
    pub(crate) mark_bits: [u64; 4],
    pub(crate) non_trivial_drop_bits: [u64; 4],
    pub(crate) first_slot: *mut u8,
}

/// See `Arena::usage`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ArenaUsage {
    /// The memory of all chunks, with their headers and the pages that were never used.
    pub(crate) mapped: usize,
    /// Pages that serve a size class.
    pub(crate) live: usize,
    /// Free pages whose memory the arena keeps: free pages that are not clean (A8).
    pub(crate) free: usize,
}

/// Result of reserving a batch of raw slots from [`Arena::reserve_raw_batch`].
pub(crate) enum RawBatch {
    /// A contiguous bump region `[spare_ptr, spare_end)` holding `cached` unlinked spare slots.
    Bump {
        first: Slot,
        spare_ptr: *mut u8,
        spare_end: *mut u8,
        cached: usize,
    },
    /// `cached` recycled free-list slots were pushed directly into the caller's stack.
    Pushed { first: Slot, cached: usize },
}

/// Per-class fast allocation cursor for the current page.
///
/// A class is in one of two modes:
/// - **Bump mode** (`end` non-null): slots `[ptr, end)` are uninitialized contiguous slots of
///   the current fresh/retired page. Allocation advances `ptr` by `class * BOX_ALIGNMENT` with
///   no dependent memory load.
/// - **Free-list mode** (`end` null): `ptr` is the head of a linked list of recycled slots from
///   a partial page or from slots released back into the current page, or null when empty.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct FastAlloc {
    pub(crate) ptr: *mut u8,
    pub(crate) end: *mut u8,
    pub(crate) bits: u64,
}

impl FastAlloc {
    const EMPTY: Self = Self {
        ptr: std::ptr::null_mut(),
        end: std::ptr::null_mut(),
        bits: 0,
    };

    #[inline]
    const fn bump(start: *mut u8, end: *mut u8) -> Self {
        Self {
            ptr: start,
            end,
            bits: 0,
        }
    }

    #[inline]
    const fn freelist(head: Option<Slot>) -> Self {
        Self {
            ptr: match head {
                Some(slot) => slot.as_ptr(),
                None => std::ptr::null_mut(),
            },
            end: std::ptr::null_mut(),
            bits: 0,
        }
    }

    #[inline]
    const fn bitmap(block_base: *mut u8, bits: u64) -> Self {
        Self {
            ptr: block_base,
            end: std::ptr::null_mut(),
            bits,
        }
    }
}

/// Per-class fast cursor and uniform `head_size` for active pure-tracing young allocations.
///
/// Serves either a fresh bump nursery page (`ptr < end`, `bits == 0`) or a 64-slot free-bitmap
/// block from a recycled dedicated pure-uncounted bitmap page (`end == null`, `bits != 0`,
/// `class >= BITMAP_MIN_CLASS`). Kept at 32 bytes (power-of-two stride `class << 5`) at the start
/// of [`Arena`] so hot JIT allocation touches a single cache line with zero `bytes_allocated` or
/// `uncounted_young` traffic.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct NurseryAlloc {
    pub(crate) ptr: *mut u8,
    pub(crate) end: *mut u8,
    pub(crate) head_size: usize,
    pub(crate) bits: u64,
}

impl NurseryAlloc {
    const EMPTY: Self = Self {
        ptr: std::ptr::null_mut(),
        end: std::ptr::null_mut(),
        head_size: 0,
        bits: 0,
    };

    /// Sentinel state (`ptr > end`, `bits == 0`) indicating a `< BITMAP_MIN_CLASS` nursery class
    /// temporarily delegated to `box_alloc` partial-page reuse while `free_pages == 0`.
    const DELEGATED: Self = Self {
        ptr: std::ptr::without_provenance_mut(1),
        end: std::ptr::null_mut(),
        head_size: 0,
        bits: 0,
    };

    #[inline]
    const fn bump(start: *mut u8, end: *mut u8, head_size: usize) -> Self {
        Self {
            ptr: start,
            end,
            head_size,
            bits: 0,
        }
    }

    #[inline]
    const fn bitmap(block_base: *mut u8, bits: u64, head_size: usize) -> Self {
        Self {
            ptr: block_base,
            end: std::ptr::null_mut(),
            head_size,
            bits,
        }
    }
}

#[derive(Debug)]
#[repr(C)]
pub(crate) struct Arena {
    /// Fast allocation cursors for pure-tracing young nursery and recycled uncounted bitmap pages,
    /// placed first so hot JIT fast-slot allocation touches one cache line per size class.
    pub(crate) nursery_alloc: [NurseryAlloc; CLASSES],
    /// Fast allocation cursors of each box class's current page, separated from page metadata so
    /// hot allocation indexes by `class << 4` with no multiply.
    pub(crate) box_alloc: [FastAlloc; CLASSES],
    box_pages: [PageList; CLASSES],
    /// Dedicated partial lists for pure-uncounted bitmap pages (`class >= BITMAP_MIN_CLASS`).
    uncounted_pages: [PageList; CLASSES],
    /// Active bump nursery page per size class (also linked in `nursery_pages`).
    nursery_current: [Option<NonNull<Page>>; CLASSES],
    /// Active recycled pure-uncounted bitmap page per size class currently backing `nursery_alloc`.
    uncounted_current: [Option<NonNull<Page>>; CLASSES],
    /// Bitmap word index (`0..4`) currently held in `nursery_alloc[class].bits` for `uncounted_current`.
    uncounted_word: [u8; CLASSES],
    /// Number of slots initially taken into `nursery_alloc[class]` (including the returned first slot).
    uncounted_word_taken: [u8; CLASSES],
    /// Singly-linked list (via `Page::next`) of all active and filled `PageState::Nursery` pages
    /// awaiting minor/full nursery sweep.
    nursery_pages: Option<NonNull<Page>>,
    /// All active dedicated pure-uncounted bitmap pages (`class >= BITMAP_MIN_CLASS`), swept via
    /// per-page `mark_bits` on full collections without per-object `uncounted_old` lists.
    uncounted_all_pages: Vec<NonNull<Page>>,
    /// Subset of `uncounted_all_pages` that received young allocations (or `retained_young`
    /// demotions) since the last GC, paired with each page's pre-mutator `old_mark` bitmask.
    dirty_uncounted_pages: Vec<(NonNull<Page>, [u64; 4])>,
    /// Bitset of size classes with a live `nursery_current[class]` or `uncounted_current[class]`.
    nursery_active_classes: u128,
    /// Bitset of `< BITMAP_MIN_CLASS` size classes temporarily delegated (`DELEGATED`) to `box_alloc`.
    nursery_delegated_classes: u128,
    /// Total boxes allocated on filled nursery pages and closed uncounted bitmap words.
    nursery_full_objects: usize,
    /// The classes of raw slots (A10). Their pages hold no boxes.
    raw_alloc: [FastAlloc; CLASSES],
    raw_pages: [PageList; CLASSES],
    /// Raw slots that are reserved and not released.
    raw_live: usize,
    /// Boxes already dropped whose trailing storage still leases the slot.
    deferred_boxes: usize,
    /// The first of the chunks with free pages.
    chunks_with_free: Option<NonNull<Chunk>>,
    /// The first of all mapped chunks owned by this arena.
    all_chunks: Option<NonNull<Chunk>>,
    /// Chunks retired while `defer_chunk_free` is active, linked through `Chunk::all_next`,
    /// kept mapped so Phase 0.5 vector scans can safely read already-dropped `GcHeader`s.
    deferred_chunks: Option<NonNull<Chunk>>,
    /// The free pages of all chunks.
    free_pages: usize,
    /// Free pages to keep between full collections, in whole chunks.
    pool_pages: usize,
    /// Chunks taken from the allocator and not given back.
    chunks: usize,
    /// The clean pages of those chunks (A8).
    clean_pages: usize,
    /// When `true`, `retire` defers `Chunk::free` into `deferred_chunks` until cleared.
    defer_chunk_free: bool,
    /// Set by `Collector::dump` so `Arena::drop` unmaps chunks directly without needing
    /// per-slot arena releases for boxes dropped during heap shutdown.
    shutting_down: bool,
}

impl Default for Arena {
    fn default() -> Self {
        Self {
            nursery_alloc: [NurseryAlloc::EMPTY; CLASSES],
            box_alloc: [FastAlloc::EMPTY; CLASSES],
            box_pages: [PageList::default(); CLASSES],
            uncounted_pages: [PageList::default(); CLASSES],
            nursery_current: [None; CLASSES],
            uncounted_current: [None; CLASSES],
            uncounted_word: [0; CLASSES],
            uncounted_word_taken: [0; CLASSES],
            nursery_pages: None,
            uncounted_all_pages: Vec::new(),
            dirty_uncounted_pages: Vec::new(),
            nursery_active_classes: 0,
            nursery_delegated_classes: 0,
            nursery_full_objects: 0,
            raw_alloc: [FastAlloc::EMPTY; CLASSES],
            raw_pages: [PageList::default(); CLASSES],
            raw_live: 0,
            deferred_boxes: 0,
            chunks_with_free: None,
            all_chunks: None,
            deferred_chunks: None,
            free_pages: 0,
            pool_pages: POOL_PAGES,
            chunks: 0,
            clean_pages: 0,
            defer_chunk_free: false,
            shutting_down: false,
        }
    }
}

impl Arena {
    #[inline]
    pub(crate) const fn fits<T: Trace + 'static>() -> bool {
        size_of::<GcBox<T>>() <= MAX_BOX_SIZE && align_of::<GcBox<T>>() <= BOX_ALIGNMENT
    }

    #[inline]
    pub(crate) const fn class_of<T: Trace + 'static>() -> usize {
        size_of::<GcBox<T>>().div_ceil(BOX_ALIGNMENT)
    }

    /// Counts a box whose head dropped while a lease of its trailing storage lives.
    pub(crate) fn defer_box_release(&mut self) {
        self.deferred_boxes += 1;
    }

    /// Enables or disables deferred chunk unmapping during Phase 0.5 zero-RC cascade.
    /// Disabling immediately unmaps any chunks queued in `deferred_chunks`.
    pub(crate) fn set_defer_chunk_free(&mut self, defer: bool) {
        self.defer_chunk_free = defer;
        if !defer {
            self.flush_deferred_chunks();
        }
    }

    /// Unmaps all chunks whose `Chunk::free` was deferred while `defer_chunk_free` was active.
    pub(crate) fn flush_deferred_chunks(&mut self) {
        while let Some(chunk) = self.deferred_chunks {
            // SAFETY: Each chunk in `deferred_chunks` is owned by this arena, has all pages
            // free, and was unlinked from `chunks_with_free` and `all_chunks`.
            self.deferred_chunks = unsafe { chunk.as_ref() }.all_next.take();
            // SAFETY: See above.
            unsafe { Chunk::free(chunk) };
        }
    }

    /// Marks the arena as shutting down during `Collector::dump`, allowing `Arena::drop` to
    /// unmap all chunks directly once no raw slots or trailing leases outlive the heap.
    pub(crate) fn begin_shutdown(&mut self) {
        self.shutting_down = true;
    }

    #[cfg(test)]
    pub(crate) const fn deferred_boxes(&self) -> usize {
        self.deferred_boxes
    }

    /// Marks `slot` in its page's `mark_bits` bitmap (when `class >= BITMAP_MIN_CLASS`) and flags
    /// `has_survivors` for young boxes so nursery and uncounted-page sweep can inspect live slots
    /// without reading surviving objects.
    ///
    /// # Safety
    ///
    /// `slot` must lie within a live arena `Page` owned by this thread's collector.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn mark_uncounted_slot(slot: Slot, is_young: bool) {
        // SAFETY: Caller guarantees `slot` lies within a live arena `Page`.
        let page = unsafe { Page::of(slot).as_ref() };
        let class = usize::from(page.class.get());
        if class >= BITMAP_MIN_CLASS {
            let off = (slot.as_ptr().addr() & (PAGE_SIZE - 1)) - Page::FIRST_SLOT;
            // SAFETY: `BITMAP_MIN_CLASS <= class < CLASSES`.
            let recip = unsafe { *SLOT_RECIP.get_unchecked(class) } as usize;
            let idx = (off * recip) >> SLOT_RECIP_SHIFT;
            // SAFETY: `idx < capacity <= 256`, so `idx >> 6 < 4`.
            let word = unsafe { page.mark_bits.get_unchecked(idx >> 6) };
            word.set(word.get() | (1u64 << (idx & 63)));
        }
        if is_young && !page.has_survivors.get() {
            page.has_survivors.set(true);
        }
    }

    /// Marks the containing arena page (and slot bit for `class >= BITMAP_MIN_CLASS`) as holding
    /// a non-trivial-drop box.
    ///
    /// # Safety
    ///
    /// `slot` must lie within a live arena `Page` owned by this thread's collector.
    #[inline]
    pub(crate) unsafe fn mark_nursery_non_trivial(slot: Slot) {
        // SAFETY: Caller guarantees `slot` lies within a live arena `Page`.
        let page = unsafe { Page::of(slot).as_ref() };
        let class = usize::from(page.class.get());
        if class >= BITMAP_MIN_CLASS {
            let off = (slot.as_ptr().addr() & (PAGE_SIZE - 1)) - Page::FIRST_SLOT;
            // SAFETY: `BITMAP_MIN_CLASS <= class < CLASSES`.
            let recip = unsafe { *SLOT_RECIP.get_unchecked(class) } as usize;
            let idx = (off * recip) >> SLOT_RECIP_SHIFT;
            // SAFETY: `idx < capacity <= 256`, so `idx >> 6 < 4`.
            let word = unsafe { page.non_trivial_drop_bits.get_unchecked(idx >> 6) };
            word.set(word.get() | (1u64 << (idx & 63)));
        }
        if !page.has_non_trivial_drop.get() {
            page.has_non_trivial_drop.set(true);
        }
    }

    /// Allocates a slot from the active nursery bump cursor or recycled uncounted bitmap word of
    /// `class` if its uniform head size matches `head_size`, returning `None` when exhausted,
    /// inactive, or serving a different head size.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn try_reserve_nursery_class(
        &mut self,
        class: usize,
        head_size: usize,
    ) -> Option<Slot> {
        debug_assert!(class > 0 && class < CLASSES);
        // SAFETY: Callers only pass valid box size classes `1..CLASSES`.
        let alloc = unsafe { self.nursery_alloc.get_unchecked_mut(class) };
        let ptr = alloc.ptr;
        if ptr.addr() < alloc.end.addr() && alloc.head_size == head_size {
            // SAFETY: `ptr < end` lies within the current bump nursery page, aligned to
            // `class * BOX_ALIGNMENT`, so `ptr` is non-null and advancing stays in bounds.
            alloc.ptr = unsafe { ptr.add(class * BOX_ALIGNMENT) };
            return Some(unsafe { NonNull::new_unchecked(ptr) });
        }
        if class >= BITMAP_MIN_CLASS {
            let bits = alloc.bits;
            if bits != 0 && alloc.head_size == head_size {
                let bit = bits.trailing_zeros() as usize;
                alloc.bits = bits & (bits - 1);
                let stride = class * BOX_ALIGNMENT;
                // SAFETY: `bit` is a valid free slot index within the current 64-slot block.
                let slot = unsafe { NonNull::new_unchecked(ptr.add(bit * stride)) };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                {
                    let pf = slot.as_ptr().wrapping_add(4 * stride);
                    crate::prefetch_write(pf);
                    if class > 8 {
                        crate::prefetch_write(pf.wrapping_add(64));
                    }
                }
                return Some(slot);
            }
        }
        None
    }

    /// Returns whether `nursery_alloc[class]` is currently delegated (`ptr > end`, `bits == 0`) to
    /// recycled partial pages in `box_alloc[class]` (only used for `class < BITMAP_MIN_CLASS`).
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn nursery_class_is_delegated(&self, class: usize) -> bool {
        debug_assert!(class > 0 && class < CLASSES);
        // SAFETY: Callers only pass valid box size classes `1..CLASSES`.
        let alloc = unsafe { self.nursery_alloc.get_unchecked(class) };
        alloc.ptr.addr() > alloc.end.addr() && alloc.bits == 0
    }

    /// Returns whether `uncounted_current[class]` is active with matching `head_size` and has
    /// remaining free slots in its page bitmap.
    #[inline]
    pub(crate) fn has_uncounted_current_words(&self, class: usize, head_size: usize) -> bool {
        if let Some(page) = self.uncounted_current[class] {
            // SAFETY: The arena owns `uncounted_current[class]`.
            let page_ref = unsafe { page.as_ref() };
            usize::from(page_ref.nursery_head_size.get()) == head_size
                && page_ref.released.get() > 0
        } else {
            false
        }
    }

    /// Closes the current 64-slot bitmap word on `uncounted_current[class]` while keeping the
    /// page active as `UncountedCurrent`, returning refunded unused bytes.
    #[cold]
    #[inline(never)]
    pub(crate) fn close_uncounted_word(&mut self, class: usize) -> usize {
        debug_assert!((BITMAP_MIN_CLASS..CLASSES).contains(&class));
        let page = self.uncounted_current[class].expect("uncounted_current must be active");
        let alloc = self.nursery_alloc[class];
        self.nursery_alloc[class] = NurseryAlloc::EMPTY;
        let rem_bits = alloc.bits;
        let rem_count = rem_bits.count_ones();
        let taken = u32::from(self.uncounted_word_taken[class]);
        debug_assert!(taken >= rem_count);
        self.nursery_full_objects += (taken - rem_count) as usize;
        self.uncounted_word_taken[class] = 0;
        if rem_count > 0 {
            // SAFETY: The arena owns `page`.
            let page_ref = unsafe { page.as_ref() };
            let w = usize::from(self.uncounted_word[class]);
            let prev = page_ref.free_bits[w].get();
            debug_assert_eq!(prev & rem_bits, 0);
            page_ref.free_bits[w].set(prev | rem_bits);
            page_ref.released.set(page_ref.released.get() + rem_count);
        }
        (rem_count as usize) * alloc.head_size
    }

    /// Releases an active `uncounted_current[class]` page (after its word was already closed via
    /// [`Self::close_uncounted_word`]) back into `uncounted_pages[class]` (`Full` / `Partial*`).
    #[cold]
    #[inline(never)]
    pub(crate) fn release_uncounted_current(&mut self, class: usize) {
        let Some(page) = self.uncounted_current[class].take() else {
            return;
        };
        self.nursery_active_classes &= !(1u128 << class);
        self.nursery_alloc[class] = NurseryAlloc::EMPTY;
        // SAFETY: The arena owns `page`.
        let page_ref = unsafe { page.as_ref() };
        debug_assert_eq!(page_ref.state.get(), PageState::UncountedCurrent);
        let released = page_ref.released.get();
        if released == 0 {
            page_ref.state.set(PageState::Full);
        } else {
            let target = if Self::is_sparse_partial(released, page_ref.capacity.get()) {
                PageState::PartialSparse
            } else {
                PageState::PartialDense
            };
            self.link(page, target);
        }
    }

    /// Takes the next non-empty bitmap word from the active `uncounted_current[class]` page,
    /// capped to `max_slots`, returning `(first_slot, charged_bytes)`.
    #[cold]
    #[inline(never)]
    pub(crate) fn refill_uncounted_current_word(
        &mut self,
        class: usize,
        head_size: usize,
        max_slots: usize,
    ) -> Option<(Slot, usize)> {
        let page = self.uncounted_current[class]?;
        // SAFETY: The arena owns `page`, which is `PageState::UncountedCurrent`.
        let (first, block_base, rest, word_idx, taken_count) =
            unsafe { Page::take_bitmap_word_capped(page, class, max_slots) }?;
        self.uncounted_word[class] = word_idx;
        self.uncounted_word_taken[class] = taken_count;
        self.nursery_active_classes |= 1u128 << class;
        self.nursery_alloc[class] = NurseryAlloc::bitmap(block_base, rest, head_size);
        Some((first, usize::from(taken_count) * head_size))
    }

    /// Closes the active nursery or uncounted page of `class` (if any), recording its exact
    /// allocated count and returning any pre-charged unused bytes to refund to `bytes_allocated`.
    #[cold]
    #[inline(never)]
    pub(crate) fn close_nursery_class(&mut self, class: usize) -> usize {
        debug_assert!(class > 0 && class < CLASSES);
        if self.uncounted_current[class].is_some() {
            let refunded = self.close_uncounted_word(class);
            self.release_uncounted_current(class);
            return refunded;
        }
        let Some(prev) = self.nursery_current[class].take() else {
            return 0;
        };
        let alloc = self.nursery_alloc[class];
        self.nursery_active_classes &= !(1u128 << class);
        self.nursery_alloc[class] = NurseryAlloc::EMPTY;
        // SAFETY: `prev` is a `PageState::Nursery` page owned by this arena.
        let prev_ref = unsafe { prev.as_ref() };
        let first_slot = prev.cast::<u8>().as_ptr().addr() + Page::FIRST_SLOT;
        let stride = class * BOX_ALIGNMENT;
        let allocated = (alloc.ptr.addr() - first_slot) / stride;
        let unused = (alloc.end.addr() - alloc.ptr.addr()) / stride;
        debug_assert!(allocated >= 1 && allocated <= prev_ref.capacity.get() as usize);
        prev_ref
            .nursery_allocated
            .set(u32::try_from(allocated).expect("page slots fit in u32"));
        self.nursery_full_objects += allocated;
        unused * alloc.head_size
    }

    /// Refills `nursery_alloc[class]` with either a recycled sparse pure-uncounted bitmap page
    /// (when `class >= BITMAP_MIN_CLASS` and `free_pages == 0`) or a fresh bump nursery page of
    /// uniform `head_size`, capped to `max_slots` slots, returning `(first_slot, charged_bytes)`.
    ///
    /// Caller must call [`Self::close_nursery_class`] first if a page is active for `class`.
    /// Returns `None` only for `class < BITMAP_MIN_CLASS` when delegating to `box_alloc[class]`.
    #[cold]
    #[inline(never)]
    pub(crate) fn refill_nursery_class(
        &mut self,
        class: usize,
        head_size: usize,
        max_slots: usize,
    ) -> Option<(Slot, usize)> {
        debug_assert!(class > 0 && class < CLASSES);
        debug_assert!(head_size > 0 && head_size <= class * BOX_ALIGNMENT);
        debug_assert!(self.nursery_current[class].is_none());
        debug_assert!(self.uncounted_current[class].is_none());

        if class >= BITMAP_MIN_CLASS {
            if self.free_pages == 0
                && let Some(partial) = self.uncounted_pages[class].partial_sparse
            {
                // SAFETY: The arena owns every page in `uncounted_pages`.
                let page_ref = unsafe { partial.as_ref() };
                if usize::from(page_ref.nursery_head_size.get()) == head_size {
                    self.unlink(partial);
                    page_ref.state.set(PageState::UncountedCurrent);
                    if !page_ref.dirty_uncounted.get() {
                        page_ref.dirty_uncounted.set(true);
                        self.dirty_uncounted_pages
                            .push((partial, page_ref.get_mark_bits()));
                    }
                    let (first, block_base, rest, word_idx, taken_count) =
                        unsafe { Page::take_bitmap_word_capped(partial, class, max_slots) }
                            .expect("a partial uncounted bitmap page has a free slot");
                    self.uncounted_current[class] = Some(partial);
                    self.uncounted_word[class] = word_idx;
                    self.uncounted_word_taken[class] = taken_count;
                    self.nursery_active_classes |= 1u128 << class;
                    self.nursery_alloc[class] = NurseryAlloc::bitmap(block_base, rest, head_size);
                    return Some((first, usize::from(taken_count) * head_size));
                }
            }
        } else if self.free_pages == 0
            && (self.box_pages[class].partial_sparse.is_some()
                || (!self.box_alloc[class].ptr.is_null() && self.box_alloc[class].end.is_null()))
        {
            self.nursery_alloc[class] = NurseryAlloc::DELEGATED;
            self.nursery_delegated_classes |= 1u128 << class;
            return None;
        }
        self.nursery_delegated_classes &= !(1u128 << class);

        let (page, first, rest_start, page_end) = self.fresh_page(class, false);
        let head_u16 = u16::try_from(head_size).expect("arena box head fits in u16");
        // SAFETY: The arena owns the fresh page.
        let page_ref = unsafe { page.as_ref() };
        let capacity = page_ref.capacity.get() as usize;
        let usable = capacity.min(max_slots.max(1));
        let stride = class * BOX_ALIGNMENT;
        // SAFETY: `usable <= capacity`, so `first + usable * stride <= page_end`.
        let capped_end = unsafe { first.as_ptr().add(usable * stride) };
        debug_assert!(capped_end.addr() <= page_end.addr());
        page_ref.state.set(PageState::Nursery);
        page_ref
            .nursery_allocated
            .set(u32::try_from(usable).expect("page slots fit in u32"));
        page_ref.nursery_head_size.set(head_u16);
        page_ref.clear_mark_bits();
        page_ref.clear_non_trivial_drop_bits();
        page_ref.has_survivors.set(false);
        page_ref.has_non_trivial_drop.set(false);
        page_ref.uncounted.set(false);
        page_ref.dirty_uncounted.set(false);
        page_ref.prev.set(None);
        page_ref.next.set(self.nursery_pages);
        self.nursery_pages = Some(page);
        self.nursery_current[class] = Some(page);
        self.nursery_active_classes |= 1u128 << class;
        self.nursery_alloc[class] = NurseryAlloc::bump(rest_start, capped_end, head_size);
        Some((first, usable * head_size))
    }

    /// Returns total pre-charged bytes across active nursery and uncounted bitmap cursors that
    /// have not yet been allocated.
    #[inline]
    pub(crate) fn nursery_unused_bytes(&self) -> usize {
        let mut unused = 0usize;
        let mut mask = self.nursery_active_classes;
        while mask != 0 {
            let class = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let alloc = self.nursery_alloc[class];
            let rem = if alloc.end.is_null() {
                alloc.bits.count_ones() as usize
            } else {
                let stride = class * BOX_ALIGNMENT;
                (alloc.end.addr() - alloc.ptr.addr()) / stride
            };
            unused += rem * alloc.head_size;
        }
        unused
    }

    /// Returns whether any `PageState::Nursery` pages are awaiting sweep.
    #[inline]
    pub(crate) const fn has_nursery_pages(&self) -> bool {
        self.nursery_pages.is_some()
    }

    /// Returns whether any dedicated pure-uncounted bitmap pages exist.
    #[inline]
    pub(crate) const fn has_uncounted_pages(&self) -> bool {
        !self.uncounted_all_pages.is_empty()
    }

    /// Returns whether any dedicated pure-uncounted bitmap pages received young allocations or
    /// `retained_young` demotions since the last collection.
    #[inline]
    pub(crate) const fn has_dirty_uncounted_pages(&self) -> bool {
        !self.dirty_uncounted_pages.is_empty()
    }

    /// Clears `mark_bits` and `has_survivors` on every dedicated pure-uncounted bitmap page
    /// before a full-collection mark phase.
    pub(crate) fn clear_uncounted_mark_bits(&mut self) {
        let pages = &self.uncounted_all_pages;
        let len = pages.len();
        let ptr = pages.as_ptr();
        for i in 0..len {
            if i + 8 < len {
                // SAFETY: `i + 8 < len`.
                let pf = unsafe { *ptr.add(i + 8) }.as_ptr().cast::<u8>();
                crate::prefetch_write(pf);
            }
            // SAFETY: `i < len`, and the arena owns every page in `uncounted_all_pages`.
            let page_ref = unsafe { (*ptr.add(i)).as_ref() };
            page_ref.clear_mark_bits();
            page_ref.has_survivors.set(false);
        }
    }

    /// Seals all active nursery bump cursors and uncounted bitmap cursors before a collection or
    /// heap dump, recording exact allocated slot counts and returning `(total_objects, unused_bytes)`.
    pub(crate) fn seal_nursery(&mut self) -> (usize, usize) {
        let mut delegated = std::mem::take(&mut self.nursery_delegated_classes);
        while delegated != 0 {
            let class = delegated.trailing_zeros() as usize;
            delegated &= delegated - 1;
            self.nursery_alloc[class] = NurseryAlloc::EMPTY;
        }
        let mut total = std::mem::take(&mut self.nursery_full_objects);
        let mut unused_bytes = 0usize;
        let mut mask = std::mem::take(&mut self.nursery_active_classes);
        while mask != 0 {
            let class = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(page) = self.uncounted_current[class].take() {
                let alloc = self.nursery_alloc[class];
                self.nursery_alloc[class] = NurseryAlloc::EMPTY;
                let rem_bits = alloc.bits;
                let rem_count = rem_bits.count_ones();
                let taken = u32::from(self.uncounted_word_taken[class]);
                debug_assert!(taken >= rem_count);
                total += (taken - rem_count) as usize;
                unused_bytes += (rem_count as usize) * alloc.head_size;
                self.uncounted_word_taken[class] = 0;
                // SAFETY: The arena owns `page`.
                let page_ref = unsafe { page.as_ref() };
                debug_assert_eq!(page_ref.state.get(), PageState::UncountedCurrent);
                if rem_count > 0 {
                    let w = usize::from(self.uncounted_word[class]);
                    let prev = page_ref.free_bits[w].get();
                    debug_assert_eq!(prev & rem_bits, 0);
                    page_ref.free_bits[w].set(prev | rem_bits);
                    page_ref.released.set(page_ref.released.get() + rem_count);
                }
                let released = page_ref.released.get();
                if released == 0 {
                    page_ref.state.set(PageState::Full);
                } else {
                    let target = if Self::is_sparse_partial(released, page_ref.capacity.get()) {
                        PageState::PartialSparse
                    } else {
                        PageState::PartialDense
                    };
                    self.link(page, target);
                }
                continue;
            }
            let alloc = self.nursery_alloc[class];
            self.nursery_alloc[class] = NurseryAlloc::EMPTY;
            if let Some(page) = self.nursery_current[class].take() {
                let first_slot = page.cast::<u8>().as_ptr().addr() + Page::FIRST_SLOT;
                let stride = class * BOX_ALIGNMENT;
                let allocated = (alloc.ptr.addr() - first_slot) / stride;
                let unused = (alloc.end.addr() - alloc.ptr.addr()) / stride;
                debug_assert!(allocated >= 1);
                // SAFETY: The arena owns `page`.
                let page_ref = unsafe { page.as_ref() };
                debug_assert!(allocated <= page_ref.capacity.get() as usize);
                page_ref
                    .nursery_allocated
                    .set(u32::try_from(allocated).expect("page slots fit in u32"));
                total += allocated;
                unused_bytes += unused * alloc.head_size;
            }
        }
        (total, unused_bytes)
    }

    /// Reads the `mark_bits` bitmap of a sealed nursery page (`class >= BITMAP_MIN_CLASS`).
    ///
    /// # Safety
    ///
    /// `page` must be a valid `Page` owned by this arena.
    #[inline]
    pub(crate) unsafe fn page_mark_bits(page: NonNull<Page>) -> [u64; 4] {
        // SAFETY: Forwarded to caller.
        unsafe { page.as_ref() }.get_mark_bits()
    }

    /// Reads the `non_trivial_drop_bits` bitmap of a sealed nursery page (`class >= BITMAP_MIN_CLASS`).
    ///
    /// # Safety
    ///
    /// `page` must be a valid `Page` owned by this arena.
    #[inline]
    pub(crate) unsafe fn page_non_trivial_drop_bits(page: NonNull<Page>) -> [u64; 4] {
        // SAFETY: Forwarded to caller.
        unsafe { page.as_ref() }.get_non_trivial_drop_bits()
    }

    /// Reads sweep metadata for a dedicated pure-uncounted bitmap page.
    ///
    /// # Safety
    ///
    /// `page` must be an active dedicated pure-uncounted bitmap page owned by this arena.
    #[inline]
    pub(crate) unsafe fn uncounted_page_meta(page: NonNull<Page>) -> UncountedPageMeta {
        // SAFETY: Caller guarantees `page` is a valid arena `Page`.
        let page_ref = unsafe { page.as_ref() };
        debug_assert!(page_ref.uncounted.get());
        debug_assert!((page_ref.class.get() as usize) >= BITMAP_MIN_CLASS);
        let class = usize::from(page_ref.class.get());
        let capacity = page_ref.capacity.get() as usize;
        let head_size = usize::from(page_ref.nursery_head_size.get());
        let released = page_ref.released.get();
        let has_non_trivial_drop = page_ref.has_non_trivial_drop.get();
        let _ = page_ref.dirty_uncounted.replace(false);
        let free_bits = page_ref.get_free_bits();
        let mark_bits = page_ref.get_mark_bits();
        let non_trivial_drop_bits = if has_non_trivial_drop {
            page_ref.get_non_trivial_drop_bits()
        } else {
            [0; 4]
        };
        // SAFETY: `Page::FIRST_SLOT < PAGE_SIZE` lies inside `page`.
        let first_slot = unsafe { page.cast::<u8>().as_ptr().add(Page::FIRST_SLOT) };
        UncountedPageMeta {
            class,
            capacity,
            head_size,
            released,
            has_non_trivial_drop,
            free_bits,
            mark_bits,
            non_trivial_drop_bits,
            first_slot,
        }
    }

    #[inline]
    pub(crate) fn take_dirty_uncounted_pages(&mut self) -> Vec<(NonNull<Page>, [u64; 4])> {
        debug_assert_eq!(self.nursery_active_classes, 0);
        std::mem::take(&mut self.dirty_uncounted_pages)
    }

    #[inline]
    pub(crate) fn restore_dirty_uncounted_pages(
        &mut self,
        mut buf: Vec<(NonNull<Page>, [u64; 4])>,
    ) {
        buf.clear();
        if self.dirty_uncounted_pages.is_empty() {
            self.dirty_uncounted_pages = buf;
        }
    }

    #[inline]
    pub(crate) fn clear_dirty_uncounted_pages(&mut self) {
        self.dirty_uncounted_pages.clear();
    }

    #[inline]
    pub(crate) fn uncounted_all_len(&self) -> usize {
        self.uncounted_all_pages.len()
    }

    #[inline]
    pub(crate) fn uncounted_all_get(&self, idx: usize) -> NonNull<Page> {
        self.uncounted_all_pages[idx]
    }

    #[inline]
    pub(crate) fn take_uncounted_all_pages(&mut self) -> Vec<NonNull<Page>> {
        std::mem::take(&mut self.uncounted_all_pages)
    }

    /// Transitions a swept bitmap-class `PageState::Nursery` page with surviving boxes (and no
    /// trailing leases) into the dedicated `uncounted_pages[class]` pool and `uncounted_all_pages`.
    ///
    /// # Safety
    ///
    /// `page` must be a detached `PageState::Nursery` page with `class >= BITMAP_MIN_CLASS` owned
    /// by this arena, `free_bits` must mark exactly `free_count` free slots, and `page.mark_bits`
    /// must hold the exact complement of live slots (`free_bits | mark_bits == slot_mask(capacity)`).
    pub(crate) unsafe fn adopt_nursery_page_uncounted(
        &mut self,
        page: NonNull<Page>,
        free_bits: [u64; 4],
        free_count: u32,
    ) {
        // SAFETY: Caller guarantees `page` is an arena-owned detached nursery page.
        let page_ref = unsafe { page.as_ref() };
        debug_assert_eq!(page_ref.state.get(), PageState::Nursery);
        debug_assert!((page_ref.class.get() as usize) >= BITMAP_MIN_CLASS);
        debug_assert!(!page_ref.raw.get());
        debug_assert!(!page_ref.uncounted.get());
        let capacity = page_ref.capacity.get();
        debug_assert!(free_count < capacity);
        debug_assert_eq!(
            free_bits.iter().map(|w| w.count_ones()).sum::<u32>(),
            free_count
        );
        #[cfg(debug_assertions)]
        {
            let cap_mask = slot_mask(capacity as usize);
            let mark = page_ref.get_mark_bits();
            for w in 0..4 {
                debug_assert_eq!(free_bits[w] & mark[w], 0);
                debug_assert_eq!(free_bits[w] | mark[w], cap_mask[w]);
            }
        }
        page_ref.free.set(None);
        page_ref.set_free_bits(free_bits);
        page_ref.retain_live_non_trivial_drop_bits(free_bits);
        page_ref.released.set(free_count);
        page_ref.uncounted.set(true);
        page_ref.dirty_uncounted.set(false);
        let idx = u32::try_from(self.uncounted_all_pages.len()).expect("page count fits in u32");
        page_ref.uncounted_index.set(idx);
        self.uncounted_all_pages.push(page);
        if free_count == 0 {
            page_ref.state.set(PageState::Full);
        } else {
            let target = if Self::is_sparse_partial(free_count, capacity) {
                PageState::PartialSparse
            } else {
                PageState::PartialDense
            };
            self.link(page, target);
        }
    }

    /// Updates `free_bits` and `released` of an active dedicated pure-uncounted bitmap page after
    /// sweeping dead slots, relinking it in `uncounted_pages[class]` if its fullness bucket changed.
    ///
    /// # Safety
    ///
    /// `page` must be a sealed dedicated pure-uncounted bitmap page owned by this arena with
    /// `0 < free_count < capacity`.
    pub(crate) unsafe fn update_uncounted_page_free(
        &mut self,
        page: NonNull<Page>,
        free_bits: [u64; 4],
        free_count: u32,
    ) {
        // SAFETY: Caller guarantees `page` is a valid arena `Page`.
        let page_ref = unsafe { page.as_ref() };
        debug_assert!(page_ref.uncounted.get());
        let capacity = page_ref.capacity.get();
        debug_assert!(free_count > 0 && free_count < capacity);
        debug_assert_eq!(
            free_bits.iter().map(|w| w.count_ones()).sum::<u32>(),
            free_count
        );
        page_ref.set_free_bits(free_bits);
        page_ref.retain_live_non_trivial_drop_bits(free_bits);
        page_ref.released.set(free_count);
        let target = if Self::is_sparse_partial(free_count, capacity) {
            PageState::PartialSparse
        } else {
            PageState::PartialDense
        };
        let prev_state = page_ref.state.get();
        if prev_state != target {
            if matches!(
                prev_state,
                PageState::PartialSparse | PageState::PartialDense
            ) {
                self.unlink(page);
            } else {
                debug_assert_eq!(prev_state, PageState::Full);
            }
            self.link(page, target);
        }
    }

    /// Unlinks a 100%-dead dedicated pure-uncounted bitmap page from `uncounted_pages[class]` and
    /// `uncounted_all_pages`, then retires it back to its chunk in O(1).
    ///
    /// # Safety
    ///
    /// `page` must be a sealed dedicated pure-uncounted bitmap page owned by this arena with zero
    /// surviving boxes and zero trailing leases.
    pub(crate) unsafe fn retire_uncounted_page(&mut self, page: NonNull<Page>) {
        // SAFETY: Caller guarantees `page` is an active uncounted page owned by this arena.
        let page_ref = unsafe { page.as_ref() };
        debug_assert!(page_ref.uncounted.get());
        let state = page_ref.state.get();
        if matches!(state, PageState::PartialSparse | PageState::PartialDense) {
            self.unlink(page);
        } else {
            debug_assert_eq!(state, PageState::Full);
        }
        let idx = page_ref.uncounted_index.get() as usize;
        debug_assert_eq!(self.uncounted_all_pages[idx], page);
        self.uncounted_all_pages.swap_remove(idx);
        if idx < self.uncounted_all_pages.len() {
            // SAFETY: The swapped page belongs to `uncounted_all_pages`.
            let moved = unsafe { self.uncounted_all_pages[idx].as_ref() };
            #[allow(clippy::cast_possible_truncation)]
            moved.uncounted_index.set(idx as u32);
        }
        page_ref.uncounted.set(false);
        page_ref.dirty_uncounted.set(false);
        page_ref.clear_free_bits();
        page_ref.clear_mark_bits();
        page_ref.clear_non_trivial_drop_bits();
        page_ref.has_non_trivial_drop.set(false);
        page_ref.released.set(0);
        self.retire(page);
    }

    /// Cold fallback for a dedicated pure-uncounted bitmap page where a dead box returned
    /// `DropStorage::Leased`: removes it from `uncounted_pages`/`uncounted_all_pages` and adopts
    /// it into `box_pages[class]` (caller pushes all live boxes on `page` into `uncounted_old`).
    ///
    /// # Safety
    ///
    /// `page` must be a sealed dedicated pure-uncounted bitmap page owned by this arena, and
    /// `free_bits` must mark exactly `free_count` free slots (`< capacity`).
    #[cold]
    #[inline(never)]
    pub(crate) unsafe fn evacuate_uncounted_page_to_box(
        &mut self,
        page: NonNull<Page>,
        free_bits: [u64; 4],
        free_count: u32,
    ) {
        // SAFETY: Caller guarantees `page` is an active uncounted page owned by this arena.
        let page_ref = unsafe { page.as_ref() };
        debug_assert!(page_ref.uncounted.get());
        let state = page_ref.state.get();
        if matches!(state, PageState::PartialSparse | PageState::PartialDense) {
            self.unlink(page);
        } else {
            debug_assert_eq!(state, PageState::Full);
        }
        let idx = page_ref.uncounted_index.get() as usize;
        debug_assert_eq!(self.uncounted_all_pages[idx], page);
        self.uncounted_all_pages.swap_remove(idx);
        if idx < self.uncounted_all_pages.len() {
            // SAFETY: The swapped page belongs to `uncounted_all_pages`.
            let moved = unsafe { self.uncounted_all_pages[idx].as_ref() };
            #[allow(clippy::cast_possible_truncation)]
            moved.uncounted_index.set(idx as u32);
        }
        page_ref.uncounted.set(false);
        page_ref.dirty_uncounted.set(false);
        page_ref.clear_mark_bits();
        page_ref.clear_non_trivial_drop_bits();
        page_ref.has_non_trivial_drop.set(false);
        page_ref.free.set(None);
        page_ref.set_free_bits(free_bits);
        page_ref.released.set(free_count);
        let capacity = page_ref.capacity.get();
        debug_assert!(free_count < capacity);
        if free_count == 0 {
            page_ref.state.set(PageState::Full);
        } else {
            let target = if Self::is_sparse_partial(free_count, capacity) {
                PageState::PartialSparse
            } else {
                PageState::PartialDense
            };
            self.link(page, target);
        }
    }

    /// Demotes surviving young slots `surv_bits` on a dedicated pure-uncounted bitmap page back to
    /// the young generation (`retained_young`), clearing their `mark_bits` and registering the page
    /// in `dirty_uncounted_pages` for the next minor sweep.
    ///
    /// # Safety
    ///
    /// `page` must be an active dedicated pure-uncounted bitmap page owned by this arena, and
    /// `surv_bits` must be a subset of `page.mark_bits`.
    pub(crate) unsafe fn demote_uncounted_survivors(
        &mut self,
        page: NonNull<Page>,
        surv_bits: [u64; 4],
    ) -> (usize, *mut u8) {
        // SAFETY: Caller guarantees `page` is an active uncounted page owned by this arena.
        let page_ref = unsafe { page.as_ref() };
        debug_assert!(page_ref.uncounted.get());
        debug_assert!(!page_ref.dirty_uncounted.get());
        let mut remaining_old = [0u64; 4];
        for w in 0..4 {
            let cur = page_ref.mark_bits[w].get();
            debug_assert_eq!(cur & surv_bits[w], surv_bits[w]);
            remaining_old[w] = cur & !surv_bits[w];
            page_ref.mark_bits[w].set(remaining_old[w]);
        }
        page_ref.dirty_uncounted.set(true);
        self.dirty_uncounted_pages.push((page, remaining_old));
        let stride = usize::from(page_ref.class.get()) * BOX_ALIGNMENT;
        // SAFETY: `Page::FIRST_SLOT < PAGE_SIZE` lies inside `page`.
        let first_slot = unsafe { page.cast::<u8>().as_ptr().add(Page::FIRST_SLOT) };
        (stride, first_slot)
    }

    /// Detaches the singly-linked list of sealed nursery pages for sweep or shutdown drop.
    #[inline]
    pub(crate) fn take_nursery_pages(&mut self) -> Option<NonNull<Page>> {
        debug_assert_eq!(self.nursery_active_classes, 0);
        debug_assert_eq!(self.nursery_full_objects, 0);
        self.nursery_pages.take()
    }

    /// Reads the sweep metadata of a sealed nursery page.
    ///
    /// # Safety
    ///
    /// `page` must be a sealed `PageState::Nursery` page owned by this arena.
    #[inline]
    pub(crate) unsafe fn nursery_page_meta(
        page: NonNull<Page>,
    ) -> (
        Option<NonNull<Page>>,
        usize,
        usize,
        usize,
        usize,
        bool,
        bool,
        *mut u8,
    ) {
        // SAFETY: Caller guarantees `page` is a valid arena `Page`.
        let page_ref = unsafe { page.as_ref() };
        debug_assert_eq!(page_ref.state.get(), PageState::Nursery);
        let next = page_ref.next.take();
        let class = usize::from(page_ref.class.get());
        let capacity = page_ref.capacity.get() as usize;
        let allocated = page_ref.nursery_allocated.get() as usize;
        let head_size = usize::from(page_ref.nursery_head_size.get());
        let has_survivors = page_ref.has_survivors.get();
        let has_non_trivial_drop = page_ref.has_non_trivial_drop.get();
        // SAFETY: `Page::FIRST_SLOT < PAGE_SIZE` lies inside `page`.
        let first_slot = unsafe { page.cast::<u8>().as_ptr().add(Page::FIRST_SLOT) };
        (
            next,
            class,
            capacity,
            allocated,
            head_size,
            has_survivors,
            has_non_trivial_drop,
            first_slot,
        )
    }

    /// Retires a 100%-dead nursery page back to its chunk in O(1) without touching any slot.
    ///
    /// # Safety
    ///
    /// `page` must be a detached `PageState::Nursery` page owned by this arena with no live boxes
    /// and no surviving trailing leases.
    #[inline]
    pub(crate) unsafe fn retire_nursery_page(&mut self, page: NonNull<Page>) {
        // SAFETY: Caller guarantees `page` is an arena-owned detached nursery page.
        let page_ref = unsafe { page.as_ref() };
        debug_assert_eq!(page_ref.state.get(), PageState::Nursery);
        page_ref.free.set(None);
        page_ref.released.set(0);
        self.retire(page);
    }

    /// Transitions a swept nursery page with surviving boxes or active trailing leases into the
    /// standard `box_pages[class]` state (`Full`, `PartialSparse`, or `PartialDense`).
    ///
    /// # Safety
    ///
    /// `page` must be a detached `PageState::Nursery` page owned by this arena, and `free_head`
    /// must be a well-formed linked list of `free_count` free slots within `page` whose complement
    /// consists solely of live boxes and deferred-lease slots.
    pub(crate) unsafe fn adopt_nursery_page(
        &mut self,
        page: NonNull<Page>,
        free_head: Option<Slot>,
        free_count: u32,
    ) {
        // SAFETY: Caller guarantees `page` is an arena-owned detached nursery page.
        let page_ref = unsafe { page.as_ref() };
        debug_assert_eq!(page_ref.state.get(), PageState::Nursery);
        let capacity = page_ref.capacity.get();
        debug_assert!(free_count < capacity);
        page_ref.free.set(free_head);
        page_ref.released.set(free_count);
        if free_count == 0 {
            page_ref.state.set(PageState::Full);
        } else {
            let target = if Self::is_sparse_partial(free_count, capacity) {
                PageState::PartialSparse
            } else {
                PageState::PartialDense
            };
            self.link(page, target);
        }
    }

    /// Transitions a swept bitmap-class nursery page with surviving boxes or active trailing leases
    /// into `box_pages[class]`, recording its free slots in `Page::free_bits` without touching dead
    /// slot memory.
    ///
    /// # Safety
    ///
    /// `page` must be a detached `PageState::Nursery` page with `class >= BITMAP_MIN_CLASS` owned
    /// by this arena, and `free_bits` must have exactly `free_count` bits set corresponding to
    /// every free slot on `page`.
    pub(crate) unsafe fn adopt_nursery_page_bitmap(
        &mut self,
        page: NonNull<Page>,
        free_bits: [u64; 4],
        free_count: u32,
    ) {
        // SAFETY: Caller guarantees `page` is an arena-owned detached nursery page.
        let page_ref = unsafe { page.as_ref() };
        debug_assert_eq!(page_ref.state.get(), PageState::Nursery);
        debug_assert!((page_ref.class.get() as usize) >= BITMAP_MIN_CLASS);
        debug_assert!(!page_ref.raw.get());
        let capacity = page_ref.capacity.get();
        debug_assert!(free_count < capacity);
        debug_assert_eq!(
            free_bits.iter().map(|w| w.count_ones()).sum::<u32>(),
            free_count
        );
        page_ref.free.set(None);
        for (dst, bits) in page_ref.free_bits.iter().zip(free_bits) {
            dst.set(bits);
        }
        page_ref.released.set(free_count);
        if free_count == 0 {
            page_ref.state.set(PageState::Full);
        } else {
            let target = if Self::is_sparse_partial(free_count, capacity) {
                PageState::PartialSparse
            } else {
                PageState::PartialDense
            };
            self.link(page, target);
        }
    }

    /// Cold fallback for a 100%-dead nursery page where at least one dropped box still has a live
    /// trailing-storage lease (`DropStorage::Leased`). Links every non-leased slot into
    /// `page.free` (or `page.free_bits` for `class >= BITMAP_MIN_CLASS`) and adopts the page into
    /// `box_pages[class]`.
    ///
    /// # Safety
    ///
    /// Same preconditions as [`Self::adopt_nursery_page`]; `leased_slots` must be sorted in
    /// ascending address order and list every leased slot on `page`.
    #[cold]
    #[inline(never)]
    pub(crate) unsafe fn adopt_nursery_page_with_leased(
        &mut self,
        page: NonNull<Page>,
        first_slot: *mut u8,
        stride: usize,
        capacity: usize,
        leased_slots: &[*mut u8],
    ) {
        let is_bitmap = (unsafe { page.as_ref() }.class.get() as usize) >= BITMAP_MIN_CLASS;
        if is_bitmap {
            let mut free_bits = [0u64; 4];
            let mut free_count = 0u32;
            let mut leased_idx = 0usize;
            let mut slot = first_slot;
            for idx in 0..capacity {
                if leased_idx < leased_slots.len() && leased_slots[leased_idx] == slot {
                    leased_idx += 1;
                } else {
                    free_bits[idx >> 6] |= 1u64 << (idx & 63);
                    free_count += 1;
                }
                // SAFETY: Stays within `page`'s slot region.
                slot = unsafe { slot.add(stride) };
            }
            debug_assert_eq!(leased_idx, leased_slots.len());
            // SAFETY: Forwarded to caller's contract.
            unsafe { self.adopt_nursery_page_bitmap(page, free_bits, free_count) };
            return;
        }
        let mut free_head: Option<Slot> = None;
        let mut free_count = 0u32;
        let mut leased_idx = 0usize;
        let mut slot = first_slot;
        for _ in 0..capacity {
            if leased_idx < leased_slots.len() && leased_slots[leased_idx] == slot {
                leased_idx += 1;
            } else {
                // SAFETY: `slot` is an unleased free slot of `page`.
                let s = unsafe { NonNull::new_unchecked(slot) };
                unsafe { set_next_free(s, free_head) };
                free_head = Some(s);
                free_count += 1;
            }
            // SAFETY: Stays within `page`'s slot region.
            slot = unsafe { slot.add(stride) };
        }
        debug_assert_eq!(leased_idx, leased_slots.len());
        // SAFETY: Forwarded to caller's contract.
        unsafe { self.adopt_nursery_page(page, free_head, free_count) };
    }

    /// Takes a slot from the current page's bump region, bitmap, or free list, without refilling
    /// or mapping pages.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn try_reserve_box_class(&mut self, class: usize) -> Option<Slot> {
        debug_assert!(class > 0 && class < CLASSES);
        // SAFETY: Callers only pass valid box size classes `1..CLASSES`.
        let alloc = unsafe { self.box_alloc.get_unchecked_mut(class) };
        let ptr = alloc.ptr;
        if ptr.addr() < alloc.end.addr() {
            // SAFETY: `ptr < end` lies within the current bump page, aligned to
            // `class * BOX_ALIGNMENT`, so `ptr` is non-null and advancing stays in bounds.
            alloc.ptr = unsafe { ptr.add(class * BOX_ALIGNMENT) };
            return Some(unsafe { NonNull::new_unchecked(ptr) });
        }
        if class >= BITMAP_MIN_CLASS {
            let bits = alloc.bits;
            if bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                alloc.bits = bits & (bits - 1);
                let stride = class * BOX_ALIGNMENT;
                // SAFETY: `bit` is a valid free slot index within the current 64-slot block.
                let slot = unsafe { NonNull::new_unchecked(ptr.add(bit * stride)) };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                {
                    let pf = slot.as_ptr().wrapping_add(4 * stride);
                    crate::prefetch_write(pf);
                    if class > 8 {
                        crate::prefetch_write(pf.wrapping_add(64));
                    }
                }
                return Some(slot);
            }
            return None;
        }
        if alloc.end.is_null() {
            let slot = NonNull::new(ptr)?;
            // SAFETY: The slot is the first of the class's free list (A2).
            alloc.ptr = unsafe { next_free(slot) }.map_or(std::ptr::null_mut(), NonNull::as_ptr);
            #[cfg(target_arch = "x86_64")]
            {
                crate::prefetch_write(alloc.ptr);
            }
            return Some(slot);
        }
        None
    }

    /// Returns an uninitialized slot for a box of size class `class`.
    #[inline]
    pub(crate) fn reserve_box_class(&mut self, class: usize) -> Slot {
        if let Some(slot) = self.try_reserve_box_class(class) {
            return slot;
        }
        self.refill(class, false)
    }

    /// The class of the raw slots that hold `bytes`. A free slot holds its link at
    /// `LINK_OFFSET`, so the smallest raw class has room for it.
    #[inline]
    pub(crate) const fn raw_class(bytes: usize) -> usize {
        let class = bytes.div_ceil(BOX_ALIGNMENT);
        if class < MIN_RAW_CLASS {
            MIN_RAW_CLASS
        } else {
            class
        }
    }

    /// Returns an uninitialized raw slot of a class from `raw_class` (A10).
    #[inline]
    pub(crate) fn reserve_raw(&mut self, class: usize) -> Slot {
        debug_assert!((MIN_RAW_CLASS..CLASSES).contains(&class));
        // SAFETY: Callers only pass valid raw size classes `MIN_RAW_CLASS..CLASSES`.
        let alloc = unsafe { self.raw_alloc.get_unchecked_mut(class) };
        let ptr = alloc.ptr;
        let slot = if ptr.addr() < alloc.end.addr() {
            // SAFETY: `ptr < end` lies within the current bump page, aligned to
            // `class * BOX_ALIGNMENT`.
            alloc.ptr = unsafe { ptr.add(class * BOX_ALIGNMENT) };
            unsafe { NonNull::new_unchecked(ptr) }
        } else if alloc.end.is_null()
            && let Some(slot) = NonNull::new(ptr)
        {
            // SAFETY: The slot is the first of the class's free list (A2).
            alloc.ptr = unsafe { next_free(slot) }.map_or(std::ptr::null_mut(), NonNull::as_ptr);
            slot
        } else {
            self.refill(class, true)
        };
        self.raw_live += 1;
        slot
    }

    /// Reserves one raw slot immediately plus up to `max_slots - 1` additional spare slots
    /// from the same page in O(1) for bump pages, or pushes recycled free-list slots directly
    /// into `out` without re-linking them.
    pub(crate) fn reserve_raw_batch(
        &mut self,
        class: usize,
        max_slots: usize,
        out: &mut Vec<Slot>,
    ) -> RawBatch {
        debug_assert!((MIN_RAW_CLASS..CLASSES).contains(&class));
        debug_assert!(max_slots >= 1);
        let first = self.reserve_raw(class);
        if max_slots == 1 {
            return RawBatch::Bump {
                first,
                spare_ptr: std::ptr::null_mut(),
                spare_end: std::ptr::null_mut(),
                cached: 0,
            };
        }
        let stride = class * BOX_ALIGNMENT;
        // SAFETY: Callers only pass valid raw size classes `MIN_RAW_CLASS..CLASSES`.
        let alloc = unsafe { self.raw_alloc.get_unchecked_mut(class) };
        if alloc.ptr.addr() < alloc.end.addr() {
            let avail = (alloc.end.addr() - alloc.ptr.addr()) / stride;
            let take = avail.min(max_slots - 1);
            let spare_ptr = alloc.ptr;
            // SAFETY: `take * stride <= end - ptr`, staying within the current bump page.
            let spare_end = unsafe { spare_ptr.add(take * stride) };
            alloc.ptr = spare_end;
            self.raw_live += take;
            return RawBatch::Bump {
                first,
                spare_ptr,
                spare_end,
                cached: take,
            };
        }
        let mut cached = 0usize;
        if alloc.end.is_null() {
            out.reserve(max_slots - 1);
            while cached < max_slots - 1 {
                let Some(slot) = NonNull::new(alloc.ptr) else {
                    break;
                };
                // SAFETY: `slot` is the head of this class's free list.
                let next = unsafe { next_free(slot) };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if let Some(next_slot) = next {
                    crate::prefetch_read(next_slot.as_ptr());
                }
                alloc.ptr = next.map_or(std::ptr::null_mut(), NonNull::as_ptr);
                out.push(slot);
                cached += 1;
            }
            self.raw_live += cached;
        }
        RawBatch::Pushed { first, cached }
    }

    /// The fast allocation cursors of boxes or of raw slots.
    #[inline]
    fn alloc_table(&mut self, raw: bool) -> &mut [FastAlloc; CLASSES] {
        if raw {
            &mut self.raw_alloc
        } else {
            &mut self.box_alloc
        }
    }

    /// The page tables of boxes or of raw slots.
    #[inline]
    fn page_table(&mut self, raw: bool) -> &mut [PageList; CLASSES] {
        if raw {
            &mut self.raw_pages
        } else {
            &mut self.box_pages
        }
    }

    /// Refills an exhausted class and returns its first slot.
    #[cold]
    #[inline(never)]
    fn refill(&mut self, class: usize, raw: bool) -> Slot {
        let use_bitmap = !raw && class >= BITMAP_MIN_CLASS;
        if let Some(current) = self.page_table(raw)[class].current {
            // SAFETY: The arena owns the current page of each class.
            let page = unsafe { current.as_ref() };
            if use_bitmap {
                if page.released.get() > 0
                    && let Some((first, block_base, rest)) =
                        unsafe { Page::take_bitmap_word(current, class) }
                {
                    self.alloc_table(false)[class] = FastAlloc::bitmap(block_base, rest);
                    return first;
                }
            } else if let Some(first) = page.free.take() {
                // Slots released by the last sweep come first, from the page the class already uses.
                page.released.set(0);
                // SAFETY: `first` is the head of `page.free` (A2).
                let next = unsafe { next_free(first) };
                self.alloc_table(raw)[class] = FastAlloc::freelist(next);
                return first;
            }
            // Every slot of the page holds a box. A release makes it partial again.
            page.state.set(PageState::Full);
            self.page_table(raw)[class].current = None;
        }

        let partial = {
            let list = &self.page_table(raw)[class];
            list.partial_sparse.or(list.partial_dense)
        };
        if let Some(partial) = partial {
            self.unlink(partial);
            // SAFETY: The arena owns the pages in the lists of its classes.
            let page_ref = unsafe { partial.as_ref() };
            page_ref.state.set(PageState::Current);
            self.page_table(raw)[class].current = Some(partial);
            if use_bitmap {
                let (first, block_base, rest) = unsafe { Page::take_bitmap_word(partial, class) }
                    .expect("a partial bitmap page has a free slot");
                self.alloc_table(false)[class] = FastAlloc::bitmap(block_base, rest);
                return first;
            }
            let first = page_ref
                .free
                .take()
                .expect("a partial page has a free slot");
            page_ref.released.set(0);
            // SAFETY: `first` is the head of `partial.free` (A2).
            let next = unsafe { next_free(first) };
            self.alloc_table(raw)[class] = FastAlloc::freelist(next);
            return first;
        }

        let (page, first, rest_start, end) = self.fresh_page(class, raw);
        // SAFETY: The arena owns the page.
        unsafe { page.as_ref() }.state.set(PageState::Current);
        self.page_table(raw)[class].current = Some(page);
        self.alloc_table(raw)[class] = FastAlloc::bump(rest_start, end);
        first
    }

    /// Takes an empty page for a class in O(1) without eagerly linking its slots. Returns the
    /// page, its first slot, and the bump range `[rest_start, end)` for its remaining slots.
    fn fresh_page(&mut self, class: usize, raw: bool) -> (NonNull<Page>, Slot, *mut u8, *mut u8) {
        let page = self.take_page();
        // SAFETY: The arena owns the page, and an empty page holds no box.
        let page_ref = unsafe { page.as_ref() };

        let slot_size = class * BOX_ALIGNMENT;
        let capacity = (PAGE_SIZE - Page::FIRST_SLOT) / slot_size;
        debug_assert!(capacity >= 1);
        page_ref
            .capacity
            .set(u32::try_from(capacity).expect("a page holds fewer than 2^32 slots"));
        page_ref
            .class
            .set(u8::try_from(class).expect("there are fewer than 256 classes"));
        page_ref.raw.set(raw);
        page_ref.uncounted.set(false);
        page_ref.dirty_uncounted.set(false);
        page_ref.has_survivors.set(false);
        page_ref.has_non_trivial_drop.set(false);
        page_ref.free.set(None);
        page_ref.clear_free_bits();
        page_ref.clear_mark_bits();
        page_ref.clear_non_trivial_drop_bits();
        page_ref.released.set(0);

        let base = page.cast::<u8>().as_ptr();
        // SAFETY: `capacity >= 1` slots fit after `Page::FIRST_SLOT` within `PAGE_SIZE`.
        let first = unsafe { NonNull::new_unchecked(base.add(Page::FIRST_SLOT)) };
        let rest_start = unsafe { base.add(Page::FIRST_SLOT + slot_size) };
        let end = unsafe { base.add(Page::FIRST_SLOT + capacity * slot_size) };
        (page, first, rest_start, end)
    }

    #[inline]
    const fn is_sparse_partial(released: u32, capacity: u32) -> bool {
        released.saturating_mul(4) >= capacity
    }

    /// Splices a batch of `count` slots linked from `head` to `tail` back into `page`.
    ///
    /// # Safety
    ///
    /// Every slot in the list from `head` to `tail` must belong to `page`, which must belong to
    /// this arena, and nothing may use those slots.
    #[cold]
    #[inline(never)]
    unsafe fn release_batch(&mut self, page: NonNull<Page>, head: Slot, tail: Slot, count: u32) {
        // SAFETY: The arena owns `page`.
        let page_ref = unsafe { page.as_ref() };
        debug_assert!(!page_ref.uncounted.get());
        let released = page_ref.released.get() + count;

        match page_ref.state.get() {
            // A3: the class may still hold slots of its current page.
            PageState::Current => {
                // SAFETY: The caller ensures no live box uses `tail`.
                unsafe { set_next_free(tail, page_ref.free.get()) };
                page_ref.free.set(Some(head));
                page_ref.released.set(released);
            }
            PageState::Full => {
                let capacity = page_ref.capacity.get();
                if released == capacity {
                    // Page emptied in one batch: retire directly; `fresh_page` will bump it.
                    page_ref.free.set(None);
                    page_ref.released.set(0);
                    self.retire(page);
                } else {
                    // SAFETY: The caller ensures no live box uses `tail`.
                    unsafe { set_next_free(tail, page_ref.free.get()) };
                    page_ref.free.set(Some(head));
                    page_ref.released.set(released);
                    let target = if Self::is_sparse_partial(released, capacity) {
                        PageState::PartialSparse
                    } else {
                        PageState::PartialDense
                    };
                    self.link(page, target);
                }
            }
            PageState::PartialDense => {
                let capacity = page_ref.capacity.get();
                if released == capacity {
                    // A3: the page holds no box; `fresh_page` will bump it on reuse.
                    page_ref.free.set(None);
                    page_ref.released.set(0);
                    self.unlink(page);
                    self.retire(page);
                } else {
                    // SAFETY: The caller ensures no live box uses `tail`.
                    unsafe { set_next_free(tail, page_ref.free.get()) };
                    page_ref.free.set(Some(head));
                    page_ref.released.set(released);
                    if Self::is_sparse_partial(released, capacity) {
                        self.unlink(page);
                        self.link(page, PageState::PartialSparse);
                    }
                }
            }
            PageState::PartialSparse => {
                if released == page_ref.capacity.get() {
                    // A3: the page holds no box; `fresh_page` will bump it on reuse.
                    page_ref.free.set(None);
                    page_ref.released.set(0);
                    self.unlink(page);
                    self.retire(page);
                } else {
                    // SAFETY: The caller ensures no live box uses `tail`.
                    unsafe { set_next_free(tail, page_ref.free.get()) };
                    page_ref.free.set(Some(head));
                    page_ref.released.set(released);
                }
            }
            PageState::Nursery | PageState::UncountedCurrent => {
                unreachable!("a box was released via ReleaseBatch into a nursery/uncounted page")
            }
            PageState::Empty => unreachable!("a box was released into a free page"),
        }
    }

    /// Commits `count` bitmap-released slots that were already marked in `page.free_bits`.
    #[cold]
    #[inline(never)]
    unsafe fn release_batch_bitmap(&mut self, page: NonNull<Page>, count: u32) {
        // SAFETY: The arena owns `page`.
        let page_ref = unsafe { page.as_ref() };
        debug_assert!(
            !page_ref.raw.get()
                && !page_ref.uncounted.get()
                && (page_ref.class.get() as usize) >= BITMAP_MIN_CLASS
        );
        let released = page_ref.released.get() + count;

        match page_ref.state.get() {
            // A3: the class may still hold slots of its current page.
            PageState::Current => {
                page_ref.released.set(released);
            }
            PageState::Full => {
                let capacity = page_ref.capacity.get();
                if released == capacity {
                    page_ref.clear_free_bits();
                    page_ref.released.set(0);
                    self.retire(page);
                } else {
                    page_ref.released.set(released);
                    let target = if Self::is_sparse_partial(released, capacity) {
                        PageState::PartialSparse
                    } else {
                        PageState::PartialDense
                    };
                    self.link(page, target);
                }
            }
            PageState::PartialDense => {
                let capacity = page_ref.capacity.get();
                if released == capacity {
                    page_ref.clear_free_bits();
                    page_ref.released.set(0);
                    self.unlink(page);
                    self.retire(page);
                } else {
                    page_ref.released.set(released);
                    if Self::is_sparse_partial(released, capacity) {
                        self.unlink(page);
                        self.link(page, PageState::PartialSparse);
                    }
                }
            }
            PageState::PartialSparse => {
                if released == page_ref.capacity.get() {
                    page_ref.clear_free_bits();
                    page_ref.released.set(0);
                    self.unlink(page);
                    self.retire(page);
                } else {
                    page_ref.released.set(released);
                }
            }
            PageState::Nursery | PageState::UncountedCurrent => {
                unreachable!("a box was released via ReleaseBatch into a nursery/uncounted page")
            }
            PageState::Empty => unreachable!("a box was released into a free page"),
        }
    }

    /// Takes a free page from a chunk in O(1).
    fn take_page(&mut self) -> NonNull<Page> {
        let chunk = self.chunks_with_free.unwrap_or_else(|| {
            let chunk = Chunk::new();
            self.chunks += 1;
            self.free_pages += Chunk::PAGES;
            self.clean_pages += Chunk::PAGES;
            self.link_chunk(chunk);
            self.link_all_chunk(chunk);
            chunk
        });
        // SAFETY: The arena owns the chunks in its list.
        let chunk_ref = unsafe { chunk.as_ref() };
        let page = if let Some(head) = chunk_ref.free.get() {
            // SAFETY: The arena owns the free pages of its chunks.
            chunk_ref.free.set(unsafe { head.as_ref() }.next.take());
            head
        } else {
            // A6: a chunk with free pages and an empty free list has clean pages.
            let clean = chunk_ref.clean.get();
            debug_assert_ne!(clean, 0);
            let index = clean.trailing_zeros() as usize;
            chunk_ref.clean.set(clean & !(1 << index));
            self.clean_pages -= 1;
            if chunk_ref.released.get() & (1 << index) != 0 {
                Self::reuse(chunk, index);
            }
            let page = Chunk::page(chunk, index);
            // SAFETY: The page is clean, so nothing reads it until it is written (A8).
            unsafe { Page::init(page) };
            page
        };
        chunk_ref.free_count.set(chunk_ref.free_count.get() - 1);
        self.free_pages -= 1;
        if chunk_ref.free_count.get() == 0 {
            self.unlink_chunk(chunk);
        }
        page
    }

    /// Gives a page that holds no box back to its chunk, and the chunk back to the allocator
    /// when all its pages are free and other chunks keep enough free pages.
    fn retire(&mut self, page: NonNull<Page>) {
        let chunk = Chunk::of(page);
        // SAFETY: The arena owns the page and its chunk.
        let (page_ref, chunk_ref) = unsafe { (page.as_ref(), chunk.as_ref()) };
        page_ref.state.set(PageState::Empty);
        page_ref.next.set(chunk_ref.free.get());
        chunk_ref.free.set(Some(page));
        let free_count = chunk_ref.free_count.get() + 1;
        chunk_ref.free_count.set(free_count);
        self.free_pages += 1;
        if free_count == 1 {
            self.link_chunk(chunk);
        }
        if free_count == Chunk::PAGES && self.free_pages - Chunk::PAGES >= self.pool_pages {
            self.retire_chunk(chunk);
        }
    }

    /// Before a full collection, reserve at most the previous allocation
    /// budget in reusable pages, bounded by the actual arena working set.
    /// Shrinking the budget must also evict chunks left idle since the last
    /// collection. They will never pass through `retire` again without reuse.
    pub(crate) fn set_reuse_budget(&mut self, bytes: usize) {
        let used = self.chunks * Chunk::PAGES - self.free_pages;
        let pages = (bytes / PAGE_SIZE).min(used).max(POOL_PAGES);
        let previous = std::mem::replace(&mut self.pool_pages, pages);
        if pages >= previous {
            return;
        }
        let mut cursor = self.chunks_with_free;
        while self.free_pages >= pages + Chunk::PAGES {
            let Some(chunk) = cursor else { break };
            // SAFETY: The arena owns every linked chunk. Save the next link
            // before the current chunk can be unmapped.
            let chunk_ref = unsafe { chunk.as_ref() };
            cursor = chunk_ref.next.get();
            if chunk_ref.free_count.get() == Chunk::PAGES {
                self.retire_chunk(chunk);
            }
        }
    }

    /// Unlink a completely empty chunk before returning it to the system (A7).
    fn retire_chunk(&mut self, chunk: NonNull<Chunk>) {
        // SAFETY: Both callers supply a linked chunk owned by this arena.
        let chunk_ref = unsafe { chunk.as_ref() };
        debug_assert_eq!(chunk_ref.free_count.get(), Chunk::PAGES);
        self.unlink_chunk(chunk);
        self.unlink_all_chunk(chunk);
        self.free_pages -= Chunk::PAGES;
        self.clean_pages -= chunk_ref.clean.get().count_ones() as usize;
        self.chunks -= 1;
        if self.defer_chunk_free {
            // Keep the chunk mapped until Phase 0.5 finishes so vector scans can safely read
            // already-dropped `GcHeader`s. `all_next` is unused once unlinked from `all_chunks`.
            chunk_ref.all_next.set(self.deferred_chunks);
            self.deferred_chunks = Some(chunk);
        } else {
            // SAFETY: All pages of the chunk are free (A7), and it left the list.
            unsafe { Chunk::free(chunk) };
        }
    }

    fn link_chunk(&mut self, chunk: NonNull<Chunk>) {
        // SAFETY: The arena owns the chunk and the chunks in its list.
        let chunk_ref = unsafe { chunk.as_ref() };
        chunk_ref.prev.set(None);
        chunk_ref.next.set(self.chunks_with_free);
        if let Some(next) = self.chunks_with_free {
            // SAFETY: See above.
            unsafe { next.as_ref() }.prev.set(Some(chunk));
        }
        self.chunks_with_free = Some(chunk);
    }

    fn unlink_chunk(&mut self, chunk: NonNull<Chunk>) {
        // SAFETY: The arena owns the chunk and the chunks in its list.
        let chunk_ref = unsafe { chunk.as_ref() };
        let (prev, next) = (chunk_ref.prev.take(), chunk_ref.next.take());
        if let Some(next) = next {
            // SAFETY: See above.
            unsafe { next.as_ref() }.prev.set(prev);
        }
        match prev {
            // SAFETY: See above.
            Some(prev) => unsafe { prev.as_ref() }.next.set(next),
            None => self.chunks_with_free = next,
        }
    }

    fn link_all_chunk(&mut self, chunk: NonNull<Chunk>) {
        // SAFETY: The arena owns the chunk and all chunks in `all_chunks`.
        let chunk_ref = unsafe { chunk.as_ref() };
        chunk_ref.all_prev.set(None);
        chunk_ref.all_next.set(self.all_chunks);
        if let Some(next) = self.all_chunks {
            // SAFETY: See above.
            unsafe { next.as_ref() }.all_prev.set(Some(chunk));
        }
        self.all_chunks = Some(chunk);
    }

    fn unlink_all_chunk(&mut self, chunk: NonNull<Chunk>) {
        // SAFETY: The arena owns the chunk and all chunks in `all_chunks`.
        let chunk_ref = unsafe { chunk.as_ref() };
        let (prev, next) = (chunk_ref.all_prev.take(), chunk_ref.all_next.take());
        if let Some(next) = next {
            // SAFETY: See above.
            unsafe { next.as_ref() }.all_prev.set(prev);
        }
        match prev {
            // SAFETY: See above.
            Some(prev) => unsafe { prev.as_ref() }.all_next.set(next),
            None => self.all_chunks = next,
        }
    }

    /// Adds a page to the front of its class's sparse or dense partial list.
    fn link(&mut self, page: NonNull<Page>, target: PageState) {
        debug_assert!(matches!(
            target,
            PageState::PartialSparse | PageState::PartialDense
        ));
        // SAFETY: The arena owns the page and the pages in its lists.
        let page_ref = unsafe { page.as_ref() };
        let is_raw = page_ref.raw.get();
        let is_uncounted = page_ref.uncounted.get();
        debug_assert!(!(is_raw && is_uncounted));
        let table = if is_raw {
            &mut self.raw_pages
        } else if is_uncounted {
            &mut self.uncounted_pages
        } else {
            &mut self.box_pages
        };
        let class = &mut table[usize::from(page_ref.class.get())];
        let head = if target == PageState::PartialSparse {
            &mut class.partial_sparse
        } else {
            &mut class.partial_dense
        };
        page_ref.state.set(target);
        page_ref.prev.set(None);
        page_ref.next.set(*head);
        if let Some(next) = *head {
            // SAFETY: See above.
            unsafe { next.as_ref() }.prev.set(Some(page));
        }
        *head = Some(page);
    }

    /// Removes a page from its class's partial list.
    fn unlink(&mut self, page: NonNull<Page>) {
        // SAFETY: The arena owns the page and the pages in its lists.
        let page_ref = unsafe { page.as_ref() };
        let state = page_ref.state.get();
        debug_assert!(matches!(
            state,
            PageState::PartialSparse | PageState::PartialDense
        ));
        let (prev, next) = (page_ref.prev.take(), page_ref.next.take());
        if let Some(next) = next {
            // SAFETY: See above.
            unsafe { next.as_ref() }.prev.set(prev);
        }
        if let Some(prev) = prev {
            // SAFETY: See above.
            unsafe { prev.as_ref() }.next.set(next);
        } else {
            let is_raw = page_ref.raw.get();
            let is_uncounted = page_ref.uncounted.get();
            debug_assert!(!(is_raw && is_uncounted));
            let table = if is_raw {
                &mut self.raw_pages
            } else if is_uncounted {
                &mut self.uncounted_pages
            } else {
                &mut self.box_pages
            };
            let class = &mut table[usize::from(page_ref.class.get())];
            if state == PageState::PartialSparse {
                class.partial_sparse = next;
            } else {
                class.partial_dense = next;
            }
        }
    }

    /// Tells the system that a released system page is used again, before a page of it is
    /// handed out (A9).
    #[cold]
    fn reuse(chunk: NonNull<Chunk>, index: usize) {
        let system_page = system::page_size().expect("only system pages are released");
        let per_system_page = system_page / PAGE_SIZE;
        let first = index / per_system_page * per_system_page;
        let pages: PageSet = ((1 << per_system_page) - 1) << first;
        // SAFETY: The arena owns the chunk.
        let chunk_ref = unsafe { chunk.as_ref() };
        chunk_ref.released.set(chunk_ref.released.get() & !pages);
        // SAFETY: The system page lies within the chunk, and `release` was called on it. All its
        // arena pages are clean (A9), so none is in use.
        unsafe { system::reuse(Chunk::page(chunk, first).cast(), system_page) };
    }

    /// Lets the system take back the memory of the free pages, without unmapping them. Returns
    /// the number of bytes released.
    pub(crate) fn release_free_pages(&mut self) -> usize {
        let Some(system_page) = system::page_size() else {
            return 0;
        };
        let per_system_page = system_page / PAGE_SIZE;
        let mut released = 0;
        let mut next_chunk = self.chunks_with_free;
        while let Some(chunk) = next_chunk {
            // SAFETY: The arena owns the chunks in its list.
            let chunk_ref = unsafe { chunk.as_ref() };
            next_chunk = chunk_ref.next.get();
            released += self.release_chunk(chunk_ref, chunk, per_system_page);
        }
        released * PAGE_SIZE
    }

    /// See `release_free_pages`. Returns the number of arena pages that were released.
    fn release_chunk(
        &mut self,
        chunk_ref: &Chunk,
        chunk: NonNull<Chunk>,
        per_system_page: usize,
    ) -> usize {
        // The pages in the free list.
        let mut candidates: PageSet = 0;
        let mut page = chunk_ref.free.get();
        while let Some(current) = page {
            candidates |= 1 << Chunk::index_of(current);
            // SAFETY: The arena owns the free pages of its chunks.
            page = unsafe { current.as_ref() }.next.get();
        }
        if candidates == 0 {
            return 0;
        }

        // A9: only system pages whose arena pages all become clean, and never the system page
        // of the header.
        let releasable = candidates | chunk_ref.clean.get();
        let group: PageSet = (1 << per_system_page) - 1;
        let mut system_pages: PageSet = 0;
        for first in (per_system_page..CHUNK_PAGES).step_by(per_system_page) {
            let pages = group << first;
            if releasable & pages == pages && candidates & pages != 0 {
                system_pages |= pages;
            }
        }
        let moved = candidates & system_pages;
        if moved == 0 {
            return 0;
        }

        // A8: the moved pages leave the free list before their memory goes, since the list
        // runs through their headers.
        let mut kept: Option<NonNull<Page>> = None;
        let mut page = chunk_ref.free.get();
        while let Some(current) = page {
            // SAFETY: The arena owns the free pages of its chunks, and the moved pages are
            // still intact while the list is rebuilt.
            let current_ref = unsafe { current.as_ref() };
            page = current_ref.next.get();
            if moved & (1 << Chunk::index_of(current)) == 0 {
                current_ref.next.set(kept);
                kept = Some(current);
            }
        }
        chunk_ref.free.set(kept);
        chunk_ref.clean.set(chunk_ref.clean.get() | moved);
        chunk_ref
            .released
            .set(chunk_ref.released.get() | system_pages);
        let count = moved.count_ones() as usize;
        self.clean_pages += count;

        // Release runs of system pages, one call for each run.
        let mut rest = system_pages;
        while rest != 0 {
            let first = rest.trailing_zeros() as usize;
            let run = (rest >> first).trailing_ones() as usize;
            rest &= !(((1 << run) - 1) << first);
            let start = Chunk::page(chunk, first).cast::<u8>();
            #[cfg(debug_assertions)]
            // SAFETY: The pages are clean and in no list, so nothing reads them (A8). The
            // pattern makes a read of a released page visible in tests where the system keeps
            // the old contents.
            unsafe {
                start.write_bytes(0xA5, run * PAGE_SIZE);
            }
            // SAFETY: The run is aligned to a system page, lies within the chunk, and holds
            // only clean pages (A9).
            unsafe { system::release(start, run * PAGE_SIZE) };
        }
        count
    }

    /// How the arena's chunks are used, in bytes.
    pub(crate) const fn usage(&self) -> ArenaUsage {
        ArenaUsage {
            mapped: self.chunks * CHUNK_SIZE,
            live: (self.chunks * Chunk::PAGES - self.free_pages) * PAGE_SIZE,
            free: (self.free_pages - self.clean_pages) * PAGE_SIZE,
        }
    }

    /// The pages of the arena's chunks that are not clean, and the free pages among them.
    #[cfg(test)]
    pub(crate) const fn page_counts(&self) -> (usize, usize) {
        (
            self.chunks * Chunk::PAGES - self.clean_pages,
            self.free_pages - self.clean_pages,
        )
    }

    /// Checks A6 and A9 for the chunks with free pages: each free page is in the free list or
    /// among the clean pages, never both, and `free_count` counts each once.
    #[cfg(test)]
    pub(crate) fn check_free_pages(&self) {
        let mut free_pages = 0;
        let mut chunk = self.chunks_with_free;
        while let Some(current) = chunk {
            // SAFETY: The arena owns the chunks in its list.
            let chunk_ref = unsafe { current.as_ref() };
            let mut listed: PageSet = 0;
            let mut page = chunk_ref.free.get();
            while let Some(free) = page {
                let bit = 1 << Chunk::index_of(free);
                assert_eq!(listed & bit, 0, "a page is twice in the free list");
                listed |= bit;
                // SAFETY: The arena owns the free pages of its chunks.
                let free_ref = unsafe { free.as_ref() };
                assert_eq!(free_ref.state.get(), PageState::Empty);
                page = free_ref.next.get();
            }
            let clean = chunk_ref.clean.get();
            assert_eq!(listed & clean, 0, "a clean page is in the free list");
            assert_eq!(clean & !Chunk::ALL, 0, "the header page is clean");
            assert_eq!(
                chunk_ref.released.get() & !clean,
                0,
                "a released page is in use"
            );
            let count = (listed | clean).count_ones() as usize;
            assert_eq!(chunk_ref.free_count.get(), count);
            free_pages += count;
            chunk = chunk_ref.next.get();
        }
        assert_eq!(free_pages, self.free_pages);
    }

    /// The number of chunks that the arena holds.
    #[cfg(test)]
    pub(crate) const fn chunk_count(&self) -> usize {
        self.chunks
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        self.defer_chunk_free = false;
        self.flush_deferred_chunks();
        if self.raw_live > 0 || self.deferred_boxes > 0 {
            // A raw slot or a trailing-storage lease outlives the heap, for example in a
            // thread-local destroyed after `BOA_GC`. Keep its backing chunks mapped.
            return;
        }
        if self.shutting_down {
            while let Some(chunk) = self.all_chunks {
                self.unlink_all_chunk(chunk);
                self.chunks -= 1;
                // SAFETY: `Collector::dump` dropped every GC box and no raw slot or trailing
                // lease outlives the heap, so every chunk can be unmapped directly.
                unsafe { Chunk::free(chunk) };
            }
            debug_assert_eq!(self.chunks, 0, "a chunk was not tracked in all_chunks");
            return;
        }
        // The collector drops and releases every box before it drops the arena, and every raw
        // slot was released (A10). So every page that is not current went back to its chunk
        // (A3).
        let _ = self.seal_nursery();
        let mut nursery = self.nursery_pages.take();
        while let Some(page) = nursery {
            // SAFETY: The arena owns every page in `nursery_pages`.
            nursery = unsafe { page.as_ref() }.next.take();
            self.retire(page);
        }
        self.dirty_uncounted_pages.clear();
        for page in std::mem::take(&mut self.uncounted_all_pages) {
            // SAFETY: The arena owns every page in `uncounted_all_pages`.
            let page_ref = unsafe { page.as_ref() };
            let state = page_ref.state.get();
            if matches!(state, PageState::PartialSparse | PageState::PartialDense) {
                self.unlink(page);
            }
            page_ref.uncounted.set(false);
            page_ref.dirty_uncounted.set(false);
            self.retire(page);
        }
        for raw in [false, true] {
            for class in 0..CLASSES {
                self.alloc_table(raw)[class] = FastAlloc::EMPTY;
                if let Some(page) = self.page_table(raw)[class].current.take() {
                    self.retire(page);
                }
            }
        }
        while let Some(chunk) = self.chunks_with_free {
            self.unlink_chunk(chunk);
            self.unlink_all_chunk(chunk);
            // SAFETY: The arena owns the chunk.
            let free_count = unsafe { chunk.as_ref() }.free_count.get();
            debug_assert_eq!(free_count, Chunk::PAGES, "a page still held a box");
            self.chunks -= 1;
            // SAFETY: The chunk is in no list, and no box is left in it.
            unsafe { Chunk::free(chunk) };
        }
        debug_assert_eq!(self.chunks, 0, "a chunk still held a box");
    }
}

/// Number of direct-mapped page slots in [`ReleaseBatch`].
///
/// Sweep interleaves drops across multiple size classes (e.g. `OrdinaryObject`, `Array`,
/// `DeclarativeEnvironment`, raw storage). Keeping a small direct-mapped table of active
/// pages avoids flushing on every alternating size class.
const RELEASE_BATCH_SLOTS: usize = 64;

#[repr(C)]
#[derive(Clone, Copy)]
struct ReleaseSlot {
    page: *mut Page,
    head: *mut u8,
    tail: *mut u8,
    count: u32,
    /// Non-zero reciprocal multiplier when `page` uses `Page::free_bits`.
    recip: u32,
}

impl ReleaseSlot {
    const EMPTY: Self = Self {
        page: std::ptr::null_mut(),
        head: std::ptr::null_mut(),
        tail: std::ptr::null_mut(),
        count: 0,
        recip: 0,
    };
}

/// Batches slot releases per [`Page`] in a small direct-mapped cache, updating each page header
/// and page state list once per batch instead of once per slot.
pub(crate) struct ReleaseBatch {
    occupied: u64,
    slots: [ReleaseSlot; RELEASE_BATCH_SLOTS],
}

impl ReleaseBatch {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            occupied: 0,
            slots: [ReleaseSlot::EMPTY; RELEASE_BATCH_SLOTS],
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn slot_index(page: NonNull<Page>) -> usize {
        (page.addr().get() / PAGE_SIZE) & (RELEASE_BATCH_SLOTS - 1)
    }

    /// Gives back the slot of a box whose value was dropped.
    ///
    /// # Safety
    ///
    /// The box must have been reserved from `arena`, its value dropped, and no live box can
    /// refer to it (A4). The collector calls this once for each such box.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn release(&mut self, arena: &mut Arena, node: GcErasedPointer) {
        let slot = node.cast::<u8>();
        // SAFETY: The caller ensures the box is in a page of this arena.
        debug_assert!(!unsafe { Page::of(slot).as_ref() }.raw.get());
        // SAFETY: The caller ensures that no live box uses the slot.
        unsafe { self.push_slot(arena, slot) };
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    unsafe fn mark_bitmap_slot(page: NonNull<Page>, slot: Slot, recip: u32) {
        let off = slot.addr().get() - page.addr().get() - Page::FIRST_SLOT;
        let bit_idx = ((off as u64 * u64::from(recip)) >> SLOT_RECIP_SHIFT) as usize;
        // SAFETY: `page` is valid and `bit_idx < 256` for all bitmap classes.
        let word_cell = unsafe { page.as_ref().free_bits.get_unchecked(bit_idx >> 6) };
        let mask = 1u64 << (bit_idx & 63);
        let prev = word_cell.get();
        debug_assert_eq!(prev & mask, 0, "double release of bitmap slot");
        word_cell.set(prev | mask);
    }

    /// Attempts to batch-release a box slot into its direct-mapped page entry without touching
    /// `Arena`; returns `false` on a slot miss so the caller can load `Arena` only on the cold path.
    ///
    /// # Safety
    ///
    /// Same contract as [`Self::release`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn try_release_fast(&mut self, node: GcErasedPointer) -> bool {
        let slot = node.cast::<u8>();
        let page = Page::of(slot);
        // SAFETY: The caller ensures the box is in a page of this arena.
        debug_assert!(!unsafe { page.as_ref() }.raw.get());
        let idx = Self::slot_index(page);
        let entry = &mut self.slots[idx];
        let entry_page = entry.page;
        if entry_page == page.as_ptr() {
            if entry.recip != 0 {
                // SAFETY: `entry.recip` matches `page`'s bitmap class.
                unsafe { Self::mark_bitmap_slot(page, slot, entry.recip) };
            } else {
                // SAFETY: Non-null matching `entry_page` guarantees `entry.head` is a valid `Slot`.
                let head = unsafe { NonNull::new_unchecked(entry.head) };
                // SAFETY: The caller ensures that no live box uses the slot.
                unsafe { set_next_free(slot, Some(head)) };
                entry.head = slot.as_ptr();
            }
            entry.count += 1;
            return true;
        }
        false
    }

    /// Handles a miss from [`Self::try_release_fast`], flushing any evicted page batch into `arena`.
    ///
    /// # Safety
    ///
    /// Same contract as [`Self::release`].
    #[cold]
    #[inline(never)]
    pub(crate) unsafe fn release_miss(&mut self, arena: &mut Arena, node: GcErasedPointer) {
        let slot = node.cast::<u8>();
        let page = Page::of(slot);
        let idx = Self::slot_index(page);
        self.occupied |= 1u64 << idx;
        // SAFETY: Forwarded to caller's contract.
        unsafe { Self::replace_slot(&mut self.slots[idx], arena, page, slot) };
    }

    /// Gives back a box slot whose last trailing-storage lease has ended.
    ///
    /// # Safety
    /// The box must have been dropped and accounted for by `Arena::defer_box_release`.
    /// Neither its head nor its tail may be used again.
    pub(crate) unsafe fn release_deferred_box(&mut self, arena: &mut Arena, slot: Slot) {
        arena.deferred_boxes -= 1;
        // SAFETY: The caller guarantees the whole box slot is unused.
        unsafe { self.release(arena, slot.cast()) };
    }

    /// Gives back a raw slot.
    ///
    /// # Safety
    ///
    /// The slot must come from `reserve_raw` of `arena`, and its owner must not use it
    /// afterwards (A10). It is released once.
    #[inline]
    pub(crate) unsafe fn release_raw(&mut self, arena: &mut Arena, slot: Slot) {
        // SAFETY: The caller ensures the slot belongs to a page of this arena.
        debug_assert!(
            unsafe { Page::of(slot).as_ref() }.raw.get(),
            "a box was released as a raw slot"
        );
        arena.raw_live -= 1;
        // SAFETY: The caller ensures that nothing uses the slot.
        unsafe { self.push_slot(arena, slot) };
    }

    #[cold]
    #[inline(never)]
    unsafe fn replace_slot(
        entry: &mut ReleaseSlot,
        arena: &mut Arena,
        page: NonNull<Page>,
        slot: Slot,
    ) {
        let prev = *entry;
        // SAFETY: `page` belongs to `arena`.
        let page_ref = unsafe { page.as_ref() };
        let recip = if page_ref.raw.get() {
            0
        } else {
            SLOT_RECIP[page_ref.class.get() as usize]
        };
        if recip != 0 {
            // SAFETY: `recip` matches `page`'s bitmap class.
            unsafe { Self::mark_bitmap_slot(page, slot, recip) };
            *entry = ReleaseSlot {
                page: page.as_ptr(),
                head: std::ptr::null_mut(),
                tail: std::ptr::null_mut(),
                count: 1,
                recip,
            };
        } else {
            *entry = ReleaseSlot {
                page: page.as_ptr(),
                head: slot.as_ptr(),
                tail: slot.as_ptr(),
                count: 1,
                recip: 0,
            };
        }
        if let Some(prev_page) = NonNull::new(prev.page) {
            if prev.recip != 0 {
                // SAFETY: `prev.count` slots were already marked in `prev_page.free_bits`.
                unsafe { arena.release_batch_bitmap(prev_page, prev.count) };
            } else {
                // SAFETY: Non-null `prev.page` guarantees `prev.head` and `prev.tail` are non-null
                // slots linked from `head` to `tail` belonging to `prev_page`.
                unsafe {
                    arena.release_batch(
                        prev_page,
                        NonNull::new_unchecked(prev.head),
                        NonNull::new_unchecked(prev.tail),
                        prev.count,
                    );
                }
            }
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    unsafe fn push_slot(&mut self, arena: &mut Arena, slot: Slot) {
        let page = Page::of(slot);
        let idx = Self::slot_index(page);
        let entry = &mut self.slots[idx];
        let entry_page = entry.page;
        if entry_page == page.as_ptr() {
            if entry.recip != 0 {
                // SAFETY: `entry.recip` matches `page`'s bitmap class.
                unsafe { Self::mark_bitmap_slot(page, slot, entry.recip) };
            } else {
                // SAFETY: Non-null matching `entry_page` guarantees `entry.head` is a valid `Slot`.
                let head = unsafe { NonNull::new_unchecked(entry.head) };
                // SAFETY: The caller ensures that no live box uses the slot.
                unsafe { set_next_free(slot, Some(head)) };
                entry.head = slot.as_ptr();
            }
            entry.count += 1;
            return;
        }
        self.occupied |= 1u64 << idx;
        // SAFETY: Forwarded to caller's contract.
        unsafe { Self::replace_slot(entry, arena, page, slot) };
    }

    /// Flushes any buffered slots into `arena`.
    ///
    /// # Safety
    ///
    /// All buffered slots must belong to `arena`.
    #[inline]
    pub(crate) unsafe fn flush(&mut self, arena: &mut Arena) {
        let mut mask = self.occupied;
        self.occupied = 0;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let entry = &mut self.slots[idx];
            // SAFETY: `occupied` only has bits set for slots populated by `replace_slot`.
            let prev_page = unsafe { NonNull::new_unchecked(entry.page) };
            let head = entry.head;
            let tail = entry.tail;
            let count = entry.count;
            let recip = entry.recip;
            entry.page = std::ptr::null_mut();
            if recip != 0 {
                // SAFETY: `count` slots were already marked in `prev_page.free_bits`.
                unsafe { arena.release_batch_bitmap(prev_page, count) };
            } else {
                // SAFETY: Non-null `prev_page` guarantees `head` and `tail` are valid linked slots.
                unsafe {
                    arena.release_batch(
                        prev_page,
                        NonNull::new_unchecked(head),
                        NonNull::new_unchecked(tail),
                        count,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BOX_ALIGNMENT, CHUNK_PAGES, PAGE_SIZE, POOL_PAGES, Page};
    use crate::{
        BOA_GC, Gc, force_collect, force_collect_young, release_free_memory, test::run_test,
    };

    /// The pages that were ever used, and the free pages among them.
    fn pages() -> (usize, usize) {
        BOA_GC.with(|gc| gc.borrow().arena.page_counts())
    }

    fn chunks() -> usize {
        BOA_GC.with(|gc| gc.borrow().arena.chunk_count())
    }

    /// The number of boxes of one type that fit in a page.
    fn boxes_per_page<T: crate::Trace + 'static>() -> usize {
        let slot = size_of::<crate::GcBox<T>>().next_multiple_of(BOX_ALIGNMENT);
        (PAGE_SIZE - Page::FIRST_SLOT) / slot
    }

    #[test]
    fn slots_of_dead_boxes_are_reused_while_their_neighbours_live() {
        run_test(|| {
            crate::test::without_stress();
            let per_page = boxes_per_page::<u64>();
            // Every other box survives, so no page becomes empty.
            let mut survivors = Vec::new();
            for i in 0..20 * per_page {
                let gc = Gc::new(i as u64);
                if i % 2 == 0 {
                    survivors.push(gc);
                }
            }
            force_collect();
            let (before, _) = pages();

            // The dead half of each page takes as many boxes again, without a new page.
            let reused: Vec<_> = (0..10 * per_page).map(|i| Gc::new(i as u64)).collect();
            assert_eq!(pages().0, before);
            for (i, gc) in survivors.iter().enumerate() {
                assert_eq!(**gc, 2 * i as u64);
            }
            for (i, gc) in reused.iter().enumerate() {
                assert_eq!(**gc, i as u64);
            }
        });
    }

    #[test]
    fn young_boxes_find_slots_while_many_old_boxes_live() {
        run_test(|| {
            crate::test::without_stress();
            // More old boxes than the 7 MiB that the arena once held.
            let old: Vec<_> = (0..400_000_u64).map(Gc::new).collect();
            force_collect();
            let young = Gc::new(7_u64);
            assert!(young.vtable().in_arena());
            assert_eq!(*young, 7);
            assert!(old.iter().enumerate().all(|(i, gc)| **gc == i as u64));
        });
    }

    #[test]
    fn chunks_go_back_beyond_one_nursery_of_free_pages() {
        run_test(|| {
            crate::test::without_stress();
            let per_page = boxes_per_page::<u64>();
            let boxes: Vec<_> = (0..3 * POOL_PAGES * per_page)
                .map(|i| Gc::new(i as u64))
                .collect();
            force_collect_young();
            assert!(pages().0 >= 3 * POOL_PAGES);
            let nursery_chunks = POOL_PAGES.div_ceil(CHUNK_PAGES - 1);
            assert!(chunks() > 2 * nursery_chunks);

            drop(boxes);
            force_collect();
            // One nursery of free pages stays, in whole chunks, with the current page's chunk.
            let after = chunks();
            assert!(
                after <= nursery_chunks + 2,
                "{after} chunks after freeing all boxes"
            );
            assert!(
                after * (CHUNK_PAGES - 1) > POOL_PAGES && pages().1 >= POOL_PAGES,
                "{after} chunks ({} free pages)",
                pages().1
            );

            // The free pages serve the next boxes.
            let again: Vec<_> = (0..POOL_PAGES * per_page)
                .map(|i| Gc::new(i as u64))
                .collect();
            assert!(chunks() <= nursery_chunks + 2);
            assert!(again.iter().enumerate().all(|(i, gc)| **gc == i as u64));
        });
    }

    #[test]
    fn high_survival_reuses_chunks_until_the_heap_shrinks_or_is_forced() {
        run_test(|| {
            crate::test::without_stress();
            let count = 2 * POOL_PAGES * boxes_per_page::<[u64; 50]>();
            let allocate = || {
                (0..count)
                    .map(|i| Gc::new([i as u64; 50]))
                    .collect::<Vec<_>>()
            };
            let automatic = || {
                BOA_GC.with(|gc| {
                    let mut gc = gc.borrow_mut();
                    crate::Collector::collect(&mut gc, false, false);
                    gc.arena.check_free_pages();
                });
            };
            let boxes = allocate();
            let peak = chunks();
            drop(boxes);
            automatic();
            assert_eq!(chunks(), peak);
            assert!(pages().1 > POOL_PAGES);

            let again = allocate();
            assert_eq!(chunks(), peak);
            assert!(again.iter().enumerate().all(|(i, gc)| gc[0] == i as u64));
            drop(again);
            automatic();
            assert_eq!(chunks(), peak);
            // No new boxes need to die to evict idle chunks.
            automatic();
            let small = chunks();
            assert!(small <= POOL_PAGES.div_ceil(CHUNK_PAGES - 1) + 2);

            drop(allocate());
            automatic();
            assert!(chunks() > small);
            force_collect();
            assert!(chunks() <= POOL_PAGES.div_ceil(CHUNK_PAGES - 1) + 2);
            BOA_GC.with(|gc| gc.borrow().arena.check_free_pages());
        });
    }

    #[test]
    fn an_emptied_page_serves_another_size() {
        run_test(|| {
            crate::test::without_stress();
            let small: Vec<_> = (0..4 * boxes_per_page::<u64>())
                .map(|i| Gc::new(i as u64))
                .collect();
            // Full pages that become partial and then empty in one sweep.
            drop(small);
            force_collect();
            let (before, free) = pages();
            assert!(free >= 3);

            let large: Vec<_> = (0..3 * boxes_per_page::<[u64; 9]>())
                .map(|i| Gc::new([i as u64; 9]))
                .collect();
            assert_eq!(pages().0, before);

            // The small class must not find the pages that it gave away.
            let small: Vec<_> = (0..4 * boxes_per_page::<u64>())
                .map(|i| Gc::new(i as u64))
                .collect();
            assert!(
                large
                    .iter()
                    .enumerate()
                    .all(|(i, gc)| **gc == [i as u64; 9])
            );
            assert!(small.iter().enumerate().all(|(i, gc)| **gc == i as u64));
        });
    }

    #[test]
    fn the_current_page_reuses_its_released_slots() {
        run_test(|| {
            crate::test::without_stress();
            // A size that no other box in the test has, so its class starts with no page.
            let per_page = boxes_per_page::<[u64; 50]>();
            let fill = || {
                (0..per_page)
                    .map(|i| Gc::new([i as u64; 50]))
                    .collect::<Vec<_>>()
            };
            // The boxes fill the current page and leave the class with no free slot.
            drop(fill());
            force_collect();
            let (before, _) = pages();
            let again = fill();
            assert_eq!(pages().0, before);
            assert!(
                again
                    .iter()
                    .enumerate()
                    .all(|(i, gc)| **gc == [i as u64; 50])
            );
        });
    }

    fn arena_free_bytes() -> usize {
        BOA_GC.with(|gc| {
            let gc = gc.borrow();
            gc.arena.check_free_pages();
            gc.arena.usage().free
        })
    }

    /// Whether this platform releases memory, so that tests can expect it.
    fn releases() -> bool {
        super::system::page_size().is_some()
    }

    #[test]
    fn released_pages_serve_new_boxes_with_every_value_intact() {
        run_test(|| {
            crate::test::without_stress();
            let per_page = boxes_per_page::<u64>();
            // Some pages keep a box, so their chunks and system pages stay partly in use.
            let boxes: Vec<_> = (0..3 * CHUNK_PAGES * per_page)
                .map(|i| Gc::new(i as u64))
                .collect();
            let survivors: Vec<_> = boxes.iter().step_by(13 * per_page).cloned().collect();
            drop(boxes);
            force_collect();
            let before = arena_free_bytes();
            assert!(before > 0);

            let released = release_free_memory().arena_bytes;
            let after = arena_free_bytes();
            if releases() {
                assert!(released > 0);
                assert_eq!(before - after, released);
            } else {
                assert_eq!((released, after), (0, before));
            }

            // New boxes of two sizes take the released pages again.
            let small: Vec<_> = (0..2 * CHUNK_PAGES * per_page)
                .map(|i| Gc::new(i as u64))
                .collect();
            let large: Vec<_> = (0..CHUNK_PAGES * boxes_per_page::<[u64; 9]>())
                .map(|i| Gc::new([i as u64; 9]))
                .collect();
            arena_free_bytes();
            assert!(small.iter().enumerate().all(|(i, gc)| **gc == i as u64));
            assert!(
                large
                    .iter()
                    .enumerate()
                    .all(|(i, gc)| **gc == [i as u64; 9])
            );
            assert!(
                survivors
                    .iter()
                    .enumerate()
                    .all(|(i, gc)| **gc == (i * 13 * per_page) as u64)
            );
        });
    }

    #[test]
    fn a_chunk_with_released_pages_goes_back_when_all_its_pages_are_free() {
        run_test(|| {
            crate::test::without_stress();
            let per_page = boxes_per_page::<u64>();
            let boxes: Vec<_> = (0..3 * POOL_PAGES * per_page)
                .map(|i| Gc::new(i as u64))
                .collect();
            // Every other run of 16 pages dies, so released pages sit next to live ones.
            let (dead, live): (Vec<_>, Vec<_>) = boxes
                .into_iter()
                .enumerate()
                .partition(|(i, _)| (i / per_page / 16).is_multiple_of(2));
            drop(dead);
            force_collect();
            release_free_memory();
            arena_free_bytes();

            drop(live);
            force_collect();
            arena_free_bytes();
            let nursery_chunks = POOL_PAGES.div_ceil(CHUNK_PAGES - 1);
            let after = chunks();
            assert!(
                after <= nursery_chunks + 2,
                "{after} chunks after freeing all boxes"
            );
        });
    }

    /// Like `random_allocations_keep_every_live_value`, with releases, and with the collections
    /// of `gc-stress` when it is on.
    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn random_allocations_survive_releases() {
        #[cfg(feature = "gc-stress")]
        const ROUNDS: u64 = 3_000;
        #[cfg(not(feature = "gc-stress"))]
        const ROUNDS: u64 = 60_000;
        run_test(|| {
            let mut seed = 0x2545_f491_4f6c_dd1d_u64;
            let mut random = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let mut live: Vec<(u64, Gc<u64>, Gc<[u64; 20]>)> = Vec::new();
            for n in 0..ROUNDS {
                let r = random();
                live.push((n, Gc::new(n), Gc::new([n; 20])));
                if r % 3 == 0 {
                    let index = (random() as usize) % live.len();
                    live.swap_remove(index);
                }
                if r % 4000 == 0 {
                    live.retain(|_| random() % 8 == 0);
                }
                match r % 1500 {
                    0 => {
                        release_free_memory();
                    }
                    1 => force_collect(),
                    _ => {}
                }
            }
            release_free_memory();
            arena_free_bytes();
            for (n, small, large) in &live {
                assert_eq!(**small, *n);
                assert!(large.iter().all(|v| v == n));
            }
        });
    }

    #[test]
    fn stats_count_live_and_free_pages() {
        run_test(|| {
            crate::test::without_stress();
            let per_page = boxes_per_page::<u64>();
            let boxes: Vec<_> = (0..64 * per_page).map(|i| Gc::new(i as u64)).collect();
            let live = crate::stats();
            assert!(live.arena_live_bytes >= 64 * PAGE_SIZE);
            assert!(live.arena_mapped_bytes >= live.arena_live_bytes + live.arena_free_bytes);

            drop(boxes);
            force_collect();
            let freed = crate::stats();
            assert!(freed.arena_free_bytes >= 63 * PAGE_SIZE);
            assert_eq!(
                freed.arena_live_bytes + freed.arena_free_bytes,
                live.arena_live_bytes + live.arena_free_bytes
            );
        });
    }

    /// Random sizes, lifetimes and collections, compared with the values each box was given.
    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn random_allocations_keep_every_live_value() {
        #[allow(clippy::large_enum_variant, variant_size_differences)]
        #[derive(crate::Trace, crate::Finalize)]
        enum Value {
            Small(u64),
            Medium([u64; 6]),
            Large([u64; 40]),
        }
        impl Value {
            fn new(kind: u64, n: u64) -> Self {
                match kind % 3 {
                    0 => Self::Small(n),
                    1 => Self::Medium([n; 6]),
                    _ => Self::Large([n; 40]),
                }
            }
            fn check(&self, n: u64) -> bool {
                match self {
                    Self::Small(v) => *v == n,
                    Self::Medium(v) => v.iter().all(|v| *v == n),
                    Self::Large(v) => v.iter().all(|v| *v == n),
                }
            }
        }

        run_test(|| {
            crate::test::without_stress();
            let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
            let mut random = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let mut live: Vec<(u64, Gc<Value>, Gc<u64>)> = Vec::new();
            for n in 0..60_000_u64 {
                let r = random();
                // Boxes of three sizes, and a `u64` box of a fourth.
                live.push((n, Gc::new(Value::new(r, n)), Gc::new(n)));
                if r % 3 == 0 && !live.is_empty() {
                    let index = (random() as usize) % live.len();
                    live.swap_remove(index);
                }
                if r % 5000 == 0 {
                    live.retain(|_| random() % 4 != 0);
                }
                match r % 4000 {
                    0 => force_collect(),
                    1 | 2 => force_collect_young(),
                    _ => {}
                }
            }
            force_collect();
            for (n, value, number) in &live {
                assert!(value.check(*n));
                assert_eq!(**number, *n);
            }
        });
    }
}
