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
//!   pages with free slots (`SizeClass::partial`), the pool of empty pages, or nowhere, because
//!   none of its slots is free (a full page). An empty page in the pool belongs to no class.
//! - A2. A slot of a page that is not in the pool is in exactly one place: a live box, the free
//!   list of its class (`SizeClass::free`, only for slots of the current page), or the free list
//!   of its page (`Page::free`). `Page::released` is the length of the page's free list.
//! - A3. So a page that is not current holds `capacity - released` live boxes, and it holds none
//!   when `released == capacity`. Only then does it go to the pool or back to the allocator. The
//!   current page is never emptied that way: its class may still hold some of its slots.
//! - A4. A slot goes back on a free list only in the sweep, after the collector dropped the value
//!   of the unmarked box in it and removed the box from the heap vectors. An unmarked box has no
//!   handle outside dead boxes, and a `Gc` in a dead box does not touch its target during the
//!   sweep (`finalizer_safe`). This is the same condition under which a boxed allocation is freed.
//! - A5. The collector allocates nothing while it collects. A released slot is therefore reused
//!   only after the collection ends, and the addresses that a collection records (I5 in
//!   `lib.rs`) belong to no new box until then.

use std::{
    alloc::{Layout, alloc, dealloc, handle_alloc_error},
    cell::Cell,
    num::NonZeroUsize,
    ptr::NonNull,
};

use crate::{GcBox, GcErasedPointer, NURSERY_CAPACITY, Trace, pointers::NonTraceable};

const PAGE_SIZE: usize = 2 * 1024;
const BOX_ALIGNMENT: usize = 8;
const MAX_BOX_SIZE: usize = PAGE_SIZE / 4;
/// One class for each multiple of `BOX_ALIGNMENT` up to `MAX_BOX_SIZE`, indexed by the slot size
/// divided by `BOX_ALIGNMENT`. The smallest indices stay unused, because every box has a header
/// and a vtable.
const CLASSES: usize = MAX_BOX_SIZE / BOX_ALIGNMENT + 1;
/// Empty pages kept for reuse. One nursery fits in them, so a program that frees what it
/// allocates between two collections takes no page from the allocator. The pages beyond this
/// go back to the allocator, so a heap that shrinks gives its memory back.
const POOL_PAGES: usize = NURSERY_CAPACITY / PAGE_SIZE;
const PAGE_LAYOUT: Layout = match Layout::from_size_align(PAGE_SIZE, PAGE_SIZE) {
    Ok(layout) => layout,
    Err(_) => panic!("invalid GC page layout"),
};

/// A free slot holds the address of the next free slot in the place of the box's vtable. The
/// header stays out of it, so that a stray write to the reference count of a dead box cannot
/// break a free list. Nothing reads the vtable of a dead box: the sweep reads it before it drops
/// the value, and no handle reaches the box afterwards (A4).
const LINK_OFFSET: usize = std::mem::offset_of!(GcBox<NonTraceable>, vtable);

type Slot = NonNull<u8>;

/// Reads the link of a free slot.
///
/// # Safety
///
/// The slot must be a free slot of a page that the arena owns.
unsafe fn next_free(slot: Slot) -> Option<Slot> {
    // SAFETY: A slot is at least as large as a box with a vtable, and the link sits where the
    // vtable is, aligned like it. The caller ensures the slot is free, so the link is written.
    unsafe { slot.add(LINK_OFFSET).cast::<Option<Slot>>().read() }
}

/// Writes the link of a free slot.
///
/// # Safety
///
/// The slot must belong to a page that the arena owns, and must not hold a live box.
unsafe fn set_next_free(slot: Slot, next: Option<Slot>) {
    // SAFETY: See `next_free`. The caller ensures that no live box uses the slot.
    unsafe { slot.add(LINK_OFFSET).cast::<Option<Slot>>().write(next) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PageState {
    /// The current page of its class.
    Current,
    /// In the list of its class's pages with free slots.
    Partial,
    /// No free slot, and in no list.
    Full,
    /// In the pool of empty pages.
    Empty,
}

#[derive(Debug)]
struct Page {
    /// Slots released since the class last took this page's free list.
    free: Cell<Option<Slot>>,
    /// The number of slots in `free`.
    released: Cell<u32>,
    /// The number of slots in the page.
    capacity: Cell<u32>,
    /// The size class of the page, unless it is empty.
    class: Cell<u8>,
    state: Cell<PageState>,
    /// The neighbours in the list of the class's pages with free slots.
    prev: Cell<Option<NonNull<Page>>>,
    next: Cell<Option<NonNull<Page>>>,
}

impl Page {
    const FIRST_SLOT: usize = size_of::<Self>().next_multiple_of(BOX_ALIGNMENT);

    fn new() -> NonNull<Self> {
        // SAFETY: PAGE_LAYOUT has nonzero size and aligns the header and slots.
        let bytes = unsafe { alloc(PAGE_LAYOUT) };
        let page = NonNull::new(bytes)
            .unwrap_or_else(|| handle_alloc_error(PAGE_LAYOUT))
            .cast::<Self>();
        // SAFETY: The fresh allocation is large and aligned enough for Page.
        unsafe {
            page.write(Self {
                free: Cell::new(None),
                released: Cell::new(0),
                capacity: Cell::new(0),
                class: Cell::new(0),
                state: Cell::new(PageState::Empty),
                prev: Cell::new(None),
                next: Cell::new(None),
            });
        };
        page
    }

    /// # Safety
    ///
    /// The arena must own the page, and no box can be alive in it.
    unsafe fn free(page: NonNull<Self>) {
        // SAFETY: Page::new used this layout and the header needs no drop.
        unsafe { dealloc(page.cast().as_ptr(), PAGE_LAYOUT) };
    }

    /// The page that holds a slot.
    fn of(slot: Slot) -> NonNull<Self> {
        slot.map_addr(|address| {
            // SAFETY: A page is aligned to PAGE_SIZE and its base is non-null. Rounding the
            // address of one of its slots down gives that base.
            unsafe { NonZeroUsize::new_unchecked(address.get() & !(PAGE_SIZE - 1)) }
        })
        .cast()
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct SizeClass {
    /// Free slots of `current`, taken from its page when the class made it current or ran out.
    free: Option<Slot>,
    current: Option<NonNull<Page>>,
    /// The first of the class's pages with free slots, other than `current`.
    partial: Option<NonNull<Page>>,
}

#[derive(Debug)]
pub(crate) struct Arena {
    classes: [SizeClass; CLASSES],
    /// Empty pages, at most `POOL_PAGES`.
    pool: Vec<NonNull<Page>>,
    /// Pages taken from the allocator and not given back.
    pages: usize,
}

impl Default for Arena {
    fn default() -> Self {
        Self {
            classes: [SizeClass::default(); CLASSES],
            pool: Vec::new(),
            pages: 0,
        }
    }
}

impl Arena {
    #[inline]
    pub(crate) const fn fits<T: Trace + 'static>() -> bool {
        size_of::<GcBox<T>>() <= MAX_BOX_SIZE && align_of::<GcBox<T>>() <= BOX_ALIGNMENT
    }

    const fn class_of<T: Trace + 'static>() -> usize {
        size_of::<GcBox<T>>().div_ceil(BOX_ALIGNMENT)
    }

    /// Returns an uninitialized slot for a `GcBox<T>`.
    #[inline]
    pub(crate) fn reserve<T: Trace + 'static>(&mut self) -> NonNull<GcBox<T>> {
        debug_assert!(Self::fits::<T>());
        let class = Self::class_of::<T>();
        let slot = match self.classes[class].free {
            Some(slot) => slot,
            None => self.refill(class),
        };
        // SAFETY: The slot is the first of the class's free list (A2).
        self.classes[class].free = unsafe { next_free(slot) };
        slot.cast()
    }

    /// Fills the empty free list of a class and returns its first slot.
    #[cold]
    #[inline(never)]
    fn refill(&mut self, class: usize) -> Slot {
        if let Some(current) = self.classes[class].current {
            // SAFETY: The arena owns the current page of each class.
            let page = unsafe { current.as_ref() };
            // Slots released by the last sweep come first, from the page the class already uses.
            if let Some(first) = page.free.take() {
                page.released.set(0);
                self.classes[class].free = Some(first);
                return first;
            }
            // Every slot of the page holds a box. A release makes it partial again.
            page.state.set(PageState::Full);
            self.classes[class].current = None;
        }

        let (page, first) = if let Some(partial) = self.classes[class].partial {
            self.unlink(partial);
            // SAFETY: The arena owns the pages in the lists of its classes.
            let page_ref = unsafe { partial.as_ref() };
            let first = page_ref
                .free
                .take()
                .expect("a partial page has a free slot");
            page_ref.released.set(0);
            (partial, first)
        } else {
            self.fresh_page(class)
        };
        // SAFETY: The arena owns the page.
        unsafe { page.as_ref() }.state.set(PageState::Current);
        self.classes[class].current = Some(page);
        self.classes[class].free = Some(first);
        first
    }

    /// Takes an empty page for a class and links all its slots. Returns the page and its first
    /// slot.
    fn fresh_page(&mut self, class: usize) -> (NonNull<Page>, Slot) {
        let page = self.pool.pop().unwrap_or_else(|| {
            self.pages += 1;
            Page::new()
        });
        let slot_size = class * BOX_ALIGNMENT;
        let capacity = (PAGE_SIZE - Page::FIRST_SLOT) / slot_size;
        // SAFETY: The arena owns the page, and an empty page holds no box.
        let page_ref = unsafe { page.as_ref() };
        page_ref
            .capacity
            .set(u32::try_from(capacity).expect("a page holds fewer than 2^32 slots"));
        page_ref
            .class
            .set(u8::try_from(class).expect("there are fewer than 256 classes"));
        page_ref.free.set(None);
        page_ref.released.set(0);

        let base = page.cast::<u8>();
        let mut next = None;
        for index in (0..capacity).rev() {
            // SAFETY: The slot lies within the page, since `capacity` slots fit after the header.
            let slot = unsafe { base.add(Page::FIRST_SLOT + index * slot_size) };
            // SAFETY: The page is empty, so no box uses the slot.
            unsafe { set_next_free(slot, next) };
            next = Some(slot);
        }
        (
            page,
            next.expect("a page has room for a box of every class"),
        )
    }

    /// Gives back the slot of a box whose value was dropped.
    ///
    /// # Safety
    ///
    /// The box must have been reserved from this arena, its value dropped, and no live box can
    /// refer to it (A4). The collector calls this once for each such box.
    pub(crate) unsafe fn release(&mut self, node: GcErasedPointer) {
        let slot = node.cast::<u8>();
        let page = Page::of(slot);
        // SAFETY: The rounded pointer is the page of the slot, which the arena owns, and it
        // keeps the page allocation's provenance.
        let page_ref = unsafe { page.as_ref() };
        // SAFETY: The caller ensures that no live box uses the slot.
        unsafe { set_next_free(slot, page_ref.free.get()) };
        page_ref.free.set(Some(slot));
        let released = page_ref.released.get() + 1;
        page_ref.released.set(released);

        match page_ref.state.get() {
            // A3: the class may still hold slots of its current page.
            PageState::Current => {}
            PageState::Full => {
                if released == page_ref.capacity.get() {
                    self.retire(page);
                } else {
                    self.link(page);
                }
            }
            PageState::Partial => {
                if released == page_ref.capacity.get() {
                    // A3: the page holds no box.
                    self.unlink(page);
                    self.retire(page);
                }
            }
            PageState::Empty => unreachable!("a box was released into an empty page"),
        }
    }

    /// Puts a page that holds no box in the pool, or gives it back to the allocator.
    fn retire(&mut self, page: NonNull<Page>) {
        if self.pool.len() < POOL_PAGES {
            // SAFETY: The arena owns the page.
            unsafe { page.as_ref() }.state.set(PageState::Empty);
            self.pool.push(page);
        } else {
            self.pages -= 1;
            // SAFETY: The page holds no box (A3), and it is in no list.
            unsafe { Page::free(page) };
        }
    }

    /// Adds a page to the front of its class's pages with free slots.
    fn link(&mut self, page: NonNull<Page>) {
        // SAFETY: The arena owns the page and the pages in its lists.
        let page_ref = unsafe { page.as_ref() };
        let class = &mut self.classes[usize::from(page_ref.class.get())];
        page_ref.state.set(PageState::Partial);
        page_ref.prev.set(None);
        page_ref.next.set(class.partial);
        if let Some(next) = class.partial {
            // SAFETY: See above.
            unsafe { next.as_ref() }.prev.set(Some(page));
        }
        class.partial = Some(page);
    }

    /// Removes a page from its class's pages with free slots.
    fn unlink(&mut self, page: NonNull<Page>) {
        // SAFETY: The arena owns the page and the pages in its lists.
        let page_ref = unsafe { page.as_ref() };
        debug_assert_eq!(page_ref.state.get(), PageState::Partial);
        let (prev, next) = (page_ref.prev.take(), page_ref.next.take());
        if let Some(next) = next {
            // SAFETY: See above.
            unsafe { next.as_ref() }.prev.set(prev);
        }
        match prev {
            // SAFETY: See above.
            Some(prev) => unsafe { prev.as_ref() }.next.set(next),
            None => self.classes[usize::from(page_ref.class.get())].partial = next,
        }
    }

    /// The number of pages that the arena holds, empty ones included.
    #[cfg(test)]
    pub(crate) const fn page_count(&self) -> usize {
        self.pages
    }

    /// The number of empty pages kept for reuse.
    #[cfg(test)]
    pub(crate) fn pooled_pages(&self) -> usize {
        self.pool.len()
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // The collector drops and releases every box before it drops the arena. So every page
        // that is not current became empty and went to the pool or back to the allocator.
        for page in self.pool.drain(..).chain(
            self.classes
                .iter_mut()
                .filter_map(|class| class.current.take()),
        ) {
            self.pages -= 1;
            // SAFETY: The arena owns the page, and the collector has emptied it.
            unsafe { Page::free(page) };
        }
        debug_assert_eq!(self.pages, 0, "a page still held a box");
    }
}

#[cfg(test)]
mod tests {
    use super::{BOX_ALIGNMENT, PAGE_SIZE, POOL_PAGES, Page};
    use crate::{BOA_GC, Gc, force_collect, force_collect_young, test::run_test};

    fn pages() -> (usize, usize) {
        BOA_GC.with(|gc| {
            let gc = gc.borrow();
            (gc.arena.page_count(), gc.arena.pooled_pages())
        })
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
    fn empty_pages_go_back_beyond_the_pool() {
        run_test(|| {
            crate::test::without_stress();
            let per_page = boxes_per_page::<u64>();
            let boxes: Vec<_> = (0..3 * POOL_PAGES * per_page)
                .map(|i| Gc::new(i as u64))
                .collect();
            force_collect_young();
            assert!(pages().0 >= 3 * POOL_PAGES);

            drop(boxes);
            force_collect();
            let (after, pooled) = pages();
            assert_eq!(pooled, POOL_PAGES);
            // The pool, and at most the current page of the class.
            assert!(
                after <= POOL_PAGES + 1,
                "{after} pages after freeing all boxes"
            );

            // The pooled pages serve the next boxes.
            let again: Vec<_> = (0..POOL_PAGES * per_page)
                .map(|i| Gc::new(i as u64))
                .collect();
            assert!(pages().0 <= POOL_PAGES + 1);
            assert!(again.iter().enumerate().all(|(i, gc)| **gc == i as u64));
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
            let (before, pooled) = pages();
            assert!(pooled >= 3);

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
