//! Bump allocation for small GC boxes. The collector still traces individual
//! boxes, so a survivor can be promoted without moving it or its neighbours.

use std::{
    alloc::{Layout, alloc, dealloc, handle_alloc_error},
    cell::Cell,
    num::NonZeroUsize,
    ptr::NonNull,
};

use crate::{GcBox, GcErasedPointer, Trace};

const PAGE_SIZE: usize = 2 * 1024;
const BOX_ALIGNMENT: usize = 8;
const MAX_BOX_SIZE: usize = PAGE_SIZE / 4;
// Sparse survivors may pin pages. Bound the total space they can retain.
const MAX_PAGES: usize = (7 * 1024 * 1024) / PAGE_SIZE;
const PAGE_LAYOUT: Layout = match Layout::from_size_align(PAGE_SIZE, PAGE_SIZE) {
    Ok(layout) => layout,
    Err(_) => panic!("invalid GC page layout"),
};

#[derive(Debug)]
struct Page {
    live: Cell<usize>,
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
        unsafe { page.write(Self { live: Cell::new(0) }) };
        page
    }

    /// # Safety
    ///
    /// The arena must still own the page and no boxes can be alive in it.
    unsafe fn free(page: NonNull<Self>) {
        // SAFETY: Page::new used this layout and the header needs no drop.
        unsafe { dealloc(page.cast().as_ptr(), PAGE_LAYOUT) };
    }
}

#[derive(Debug)]
pub(crate) struct Arena {
    pages: Vec<NonNull<Page>>,
    active: NonNull<Page>,
    cursor: usize,
}

impl Default for Arena {
    fn default() -> Self {
        Self {
            pages: Vec::new(),
            active: NonNull::dangling(),
            // An allocation must open the first page before using `active`.
            cursor: PAGE_SIZE,
        }
    }
}

impl Arena {
    #[inline]
    pub(crate) const fn fits<T: Trace + 'static>() -> bool {
        size_of::<GcBox<T>>() <= MAX_BOX_SIZE && align_of::<GcBox<T>>() <= BOX_ALIGNMENT
    }

    #[inline]
    pub(crate) fn reserve<T: Trace + 'static>(&mut self) -> Option<NonNull<GcBox<T>>> {
        debug_assert!(Self::fits::<T>());
        let size = size_of::<GcBox<T>>().next_multiple_of(BOX_ALIGNMENT);
        if self.cursor + size > PAGE_SIZE {
            if self.pages.len() == MAX_PAGES {
                return None;
            }
            self.push_page();
        }
        let page = self.active;
        // SAFETY: The arena owns the page, and the aligned slot at cursor
        // is entirely within it and has not been used since it was empty.
        let slot = unsafe { page.cast::<u8>().add(self.cursor) }.cast();
        // SAFETY: The page header is initialized and its count is a Cell.
        let live = unsafe { &page.as_ref().live };
        live.set(live.get() + 1);
        self.cursor += size;
        Some(slot)
    }

    /// # Safety
    ///
    /// The box must belong to a live arena page. The collector calls this once
    /// after dropping the box's value.
    pub(crate) unsafe fn release_box(node: GcErasedPointer) {
        let page = node
            .map_addr(|address| {
                // SAFETY: A live page is aligned to PAGE_SIZE and its base
                // is non-null. Rounding the box address down gives that base.
                unsafe { NonZeroUsize::new_unchecked(address.get() & !(PAGE_SIZE - 1)) }
            })
            .cast::<Page>();
        // SAFETY: The rounded pointer retains the page allocation's provenance.
        let live = unsafe { &page.as_ref().live };
        live.set(live.get() - 1);
    }

    #[cold]
    fn push_page(&mut self) {
        self.pages.reserve(1);
        let page = Page::new();
        self.pages.push(page);
        self.active = page;
        self.cursor = Page::FIRST_SLOT;
    }

    pub(crate) fn recycle_empty_pages(&mut self) {
        let active = self.active;
        self.pages.retain(|&page| {
            // SAFETY: Every entry is a page still owned by this arena.
            let empty = unsafe { page.as_ref().live.get() == 0 };
            if page == active {
                if empty {
                    self.cursor = Page::FIRST_SLOT;
                }
                return true;
            }
            if empty {
                // SAFETY: All its boxes were swept, and the page will be removed.
                unsafe { Page::free(page) };
            }
            !empty
        });
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // The owning collector drops all boxes before it drops the arena.
        for page in self.pages.drain(..) {
            // SAFETY: The arena owns the pages, and the collector has emptied them.
            unsafe { Page::free(page) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BOX_ALIGNMENT, PAGE_SIZE, Page};
    use crate::{BOA_GC, Gc, force_collect, test::run_test};

    #[test]
    fn pages_are_recycled_after_their_last_survivor_dies() {
        run_test(|| {
            let survivor = Gc::new(42_u8);
            for _ in 0..3 * PAGE_SIZE / BOX_ALIGNMENT {
                drop(Gc::new(0_u8));
            }

            force_collect();
            assert_eq!(*survivor, 42);
            BOA_GC.with(|gc| assert_eq!(gc.borrow().arena.pages.len(), 2));

            drop(survivor);
            force_collect();
            BOA_GC.with(|gc| {
                let gc = gc.borrow();
                assert_eq!(gc.arena.pages.len(), 1);
                assert_eq!(gc.arena.cursor, Page::FIRST_SLOT);
            });
        });
    }
}
