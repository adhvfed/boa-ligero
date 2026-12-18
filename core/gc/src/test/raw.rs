use std::{cell::RefCell, ptr::NonNull};

use super::run_test;
use crate::{Finalize, Gc, Trace, force_collect, raw, release_free_memory, stats};

/// The low byte of `i`, to fill a block.
fn byte(i: usize) -> u8 {
    i.to_le_bytes()[0]
}

/// An owner of a raw slot, like the property storage of an object.
struct Block {
    slot: NonNull<u8>,
    size: usize,
}

impl Block {
    fn new(bytes: usize, fill: u8) -> Self {
        let slot = raw::allocate(bytes);
        let size = raw::slot_size(bytes);
        // SAFETY: The slot holds `size` bytes, and only this block uses it.
        unsafe { slot.write_bytes(fill, size) };
        Self { slot, size }
    }

    fn holds(&self, fill: u8) -> bool {
        // SAFETY: See `new`.
        (0..self.size).all(|index| unsafe { *self.slot.as_ptr().add(index) } == fill)
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: The slot came from `raw::allocate`, and the block gives it back once.
        unsafe { raw::deallocate(self.slot, self.size) };
    }
}

impl Finalize for Block {}

// SAFETY: A block holds no `Gc`.
unsafe impl Trace for Block {
    crate::empty_trace!();
}

#[test]
fn rejected_allocations_leave_the_raw_cache_unchanged() {
    run_test(|| {
        super::without_stress();
        let before = stats().raw_bytes;
        for bytes in [0, raw::MAX_BYTES + 1, usize::MAX] {
            assert!(std::panic::catch_unwind(|| raw::allocate(bytes)).is_err());
            assert_eq!(stats().raw_bytes, before);
        }
        // A cache miss cannot borrow the arena while the collector holds it.
        crate::BOA_GC.with(|gc| {
            let _guard = gc.borrow_mut();
            assert!(std::panic::catch_unwind(|| raw::allocate(raw::MAX_BYTES)).is_err());
        });
        assert_eq!(stats().raw_bytes, before);
        for bytes in [1, raw::MAX_BYTES] {
            let block = Block::new(bytes, 0xAE);
            assert_eq!(stats().raw_bytes, before + raw::slot_size(bytes));
            assert!(block.holds(0xAE));
            drop(block);
            assert_eq!(stats().raw_bytes, before);
        }
    });
}

#[test]
fn raw_slots_keep_their_bytes_and_are_reused() {
    run_test(|| {
        super::without_stress();
        let blocks: Vec<_> = (0..2_000)
            .map(|i| Block::new(8 + i % 60 * 8, byte(i)))
            .collect();
        assert!(stats().raw_bytes >= blocks.iter().map(|block| block.size).sum::<usize>());
        assert!(
            blocks
                .iter()
                .enumerate()
                .all(|(i, block)| block.holds(byte(i)))
        );
        let mapped = stats().arena_mapped_bytes;
        drop(blocks);
        assert_eq!(stats().raw_bytes, 0);
        let again: Vec<_> = (0..2_000)
            .map(|i| Block::new(8 + i % 60 * 8, !byte(i)))
            .collect();
        assert_eq!(stats().arena_mapped_bytes, mapped);
        assert!(
            again
                .iter()
                .enumerate()
                .all(|(i, block)| block.holds(!byte(i)))
        );
    });
}

#[test]
fn raw_slots_and_boxes_never_share_a_page() {
    run_test(|| {
        super::without_stress();
        // Boxes and raw slots of the same size, interleaved.
        let mut boxes = Vec::new();
        let mut blocks = Vec::new();
        for i in 0..1_000_u64 {
            boxes.push(Gc::new([i; 3]));
            blocks.push(Block::new(32, i.to_le_bytes()[0]));
        }
        let page = |address: usize| address & !(2 * 1024 - 1);
        for gc in &boxes {
            let address = std::ptr::from_ref::<[u64; 3]>(gc).addr();
            assert!(
                blocks
                    .iter()
                    .all(|block| page(block.slot.addr().get()) != page(address))
            );
        }
        assert!(
            blocks
                .iter()
                .enumerate()
                .all(|(i, block)| block.holds(byte(i)))
        );
    });
}

#[test]
fn owners_dropped_by_the_sweep_give_their_slots_back() {
    run_test(|| {
        super::without_stress();
        let kept: Vec<_> = (0..500_usize)
            .map(|i| Gc::new(Block::new(48, byte(i))))
            .collect();
        for i in 0..20_000 {
            drop(Gc::new(Block::new(16 + i % 4 * 16, 0xEE)));
        }
        let peak = stats().arena_live_bytes;
        force_collect();
        assert_eq!(stats().raw_bytes, 500 * raw::slot_size(48));
        assert!(kept.iter().enumerate().all(|(i, gc)| gc.holds(byte(i))));
        drop(kept);
        force_collect();
        assert_eq!(stats().raw_bytes, 0);
        assert!(peak > 500 * 2 * 1024);
        // After the collection, the cache keeps up to 8 KiB of slots of each of the four raw
        // classes, and the rest of the raw pages went back to their chunks. The kept slots can
        // sit in different pages.
        assert!(stats().arena_live_bytes <= 64 * crate::arena::PAGE_SIZE);
        // `release_free_memory` empties the cache, leaving at most the current page of each class.
        release_free_memory();
        assert!(stats().arena_live_bytes <= 5 * crate::arena::PAGE_SIZE);
    });
}

/// A block that reads its bytes when it is dropped.
struct CheckedOnDrop(Block, u8);

impl Drop for CheckedOnDrop {
    fn drop(&mut self) {
        // A panic in a thread-local's destructor aborts the test.
        assert!(
            self.0.holds(self.1),
            "a raw slot changed after the heap was gone"
        );
    }
}

/// Keeps a block outside the heap in a thread-local that is destroyed after the collector's,
/// and optionally a `Gc` too, which makes the collector leak its heap.
fn keep_until_after_the_heap(with_handle: bool) {
    thread_local! {
        static KEPT: RefCell<Option<(CheckedOnDrop, Option<Gc<Block>>)>> =
            const { RefCell::new(None) };
    }
    std::thread::spawn(move || {
        // KEPT is registered first, so it is destroyed after the collector's thread-local.
        KEPT.with(|kept| {
            let outside = CheckedOnDrop(Block::new(64, 0x5A), 0x5A);
            let inside = with_handle.then(|| Gc::new(Block::new(64, 0xA5)));
            // Garbage around it, so its chunk also held boxes.
            for i in 0..5_000 {
                drop(Gc::new(Block::new(64, byte(i))));
            }
            *kept.borrow_mut() = Some((outside, inside));
        });
    })
    .join()
    .expect("the thread exits without a panic");
}

#[test]
fn a_raw_slot_that_outlives_the_heap_stays_readable() {
    keep_until_after_the_heap(false);
}

#[test]
fn a_raw_slot_that_outlives_a_leaked_heap_stays_readable() {
    keep_until_after_the_heap(true);
}
