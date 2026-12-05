use std::mem::MaybeUninit;

use super::{Harness, run_test, without_stress};
use crate::{BOA_GC, Finalize, Gc, GcBox, GcRefCell, Trace, TrailingStorage, force_collect};

/// Trailing bytes of a size that no other box in these tests uses, so each test owns its class.
type Tail = [u64; 9];

fn deferred_boxes() -> usize {
    BOA_GC.with(|gc| gc.borrow().arena.deferred_boxes())
}

fn address<T: Trace + ?Sized>(gc: &Gc<T>) -> usize {
    gc.inner_ptr().as_ptr().cast::<u8>().addr()
}

/// Writes `value` to each word of the lease and returns its raw pointer.
fn fill(lease: TrailingStorage<Tail>, value: u64) -> std::ptr::NonNull<MaybeUninit<Tail>> {
    let raw = lease.into_raw();
    // SAFETY: The lease owns the bytes, and nothing else refers to them.
    unsafe { raw.as_ptr().write(MaybeUninit::new([value; 9])) };
    raw
}

/// Reads back the words of the lease.
fn read(raw: std::ptr::NonNull<MaybeUninit<Tail>>) -> Tail {
    // SAFETY: `fill` initialized the bytes, and the lease is alive.
    unsafe { raw.as_ref().assume_init() }
}

/// A box that keeps the lease of another box, like an object that took the storage of another.
#[derive(Default, Finalize, Trace)]
struct Holder {
    #[unsafe_ignore_trace]
    lease: GcRefCell<Option<TrailingStorage<Tail>>>,
}

#[test]
fn a_layout_beyond_an_arena_slot_is_refused() {
    run_test(|| {
        let Err(value) = Gc::try_new_with_trailing_storage::<[u8; 4096]>(7_u64) else {
            panic!("a 4 KiB tail cannot share an arena slot");
        };
        assert_eq!(value, 7);
    });
}

#[test]
fn the_box_counts_only_its_head() {
    run_test(|| {
        without_stress();
        let (gc, lease) = Gc::try_new_with_trailing_storage::<Tail>(3_u64).unwrap();
        Harness::assert_exact_bytes_allocated(size_of::<GcBox<u64>>());
        assert_eq!(*gc, 3);
        drop(lease);
        drop(gc);
        force_collect();
        Harness::assert_empty_gc();
        assert_eq!(deferred_boxes(), 0);
    });
}

#[test]
fn counted_slots_remain_writable_after_the_head_drops() {
    run_test(|| {
        let (gc, lease) = Gc::try_new_with_trailing_slots::<u64>(3_u64, 8).unwrap();
        let raw = lease.into_raw();
        drop(gc);
        force_collect();
        assert_eq!(deferred_boxes(), 1);

        for index in 0..8 {
            // SAFETY: The lease still owns all eight slots, past the already dropped head.
            unsafe { raw.add(index).write(MaybeUninit::new(index as u64)) };
        }
        for index in 0..8 {
            // SAFETY: The preceding loop initialized this slot.
            assert_eq!(
                unsafe { raw.add(index).as_ref().assume_init() },
                index as u64
            );
        }
        // SAFETY: `raw` was transferred to this test and is reconstructed only once.
        drop(unsafe { TrailingStorage::from_raw(raw) });
        crate::release_free_memory();
        assert_eq!(deferred_boxes(), 0);
    });
}

#[test]
fn the_slot_goes_back_with_the_box_when_the_lease_ends_first() {
    run_test(|| {
        without_stress();
        let (gc, lease) = Gc::try_new_with_trailing_storage::<Tail>(1_u64).unwrap();
        let raw = fill(lease, 11);
        assert_eq!(read(raw), [11; 9]);
        // SAFETY: `raw` came from `into_raw` on this thread and is converted back once.
        drop(unsafe { TrailingStorage::from_raw(raw) });
        drop(gc);
        force_collect();
        Harness::assert_empty_gc();
        assert_eq!(deferred_boxes(), 0);
    });
}

#[test]
fn a_lease_keeps_the_slot_of_a_dead_box() {
    run_test(|| {
        without_stress();
        let (gc, lease) = Gc::try_new_with_trailing_storage::<Tail>(1_u64).unwrap();
        let first = address(&gc);
        let raw = fill(lease, 22);
        drop(gc);
        force_collect();
        Harness::assert_empty_gc();
        assert_eq!(deferred_boxes(), 1);

        // The slot stays reserved, so a new box of the class cannot overwrite the tail.
        let (other, other_lease) = Gc::try_new_with_trailing_storage::<Tail>(2_u64).unwrap();
        assert_ne!(address(&other), first);
        let other_raw = fill(other_lease, 33);
        assert_eq!(read(raw), [22; 9]);

        // SAFETY: `raw` came from `into_raw` on this thread and is converted back once.
        drop(unsafe { TrailingStorage::from_raw(raw) });
        assert_eq!(deferred_boxes(), 1, "the slot waits for the next trim");
        force_collect();
        assert_eq!(deferred_boxes(), 0);
        assert_eq!(read(other_raw), [33; 9]);
        // SAFETY: As above.
        drop(unsafe { TrailingStorage::from_raw(other_raw) });
        drop(other);
        force_collect();
        assert_eq!(deferred_boxes(), 0);
    });
}

/// Two dead boxes, where one holds the lease of the other, in both sweep orders.
#[test]
fn a_lease_held_by_another_dead_box_is_released_in_either_order() {
    run_test(|| {
        without_stress();

        // The lender sweeps first: its head drops while the holder still has the lease.
        let (lender, lease) = Gc::try_new_with_trailing_storage::<Tail>(1_u64).unwrap();
        let holder = Gc::new(Holder::default());
        *holder.lease.borrow_mut() = Some(lease);
        drop(lender);
        drop(holder);
        force_collect();
        Harness::assert_empty_gc();
        assert_eq!(deferred_boxes(), 0);

        // The holder sweeps first: the lease ends before the lender's head drops.
        let holder = Gc::new(Holder::default());
        let (lender, lease) = Gc::try_new_with_trailing_storage::<Tail>(2_u64).unwrap();
        *holder.lease.borrow_mut() = Some(lease);
        drop(lender);
        drop(holder);
        force_collect();
        Harness::assert_empty_gc();
        assert_eq!(deferred_boxes(), 0);
    });
}

#[test]
fn many_leases_that_outlive_their_boxes_go_back_together() {
    run_test(|| {
        without_stress();
        let leases: Vec<_> = (0..1_000_u64)
            .map(|i| {
                let (gc, lease) = Gc::try_new_with_trailing_storage::<Tail>(i).unwrap();
                drop(gc);
                fill(lease, i)
            })
            .collect();
        force_collect();
        assert_eq!(deferred_boxes(), 1_000);
        for (i, raw) in leases.iter().enumerate() {
            assert_eq!(read(*raw), [i as u64; 9]);
        }
        for raw in leases {
            // SAFETY: Each pointer came from `into_raw` on this thread and is converted back once.
            drop(unsafe { TrailingStorage::from_raw(raw) });
        }
        // The heap is empty, so only `release_free_memory` trims the queue.
        crate::release_free_memory();
        assert_eq!(deferred_boxes(), 0);
    });
}
