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
fn jit_layout_bounds_and_rounding_match_the_arena() {
    use crate::{arena, jit, raw, trailing};

    #[repr(align(16))]
    #[derive(Finalize, Trace)]
    struct OverAligned;

    assert!(jit::extended_box_layout::<OverAligned>(0).is_none());
    let offset = trailing::payload_offset::<u64>();
    let max_tail = raw::MAX_BYTES - offset;
    for tail in 0..=max_tail {
        let layout = jit::extended_box_layout::<u64>(tail).expect("fits in a slot");
        assert_eq!(layout.payload_offset(), offset);
        assert_eq!(
            layout.class(),
            (offset + tail).div_ceil(arena::BOX_ALIGNMENT)
        );
        assert!((1..arena::CLASSES).contains(&layout.class()));
    }
    assert!(jit::extended_box_layout::<u64>(max_tail + 1).is_none());
    assert!(jit::extended_box_layout::<u64>(usize::MAX).is_none());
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

#[test]
fn raw_trailing_bytes_and_non_resurrecting_fused_sweep() {
    run_test(|| {
        without_stress();
        for slots in 1..=8usize {
            let bytes = slots * size_of::<u64>();
            let (gc, lease) =
                // SAFETY: `u64` has an empty finalizer and cannot resurrect.
                unsafe { Gc::try_new_with_trailing_bytes_non_resurrecting(slots as u64, bytes) }
                    .expect("1..=8 trailing u64 slots fit in an arena slot");
            let ptr = lease.into_raw().cast::<u64>();
            for i in 0..slots {
                // SAFETY: `lease` owns `slots` 8-byte-aligned `u64`s.
                unsafe { ptr.as_ptr().add(i).write((slots * 100 + i) as u64) };
            }
            for i in 0..slots {
                // SAFETY: Written immediately above.
                assert_eq!(unsafe { *ptr.as_ptr().add(i) }, (slots * 100 + i) as u64);
            }
            assert_eq!(*gc, slots as u64);
            // SAFETY: `ptr` came from `RawTrailingStorage::into_raw` on this thread once.
            drop(unsafe { crate::RawTrailingStorage::from_raw(ptr.cast()) });
            drop(gc);
        }
        force_collect();
        Harness::assert_empty_gc();
        assert_eq!(deferred_boxes(), 0);
    });
}

#[test]
fn resurrecting_finalizer_can_revive_non_resurrecting_object_and_its_children() {
    use std::cell::RefCell;

    #[derive(Finalize, Trace)]
    struct NonResurrectingNode {
        tag: u32,
        child: Gc<u32>,
    }

    thread_local! {
        static REVIVED: RefCell<Option<Gc<NonResurrectingNode>>> = const { RefCell::new(None) };
    }

    #[derive(Trace)]
    struct ReviveTrigger(crate::WeakGc<NonResurrectingNode>);

    impl Finalize for ReviveTrigger {
        fn finalize(&self) {
            REVIVED.with(|slot| *slot.borrow_mut() = self.0.upgrade());
        }
    }

    run_test(|| {
        without_stress();
        let child = Gc::new(99_u32);
        // SAFETY: `NonResurrectingNode` has an empty `Finalize` and holds only `Gc<u32>`.
        let parent = unsafe { Gc::new_non_resurrecting(NonResurrectingNode { tag: 7, child }) };
        let trigger = Gc::new(ReviveTrigger(crate::WeakGc::new(&parent)));
        // Also allocate another dead non-resurrecting object in the same cycle to exercise mixed
        // sweep with partial resurrection.
        let bystander = Gc::new(123_u32);
        drop(parent);
        drop(trigger);
        drop(bystander);

        force_collect();
        let revived = REVIVED
            .with(|slot| slot.borrow_mut().take())
            .expect("custom finalizer must revive non-resurrecting parent");
        assert_eq!(revived.tag, 7);
        assert_eq!(*revived.child, 99);

        // Surviving child must stay alive across another collection while `revived` is rooted.
        force_collect();
        assert_eq!(*revived.child, 99);

        drop(revived);
        force_collect();
        Harness::assert_empty_gc();
    });
}

#[test]
fn mixed_resurrecting_and_non_resurrecting_boxes_sweep_cleanly() {
    use std::cell::Cell;

    thread_local! {
        static FINALIZED: Cell<usize> = const { Cell::new(0) };
    }

    #[derive(Trace)]
    struct CustomFin {
        keep: Gc<u64>,
    }

    impl Finalize for CustomFin {
        fn finalize(&self) {
            FINALIZED.with(|c| c.set(c.get() + 1));
        }
    }

    #[derive(Finalize, Trace)]
    struct LargeBox {
        #[unsafe_ignore_trace]
        _pad: [u64; 128],
        keep: Gc<u64>,
    }

    run_test(|| {
        without_stress();
        FINALIZED.with(|c| c.set(0));

        let survivor = Gc::new(42_u64);
        let dead_resurrecting = Gc::new(CustomFin {
            keep: survivor.clone(),
        });
        // SAFETY: `LargeBox` has an empty `Finalize` and holds only `Gc<u64>`.
        let dead_large = unsafe {
            Gc::new_non_resurrecting(LargeBox {
                _pad: [0; 128],
                keep: survivor.clone(),
            })
        };
        let (dead_ext, ext_lease) =
            // SAFETY: `Gc<u64>` has a non-resurrecting finalizer.
            unsafe { Gc::try_new_with_trailing_bytes_non_resurrecting(survivor.clone(), 24) }
                .unwrap();

        drop(dead_resurrecting);
        drop(dead_large);
        drop(ext_lease);
        drop(dead_ext);

        force_collect();
        assert_eq!(FINALIZED.with(Cell::get), 1);
        assert_eq!(*survivor, 42);
        assert_eq!(deferred_boxes(), 0);

        drop(survivor);
        force_collect();
        Harness::assert_empty_gc();
        assert_eq!(deferred_boxes(), 0);
    });
}
