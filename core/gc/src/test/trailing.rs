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

mod nursery_tests {
    use std::{
        cell::{Cell, RefCell},
        ptr::NonNull,
    };

    use super::{Harness, deferred_boxes, run_test, without_stress};
    use crate::{
        BOA_GC, Finalize, GcBox, RawTrailingStorage, Trace, Tracer, clear_trivial_drop_raw,
        force_collect, force_collect_young, jit, release_free_memory, trailing, with_roots,
    };

    thread_local! {
        static NURSERY_DROPS: Cell<usize> = const { Cell::new(0) };
    }

    #[derive(Finalize)]
    struct TrivialNode {
        _id: u64,
    }

    // SAFETY: `TrivialNode` holds no GC references.
    unsafe impl Trace for TrivialNode {
        unsafe fn trace(&self, _tracer: &mut Tracer) {}
        unsafe fn trace_non_roots(&self) {}
        fn run_finalizer(&self) {}
    }

    #[derive(Finalize)]
    struct DropNode {
        id: u64,
        counted: bool,
        lease: Option<RawTrailingStorage>,
    }

    impl Drop for DropNode {
        fn drop(&mut self) {
            if self.counted {
                NURSERY_DROPS.with(|c| c.set(c.get() + 1));
            }
            drop(self.lease.take());
        }
    }

    // SAFETY: `DropNode` holds no GC references.
    unsafe impl Trace for DropNode {
        unsafe fn trace(&self, _tracer: &mut Tracer) {}
        unsafe fn trace_non_roots(&self) {}
        fn run_finalizer(&self) {}
    }

    #[derive(Finalize)]
    struct WideHeadNode {
        _words: [u64; 4],
    }

    // SAFETY: `WideHeadNode` holds no GC references.
    unsafe impl Trace for WideHeadNode {
        unsafe fn trace(&self, _tracer: &mut Tracer) {}
        unsafe fn trace_non_roots(&self) {}
        fn run_finalizer(&self) {}
    }

    struct RawRoots(RefCell<Vec<crate::GcErasedPointer>>);

    impl Finalize for RawRoots {}

    // SAFETY: Every pointer in `self.0` is a live `GcBox` for the duration of `with_roots`.
    unsafe impl Trace for RawRoots {
        unsafe fn trace(&self, tracer: &mut Tracer) {
            for &node in self.0.borrow().iter() {
                tracer.enqueue(node);
            }
        }
        unsafe fn trace_non_roots(&self) {}
        fn run_finalizer(&self) {}
    }

    /// Allocates an unrooted pure-tracing extended box via `jit::try_alloc_fast_slot`, matching
    /// the JIT inline-object allocation contract.
    unsafe fn alloc_nursery_with<T: Trace + 'static>(
        layout: &jit::ExtendedBoxLayout<T>,
        make_value: impl FnOnce(NonNull<u8>) -> T,
        trivial_drop: bool,
    ) -> NonNull<u8> {
        let gc_ptr = jit::fast_gc_ptr();
        assert!(!gc_ptr.is_null(), "fast_gc_ptr must be available in test");
        let slot = loop {
            // SAFETY: `gc_ptr` is this thread's unborrowed `BoaGc`.
            if let Some(slot) = unsafe { jit::try_alloc_fast_slot(gc_ptr, layout) } {
                break slot;
            }
            force_collect_young();
        };
        // SAFETY: `slot` has `layout` bytes aligned to `BOX_ALIGNMENT`.
        unsafe {
            let value_ptr = jit::write_extended_prototype_header_canonical_unrooted::<T, T>(
                slot,
                true,
                trivial_drop,
                true,
            );
            value_ptr.write(make_value(slot));
            if !trivial_drop {
                clear_trivial_drop_raw(slot);
            }
        }
        slot
    }

    unsafe fn alloc_nursery<T: Trace + 'static>(
        layout: &jit::ExtendedBoxLayout<T>,
        value: T,
        trivial_drop: bool,
    ) -> NonNull<u8> {
        // SAFETY: Forwarded to `alloc_nursery_with`.
        unsafe { alloc_nursery_with(layout, |_| value, trivial_drop) }
    }

    #[test]
    fn nursery_trivial_dead_pages_reset_in_o1_and_reuse_chunks() {
        run_test(|| {
            without_stress();
            let layout = jit::extended_box_layout::<TrivialNode>(16).unwrap();
            let count = 600usize;
            for i in 0..count {
                // SAFETY: `TrivialNode` has trivial drop and no GC edges.
                let _ = unsafe { alloc_nursery(&layout, TrivialNode { _id: i as u64 }, true) };
            }
            Harness::assert_exact_bytes_allocated(count * size_of::<GcBox<TrivialNode>>());
            let chunks_before = BOA_GC.with(|gc| gc.borrow().arena.chunk_count());
            assert!(chunks_before >= 1);

            force_collect_young();
            Harness::assert_empty_gc();
            BOA_GC.with(|gc| gc.borrow().arena.check_free_pages());

            // Re-allocating the same count must reuse the reset nursery pages without new chunks.
            for i in 0..count {
                // SAFETY: Same as above.
                let _ = unsafe { alloc_nursery(&layout, TrivialNode { _id: i as u64 }, true) };
            }
            assert_eq!(
                BOA_GC.with(|gc| gc.borrow().arena.chunk_count()),
                chunks_before
            );
            force_collect_young();
            Harness::assert_empty_gc();
        });
    }

    #[test]
    fn nursery_non_trivial_dead_pages_drop_every_box_once_and_reset() {
        run_test(|| {
            without_stress();
            NURSERY_DROPS.with(|c| c.set(0));
            let layout = jit::extended_box_layout::<DropNode>(16).unwrap();
            let payload_off = trailing::payload_offset::<DropNode>();
            let count = 400usize;
            for i in 0..count {
                let counted = i % 2 == 0;
                // SAFETY: Non-trivial boxes clear `TRIVIAL_DROP_BIT` via `clear_trivial_drop_raw`,
                // and own their trailing lease so dropping releases both head and tail together.
                let _ = unsafe {
                    alloc_nursery_with(
                        &layout,
                        |slot| DropNode {
                            id: i as u64,
                            counted,
                            lease: counted
                                .then(|| RawTrailingStorage::from_raw(slot.byte_add(payload_off))),
                        },
                        !counted,
                    )
                };
            }
            Harness::assert_exact_bytes_allocated(count * size_of::<GcBox<DropNode>>());
            force_collect_young();
            assert_eq!(NURSERY_DROPS.with(Cell::get), count / 2);
            assert_eq!(deferred_boxes(), 0);
            Harness::assert_empty_gc();
            BOA_GC.with(|gc| gc.borrow().arena.check_free_pages());
        });
    }

    #[test]
    fn nursery_partial_survivors_promote_adopt_and_collect_cleanly() {
        run_test(|| {
            without_stress();
            NURSERY_DROPS.with(|c| c.set(0));
            let layout = jit::extended_box_layout::<DropNode>(16).unwrap();
            let payload_off = trailing::payload_offset::<DropNode>();
            let roots = RawRoots(RefCell::new(Vec::new()));
            let total = 500usize;
            let mut expected_live = 0usize;
            let mut expected_dead_drops = 0usize;

            with_roots(&roots, || {
                for i in 0..total {
                    let keep = i % 10 == 0;
                    let counted = i % 3 == 0;
                    // SAFETY: `keep` boxes are immediately pushed to `roots` before any GC.
                    let slot = unsafe {
                        alloc_nursery_with(
                            &layout,
                            |slot| DropNode {
                                id: i as u64,
                                counted,
                                lease: counted.then(|| {
                                    RawTrailingStorage::from_raw(slot.byte_add(payload_off))
                                }),
                            },
                            !counted,
                        )
                    };
                    if keep {
                        roots.0.borrow_mut().push(slot.cast());
                        expected_live += 1;
                    } else if counted {
                        expected_dead_drops += 1;
                    }
                }
                force_collect_young();
                assert_eq!(NURSERY_DROPS.with(Cell::get), expected_dead_drops);
                assert_eq!(deferred_boxes(), 0);
                Harness::assert_exact_bytes_allocated(expected_live * size_of::<GcBox<DropNode>>());
                // Survivors stay intact across a second minor GC and a full GC while rooted.
                force_collect_young();
                force_collect();
                for (idx, &node) in roots.0.borrow().iter().enumerate() {
                    // SAFETY: Rooted `DropNode` boxes remain live.
                    let val = unsafe { node.cast::<GcBox<DropNode>>().as_ref().value() };
                    assert_eq!(val.id, (idx * 10) as u64);
                }
            });

            // Unroot and collect all surviving old boxes.
            force_collect();
            let total_counted = (0..total).filter(|i| i % 3 == 0).count();
            assert_eq!(NURSERY_DROPS.with(Cell::get), total_counted);
            Harness::assert_empty_gc();
            BOA_GC.with(|gc| gc.borrow().arena.check_free_pages());
        });
    }

    #[test]
    fn nursery_leased_dead_box_keeps_page_adopted_until_lease_ends() {
        run_test(|| {
            without_stress();
            NURSERY_DROPS.with(|c| c.set(0));
            let layout = jit::extended_box_layout::<DropNode>(32).unwrap();
            let payload_off = trailing::payload_offset::<DropNode>();

            // Case 1: 100%-dead nursery page containing one box whose trailing lease outlives it.
            // SAFETY: Allocate box and reconstruct its `RawTrailingStorage` lease (which owns
            // `owner_word` written by `write_extended_prototype_header_canonical_unrooted`).
            let slot = unsafe {
                alloc_nursery(
                    &layout,
                    DropNode {
                        id: 77,
                        counted: true,
                        lease: None,
                    },
                    false,
                )
            };
            // SAFETY: `payload_off` points to the 32-byte trailing storage of `slot`.
            let payload = unsafe { slot.byte_add(payload_off) };
            unsafe { payload.cast::<[u64; 4]>().as_ptr().write([0xCAFE; 4]) };
            // SAFETY: `write_extended_prototype_header_canonical_unrooted` initialized the owner
            // word; reconstructing the lease transfers exclusive lease ownership to `lease`.
            let lease = unsafe { RawTrailingStorage::from_raw(payload) };

            // Allocate additional trivial dead neighbors on the same nursery page.
            for i in 0..20u64 {
                // SAFETY: Same layout; these boxes have no external lease.
                let _ = unsafe {
                    alloc_nursery(
                        &layout,
                        DropNode {
                            id: i,
                            counted: false,
                            lease: None,
                        },
                        true,
                    )
                };
            }

            force_collect_young();
            assert_eq!(NURSERY_DROPS.with(Cell::get), 1);
            assert_eq!(deferred_boxes(), 1);
            // SAFETY: `lease` keeps the trailing bytes alive and unoverwritten.
            assert_eq!(unsafe { *payload.cast::<[u64; 4]>().as_ptr() }, [0xCAFE; 4]);

            // Allocating more boxes must not overwrite the leased trailing storage.
            for i in 0..200u64 {
                // SAFETY: Valid nursery allocation.
                let _ = unsafe {
                    alloc_nursery(
                        &layout,
                        DropNode {
                            id: i,
                            counted: false,
                            lease: None,
                        },
                        true,
                    )
                };
            }
            assert_eq!(unsafe { *payload.cast::<[u64; 4]>().as_ptr() }, [0xCAFE; 4]);

            drop(lease);
            force_collect();
            release_free_memory();
            assert_eq!(deferred_boxes(), 0);
            Harness::assert_empty_gc();
        });
    }

    #[test]
    fn nursery_mixed_head_sizes_in_same_class_preserve_exact_bytes() {
        run_test(|| {
            without_stress();
            let head_small = size_of::<GcBox<TrivialNode>>();
            let head_wide = size_of::<GcBox<WideHeadNode>>();
            assert!(head_wide > head_small);
            let diff = head_wide - head_small;
            let layout_small = jit::extended_box_layout::<TrivialNode>(diff + 16).unwrap();
            let layout_wide = jit::extended_box_layout::<WideHeadNode>(16).unwrap();
            assert_eq!(layout_small.class(), layout_wide.class());

            let roots = RawRoots(RefCell::new(Vec::new()));
            with_roots(&roots, || {
                // Interleave both head sizes in the exact same size class.
                for i in 0..30u64 {
                    // SAFETY: Valid nursery allocations.
                    let s = unsafe { alloc_nursery(&layout_small, TrivialNode { _id: i }, true) };
                    let w = unsafe {
                        alloc_nursery(&layout_wide, WideHeadNode { _words: [i; 4] }, true)
                    };
                    if i % 5 == 0 {
                        roots.0.borrow_mut().push(s.cast());
                        roots.0.borrow_mut().push(w.cast());
                    }
                }
                Harness::assert_exact_bytes_allocated(30 * (head_small + head_wide));
                force_collect_young();
                Harness::assert_exact_bytes_allocated(6 * (head_small + head_wide));
            });

            force_collect();
            Harness::assert_empty_gc();
        });
    }

    #[test]
    fn nursery_fragmentation_reuses_sparse_partial_pages_without_unbounded_chunks() {
        run_test(|| {
            without_stress();
            let layout = jit::extended_box_layout::<TrivialNode>(16).unwrap();
            let roots = RawRoots(RefCell::new(Vec::new()));

            with_roots(&roots, || {
                // 30 rounds allocating ~2 pages per round and keeping only 1 survivor per round.
                // Once `free_pages == 0`, `DELEGATED` partial reuse must recycle sparse partial
                // pages instead of mapping unbounded new chunks.
                for round in 0..30u64 {
                    for i in 0..350u64 {
                        // SAFETY: Valid nursery allocation.
                        let slot = unsafe {
                            alloc_nursery(
                                &layout,
                                TrivialNode {
                                    _id: round * 1000 + i,
                                },
                                true,
                            )
                        };
                        if i == 0 {
                            roots.0.borrow_mut().push(slot.cast());
                        }
                    }
                    force_collect_young();
                }
                let chunks = BOA_GC.with(|gc| gc.borrow().arena.chunk_count());
                assert!(
                    chunks <= 4,
                    "sparse partial pages should be recycled instead of mapping {chunks} chunks"
                );
            });

            force_collect();
            Harness::assert_empty_gc();
            BOA_GC.with(|gc| gc.borrow().arena.check_free_pages());
        });
    }

    #[test]
    fn uncounted_bitmap_pages_retain_demote_recycle_and_evacuate_leases() {
        run_test(|| {
            without_stress();
            // `WideHeadNode` (32B payload -> 48B GcBox) + 8B owner + 24B trailing = 80B (class 10 >= BITMAP_MIN_CLASS).
            let layout = jit::extended_box_layout::<WideHeadNode>(24).unwrap();
            assert!(layout.class() >= crate::arena::BITMAP_MIN_CLASS);
            let head = size_of::<GcBox<WideHeadNode>>();
            let roots = RawRoots(RefCell::new(Vec::new()));

            // 1. Allocate > 1024 trivial bitmap-class boxes and keep a small surviving cohort
            //    (<= 25%) so `finish_collection` triggers `retained_young` demotion onto
            //    `dirty_uncounted_pages` while `uncounted_old` stays empty.
            with_roots(&roots, || {
                for i in 0..1200u64 {
                    // SAFETY: Valid nursery allocation.
                    let slot =
                        unsafe { alloc_nursery(&layout, WideHeadNode { _words: [i; 4] }, true) };
                    if i % 50 == 0 {
                        roots.0.borrow_mut().push(slot.cast());
                    }
                }
                force_collect_young();
                Harness::assert_exact_bytes_allocated(24 * head);
                BOA_GC.with(|gc| {
                    let gc = gc.borrow();
                    assert_eq!(gc.uncounted_old.len(), 0);
                    assert!(gc.arena.has_uncounted_pages());
                    assert!(gc.arena.has_dirty_uncounted_pages());
                });

                // Unroot half of the demoted young cohort and run another minor GC: the demoted
                // boxes must be reclaimed by minor sweep of `dirty_uncounted_pages`, not pinned!
                roots.0.borrow_mut().truncate(12);
                force_collect_young();
                Harness::assert_exact_bytes_allocated(12 * head);
            });

            // Drop remaining roots and run a full GC: all uncounted bitmap pages must retire cleanly.
            force_collect();
            Harness::assert_empty_gc();
            BOA_GC.with(|gc| {
                let gc = gc.borrow();
                assert!(!gc.arena.has_uncounted_pages());
                assert!(!gc.arena.has_dirty_uncounted_pages());
                gc.arena.check_free_pages();
            });

            // 2. Non-trivial bitmap-class uncounted page with a `DropStorage::Leased` box must
            //    evacuate its surviving neighbor to `uncounted_old` / `box_pages` without UAF or
            //    double-drop when the lease later ends.
            NURSERY_DROPS.with(|c| c.set(0));
            let drop_layout = jit::extended_box_layout::<DropNode>(32).unwrap();
            assert!(drop_layout.class() >= crate::arena::BITMAP_MIN_CLASS);
            let payload_off = trailing::payload_offset::<DropNode>();
            let mut lease: Option<RawTrailingStorage> = None;
            let roots2 = RawRoots(RefCell::new(Vec::new()));

            with_roots(&roots2, || {
                // SAFETY: Valid nursery allocations; `survivor` owns its own trailing lease so
                // dropping it releases the slot immediately, whereas `leased_box`'s lease is held
                // externally in `lease`.
                let survivor = unsafe {
                    alloc_nursery_with(
                        &drop_layout,
                        |slot| DropNode {
                            id: 1,
                            counted: true,
                            lease: Some(RawTrailingStorage::from_raw(slot.byte_add(payload_off))),
                        },
                        false,
                    )
                };
                let leased_box = unsafe {
                    alloc_nursery(
                        &drop_layout,
                        DropNode {
                            id: 2,
                            counted: true,
                            lease: None,
                        },
                        false,
                    )
                };
                roots2.0.borrow_mut().push(survivor.cast());
                // Promote both first onto an uncounted bitmap page, then take a lease on `leased_box`
                // and unroot it so the full GC evacuates the uncounted page!
                roots2.0.borrow_mut().push(leased_box.cast());
                force_collect();
                BOA_GC.with(|gc| {
                    let gc = gc.borrow();
                    assert!(gc.arena.has_uncounted_pages());
                    assert_eq!(gc.uncounted_old.len(), 0);
                });

                // SAFETY: `payload_off` points to the 32-byte trailing storage of `leased_box`.
                let payload = unsafe { leased_box.byte_add(payload_off) };
                unsafe { payload.cast::<[u64; 4]>().as_ptr().write([0xBEEF; 4]) };
                // SAFETY: `write_extended_prototype_header_canonical_unrooted` initialized the owner word.
                lease = Some(unsafe { RawTrailingStorage::from_raw(payload) });

                // Unroot `leased_box` while keeping `survivor` live.
                roots2.0.borrow_mut().pop();
                force_collect();
                assert_eq!(NURSERY_DROPS.with(Cell::get), 1);
                // SAFETY: `lease` keeps the trailing bytes alive and unoverwritten.
                assert_eq!(unsafe { *payload.cast::<[u64; 4]>().as_ptr() }, [0xBEEF; 4]);
                BOA_GC.with(|gc| {
                    let gc = gc.borrow();
                    assert_eq!(gc.arena.deferred_boxes(), 1);
                    assert_eq!(gc.uncounted_old.len(), 1);
                    assert!(!gc.arena.has_uncounted_pages());
                });
            });

            // Drop `survivor` and then release the lease; everything must drop cleanly once.
            force_collect();
            assert_eq!(NURSERY_DROPS.with(Cell::get), 2);
            drop(lease);
            force_collect();
            release_free_memory();
            Harness::assert_empty_gc();
            BOA_GC.with(|gc| {
                assert_eq!(gc.borrow().arena.deferred_boxes(), 0);
                gc.borrow().arena.check_free_pages();
            });
        });
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn bitmap_non_trivial_drop_bits_mixed_vtables_and_reset() {
        #[derive(Debug)]
        struct AltDropNode {
            _id: u64,
            _counted: bool,
            _lease: Option<RawTrailingStorage>,
        }

        impl Finalize for AltDropNode {}

        // SAFETY: `AltDropNode` holds no GC handles.
        unsafe impl Trace for AltDropNode {
            fn needs_finalize_resurrection_check() -> bool {
                false
            }
            unsafe fn trace(&self, _tracer: &mut Tracer) {}
            unsafe fn trace_non_roots(&self) {}
            fn run_finalizer(&self) {}
        }

        impl Drop for AltDropNode {
            fn drop(&mut self) {
                NURSERY_DROPS.with(|c| c.set(c.get() + 10));
            }
        }

        run_test(|| {
            without_stress();
            NURSERY_DROPS.with(|c| c.set(0));
            assert_eq!(
                size_of::<GcBox<DropNode>>(),
                size_of::<GcBox<AltDropNode>>()
            );
            let drop_layout = jit::extended_box_layout::<DropNode>(32).unwrap();
            let alt_layout = jit::extended_box_layout::<AltDropNode>(32).unwrap();
            assert_eq!(drop_layout.class(), alt_layout.class());
            assert!(drop_layout.class() >= crate::arena::BITMAP_MIN_CLASS);

            let drop_off = trailing::payload_offset::<DropNode>();
            let alt_off = trailing::payload_offset::<AltDropNode>();
            let roots = RawRoots(RefCell::new(Vec::new()));
            let mut trivial_survivors = Vec::new();
            let mut ntd_survivor_indices = Vec::new();
            let mut expected_dead_score = 0usize;
            let mut expected_live_score = 0usize;

            with_roots(&roots, || {
                // Mix trivial `DropNode`, non-trivial `DropNode`, and non-trivial `AltDropNode`
                // on the same bitmap-class nursery pages (same class and uniform head size).
                for i in 0..90u64 {
                    let kind = i % 3;
                    let keep = i < 18;
                    let slot = match kind {
                        0 => unsafe {
                            alloc_nursery(
                                &drop_layout,
                                DropNode {
                                    id: i,
                                    counted: false,
                                    lease: None,
                                },
                                true,
                            )
                        },
                        1 => {
                            if keep {
                                expected_live_score += 1;
                            } else {
                                expected_dead_score += 1;
                            }
                            unsafe {
                                alloc_nursery_with(
                                    &drop_layout,
                                    |s| DropNode {
                                        id: i,
                                        counted: true,
                                        lease: Some(RawTrailingStorage::from_raw(
                                            s.byte_add(drop_off),
                                        )),
                                    },
                                    false,
                                )
                            }
                        }
                        _ => {
                            if keep {
                                expected_live_score += 10;
                            } else {
                                expected_dead_score += 10;
                            }
                            unsafe {
                                alloc_nursery_with(
                                    &alt_layout,
                                    |s| AltDropNode {
                                        _id: i,
                                        _counted: true,
                                        _lease: Some(RawTrailingStorage::from_raw(
                                            s.byte_add(alt_off),
                                        )),
                                    },
                                    false,
                                )
                            }
                        }
                    };
                    if keep {
                        let idx = roots.0.borrow().len();
                        roots.0.borrow_mut().push(slot.cast());
                        if kind == 0 {
                            trivial_survivors.push(slot);
                        } else {
                            ntd_survivor_indices.push(idx);
                        }
                    }
                }

                // Minor GC must batch-drop both `DropNode` and `AltDropNode` dead boxes on the
                // shared bitmap page while skipping all dead trivial slots.
                force_collect_young();
                assert_eq!(NURSERY_DROPS.with(Cell::get), expected_dead_score);

                // Keep only trivial survivors rooted; full GC must drop all remaining non-trivial
                // survivors and reset `has_non_trivial_drop` to `false` on the uncounted pages.
                roots.0.borrow_mut().clear();
                for &slot in &trivial_survivors {
                    roots.0.borrow_mut().push(slot.cast());
                }
                force_collect();
                assert_eq!(
                    NURSERY_DROPS.with(Cell::get),
                    expected_dead_score + expected_live_score
                );
                BOA_GC.with(|gc| {
                    let gc = gc.borrow();
                    assert!(gc.arena.has_uncounted_pages());
                    for i in 0..gc.arena.uncounted_all_len() {
                        let page = gc.arena.uncounted_all_get(i);
                        // SAFETY: `page` is an active uncounted page owned by `gc.arena`.
                        let meta = unsafe { crate::arena::Arena::uncounted_page_meta(page) };
                        assert!(!meta.has_non_trivial_drop);
                        assert_eq!(meta.non_trivial_drop_bits, [0; 4]);
                    }
                });

                // Mutate one surviving trivial box to non-trivial and verify its drop runs once
                // when unrooted.
                let promoted = trivial_survivors[0];
                // SAFETY: `promoted` is a live `DropNode` box; mark it non-trivial and enable drop.
                unsafe {
                    let val = GcBox::value_mut_ptr(promoted.cast::<GcBox<DropNode>>().as_ptr());
                    (*val).counted = true;
                    (*val).lease = Some(RawTrailingStorage::from_raw(promoted.byte_add(drop_off)));
                    clear_trivial_drop_raw(promoted);
                }
            });

            force_collect();
            assert_eq!(
                NURSERY_DROPS.with(Cell::get),
                expected_dead_score + expected_live_score + 1
            );
            Harness::assert_empty_gc();
            BOA_GC.with(|gc| gc.borrow().arena.check_free_pages());
        });
    }

    #[test]
    fn trace_batch_pops_same_vtable_and_preserves_mixed_graph() {
        #[derive(Debug)]
        struct LeafTag(u64);

        impl Finalize for LeafTag {}

        // SAFETY: `LeafTag` holds no GC edges.
        unsafe impl Trace for LeafTag {
            unsafe fn trace(&self, _tracer: &mut Tracer) {}
            unsafe fn trace_non_roots(&self) {}
            fn run_finalizer(&self) {}
        }

        struct BatchTree {
            left: Option<crate::Gc<Self>>,
            right: Option<crate::Gc<Self>>,
            tag: crate::Gc<LeafTag>,
        }

        impl Finalize for BatchTree {}

        // SAFETY: Traces `left`, `right`, and `tag` in both `trace` and `trace_batch`.
        unsafe impl Trace for BatchTree {
            unsafe fn trace(&self, tracer: &mut Tracer) {
                unsafe {
                    Trace::trace(&self.left, tracer);
                    Trace::trace(&self.right, tracer);
                    Trace::trace(&self.tag, tracer);
                }
            }

            unsafe fn trace_batch(first: crate::GcErasedPointer, tracer: &mut Tracer)
            where
                Self: Sized + 'static,
            {
                let expected_vtable = unsafe { first.as_ref() }.vtable_ptr();
                let mut cur = first;
                let mut cursor = tracer.unchecked_cursor();
                loop {
                    let node = unsafe { cur.cast::<GcBox<Self>>().as_ref().value() };
                    if cursor.remaining_capacity() < 3 {
                        cursor.finish();
                        tracer.reserve(3);
                        cursor = tracer.unchecked_cursor();
                    }
                    unsafe {
                        if let Some(left) = &node.left {
                            cursor.enqueue_gc_unchecked(left);
                        }
                        if let Some(right) = &node.right {
                            cursor.enqueue_gc_unchecked(right);
                        }
                        cursor.enqueue_gc_unchecked(&node.tag);
                    }
                    let Some(next) = (unsafe { cursor.pop_same_vtable(expected_vtable) }) else {
                        break;
                    };
                    cur = next;
                }
                cursor.finish();
            }

            unsafe fn trace_non_roots(&self) {
                unsafe {
                    Trace::trace_non_roots(&self.left);
                    Trace::trace_non_roots(&self.right);
                    Trace::trace_non_roots(&self.tag);
                }
            }

            fn run_finalizer(&self) {
                Trace::run_finalizer(&self.left);
                Trace::run_finalizer(&self.right);
                Trace::run_finalizer(&self.tag);
            }
        }

        fn build(depth: u32, id: u64) -> crate::Gc<BatchTree> {
            let tag = crate::Gc::new(LeafTag(id));
            if depth == 0 {
                crate::Gc::new(BatchTree {
                    left: None,
                    right: None,
                    tag,
                })
            } else {
                crate::Gc::new(BatchTree {
                    left: Some(build(depth - 1, id * 2 + 1)),
                    right: Some(build(depth - 1, id * 2 + 2)),
                    tag,
                })
            }
        }

        fn sum(node: &crate::Gc<BatchTree>) -> u64 {
            node.tag.0 + node.left.as_ref().map_or(0, sum) + node.right.as_ref().map_or(0, sum)
        }

        run_test(|| {
            without_stress();
            let root = build(5, 1);
            let expected_sum = sum(&root);
            // Allocate unreachable garbage tree alongside the live tree.
            drop(build(4, 100));

            force_collect_young();
            assert_eq!(sum(&root), expected_sum);

            force_collect();
            assert_eq!(sum(&root), expected_sum);

            drop(root);
            force_collect();
            Harness::assert_empty_gc();
        });
    }
}
