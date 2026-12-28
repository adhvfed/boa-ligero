mod miri {
    use std::cell::RefCell;

    use boa_macros::{Finalize, Trace};

    use super::super::{Harness, run_test};
    use crate::{Gc, GcBox, GcRefCell, WeakGc, force_collect};

    #[test]
    fn gc_basic_cell_allocation() {
        run_test(|| {
            // The test counts collections, so stress must not add any.
            super::super::without_stress();
            let gc_cell = Gc::new(GcRefCell::new(16_u16));

            force_collect();
            Harness::assert_collections(1);
            Harness::assert_bytes_allocated();
            assert_eq!(*gc_cell.borrow_mut(), 16);
        });
    }

    #[test]
    fn gc_basic_pointer_alloc() {
        run_test(|| {
            // The test counts collections, so stress must not add any.
            super::super::without_stress();
            let gc = Gc::new(16_u8);

            force_collect();
            Harness::assert_collections(1);
            Harness::assert_bytes_allocated();
            assert_eq!(*gc, 16);

            drop(gc);
            force_collect();
            Harness::assert_collections(2);
            Harness::assert_empty_gc();
        });
    }

    #[test]
    #[cfg_attr(miri, ignore = "allocates 100 MB")]
    fn long_lived_allocations_wait_for_a_full_collection() {
        run_test(|| {
            // The test counts collections, so stress must not add any.
            super::super::without_stress();
            force_collect();
            let nursery = crate::stats().threshold;
            let full = crate::INITIAL_MAJOR_THRESHOLD;
            let before = crate::stats().collections;
            let allocate = |bytes: usize| -> Vec<Gc<[u64; 16]>> {
                (0..bytes / size_of::<[u64; 16]>())
                    .map(|_| Gc::new([0; 16]))
                    .collect()
            };

            let kept = crate::with_long_lived_allocations(|| allocate(nursery + nursery / 4));
            assert_eq!(crate::stats().collections, before);

            // The program has a budget of its own after that.
            let more = allocate(nursery / 4);
            assert_eq!(crate::stats().collections, before);

            // A heap of the size for a full collection does get one.
            let rest = crate::with_long_lived_allocations(|| allocate(full));
            assert!(crate::stats().collections > before);
            drop((kept, more, rest));
        });
    }

    #[test]
    fn with_gc_deferred_blocks_auto_collect_and_restores_on_exit() {
        run_test(|| {
            super::super::without_stress();
            crate::BOA_GC.with(|gc| {
                gc.borrow_mut().config.threshold = 1;
            });
            let before = crate::stats().collections;
            crate::with_gc_deferred(|| {
                // Nested re-entrancy must keep defer counter balanced.
                crate::with_gc_deferred(|| {
                    let _a = Gc::new([1_u64; 16]);
                    let _b = Gc::new([2_u64; 16]);
                });
                let _c = Gc::new([3_u64; 16]);
                assert_eq!(crate::stats().collections, before);
            });
            // After exiting `with_gc_deferred`, automatic collections work again.
            let d = Gc::new([4_u64; 16]);
            assert!(crate::stats().collections > before);
            drop(d);
            force_collect();
            Harness::assert_empty_gc();
        });
    }

    #[test]
    fn prefetched_edges_survive_partial_batches_wraparound_and_duplicates() {
        struct Children(Vec<Gc<u32>>);

        impl crate::Finalize for Children {}

        // SAFETY: Trace every child once for each edge, using the same
        // non-root and finalizer traversal as the underlying vector.
        unsafe impl crate::Trace for Children {
            unsafe fn trace(&self, tracer: &mut crate::Tracer) {
                tracer.reserve(self.0.len());
                let mut cursor = tracer.unchecked_cursor();
                for child in &self.0 {
                    // SAFETY: Reserved one entry for every child above.
                    unsafe { cursor.enqueue_prefetched_unchecked(child) };
                }
                cursor.finish();
            }

            unsafe fn trace_non_roots(&self) {
                // SAFETY: Forwarding the collector's traversal to all fields.
                unsafe { crate::Trace::trace_non_roots(&self.0) };
            }

            fn run_finalizer(&self) {
                crate::Trace::run_finalizer(&self.0);
            }
        }

        run_test(|| {
            for count in [1, 15, 16, 17, 65] {
                let children: Vec<_> = (0..count).map(Gc::new).collect();
                let weak: Vec<_> = children.iter().map(WeakGc::new).collect();
                let parent = Gc::new(Children(children));
                force_collect();
                assert!(weak.iter().all(WeakGc::is_upgradable));

                let shared = Gc::new(Children(vec![parent.0[0].clone(); 65]));
                drop(parent);
                force_collect();
                assert!(weak[0].is_upgradable());
                assert!(weak[1..].iter().all(|child| !child.is_upgradable()));
                drop(shared);
                force_collect();
                assert!(!weak[0].is_upgradable());
            }
        });
    }

    #[test]
    fn minor_collection_keeps_young_values_referenced_by_old_objects() {
        use crate::{BOA_GC, Collector};

        run_test(|| {
            let holder = Gc::new(GcRefCell::new(None));
            force_collect();

            let young = Gc::new(42_u32);
            let weak = WeakGc::new(&young);
            *holder.borrow_mut() = Some(young);
            BOA_GC.with(|gc| Collector::collect(&mut gc.borrow_mut(), true, false));

            assert_eq!(holder.borrow().as_deref(), Some(&42));
            assert!(weak.is_upgradable());
            drop(holder.borrow_mut().take());
            force_collect();
            assert!(!weak.is_upgradable());
        });
    }

    #[test]
    fn minor_collection_traces_young_ephemeron_values_with_old_keys() {
        use crate::{BOA_GC, Collector, Ephemeron};

        run_test(|| {
            let key = Gc::new(1_u8);
            force_collect();
            let young = Gc::new(42_u32);
            let weak = WeakGc::new(&young);
            let ephemeron = Ephemeron::new(&key, young);

            BOA_GC.with(|gc| Collector::collect(&mut gc.borrow_mut(), true, false));
            assert_eq!(weak.upgrade().as_deref(), Some(&42));
            assert!(ephemeron.has_value());

            drop(key);
            force_collect();
            assert!(!weak.is_upgradable());
            assert!(!ephemeron.has_value());
        });
    }

    #[test]
    #[cfg(feature = "gc-stress")]
    fn stress_collections_alternate_generations() {
        use crate::{BOA_GC, stress::Stress};
        use std::num::NonZeroUsize;

        run_test(|| {
            BOA_GC.with(|gc| {
                gc.borrow_mut().stress = Some(Stress::new(NonZeroUsize::new(2).unwrap()));
            });

            let key = Gc::new(42);
            Harness::assert_collections(0);
            let weak = WeakGc::new(&key);
            Harness::assert_collections(1);

            drop(key);
            let _third = Gc::new(());
            assert!(weak.is_upgradable());
            Harness::assert_collections(1);
            let _fourth = Gc::new(());
            assert!(!weak.is_upgradable());
            Harness::assert_collections(2);
        });
    }

    #[test]
    fn finalizer_can_make_an_unmarked_object_a_root() {
        thread_local! {
            static REVIVED: RefCell<Option<Gc<u32>>> = const { RefCell::new(None) };
        }

        #[derive(Trace)]
        struct ReviveOnFinalize(WeakGc<u32>);

        impl crate::Finalize for ReviveOnFinalize {
            fn finalize(&self) {
                REVIVED.with(|revived| *revived.borrow_mut() = self.0.upgrade());
            }
        }

        run_test(|| {
            let value = Gc::new(42_u32);
            let trigger = Gc::new(ReviveOnFinalize(WeakGc::new(&value)));
            drop(value);
            drop(trigger);

            force_collect();
            let revived = REVIVED.with(|revived| revived.borrow_mut().take());
            assert_eq!(revived.as_deref(), Some(&42));

            drop(revived);
            force_collect();
            Harness::assert_empty_gc();
        });
    }

    #[test]
    // Takes too long to finish in miri
    #[cfg_attr(miri, ignore)]
    fn gc_recursion() {
        run_test(|| {
            #[derive(Debug, Finalize, Trace)]
            struct S {
                i: usize,
                next: Option<Gc<S>>,
            }

            const SIZE: usize = size_of::<GcBox<S>>();
            const COUNT: usize = 1_000_000;

            // This test checks stack usage on a deep chain. Collecting the entire growing
            // chain after each allocation would make setup quadratic under GC stress.
            super::super::without_stress();

            let mut root = Gc::new(S { i: 0, next: None });
            for i in 1..COUNT {
                root = Gc::new(S {
                    i,
                    next: Some(root),
                });
            }

            Harness::assert_bytes_allocated();
            Harness::assert_exact_bytes_allocated(SIZE * COUNT);

            drop(root);
            force_collect();
            Harness::assert_empty_gc();
        });
    }
}

/// A thread-local that the thread touches before its first allocation is destroyed after the
/// collector's own. Handles kept in it drop after the heap is gone.
#[test]
fn handles_that_outlive_the_heap_drop_without_touching_freed_memory() {
    use crate::{Ephemeron, Gc, GcRefCell, WeakGc};
    use std::cell::RefCell;

    type Kept = (
        Gc<GcRefCell<Vec<Gc<u64>>>>,
        WeakGc<u64>,
        Ephemeron<u64, u64>,
    );
    thread_local! {
        static KEPT: RefCell<Option<Kept>> = const { RefCell::new(None) };
    }

    std::thread::spawn(|| {
        KEPT.with(|kept| {
            let inner = Gc::new(7_u64);
            let list = Gc::new(GcRefCell::new(vec![inner.clone(); 100]));
            let weak = WeakGc::new(&inner);
            let ephemeron = Ephemeron::new(&inner, 8_u64);
            // Garbage next to the kept boxes, so pages hold dead and live boxes.
            for value in 0..10_000_u64 {
                drop(Gc::new(value));
            }
            *kept.borrow_mut() = Some((list, weak, ephemeron));
        });
    })
    .join()
    .expect("the thread exits without a panic");
}

/// Zero-RC garbage pointing into externally held handles is reclaimed during `Collector::dump`
/// without affecting `has_external_handles` or disturbing the surviving external handles.
#[test]
#[allow(clippy::too_many_lines, clippy::items_after_statements)]
fn dump_pre_drop_preserves_external_handles_targeted_by_zero_rc_garbage() {
    use crate::{Finalize, Gc, GcRefCell, Trace, Tracer, force_collect};
    use std::{
        cell::RefCell,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    #[derive(Finalize)]
    struct Holder {
        target: Gc<u64>,
        child: Option<Gc<GcRefCell<Option<Gc<u64>>>>>,
        _drops: DropCounter,
    }

    // SAFETY: Traces all GC fields; `Finalize` is empty so cannot resurrect.
    unsafe impl Trace for Holder {
        fn needs_finalize_resurrection_check() -> bool {
            false
        }
        unsafe fn trace(&self, tracer: &mut Tracer) {
            // SAFETY: Forwarding trace to owned `Gc` fields.
            unsafe {
                self.target.trace(tracer);
                self.child.trace(tracer);
            }
        }
        unsafe fn trace_non_roots(&self) {
            // SAFETY: Forwarding trace_non_roots to owned `Gc` fields.
            unsafe {
                self.target.trace_non_roots();
                self.child.trace_non_roots();
            }
        }
        fn run_finalizer(&self) {
            self.target.run_finalizer();
            self.child.run_finalizer();
        }
    }

    #[derive(Finalize)]
    struct LargeBoxed {
        _pad: [u64; 256],
        target: Gc<u64>,
        _drops: DropCounter,
    }

    // SAFETY: Traces all GC fields; `Finalize` is empty so cannot resurrect.
    unsafe impl Trace for LargeBoxed {
        fn needs_finalize_resurrection_check() -> bool {
            false
        }
        unsafe fn trace(&self, tracer: &mut Tracer) {
            // SAFETY: Forwarding trace to owned `Gc` field.
            unsafe { self.target.trace(tracer) };
        }
        unsafe fn trace_non_roots(&self) {
            // SAFETY: Forwarding trace_non_roots to owned `Gc` field.
            unsafe { self.target.trace_non_roots() };
        }
        fn run_finalizer(&self) {
            self.target.run_finalizer();
        }
    }

    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    thread_local! {
        static KEPT_EXT: RefCell<Option<Gc<u64>>> = const { RefCell::new(None) };
    }

    let dropped = Arc::new(AtomicUsize::new(0));
    let dropped_bg = dropped.clone();

    std::thread::spawn(move || {
        KEPT_EXT.with(|kept| {
            let ext = Gc::new(99_u64);
            // Promote `ext` and one dead-later container into the old generation.
            let old_holder = Gc::new(Holder {
                target: ext.clone(),
                child: None,
                _drops: DropCounter(dropped_bg.clone()),
            });
            force_collect();
            drop(old_holder);

            #[derive(Finalize)]
            struct Parent(GcRefCell<Option<Gc<Holder>>>);

            // SAFETY: Traces inner `GcRefCell`; `Finalize` is empty so cannot resurrect.
            unsafe impl Trace for Parent {
                fn needs_finalize_resurrection_check() -> bool {
                    false
                }
                unsafe fn trace(&self, tracer: &mut Tracer) {
                    // SAFETY: Forwarding trace to owned `GcRefCell`.
                    unsafe { self.0.trace(tracer) };
                }
                unsafe fn trace_non_roots(&self) {
                    // SAFETY: Forwarding trace_non_roots to owned `GcRefCell`.
                    unsafe { self.0.trace_non_roots() };
                }
                fn run_finalizer(&self) {
                    self.0.run_finalizer();
                }
            }

            // Parent allocated BEFORE child (triggers kept-tail tip-pop during backward pre-drop).
            let parent = Gc::new(Parent(GcRefCell::new(None)));
            let child = Gc::new(Holder {
                target: ext.clone(),
                child: Some(Gc::new(GcRefCell::new(Some(ext.clone())))),
                _drops: DropCounter(dropped_bg.clone()),
            });
            *parent.0.borrow_mut() = Some(child);
            drop(parent);

            // Heap-boxed allocation (> arena max box size) referencing `ext`.
            let large = Gc::new(LargeBoxed {
                _pad: [0; 256],
                target: ext.clone(),
                _drops: DropCounter(dropped_bg.clone()),
            });
            drop(large);

            *kept.borrow_mut() = Some(ext);
        });
    })
    .join()
    .expect("thread exit with external handle and zero-RC garbage should not panic");

    // All three dead zero-RC containers (old holder, young cascaded child, large boxed) dropped.
    assert_eq!(dropped.load(Ordering::Relaxed), 3);
}

#[test]
fn pre_sweep_tip_pop_and_young_before_old_cascade() {
    use super::Harness;
    use crate::{Finalize, Gc, GcRefCell, Trace, Tracer, force_collect, test::run_test};

    #[derive(Finalize)]
    struct Node {
        child: GcRefCell<Option<Gc<Node>>>,
    }

    // SAFETY: Traces the single `GcRefCell` field; `Finalize` is empty so cannot resurrect.
    unsafe impl Trace for Node {
        fn needs_finalize_resurrection_check() -> bool {
            false
        }
        unsafe fn trace(&self, tracer: &mut Tracer) {
            // SAFETY: Forwarding trace to owned `GcRefCell`.
            unsafe { self.child.trace(tracer) };
        }
        unsafe fn trace_non_roots(&self) {
            // SAFETY: Forwarding trace_non_roots to owned `GcRefCell`.
            unsafe { self.child.trace_non_roots() };
        }
        fn run_finalizer(&self) {
            self.child.run_finalizer();
        }
    }

    run_test(|| {
        super::without_stress();

        // Keep a small cycle alive during the first collection so `unmarked_old` is non-empty
        // and the backward pre-sweep tip-pop path is exercised alongside a surviving unmarked set.
        let cycle_a = Gc::new(Node {
            child: GcRefCell::new(None),
        });
        let cycle_b = Gc::new(Node {
            child: GcRefCell::new(Some(cycle_a.clone())),
        });
        *cycle_a.child.borrow_mut() = Some(cycle_b.clone());

        // Old child referenced only by a young parent allocated after promotion.
        let old_child = Gc::new(Node {
            child: GcRefCell::new(None),
        });
        force_collect();

        let young_parent = Gc::new(Node {
            child: GcRefCell::new(Some(old_child.clone())),
        });
        drop(old_child);
        drop(young_parent);

        // Parent allocated BEFORE child (exact splay `{array, string}` + `[0..9]` order).
        for _ in 0..64 {
            let parent = Gc::new(Node {
                child: GcRefCell::new(None),
            });
            let child = Gc::new(Node {
                child: GcRefCell::new(None),
            });
            *parent.child.borrow_mut() = Some(child);
            drop(parent);
        }

        force_collect();

        drop(cycle_a);
        drop(cycle_b);
        force_collect();
        Harness::assert_empty_gc();
    });
}

#[test]
fn weak_map_registration_does_not_keep_the_thread_heap_alive() {
    use crate::{Finalize, Gc, Trace, WeakMap, force_collect};
    use std::sync::Arc;

    #[derive(Trace, Finalize)]
    struct Value(#[unsafe_ignore_trace] Arc<()>);

    for promote in [false, true] {
        let witness = Arc::new(());
        let value = Arc::clone(&witness);
        std::thread::spawn(move || {
            let key = Gc::new(1_u32);
            let mut map = WeakMap::new();
            map.insert(&key, Value(value));
            if promote {
                force_collect();
            }
            let entry = map.get(&key).expect("live weak key");
            assert_eq!(Arc::strong_count(&entry.value().unwrap().0), 2);
        })
        .join()
        .unwrap();
        assert_eq!(Arc::strong_count(&witness), 1, "promote = {promote}");
    }
}

#[test]
fn final_references_survive_a_full_cascade_queue_until_consumed() {
    use super::{Harness, run_test, without_stress};
    use crate::{CascadeSink, Gc, GcBox, force_collect};

    run_test(|| {
        // Keep the entire fan-out young until the parent's single finalizer
        // fills the initial queue. Extra edges must still be released once.
        without_stress();
        let survivor = Gc::new(17_usize);
        let mut edges = vec![survivor.clone()];
        for i in 0..=CascadeSink::MIN_CAPACITY {
            let child = Gc::new(i);
            edges.push(child.clone());
            edges.push(child);
        }
        edges.push(survivor.clone());
        drop(Gc::new(edges));
        force_collect();
        assert_eq!(*survivor, 17);
        Harness::assert_exact_bytes_allocated(size_of::<GcBox<usize>>());
        drop(survivor);
        force_collect();
        Harness::assert_empty_gc();
    });
}

#[test]
fn new_init_runs_collection_before_init_even_when_boxed() {
    use super::{Harness, run_test, without_stress};
    use crate::{Gc, arena::Arena, force_collect, stats};

    #[derive(crate::Trace, crate::Finalize)]
    struct LargeBoxed {
        #[unsafe_ignore_trace]
        payload: [u64; 128],
    }

    assert!(!Arena::fits::<LargeBoxed>());

    run_test(|| {
        without_stress();
        let seed = Gc::new(1_u64);
        for non_resurrecting in [true, false] {
            crate::BOA_GC.with(|gc| {
                gc.borrow_mut().config.threshold = 1;
            });
            let before = stats().collections;
            let mut during_init = 0;
            // SAFETY: `init` fully initializes `*dst` without panicking or collecting.
            let large = unsafe {
                Gc::<LargeBoxed>::new_init(non_resurrecting, |dst| {
                    during_init = stats().collections;
                    dst.write(LargeBoxed { payload: [42; 128] });
                })
            };
            assert!(
                during_init > before,
                "expected collection before init (non_resurrecting={non_resurrecting})"
            );
            assert_eq!(
                stats().collections,
                during_init,
                "new_init must not collect after init (non_resurrecting={non_resurrecting})"
            );
            assert_eq!(large.payload[0], 42);
            drop(large);
        }

        // Verify `new_init_canonical` on the non-arena boxed fallback as well.
        crate::BOA_GC.with(|gc| {
            gc.borrow_mut().config.threshold = 1;
        });
        let before = stats().collections;
        let mut during_init = 0;
        // SAFETY: `LargeBoxed` is non-resurrecting and matches itself canonically.
        let large = unsafe {
            Gc::<LargeBoxed>::new_init_canonical::<LargeBoxed>(|dst| {
                during_init = stats().collections;
                dst.write(LargeBoxed { payload: [7; 128] });
            })
        };
        assert!(
            during_init > before,
            "expected collection before canonical init"
        );
        assert_eq!(
            stats().collections,
            during_init,
            "new_init_canonical must not collect after init"
        );
        assert_eq!(large.payload[0], 7);
        drop(large);
        drop(seed);
        force_collect();
        Harness::assert_empty_gc();
    });
}
