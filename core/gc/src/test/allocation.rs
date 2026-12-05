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
    fn custom_finalizer_can_rescue_another_dead_box() {
        thread_local! {
            static RESCUED: RefCell<Option<[Gc<u8>; 2]>> = const { RefCell::new(None) };
        }

        #[derive(Trace)]
        struct Rescue(Gc<u8>);

        impl crate::Finalize for Rescue {
            fn finalize(&self) {
                RESCUED.with(|slot| *slot.borrow_mut() = Some([self.0.clone(), self.0.clone()]));
            }
        }

        run_test(|| {
            drop(Gc::new(Rescue(Gc::new(42_u8))));
            force_collect();

            let revived = RESCUED.with(|slot| slot.borrow_mut().take()).unwrap();
            Harness::assert_exact_bytes_allocated(size_of::<GcBox<u8>>());
            assert_eq!(*revived[0], 42);
            drop(revived);
            force_collect();
            Harness::assert_empty_gc();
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
