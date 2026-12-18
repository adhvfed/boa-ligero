//! Ephemerons and weak maps across collections of the young generation and full collections.
//!
//! A collection of the young generation skips the old ephemerons that are not remembered.
//! These tests check the rules in `Ephemerons` in `lib.rs` that make that sound.

use std::{cell::Cell, rc::Rc};

use super::{run_test, without_stress};
use crate::{
    Ephemeron, Finalize, Gc, GcRefCell, Trace, WeakGc, WeakMap, force_collect, force_collect_young,
};

#[test]
fn nursery_budget_responds_to_survival_and_respects_the_major_limit() {
    use crate::{GcConfig, NURSERY_CAPACITY, SMALL_NURSERY_STEP};

    let mut config = GcConfig::default();
    for (allocated, survived, expected) in [
        (1023, 0, NURSERY_CAPACITY),
        (1024, 128, SMALL_NURSERY_STEP),
        (1024, 129, SMALL_NURSERY_STEP * 4),
        (1024, 512, SMALL_NURSERY_STEP * 4),
        (1024, 513, NURSERY_CAPACITY),
        (1024, 767, NURSERY_CAPACITY),
        (1024, 768, config.major_threshold),
        (1025, 768, NURSERY_CAPACITY),
        (1025, 769, config.major_threshold),
        (usize::MAX, usize::MAX / 2, SMALL_NURSERY_STEP * 4),
        (1024, 0, SMALL_NURSERY_STEP),
        (1024, 1024, NURSERY_CAPACITY),
    ] {
        config.adjust_nursery(allocated, survived);
        assert_eq!(config.nursery_step, expected);
    }
}

#[test]
fn a_burst_of_temporary_objects_shortens_the_next_allocation_interval() {
    use crate::{BOA_GC, NURSERY_CAPACITY, SMALL_NURSERY_STEP};

    run_test(|| {
        without_stress();
        let live = Gc::new(42_u32);
        for i in 0..2048 {
            drop(Gc::new(i));
        }
        force_collect_young();
        BOA_GC.with(|heap| {
            let gc = heap.borrow();
            assert_eq!(
                gc.config.threshold,
                gc.runtime.bytes_allocated + SMALL_NURSERY_STEP
            );
        });

        // A subsequent long-lived cohort must restore the larger interval.
        let retained: Vec<_> = (0..2048).map(Gc::new).collect();
        force_collect_young();
        BOA_GC.with(|heap| {
            let gc = heap.borrow();
            assert_eq!(
                gc.config.threshold,
                gc.runtime.bytes_allocated + NURSERY_CAPACITY
            );
        });
        assert_eq!(*live, 42);
        assert_eq!(*retained[2047], 2047);
        drop((live, retained));
        force_collect();
        super::Harness::assert_empty_gc();
    });
}

#[test]
fn a_partly_live_nursery_gives_temporary_roots_time_to_expire() {
    use crate::{BOA_GC, SMALL_NURSERY_STEP};

    run_test(|| {
        without_stress();
        let retained: Vec<_> = (0..512).map(Gc::new).collect();
        for i in 0..1536 {
            drop(Gc::new(i));
        }
        force_collect_young();
        BOA_GC.with(|heap| {
            let gc = heap.borrow();
            assert_eq!(
                gc.config.threshold,
                gc.runtime.bytes_allocated + SMALL_NURSERY_STEP * 4
            );
        });
        assert_eq!(*retained[511], 511);
        assert!(!is_old(&retained[0]));

        drop(retained);
        for i in 0..1536 {
            drop(Gc::new(i));
        }
        force_collect_young();
        super::Harness::assert_empty_gc();
        BOA_GC.with(|heap| assert_eq!(heap.borrow().config.threshold, SMALL_NURSERY_STEP));
    });
}

/// A value that records when it is dropped, so a test can see a box freed too early.
#[derive(Trace, Finalize)]
struct Probe {
    #[unsafe_ignore_trace]
    _dropped: DropFlag,
    name: &'static str,
}

struct DropFlag(Rc<Cell<bool>>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.set(true);
    }
}

fn probe(name: &'static str) -> (Gc<Probe>, Rc<Cell<bool>>) {
    let dropped = Rc::new(Cell::new(false));
    (
        Gc::new(Probe {
            _dropped: DropFlag(dropped.clone()),
            name,
        }),
        dropped,
    )
}

fn is_old<T: Trace + ?Sized>(gc: &Gc<T>) -> bool {
    // SAFETY: The handle keeps the box allocated.
    unsafe { gc.inner_ptr().as_ref() }.is_marked_any()
}

fn entries<K: Trace + ?Sized, V: Trace>(map: &WeakMap<K, V>) -> usize {
    map.inner.borrow().len()
}

fn value_name<K: Trace + ?Sized>(map: &WeakMap<K, Gc<Probe>>, key: &Gc<K>) -> Option<&'static str> {
    map.get(key)
        .and_then(|eph| eph.value().map(|value| value.name))
}

#[test]
fn a_key_retained_in_the_nursery_is_promoted_with_its_new_weak_handle() {
    run_test(|| {
        without_stress();
        let old_key = Gc::new(0_u32);
        let old_weak = WeakGc::new(&old_key);
        force_collect_young();
        assert!(is_old(&old_key));

        let key = Gc::new(1_u32);
        for _ in 0..1024 {
            drop(Gc::new(0_u64));
        }
        force_collect_young();
        assert!(!is_old(&key));
        assert!(old_weak.upgrade().is_some());

        let weak = WeakGc::new(&key);
        for _ in 0..1024 {
            drop(Gc::new(0_u64));
        }
        force_collect_young();
        assert!(is_old(&key));
        drop(key);
        force_collect_young();
        assert!(weak.upgrade().is_some());
        force_collect();
        assert!(weak.upgrade().is_none());
    });
}

#[test]
fn young_value_of_an_old_key_survives_a_young_collection() {
    run_test(|| {
        without_stress();
        let key = Gc::new(1_u32);
        let mut map = WeakMap::new();
        force_collect_young();
        assert!(is_old(&key));

        let (value, dropped) = probe("young");
        map.insert(&key, value);
        force_collect_young();
        assert!(!dropped.get());
        assert_eq!(value_name(&map, &key), Some("young"));

        force_collect();
        assert_eq!(value_name(&map, &key), Some("young"));
        drop(key);
        force_collect();
        assert!(dropped.get());
        assert_eq!(entries(&map), 0);
    });
}

#[test]
fn young_value_written_into_an_old_value_survives_a_young_collection() {
    // I7: an old ephemeron that a young collection skips has its value counted as a reference
    // from outside the heap, so a young object written into it later stays alive.
    run_test(|| {
        without_stress();
        let key = Gc::new(1_u32);
        let mut map: WeakMap<u32, GcRefCell<Option<Gc<Probe>>>> = WeakMap::new();
        map.insert(&key, GcRefCell::new(None));
        force_collect_young();

        let (value, dropped) = probe("written later");
        {
            let eph = map.get(&key).expect("the key is live");
            let cell = eph.value().expect("the key is live");
            *cell.borrow_mut() = Some(value);
        }
        force_collect_young();
        force_collect_young();
        assert!(!dropped.get());
        let eph = map.get(&key).expect("the key is live");
        let cell = eph.value().expect("the key is live");
        assert_eq!(
            cell.borrow().as_ref().map(|value| value.name),
            Some("written later")
        );
    });
}

#[test]
fn young_key_in_an_old_map_dies_in_a_young_collection() {
    run_test(|| {
        without_stress();
        let (old_value, old_dropped) = probe("old");
        let mut map = WeakMap::new();
        force_collect_young();

        let key = Gc::new(2_u32);
        map.insert(&key, old_value.clone());
        assert_eq!(entries(&map), 1);
        drop(key);
        force_collect_young();
        assert_eq!(entries(&map), 0);
        assert!(!old_dropped.get());
        assert_eq!(old_value.name, "old");
    });
}

#[test]
fn old_key_and_old_entry_survive_young_collections_without_roots_in_between() {
    run_test(|| {
        without_stress();
        let key = Gc::new(3_u32);
        let mut map = WeakMap::new();
        let (value, dropped) = probe("kept");
        map.insert(&key, value);
        force_collect_young();
        for _ in 0..3 {
            for _ in 0..100 {
                drop(Gc::new(0_u64));
            }
            force_collect_young();
        }
        assert!(!dropped.get());
        assert_eq!(value_name(&map, &key), Some("kept"));
        drop(key);
        // An old key outlives collections of the young generation.
        force_collect_young();
        assert!(!dropped.get());
        force_collect();
        assert!(dropped.get());
        assert_eq!(entries(&map), 0);
    });
}

#[derive(Trace, Finalize)]
struct Cyclic {
    me: WeakGc<Cyclic>,
}

#[test]
fn cyclic_weak_that_turned_old_before_its_key_existed_is_remembered() {
    // I2: the weak pointer of `Gc::new_cyclic` becomes old during the closure, and then gets a
    // young key. Without the remembered list, a young collection would skip it, free the key
    // and leave the weak pointer upgradable to freed memory.
    run_test(|| {
        without_stress();
        let mut outside = None;
        let gc = Gc::new_cyclic(|weak| {
            force_collect_young();
            outside = Some(weak.clone());
            Cyclic { me: weak.clone() }
        });
        let outside = outside.expect("the closure ran");
        force_collect_young();
        assert!(Gc::ptr_eq(&outside.upgrade().expect("live"), &gc));
        assert!(Gc::ptr_eq(&gc.me.upgrade().expect("live"), &gc));

        let gc = Gc::new_cyclic(|weak| {
            force_collect_young();
            Cyclic { me: weak.clone() }
        });
        let weak = gc.me.clone();
        drop(gc);
        force_collect_young();
        assert!(weak.upgrade().is_none());
    });
}

#[test]
fn remembered_ephemeron_is_visited_once() {
    // I4: a key set twice on an old ephemeron must not count the edge from its value twice.
    // Counted twice, the value below would look unreachable although `value` holds it.
    run_test(|| {
        without_stress();
        let first_key = Gc::new(0_u32);
        let (first_value, _) = probe("first");
        let eph = Ephemeron::new(&first_key, first_value);
        force_collect_young();

        let key = Gc::new(1_u32);
        let (value, dropped) = probe("second");
        // SAFETY: No reference to the ephemeron's data is live.
        unsafe {
            eph.inner().set(&key, value.clone());
            eph.inner().set(&key, value.clone());
        }
        drop(key);
        force_collect_young();
        assert!(!dropped.get());
        assert_eq!(value.name, "second");
        assert!(eph.value().is_none());
    });
}

#[test]
fn chain_of_entries_lives_as_long_as_its_first_key() {
    // The value of one entry is the key of the next one, in one map and across two maps.
    for full in [false, true] {
        run_test(move || {
            without_stress();
            let collect = if full {
                force_collect
            } else {
                force_collect_young
            };
            let mut map: WeakMap<u32, Gc<u32>> = WeakMap::new();
            let mut other: WeakMap<u32, Gc<Probe>> = WeakMap::new();
            let a = Gc::new(1_u32);
            let b = Gc::new(2_u32);
            let c = Gc::new(3_u32);
            map.insert(&a, b.clone());
            map.insert(&b, c.clone());
            let (end, dropped) = probe("end");
            other.insert(&c, end);
            drop(b);
            drop(c);
            collect();
            collect();
            assert!(!dropped.get());
            let b = map
                .get(&a)
                .and_then(|eph| eph.value().map(|v| v.clone()))
                .expect("a");
            let c = map
                .get(&b)
                .and_then(|eph| eph.value().map(|v| v.clone()))
                .expect("b");
            assert_eq!(value_name(&other, &c), Some("end"));
            drop((b, c));

            drop(a);
            force_collect();
            assert!(dropped.get());
            assert_eq!(entries(&map), 0);
            assert_eq!(entries(&other), 0);
        });
    }
}

#[test]
fn cycle_between_keys_and_values_dies_together() {
    for age_first in [false, true] {
        run_test(move || {
            without_stress();
            let mut map: WeakMap<Probe, Gc<Probe>> = WeakMap::new();
            let (a, a_dropped) = probe("a");
            let (b, b_dropped) = probe("b");
            map.insert(&a, b.clone());
            map.insert(&b, a.clone());
            if age_first {
                force_collect_young();
            }
            drop((a, b));
            force_collect_young();
            force_collect();
            assert!(a_dropped.get());
            assert!(b_dropped.get());
            assert_eq!(entries(&map), 0);
        });
    }
}

#[test]
fn key_reachable_only_through_another_maps_value() {
    run_test(|| {
        without_stress();
        let mut first: WeakMap<u32, Gc<u32>> = WeakMap::new();
        let mut second: WeakMap<u32, Gc<Probe>> = WeakMap::new();
        let root = Gc::new(0_u32);
        let middle = Gc::new(1_u32);
        first.insert(&root, middle.clone());
        force_collect_young();
        let (value, dropped) = probe("through first");
        second.insert(&middle, value);
        drop(middle);
        force_collect_young();
        force_collect();
        assert!(!dropped.get());
        let middle = first
            .get(&root)
            .and_then(|eph| eph.value().map(|v| v.clone()))
            .expect("root is live");
        assert_eq!(value_name(&second, &middle), Some("through first"));
        drop(middle);
        drop(root);
        force_collect();
        assert!(dropped.get());
        assert_eq!(entries(&second), 0);
    });
}

#[test]
fn entries_added_overwritten_and_deleted_between_collections() {
    run_test(|| {
        without_stress();
        let mut map: WeakMap<u32, Gc<Probe>> = WeakMap::new();
        let key = Gc::new(7_u32);
        let (first, first_dropped) = probe("first");
        map.insert(&key, first);
        force_collect_young();
        let (second, second_dropped) = probe("second");
        map.insert(&key, second);
        force_collect_young();
        assert_eq!(value_name(&map, &key), Some("second"));
        // The replaced ephemeron is old, so only a full collection frees it and its value.
        assert!(!first_dropped.get());
        force_collect();
        assert!(first_dropped.get());
        assert!(map.remove(&key));
        force_collect();
        assert!(second_dropped.get());
        assert_eq!(entries(&map), 0);

        // A young entry that is removed again dies in a young collection.
        let (third, third_dropped) = probe("third");
        map.insert(&key, third);
        assert!(map.remove(&key));
        let (fourth, _) = probe("fourth");
        map.insert(&key, fourth);
        force_collect_young();
        assert!(third_dropped.get());
        assert_eq!(value_name(&map, &key), Some("fourth"));
        force_collect();
        assert_eq!(value_name(&map, &key), Some("fourth"));
    });
}

#[test]
fn only_entries_with_dead_keys_are_removed() {
    run_test(|| {
        without_stress();
        let mut map: WeakMap<u32, ()> = WeakMap::new();
        let old: Vec<_> = (0..50).map(Gc::new).collect();
        for key in &old {
            map.insert(key, ());
        }
        force_collect_young();
        let young: Vec<_> = (50..100).map(Gc::new).collect();
        for key in &young {
            map.insert(key, ());
        }
        let mut young: Vec<_> = young.into_iter().enumerate().collect();
        young.retain(|(i, _)| i % 5 != 0);
        force_collect_young();
        assert_eq!(entries(&map), 90);

        let mut old: Vec<_> = old.into_iter().enumerate().collect();
        old.retain(|(i, _)| i % 7 != 0);
        force_collect_young();
        assert_eq!(entries(&map), 90);
        force_collect();
        assert_eq!(entries(&map), 82);
        for (_, key) in old.iter().chain(&young) {
            assert!(map.contains_key(key));
        }
    });
}

#[test]
fn borrowed_map_is_cleared_at_the_next_collection() {
    run_test(|| {
        without_stress();
        let mut map: WeakMap<u32, ()> = WeakMap::new();
        let kept = Gc::new(0_u32);
        let key = Gc::new(1_u32);
        map.insert(&kept, ());
        map.insert(&key, ());
        drop(key);
        {
            let _borrow = map.inner.borrow_mut();
            force_collect_young();
        }
        assert_eq!(entries(&map), 2);
        // Inserting may resize the table, which hashes the cleared entry differently.
        let more: Vec<_> = (2..40).map(Gc::new).collect();
        for key in &more {
            map.insert(key, ());
        }
        force_collect_young();
        assert_eq!(entries(&map), 1 + more.len());
        assert!(map.contains_key(&kept));
    });
}

#[test]
fn entry_removed_from_its_map_before_its_key_dies() {
    // A cleared ephemeron that its map no longer holds is not found there, and nothing breaks.
    run_test(|| {
        without_stress();
        let mut map: WeakMap<u32, ()> = WeakMap::new();
        let key = Gc::new(1_u32);
        map.insert(&key, ());
        let eph = map.get(&key).map(|eph| eph.clone()).expect("inserted");
        force_collect_young();
        assert!(map.remove(&key));
        drop(key);
        force_collect();
        assert!(eph.value().is_none());
        assert_eq!(entries(&map), 0);
        drop(map);
        force_collect();
        assert!(!eph.has_value());
    });
}

#[test]
fn weak_pointers_across_generations() {
    run_test(|| {
        without_stress();
        let old_target = Gc::new(1_u32);
        let old_weak = WeakGc::new(&old_target);
        force_collect_young();
        let young_weak_to_old = WeakGc::new(&old_target);
        let young_target = Gc::new(2_u32);
        let old_weak_to_young_is_impossible = WeakGc::new(&young_target);
        drop(young_target);
        force_collect_young();
        assert!(old_weak_to_young_is_impossible.upgrade().is_none());
        assert_eq!(*old_weak.upgrade().expect("live"), 1);
        assert_eq!(*young_weak_to_old.upgrade().expect("live"), 1);
        drop(old_target);
        force_collect_young();
        assert!(old_weak.upgrade().is_some());
        force_collect();
        assert!(old_weak.upgrade().is_none());
        assert!(young_weak_to_old.upgrade().is_none());
    });
}

/// A small random number generator, so the test needs no dependency.
struct Random(u64);

impl Random {
    fn next(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        usize::try_from(self.0 % u64::try_from(bound).expect("fits")).expect("below bound")
    }
}

#[test]
fn random_operations_match_a_model() {
    // Keys are numbered. Each map entry's value may hold another key. The model computes which
    // keys are reachable: held keys, and the values of entries whose keys are reachable.
    // After any collection every reachable entry must be in its map with its value. After a
    // full collection every map holds exactly its reachable entries.
    const KEYS: usize = 24;
    const MAPS: usize = 3;
    for seed in 1..=6_u64 {
        run_test(move || {
            let mut random = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let keys: Vec<Gc<usize>> = (0..KEYS).map(Gc::new).collect();
            let mut held: Vec<Option<Gc<usize>>> = keys.into_iter().map(Some).collect();
            let mut weak: Vec<WeakGc<usize>> = Vec::new();
            for key in held.iter().flatten() {
                weak.push(WeakGc::new(key));
            }
            let mut maps: Vec<WeakMap<usize, Option<Gc<usize>>>> =
                (0..MAPS).map(|_| WeakMap::new()).collect();
            let mut model: Vec<std::collections::HashMap<usize, Option<usize>>> =
                vec![std::collections::HashMap::new(); MAPS];
            let mut dead = [false; KEYS];

            for _ in 0..400 {
                let k = random.next(KEYS);
                let m = random.next(MAPS);
                match random.next(10) {
                    0..=3 => {
                        if let Some(key) = weak[k].upgrade() {
                            let target = random.next(KEYS + 4);
                            let value = weak.get(target).and_then(WeakGc::upgrade);
                            model[m].insert(k, value.as_ref().map(|v| **v));
                            maps[m].insert(&key, value);
                        }
                    }
                    4 => {
                        if let Some(key) = weak[k].upgrade() {
                            maps[m].remove(&key);
                            model[m].remove(&k);
                        }
                    }
                    5 | 6 => held[k] = None,
                    7 => force_collect(),
                    _ => force_collect_young(),
                }

                let mut reachable = [false; KEYS];
                for (i, key) in held.iter().enumerate() {
                    reachable[i] = key.is_some();
                }
                loop {
                    let mut changed = false;
                    for map in &model {
                        for (&key, &value) in map {
                            if reachable[key]
                                && let Some(value) = value
                                && !reachable[value]
                            {
                                reachable[value] = true;
                                changed = true;
                            }
                        }
                    }
                    if !changed {
                        break;
                    }
                }
                for (i, live) in reachable.iter().enumerate() {
                    if *live {
                        assert!(!dead[i], "seed {seed}: key {i} came back");
                        assert!(
                            weak[i].upgrade().is_some(),
                            "seed {seed}: key {i} was freed"
                        );
                    } else if weak[i].upgrade().is_none() {
                        dead[i] = true;
                    }
                }
                for (m, map) in model.iter().enumerate() {
                    for (&key, &value) in map {
                        if !reachable[key] {
                            continue;
                        }
                        let key = weak[key].upgrade().expect("reachable");
                        let eph = maps[m].get(&key).expect("a reachable entry is in its map");
                        let stored = eph.value().expect("its key is live");
                        assert_eq!(stored.as_ref().map(|v| **v), value, "seed {seed}");
                    }
                }
                if random.next(4) == 0 {
                    force_collect();
                    for (m, map) in model.iter_mut().enumerate() {
                        map.retain(|key, _| reachable[*key]);
                        assert_eq!(entries(&maps[m]), map.len(), "seed {seed}");
                    }
                    for (i, live) in reachable.iter().enumerate() {
                        if !live {
                            assert!(weak[i].upgrade().is_none(), "seed {seed}: key {i} leaked");
                            dead[i] = true;
                        }
                    }
                }
                for map in &mut model {
                    map.retain(|key, _| !dead[*key]);
                }
            }
        });
    }
}

#[derive(Trace, Finalize)]
struct TreeNode {
    left: Option<Gc<TreeNode>>,
    right: Option<Gc<TreeNode>>,
    #[unsafe_ignore_trace]
    _dropped: DropFlag,
}

fn make_payload_tree(depth: usize, flags: &mut Vec<Rc<Cell<bool>>>) -> Gc<TreeNode> {
    let flag = Rc::new(Cell::new(false));
    flags.push(flag.clone());
    if depth == 0 {
        Gc::new(TreeNode {
            left: None,
            right: None,
            _dropped: DropFlag(flag),
        })
    } else {
        // Parent allocated after children (bottom-up) vs wrapper around tree.
        let left = make_payload_tree(depth - 1, flags);
        let right = make_payload_tree(depth - 1, flags);
        Gc::new(TreeNode {
            left: Some(left),
            right: Some(right),
            _dropped: DropFlag(flag),
        })
    }
}

fn make_top_down_tree(depth: usize, flags: &mut Vec<Rc<Cell<bool>>>) -> Gc<GcRefCell<TreeNode>> {
    let flag = Rc::new(Cell::new(false));
    flags.push(flag.clone());
    let node = Gc::new(GcRefCell::new(TreeNode {
        left: None,
        right: None,
        _dropped: DropFlag(flag),
    }));
    if depth > 0 {
        // Wrap children in separate TreeNodes allocated AFTER parent (top-down order).
        let left_child = make_payload_tree(depth - 1, flags);
        let right_child = make_payload_tree(depth - 1, flags);
        let mut guard = node.borrow_mut();
        guard.left = Some(left_child);
        guard.right = Some(right_child);
    }
    node
}

#[test]
fn forward_pre_sweep_with_tail_lookback_drops_wrapper_and_mixed_dags() {
    run_test(|| {
        without_stress();

        let mut live_flags = Vec::new();
        let live_tree = make_payload_tree(4, &mut live_flags);
        let live_top = make_top_down_tree(3, &mut live_flags);

        // Promote live structures across multiple alternating mark epochs.
        let roots = [live_tree.clone()];
        crate::with_roots(&roots, || {
            force_collect();
            force_collect_young();
            force_collect();
        });

        // Build dead wrapper-over-payload trees (like splay: payload allocated before wrapper)
        // and dead top-down trees, promote half to old gen and keep half in young gen.
        let mut dead_old_flags = Vec::new();
        let mut dead_old = Vec::new();
        for _ in 0..8 {
            dead_old.push(make_payload_tree(4, &mut dead_old_flags));
        }
        let mut dead_old_top = Vec::new();
        for _ in 0..4 {
            dead_old_top.push(make_top_down_tree(3, &mut dead_old_flags));
        }

        // Promote `dead_old` to old generation while rooted.
        crate::with_roots(&roots, || {
            force_collect_young();
        });

        // Allocate young dead DAGs as well.
        let mut dead_young_flags = Vec::new();
        let mut dead_young = Vec::new();
        for _ in 0..8 {
            dead_young.push(make_payload_tree(4, &mut dead_young_flags));
        }

        // Drop all handles to dead DAGs so their roots have ref_count == 0 while descendants
        // have ref_count > 0 until pre-sweep cascades through lookback and residual passes.
        drop(dead_old);
        drop(dead_old_top);
        drop(dead_young);

        crate::with_roots(&roots, || {
            force_collect();
            // Run a second full GC to verify epoch flip leaves everything clean.
            force_collect();
        });

        assert!(dead_old_flags.iter().all(|f| f.get()));
        assert!(dead_young_flags.iter().all(|f| f.get()));
        assert!(live_flags.iter().all(|f| !f.get()));
        assert!(live_tree.left.is_some());
        assert!(live_top.borrow().left.is_some());
    });
}

#[derive(Trace, Finalize)]
struct DeadWrapper {
    child: Gc<Probe>,
}

#[derive(Trace)]
struct ResurrectingTrigger {
    weak_child: WeakGc<Probe>,
    #[unsafe_ignore_trace]
    slot: Rc<std::cell::RefCell<Option<Gc<Probe>>>>,
    #[unsafe_ignore_trace]
    finalized: Rc<Cell<bool>>,
}

impl Finalize for ResurrectingTrigger {
    fn finalize(&self) {
        self.finalized.set(true);
        *self.slot.borrow_mut() = self.weak_child.upgrade();
    }
}

#[test]
fn resurrecting_finalizer_inside_dead_dag_survives_pre_sweep() {
    run_test(|| {
        without_stress();

        let resurrected_slot: Rc<std::cell::RefCell<Option<Gc<Probe>>>> =
            Rc::new(std::cell::RefCell::new(None));
        let finalized = Rc::new(Cell::new(false));
        let (child, child_dropped) = probe("resurrected_child");
        let weak_child = WeakGc::new(&child);
        let wrapper = Gc::new(DeadWrapper { child });

        // Allocate a resurrecting trigger (which has CAN_RESURRECT_BIT set) whose refcount
        // drops to 0 before collection. Phase 0.5 pre-sweep MUST NOT drop it prematurely,
        // and ephemeron key pinning MUST keep `child` alive even after `wrapper` drops.
        let trigger = Gc::new(ResurrectingTrigger {
            weak_child,
            slot: resurrected_slot.clone(),
            finalized: finalized.clone(),
        });
        let anchor = Gc::new(42_u32);
        let roots = [anchor.clone()];

        // Promote to old gen first, then drop handles so both are dead in old gen.
        crate::with_roots(&roots, || {
            force_collect_young();
        });
        drop(wrapper);
        drop(trigger);

        crate::with_roots(&roots, || {
            force_collect();
        });

        assert!(finalized.get(), "resurrecting finalizer must have run");
        assert!(
            !child_dropped.get(),
            "child resurrected by finalizer must stay alive"
        );
        assert_eq!(
            resurrected_slot.borrow().as_ref().map(|p| p.name),
            Some("resurrected_child")
        );

        // Now drop the resurrected handle and confirm full collection reclaims it cleanly.
        resurrected_slot.borrow_mut().take();
        crate::with_roots(&roots, || {
            force_collect();
        });
        assert!(child_dropped.get());
        drop(anchor);
    });
}

#[test]
fn old_no_zero_rc_drop_survives_uncounted_edges_and_collects_when_unreachable() {
    #[derive(Finalize)]
    struct UncountedHolder {
        // Raw pointer to an `old_no_zero_rc_drop` target; traced in full GC only,
        // without contributing to `ref_count`, `non_root_count`, or sweep RC decrements.
        target: std::mem::ManuallyDrop<Gc<Probe>>,
    }

    unsafe impl Trace for UncountedHolder {
        fn needs_finalize_resurrection_check() -> bool {
            false
        }

        unsafe fn trace(&self, tracer: &mut crate::Tracer) {
            unsafe { Trace::trace(&*self.target, tracer) };
        }

        unsafe fn trace_non_roots(&self) {}

        fn run_finalizer(&self) {}
    }

    run_test(|| {
        let dropped = Rc::new(Cell::new(false));
        let target = unsafe {
            Gc::new_non_resurrecting_old_no_zero_rc_drop(Probe {
                name: "old_uncounted_target",
                _dropped: DropFlag(dropped.clone()),
            })
        };
        let weak = WeakGc::new(&target);
        // Copy the raw Gc handle without incrementing ref_count, then drop the original
        // stack handle so `target`'s counted `ref_count` drops to 0.
        let holder = {
            let raw = unsafe { std::ptr::read(&raw const target) };
            let holder = Gc::new(UncountedHolder {
                target: std::mem::ManuallyDrop::new(raw),
            });
            drop(target);
            holder
        };

        // 1. Minor GC must keep `target` alive (allocated in old gen).
        force_collect_young();
        assert!(!dropped.get());
        assert!(weak.upgrade().is_some());

        // 2. Full GC with `holder` rooted only via stack `ref_count` (NOT `with_roots`)
        //    must NOT drop `target` in Phase 0.5 zero-RC pre-sweep, and must mark it in Phase 2.
        let anchor = Gc::new(7_u32);
        let roots = [anchor.clone()];
        crate::with_roots(&roots, || {
            force_collect();
        });
        assert!(!dropped.get());
        assert!(weak.upgrade().is_some());

        // 3. Dropping `holder` makes `target` unreachable; full GC must collect and drop it.
        drop(holder);
        crate::with_roots(&roots, || {
            force_collect();
        });
        assert!(dropped.get());
        assert!(weak.upgrade().is_none());
        drop(anchor);
    });
}
