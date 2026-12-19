use crate::{JsNativeErrorKind, JsValue, TestAction, error::RuntimeLimitError, run_test_actions};
use boa_macros::js_str;
use indoc::indoc;

#[test]
fn unlocked_fifo_churn_keeps_slot_counts_bounded() {
    use super::OrderedMap;
    use crate::builtins::set::ordered_set::OrderedSet;

    const LIVE: usize = 128;
    const EVICTIONS: usize = 4096;
    let mut map = OrderedMap::new();
    let mut set = OrderedSet::new();
    for key in 0..LIVE {
        map.insert(key.into(), key);
        set.add(key.into());
    }
    for key in 0..EVICTIONS {
        assert_eq!(map.remove(&key.into()), Some(key));
        assert!(set.delete(&key.into()));
        map.insert((key + LIVE).into(), key + LIVE);
        set.add((key + LIVE).into());
        assert!(map.full_len() <= LIVE * 2);
        assert!(set.full_len() <= LIVE * 2);
    }
    assert!(
        map.iter()
            .map(|(_, value)| *value)
            .eq(EVICTIONS..EVICTIONS + LIVE)
    );
    assert!(
        set.iter()
            .cloned()
            .eq((EVICTIONS..EVICTIONS + LIVE).map(JsValue::new))
    );
}

#[test]
fn native_iteration_skips_holes_across_reentrant_updates() {
    use super::Map;
    use crate::{Context, Source, builtins::set::Set};

    let mut context = Context::default();
    let map = context
        .eval(Source::from_bytes(
            "var m = new Map();\n\
             for (let i = 0; i < 64; i++) m.set(i, i);\n\
             m.delete(1); m;",
        ))
        .unwrap();
    let mut map_keys = Vec::new();
    Map::for_each_native(&map, |key, value| {
        assert_eq!(key, value);
        if map_keys.is_empty() {
            context.eval(Source::from_bytes("m.delete(2); m.set(1, 1);"))?;
        }
        map_keys.push(key);
        Ok(())
    })
    .unwrap();

    let set = context
        .eval(Source::from_bytes(
            "var s = new Set();\n\
             for (let i = 0; i < 64; i++) s.add(i);\n\
             s.delete(1); s;",
        ))
        .unwrap();
    let mut set_values = Vec::new();
    Set::for_each_native(&set, |value| {
        if set_values.is_empty() {
            context.eval(Source::from_bytes("s.delete(2); s.add(1);"))?;
        }
        set_values.push(value);
        Ok(())
    })
    .unwrap();

    let expected: Vec<_> = std::iter::once(0)
        .chain(3..64)
        .chain(std::iter::once(1))
        .map(JsValue::new)
        .collect();
    assert_eq!(map_keys, expected);
    assert_eq!(set_values, expected);
}

#[test]
fn empty_slots_keep_no_keys_or_values_alive() {
    use super::OrderedMap;
    use crate::{Context, JsObject, object::WeakJsObject};

    let context = Context::default();
    let map = JsObject::from_proto_and_data_with_shared_shape(
        context.root_shape(),
        None,
        OrderedMap::new(),
    );
    let (weak_key, weak_value, weak_live) = {
        let key = JsObject::with_null_proto();
        let value = JsObject::with_null_proto();
        let live = JsObject::with_null_proto();
        let mut map = map.borrow_mut();
        let map = map.data_mut();
        map.insert(key.clone().into(), JsValue::from(value.clone()));
        for i in 0..64 {
            map.insert(i.into(), JsValue::from(live.clone()));
        }
        assert!(map.remove(&key.clone().into()).is_some());
        (
            WeakJsObject::new(&key),
            WeakJsObject::new(&value),
            WeakJsObject::new(&live),
        )
    };

    boa_gc::force_collect();
    assert!(weak_key.upgrade().is_none());
    assert!(weak_value.upgrade().is_none());
    assert!(weak_live.upgrade().is_some());
    assert_eq!(map.borrow().data().len(), 64);
}

#[test]
fn iterator_collection_while_borrowed() {
    use super::{MapIterator, OrderedMap};
    use crate::{Context, JsObject, property::PropertyNameKind};

    let mut context = Context::default();
    let map = JsObject::from_proto_and_data_with_shared_shape(
        context.root_shape(),
        None,
        OrderedMap::new(),
    );
    map.borrow_mut().data_mut().insert(1.into(), 1.into());
    let iterator =
        MapIterator::create_map_iterator(map.clone(), PropertyNameKind::Key, &mut context).unwrap();
    drop(iterator);

    let mut map_ref = map.borrow_mut();
    let entries = map_ref.data_mut();
    assert_eq!(entries.remove(&1.into()), Some(1.into()));
    assert_eq!(entries.full_len(), 1);
    boa_gc::force_collect();

    assert_eq!(entries.insert(2.into(), 2.into()), None);
    assert_eq!(entries.full_len(), 1);
    assert_eq!(entries.get_index(0), Some((&2.into(), &2.into())));
}

#[test]
fn construct() {
    run_test_actions([
        TestAction::assert_eq("(new Map()).size", 0),
        TestAction::assert_eq("(new Map([['1', 'one'], ['2', 'two']])).size", 2),
    ]);
}

#[test]
fn iterable_consumers_respect_loop_iteration_limit() {
    run_test_actions([
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().set_loop_iteration_limit(3);
        }),
        TestAction::assert_eq("new Map([[1, 1], [2, 2], [3, 3]]).size", 3),
        TestAction::assert_runtime_limit_error(
            "new Map([[1, 1], [2, 2], [3, 3], [4, 4]])",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Map.groupBy([1, 2, 3, 4], value => value)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::assert_runtime_limit_error(
            "Object.groupBy([1, 2, 3, 4], value => value)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::run(indoc! {r#"
            var loopLimitedMapIteratorClosed = false;
            var loopLimitedMapIterable = {
                [Symbol.iterator]() { return this; },
                next() { return { value: [1, 1], done: false }; },
                return() {
                    loopLimitedMapIteratorClosed = true;
                    return { done: true };
                }
            };
        "#}),
        TestAction::assert_runtime_limit_error(
            "new Map(loopLimitedMapIterable)",
            RuntimeLimitError::LoopIteration,
        ),
        TestAction::inspect_context(|context| {
            context.runtime_limits_mut().disable_loop_iteration_limit();
        }),
        TestAction::assert("loopLimitedMapIteratorClosed"),
    ]);
}

#[test]
fn clone() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                let original = new Map([["1", "one"], ["2", "two"]]);
                let clone = new Map(original);
            "#}),
        TestAction::assert_eq("clone.size", 2),
        TestAction::assert_eq("original.set('3', 'three'); original.size", 3),
        TestAction::assert_eq("clone.size", 2),
    ]);
}

#[test]
fn symbol_iterator() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
                const map1 = new Map();
                map1.set('0', 'foo');
                map1.set(1, 'bar');
                const iterator = map1[Symbol.iterator]();
                let item1 = iterator.next();
                let item2 = iterator.next();
                let item3 = iterator.next();
            "#}),
        TestAction::assert("arrayEquals(item1.value, ['0', 'foo'])"),
        TestAction::assert("arrayEquals(item2.value, [1, 'bar'])"),
        TestAction::assert_eq("item3.value", JsValue::undefined()),
        TestAction::assert("item3.done"),
    ]);
}

// Should behave the same as symbol_iterator
#[test]
fn entries() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
                const map1 = new Map();
                map1.set('0', 'foo');
                map1.set(1, 'bar');
                const iterator = map1.entries();
                let item1 = iterator.next();
                let item2 = iterator.next();
                let item3 = iterator.next();
            "#}),
        TestAction::assert("arrayEquals(item1.value, ['0', 'foo'])"),
        TestAction::assert("arrayEquals(item2.value, [1, 'bar'])"),
        TestAction::assert_eq("item3.value", JsValue::undefined()),
        TestAction::assert("item3.done"),
    ]);
}

#[test]
fn merge() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                let first = new Map([["1", "one"], ["2", "two"]]);
                let second = new Map([["2", "second two"], ["3", "three"]]);
                let third = new Map([["4", "four"], ["5", "five"]]);
                let merged1 = new Map([...first, ...second]);
                let merged2 = new Map([...second, ...third]);
            "#}),
        TestAction::assert_eq("merged1.size", 3),
        TestAction::assert_eq("merged1.get('2')", js_str!("second two")),
        TestAction::assert_eq("merged2.size", 4),
    ]);
}

#[test]
fn get() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                let map = new Map([["1", "one"], ["2", "two"]]);
            "#}),
        TestAction::assert_eq("map.get('1')", js_str!("one")),
        TestAction::assert_eq("map.get('2')", js_str!("two")),
        TestAction::assert_eq("map.get('3')", JsValue::undefined()),
        TestAction::assert_eq("map.get()", JsValue::undefined()),
    ]);
}

#[test]
fn set() {
    run_test_actions([
        TestAction::run("let map = new Map();"),
        TestAction::assert("map.set(); map.has(undefined)"),
        TestAction::assert_eq("map.get()", JsValue::undefined()),
        TestAction::assert_eq("map.set('1', 'one'); map.get('1')", js_str!("one")),
        TestAction::assert("map.set('2'); map.has('2')"),
        TestAction::assert_eq("map.get('2')", JsValue::undefined()),
    ]);
}

#[test]
fn clear() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                let map = new Map([["1", "one"], ["2", "two"]]);
                map.clear();
            "#}),
        TestAction::assert_eq("map.size", 0),
    ]);
}

#[test]
fn delete() {
    run_test_actions([
        TestAction::run("let map = new Map([['1', 'one'], ['2', 'two']]);"),
        TestAction::assert_eq("map.size", 2),
        TestAction::assert("map.delete('1')"),
        TestAction::assert("!map.has('1')"),
        TestAction::assert("!map.delete('1')"),
    ]);
}

#[test]
fn has() {
    run_test_actions([
        TestAction::run("let map = new Map([['1', 'one']]);"),
        TestAction::assert("!map.has()"),
        TestAction::assert("map.has('1')"),
        TestAction::assert("!map.has('2')"),
    ]);
}

#[test]
fn keys() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                const map1 = new Map();
                map1.set('0', 'foo');
                map1.set(1, 'bar');
                const keysIterator = map1.keys();
                let item1 = keysIterator.next();
                let item2 = keysIterator.next();
                let item3 = keysIterator.next();
            "#}),
        TestAction::assert_eq("item1.value", js_str!("0")),
        TestAction::assert_eq("item2.value", 1),
        TestAction::assert("item3.done"),
    ]);
}

#[test]
fn for_each() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                let map = new Map([[1, 5], [2, 10], [3, 15]]);
                let valueSum = 0;
                let keySum = 0;
                let sizeSum = 0;
                function callingCallback(value, key, map) {
                    valueSum += value;
                    keySum += key;
                    sizeSum += map.size;
                }
                map.forEach(callingCallback);
            "#}),
        TestAction::assert_eq("valueSum", 30),
        TestAction::assert_eq("keySum", 6),
        TestAction::assert_eq("sizeSum", 9),
    ]);
}

#[test]
fn values() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                const map1 = new Map();
                map1.set('0', 'foo');
                map1.set(1, 'bar');
                const valuesIterator = map1.values();
                let item1 = valuesIterator.next();
                let item2 = valuesIterator.next();
                let item3 = valuesIterator.next();
            "#}),
        TestAction::assert_eq("item1.value", js_str!("foo")),
        TestAction::assert_eq("item2.value", js_str!("bar")),
        TestAction::assert("item3.done"),
    ]);
}

#[test]
fn modify_key() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                let obj = new Object();
                let map = new Map([[obj, "one"]]);
                obj.field = "Value";
            "#}),
        TestAction::assert_eq("map.get(obj)", js_str!("one")),
    ]);
}

#[test]
fn order() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run("let map = new Map([[1, 'one'], [2, 'two']]);"),
        TestAction::assert("arrayEquals(Array.from(map.keys()), [1, 2])"),
        TestAction::run("map.set(1, 'five')"),
        TestAction::assert("arrayEquals(Array.from(map.keys()), [1, 2])"),
        TestAction::run("map.set()"),
        TestAction::assert("arrayEquals(Array.from(map.keys()), [1, 2, undefined])"),
        TestAction::run("map.delete(2)"),
        TestAction::assert("arrayEquals(Array.from(map.keys()), [1, undefined])"),
        TestAction::run("map.set(2, 'two')"),
        TestAction::assert("arrayEquals(Array.from(map.keys()), [1, undefined, 2])"),
    ]);
}

#[test]
fn recursive_display() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                let map = new Map();
                let array = new Array([map]);
            "#}),
        TestAction::assert_with_op("map.set('y', map)", |v, _| {
            v.display().to_string() == r#"Map { "y" → Map(1) }"#
        }),
        TestAction::assert_with_op("map.set('z', array)", |v, _| {
            v.display().to_string() == r#"Map { "y" → Map(2), "z" → Array(1) }"#
        }),
    ]);
}

#[test]
fn not_a_function() {
    run_test_actions([TestAction::assert_native_error(
        "let map = Map()",
        JsNativeErrorKind::Type,
        "cannot call `Map` constructor without new",
    )]);
}

#[test]
fn for_each_delete() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
                let map = new Map([[0, "a"], [1, "b"], [2, "c"]]);
                let result = [];
                map.forEach(function(value, key) {
                    if (key === 0) {
                        map.delete(0);
                        map.set(3, "d");
                    }
                    result.push([key, value]);
                })
            "#}),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    result,
                    [
                        [0, "a"],
                        [1, "b"],
                        [2, "c"],
                        [3, "d"]
                    ]
                )
            "#}),
    ]);
}

#[test]
fn for_of_delete() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
                let map = new Map([[0, "a"], [1, "b"], [2, "c"]]);
                let result = [];
                for (a of map) {
                    if (a[0] === 0) {
                        map.delete(0);
                        map.set(3, "d");
                    }
                    result.push([a[0], a[1]]);
                }
            "#}),
        TestAction::assert(indoc! {r#"
                arrayEquals(
                    result,
                    [
                        [0, "a"],
                        [1, "b"],
                        [2, "c"],
                        [3, "d"]
                    ]
                )
            "#}),
    ]);
}

#[test]
fn get_or_insert_inserts_on_miss() {
    run_test_actions([
        TestAction::run("let map = new Map();"),
        TestAction::assert_eq("map.getOrInsert('x', 42)", 42),
        TestAction::assert("map.has('x')"),
        TestAction::assert_eq("map.get('x')", 42),
    ]);
}

#[test]
fn get_or_insert_returns_existing_on_hit() {
    run_test_actions([
        TestAction::run("let map = new Map([['y', 99]]);"),
        TestAction::assert_eq("map.getOrInsert('y', 123)", 99),
        TestAction::assert_eq("map.get('y')", 99), // unchanged
    ]);
}

#[test]
fn get_or_insert_canonicalizes_key() {
    run_test_actions([
        TestAction::run("let map = new Map();"),
        // -0 and +0 should canonicalize to +0
        TestAction::assert_eq("map.getOrInsert(-0, 'minus zero')", js_str!("minus zero")),
        TestAction::assert("map.has(0)"),
        TestAction::assert_eq("map.get(0)", js_str!("minus zero")),
    ]);
}

#[test]
fn get_or_insert_with_undefined_value() {
    run_test_actions([
        TestAction::run("let map = new Map();"),
        TestAction::assert_eq("map.getOrInsert('z', undefined)", JsValue::undefined()),
        TestAction::assert("map.has('z')"),
        TestAction::assert_eq("map.get('z')", JsValue::undefined()),
    ]);
}

#[test]
fn get_or_insert_computed_this_not_map() {
    run_test_actions([TestAction::assert_native_error(
        "Map.prototype.getOrInsertComputed.call({}, 'k', x => x)",
        JsNativeErrorKind::Type,
        "method `Map.prototype.getOrInsertComputed` called on incompatible receiver",
    )]);
}

#[test]
fn get_or_insert_computed_requires_callable() {
    run_test_actions([TestAction::assert_native_error(
        "new Map().getOrInsertComputed('k', undefined)",
        JsNativeErrorKind::Type,
        "method `Map.prototype.getOrInsertComputed` called with non-callable callback function",
    )]);
}

#[test]
fn get_or_insert_computed_not_called_on_hit() {
    run_test_actions([
        TestAction::run("const m = new Map([['k', 7]]); let calls = 0;"),
        TestAction::assert_eq(
            "m.getOrInsertComputed('k', (key) => { calls++; return 1; })",
            7,
        ),
        TestAction::assert_eq("calls", 0),
        TestAction::assert_eq("m.get('k')", 7),
    ]);
}

#[test]
fn get_or_insert_computed_this_is_undefined_and_key_canonicalized() {
    run_test_actions([
        TestAction::run(
            r#"
            const m = new Map();
            let seenThis, seenKey;
            const v = m.getOrInsertComputed(-0, function(k) { 'use strict'; seenThis = this; seenKey = k; return 'ok'; });
        "#,
        ),
        // `this` inside callback is undefined
        TestAction::assert("seenThis === undefined"),
        // key argument is canonicalized (-0 → +0)
        TestAction::assert("Object.is(seenKey, 0)"),
        TestAction::assert_eq("v", js_str!("ok")),
        TestAction::assert("m.has(0)"),
        TestAction::assert_eq("m.get(0)", js_str!("ok")),
    ]);
}

#[test]
fn iterator_after_clear_and_set() {
    run_test_actions([
        TestAction::run(
            r#"
            const map = new Map([[1, "first"]]);
            const iterator = map.keys();
            const first = iterator.next();
            map.clear();
            map.set(2, "second");
            const second = iterator.next();
            "#,
        ),
        TestAction::assert("first.value === 1 && !first.done"),
        TestAction::assert("second.value === 2 && !second.done"),
    ]);
}
