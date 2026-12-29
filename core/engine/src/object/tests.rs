use crate::{
    JsNativeErrorKind, JsObject, TestAction, builtins::object::OrdinaryObject,
    object::WeakJsObject, run_test_actions,
};
use indoc::indoc;

#[test]
fn downcasts_only_borrow_matching_data_and_release_each_guard() {
    let object = JsObject::from_proto_and_data(None, OrdinaryObject);
    let exclusive = object.borrow_mut();
    assert!(object.is_ordinary());
    assert!(
        object
            .downcast_ref::<crate::builtins::function::OrdinaryFunction>()
            .is_none()
    );
    assert!(object.try_downcast_ref::<OrdinaryObject>().is_none());
    assert!(object.try_borrow_as::<OrdinaryObject>().is_none());
    assert!(object.try_borrow().is_err());
    drop(exclusive);

    let first = object.downcast_ref::<OrdinaryObject>().unwrap();
    let second = object.try_downcast_ref::<OrdinaryObject>().unwrap();
    let third = object.try_borrow_as::<OrdinaryObject>().unwrap();
    assert!(
        object
            .try_downcast_ref::<crate::builtins::function::OrdinaryFunction>()
            .is_none()
    );
    assert!(object.try_borrow_mut().is_err());
    drop(first);
    assert!(object.try_borrow_mut().is_err());
    drop(second);
    assert!(object.try_borrow_mut().is_err());
    drop(third);
    assert!(object.try_borrow_mut().is_ok());
}

#[test]
fn ordinary_property_read_guard_excludes_exotic_objects() {
    let mut context = crate::Context::default();
    for (script, ordinary_reads) in [
        ("({})", true),
        ("[]", true),
        ("new Proxy({}, {})", false),
        ("new String('text')", false),
        ("new Uint8Array(1)", false),
        ("(function(x) { return arguments; })(1)", false),
    ] {
        let object = context
            .eval(crate::Source::from_bytes(script))
            .unwrap()
            .as_object()
            .unwrap();
        assert_eq!(
            object.uses_ordinary_property_reads(),
            ordinary_reads,
            "{script}"
        );
    }
}

#[test]
fn literal_named_definitions_preserve_existing_and_indexed_properties() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            const prototype = {
                set field(value) { throw new Error("inherited setter"); }
            };
            const record = {
                __proto__: prototype,
                field: 3,
                get existing() { throw new Error("replaced getter"); },
                existing: 5,
                "0": 7
            };
            const descriptor = Object.getOwnPropertyDescriptor(record, "field");
        "#}),
        TestAction::assert("record.field === 3 && descriptor.value === 3"),
        TestAction::assert(
            "descriptor.writable && descriptor.enumerable && descriptor.configurable",
        ),
        TestAction::assert("record.existing === 5 && record[0] === 7"),
        TestAction::assert("Object.keys(record).join() === '0,field,existing'"),
    ]);
}

#[test]
fn ordinary_has_instance_nonobject_prototype() {
    run_test_actions([TestAction::assert_native_error(
        indoc! {r#"
            function C() {}
            C.prototype = 1
            String instanceof C
        "#},
        JsNativeErrorKind::Type,
        "function has non-object prototype in instanceof check",
    )]);
}

#[test]
fn object_properties_return_order() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
                var o = {
                    p1: 'v1',
                    p2: 'v2',
                    p3: 'v3',
                };
                o.p4 = 'v4';
                o[2] = 'iv2';
                o[0] = 'iv0';
                o[1] = 'iv1';
                delete o.p1;
                delete o.p3;
                o.p1 = 'v1';
            "#}),
        TestAction::assert(r#"arrayEquals(Object.keys(o), [ "0", "1", "2", "p2", "p4", "p1" ])"#),
        TestAction::assert(
            r#"arrayEquals(Object.values(o), [ "iv0", "iv1", "iv2", "v2", "v4", "v1" ])"#,
        ),
    ]);
}

#[test]
fn dense_readonly_indexed_properties_preserve_descriptors_and_transitions() {
    run_test_actions([
        TestAction::run_harness(),
        TestAction::run(indoc! {r#"
            const values = {};
            for (let index = 0; index < 3; index++) {
                Object.defineProperty(values, index, {
                    value: `value-${index}`,
                    writable: false,
                    enumerable: true,
                    configurable: true,
                });
            }
        "#}),
        TestAction::assert("values[1] === 'value-1'"),
        TestAction::assert("Object.getOwnPropertyDescriptor(values, 1).writable === false"),
        TestAction::assert("Object.getOwnPropertyDescriptor(values, 1).enumerable"),
        TestAction::assert("Object.getOwnPropertyDescriptor(values, 1).configurable"),
        TestAction::assert("arrayEquals(Object.keys(values), ['0', '1', '2'])"),
        TestAction::assert(
            "Object.defineProperty(values, 1, { value: 'changed' })[1] === 'changed'",
        ),
        TestAction::assert("delete values[1]"),
        TestAction::assert("!(1 in values)"),
        TestAction::assert("values[2] === 'value-2'"),
        TestAction::assert("Object.defineProperty(values, 0, { writable: true })[0] === 'value-0'"),
        TestAction::assert("Object.getOwnPropertyDescriptor(values, 0).writable"),
    ]);
}

#[test]
fn sweep_releases_mixed_named_and_indexed_slots_once() {
    use crate::{Context, JsBigInt, JsString, JsSymbol, JsValue, js_string};

    let context = &mut Context::default();
    for cyclic in [false, true] {
        let text = JsString::from("shared string owned by several slots");
        let symbol = JsSymbol::new(Some(js_string!("owned symbol"))).unwrap();
        let weak_symbol = symbol.downgrade();
        let child = JsObject::with_null_proto();
        let weak_child = child.downgrade();
        let parent = JsObject::with_null_proto();
        for (i, value) in [
            JsValue::from(f64::NEG_INFINITY),
            JsValue::from(child),
            JsValue::from(text.clone()),
            JsValue::from(symbol),
            JsValue::from(JsBigInt::from(-123)),
            JsValue::from(js_string!("length")),
        ]
        .into_iter()
        .enumerate()
        {
            parent.set(i, value.clone(), true, context).unwrap();
            parent
                .set(js_string!(format!("p{i}")), value, true, context)
                .unwrap();
        }
        if cyclic {
            // Keep the parent out of the zero-reference cascade.
            parent.set(6, parent.clone(), true, context).unwrap();
        }
        boa_gc::force_collect();
        assert!(weak_child.is_upgradable());
        assert!(weak_symbol.upgrade().is_some());
        // One local and one reference in each kind of slot.
        assert_eq!(text.refcount(), Some(3));
        drop(parent);
        boa_gc::force_collect();
        assert!(!weak_child.is_upgradable());
        assert!(weak_symbol.upgrade().is_none());
        assert_eq!(text.refcount(), Some(1));
    }
}

#[test]
fn weak_js_object_does_not_keep_object_alive() {
    let weak = {
        let object = JsObject::with_null_proto();
        let weak: WeakJsObject = object.downgrade();
        assert!(weak.is_upgradable());
        weak
    };

    boa_gc::force_collect();
    assert!(weak.upgrade().is_none());
}

#[test]
fn weak_js_object_upgrades_with_the_original_type() {
    let object = JsObject::from_proto_and_data(None, OrdinaryObject)
        .downcast::<OrdinaryObject>()
        .unwrap();
    let weak: WeakJsObject<OrdinaryObject> = object.downgrade();
    let upgraded: JsObject<OrdinaryObject> = weak.upgrade().unwrap();
    assert!(JsObject::equals(&object, &upgraded));

    drop(object);
    boa_gc::force_collect();
    assert!(weak.is_upgradable());

    drop(upgraded);
    boa_gc::force_collect();
    assert!(weak.upgrade().is_none());
}

#[test]
fn shared_tails_survive_collection_and_slot_reuse() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function chain(tail, length) {
                for (let i = 0; i < length; ++i) tail = { value: i, next: tail };
                return tail;
            }
            const sentinel = {};
            const kept = [];
            for (let i = 0; i < 128; ++i) {
                const tail = chain(sentinel, 4);
                kept.push(chain(tail, 2));
                chain(tail, 32);
            }
        "#}),
        TestAction::inspect_context(|_| boa_gc::force_collect_young()),
        // Refill the slots released by the discarded branches, keeping the
        // replacements live while checking the original shared tails.
        TestAction::run("const replacement = chain(null, 4096);"),
        TestAction::inspect_context(|_| boa_gc::force_collect()),
        TestAction::assert(indoc! {r#"
            kept.every(node => {
                for (const value of [1, 0, 3, 2, 1, 0]) {
                    if (node.value !== value) return false;
                    node = node.next;
                }
                return node === sentinel;
            })
        "#}),
        TestAction::assert("replacement.value === 4095 && replacement.next.value === 4094"),
    ]);
}

#[test]
fn from_shape_and_values_exact_inline_slots_growth_and_sweep() {
    use crate::{
        Context, JsString, JsSymbol, JsValue,
        object::{
            ObjectStorage,
            shape::{Shape, shared_shape::TransitionKey, slot::SlotAttributes},
        },
        property::PropertyKey,
    };

    let context = &mut Context::default();
    let proto = context.intrinsics().constructors().object().prototype();
    let mut shape = Shape::from(
        context
            .root_shape()
            .shape()
            .change_prototype_transition(Some(proto)),
    );

    let make_key = |i: usize| PropertyKey::from(JsString::from(format!("p{i}")));
    let mut shapes = vec![shape.clone()];
    for i in 0..=ObjectStorage::MAX_INLINE_VALUES {
        shape.insert_property_transition(TransitionKey {
            property_key: make_key(i),
            attributes: SlotAttributes::WRITABLE
                | SlotAttributes::ENUMERABLE
                | SlotAttributes::CONFIGURABLE,
        });
        shapes.push(shape.clone());
    }

    // 0 slots: empty storage, NOT inline (no wasted trailing bytes).
    {
        let obj =
            JsObject::from_shape_and_values(shapes[0].clone(), std::iter::empty(), OrdinaryObject);
        let borrowed = obj.borrow();
        assert!(!borrowed.properties().storage.is_inline());
        assert_eq!(borrowed.properties().storage.len(), 0);
        assert_eq!(borrowed.properties().storage.capacity(), 0);
    }

    // 1..=MAX_INLINE_VALUES slots: exact inline capacity with zero wasted slots.
    for (count, shape) in shapes
        .iter()
        .enumerate()
        .skip(1)
        .take(ObjectStorage::MAX_INLINE_VALUES)
    {
        let child = JsObject::with_null_proto();
        let sym = JsSymbol::new(Some(JsString::from(format!("s{count}")))).unwrap();
        let values: Vec<JsValue> = (0..count)
            .map(|i| match i % 4 {
                0 => JsValue::from(i as i32),
                1 => JsValue::from(JsString::from(format!("v{count}_{i}"))),
                2 => JsValue::from(child.clone()),
                _ => JsValue::from(sym.clone()),
            })
            .collect();

        let obj =
            JsObject::from_shape_and_values(shape.clone(), values.iter().cloned(), OrdinaryObject);
        {
            let borrowed = obj.borrow();
            let storage = &borrowed.properties().storage;
            assert!(storage.is_inline(), "count={count} should be inline");
            assert_eq!(storage.len(), count);
            assert_eq!(storage.capacity(), count);
            for (i, expected) in values.iter().enumerate() {
                assert_eq!(&storage[i], expected);
            }
        }

        // Growing past exact inline capacity transitions cleanly to out-of-line storage.
        let extra_key = make_key(count);
        obj.set(extra_key.clone(), JsValue::from(999_i32), false, context)
            .unwrap();
        assert_eq!(obj.get(extra_key, context).unwrap(), JsValue::from(999_i32));
        for (i, expected) in values.iter().enumerate() {
            assert_eq!(&obj.get(make_key(i), context).unwrap(), expected);
        }
    }

    // > MAX_INLINE_VALUES slots: falls back cleanly to out-of-line storage.
    {
        let count = ObjectStorage::MAX_INLINE_VALUES + 1;
        let values: Vec<JsValue> = (0..count).map(|i| JsValue::from(i as i32)).collect();
        let obj = JsObject::from_shape_and_values(
            shapes[count].clone(),
            values.iter().cloned(),
            OrdinaryObject,
        );
        let borrowed = obj.borrow();
        assert!(!borrowed.properties().storage.is_inline());
        assert_eq!(borrowed.properties().storage.len(), count);
    }

    // Exercise fused GC sweep over all newly created inline & out-of-line objects.
    boa_gc::force_collect();
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn jit_inline_ordinary_template_matches_real_allocated_object_bytes() {
    use crate::{
        Context, JsString, JsValue,
        builtins::OrdinaryObject,
        object::shape::{shared_shape::TransitionKey, slot::SlotAttributes},
        property::PropertyKey,
    };
    let context = &mut Context::default();
    let mut shape = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default())
        .borrow()
        .shape()
        .clone();
    for i in 0..super::storage::ObjectStorage::MAX_INLINE_VALUES {
        shape.insert_property_transition(TransitionKey {
            property_key: PropertyKey::from(JsString::from(format!("f{i}"))),
            attributes: SlotAttributes::WRITABLE
                | SlotAttributes::ENUMERABLE
                | SlotAttributes::CONFIGURABLE,
        });
        let count = i + 1;
        let tpl = JsObject::jit_inline_ordinary_template(&shape, count)
            .expect("inline ordinary template");
        let vals: Vec<JsValue> = (0..count).map(|k| JsValue::from((k + 10) as i32)).collect();
        let obj = JsObject::from_shape_and_values(shape.clone(), vals.into_iter(), OrdinaryObject);
        let raw = obj.into_raw();
        let base = raw.as_ptr();
        let live_words = unsafe { std::slice::from_raw_parts(base.cast::<u64>(), tpl.words.len()) };
        for (idx, (&tpl_word, &live_word)) in tpl.words.iter().zip(live_words.iter()).enumerate() {
            let off = idx * size_of::<u64>();
            if off == 0 {
                let mut expected_flags =
                    JsObject::JIT_NO_PRE_SWEEP_BIT | JsObject::JIT_NO_COUNTED_EDGES_BIT;
                if cfg!(not(feature = "trace")) {
                    expected_flags |= JsObject::JIT_TRIVIAL_DROP_BIT;
                }
                assert_eq!(
                    tpl_word,
                    u64::from(expected_flags | JsObject::JIT_IN_UNCOUNTED_LIST_BIT)
                );
                assert_eq!(live_word, u64::from(expected_flags | 1));
            } else if off == size_of::<u64>() {
                // `GcBox.vtable`: promoted `&'static VTable` may live in different CGUs with identical contents.
                assert_ne!(tpl_word, 0);
                assert_ne!(live_word, 0);
            } else if off == JsObject::JIT_STORAGE_DATA_OFFSET {
                assert_eq!(
                    live_word as usize,
                    base.addr() + tpl.layout.payload_offset()
                );
            } else {
                assert_eq!(
                    tpl_word, live_word,
                    "word mismatch at count={count}, byte offset={off:#x}: tpl={tpl_word:#x} live={live_word:#x}"
                );
            }
        }
        // Re-wrap and drop cleanly so GC state stays balanced.
        drop(unsafe { JsObject::from_raw(raw) });
    }
    boa_gc::force_collect();
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn jit_inline_array_template_matches_real_allocated_array_bytes() {
    use crate::{
        Context, JsValue,
        builtins::Array,
        object::{DenseI32Vec, IndexedProperties},
    };
    let context = &mut Context::default();
    let arr_tpl = context.intrinsics().templates().array();
    let tpl = JsObject::jit_inline_array_template(arr_tpl.shape()).expect("inline array template");
    let obj = arr_tpl.create_with_indexed_properties(
        Array,
        [JsValue::new(0)],
        IndexedProperties::dense_i32(DenseI32Vec::new()),
    );
    let raw = obj.into_raw();
    let base = raw.as_ptr();
    let live_words = unsafe { std::slice::from_raw_parts(base.cast::<u64>(), tpl.words.len()) };
    for (idx, (&tpl_word, &live_word)) in tpl.words.iter().zip(live_words.iter()).enumerate() {
        let off = idx * size_of::<u64>();
        if off == 0 {
            let mut expected_flags =
                JsObject::JIT_NO_PRE_SWEEP_BIT | JsObject::JIT_NO_COUNTED_EDGES_BIT;
            let mut expected_tpl_flags = expected_flags | JsObject::JIT_IN_UNCOUNTED_LIST_BIT;
            if cfg!(not(feature = "trace")) {
                expected_flags |= JsObject::JIT_TRIVIAL_DROP_BIT;
                expected_tpl_flags |= JsObject::JIT_TRIVIAL_DROP_BIT | JsObject::JIT_LEAF_TRACE_BIT;
            }
            assert_eq!(tpl_word, u64::from(expected_tpl_flags));
            assert_eq!(live_word, u64::from(expected_flags | 1));
        } else if off == size_of::<u64>() {
            assert_ne!(tpl_word, 0);
            assert_ne!(live_word, 0);
        } else if off == JsObject::JIT_STORAGE_DATA_OFFSET {
            assert_eq!(
                live_word as usize,
                base.addr() + tpl.layout.payload_offset()
            );
        } else {
            assert_eq!(
                tpl_word, live_word,
                "array template mismatch at byte offset={off:#x}: tpl={tpl_word:#x} live={live_word:#x}"
            );
        }
    }
    drop(unsafe { JsObject::from_raw(raw) });
    boa_gc::force_collect();
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn leaf_trace_array_keeps_detached_realm_shape_alive_across_full_gc() {
    use crate::{Context, Source};
    // Create a JIT-compiled array literal in a realm that is then dropped, keeping only
    // the returned `Array` (and a custom marker on its `Array.prototype`) alive across
    // multiple full collections. Even with `LEAF_TRACE_BIT`, the collector must detect
    // that the detached realm's `SharedShape` is unmarked and trace it.
    let detached_array = {
        let mut ctx = Context::default();
        ctx.eval(Source::from_bytes(
            r"
            Array.prototype.__detachedMarker = 'still-alive';
            function makeLeaf() {
                return { a: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], s: 'p' + 'q' + 'r' };
            }
            for (let i = 0; i < 400; i++) makeLeaf();
            makeLeaf();
            ",
        ))
        .expect("eval detached realm")
        .as_object()
        .expect("object")
    };
    for _ in 0..3 {
        boa_gc::force_collect();
    }
    let mut ctx2 = Context::default();
    let arr = detached_array
        .get(crate::js_string!("a"), &mut ctx2)
        .expect("get a")
        .as_object()
        .expect("array");
    assert_eq!(
        arr.get(crate::js_string!("__detachedMarker"), &mut ctx2)
            .expect("marker"),
        crate::JsValue::from(crate::js_string!("still-alive"))
    );
    assert_eq!(
        arr.get(9, &mut ctx2).expect("elem 9"),
        crate::JsValue::new(9)
    );
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[test]
fn constructor_slack_tracking_reserves_observed_inline_capacity() {
    use crate::{
        Context, JsString,
        builtins::OrdinaryObject,
        object::shape::{Shape, shared_shape::TransitionKey, slot::SlotAttributes},
        property::PropertyKey,
    };
    let context = &mut Context::default();
    let proto = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());
    let mut base_shape = context
        .root_shape()
        .shape()
        .change_prototype_transition(Some(proto));
    for name in ["key", "value"] {
        base_shape = base_shape.insert_property_transition(TransitionKey {
            property_key: PropertyKey::from(JsString::from(name)),
            attributes: SlotAttributes::WRITABLE
                | SlotAttributes::ENUMERABLE
                | SlotAttributes::CONFIGURABLE,
        });
    }
    let mut grown = base_shape.clone();
    for name in ["left", "right"] {
        grown = grown.insert_property_transition(TransitionKey {
            property_key: PropertyKey::from(JsString::from(name)),
            attributes: SlotAttributes::WRITABLE
                | SlotAttributes::ENUMERABLE
                | SlotAttributes::CONFIGURABLE,
        });
    }
    let _keep_live = grown;
    assert_eq!(base_shape.max_observed_inline_slots(8), 4);
    let shape = Shape::from(base_shape);
    let exact = JsObject::jit_inline_ordinary_template(&shape, 2).expect("exact template");
    let slack =
        JsObject::jit_inline_ordinary_template_for_constructor(&shape, 2).expect("slack template");
    assert!(
        JsObject::jit_inline_ordinary_template_for_constructor(
            &shape,
            super::storage::ObjectStorage::MAX_INLINE_VALUES + 1
        )
        .is_none()
    );
    assert!(slack.layout.class() > exact.layout.class());
    assert_eq!(slack.layout.payload_offset(), exact.layout.payload_offset());
}

#[test]
fn compact_object_layout_and_non_extensible_transitions() {
    use crate::{
        Context, JsValue,
        builtins::OrdinaryObject,
        object::{IndexedProperties, Object, ObjectStorage, PropertyMap, shape::Shape},
    };

    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(size_of::<ObjectStorage>(), 16);
        assert_eq!(size_of::<Shape>(), 8);
        assert_eq!(size_of::<IndexedProperties>(), 8);
        assert_eq!(size_of::<PropertyMap>(), 32);
        assert_eq!(size_of::<Object<OrdinaryObject>>(), 32);
    }

    // Verify `extensible` bit packed in `ObjectStorage::capacity` survives empty drop,
    // growth, and preventExtensions/freeze.
    let mut storage = ObjectStorage::default();
    assert!(storage.extensible());
    assert_eq!(storage.capacity(), 0);
    storage.set_extensible(false);
    assert!(!storage.extensible());
    assert_eq!(storage.capacity(), 0);
    drop(storage);

    let mut storage = ObjectStorage::default();
    storage.set_extensible(false);
    for i in 0..16 {
        storage.push(JsValue::new(i));
        assert!(!storage.extensible());
    }
    assert_eq!(storage.len(), 16);
    storage.set_extensible(true);
    assert!(storage.extensible());
    assert_eq!(storage.len(), 16);

    // End-to-end JS check: preventExtensions on empty, inline, and grown objects, plus arrays.
    let mut context = Context::default();
    let res = context
        .eval(crate::Source::from_bytes(
            r"
            const empty = Object.preventExtensions({});
            const inlineObj = { a: 1, b: 2 };
            Object.preventExtensions(inlineObj);
            inlineObj.c = 3;
            const arr = [1, 2, 3];
            Object.preventExtensions(arr);
            let pushThrew = false;
            try { arr.push(4); } catch (e) { pushThrew = e instanceof TypeError; }
            !Object.isExtensible(empty)
                && !Object.isExtensible(inlineObj)
                && !('c' in inlineObj)
                && inlineObj.a === 1
                && inlineObj.b === 2
                && !Object.isExtensible(arr)
                && pushThrew
                && arr.length === 3
        ",
        ))
        .expect("eval succeeded");
    assert_eq!(res, JsValue::new(true));
}

#[test]
fn side_table_private_elements_survive_storage_growth_and_gc() {
    use crate::{
        Context, JsValue,
        object::{ObjectStorage, WeakJsObject},
    };

    let mut storage = ObjectStorage::default();
    assert!(!storage.has_private_elements());
    storage.set_has_private_elements(true);
    for i in 0..20 {
        storage.push(JsValue::new(i));
        assert!(storage.has_private_elements());
        assert!(storage.extensible());
    }
    storage.set_extensible(false);
    assert!(storage.has_private_elements());
    assert!(!storage.extensible());
    drop(storage);

    let mut context = Context::default();
    let weak_live: WeakJsObject;
    let weak_dead: WeakJsObject;
    {
        let res = context
            .eval(crate::Source::from_bytes(
                r"
                (() => {
                    class Secret {
                        #val;
                        #method() { return this.#val.tag; }
                        constructor(tag) {
                            this.#val = { tag };
                            for (let i = 0; i < 16; ++i) this['p' + i] = i;
                        }
                        read() { return this.#method() + ':' + this.p15; }
                        inner() { return this.#val; }
                    }
                    const live = new Secret('ok');
                    const dead = new Secret('gone');
                    globalThis.__live = live;
                    return [live.inner(), dead.inner(), live.read()];
                })()
                ",
            ))
            .expect("eval succeeded");
        let arr = res.as_object().expect("array");
        let live_inner = arr
            .get(0, &mut context)
            .expect("0")
            .as_object()
            .expect("live inner");
        let dead_inner = arr
            .get(1, &mut context)
            .expect("1")
            .as_object()
            .expect("dead inner");
        let read = arr.get(2, &mut context).expect("2");
        assert_eq!(read, JsValue::from(crate::js_string!("ok:15")));
        weak_live = WeakJsObject::new(&live_inner);
        weak_dead = WeakJsObject::new(&dead_inner);
    }

    boa_gc::force_collect();
    assert!(
        weak_live.upgrade().is_some(),
        "private field object on live owner must stay alive"
    );
    assert!(
        weak_dead.upgrade().is_none(),
        "private field object on swept owner must be collected"
    );

    let check = context
        .eval(crate::Source::from_bytes("globalThis.__live.read()"))
        .expect("read after gc");
    assert_eq!(check, JsValue::from(crate::js_string!("ok:15")));
}

#[test]
fn packed_vtable_tag_invariants_and_compact_object_layout() {
    use crate::object::internal_methods::{
        ORDINARY_INTERNAL_METHODS, READS_ALL, READS_NAMED, STATIC_VTABLES, VTABLE_FLAG_HTML_DDA,
        VTABLE_FLAG_NON_ORDINARY_OWN_WRITE, VTABLE_FLAG_NON_ORDINARY_PROTO,
        VTABLE_FLAG_NOT_READS_ALL, VTABLE_FLAG_NOT_READS_NAMED, VTABLE_INDEX_MASK,
        compute_vtable_flags, vtable_from_tag, vtable_tag,
    };

    #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
    {
        use crate::builtins::object::OrdinaryObject;
        use crate::object::VTableObject;
        assert_eq!(
            size_of::<boa_gc::GcBox<VTableObject<OrdinaryObject>>>(),
            56,
            "packed (vtable_tag, borrow) header must keep GcBox<VTableObject<OrdinaryObject>> at 56 bytes"
        );
    }

    for (idx, &methods) in STATIC_VTABLES.iter().enumerate() {
        // When `annex-b` is disabled, slot 10 holds `&ORDINARY_INTERNAL_METHODS` as a placeholder.
        if !cfg!(feature = "annex-b") && idx == 10 {
            continue;
        }
        let tag = vtable_tag(methods);
        assert_eq!(
            (tag & VTABLE_INDEX_MASK) as usize,
            idx,
            "STATIC_VTABLES[{idx}] index mismatch"
        );
        assert!(
            std::ptr::eq(vtable_from_tag(tag), methods),
            "vtable_from_tag roundtrip failed for STATIC_VTABLES[{idx}]"
        );
        assert_eq!(
            tag & !VTABLE_INDEX_MASK,
            compute_vtable_flags(methods),
            "flag bits mismatch for STATIC_VTABLES[{idx}]"
        );

        let non_ordinary_proto = !core::ptr::fn_addr_eq(
            methods.__get_prototype_of__,
            ORDINARY_INTERNAL_METHODS.__get_prototype_of__,
        );
        assert_eq!(
            (tag & VTABLE_FLAG_NON_ORDINARY_PROTO) != 0,
            non_ordinary_proto
        );
        assert_eq!(
            (tag & VTABLE_FLAG_NOT_READS_NAMED) == 0,
            methods.property_reads & READS_NAMED != 0
        );
        assert_eq!(
            (tag & VTABLE_FLAG_NOT_READS_ALL) == 0,
            methods.property_reads == READS_ALL
        );
        let ordinary_own_write = !non_ordinary_proto
            && core::ptr::fn_addr_eq(
                methods.__get_own_property__,
                ORDINARY_INTERNAL_METHODS.__get_own_property__,
            )
            && core::ptr::fn_addr_eq(methods.__set__, ORDINARY_INTERNAL_METHODS.__set__)
            && core::ptr::fn_addr_eq(
                methods.__define_own_property__,
                ORDINARY_INTERNAL_METHODS.__define_own_property__,
            );
        assert_eq!(
            (tag & VTABLE_FLAG_NON_ORDINARY_OWN_WRITE) == 0,
            ordinary_own_write
        );
        assert_eq!((tag & VTABLE_FLAG_HTML_DDA) != 0, methods.is_html_dda);

        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        {
            use crate::object::internal_methods::{
                VTABLE_MASK_BORROW_OR_NON_ORDINARY_OWN_WRITE,
                VTABLE_MASK_BORROW_OR_NON_ORDINARY_PROTO, VTABLE_MASK_BORROW_OR_NOT_READS_ALL,
                VTABLE_MASK_BORROW_OR_NOT_READS_NAMED,
            };
            for borrow in [0u32, 1u32, u32::MAX] {
                let word = (u64::from(borrow) << 32) | u64::from(tag);
                let unborrowed = borrow == 0;
                assert_eq!(
                    (word & VTABLE_MASK_BORROW_OR_NON_ORDINARY_PROTO.cast_unsigned()) == 0,
                    unborrowed && !non_ordinary_proto
                );
                assert_eq!(
                    (word & VTABLE_MASK_BORROW_OR_NOT_READS_NAMED.cast_unsigned()) == 0,
                    unborrowed && (methods.property_reads & READS_NAMED != 0)
                );
                assert_eq!(
                    (word & VTABLE_MASK_BORROW_OR_NOT_READS_ALL.cast_unsigned()) == 0,
                    unborrowed && (methods.property_reads == READS_ALL)
                );
                assert_eq!(
                    (word & VTABLE_MASK_BORROW_OR_NON_ORDINARY_OWN_WRITE.cast_unsigned()) == 0,
                    unborrowed && ordinary_own_write
                );
            }
        }
    }
}

#[test]
fn uncounted_object_storage_write_barrier_keeps_young_children_alive_across_minor_gc_and_collects_cycles()
 {
    use crate::{Context, JsValue, js_string, object::WeakJsObject};

    let mut context = Context::default();
    let parent = JsObject::with_object_proto(context.intrinsics());
    parent
        .set(js_string!("child"), JsValue::null(), false, &mut context)
        .unwrap();

    // Promote `parent` to the old generation (`NEEDS_BARRIER_BIT == 1`).
    boa_gc::force_collect();

    let weak_child;
    let weak_grandchild;
    {
        let child = JsObject::with_object_proto(context.intrinsics());
        let grandchild = JsObject::with_object_proto(context.intrinsics());
        child
            .set(js_string!("tag"), JsValue::new(42), false, &mut context)
            .unwrap();
        grandchild
            .set(js_string!("tag"), JsValue::new(99), false, &mut context)
            .unwrap();
        // Create a cycle between two young objects.
        child
            .set(js_string!("peer"), grandchild.clone(), false, &mut context)
            .unwrap();
        grandchild
            .set(js_string!("peer"), child.clone(), false, &mut context)
            .unwrap();
        weak_child = WeakJsObject::new(&child);
        weak_grandchild = WeakJsObject::new(&grandchild);

        // Store the young cycle into the old `parent` via an uncounted `ObjectStorage` edge.
        parent
            .set(js_string!("child"), child, false, &mut context)
            .unwrap();
    }

    // Churn enough young objects to trigger multiple automatic minor collections (and retain_young).
    for i in 0..40_000 {
        let tmp = JsObject::with_object_proto(context.intrinsics());
        tmp.set(js_string!("x"), JsValue::new(i), false, &mut context)
            .unwrap();
    }

    assert!(
        weak_child.upgrade().is_some(),
        "young child reachable from old parent via uncounted ObjectStorage edge must survive minor GC"
    );
    assert!(
        weak_grandchild.upgrade().is_some(),
        "young grandchild reachable through young child must survive minor GC"
    );
    let read_child = parent
        .get(js_string!("child"), &mut context)
        .unwrap()
        .as_object()
        .expect("child object");
    assert_eq!(
        read_child
            .get(js_string!("tag"), &mut context)
            .unwrap()
            .as_i32(),
        Some(42)
    );
    let read_grand = read_child
        .get(js_string!("peer"), &mut context)
        .unwrap()
        .as_object()
        .expect("grandchild object");
    assert_eq!(
        read_grand
            .get(js_string!("tag"), &mut context)
            .unwrap()
            .as_i32(),
        Some(99)
    );
    drop(read_grand);
    drop(read_child);

    // Detach the cycle and verify full collection reclaims both objects cleanly.
    parent
        .set(js_string!("child"), JsValue::null(), false, &mut context)
        .unwrap();
    boa_gc::force_collect();
    assert!(
        weak_child.upgrade().is_none(),
        "detached cyclic child must be collected on full GC"
    );
    assert!(
        weak_grandchild.upgrade().is_none(),
        "detached cyclic grandchild must be collected on full GC"
    );
}

#[test]
fn uncounted_object_storage_jit_writes_and_non_gc_owned_cleanup() {
    use crate::{Context, Source};

    let mut context = Context::default();
    let result = context
        .eval(Source::from_bytes(
            r#"
            function Node(v, next) {
                this.v = v;
                this.next = next;
            }
            var oldHolder = { left: null, right: null, label: 0 };
            var globalRef = null;
            function churn(n) {
                var head = null;
                for (var i = 0; i < n; i++) {
                    head = new Node(i, head);
                }
                return head;
            }
            function writeOld(holder, a, b, s) {
                holder.left = a;
                holder.right = b;
                holder.label = s;
                globalRef = a;
            }
            // Warm up JIT and promote `oldHolder` through allocation churn.
            for (var round = 0; round < 60; round++) {
                var youngA = new Node(round, new Node(round + 1, null));
                var youngB = { x: youngA, y: round * 2 };
                var str = "tag-" + round + "-" + (round * 3);
                writeOld(oldHolder, youngA, youngB, (round & 1) ? str : round);
                // Churn young objects after writing into `oldHolder` and `globalRef`.
                var dead = churn(500);
                if (dead.v !== 499) throw new Error("bad churn");
                if (oldHolder.left.v !== round || oldHolder.left.next.v !== round + 1) {
                    throw new Error("lost young object via oldHolder.left");
                }
                if (oldHolder.right.x !== oldHolder.left || globalRef !== oldHolder.left) {
                    throw new Error("lost young object via right/globalRef");
                }
                if ((round & 1) && oldHolder.label !== str) {
                    throw new Error("corrupted string slot");
                }
            }
            // Exercise Symbol and BigInt transitions over object/primitive slots too.
            var sym = Symbol("k");
            writeOld(oldHolder, sym, 123456789012345678901n, "done");
            oldHolder.left === sym && oldHolder.right === 123456789012345678901n && oldHolder.label === "done";
            "#,
        ))
        .unwrap();
    assert_eq!(result.as_boolean(), Some(true));
    boa_gc::force_collect();
}

#[test]
fn uncounted_dense_elements_write_barrier_and_holey_transitions() {
    use crate::{Context, JsValue, builtins::Array, js_string, object::WeakJsObject};

    let mut context = Context::default();
    let arr = context
        .intrinsics()
        .templates()
        .array()
        .create(Array, [JsValue::new(0)]);
    arr.set(0, JsValue::null(), false, &mut context).unwrap();
    arr.set(1, JsValue::new(1), false, &mut context).unwrap();

    // Promote `arr` to the old generation (`NEEDS_BARRIER_BIT == 1`).
    boa_gc::force_collect();

    let weak_a;
    let weak_b;
    {
        let a = JsObject::with_object_proto(context.intrinsics());
        let b = JsObject::with_object_proto(context.intrinsics());
        a.set(js_string!("v"), JsValue::new(101), false, &mut context)
            .unwrap();
        b.set(js_string!("v"), JsValue::new(202), false, &mut context)
            .unwrap();
        // Cycle between young objects stored only in old `arr`'s DenseElement storage.
        a.set(js_string!("peer"), b.clone(), false, &mut context)
            .unwrap();
        b.set(js_string!("peer"), a.clone(), false, &mut context)
            .unwrap();
        weak_a = WeakJsObject::new(&a);
        weak_b = WeakJsObject::new(&b);

        arr.set(0, a.clone(), false, &mut context).unwrap();
        assert!(
            arr.borrow_mut()
                .properties_mut()
                .push_dense_indexed(&b.into())
        );
    }

    // Churn young objects to force automatic minor collections.
    for i in 0..40_000 {
        let tmp = JsObject::with_object_proto(context.intrinsics());
        tmp.set(js_string!("x"), JsValue::new(i), false, &mut context)
            .unwrap();
    }

    assert!(
        weak_a.upgrade().is_some(),
        "arr[0] young object must survive minor GC"
    );
    assert!(
        weak_b.upgrade().is_some(),
        "arr[2] pushed young object must survive minor GC"
    );

    // Transition DenseElement -> HoleyElement -> DenseElement and verify edges stay intact.
    assert!(arr.delete_property_or_throw(1, &mut context).unwrap());
    boa_gc::force_collect();
    arr.set(1, JsValue::new(77), false, &mut context).unwrap();
    assert_eq!(
        arr.get(0, &mut context)
            .unwrap()
            .as_object()
            .unwrap()
            .get(js_string!("v"), &mut context)
            .unwrap()
            .as_i32(),
        Some(101)
    );

    // Pop and overwrite with non-GC-owned string, then detach and collect cycle.
    let popped = arr
        .borrow_mut()
        .properties_mut()
        .indexed_properties
        .pop_dense();
    assert!(popped.is_some());
    drop(popped);
    arr.set(
        0,
        JsValue::from(js_string!("replaced")),
        false,
        &mut context,
    )
    .unwrap();
    boa_gc::force_collect();
    assert!(
        weak_a.upgrade().is_none(),
        "detached cyclic a must be collected"
    );
    assert!(
        weak_b.upgrade().is_none(),
        "detached cyclic b must be collected"
    );
}

#[test]
fn uncounted_dense_elements_jit_push_pop_store_and_literal_fusion() {
    use crate::{Context, Source};

    let mut context = Context::default();
    let result = context
        .eval(Source::from_bytes(
            r#"
            function Box(v) {
                this.v = v;
            }
            var oldArr = [null, null, null];
            var stack = [];
            function churn(n) {
                var out = null;
                for (var i = 0; i < n; i++) {
                    out = { array: [0, 1, 2, 3], string: "s-" + i + "-end" };
                }
                return out;
            }
            function writeSlot(a, i, v) {
                a[i] = v;
            }
            function pushOne(a, v) {
                return a.push(v);
            }
            function popOne(a) {
                return a.pop();
            }
            // Warm up JIT paths and promote `oldArr` and `stack`.
            for (var round = 0; round < 80; round++) {
                var young0 = new Box(round);
                var young1 = new Box(round + 1000);
                var str = "k-" + round + "-tail";
                writeSlot(oldArr, 0, young0);
                writeSlot(oldArr, 1, (round & 1) ? str : young1);
                writeSlot(oldArr, 2, (round % 3 === 0) ? 42 : young0);
                pushOne(stack, young1);
                pushOne(stack, str);
                pushOne(stack, round);

                var dead = churn(400);
                if (dead.array[3] !== 3 || dead.string !== "s-399-end") {
                    throw new Error("bad fused literal");
                }
                if (oldArr[0].v !== round) {
                    throw new Error("lost oldArr[0] across minor GC");
                }
                if (round & 1) {
                    if (oldArr[1] !== str) throw new Error("corrupted oldArr[1] string");
                } else if (oldArr[1].v !== round + 1000) {
                    throw new Error("lost oldArr[1] young object");
                }
                var poppedNum = popOne(stack);
                var poppedStr = popOne(stack);
                var poppedObj = popOne(stack);
                if (poppedNum !== round || poppedStr !== str || poppedObj.v !== round + 1000) {
                    throw new Error("corrupted pop results");
                }
            }
            // Also exercise shift, truncate, and Symbol/BigInt writes over object slots.
            pushOne(oldArr, new Box(777));
            var shifted = oldArr.shift();
            writeSlot(oldArr, 0, Symbol("s"));
            writeSlot(oldArr, 1, 98765432109876543210n);
            oldArr.length = 2;
            shifted.v === 79 && oldArr.length === 2 && oldArr[1] === 98765432109876543210n;
            "#,
        ))
        .unwrap();
    assert_eq!(result.as_boolean(), Some(true));
    boa_gc::force_collect();
}

#[cfg(feature = "jit")]
#[test]
fn uncounted_list_rc_candidates_and_extra_counted_lifecycle() {
    use crate::{Context, JsValue, Source, js_string, object::WeakJsObject};

    let mut context = Context::default();
    context.enable_jit();

    // Create pure-tracing JIT objects (in `uncounted_young`) via hot constructor/literal paths,
    // return one to Rust (refcount 0 -> 1 -> enters `rc_candidates`), verify it survives both
    // minor and full collections, drops to 0 and re-acquires 0 -> 1, and transitions to
    // `extra_counted` when mutated via `borrow_mut` (attaching a holey/counted cycle) without
    // leaking.
    let make_pair = context
        .eval(Source::from_bytes(
            r#"
            function makePair(a, b) {
                return { left: a, right: b };
            }
            function makeCycle(v) {
                var a = makePair(v, null);
                var b = makePair(a, v);
                a.right = b;
                return a;
            }
            for (var i = 0; i < 600; i++) {
                makePair(i, i + 1);
                makeCycle(i);
            }
            makePair;
            "#,
        ))
        .unwrap()
        .as_object()
        .unwrap();

    // 1. Allocate a live child held only through an uncounted edge on an `rc_candidates` parent.
    let child = context
        .eval(Source::from_bytes("makePair(11, 22)"))
        .unwrap()
        .as_object()
        .unwrap();
    let weak_child = WeakJsObject::new(&child);
    let parent = make_pair
        .call(
            &JsValue::undefined(),
            &[child.clone().into(), 99.into()],
            &mut context,
        )
        .unwrap()
        .as_object()
        .unwrap();
    drop(child);

    // Promote to `uncounted_old` while `parent` is held only by a Rust handle (`rc_candidates`).
    boa_gc::force_collect();
    assert!(
        weak_child.upgrade().is_some(),
        "child reachable via uncounted edge from rc_candidates parent must survive full GC"
    );
    assert_eq!(
        parent
            .get(js_string!("left"), &mut context)
            .unwrap()
            .as_object()
            .unwrap()
            .get(js_string!("left"), &mut context)
            .unwrap()
            .as_i32(),
        Some(11)
    );

    // 2. Attach a counted `HoleyElements` cycle via `borrow_mut` (moving `parent` into
    // `extra_counted`), then drop the Rust handle and verify both collect cleanly.
    let weak_parent = WeakJsObject::new(&parent);
    parent
        .set(1_000_000u32, parent.clone(), false, &mut context)
        .unwrap();
    boa_gc::force_collect();
    assert!(weak_parent.upgrade().is_some());
    assert!(weak_child.upgrade().is_some());

    drop(parent);
    boa_gc::force_collect();
    assert!(
        weak_parent.upgrade().is_none(),
        "extra_counted cyclic object must be collected once unreachable"
    );
    assert!(
        weak_child.upgrade().is_none(),
        "uncounted child must be collected once parent dies"
    );
}
