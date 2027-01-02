use boa_gc::Gc;

use crate::{
    JsObject, JsSymbol,
    object::shape::{Shape, slot::SlotAttributes},
    property::PropertyKey,
};

use super::{SharedShape, TransitionKey, forward_transition::ForwardTransition};

#[test]
fn test_prune_property_on_counter_limit() {
    let shape = SharedShape::root();

    for i in 0..255 {
        assert_eq!(
            shape.forward_transitions().property_transitions_count(),
            (i, i as u8)
        );

        shape.insert_property_transition(TransitionKey {
            property_key: PropertyKey::Symbol(JsSymbol::new(None).unwrap()),
            attributes: SlotAttributes::all(),
        });
    }

    assert_eq!(
        shape.forward_transitions().property_transitions_count(),
        (255, 255)
    );

    boa_gc::force_collect();

    {
        shape.insert_property_transition(TransitionKey {
            property_key: PropertyKey::Symbol(JsSymbol::new(None).unwrap()),
            attributes: SlotAttributes::all(),
        });
    }

    assert_eq!(
        shape.forward_transitions().property_transitions_count(),
        (1, 0)
    );

    {
        shape.insert_property_transition(TransitionKey {
            property_key: PropertyKey::Symbol(JsSymbol::new(None).unwrap()),
            attributes: SlotAttributes::all(),
        });
    }

    assert_eq!(
        shape.forward_transitions().property_transitions_count(),
        (2, 1)
    );

    boa_gc::force_collect();

    assert_eq!(
        shape.forward_transitions().property_transitions_count(),
        (2, 1)
    );
}

#[test]
fn test_prune_prototype_on_counter_limit() {
    let shape = SharedShape::root();

    assert_eq!(
        shape.forward_transitions().prototype_transitions_count(),
        (0, 0)
    );

    // The prototypes stay alive, so no new prototype can reuse the address of an entry.
    let mut prototypes = Vec::new();

    for i in 0..255 {
        assert_eq!(
            shape.forward_transitions().prototype_transitions_count(),
            (i, i as u8)
        );

        let prototype = JsObject::with_null_proto();
        shape.change_prototype_transition(Some(prototype.clone()));
        prototypes.push(prototype);
    }

    boa_gc::force_collect();

    assert_eq!(
        shape.forward_transitions().prototype_transitions_count(),
        (255, 255)
    );

    {
        shape.change_prototype_transition(Some(JsObject::with_null_proto()));
    }

    assert_eq!(
        shape.forward_transitions().prototype_transitions_count(),
        (1, 0)
    );

    {
        shape.change_prototype_transition(Some(JsObject::with_null_proto()));
    }

    assert_eq!(
        shape.forward_transitions().prototype_transitions_count(),
        (2, 1)
    );

    boa_gc::force_collect();

    assert_eq!(
        shape.forward_transitions().prototype_transitions_count(),
        (2, 1)
    );
}

/// The map is keyed by the address of a prototype. The test plants an entry of another prototype
/// under that address, as if an object had been allocated at the address of a freed prototype.
/// The entry must not give the new prototype the shape of the old one.
#[test]
fn entry_of_another_prototype_never_matches() {
    let root = SharedShape::root();
    let old = JsObject::with_null_proto();
    let new = JsObject::with_null_proto();
    let old_shape = root.change_prototype_transition(Some(old.clone()));

    root.forward_transitions()
        .insert_prototype(&Some(new.clone()), &old_shape.inner);

    // The old shape is alive: the entry upgrades, but its prototype is not `new`.
    let new_shape = root.change_prototype_transition(Some(new.clone()));
    assert!(new_shape.has_prototype(&new));
    assert!(!Gc::ptr_eq(&new_shape.inner, &old_shape.inner));
    assert!(old_shape.has_prototype(&old));
}

/// As above, with an old shape and prototype that the collector freed.
#[test]
fn entry_of_a_freed_prototype_never_matches() {
    let root = SharedShape::root();
    let new = JsObject::with_null_proto();
    let (old_shape_inner, old_prototype) = {
        let old = JsObject::with_null_proto();
        let old_shape = root.change_prototype_transition(Some(old.clone()));
        root.forward_transitions()
            .insert_prototype(&Some(new.clone()), &old_shape.inner);
        (
            boa_gc::WeakGc::new(&old_shape.inner),
            boa_gc::WeakGc::new(old.inner()),
        )
    };
    boa_gc::force_collect();
    assert!(old_shape_inner.upgrade().is_none());
    assert!(old_prototype.upgrade().is_none());

    let new_shape = root.change_prototype_transition(Some(new.clone()));
    assert!(new_shape.has_prototype(&new));
    assert_eq!(new_shape.transition_count(), 1);
}

#[test]
fn a_replacement_prototype_releases_the_former_realm() {
    use crate::{
        Context,
        builtins::object::OrdinaryObject,
        tests::realm_free::{REALMS, counted_realm, live_realms},
    };

    REALMS.set((0, 0));
    let mut context = Context::default();
    for replacement in [None, Some(JsObject::with_null_proto())] {
        let (object, former_prototype) = {
            let realm = counted_realm(&mut context);
            let prototype = realm.intrinsics().constructors().object().prototype();
            let weak = prototype.downgrade();
            let object = JsObject::from_proto_and_data_with_shared_shape(
                context.root_shape(),
                prototype,
                OrdinaryObject,
            )
            .upcast();
            (object, weak)
        };
        boa_gc::force_collect();
        assert!(former_prototype.is_upgradable());
        assert_eq!(live_realms(), 1);

        {
            let original = object.borrow().shape().to_shared().unwrap();
            let transitioned = original.change_prototype_transition(replacement.clone());
            assert!(object.set_prototype(replacement.clone()));
            let object = object.borrow();
            assert!(
                object
                    .shape()
                    .with_shared(|actual| Gc::ptr_eq(&transitioned.inner, &actual.inner))
                    .unwrap()
            );
        }
        boa_gc::force_collect();
        assert!(!former_prototype.is_upgradable());
        assert_eq!(live_realms(), 0);
        assert_eq!(object.prototype(), replacement);
    }
}

#[test]
fn deleting_the_first_property_after_a_prototype_change_reuses_the_empty_shape() {
    let root = SharedShape::root();
    let original = root
        .change_prototype_transition(Some(JsObject::with_null_proto()))
        .insert_property_transition(TransitionKey {
            property_key: string_key("first"),
            attributes: SlotAttributes::WRITABLE | SlotAttributes::CONFIGURABLE,
        });
    let prototype = JsObject::with_null_proto();
    let expected = root.change_prototype_transition(Some(prototype.clone()));
    let removed = original
        .change_prototype_transition(Some(prototype))
        .remove_property_transition(&string_key("first"));

    assert!(Gc::ptr_eq(&removed.inner, &expected.inner));
}

#[test]
fn rebuilding_the_same_detached_prefix_reuses_its_transitions() {
    let root = SharedShape::root();
    let mut shape = root.change_prototype_transition(Some(JsObject::with_null_proto()));
    for field in ["first", "removed", "last"] {
        shape = shape.insert_property_transition(TransitionKey {
            property_key: string_key(field),
            attributes: SlotAttributes::WRITABLE | SlotAttributes::CONFIGURABLE,
        });
    }
    let changed = shape.change_prototype_transition(Some(JsObject::with_null_proto()));
    let first = changed.remove_property_transition(&string_key("removed"));
    let second = changed.remove_property_transition(&string_key("removed"));
    assert!(Gc::ptr_eq(&first.inner, &second.inner));
}

#[test]
fn replaying_a_detached_prefix_respects_the_property_transition_limit() {
    let root = SharedShape::root();
    let prototype = JsObject::with_null_proto();
    let target = root.change_prototype_transition(Some(prototype.clone()));
    let attributes = SlotAttributes::WRITABLE | SlotAttributes::CONFIGURABLE;
    let limit = ForwardTransition::property_limit(target.property_count());
    let cached: Vec<_> = (0..limit)
        .map(|index| {
            target
                .try_insert_property_transition(TransitionKey {
                    property_key: string_key(&format!("alternative{index}")),
                    attributes,
                })
                .unwrap()
        })
        .collect();
    let mut shape = root.change_prototype_transition(Some(JsObject::with_null_proto()));
    for field in ["first", "removed", "last"] {
        shape = shape.insert_property_transition(TransitionKey {
            property_key: string_key(field),
            attributes,
        });
    }

    let result = shape
        .change_prototype_transition(Some(prototype.clone()))
        .remove_property_transition(&string_key("removed"));
    assert!(result.has_prototype(&prototype));
    assert_eq!(result.property_count(), 2);
    assert_eq!(result.lookup(&string_key("first")).unwrap().index, 0);
    assert_eq!(result.lookup(&string_key("last")).unwrap().index, 1);
    assert_eq!(
        target.forward_transitions().property_transitions_count().0,
        cached.len()
    );
    drop(cached);
}

#[test]
fn detached_layout_keeps_slots_attributes_and_enumeration_order() {
    use crate::{Context, JsValue, Source};

    let mut context = Context::default();
    let object = context
        .eval(Source::from_bytes(
            r#"
            const marker = Symbol("marker");
            const oldPrototype = { inherited: "old" };
            const replacement = { inherited: "new" };
            const object = Object.create(oldPrototype, {
                hidden: { value: 10 },
                convert: {
                    get() { return this.after + 1; },
                    set(value) { this.after = value; },
                    configurable: true,
                    enumerable: true,
                },
                removed: { value: 20, configurable: true, enumerable: true },
                after: { value: 30, writable: true, configurable: true, enumerable: true },
                [marker]: { value: 50, configurable: true },
            });
            Object.setPrototypeOf(object, replacement);
            object.added = 60;
            object;
            "#,
        ))
        .unwrap()
        .as_object()
        .unwrap();
    assert!(object.borrow().shape().is_shared());

    let preserved = context
        .eval(Source::from_bytes(
            r#"
            delete object.removed;
            if ("removed" in object || object.convert !== 31 || object[marker] !== 50) {
                throw new Error("deleting a property disturbed the surviving slots");
            }
            object.convert = 35;
            Object.defineProperty(object, "convert", { value: 21 });
            if (object.after !== 35 || object.added !== 60) {
                throw new Error("shrinking an accessor disturbed the following slots");
            }
            Object.defineProperty(object, "after", {
                get() { return this.convert * 2; },
                set(value) { this.added = value; },
            });
            object.after = 77;
            const hidden = Object.getOwnPropertyDescriptor(object, "hidden");
            Object.getPrototypeOf(object) === replacement && object.inherited === "new"
                && hidden.value === 10 && !hidden.writable && !hidden.enumerable
                && !hidden.configurable
                && object.convert === 21 && object.after === 42 && object.added === 77
                && object[marker] === 50
                && Object.keys(object).join() === "convert,after,added"
                && Reflect.ownKeys(object).map(String).join()
                    === "hidden,convert,after,added,Symbol(marker)";
            "#,
        ))
        .unwrap();
    assert_eq!(preserved, JsValue::new(true));
    assert!(object.borrow().shape().is_shared());
}

fn string_key(name: &str) -> PropertyKey {
    crate::JsString::from(name).into()
}

fn attributes_of(shape: &SharedShape, name: &str) -> Option<SlotAttributes> {
    shape.lookup(&string_key(name)).map(|slot| slot.attributes)
}

#[test]
fn attribute_changes_share_the_property_table_and_keep_their_attributes() {
    let data = SlotAttributes::WRITABLE | SlotAttributes::ENUMERABLE | SlotAttributes::CONFIGURABLE;
    let hidden = SlotAttributes::WRITABLE | SlotAttributes::CONFIGURABLE;

    let mut built = SharedShape::root();
    for i in 0..40 {
        built = built.insert_property_transition(TransitionKey {
            property_key: string_key(&format!("p{i}")),
            attributes: data,
        });
    }

    let hide = |shape: &SharedShape, i: usize| {
        shape
            .change_attributes_transition(TransitionKey {
                property_key: string_key(&format!("p{i}")),
                attributes: hidden,
            })
            .shape
    };
    let mut shape = built.clone();
    for i in 0..40 {
        shape = hide(&shape, i);
        assert!(std::rc::Rc::ptr_eq(
            &shape.property_table().inner,
            &built.property_table().inner
        ));
    }

    // The same changes from the same shape lead to the same shape.
    let mut again = built.clone();
    for i in 0..40 {
        again = hide(&again, i);
    }
    assert_eq!(again.to_addr_usize(), shape.to_addr_usize());

    for i in 0..40 {
        assert_eq!(attributes_of(&shape, &format!("p{i}")), Some(hidden));
        assert_eq!(attributes_of(&built, &format!("p{i}")), Some(data));
    }

    // Later transitions keep the changed attributes.
    let added = shape.insert_property_transition(TransitionKey {
        property_key: string_key("x"),
        attributes: data,
    });
    let prototype = JsObject::with_null_proto();
    let moved = added.change_prototype_transition(Some(prototype));
    let removed = moved.remove_property_transition(&string_key("p5"));
    for shape in [&added, &moved, &removed] {
        assert_eq!(attributes_of(shape, "p0"), Some(hidden));
        assert_eq!(attributes_of(shape, "p39"), Some(hidden));
        assert_eq!(attributes_of(shape, "x"), Some(data));
    }
    assert_eq!(attributes_of(&moved, "p5"), Some(hidden));
    assert_eq!(attributes_of(&removed, "p5"), None);
    assert_eq!(attributes_of(&removed, "p6"), Some(hidden));

    let unique = removed.to_unique();
    assert_eq!(
        unique.lookup(&string_key("p6")).map(|slot| slot.attributes),
        Some(hidden)
    );
    assert_eq!(
        unique.lookup(&string_key("x")).map(|slot| slot.attributes),
        Some(data)
    );
}

#[test]
fn seal_and_freeze_take_one_shared_transition() {
    use crate::object::IntegrityLevel;

    let data = SlotAttributes::WRITABLE | SlotAttributes::ENUMERABLE | SlotAttributes::CONFIGURABLE;
    let accessor = SlotAttributes::GET | SlotAttributes::SET | SlotAttributes::CONFIGURABLE;
    let mut built = SharedShape::root();
    for i in 0..40 {
        built = built.insert_property_transition(TransitionKey {
            property_key: string_key(&format!("p{i}")),
            attributes: data,
        });
    }
    built = built.insert_property_transition(TransitionKey {
        property_key: string_key("g"),
        attributes: accessor,
    });

    let frozen = built.integrity_transition(IntegrityLevel::Frozen);
    assert_eq!(frozen.transition_count(), built.transition_count() + 1);
    assert_eq!(
        built
            .integrity_transition(IntegrityLevel::Frozen)
            .to_addr_usize(),
        frozen.to_addr_usize()
    );
    assert!(std::rc::Rc::ptr_eq(
        &frozen.property_table().inner,
        &built.property_table().inner
    ));
    assert_eq!(
        attributes_of(&frozen, "p0"),
        Some(SlotAttributes::ENUMERABLE)
    );
    assert_eq!(
        attributes_of(&frozen, "p39"),
        Some(SlotAttributes::ENUMERABLE)
    );
    assert_eq!(
        attributes_of(&frozen, "g"),
        Some(SlotAttributes::GET | SlotAttributes::SET)
    );

    let sealed = built.integrity_transition(IntegrityLevel::Sealed);
    assert_eq!(
        attributes_of(&sealed, "p3"),
        Some(SlotAttributes::WRITABLE | SlotAttributes::ENUMERABLE)
    );
    // Freezing a sealed shape changes only the writable flags, and a frozen shape stays.
    let sealed_then_frozen = sealed.integrity_transition(IntegrityLevel::Frozen);
    assert_eq!(
        attributes_of(&sealed_then_frozen, "p3"),
        Some(SlotAttributes::ENUMERABLE)
    );
    assert_eq!(
        frozen
            .integrity_transition(IntegrityLevel::Frozen)
            .to_addr_usize(),
        frozen.to_addr_usize()
    );
    assert_eq!(
        frozen
            .integrity_transition(IntegrityLevel::Sealed)
            .to_addr_usize(),
        frozen.to_addr_usize()
    );

    // The new shape keeps its attributes through later changes and in a unique copy.
    let moved = frozen.change_prototype_transition(Some(JsObject::with_null_proto()));
    assert_eq!(
        attributes_of(&moved, "p7"),
        Some(SlotAttributes::ENUMERABLE)
    );
    assert_eq!(
        moved
            .to_unique()
            .lookup(&string_key("p7"))
            .map(|slot| slot.attributes),
        Some(SlotAttributes::ENUMERABLE)
    );
}

#[test]
fn diverse_keys_keep_live_transitions_but_do_not_share_private_layouts() {
    use crate::object::shape::Shape;

    let parent = SharedShape::root();
    let append = |i| {
        let mut shape = Shape::from(parent.clone());
        shape.insert_property_transition(TransitionKey {
            property_key: crate::JsString::from(format!("key{i}")).into(),
            attributes: SlotAttributes::WRITABLE,
        });
        shape
    };
    let limit = ForwardTransition::property_limit(parent.property_count());
    let live: Vec<_> = (0..limit).map(append).collect();
    assert!(live.iter().all(Shape::is_shared));
    assert!(append(limit).is_unique());
    assert_eq!(append(0).to_addr_usize(), live[0].to_addr_usize());
    let mut first = append(limit + 1);
    let second = append(limit + 1);
    let extra = PropertyKey::from(crate::js_string!("extra"));
    first.insert_property_transition(TransitionKey {
        property_key: extra.clone(),
        attributes: SlotAttributes::WRITABLE,
    });
    assert!(first.lookup(&extra).is_some());
    assert!(second.lookup(&extra).is_none());
    assert_eq!(
        parent.forward_transitions().property_transitions_count().0,
        limit
    );

    drop(live);
    boa_gc::force_collect();
    assert!((0..256).any(|_| append(limit + 2).is_shared()));
}

#[test]
fn uncounted_shared_shape_on_old_object_survives_minor_and_full_gc_then_collects() {
    use super::WeakSharedShape;
    use crate::{Context, JsValue, builtins::object::OrdinaryObject};

    let mut ctx = Context::default();
    let proto = ctx.intrinsics().constructors().object().prototype();
    let obj = JsObject::from_proto_and_data_with_shared_shape(
        ctx.root_shape(),
        proto.clone(),
        OrdinaryObject,
    )
    .upcast();
    // Promote `obj` to the old generation first.
    boa_gc::force_collect();

    // Transition `obj` to a fresh SharedShape that has no external counted handles.
    let key = PropertyKey::from(crate::js_string!("uncounted_prop"));
    obj.create_data_property_or_throw(key.clone(), JsValue::new(42), &mut ctx)
        .expect("define property");
    let weak_shape = obj
        .borrow()
        .shape()
        .to_shared()
        .map(|s| WeakSharedShape::from(&s))
        .expect("shared shape");

    // Allocate young garbage to trigger minor collections while `obj` (old) holds only an
    // uncounted edge to the fresh SharedShape.
    for _ in 0..8_000 {
        drop(JsObject::from_proto_and_data_with_shared_shape(
            ctx.root_shape(),
            proto.clone(),
            OrdinaryObject,
        ));
    }
    assert!(weak_shape.is_upgradable());
    assert_eq!(
        obj.get(key.clone(), &mut ctx).expect("get"),
        JsValue::new(42)
    );

    // Full GC must keep the shape alive via Phase 2 marking from `obj`.
    boa_gc::force_collect();
    assert!(weak_shape.is_upgradable());
    assert_eq!(obj.get(key, &mut ctx).expect("get"), JsValue::new(42));

    // Dropping the last referencing object lets full GC sweep the unreachable SharedShape.
    drop(obj);
    boa_gc::force_collect();
    assert!(!weak_shape.is_upgradable());
}

#[test]
fn deleting_from_a_large_object_gives_it_a_shape_of_its_own() {
    let mut shape = Shape::from(SharedShape::root());
    for index in 0..200 {
        shape.insert_property_transition(TransitionKey {
            property_key: string_key(&format!("key{index}")),
            attributes: SlotAttributes::all(),
        });
    }
    let last = shape.remove_property_transition(&string_key("key199"));
    let first = shape.remove_property_transition(&string_key("key0"));
    assert!(last.is_shared());
    assert!(!first.is_shared());
    assert_eq!(first.lookup(&string_key("key0")), None);
    assert_eq!(
        first.lookup(&string_key("key1")).map(|slot| slot.index),
        Some(0)
    );
    assert_eq!(
        shape.lookup(&string_key("key0")).map(|slot| slot.index),
        Some(0)
    );
}

#[test]
fn large_native_object_preserves_shared_shape_across_gc_on_alloc() {
    use crate::{JsData, object::shape::RootShape, property::PropertyDescriptor};
    use boa_gc::{Finalize, Trace};

    #[derive(Debug, Trace, Finalize, JsData)]
    struct LargeEvent {
        #[unsafe_ignore_trace]
        _payload: [u64; 1024],
    }

    assert!(size_of::<LargeEvent>() >= 8192);
    let root = RootShape::default();
    let getter = JsObject::with_null_proto();
    let proto = JsObject::with_null_proto();

    // Populate `proto`'s SharedShape with a property transition so
    // `forward_transitions.properties` is heap-allocated, then drop the event
    // so only the unrooted shape transition chain remains.
    let seed = JsObject::from_proto_and_data_with_shared_shape(
        &root,
        proto.clone(),
        LargeEvent {
            _payload: [0; 1024],
        },
    )
    .upcast();
    seed.insert_property(
        string_key("isTrusted"),
        PropertyDescriptor::builder()
            .get(getter.clone())
            .set(crate::JsValue::undefined())
            .enumerable(true)
            .configurable(false)
            .build(),
    );
    let hold = root
        .shape()
        .forward_transitions()
        .get_prototype(&Some(proto.clone()))
        .and_then(|weak| weak.upgrade())
        .expect("S_proto should be cached on root");
    drop(seed);
    // Reclaim `S_isTrusted` while keeping `S_proto` alive with its populated
    // `forward_transitions.properties` map.
    boa_gc::force_collect();

    // Fill the heap past `major_threshold` while `hold` keeps `S_proto` alive
    // so `change_prototype_transition` hits the cache without allocating or
    // triggering GC early; dropping `hold` right before
    // `from_proto_and_data_with_shared_shape` leaves `S_proto` with
    // `ref_count == 0` when `alloc_boxed` triggers full GC.
    let mut kept = Vec::new();
    let major_threshold = 64 * 1024 * 1024;
    while boa_gc::stats().bytes_allocated <= major_threshold
        || boa_gc::stats().bytes_allocated <= boa_gc::stats().threshold
    {
        kept.push(Gc::new([0_u64; 1024]));
    }
    drop(hold);

    let collections_before = boa_gc::stats().collections;
    let event = JsObject::from_proto_and_data_with_shared_shape(
        &root,
        proto.clone(),
        LargeEvent {
            _payload: [0; 1024],
        },
    )
    .upcast();
    assert!(boa_gc::stats().collections > collections_before);
    // `event` must keep its prototype SharedShape live across the GC triggered
    // during `alloc_boxed`; if GC collected it prematurely, `root`'s weak
    // prototype transition was cleared and `event` now holds a dangling shape.
    assert!(
        root.shape()
            .forward_transitions()
            .get_prototype(&Some(proto.clone()))
            .and_then(|weak| weak.upgrade())
            .is_some(),
        "SharedShape was collected while constructing LargeEvent"
    );
    drop(kept);
    assert_eq!(event.prototype(), Some(proto.clone()));
    event.insert_property(
        string_key("isTrusted"),
        PropertyDescriptor::builder()
            .get(getter)
            .set(crate::JsValue::undefined())
            .enumerable(true)
            .configurable(false)
            .build(),
    );
    assert_eq!(event.prototype(), Some(proto));
}
