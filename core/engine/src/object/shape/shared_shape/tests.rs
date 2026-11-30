use boa_gc::Gc;

use crate::{JsObject, JsSymbol, object::shape::slot::SlotAttributes, property::PropertyKey};

use super::{SharedShape, TransitionKey};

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
