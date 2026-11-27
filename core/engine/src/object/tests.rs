use crate::{
    JsNativeErrorKind, JsObject, TestAction, builtins::object::OrdinaryObject,
    object::WeakJsObject, run_test_actions,
};
use indoc::indoc;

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
