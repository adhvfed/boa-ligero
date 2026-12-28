use boa_gc::Gc;
use boa_parser::Source;

use crate::{
    Context, JsObject, JsResult, JsValue,
    builtins::{OrdinaryObject, function::OrdinaryFunction},
    js_string,
    object::{
        ObjectInitializer, internal_methods::InternalMethodPropertyContext,
        shape::slot::SlotAttributes,
    },
    property::{Attribute, PropertyDescriptor, PropertyKey},
    vm::{CodeBlock, IndexedKind},
};

#[test]
fn named_cache_excludes_accessor_slots() {
    use super::InlineCache;
    use crate::object::shape::{Shape, slot::Slot};

    let cache = InlineCache::new(js_string!("callback"));
    let shape = Shape::default();
    cache.set(
        &shape,
        Slot {
            index: 0,
            attributes: SlotAttributes::FOUND | SlotAttributes::GET | SlotAttributes::SET,
        },
    );
    assert!(cache.get(&shape).is_none());
}

#[test]
fn named_data_probe_respects_exclusive_borrows_and_returns_owned_values() -> JsResult<()> {
    let context = &mut Context::default();
    let object = context
        .eval(Source::from_bytes("({ item: { value: 17 } })"))?
        .as_object()
        .expect("receiver");
    let name = js_string!("item");
    let cache = super::InlineCache::new(name.clone());
    let shape = object.borrow().shape().clone();
    let slot = shape.lookup(&name.clone().into()).expect("own property");
    cache.set(&shape, slot);

    {
        let _exclusive = object.borrow_mut();
        assert!(cache.read_named_data::<false>(&object).is_none());
        assert!(cache.read_named_data::<true>(&object).is_none());
    }
    let retained = cache
        .read_named_data::<false>(&object)
        .expect("cached object");
    object.set(name, 42, true, context)?;
    boa_gc::force_collect();
    assert_eq!(
        cache.read_named_data::<true>(&object),
        Some(JsValue::new(42))
    );
    assert_eq!(
        retained
            .as_object()
            .expect("original object")
            .get(js_string!("value"), context)?,
        JsValue::new(17)
    );
    Ok(())
}

#[test]
fn get_own_property_internal_method() {
    let context = &mut Context::default();

    let o = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());

    let property: PropertyKey = js_string!("prop").into();
    let value = 100;

    o.set(property.clone(), value, true, context)
        .expect("should not fail");

    let context = &mut InternalMethodPropertyContext::new(context);

    assert_eq!(context.slot().index, 0);
    assert_eq!(context.slot().attributes, SlotAttributes::empty());

    o.__get_own_property__(&property, context)
        .expect("should not fail");

    assert!(
        !context.slot().in_prototype(),
        "Since it's an owned property, the prototype bit should not be set"
    );

    assert!(
        context.slot().is_cacheable(),
        "Since it's an owned property, this should be cacheable"
    );

    let shape = o.borrow().shape().clone();

    let slot = shape.lookup(&property);

    assert!(slot.is_some(), "the property should be found in the object");

    let slot = slot.expect("the property should be found in the object");

    assert_eq!(context.slot().index, slot.index);
}

#[test]
fn get_internal_method() {
    let context = &mut Context::default();

    let o = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());

    let property: PropertyKey = js_string!("prop").into();
    let value = 100;

    o.set(property.clone(), value, true, context)
        .expect("should not fail");

    let context = &mut InternalMethodPropertyContext::new(context);

    assert_eq!(context.slot().index, 0);
    assert_eq!(context.slot().attributes, SlotAttributes::empty());

    o.__get__(&property, o.clone().into(), context)
        .expect("should not fail");

    assert!(
        !context.slot().in_prototype(),
        "Since it's an owned property, the prototype bit should not be set"
    );

    assert!(
        context.slot().is_cacheable(),
        "Since it's an owned property, this should be cacheable"
    );

    let shape = o.borrow().shape().clone();

    let slot = shape.lookup(&property);

    assert!(slot.is_some(), "the property should be found in the object");

    let slot = slot.expect("the property should be found in the object");

    assert_eq!(context.slot().index, slot.index);
}

#[test]
fn get_internal_method_in_prototype() {
    let context = &mut Context::default();

    let o = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());

    let property: PropertyKey = js_string!("prop").into();
    let value = 100;

    let prototype = context.intrinsics().constructors().object().prototype();

    prototype
        .set(property.clone(), value, true, context)
        .expect("should not fail");

    let context = &mut InternalMethodPropertyContext::new(context);

    assert_eq!(context.slot().index, 0);
    assert_eq!(context.slot().attributes, SlotAttributes::empty());

    o.__get__(&property, o.clone().into(), context)
        .expect("should not fail");

    assert!(
        context.slot().in_prototype(),
        "Since it's an prototype property, the prototype bit should not be set"
    );

    assert!(
        context.slot().is_cacheable(),
        "Since it's an prototype property, this should be cacheable"
    );

    let shape = prototype.borrow().shape().clone();

    let slot = shape.lookup(&property);

    assert!(slot.is_some(), "the property should be found in the object");

    let slot = slot.expect("the property should be found in the object");

    assert_eq!(context.slot().index, slot.index);
}

#[test]
fn define_own_property_internal_method_non_existent_property() {
    let context = &mut Context::default();

    let o = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());

    let property: PropertyKey = js_string!("prop").into();
    let value = 100;

    o.set(property.clone(), value, true, context)
        .expect("should not fail");

    let context = &mut InternalMethodPropertyContext::new(context);

    assert_eq!(context.slot().index, 0);
    assert_eq!(context.slot().attributes, SlotAttributes::empty());

    o.__define_own_property__(
        &property,
        PropertyDescriptor::builder()
            .value(value)
            .writable(true)
            .configurable(true)
            .enumerable(true)
            .build(),
        context,
    )
    .expect("should not fail");

    assert!(
        !context.slot().in_prototype(),
        "Since it's an owned property, the prototype bit should not be set"
    );

    assert!(
        context.slot().is_cacheable(),
        "Since it's an owned property, this should be cacheable"
    );

    let shape = o.borrow().shape().clone();

    let slot = shape.lookup(&property);

    assert!(slot.is_some(), "the property should be found in the object");

    let slot = slot.expect("the property should be found in the object");

    assert_eq!(context.slot().index, slot.index);
}

#[test]
fn define_own_property_internal_method_existing_property_property() {
    let context = &mut Context::default();

    let o = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());

    let property: PropertyKey = js_string!("prop").into();
    let value = 100;

    o.set(property.clone(), value, true, context)
        .expect("should not fail");

    o.__define_own_property__(
        &property,
        PropertyDescriptor::builder()
            .value(value)
            .writable(true)
            .configurable(true)
            .enumerable(true)
            .build(),
        &mut context.into(),
    )
    .expect("should not fail");

    let context = &mut InternalMethodPropertyContext::new(context);

    assert_eq!(context.slot().index, 0);
    assert_eq!(context.slot().attributes, SlotAttributes::empty());

    o.__define_own_property__(
        &property,
        PropertyDescriptor::builder()
            .value(value + 100)
            .writable(true)
            .configurable(true)
            .enumerable(true)
            .build(),
        context,
    )
    .expect("should not fail");

    assert!(
        !context.slot().in_prototype(),
        "Since it's an owned property, the prototype bit should not be set"
    );

    assert!(
        context.slot().is_cacheable(),
        "Since it's an owned property, this should be cacheable"
    );

    let shape = o.borrow().shape().clone();

    let slot = shape.lookup(&property);

    assert!(slot.is_some(), "the property should be found in the object");

    let slot = slot.expect("the property should be found in the object");

    assert_eq!(context.slot().index, slot.index);
}

#[test]
fn set_internal_method() {
    let context = &mut Context::default();

    let o = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());

    let property: PropertyKey = js_string!("prop").into();
    let value = 100;

    o.set(property.clone(), value, true, context)
        .expect("should not fail");

    let context = &mut InternalMethodPropertyContext::new(context);

    assert_eq!(context.slot().index, 0);
    assert_eq!(context.slot().attributes, SlotAttributes::empty());

    o.__set__(property.clone(), value.into(), o.clone().into(), context)
        .expect("should not fail");

    assert!(
        !context.slot().in_prototype(),
        "Since it's an owned property, the prototype bit should not be set"
    );

    assert!(
        context.slot().is_cacheable(),
        "Since it's an owned property, this should be cacheable"
    );

    let shape = o.borrow().shape().clone();

    let slot = shape.lookup(&property);

    assert!(slot.is_some(), "the property should be found in the object");

    let slot = slot.expect("the property should be found in the object");

    assert_eq!(context.slot().index, slot.index);
}

fn get_codeblock(value: &JsValue, context: &mut Context) -> Option<(JsObject, Gc<CodeBlock>)> {
    let object = value.as_object()?.clone();
    if !object.is::<OrdinaryFunction>() {
        return None;
    }
    let code = OrdinaryFunction::compile(&object, context);

    Some((object, code))
}

#[test]
fn snapshot_instantiation_defers_feedback_and_keeps_it_local() -> JsResult<()> {
    let snapshot =
        crate::CompiledScript::parse(Source::from_bytes("(function (o) { return o.item; })"))?;
    let context = &mut Context::default();
    let first = snapshot.evaluate(context)?;
    let second = snapshot.evaluate(context)?;
    let (first, first_code) = get_codeblock(&first, context).unwrap();
    let (second, second_code) = get_codeblock(&second, context).unwrap();

    for code in [&first_code, &second_code] {
        assert_eq!(code.ic.names(), &[js_string!("item")]);
        assert_eq!(code.ic.len(), 1);
        assert!(!code.ic.is_empty());
        assert!(code.ic.sites.get().is_none());
    }

    let value = context.eval(Source::from_bytes("({item: 42})"))?;
    let result = first.call(&JsValue::undefined(), std::slice::from_ref(&value), context)?;
    assert_eq!(result, JsValue::from(42));
    assert_eq!(
        first_code.ic.sites.get().unwrap()[0].entries.borrow().len(),
        1
    );
    assert!(second_code.ic.sites.get().is_none());
    boa_gc::force_collect();
    let result = second.call(&JsValue::undefined(), &[value], context)?;
    assert_eq!(result, JsValue::from(42));
    assert_ne!(first_code.ic.as_ptr(), second_code.ic.as_ptr());
    Ok(())
}

#[test]
fn set_property_by_name_set_inline_cache_on_property_load() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes("(function (o) { return o.test; })"))?;
    let (function, code) = get_codeblock(&function, context).unwrap();

    assert_eq!(code.ic.len(), 1);
    assert_eq!(code.ic[0].entries.borrow().len(), 0);

    let o = ObjectInitializer::new(context)
        .property(js_string!("test"), 0, Attribute::all())
        .build();
    let o_shape = o.borrow().shape().clone();

    function.call(&JsValue::undefined(), &[o.clone().into()], context)?;

    assert_eq!(code.ic[0].entries.borrow().len(), 1);
    assert_eq!(
        code.ic[0].entries.borrow()[0]
            .shape
            .upgrade()
            .unwrap()
            .to_addr_usize(),
        o_shape.to_addr_usize()
    );

    Ok(())
}

#[test]
fn get_property_by_name_set_inline_cache_on_property_load() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes("(function (o) { o.test = 30; })"))?;
    let (function, code) = get_codeblock(&function, context).unwrap();

    assert_eq!(code.ic.len(), 1);
    assert_eq!(code.ic[0].entries.borrow().len(), 0);

    let o = ObjectInitializer::new(context)
        .property(js_string!("test"), 0, Attribute::all())
        .build();
    let o_shape = o.borrow().shape().clone();

    function.call(&JsValue::undefined(), &[o.clone().into()], context)?;

    assert_eq!(code.ic[0].entries.borrow().len(), 1);
    assert_eq!(
        code.ic[0].entries.borrow()[0]
            .shape
            .upgrade()
            .unwrap()
            .to_addr_usize(),
        o_shape.to_addr_usize()
    );

    Ok(())
}

#[test]
fn named_write_cache_adds_properties_on_the_shared_transition() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes(
        "(function (object, value) { object.field = value; })",
    ))?;
    let (function, code) = get_codeblock(&function, context).unwrap();
    let template = context.intrinsics().templates().ordinary_object();
    let first = template.create(OrdinaryObject, Vec::new());
    let second = template.create(OrdinaryObject, Vec::new());

    function.call(
        &JsValue::undefined(),
        &[first.clone().into(), 1.into()],
        context,
    )?;
    let destination = code.ic[0]
        .transition
        .borrow()
        .as_ref()
        .and_then(|entry| entry.destination(&second.borrow()))
        .expect("the first assignment must seed the addition cache");
    function.call(
        &JsValue::undefined(),
        &[second.clone().into(), 2.into()],
        context,
    )?;

    assert_eq!(
        second.borrow().shape().to_addr_usize(),
        destination.to_addr_usize()
    );
    assert_eq!(second.get(js_string!("field"), context)?, 2.into());
    Ok(())
}

#[test]
fn array_named_writes_cache_fields_and_preserve_length() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes(
        "(function (array, value) { array.field = value; })",
    ))?;
    let (function, code) = get_codeblock(&function, context).unwrap();
    let first = context.eval(Source::from_bytes("[]"))?;
    let second = context.eval(Source::from_bytes("[]"))?;
    let array = second.as_object().expect("array");
    function.call(&JsValue::undefined(), &[first, 1.into()], context)?;
    let destination = code.ic[0]
        .transition
        .borrow()
        .as_ref()
        .and_then(|entry| entry.destination(&array.borrow()))
        .expect("a named array field should seed a transition");
    for value in [2, 3] {
        function.call(
            &JsValue::undefined(),
            &[second.clone(), value.into()],
            context,
        )?;
        assert_eq!(
            array.borrow().shape().to_addr_usize(),
            destination.to_addr_usize()
        );
        assert_eq!(array.get(js_string!("field"), context)?, value.into());
        assert_eq!(array.get(js_string!("length"), context)?, 0.into());
    }

    for (name, cacheable) in [
        ("length", false),
        ("0", false),
        ("4294967294", false),
        ("01", true),
        ("4294967295", true),
        ("", true),
    ] {
        assert_eq!(
            array.can_cache_named_write(&js_string!(name)),
            cacheable,
            "{name}"
        );
    }
    Ok(())
}

#[test]
fn named_write_cache_falls_back_when_an_embedder_borrows_the_target() -> JsResult<()> {
    let context = &mut Context::default();
    let target = context
        .eval(Source::from_bytes(
            "var observed; ({ set field(value) { observed = value; } })",
        ))?
        .as_object()
        .expect("setter target must be an object");
    let write = context
        .eval(Source::from_bytes(
            "(function (object) { object.field = 42; })",
        ))?
        .as_object()
        .expect("write must be a function");

    let shared_borrow = target.borrow();
    write.call(&JsValue::undefined(), &[target.clone().into()], context)?;
    drop(shared_borrow);

    assert_eq!(context.eval(Source::from_bytes("observed"))?, 42.into());
    Ok(())
}

#[test]
fn named_write_cache_preserves_prototype_and_receiver_semantics() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        function write(object, value) { "use strict"; object.field = value; }
        function isTypeError(object) {
            try { write(object, 9); } catch (e) { return e instanceof TypeError; }
            return false;
        }

        const prototype = {};
        const first = Object.create(prototype);
        const second = Object.create(prototype);
        write(first, 1);
        write(second, 2);
        write(second, 3);
        const descriptor = Object.getOwnPropertyDescriptor(second, "field");
        const values = [first.field, second.field, descriptor.writable,
                        descriptor.enumerable, descriptor.configurable];
        values.push(isTypeError(Object.preventExtensions(Object.create(prototype))));
        Object.freeze(second);
        values.push(isTypeError(second), second.field);

        let observed = 0;
        Object.defineProperty(Object.prototype, "field", {
            set(value) { observed += value; },
            configurable: true,
        });
        const inherited = Object.create(prototype);
        write(inherited, 4);
        values.push(observed, Object.hasOwn(inherited, "field"));
        delete Object.prototype.field;

        Object.defineProperty(prototype, "field", { value: 5, writable: false });
        values.push(isTypeError(Object.create(prototype)));

        const proxy = new Proxy(Object.create(null), {
            set(target, key, value) { observed += value; return true; }
        });
        write(proxy, 6);
        values.push(observed, Object.hasOwn(proxy, "field"));

        class Parent {}
        Parent.prototype.field = 7;
        class Child extends Parent {
            write(value) { super.field = value; }
        }
        const child = new Child();
        child.write(8);
        child.write(9);
        values.push(child.field, Parent.prototype.field);

        function resize(object) { object.length = 1; }
        const ordinary = { length: 3 };
        resize(ordinary);
        const array = [1, 2, 3];
        resize(array);
        values.push(ordinary.length, array.length, Object.hasOwn(array, 1));
        values.join(",");
        "#,
    ))?;

    assert_eq!(
        result,
        js_string!("1,3,true,true,true,true,true,3,4,false,true,10,false,9,7,1,1,false").into()
    );
    Ok(())
}

#[test]
fn inherited_property_cache_misses_after_prototype_shape_changes() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        function cachedUnshift() {
            const values = [];
            values.unshift("ok");
            return values[0];
        }

        const before = cachedUnshift();
        delete Array.prototype.sort;
        Object.defineProperty(Array.prototype, "sort", {
            value() { return this; },
            writable: true,
            configurable: true,
        });
        const after = cachedUnshift();
        before + "/" + after;
        "#,
    ))?;

    assert_eq!(result, js_string!("ok/ok").into());
    Ok(())
}

#[test]
fn inherited_cache_respects_own_properties_added_to_a_unique_shape() -> JsResult<()> {
    let context = &mut Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();

    let prototype = JsObject::with_null_proto();
    let key = js_string!("inheritedValue");
    prototype.set(key.clone(), 1, true, context)?;
    let receiver = JsObject::from_proto_and_data(prototype, OrdinaryObject);
    assert!(receiver.borrow().shape().is_unique());

    let reader = context
        .eval(Source::from_bytes("(receiver => receiver.inheritedValue)"))?
        .as_object()
        .expect("reader must be callable");
    let args = [JsValue::from(receiver.clone())];
    let this = JsValue::undefined();
    assert_eq!(reader.call(&this, &args, context)?, JsValue::from(1));

    receiver.set(key, 2, true, context)?;
    assert_eq!(reader.call(&this, &args, context)?, JsValue::from(2));
    Ok(())
}

#[test]
fn property_read_cache_handles_accessors_proxies_and_changed_slots() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        function read(object) { return object.value; }
        const prototype = { first: 0, value: 1 };
        const object = Object.create(prototype);
        const values = [read(object), read(object)];

        delete prototype.first;
        values.push(read(object), read(object));
        Object.defineProperty(prototype, "value", {
            get() { return this.marker; },
            configurable: true,
        });
        object.marker = 2;
        values.push(read(object), read(object));

        Object.setPrototypeOf(object, { value: 3 });
        values.push(read(object), read(object));
        values.push(read(new Proxy(object, { get() { return 4; } })));

        const own = { first: 0, value: 5 };
        values.push(read(own), read(own));
        delete own.first;
        values.push(read(own), read(own));
        values.join(",");
        "#,
    ))?;

    assert_eq!(result, js_string!("1,1,1,1,2,2,3,3,4,5,5,5,5").into());
    Ok(())
}

#[test]
fn getter_that_redefines_itself_can_be_read_again() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        function defineLazy(object, key, getter) {
            Object.defineProperty(object, key, {
                get() {
                    const value = getter();
                    object[key] = value;
                    return value;
                },
                set(value) {
                    Object.defineProperty(object, key, { value });
                },
                configurable: true,
            });
        }

        function schema(shape) {
            const definition = {
                get shape() {
                    Object.defineProperty(this, "shape", {
                        value: { ...shape },
                        enumerable: true,
                        configurable: true,
                    });
                    return this.shape;
                },
            };
            const instance = { definition };
            defineLazy(instance, "shape", () => definition.shape);
            instance.clone = () => ({ ...definition });
            return instance;
        }

        const params = schema({ value: "string" });
        const notification = schema({ params: params.clone() });
        Object.keys(notification.shape).join(",") + "|" +
            Object.keys(params.shape).join(",");
        "#,
    ))?;

    assert_eq!(result, js_string!("params|value").into());
    Ok(())
}

#[test]
fn test_polymorphic_inline_cache() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes("(function (o) { return o.test; })"))?;
    let (function, code) = get_codeblock(&function, context).unwrap();

    assert_eq!(code.ic.len(), 1);
    assert_eq!(code.ic[0].entries.borrow().len(), 0);
    assert!(!code.ic[0].megamorphic.get());

    let shapes = vec![
        ObjectInitializer::new(context)
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("a"), 2, Attribute::all())
            .property(js_string!("test"), 3, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("b"), 4, Attribute::all())
            .property(js_string!("test"), 5, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("c"), 6, Attribute::all())
            .property(js_string!("test"), 7, Attribute::all())
            .build(),
    ];

    for o in &shapes {
        function.call(&JsValue::undefined(), &[o.clone().into()], context)?;
    }

    assert_eq!(code.ic[0].entries.borrow().len(), 4);
    assert!(!code.ic[0].megamorphic.get());

    for (object, expected) in shapes.iter().zip([1, 3, 5, 7]).rev() {
        let value = function.call(&JsValue::undefined(), &[object.clone().into()], context)?;
        assert_eq!(value, JsValue::from(expected));
    }
    assert!(
        code.ic[0].entries.borrow()[0]
            .shape
            .points_to(shapes[0].borrow().shape())
    );

    Ok(())
}

#[test]
fn test_megamorphic_inline_cache() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes("(function (o) { return o.test; })"))?;
    let (function, code) = get_codeblock(&function, context).unwrap();

    let shapes = vec![
        ObjectInitializer::new(context)
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("a"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("b"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("c"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("d"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("e"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
        ObjectInitializer::new(context)
            .property(js_string!("f"), 1, Attribute::all())
            .property(js_string!("test"), 1, Attribute::all())
            .build(),
    ];

    for o in &shapes {
        function.call(&JsValue::undefined(), &[o.clone().into()], context)?;
    }

    assert_eq!(code.ic[0].entries.borrow().len(), 0);
    assert!(code.ic[0].megamorphic.get());

    // Regression check: repeated miss should remain empty
    let o8 = ObjectInitializer::new(context)
        .property(js_string!("g"), 1, Attribute::all())
        .property(js_string!("test"), 1, Attribute::all())
        .build();
    function.call(&JsValue::undefined(), &[o8.clone().into()], context)?;
    assert_eq!(code.ic[0].entries.borrow().len(), 0);
    assert!(code.ic[0].megamorphic.get());

    Ok(())
}

// ---------------------------------------------------------------------------
// Element-access IC tests
// ---------------------------------------------------------------------------

/// Dense-array reads supply storage feedback to an available native tier.
#[test]
fn element_ic_get_dense_array_seeds_and_hits() -> JsResult<()> {
    let context = &mut Context::default();
    // A function that reads `arr[i]`. The compiler emits one `GetPropertyByValue`
    // instruction, so `element_ic` will have exactly one entry.
    let function = context.eval(Source::from_bytes("(function (arr, i) { return arr[i]; })"))?;
    let (function, code) = get_codeblock(&function, context).unwrap();

    assert_eq!(code.element_ic.len(), 1);
    // Before any call: IC is unseeded.
    assert!(code.element_ic[0].indexed_kind().is_none());

    // Read an own dense element.
    let arr: JsValue = context.eval(Source::from_bytes("[1, 2, 3]"))?;
    let result = function.call(
        &JsValue::undefined(),
        &[arr.clone(), JsValue::from(1_i32)],
        context,
    )?;
    assert_eq!(result, JsValue::from(2_i32));
    let expected_kind = context
        .collects_jit_feedback()
        .then_some(IndexedKind::DenseI32);
    assert_eq!(code.element_ic[0].indexed_kind(), expected_kind);

    // A second read returns the value at the new index.
    let result = function.call(
        &JsValue::undefined(),
        &[arr.clone(), JsValue::from(0_i32)],
        context,
    )?;
    assert_eq!(result, JsValue::from(1_i32));

    Ok(())
}

/// An out-of-bounds read returns undefined whether element feedback is enabled.
#[test]
fn element_ic_get_out_of_bounds_returns_undefined() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes("(function (arr, i) { return arr[i]; })"))?;
    let (function, code) = get_codeblock(&function, context).unwrap();

    // Warm the IC with an in-bounds access.
    let arr: JsValue = context.eval(Source::from_bytes("[10, 20]"))?;
    drop(function.call(
        &JsValue::undefined(),
        &[arr.clone(), JsValue::from(0_i32)],
        context,
    )?);
    assert_eq!(
        code.element_ic[0].indexed_kind().is_some(),
        context.collects_jit_feedback()
    );

    // An out-of-bounds read falls through to ordinary lookup.
    let result = function.call(
        &JsValue::undefined(),
        &[arr.clone(), JsValue::from(99_i32)],
        context,
    )?;
    assert!(result.is_undefined());

    Ok(())
}

/// Polymorphic site: two different array shapes (e.g. i32 then f64 elements).
/// The IC stays monomorphic (last-write-wins) but both shapes must produce
/// correct results via the slow path on a miss.
#[test]
fn element_ic_get_shape_miss_falls_back_to_slow_path() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes("(function (arr, i) { return arr[i]; })"))?;
    let (function, _code) = get_codeblock(&function, context).unwrap();

    // Integer array.
    let int_arr: JsValue = context.eval(Source::from_bytes("[1, 2, 3]"))?;
    let r = function.call(
        &JsValue::undefined(),
        &[int_arr.clone(), JsValue::from(2_i32)],
        context,
    )?;
    assert_eq!(r, JsValue::from(3_i32));

    // Float array (different `indexed_properties` storage kind, different shape
    // for freshly-created arrays? Actually same shape, but `DenseF64` kind):
    // Even if shape matches, `get_dense_property` returns an f64 — verify value.
    let float_arr: JsValue = context.eval(Source::from_bytes("[1.5, 2.5]"))?;
    let r = function.call(
        &JsValue::undefined(),
        &[float_arr.clone(), JsValue::from(0_i32)],
        context,
    )?;
    // Should be 1.5 (f64), not truncated.
    assert!((r.as_number().unwrap() - 1.5).abs() < f64::EPSILON);

    Ok(())
}

/// Ordinary non-array receivers participate in the indexed-data fast path.
#[test]
fn element_ic_get_non_array_receiver_works() -> JsResult<()> {
    let context = &mut Context::default();
    // This tests an object with numeric string keys — should use generic lookup.
    let function = context.eval(Source::from_bytes("(function (obj, i) { return obj[i]; })"))?;
    let (function, _code) = get_codeblock(&function, context).unwrap();

    let obj = ObjectInitializer::new(context)
        .property(js_string!("0"), js_string!("hello"), Attribute::all())
        .property(js_string!("1"), js_string!("world"), Attribute::all())
        .build();

    let r = function.call(
        &JsValue::undefined(),
        &[obj.into(), JsValue::from(0_i32)],
        context,
    )?;
    assert_eq!(r.as_string().unwrap(), js_string!("hello"));

    Ok(())
}

/// Readonly indexed data uses sparse descriptor storage. It can seed the read
/// IC, but replacing an index with an accessor must still deopt and call it.
#[test]
fn element_ic_get_sparse_data_deopts_for_accessor() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes("(function (obj, i) { return obj[i]; })"))?;
    let (function, code) = get_codeblock(&function, context).unwrap();
    let object = context.eval(Source::from_bytes(
        "Object.defineProperties({}, {\
           0: { value: 10, configurable: true },\
           1: { value: 20, configurable: true }\
         })",
    ))?;

    let first = function.call(
        &JsValue::undefined(),
        &[object.clone(), JsValue::from(0_i32)],
        context,
    )?;
    assert_eq!(first, JsValue::from(10_i32));
    assert_eq!(
        code.element_ic[0].indexed_kind(),
        Some(IndexedKind::SparseData)
    );

    context
        .global_object()
        .set(js_string!("sparseTarget"), object.clone(), false, context)?;
    context.eval(Source::from_bytes(
        "globalThis.accessorReads = 0;\
         Object.defineProperty(sparseTarget, 1, { configurable: true,\
           get() { accessorReads++; return 30; }\
         });",
    ))?;
    let second = function.call(
        &JsValue::undefined(),
        &[object, JsValue::from(1_i32)],
        context,
    )?;
    assert_eq!(second, JsValue::from(30_i32));
    assert_eq!(
        context.eval(Source::from_bytes("accessorReads"))?,
        JsValue::from(1_i32)
    );

    Ok(())
}

/// Dense-array set: IC seeds and subsequent sets use the fast path.
#[test]
fn element_ic_set_dense_array_seeds_and_hits() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes(
        "(function (arr, i, v) { arr[i] = v; return arr[i]; })",
    ))?;
    let (function, _code) = get_codeblock(&function, context).unwrap();

    let arr: JsValue = context.eval(Source::from_bytes("[0, 0, 0]"))?;

    // First call: slow path for both get and set; IC is seeded.
    let r = function.call(
        &JsValue::undefined(),
        &[arr.clone(), JsValue::from(1_i32), JsValue::from(42_i32)],
        context,
    )?;
    assert_eq!(r, JsValue::from(42_i32));

    // Second call: IC fast path for set, then get.
    let r = function.call(
        &JsValue::undefined(),
        &[arr.clone(), JsValue::from(2_i32), JsValue::from(99_i32)],
        context,
    )?;
    assert_eq!(r, JsValue::from(99_i32));

    Ok(())
}

/// Shape change mid-loop: after adding a named property to an array the shape
/// changes and the IC must deopt correctly (not return the wrong value).
#[test]
fn element_ic_get_shape_change_mid_loop_correct() -> JsResult<()> {
    let context = &mut Context::default();
    // JS that reads arr[i], then adds a property (shape change), then reads again.
    let result = context.eval(Source::from_bytes(
        r"
        var arr = [10, 20, 30];
        var sum = 0;
        for (var i = 0; i < arr.length; i++) {
            sum += arr[i];
            if (i === 1) { arr.extra = true; } // shape change
        }
        sum
        ",
    ))?;
    // 10 + 20 + 30 = 60, regardless of shape change.
    assert_eq!(result, JsValue::from(60_i32));

    Ok(())
}

/// Sparse array: the IC must not return stale dense data when the array
/// transitions from dense to sparse storage.
#[test]
fn element_ic_get_sparse_array_correct() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r"
        var arr = [1, 2, 3];
        var r0 = arr[0]; // seeds IC as DenseI32
        // Creating a hole forces a dense→sparse transition.
        arr[100] = 999;
        // arr[1] is still 2, but storage may be sparse now.
        var r1 = arr[1];
        r0 + r1
        ",
    ))?;
    // 1 + 2 = 3.
    assert_eq!(result, JsValue::from(3_i32));

    Ok(())
}

#[test]
fn megamorphic_reads_match_the_generic_lookup() {
    let mut context = Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();
    let script = r#"
        function read(object) { return object.target; }
        const shared = { target: "proto" };
        const grand = Object.create(shared);
        const accessor = Object.create({ get target() { return "getter:" + this.own; } });
        const shapes = [];
        for (let i = 0; i < 9; i++) {
            const object = Object.create(i % 2 ? shared : grand);
            object["key" + i] = i;
            shapes.push(object);
        }
        // The site has seen more shapes than the cache holds.
        const warm = shapes.map(read).join();
        accessor.own = "a";
        const withProxy = new Proxy(shapes[0], { get: (t, k, r) => "proxy:" + String(k) });
        const inherited = Object.create(withProxy);
        const results = [
            warm,
            read(accessor),
            read(withProxy),
            read(inherited),
            read(Object.create(null)),
            read("text"),
            read(Object.assign(Object.create(shared), { target: "own" })),
        ];
        // Shadow, delete and redefine on the shared prototype.
        shared.target = "changed";
        results.push(read(shapes[1]));
        delete shared.target;
        results.push(String(read(shapes[1])));
        Object.defineProperty(shared, "target", { get() { return "late getter"; }, configurable: true });
        results.push(read(shapes[1]));
        results.join("|")
    "#;
    let value = context
        .eval(Source::from_bytes(script))
        .expect("script runs");
    assert_eq!(
        value,
        JsValue::from(js_string!(
            "proto,proto,proto,proto,proto,proto,proto,proto,proto|getter:a|proxy:target|proxy:target|||own|changed|undefined|late getter"
        ))
    );
}

#[test]
fn second_prototype_property_reads_follow_every_layout_change() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        function read(object) { return object.value; }
        function call(object) { return object.method(); }
        function Base() {}
        Base.prototype.value = 1;
        Base.prototype.method = function () { return "base" + this.tag; };
        function Middle() {}
        Middle.prototype = Object.create(Base.prototype);
        function Leaf() { this.tag = "!"; }
        Leaf.prototype = Object.create(Middle.prototype);
        const leaf = new Leaf();
        const values = [];
        for (let i = 0; i < 4; i++) values.push(read(leaf), call(leaf));

        // The value changes in place, then the holder gains an accessor.
        Base.prototype.value = 2;
        values.push(read(leaf));
        Object.defineProperty(Base.prototype, "value", {
            get() { return "get" + this.tag; },
            configurable: true,
        });
        values.push(read(leaf));
        Object.defineProperty(Base.prototype, "value", {
            value: 3, writable: true, configurable: true,
        });
        values.push(read(leaf), read(leaf));

        // A closer owner hides the holder, then disappears.
        Middle.prototype.value = 4;
        values.push(read(leaf), read(leaf));
        delete Middle.prototype.value;
        values.push(read(leaf), read(leaf));

        // The receiver shadows the property, then stops doing so.
        leaf.value = 5;
        values.push(read(leaf));
        delete leaf.value;
        values.push(read(leaf));

        // The chain is rewired above and below the cached holder.
        Object.setPrototypeOf(Middle.prototype, { value: 6 });
        values.push(read(leaf), read(leaf));
        Object.setPrototypeOf(Middle.prototype, Base.prototype);
        values.push(read(leaf));
        Object.setPrototypeOf(leaf, { value: 7 });
        values.push(read(leaf));

        // Removing the property gives undefined, and a proxy in the chain
        // is consulted for every read.
        const other = new Leaf();
        values.push(read(other), read(other));
        delete Base.prototype.value;
        values.push(read(other), read(other));
        let traps = 0;
        const proxied = Object.create(new Proxy(Object.create(Base.prototype), {
            get(target, key, receiver) { traps++; return key === "value" ? 8 : undefined; },
        }));
        Base.prototype.value = 9;
        values.push(read(proxied), read(proxied), traps);

        // A holder with a dictionary-style layout is still read correctly.
        Base.prototype.a = 1; Base.prototype.b = 2; delete Base.prototype.a;
        values.push(read(other), call(other));
        delete Base.prototype.b;
        values.push(read(other));
        values.join(",");
        "#,
    ))?;

    assert_eq!(
        result,
        js_string!(
            "1,base!,1,base!,1,base!,1,base!,2,get!,3,3,4,4,3,3,5,3,6,6,3,7,3,3,,,8,8,2,9,base!,9"
        )
        .into()
    );
    Ok(())
}

#[test]
fn a_full_second_prototype_list_keeps_first_level_caching() -> JsResult<()> {
    let context = &mut Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();
    let function = context.eval(Source::from_bytes("(function (o) { return o.value; })"))?;
    let (function, code) = get_codeblock(&function, context).unwrap();
    let receivers = context.eval(Source::from_bytes(
        r#"
        const base = { value: 7 };
        const middle = Object.create(base);
        const deep = [];
        for (let i = 0; i < 6; i++) {
            const object = Object.create(middle);
            object["own" + i] = i;
            deep.push(object);
        }
        const shallow = Object.create(base);
        shallow.other = 1;
        const own = { value: 8 };
        [...deep, shallow, own]
        "#,
    ))?;
    let receivers = receivers.as_object().unwrap().clone();
    for round in 0..2 {
        for index in 0..8 {
            let receiver = receivers.get(index, context)?;
            let expected = if index == 7 { 8 } else { 7 };
            let value = function.call(&JsValue::undefined(), &[receiver], context)?;
            assert_eq!(
                value,
                JsValue::from(expected),
                "round {round}, receiver {index}"
            );
        }
    }

    // Six receivers read from the second prototype, more than its list
    // holds. The site must still cache the other two shapes directly.
    assert!(!code.ic[0].megamorphic.get());
    assert_eq!(code.ic[0].entries.borrow().len(), 2);
    Ok(())
}

#[test]
fn object_literal_sites_cache_the_layout_change_of_each_property() -> JsResult<()> {
    let context = &mut Context::default();
    let function = context.eval(Source::from_bytes(
        "(function (a, b) { return { x: a, y: b, z() { return 3; } }; })",
    ))?;
    let (function, code) = get_codeblock(&function, context).unwrap();
    assert_eq!(code.ic.len(), 3);
    assert!(code.ic.iter().all(|ic| ic.transition.borrow().is_none()));

    let first = function
        .call(&JsValue::undefined(), &[1.into(), 2.into()], context)?
        .as_object()
        .unwrap()
        .clone();
    assert!(code.ic.iter().all(|ic| ic.transition.borrow().is_some()));

    // The cache of the first definition serves an empty literal object itself.
    let fresh = context
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::new());
    assert!(code.ic[0].define_data(&mut fresh.borrow_mut(), &7.into()));
    assert_eq!(fresh.get(js_string!("x"), context)?, 7.into());

    let second = function
        .call(&JsValue::undefined(), &[3.into(), 4.into()], context)?
        .as_object()
        .unwrap()
        .clone();
    assert_eq!(
        first.borrow().shape().to_addr_usize(),
        second.borrow().shape().to_addr_usize()
    );
    assert_eq!(second.get(js_string!("x"), context)?, 3.into());
    assert_eq!(second.get(js_string!("y"), context)?, 4.into());
    let keys = context.eval(Source::from_bytes(
        "(function (o) { return Object.keys(o).join(); })",
    ))?;
    let keys = keys
        .as_object()
        .unwrap()
        .call(&JsValue::undefined(), &[second.into()], context)?;
    assert_eq!(keys, js_string!("x,y,z").into());
    Ok(())
}

#[test]
fn object_literal_cache_handles_repeated_keys_and_varied_layouts() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        function build(base, v) { return { ...base, z: v, w: v + 1 }; }
        function twice(v) { return { a: v, a: v + 1, b: v }; }
        function describe(o) {
            return Object.getOwnPropertyNames(o).map(k => k + "=" + o[k]).join();
        }
        const out = [];
        for (let round = 0; round < 3; round++) {
            out.push(describe(build({}, round)));
            out.push(describe(build({ z: 9 }, round)));
            out.push(describe(build({ q: 1 }, round)));
            out.push(describe(build({ w: 9, z: 8 }, round)));
            out.push(describe(twice(round)));
        }
        out.join("|")
        "#,
    ))?;
    let expected = (0..3)
        .map(|r| {
            let n = r + 1;
            format!("z={r},w={n}|z={r},w={n}|q=1,z={r},w={n}|w={n},z={r}|a={n},b={r}")
        })
        .collect::<Vec<_>>()
        .join("|");
    assert_eq!(result, js_string!(expected).into());
    Ok(())
}

#[test]
fn object_literal_cache_keeps_getters_setters_and_computed_keys_in_source_order() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        function make(k, v) {
            return { a: 1, get b() { return v; }, [k]: v, a: 2, set c(x) {}, d: v };
        }
        const out = [];
        for (let i = 0; i < 3; i++) {
            const o = make(i % 2 ? "b" : "e", i);
            const keys = Object.getOwnPropertyNames(o).join();
            const d = Object.getOwnPropertyDescriptor(o, "b");
            out.push(keys + ":" + o.a + ":" + ("get" in d) + ":" + o.b);
        }
        out.join("|")
        "#,
    ))?;
    assert_eq!(
        result,
        js_string!("a,b,e,c,d:2:true:0|a,b,c,d:2:false:1|a,b,e,c,d:2:true:2").into()
    );
    Ok(())
}

#[test]
fn object_literal_cache_leaves_an_error_in_the_middle_as_it_was() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        let leaked;
        function make(i) {
            return { a: 1, b: (leaked = i, i > 1 ? (() => { throw new Error("x" + i); })() : i), c: 3 };
        }
        const out = [];
        for (let i = 0; i < 4; i++) {
            try { out.push(JSON.stringify(make(i))); } catch (e) { out.push(e.message); }
        }
        out.join("|") + "|" + leaked
        "#,
    ))?;
    assert_eq!(
        result,
        js_string!(r#"{"a":1,"b":0,"c":3}|{"a":1,"b":1,"c":3}|x2|x3|3"#).into()
    );
    Ok(())
}

#[test]
fn class_static_fields_cache_their_definitions_without_changing_order() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        function make(v) { return class { static a = v; static name = "n" + v; static b = v + 1; }; }
        const out = [];
        for (let i = 0; i < 3; i++) {
            const C = make(i);
            out.push(Object.getOwnPropertyNames(C).join() + ":" + C.a + ":" + C.name + ":" + C.b);
        }
        out.join("|")
        "#,
    ))?;
    assert_eq!(
        result,
        js_string!(
            "length,name,prototype,a,b:0:n0:1|length,name,prototype,a,b:1:n1:2|length,name,prototype,a,b:2:n2:3"
        )
        .into()
    );
    Ok(())
}

#[test]
fn object_literal_cache_survives_collection_of_its_shapes() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        function make(v) { return { p: v, q: v }; }
        let sum = 0;
        for (let i = 0; i < 2000; i++) {
            sum += make(i).q;
            if (i % 500 === 0) {
                // Shapes that nothing else holds die with their objects.
                let o = {};
                for (let j = 0; j < 50; j++) o["k" + i + "_" + j] = j;
            }
        }
        sum
        "#,
    ))?;
    assert_eq!(result, 1_999_000.into());
    Ok(())
}

/// Methods and values that a primitive receiver reads from its prototype. The expected text is
/// what other engines print for the same script.
#[test]
fn reads_from_a_primitive_follow_every_change_of_its_prototypes() {
    const SCRIPT: &str = r#"(function () {
  var out = [];
  function t(name, f) {
    try { out.push(name + ":" + JSON.stringify(f())); }
    catch (e) { out.push(name + ":throws " + e.name); }
  }
  function read(v) { return v.probe; }
  function method(v) { return v.charCodeAt; }
  function readLen(v) { return v.toFixed; }
  t("method-same", function () { var a = "x"; var r = []; for (var i = 0; i < 4; i++) r.push(method(a) === String.prototype.charCodeAt); return r; });
  t("replaced", function () {
    var saved = String.prototype.charCodeAt; var r = [];
    for (var i = 0; i < 3; i++) r.push("a".charCodeAt(0));
    String.prototype.charCodeAt = function () { return "new"; };
    for (var i = 0; i < 3; i++) r.push("a".charCodeAt(0));
    String.prototype.charCodeAt = saved;
    r.push("a".charCodeAt(0));
    return r;
  });
  t("deleted", function () {
    var saved = String.prototype.charCodeAt; var r = [];
    for (var i = 0; i < 3; i++) r.push(typeof method("a"));
    delete String.prototype.charCodeAt;
    for (var i = 0; i < 3; i++) r.push(typeof method("a"));
    String.prototype.charCodeAt = saved;
    r.push(typeof method("a"));
    return r;
  });
  t("added", function () {
    var r = [];
    for (var i = 0; i < 3; i++) r.push(typeof read("a"));
    String.prototype.probe = 5;
    for (var i = 0; i < 3; i++) r.push(read("a"));
    delete String.prototype.probe;
    r.push(typeof read("a"));
    return r;
  });
  t("object-proto", function () {
    var r = [];
    for (var i = 0; i < 3; i++) r.push(typeof read("a"));
    Object.prototype.probe = "op";
    for (var i = 0; i < 3; i++) r.push(read("a"), read(1), read(true));
    delete Object.prototype.probe;
    r.push(typeof read("a"));
    return r;
  });
  t("getter-sloppy", function () {
    Object.defineProperty(String.prototype, "probe", { configurable: true, get: function () { return typeof this; } });
    try { return [read("a"), read("b"), read("a")]; } finally { delete String.prototype.probe; }
  });
  t("getter-strict", function () {
    Object.defineProperty(String.prototype, "probe", { configurable: true, get: function () { "use strict"; return typeof this + ":" + this; } });
    try { return [read("a"), read("b"), read("a")]; } finally { delete String.prototype.probe; }
  });
  t("getter-number-strict", function () {
    Object.defineProperty(Number.prototype, "probe", { configurable: true, get: function () { "use strict"; return typeof this + ":" + this; } });
    try { return [read(1), read(2.5), read(1)]; } finally { delete Number.prototype.probe; }
  });
  t("value-then-getter", function () {
    var r = [];
    String.prototype.probe = 1;
    for (var i = 0; i < 3; i++) r.push(read("a"));
    delete String.prototype.probe;
    Object.defineProperty(String.prototype, "probe", { configurable: true, get: function () { return "g"; } });
    for (var i = 0; i < 3; i++) r.push(read("a"));
    delete String.prototype.probe;
    return r;
  });
  t("proto-changed", function () {
    var r = [];
    var saved = Object.getPrototypeOf(String.prototype);
    Object.prototype.probe = "op";
    for (var i = 0; i < 3; i++) r.push(read("a"));
    Object.setPrototypeOf(String.prototype, { probe: "other" });
    for (var i = 0; i < 3; i++) r.push(read("a"));
    Object.setPrototypeOf(String.prototype, null);
    for (var i = 0; i < 3; i++) r.push(typeof read("a"));
    Object.setPrototypeOf(String.prototype, saved);
    delete Object.prototype.probe;
    return r;
  });
  t("proxy-in-chain", function () {
    var r = [];
    var saved = Object.getPrototypeOf(String.prototype);
    for (var i = 0; i < 3; i++) r.push(typeof read("a"));
    Object.setPrototypeOf(String.prototype, new Proxy({}, { get: function (t, k, rc) { return k === "probe" ? "proxied:" + typeof rc : undefined; } }));
    for (var i = 0; i < 3; i++) r.push(read("a"));
    Object.setPrototypeOf(String.prototype, saved);
    return r;
  });
  t("length", function () { function len(v) { return v["length"]; } var r = []; for (var i = 0; i < 3; i++) r.push(len("abc"), len(""), len("😀")); return r; });
  t("length-by-name", function () { var r = []; for (var i = 0; i < 3; i++) { var { length } = "abcd"; r.push(length); } return r; });
  t("index-by-name", function () { function at(v) { return v["1"]; } var r = []; for (var i = 0; i < 3; i++) r.push(at("abc"), at("a")); return r; });
  t("number-methods", function () { var r = []; for (var i = 0; i < 3; i++) r.push((1.5).toFixed(1), (255).toString(16), readLen(2) === Number.prototype.toFixed); return r; });
  t("boolean", function () { var r = []; for (var i = 0; i < 3; i++) r.push(true.toString(), false.toString()); return r; });
  t("symbol-bigint", function () { var r = []; for (var i = 0; i < 3; i++) r.push(Symbol("x").toString(), (5n).toString()); return r; });
  t("undefined-receiver", function () { function m(v) { return v.charCodeAt; } m(undefined); });
  t("null-receiver", function () { function m(v) { return v.probe; } m(null); });
  t("many-types-one-site", function () { function m(v) { return typeof v.toString; } var r = []; for (var i = 0; i < 3; i++) r.push(m("a"), m(1), m(true), m({}), m([]), m(1n)); return r; });
  t("data-property-on-string-proto", function () { String.prototype.k = "v"; try { var r = []; for (var i = 0; i < 3; i++) r.push("a".k, ("b").k); return r; } finally { delete String.prototype.k; } });
  t("frozen-string-proto", function () { var r = []; Object.freeze(String.prototype); for (var i = 0; i < 3; i++) r.push("a".charCodeAt(0)); return r; });
  return out.join("\n");
})()"#;
    const EXPECTED: &str = r#"method-same:[true,true,true,true]
replaced:[97,97,97,"new","new","new",97]
deleted:["function","function","function","undefined","undefined","undefined","function"]
added:["undefined","undefined","undefined",5,5,5,"undefined"]
object-proto:["undefined","undefined","undefined","op","op","op","op","op","op","op","op","op","undefined"]
getter-sloppy:["object","object","object"]
getter-strict:["string:a","string:b","string:a"]
getter-number-strict:["number:1","number:2.5","number:1"]
value-then-getter:[1,1,1,"g","g","g"]
proto-changed:["op","op","op","other","other","other","undefined","undefined","undefined"]
proxy-in-chain:["undefined","undefined","undefined","proxied:string","proxied:string","proxied:string"]
length:[3,0,2,3,0,2,3,0,2]
length-by-name:[4,4,4]
index-by-name:["b",null,"b",null,"b",null]
number-methods:["1.5","ff",true,"1.5","ff",true,"1.5","ff",true]
boolean:["true","false","true","false","true","false"]
symbol-bigint:["Symbol(x)","5","Symbol(x)","5","Symbol(x)","5"]
undefined-receiver:throws TypeError
null-receiver:throws TypeError
many-types-one-site:["function","function","function","function","function","function","function","function","function","function","function","function","function","function","function","function","function","function"]
data-property-on-string-proto:["v","v","v","v","v","v"]
frozen-string-proto:[97,97,97]"#;
    crate::run_test_actions([crate::TestAction::assert_eq(SCRIPT, js_string!(EXPECTED))]);
}

#[test]
fn a_read_from_a_primitive_hits_its_cache() {
    // After the first read, a site reads the method from the cache. Replacing the cached
    // property makes the cache give the new value, and a plain call still reaches the leaf.
    crate::run_test_actions([
        crate::TestAction::run(
            "function m(v) { return v.charCodeAt; }
             var saved = String.prototype.charCodeAt;
             for (var i = 0; i < 5; i++) m('a');",
        ),
        crate::TestAction::assert_eq("m('a') === saved", true),
        crate::TestAction::assert_context(|context| context.vm.primitive_reads.get() >= 5),
        crate::TestAction::run("String.prototype.charCodeAt = function () { return 7; };"),
        crate::TestAction::assert_eq("m('a')()", 7),
        crate::TestAction::assert_eq("'a'.charCodeAt(0)", 7),
    ]);
}

#[test]
fn a_read_of_an_accessor_hits_its_cache() {
    const SCRIPT: &str = r#"var out = [];
function rec(name, f) { var r = []; try { r = f(); } catch (e) { r = ["threw " + e.constructor.name + ":" + e.message]; } out.push(name + ":" + JSON.stringify(r)); }
function rd(o) { return o.x; }
function reads(o, n) { var r = []; for (var i = 0; i < n; i++) r.push(rd(o)); return r; }
rec("own", function () { var o = { get x() { return 1; } }; var r = reads(o, 4); Object.defineProperty(o, "x", { get: function () { return 2; }, configurable: true }); return r.concat(reads(o, 3)); });
rec("proto", function () {
  var p = { get x() { return this.v; } }; var a = Object.create(p), b = Object.create(p); a.v = 1; b.v = 2;
  var r = [rd(a), rd(b), rd(a), rd(b), rd(a)];
  Object.defineProperty(p, "x", { get: function () { return this.v * 10; }, configurable: true });
  return r.concat([rd(a), rd(b), rd(a)]);
});
rec("shadow", function () { var p = { get x() { return "g"; } }; var a = Object.create(p); var r = reads(a, 4); a.x = 5; /* setter missing: ignored */ r = r.concat(reads(a, 2)); Object.defineProperty(a, "x", { value: "own", configurable: true }); return r.concat(reads(a, 3)); });
rec("shadow-setter", function () { var p = { get x() { return "g"; }, set x(v) { this._x = v; } }; var a = Object.create(p); var r = reads(a, 4); a.x = 5; r = r.concat(reads(a, 2)); Object.defineProperty(a, "x", { value: "own", configurable: true }); return r.concat(reads(a, 3), [a._x]); });
rec("delete", function () { var p = { get x() { return 1; }, y: 2 }; var a = Object.create(p); var r = reads(a, 4); delete p.x; r = r.concat(reads(a, 3)); Object.defineProperty(p, "x", { value: 9, configurable: true }); return r.concat(reads(a, 3)); });
rec("throws", function () { var p = { get x() { if (this.t) throw new RangeError("t"); return 1; } }; var a = Object.create(p); var r = reads(a, 4); a.t = true; try { rd(a); r.push("no throw"); } catch (e) { r.push(e.name); } a.t = false; return r.concat(reads(a, 2)); });
rec("setter-only", function () { var p = { set x(v) {} }; var a = Object.create(p); return reads(a, 5); });
rec("getter-removed", function () { var p = {}; Object.defineProperty(p, "x", { get: function () { return 1; }, set: function (v) {}, configurable: true }); var a = Object.create(p); var r = reads(a, 4); Object.defineProperty(p, "x", { get: undefined, configurable: true }); return r.concat(reads(a, 3)); });
rec("getter-to-undefined", function () { var o = { get x() { return 1; } }; var r = reads(o, 4); Object.defineProperty(o, "x", { get: undefined, configurable: true }); return r.concat(reads(o, 2)); });
rec("shapes", function () { var p = { get x() { return this.k; } }; var r = []; for (var i = 0; i < 40; i++) { var a = Object.create(p); a.k = i; if (i % 5 == 1) a["p" + i] = 1; if (i % 7 == 2) a["q" + i] = 1; if (i % 3 == 0) a.z = 1; r.push(rd(a)); } return r.reduce(function (s, x) { return s + x; }, 0); });
rec("proxy-proto", function () { var calls = []; var p = new Proxy({ get x() { return "t"; } }, { get: function (t, k, rcv) { calls.push(k); return "proxied"; } }); var a = Object.create(p); var r = reads(a, 4); return r.concat(calls.length); });
rec("proxy-receiver", function () { var p = new Proxy({}, { get: function (t, k) { return "px"; } }); return reads(p, 4); });
rec("unique-proto", function () { var p = { get x() { return "g1"; } }; for (var i = 0; i < 40; i++) p["k" + i] = i; for (var i = 0; i < 30; i += 2) delete p["k" + i]; var a = Object.create(p); var r = reads(a, 4); delete p.k1; p.after = 1; r = r.concat(reads(a, 2)); delete p.x; r = r.concat(reads(a, 2)); p.x = "data"; return r.concat(reads(a, 2)); });
rec("setPrototypeOf", function () { var p1 = { get x() { return 1; } }, p2 = { get x() { return 2; } }, p3 = { x: 3 }; var a = Object.create(p1); var r = reads(a, 4); Object.setPrototypeOf(a, p2); r = r.concat(reads(a, 3)); Object.setPrototypeOf(a, p3); r = r.concat(reads(a, 3)); Object.setPrototypeOf(a, null); return r.concat(reads(a, 2)); });
rec("class", function () {
  class A { get x() { return "A" + this.n; } } class B extends A { get x() { return "B" + super.x; } } class C extends A { }
  var a = new A(), b = new B(), c = new C(); a.n = 1; b.n = 2; c.n = 3;
  var r = []; for (var i = 0; i < 4; i++) r.push(rd(a), rd(b), rd(c));
  Object.defineProperty(A.prototype, "x", { get: function () { return "A2"; }, configurable: true });
  r.push(rd(a), rd(b), rd(c));
  return r;
});
rec("self-delete", function () { var o = { get x() { delete this.x; return "first"; } }; return [rd(o), rd(o), rd(o)]; });
rec("self-define", function () { var p = { get x() { Object.defineProperty(this, "x", { value: "mine", configurable: true }); return "g"; } }; var r = []; for (var i = 0; i < 3; i++) { var a = Object.create(p); r.push(rd(a), rd(a), rd(a)); } return r; });
rec("grandparent", function () { var g = { get x() { return "gg"; } }; var p = Object.create(g); var a = Object.create(p); var r = reads(a, 4); Object.defineProperty(p, "x", { get: function () { return "pp"; }, configurable: true }); return r.concat(reads(a, 3)); });
rec("native-getter", function () { var m = new Map([[1, 2], [3, 4]]); var r = reads2(m, 4); var d = Object.getOwnPropertyDescriptor(Map.prototype, "size"); Object.defineProperty(Map.prototype, "size", { get: function () { return "patched"; }, configurable: true }); r = r.concat(reads2(m, 2)); Object.defineProperty(Map.prototype, "size", d); return r.concat(reads2(m, 2)); });
function reads2(o, n) { var r = []; for (var i = 0; i < n; i++) r.push(o.size); return r; }
rec("native-getter-wrong-this", function () { var d = Object.getOwnPropertyDescriptor(Map.prototype, "size"); var o = Object.create(Map.prototype); var r = []; for (var i = 0; i < 3; i++) { try { r.push(o.size); } catch (e) { r.push(e.constructor.name); } } return r; });
rec("receiver-this-primitive-strict", function () { var p = { get x() { "use strict"; return typeof this; } }; var a = Object.create(p); return reads(a, 4); });
rec("array-length-like", function () { var arr = [1, 2, 3]; var r = []; for (var i = 0; i < 4; i++) r.push(arr.length); Object.defineProperty(arr, "x", { get: function () { return "ax"; } }); return r.concat(reads(arr, 4)); });
rec("global-getter", function () { Object.defineProperty(globalThis, "gx", { get: function () { return "gv"; }, configurable: true }); var r = []; for (var i = 0; i < 4; i++) r.push(globalThis.gx); return r; });
rec("getter-changes-proto", function () { var p = { a: 1, get x() { delete p.a; return "g"; }, b: 2 }; var r = []; for (var i = 0; i < 3; i++) { var q = Object.create(p); r.push(rd(q), rd(q), rd(q)); if (i == 0) { Object.defineProperty(p, "a", { value: 1, configurable: true, writable: true }); } } return r; });
rec("getter-redefines-proto", function () { var p = { get x() { Object.defineProperty(p, "x", { value: "data", configurable: true }); return "g"; } }; var r = []; for (var i = 0; i < 2; i++) { var q = Object.create(p); r.push(rd(q), rd(q)); } return r; });
rec("getter-adds-to-proto", function () { var n = 0; var p = { get x() { p["n" + (n++)] = 1; return n; } }; var q = Object.create(p); var r = []; for (var i = 0; i < 6; i++) r.push(rd(q)); return r; });
out.join("\n")
"#;
    const EXPECTED: &str = r#"own:[1,1,1,1,2,2,2]
proto:[1,2,1,2,1,10,20,10]
shadow:["g","g","g","g","g","g","own","own","own"]
shadow-setter:["g","g","g","g","g","g","own","own","own",5]
delete:[1,1,1,1,null,null,null,9,9,9]
throws:[1,1,1,1,"RangeError",1,1]
setter-only:[null,null,null,null,null]
getter-removed:[1,1,1,1,null,null,null]
getter-to-undefined:[1,1,1,1,null,null]
shapes:780
proxy-proto:["proxied","proxied","proxied","proxied",4]
proxy-receiver:["px","px","px","px"]
unique-proto:["g1","g1","g1","g1","g1","g1",null,null,"data","data"]
setPrototypeOf:[1,1,1,1,2,2,2,3,3,3,null,null]
class:["A1","BA2","A3","A1","BA2","A3","A1","BA2","A3","A1","BA2","A3","A2","BA2","A2"]
self-delete:["first",null,null]
self-define:["g","mine","mine","g","mine","mine","g","mine","mine"]
grandparent:["gg","gg","gg","gg","pp","pp","pp"]
native-getter:[2,2,2,2,"patched","patched",2,2]
native-getter-wrong-this:["TypeError","TypeError","TypeError"]
receiver-this-primitive-strict:["object","object","object","object"]
array-length-like:[3,3,3,3,"ax","ax","ax","ax"]
global-getter:["gv","gv","gv","gv"]
getter-changes-proto:["g","g","g","g","g","g","g","g","g"]
getter-redefines-proto:["g","data","data","data"]
getter-adds-to-proto:[1,2,3,4,5,6]"#;
    crate::run_test_actions([
        crate::TestAction::assert_eq(SCRIPT, js_string!(EXPECTED)),
        crate::TestAction::assert_context(|context| context.vm.getter_reads.get() >= 40),
    ]);
}

#[test]
fn static_fields_of_a_class_that_is_not_extensible_throw() -> JsResult<()> {
    let context = &mut Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        function make(stop) {
            return class {
                static a = stop ? Object.preventExtensions(this) : 1;
                static b = 2;
            };
        }
        const out = [];
        // The second definition's site caches its layout change before it has to reject one.
        for (let i = 0; i < 20; i++) out.push(make(false).b);
        for (const stop of [true, false, true]) {
            try { out.push(make(stop).b); } catch (e) { out.push(e.constructor.name); }
        }
        // The first field cannot be defined either.
        try {
            class First { static { Object.freeze(this); } static x = 1; }
            out.push("no error");
        } catch (e) { out.push(e.constructor.name); }
        out.slice(19).join()
        "#,
    ))?;
    assert_eq!(
        result,
        js_string!("2,TypeError,2,TypeError,TypeError").into()
    );
    Ok(())
}

/// A context for each way of running code: the interpreter, the metered interpreter, and the
/// two tiers of the JIT, when it is built in.
fn chain_contexts() -> Vec<(&'static str, Context)> {
    let interpreter = || {
        #[allow(unused_mut)]
        let mut context = Context::default();
        #[cfg(feature = "jit")]
        context.disable_jit();
        context
    };
    let mut all = vec![("interpreter", interpreter())];
    let mut metered = interpreter();
    metered.set_instruction_budget(usize::MAX / 2);
    all.push(("metered", metered));
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    for (name, optimizing) in [("baseline", false), ("optimizing", true)] {
        let mut context = Context::builder().jit(true).build().unwrap();
        crate::jit::configure_for_tests(&mut context, optimizing);
        all.push((name, context));
    }
    all
}

fn chain_reads() -> [usize; 3] {
    super::CHAIN_READS.with(std::cell::Cell::get)
}

/// Reads through chains of two to six prototypes, while each object on the chain gains and
/// loses the property, changes its attributes or its prototype, and gets a proxy or an exotic
/// object above it. `chain_reads.expected` is what Node prints for `chain_reads.js`.
#[test]
fn chain_reads_match_node() {
    let source = include_str!("chain_reads.js");
    let expected = include_str!("chain_reads.expected").trim_end();
    for (mode, mut context) in chain_contexts() {
        let before = chain_reads();
        let result = context
            .eval(Source::from_bytes(source))
            .unwrap_or_else(|error| panic!("{mode}: {error}"))
            .to_string(&mut context)
            .unwrap()
            .to_std_string_escaped();
        for (line, (actual, expected)) in result.lines().zip(expected.lines()).enumerate() {
            assert_eq!(actual, expected, "{mode}, line {}", line + 1);
        }
        assert_eq!(result.lines().count(), expected.lines().count(), "{mode}");

        // Each kind of chain entry answered reads. The JIT reads data through the same entries.
        let after = chain_reads();
        let used = [0, 1, 2].map(|kind| after[kind] - before[kind]);
        if matches!(mode, "interpreter" | "metered") {
            assert!(used.iter().all(|&count| count > 0), "{mode}: {used:?}");
        }
    }
}

#[test]
fn a_chain_entry_answers_at_every_depth_and_makes_each_prototype_unique() -> JsResult<()> {
    let context = &mut Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();
    let receiver = context.eval(Source::from_bytes(
        r#"
        class C6 { a() {} } C6.prototype.v = 6;
        class C5 extends C6 { b() {} }
        class C4 extends C5 { c() {} }
        class C3 extends C4 { d() {} }
        class C2 extends C3 { e() {} }
        class C1 extends C2 { f() {} }
        new C1()
        "#,
    ))?;
    let function = context.eval(Source::from_bytes(
        "(function (o) { return [o.v, o.missing, o.f === C1.prototype.f]; })",
    ))?;
    let (function, code) = get_codeblock(&function, context).unwrap();
    let read = |context: &mut Context| {
        function
            .call(
                &JsValue::undefined(),
                std::slice::from_ref(&receiver),
                context,
            )
            .unwrap()
            .to_string(context)
            .unwrap()
            .to_std_string_escaped()
    };
    assert_eq!(read(context), "6,,true");

    // `v` is on the sixth prototype, and `missing` is nowhere. The seventh object on the chain is
    // `Object.prototype`.
    let reads: Vec<_> = code
        .ic
        .iter()
        .filter_map(|ic| {
            let chain = ic.chain.borrow();
            let entry = chain.as_ref()?.first()?;
            Some((
                ic.name.to_std_string_escaped(),
                entry.read,
                entry.cell.len(),
            ))
        })
        .collect();
    assert!(matches!(
        reads.as_slice(),
        [
            (v, super::ChainRead::Data { depth: 6, .. }, 7),
            (missing, super::ChainRead::Missing, 7),
        ] if v == "v" && missing == "missing"
    ));
    let mut prototype = receiver.as_object().unwrap().prototype();
    while let Some(object) = prototype {
        assert!(object.borrow().shape().is_unique());
        prototype = object.prototype();
    }

    let before = chain_reads();
    for _ in 0..10 {
        assert_eq!(read(context), "6,,true");
    }
    let after = chain_reads();
    assert_eq!(after[0] - before[0], 10);
    assert_eq!(after[2] - before[2], 10);
    Ok(())
}

#[test]
fn a_chain_entry_keeps_no_object_alive() -> JsResult<()> {
    let context = &mut Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();
    let function = context.eval(Source::from_bytes("(function (o) { return o.v; })"))?;
    let (function, code) = get_codeblock(&function, context).unwrap();
    context.eval(Source::from_bytes(
        "var o = Object.create(Object.create(Object.create({ v: 1 })));",
    ))?;
    for _ in 0..2 {
        let receiver = context.eval(Source::from_bytes("o"))?;
        assert_eq!(
            function.call(&JsValue::undefined(), &[receiver], context)?,
            JsValue::from(1)
        );
    }
    let (cell, holder) = {
        let chain = code.ic[0].chain.borrow();
        let entry = &chain.as_ref().unwrap()[0];
        (entry.cell.clone(), entry.holder.clone().unwrap())
    };
    assert!(cell.is_valid());
    assert!(holder.upgrade().is_some());

    context.eval(Source::from_bytes("o = null;"))?;
    boa_gc::force_collect();
    assert!(holder.upgrade().is_none());
    assert!(!cell.is_valid());
    Ok(())
}

/// Reads and writes at sites with more layouts than `entries` holds, among them the constructors
/// of classes that share one code block, while the layouts, prototypes and attributes change.
/// `megamorphic_reads.expected` is what Node prints for `megamorphic_reads.js`.
#[test]
fn megamorphic_sites_match_node() {
    let source = include_str!("megamorphic_reads.js");
    let expected = include_str!("megamorphic_reads.expected").trim_end();
    for (mode, mut context) in chain_contexts() {
        let before = super::MEGAMORPHIC_HITS.with(std::cell::Cell::get);
        let result = context
            .eval(Source::from_bytes(source))
            .unwrap_or_else(|error| panic!("{mode}: {error}"))
            .to_string(&mut context)
            .unwrap()
            .to_std_string_escaped();
        for (line, (actual, expected)) in result.lines().zip(expected.lines()).enumerate() {
            assert_eq!(actual, expected, "{mode}, line {}", line + 1);
        }
        assert_eq!(result.lines().count(), expected.lines().count(), "{mode}");

        // The table of a megamorphic site answered reads and writes.
        let hits = super::MEGAMORPHIC_HITS.with(std::cell::Cell::get) - before;
        if matches!(mode, "interpreter" | "metered") {
            assert!(hits > 100, "{mode}: {hits}");
        }
    }
}

/// Additions through the cached layout change of a write site, while setters and read-only
/// properties appear and disappear at each depth of the prototype chain, and proxies join it.
/// `additions.expected` is what Node prints for `additions.js`.
#[test]
fn cached_additions_match_node() {
    let source = include_str!("additions.js");
    let expected = include_str!("additions.expected").trim_end();
    for (mode, mut context) in chain_contexts() {
        let before = super::write::CHAIN_ADDITIONS.with(std::cell::Cell::get);
        let result = context
            .eval(Source::from_bytes(source))
            .unwrap_or_else(|error| panic!("{mode}: {error}"))
            .to_string(&mut context)
            .unwrap()
            .to_std_string_escaped();
        for (line, (actual, expected)) in result.lines().zip(expected.lines()).enumerate() {
            assert_eq!(actual, expected, "{mode}, line {}", line + 1);
        }
        assert_eq!(result.lines().count(), expected.lines().count(), "{mode}");

        let additions = super::write::CHAIN_ADDITIONS.with(std::cell::Cell::get) - before;
        if matches!(mode, "interpreter" | "metered") {
            assert!(additions > 50, "{mode}: {additions}");
        }
    }
}
