use crate::{
    Context, JsExpect, JsResult, JsValue,
    environments::{PRIVATE_KIND_FIELD, PrivateEnvironment},
    js_str, js_string,
    object::JsObject,
    property::PropertyDescriptor,
    vm::opcode::{IndexOperand, Operation, RegisterOperand, get::resolve_private_name_reference},
};

/// Run `f` with the private environment of the class being defined, and the position of a name
/// in it. `index` is the constant with the name's description.
pub(crate) fn with_class_private_name<R>(
    index: IndexOperand,
    context: &Context,
    f: impl FnOnce(&PrivateEnvironment, usize) -> R,
) -> JsResult<R> {
    let frame = context.vm.frame();
    let name = frame.code_block().constant_string_ref(index.into());
    let environment = frame
        .environments
        .innermost_private_environment()
        .js_expect("a class with private names must have a private environment")?;
    let slot = environment
        .slot_of(name)
        .js_expect("private name must be in the class's private environment")?;
    Ok(f(environment, slot))
}

/// Fast path for writing a private field on an already-object receiver without cloning the
/// receiver or hashing `PRIVATE_ELEMENTS`. Returns `Err(value)` if the slow path is needed.
#[inline]
pub(crate) fn try_set_private_field_fast(
    receiver: &JsValue,
    value: JsValue,
    index: IndexOperand,
    context: &Context,
) -> Result<(), JsValue> {
    let Some(obj) = receiver.as_object_borrowed() else {
        return Err(value);
    };
    let frame = context.vm.frame();
    let code = frame.code_block();
    let cache = &code.private_name_caches[usize::from(index)];
    let Some((PRIVATE_KIND_FIELD, key, _, _)) = frame
        .environments
        .resolve_private_fast(code.constant_string_ref(cache.name as usize), cache)
    else {
        return Err(value);
    };
    obj.try_set_private_field_cached(key, value, cache.slot_hint())
}

/// `SetPrivateField` implements the Opcode Operation for `Opcode::SetPrivateField`
///
/// Operation:
///  - Assign the value of a private property of an object by it's name.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPrivateField;

impl SetPrivateField {
    #[inline(always)]
    pub(crate) fn operation(
        (value, object, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let val = context.vm.get_register(value.into()).clone();
        match try_set_private_field_fast(
            context.vm.get_register(object.into()),
            val,
            index,
            context,
        ) {
            Ok(()) => Ok(()),
            Err(val) => Self::operation_slow(val, object, index, context),
        }
    }

    #[cold]
    #[inline(never)]
    fn operation_slow(
        value: JsValue,
        object: RegisterOperand,
        index: IndexOperand,
        context: &mut Context,
    ) -> JsResult<()> {
        let object = context.vm.get_register(object.into()).clone();
        let base_obj = object.to_object(context)?;
        let name = resolve_private_name_reference(index, context)?;

        base_obj.private_set(&name, value, context)?;
        Ok(())
    }
}

impl Operation for SetPrivateField {
    const NAME: &'static str = "SetPrivateField";
    const INSTRUCTION: &'static str = "INST - SetPrivateField";
    const COST: u8 = 4;
}

/// `DefinePrivateField` implements the Opcode Operation for `Opcode::DefinePrivateField`
///
/// Operation:
///  - Set a private property of a class constructor by it's name.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DefinePrivateField;

impl DefinePrivateField {
    #[inline(always)]
    pub(crate) fn operation(
        (object, value, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let object = context.vm.get_register(object.into()).clone();
        let value = context.vm.get_register(value.into()).clone();

        let object = object
            .as_object()
            .js_expect("class prototype must be an object")?;

        let key = with_class_private_name(index, context, |environment, slot| {
            environment.resolve(slot).key
        })?;
        object.private_field_add(key, value, context)?;
        Ok(())
    }
}

impl Operation for DefinePrivateField {
    const NAME: &'static str = "DefinePrivateField";
    const INSTRUCTION: &'static str = "INST - DefinePrivateField";
    const COST: u8 = 4;
}

/// Read the class and the function of a static private method or accessor.
fn class_and_function(
    object: RegisterOperand,
    value: RegisterOperand,
    context: &Context,
) -> JsResult<(JsObject, JsObject)> {
    let object = context.vm.get_register(object.into());
    let value = context.vm.get_register(value.into());
    let value = value
        .as_callable()
        .js_expect("method must be callable")?
        .clone();
    let object = object
        .as_object()
        .js_expect("class prototype must be an object")?
        .clone();
    Ok((object, value))
}

/// `SetPrivateMethod` implements the Opcode Operation for `Opcode::SetPrivateMethod`
///
/// Operation:
///  - Set a private method of a class constructor by it's name.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPrivateMethod;

impl SetPrivateMethod {
    #[inline(always)]
    pub(crate) fn operation(
        (object, value, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let (object, value) = class_and_function(object, value, context)?;
        let name = context
            .vm
            .frame()
            .code_block()
            .constant_string(index.into());

        let name_string = js_string!(js_str!("#"), &name);
        let desc = PropertyDescriptor::builder()
            .value(name_string)
            .writable(false)
            .enumerable(false)
            .configurable(true)
            .build();
        value
            .__define_own_property__(&js_string!("name").into(), desc, &mut context.into())
            .js_expect("failed to set name property on private method")?;

        let brand = with_class_private_name(index, context, |environment, slot| {
            environment.define_method(slot, value, true)
        })?;
        object.add_private_brand_once(brand);
        Ok(())
    }
}

impl Operation for SetPrivateMethod {
    const NAME: &'static str = "SetPrivateMethod";
    const INSTRUCTION: &'static str = "INST - SetPrivateMethod";
    const COST: u8 = 4;
}

/// `SetPrivateSetter` implements the Opcode Operation for `Opcode::SetPrivateSetter`
///
/// Operation:
///  - Set a private setter property of a class constructor by it's name.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPrivateSetter;

impl SetPrivateSetter {
    #[inline(always)]
    pub(crate) fn operation(
        (object, value, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let (object, value) = class_and_function(object, value, context)?;
        let (_, brand) = with_class_private_name(index, context, |environment, slot| {
            environment.define_accessor(slot, None, Some(value), true)
        })?;
        object.add_private_brand_once(brand);
        Ok(())
    }
}

impl Operation for SetPrivateSetter {
    const NAME: &'static str = "SetPrivateSetter";
    const INSTRUCTION: &'static str = "INST - SetPrivateSetter";
    const COST: u8 = 4;
}

/// `SetPrivateGetter` implements the Opcode Operation for `Opcode::SetPrivateGetter`
///
/// Operation:
///  - Set a private getter property of a class constructor by it's name.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPrivateGetter;

impl SetPrivateGetter {
    #[inline(always)]
    pub(crate) fn operation(
        (object, value, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let (object, value) = class_and_function(object, value, context)?;
        let (_, brand) = with_class_private_name(index, context, |environment, slot| {
            environment.define_accessor(slot, Some(value), None, true)
        })?;
        object.add_private_brand_once(brand);
        Ok(())
    }
}

impl Operation for SetPrivateGetter {
    const NAME: &'static str = "SetPrivateGetter";
    const INSTRUCTION: &'static str = "INST - SetPrivateGetter";
    const COST: u8 = 4;
}
