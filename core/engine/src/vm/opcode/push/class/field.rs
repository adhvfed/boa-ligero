use crate::{
    Context, JsExpect, JsResult, JsValue,
    builtins::function::{FieldInitializer, OrdinaryFunction},
    object::{JsFunction, JsObject, PROTOTYPE},
    vm::opcode::{IndexOperand, Operation, RegisterOperand, set::with_class_private_name},
};

/// The initializer of an instance field: its function, or the value of a literal, which is
/// never an object.
///
/// The home object of the function is the prototype of the class, as for the methods of its
/// objects, so `super` in the initializer reads the prototype of that prototype.
fn field_initializer(
    value: JsValue,
    class: &JsObject,
    context: &mut Context,
) -> JsResult<FieldInitializer> {
    let Some(function) = value.as_object() else {
        return Ok(FieldInitializer::Value(value));
    };
    // The `prototype` of a class is a data property that cannot change, so the read runs
    // no JavaScript.
    let prototype = class
        .get(PROTOTYPE, context)?
        .as_object()
        .js_expect("the prototype of a class must be an object")?
        .clone();
    function
        .downcast_mut::<OrdinaryFunction>()
        .js_expect("field value must be function object")?
        .set_home_object(prototype);
    Ok(FieldInitializer::Function(
        JsFunction::from_object_unchecked(function.clone()),
    ))
}

/// `PushClassField` implements the Opcode Operation for `Opcode::PushClassField`
///
/// Operation:
///  - Push a field to a class.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PushClassField;

impl PushClassField {
    #[inline(always)]
    pub(crate) fn operation(
        (class, name, function, is_anonymous_function): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let class = context.vm.get_register(class.into()).clone();
        let name = context.vm.get_register(name.into()).clone();
        let function = context.vm.get_register(function.into()).clone();
        let is_anonymous_function = u32::from(is_anonymous_function) != 0;

        let name = name.to_property_key(context)?;
        let class = class
            .as_object()
            .js_expect("class must be function object")?;
        let initializer = field_initializer(function, &class, context)?;

        class
            .downcast_mut::<OrdinaryFunction>()
            .js_expect("class must be function object")?
            .push_field(
                name.clone(),
                initializer,
                if is_anonymous_function {
                    Some(name)
                } else {
                    None
                },
            );
        Ok(())
    }
}

impl Operation for PushClassField {
    const NAME: &'static str = "PushClassField";
    const INSTRUCTION: &'static str = "INST - PushClassField";
    const COST: u8 = 6;
}

/// `PushClassFieldPrivate` implements the Opcode Operation for `Opcode::PushClassFieldPrivate`
///
/// Operation:
///  - Push a private field to the class.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PushClassFieldPrivate;

impl PushClassFieldPrivate {
    #[inline(always)]
    pub(crate) fn operation(
        (class, function, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let key = with_class_private_name(index, context, |environment, slot| {
            environment.resolve(slot).key
        })?;
        let class = context.vm.get_register(class.into()).clone();
        let function = context.vm.get_register(function.into()).clone();

        let class = class
            .as_object()
            .js_expect("class must be function object")?;
        let initializer = field_initializer(function, &class, context)?;

        class
            .downcast_mut::<OrdinaryFunction>()
            .js_expect("class must be function object")?
            .push_field_private(key, initializer);
        Ok(())
    }
}

impl Operation for PushClassFieldPrivate {
    const NAME: &'static str = "PushClassFieldPrivate";
    const INSTRUCTION: &'static str = "INST - PushClassFieldPrivate";
    const COST: u8 = 3;
}

/// `PushClassFieldInitializer` implements the Opcode Operation for
/// `Opcode::PushClassFieldInitializer`
///
/// Operation:
///  - Push to a class the function that initializes a run of its fields.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PushClassFieldInitializer;

impl PushClassFieldInitializer {
    #[inline(always)]
    pub(crate) fn operation(
        (class, function): (RegisterOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let class = context.vm.get_register(class.into()).clone();
        let function = context.vm.get_register(function.into()).clone();
        let class = class
            .as_object()
            .js_expect("class must be function object")?;
        let function = function
            .as_object()
            .js_expect("field initializer must be function object")?
            .clone();
        class
            .downcast_mut::<OrdinaryFunction>()
            .js_expect("class must be function object")?
            .push_field_initializer(JsFunction::from_object_unchecked(function));
        Ok(())
    }
}

impl Operation for PushClassFieldInitializer {
    const NAME: &'static str = "PushClassFieldInitializer";
    const INSTRUCTION: &'static str = "INST - PushClassFieldInitializer";
    const COST: u8 = 3;
}
