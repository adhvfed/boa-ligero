use crate::{
    Context, JsExpect, JsResult,
    builtins::function::OrdinaryFunction,
    object::JsFunction,
    vm::opcode::{IndexOperand, Operation, RegisterOperand, set::with_class_private_name},
};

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
        let function = function
            .as_object()
            .js_expect("field value must be function object")?;
        let class = class
            .as_object()
            .js_expect("class must be function object")?;

        function
            .downcast_mut::<OrdinaryFunction>()
            .js_expect("field value must be function object")?
            .set_home_object(class.clone());

        class
            .downcast_mut::<OrdinaryFunction>()
            .js_expect("class must be function object")?
            .push_field(
                name.clone(),
                JsFunction::from_object_unchecked(function.clone()),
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
        let class = context.vm.get_register(class.into());
        let function = context.vm.get_register(function.into());

        let function = function
            .as_object()
            .js_expect("field value must be function object")?;
        let class = class
            .as_object()
            .js_expect("class must be function object")?;

        function
            .downcast_mut::<OrdinaryFunction>()
            .js_expect("field value must be function object")?
            .set_home_object(class.clone());

        class
            .downcast_mut::<OrdinaryFunction>()
            .js_expect("class must be function object")?
            .push_field_private(key, JsFunction::from_object_unchecked(function.clone()));
        Ok(())
    }
}

impl Operation for PushClassFieldPrivate {
    const NAME: &'static str = "PushClassFieldPrivate";
    const INSTRUCTION: &'static str = "INST - PushClassFieldPrivate";
    const COST: u8 = 3;
}
