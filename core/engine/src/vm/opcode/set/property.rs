use crate::JsExpect;
use crate::JsValue;
use crate::value::{JsVariant, PropertyAccess};
use crate::vm::opcode::{IndexOperand, RegisterOperand};
use crate::{
    Context, JsNativeError, JsResult,
    builtins::Array,
    builtins::function::set_function_name,
    builtins::typed_array::typed_array_set_index,
    object::{
        IndexedProperties, internal_methods::InternalMethodPropertyContext,
        shape::slot::SlotAttributes,
    },
    property::{PropertyDescriptor, PropertyKey},
    string::StaticJsStrings,
    vm::{IndexedKind, opcode::Operation},
};
use boa_macros::js_str;

/// Try an ordinary cached write or a guarded array length update without cloning the receiver.
#[inline(always)]
pub(crate) fn try_write_by_name(
    target: &JsValue,
    value: JsValue,
    context: &Context,
    index: IndexOperand,
) -> Result<(), JsValue> {
    let Some(object) = target.as_object_borrowed() else {
        return Err(value);
    };
    let ic = &context.vm.frame().code_block().ic[usize::from(index)];
    if !object.can_cache_named_write(&ic.name) {
        if ic.name == StaticJsStrings::LENGTH
            && let Some(len) = value.as_i32().and_then(|n| u32::try_from(n).ok())
            && Array::try_set_length(&object, len, context.intrinsics())
        {
            return Ok(());
        }
        return Err(value);
    }

    let Ok(mut object) = object.try_borrow_mut() else {
        return Err(value);
    };
    ic.write_data(&mut object, value)
}

#[cold]
pub(crate) fn set_by_name_index<const SAME_RECEIVER: bool>(
    value: JsValue,
    target: &JsValue,
    receiver: &JsValue,
    index: usize,
    context: &mut Context,
) -> JsResult<()> {
    if SAME_RECEIVER
        && let Some(object) = target.as_object_borrowed()
        && let Some(setter) = crate::vm::inline_cache::write_cached_through_chain(
            &object,
            &context.vm.frame().code_block().ic[index],
        )
    {
        if setter.is_undefined() {
            if context.vm.frame().is_strict() {
                let name = &context.vm.frame().code_block().ic[index].name;
                return Err(JsNativeError::typ()
                    .with_message(format!(
                        "cannot set non-writable property: {}",
                        name.to_std_string_escaped()
                    ))
                    .into());
            }
            return Ok(());
        }
        setter.call(receiver, &[value], context)?;
        return Ok(());
    }
    let ic = &context.vm.frame().code_block().ic[index];
    if let Some(error) = target.nullish_access_error(PropertyAccess::Set, &ic.name.clone().into()) {
        return Err(error);
    }
    let object = target.to_object(context)?;
    let ic = &context.vm.frame().code_block().ic[index];
    let name: PropertyKey = ic.name.clone().into();

    let cacheable = SAME_RECEIVER
        && target.is_object()
        && !matches!(name, PropertyKey::Index(_))
        && object.can_cache_named_write(&ic.name)
        && !ic.megamorphic.get();
    let before = if cacheable {
        let object = object.borrow();
        object.shape().is_shared().then(|| object.shape().clone())
    } else {
        None
    };

    let context = &mut InternalMethodPropertyContext::new(context);
    let succeeded = object.__set__(name.clone(), value, receiver.clone(), context)?;
    if !succeeded && context.vm.frame().is_strict() {
        return Err(JsNativeError::typ()
            .with_message(format!("cannot set non-writable property: {name}"))
            .into());
    }

    if succeeded && cacheable {
        let slot = *context.slot();
        let ic = &context.vm.frame().code_block().ic[index];
        let object = object.borrow();
        if slot.is_cacheable()
            && !slot.attributes.contains(SlotAttributes::PROTOTYPE)
            && !slot.attributes.is_accessor_descriptor()
            && slot.attributes.contains(SlotAttributes::WRITABLE)
        {
            ic.set(object.shape(), slot);
        }
        if let Some(before) = before {
            ic.cache_addition(&name, &before, &object);
        }
    }

    Ok(())
}

#[cold]
fn set_by_name<const SAME_RECEIVER: bool>(
    value: JsValue,
    target: &JsValue,
    receiver: &JsValue,
    index: IndexOperand,
    context: &mut Context,
) -> JsResult<()> {
    set_by_name_index::<SAME_RECEIVER>(value, target, receiver, usize::from(index), context)
}

/// `SetPropertyByName` implements the Opcode Operation for `Opcode::SetPropertyByName`
///
/// Operation:
///  - Sets a property by name of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertyByName;

impl SetPropertyByName {
    #[inline(always)]
    pub(crate) fn operation(
        (value, object, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let value = context.vm.get_register(value.into()).clone();
        let target = context.vm.get_register(object.into());
        match try_write_by_name(target, value, context, index) {
            Ok(()) => Ok(()),
            Err(value) => {
                let target = target.clone();
                set_by_name::<true>(value, &target, &target, index, context)
            }
        }
    }
}

impl Operation for SetPropertyByNameWithThis {
    const NAME: &'static str = "SetPropertyByNameWithThis";
    const INSTRUCTION: &'static str = "INST - SetPropertyByNameWithThis";
    const COST: u8 = 4;
}

/// `SetPropertyByNameWithThis` implements the Opcode Operation for `Opcode::SetPropertyByNameWithThis`
///
/// Operation:
///  - Sets a property by name of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertyByNameWithThis;

impl SetPropertyByNameWithThis {
    #[inline(always)]
    pub(crate) fn operation(
        (value, receiver, object, index): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let value = context.vm.get_register(value.into()).clone();
        let target = context.vm.get_register(object.into()).clone();
        let receiver = context.vm.get_register(receiver.into()).clone();
        set_by_name::<false>(value, &target, &receiver, index, context)
    }
}

impl Operation for SetPropertyByName {
    const NAME: &'static str = "SetPropertyByName";
    const INSTRUCTION: &'static str = "INST - SetPropertyByName";
    const COST: u8 = 4;
}

/// `SetPropertyByValue` implements the Opcode Operation for `Opcode::SetPropertyByValue`
///
/// Operation:
///  - Sets a property by value of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertyByValue;

/// Map the current `IndexedProperties` kind to an [`IndexedKind`] discriminant,
/// or `None` if it has absent elements.
#[inline]
fn indexed_properties_write_kind(props: &IndexedProperties) -> Option<IndexedKind> {
    match props.as_ref() {
        crate::object::IndexedPropertiesRef::DenseI32(_) => Some(IndexedKind::DenseI32),
        crate::object::IndexedPropertiesRef::DenseF64(_) => Some(IndexedKind::DenseF64),
        crate::object::IndexedPropertiesRef::DenseElement(_) => Some(IndexedKind::DenseElement),
        crate::object::IndexedPropertiesRef::DenseReadOnlyElement(_)
        | crate::object::IndexedPropertiesRef::HoleyElement(_)
        | crate::object::IndexedPropertiesRef::SparseElement(_)
        | crate::object::IndexedPropertiesRef::SparseProperty(_) => None,
    }
}

impl SetPropertyByValue {
    #[inline(always)]
    pub(crate) fn operation(
        (value, key, receiver, object, ic_index): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let same_receiver = usize::from(receiver) == usize::from(object);
        if same_receiver
            && let Some(index) = context.vm.get_register(key.into()).as_integer32()
            && index >= 0
            && let Some(array) = context.vm.get_register(object.into()).as_object_borrowed()
            && array.is_array()
            && let Ok(mut target) = array.try_borrow_mut()
            && (!context.collects_jit_feedback()
                || context.vm.frame().code_block().element_ic[usize::from(ic_index)]
                    .matches(target.shape())
                    .is_some())
            && target
                .properties_mut()
                .replace_element(index as u32, context.vm.get_register(value.into()))
        {
            return Ok(());
        }
        if same_receiver
            && let Some(index) = context.vm.get_register(key.into()).as_integer32()
            && index >= 0
            && context.vm.get_register(value.into()).is_number()
            && let Some(array) = context.vm.get_register(object.into()).as_object()
        {
            let value = context.vm.get_register(value.into()).clone();
            if typed_array_set_index(&array, index as u32, &value, context) {
                return Ok(());
            }
        }

        let value = context.vm.get_register(value.into()).clone();
        let key = context.vm.get_register(key.into()).clone();
        let receiver = context.vm.get_register(receiver.into()).clone();
        let object = if same_receiver {
            receiver.clone()
        } else {
            context.vm.get_register(object.into()).clone()
        };
        if let Some(error) = object.nullish_access_error(PropertyAccess::Set, &key) {
            return Err(error);
        }
        let object = object.to_object(context)?;

        let key = key.to_property_key(context)?;

        // Existing dense elements are writable even when an array is non-extensible.
        if same_receiver
            && object.is_array()
            && let PropertyKey::Index(index) = &key
            && let Ok(mut target) = object.try_borrow_mut()
            && target.properties_mut().replace_element(index.get(), &value)
        {
            if context.collects_jit_feedback()
                && let Some(kind) =
                    indexed_properties_write_kind(target.properties().indexed_properties())
            {
                drop(target);
                let ic = &context.vm.frame().code_block().element_ic[usize::from(ic_index)];
                ic.seed(object.borrow().shape(), kind);
            }
            return Ok(());
        }

        let succeeded = object.__set__(key.clone(), value, receiver, &mut context.into())?;
        if !succeeded && context.vm.frame().is_strict() {
            return Err(JsNativeError::typ()
                .with_message(format!("cannot set non-writable property: {key}"))
                .into());
        }

        Ok(())
    }
}

impl Operation for SetPropertyByValue {
    const NAME: &'static str = "SetPropertyByValue";
    const INSTRUCTION: &'static str = "INST - SetPropertyByValue";
    const COST: u8 = 4;
}

/// `SetPropertyGetterByName` implements the Opcode Operation for `Opcode::SetPropertyGetterByName`
///
/// Operation:
///  - Sets a getter property by name of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertyGetterByName;

impl SetPropertyGetterByName {
    #[inline(always)]
    pub(crate) fn operation(
        (object, value, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let object = context.vm.get_register(object.into()).clone();
        let value = context.vm.get_register(value.into()).clone();
        let name = context
            .vm
            .frame()
            .code_block()
            .constant_string(index.into())
            .into();

        let object = object.to_object(context)?;
        let set = object
            .__get_own_property__(&name, &mut InternalMethodPropertyContext::new(context))?
            .as_ref()
            .and_then(PropertyDescriptor::set)
            .cloned();
        object.__define_own_property__(
            &name,
            PropertyDescriptor::builder()
                .maybe_get(Some(value.clone()))
                .maybe_set(set)
                .enumerable(true)
                .configurable(true)
                .build(),
            &mut InternalMethodPropertyContext::new(context),
        )?;
        Ok(())
    }
}

impl Operation for SetPropertyGetterByName {
    const NAME: &'static str = "SetPropertyGetterByName";
    const INSTRUCTION: &'static str = "INST - SetPropertyGetterByName";
    const COST: u8 = 4;
}

/// `SetPropertyGetterByValue` implements the Opcode Operation for `Opcode::SetPropertyGetterByValue`
///
/// Operation:
///  - Sets a getter property by value of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertyGetterByValue;

impl SetPropertyGetterByValue {
    #[inline(always)]
    pub(crate) fn operation(
        (value, key, object): (RegisterOperand, RegisterOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let value = context.vm.get_register(value.into()).clone();
        let key = context.vm.get_register(key.into()).clone();
        let object = context.vm.get_register(object.into()).clone();
        let object = object.to_object(context)?;
        let name = key.to_property_key(context)?;

        let set = object
            .__get_own_property__(&name, &mut InternalMethodPropertyContext::new(context))?
            .as_ref()
            .and_then(PropertyDescriptor::set)
            .cloned();
        object.__define_own_property__(
            &name,
            PropertyDescriptor::builder()
                .maybe_get(Some(value.clone()))
                .maybe_set(set)
                .enumerable(true)
                .configurable(true)
                .build(),
            &mut InternalMethodPropertyContext::new(context),
        )?;
        Ok(())
    }
}

impl Operation for SetPropertyGetterByValue {
    const NAME: &'static str = "SetPropertyGetterByValue";
    const INSTRUCTION: &'static str = "INST - SetPropertyGetterByValue";
    const COST: u8 = 4;
}

/// `SetPropertySetterByName` implements the Opcode Operation for `Opcode::SetPropertySetterByName`
///
/// Operation:
///  - Sets a setter property by name of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertySetterByName;

impl SetPropertySetterByName {
    #[inline(always)]
    pub(crate) fn operation(
        (object, value, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let object = context.vm.get_register(object.into()).clone();
        let value = context.vm.get_register(value.into()).clone();
        let name = context
            .vm
            .frame()
            .code_block()
            .constant_string(index.into())
            .into();

        let object = object.to_object(context)?;

        let get = object
            .__get_own_property__(&name, &mut InternalMethodPropertyContext::new(context))?
            .as_ref()
            .and_then(PropertyDescriptor::get)
            .cloned();
        object.__define_own_property__(
            &name,
            PropertyDescriptor::builder()
                .maybe_set(Some(value.clone()))
                .maybe_get(get)
                .enumerable(true)
                .configurable(true)
                .build(),
            &mut InternalMethodPropertyContext::new(context),
        )?;
        Ok(())
    }
}

impl Operation for SetPropertySetterByName {
    const NAME: &'static str = "SetPropertySetterByName";
    const INSTRUCTION: &'static str = "INST - SetPropertySetterByName";
    const COST: u8 = 4;
}

/// `SetPropertySetterByValue` implements the Opcode Operation for `Opcode::SetPropertySetterByValue`
///
/// Operation:
///  - Sets a setter property by value of an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetPropertySetterByValue;

impl SetPropertySetterByValue {
    #[inline(always)]
    pub(crate) fn operation(
        (value, key, object): (RegisterOperand, RegisterOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let value = context.vm.get_register(value.into()).clone();
        let key = context.vm.get_register(key.into()).clone();
        let object = context.vm.get_register(object.into()).clone();

        let object = object.to_object(context)?;
        let name = key.to_property_key(context)?;

        let get = object
            .__get_own_property__(&name, &mut InternalMethodPropertyContext::new(context))?
            .as_ref()
            .and_then(PropertyDescriptor::get)
            .cloned();
        object.__define_own_property__(
            &name,
            PropertyDescriptor::builder()
                .maybe_set(Some(value.clone()))
                .maybe_get(get)
                .enumerable(true)
                .configurable(true)
                .build(),
            &mut InternalMethodPropertyContext::new(context),
        )?;
        Ok(())
    }
}

impl Operation for SetPropertySetterByValue {
    const NAME: &'static str = "SetPropertySetterByValue";
    const INSTRUCTION: &'static str = "INST - SetPropertySetterByValue";
    const COST: u8 = 4;
}

/// `SetFunctionName` implements the Opcode Operation for `Opcode::SetFunctionName`
///
/// Operation:
///  - Sets the name of a function object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SetFunctionName;

impl SetFunctionName {
    #[inline(always)]
    pub(crate) fn operation(
        (function, name, prefix): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let function = context.vm.get_register(function.into()).clone();
        let name = context.vm.get_register(name.into()).clone();
        let name = match name.variant() {
            JsVariant::String(name) => PropertyKey::from(name.clone()),
            JsVariant::Symbol(name) => PropertyKey::from(name.clone()),
            _ => unreachable!(),
        };

        let prefix = match u32::from(prefix) {
            1 => Some(js_str!("get")),
            2 => Some(js_str!("set")),
            _ => None,
        };

        set_function_name(
            &function
                .as_object()
                .js_expect("function is not an object")?,
            &name,
            prefix,
            context,
        )?;
        Ok(())
    }
}

impl Operation for SetFunctionName {
    const NAME: &'static str = "SetFunctionName";
    const INSTRUCTION: &'static str = "INST - SetFunctionName";
    const COST: u8 = 4;
}
