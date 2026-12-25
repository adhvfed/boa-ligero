use boa_string::StaticJsStrings;

use crate::{
    Context, JsResult, JsValue,
    builtins::typed_array::typed_array_get_index,
    js_string,
    object::{IndexedProperties, internal_methods::InternalMethodPropertyContext},
    property::PropertyKey,
    value::PropertyAccess,
    vm::{
        IndexedKind,
        inline_cache::{
            CachedRead, InlineCache, read_cached_through_chain, read_data_of_primitive,
        },
        opcode::{IndexOperand, Operation, RegisterOperand},
    },
};

/// Load a named data property using the source register's borrowed object.
#[inline(always)]
pub(crate) fn try_read_by_name<const LENGTH: bool>(
    source: &JsValue,
    context: &Context,
    index: IndexOperand,
) -> Option<JsValue> {
    let object = source.as_object_borrowed()?;
    if LENGTH && object.is_array() {
        return Some(object.borrow().properties().storage[0].clone());
    }
    let ic = &context.vm.frame().code_block().ic[usize::from(index)];
    ic.read_named_data::<false>(&object)
}

/// Like [`try_read_by_name`], and it also reads a data property, or a property that the chain does
/// not have, through a chain entry. For callers outside the interpreter's opcode handlers, which
/// reach the chain entries through the slow path.
#[inline]
#[cfg_attr(
    not(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    )),
    allow(dead_code, reason = "only the native JIT calls it")
)]
pub(crate) fn try_read_by_name_or_chain<const LENGTH: bool>(
    source: &JsValue,
    context: &Context,
    index: IndexOperand,
) -> Option<JsValue> {
    if let Some(value) = try_read_by_name::<LENGTH>(source, context, index) {
        return Some(value);
    }
    let object = source.as_object_borrowed()?;
    if !object.uses_ordinary_named_reads() {
        return None;
    }
    context.vm.frame().code_block().ic[usize::from(index)].read_chain_value(&object)
}

/// Load a named data property of a primitive receiver, such as a method of `String.prototype`
/// read from a string.
#[inline(never)]
fn try_read_of_primitive(
    source: &JsValue,
    context: &Context,
    index: IndexOperand,
) -> Option<JsValue> {
    let constructors = context.intrinsics().constructors();
    let prototype = if source.is_string() {
        constructors.string().prototype_ref()
    } else if source.is_number() {
        constructors.number().prototype_ref()
    } else if source.is_boolean() {
        constructors.boolean().prototype_ref()
    } else {
        return None;
    };
    let value = read_data_of_primitive(
        prototype,
        &context.vm.frame().code_block().ic[usize::from(index)],
    );
    #[cfg(test)]
    if value.is_some() {
        context
            .vm
            .primitive_reads
            .set(context.vm.primitive_reads.get() + 1);
    }
    value
}

#[cold]
fn get_by_name<const LENGTH: bool>(
    (dst, source, receiver, index): (RegisterOperand, &JsValue, &JsValue, IndexOperand),
    context: &mut Context,
) -> JsResult<()> {
    if LENGTH && let Some(string) = source.as_string() {
        context
            .vm
            .set_register(dst.into(), (string.len() as u32).into());
        return Ok(());
    }

    if !source.is_object()
        && let Some(value) = try_read_of_primitive(source, context, index)
    {
        context.vm.set_register(dst.into(), value);
        return Ok(());
    }

    // Methods on a shared prototype, read through many receiver shapes, miss
    // the cache every time. Ordinary data properties need no descriptor.
    if let Some(object) = source.as_object_borrowed()
        && let Some(read) = read_cached_through_chain(
            &object,
            &context.vm.frame().code_block().ic[usize::from(index)],
        )
    {
        let value = match read {
            CachedRead::Value(value) => value,
            // An accessor without a getter reads as `undefined`. Otherwise the getter runs
            // as `ordinary_get` runs it, and it can run any JavaScript.
            CachedRead::Getter(getter) if getter.is_undefined() => getter,
            CachedRead::Getter(getter) => {
                #[cfg(test)]
                context
                    .vm
                    .getter_reads
                    .set(context.vm.getter_reads.get() + 1);
                getter.call(receiver, &[], context)?
            }
        };
        context.vm.set_register(dst.into(), value);
        return Ok(());
    }

    // Slow path: primitives need `base_class()` to find their prototype
    // (Number.prototype, String.prototype, etc.) without wrapping; object
    // values reach this when the IC missed.
    let ic = &context.vm.frame().code_block().ic[usize::from(index)];
    if let Some(error) = source.nullish_access_error(PropertyAccess::Read, &ic.name.clone().into())
    {
        return Err(error);
    }
    let object = source.base_class(context)?;

    if !source.is_object() || !object.has_ordinary_internal_methods() {
        ic.observe_non_ordinary();
    }

    let key: PropertyKey = ic.name.clone().into();
    // A getter can change the layouts that the cache entry depends on.
    let snapshot = object
        .uses_ordinary_property_reads()
        .then(|| InlineCache::getter_snapshot(&object.borrow()));

    let context = &mut InternalMethodPropertyContext::new(context);
    let result = object.__get__(&key, receiver.clone(), context)?;

    let slot = *context.slot();
    if slot.is_cacheable() {
        let ic = &context.vm.frame().code_block.ic[usize::from(index)];
        if slot.attributes.is_accessor_descriptor() {
            if let Some(snapshot) = &snapshot {
                ic.set_getter(snapshot, &object.borrow(), slot);
            }
        } else {
            ic.set(object.borrow().shape(), slot);
        }
    }

    context.vm.set_register(dst.into(), result);
    Ok(())
}

/// Map the current indexed storage to the element-read IC's discriminant.
#[inline]
fn indexed_properties_read_kind(props: &IndexedProperties) -> IndexedKind {
    match props.as_ref() {
        crate::object::IndexedPropertiesRef::DenseI32(_) => IndexedKind::DenseI32,
        crate::object::IndexedPropertiesRef::DenseF64(_) => IndexedKind::DenseF64,
        crate::object::IndexedPropertiesRef::DenseElement(_) => IndexedKind::DenseElement,
        crate::object::IndexedPropertiesRef::DenseReadOnlyElement(_)
        | crate::object::IndexedPropertiesRef::HoleyElement(_)
        | crate::object::IndexedPropertiesRef::SparseElement(_)
        | crate::object::IndexedPropertiesRef::SparseProperty(_) => IndexedKind::SparseData,
    }
}

fn get_by_value<const PUSH_KEY: bool>(
    (dst, key, receiver, object, ic_index): (
        RegisterOperand,
        RegisterOperand,
        RegisterOperand,
        RegisterOperand,
        IndexOperand,
    ),
    context: &mut Context,
) -> JsResult<()> {
    // A real array's own indexed data needs no shape guard when no native
    // tier needs element feedback. Other receivers use the cached shape.
    {
        let key_val = context.vm.get_register(key.into());
        // A non-negative i32 is a valid array index candidate.
        if let Some(raw_key) = key_val.as_integer32()
            && raw_key >= 0
        {
            let base_val = context.vm.get_register(object.into());
            if let Some(obj_ref) = base_val.as_object_borrowed() {
                let obj_borrow = obj_ref.borrow();
                if ((obj_ref.is_array() && !context.collects_jit_feedback())
                    || context.vm.frame().code_block().element_ic[usize::from(ic_index)]
                        .matches(obj_borrow.shape())
                        .is_some())
                    && let Some(element) = obj_borrow
                        .properties()
                        .get_indexed_data_property(raw_key as u32)
                {
                    drop(obj_borrow);
                    // For `GetPropertyByValuePush` we must also store
                    // the key back. The register already holds the
                    // correct integer value, so nothing extra is needed
                    // (the caller placed the key there).
                    context.vm.set_register(dst.into(), element);
                    return Ok(());
                }
                drop(obj_borrow);
                if let Some(element) = typed_array_get_index(&obj_ref, raw_key as u32) {
                    context.vm.set_register(dst.into(), element);
                    return Ok(());
                }
            }
        }
    }

    // --- General path: key conversion + property lookup ---
    let key_value = context.vm.get_register(key.into()).clone();
    let base = context.vm.get_register(object.into()).clone();
    if let Some(error) = base.nullish_access_error(PropertyAccess::Read, &key_value) {
        return Err(error);
    }
    let object = base.base_class(context)?;
    let key_value = key_value.to_property_key(context)?;

    // Fast paths for string indexing and `length`:
    //
    // NOTE: Since we’re using the prototype returned directly by `base_class()`,
    //       we need to handle string primitives separately due to the
    //       string exotic internal methods.
    match &key_value {
        PropertyKey::Index(index) => {
            if object.uses_ordinary_property_reads() {
                let object_borrowed = object.borrow();
                if let Some(element) = object_borrowed
                    .properties()
                    .get_indexed_data_property(index.get())
                {
                    // Seed the element IC so the next execution of this site
                    // can hit the fast path above, skipping base_class/to_property_key.
                    let kind = indexed_properties_read_kind(
                        object_borrowed.properties().indexed_properties(),
                    );
                    let shape = object_borrowed.shape().clone();
                    drop(object_borrowed);
                    let ic = &context.vm.frame().code_block().element_ic[usize::from(ic_index)];
                    ic.seed(&shape, kind);

                    if PUSH_KEY {
                        context.vm.set_register(key.into(), key_value.into());
                    }
                    context.vm.set_register(dst.into(), element);
                    return Ok(());
                }
            } else if let Some(string) = base.as_string()
                && let Some(char) = string.code_unit_at(index.get() as usize)
            {
                // Out-of-range indices fall through to the slow path,
                // so that the prototype chain is checked.
                if PUSH_KEY {
                    context.vm.set_register(key.into(), key_value.into());
                }
                context
                    .vm
                    .set_register(dst.into(), js_string!([char].as_slice()).into());
                return Ok(());
            }
        }
        PropertyKey::String(string) if *string == StaticJsStrings::LENGTH => {
            if let Some(string) = base.as_string() {
                let value = string.len().into();

                if PUSH_KEY {
                    context.vm.set_register(key.into(), key_value.into());
                }
                context.vm.set_register(dst.into(), value);
                return Ok(());
            }
        }
        _ => {}
    }

    let receiver = context.vm.get_register(receiver.into());

    // Slow path: generic internal method lookup.
    let result = object.__get__(
        &key_value,
        receiver.clone(),
        &mut InternalMethodPropertyContext::new(context),
    )?;

    if PUSH_KEY {
        context.vm.set_register(key.into(), key_value.into());
    }
    context.vm.set_register(dst.into(), result);
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GetLengthProperty;

impl GetLengthProperty {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, object, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        if let Some(result) = {
            let source = context.vm.get_register(object.into());
            try_read_by_name::<true>(source, context, index)
        } {
            context.vm.set_register(dst.into(), result);
            return Ok(());
        }
        let object = context.vm.get_register(object.into()).clone();
        get_by_name::<true>((dst, &object, &object, index), context)
    }
}

impl Operation for GetLengthProperty {
    const NAME: &'static str = "GetLengthProperty";
    const INSTRUCTION: &'static str = "INST - GetLengthProperty";
    const COST: u8 = 4;
}

/// `GetPropertyByName` implements the Opcode Operation for `Opcode::GetPropertyByName`
///
/// Operation:
///  - Get a property by name from an object.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetPropertyByName;

impl GetPropertyByName {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, object, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        if let Some(result) = {
            let source = context.vm.get_register(object.into());
            try_read_by_name::<false>(source, context, index)
        } {
            context.vm.set_register(dst.into(), result);
            return Ok(());
        }
        let object = context.vm.get_register(object.into()).clone();
        get_by_name::<false>((dst, &object, &object, index), context)
    }
}

impl Operation for GetPropertyByName {
    const NAME: &'static str = "GetPropertyByName";
    const INSTRUCTION: &'static str = "INST - GetPropertyByName";
    const COST: u8 = 4;
}

/// `GetPropertyByNameWithThis` implements the Opcode Operation for `Opcode::GetPropertyByNameWithThis`
///
/// Operation:
///  - Get a property by name from an object with this.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetPropertyByNameWithThis;

impl GetPropertyByNameWithThis {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, receiver, value, index): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        if let Some(result) = {
            let source = context.vm.get_register(value.into());
            try_read_by_name::<false>(source, context, index)
        } {
            context.vm.set_register(dst.into(), result);
            return Ok(());
        }
        let receiver = context.vm.get_register(receiver.into()).clone();
        let object = context.vm.get_register(value.into()).clone();
        get_by_name::<false>((dst, &object, &receiver, index), context)
    }
}

impl Operation for GetPropertyByNameWithThis {
    const NAME: &'static str = "GetPropertyByNameWithThis";
    const INSTRUCTION: &'static str = "INST - GetPropertyByNameWithThis";
    const COST: u8 = 4;
}

/// `GetPropertyByValue` implements the Opcode Operation for `Opcode::GetPropertyByValue`
///
/// Operation:
///  - Get a property by value from an object and store it in dst.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetPropertyByValue;

impl GetPropertyByValue {
    #[inline(always)]
    pub(crate) fn operation(
        args: (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        get_by_value::<false>(args, context)
    }
}

impl Operation for GetPropertyByValue {
    const NAME: &'static str = "GetPropertyByValue";
    const INSTRUCTION: &'static str = "INST - GetPropertyByValue";
    const COST: u8 = 4;
}

/// `GetPropertyByValuePush` implements the Opcode Operation for `Opcode::GetPropertyByValuePush`
///
/// Operation:
///  - Get a property by value from an object and store the key and value in registers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetPropertyByValuePush;

impl GetPropertyByValuePush {
    #[inline(always)]
    pub(crate) fn operation(
        args: (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        get_by_value::<true>(args, context)
    }
}

impl Operation for GetPropertyByValuePush {
    const NAME: &'static str = "GetPropertyByValuePush";
    const INSTRUCTION: &'static str = "INST - GetPropertyByValuePush";
    const COST: u8 = 4;
}
