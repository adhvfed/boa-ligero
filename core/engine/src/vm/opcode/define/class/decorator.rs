use std::cell::Cell;
use std::rc::Rc;

use boa_gc::{Finalize, Trace};
use boa_macros::js_str;

use crate::{
    Context, JsArgs, JsExpect, JsNativeError, JsObject, JsResult, JsValue, NativeFunction,
    builtins::Array,
    js_string,
    object::{FunctionObjectBuilder, ObjectInitializer},
    property::Attribute,
    vm::opcode::{IndexOperand, Operation, RegisterOperand},
};

/// Element kind tag packed into the low 3 bits of `ApplyElementDecorator::flags`.
pub(crate) const DECORATOR_KIND_METHOD: u32 = 0;
pub(crate) const DECORATOR_KIND_GETTER: u32 = 1;
pub(crate) const DECORATOR_KIND_SETTER: u32 = 2;
pub(crate) const DECORATOR_KIND_FIELD: u32 = 3;
pub(crate) const DECORATOR_KIND_ACCESSOR: u32 = 4;
pub(crate) const DECORATOR_FLAG_STATIC: u32 = 1 << 3;
pub(crate) const DECORATOR_FLAG_PRIVATE: u32 = 1 << 4;

#[derive(Debug, Clone, Trace, Finalize)]
struct AddInitializerCaptures {
    initializers: JsObject,
    #[unsafe_ignore_trace]
    finished: Rc<Cell<bool>>,
}

fn make_add_initializer(
    initializers: JsObject,
    finished: Rc<Cell<bool>>,
    context: &mut Context,
) -> JsObject {
    FunctionObjectBuilder::new(
        context.realm(),
        NativeFunction::from_copy_closure_with_captures(
            |_this, args, captures: &AddInitializerCaptures, context| {
                if captures.finished.get() {
                    return Err(JsNativeError::typ()
                        .with_message(
                            "cannot call addInitializer after decorator execution has finished",
                        )
                        .into());
                }
                let initializer = args.get_or_undefined(0);
                if !initializer.is_callable() {
                    return Err(JsNativeError::typ()
                        .with_message("decorator initializer must be a function")
                        .into());
                }
                let len = captures.initializers.length_of_array_like(context)?;
                captures.initializers.create_data_property_or_throw(
                    len,
                    initializer.clone(),
                    context,
                )?;
                Ok(JsValue::undefined())
            },
            AddInitializerCaptures {
                initializers,
                finished,
            },
        ),
    )
    .name(js_string!("addInitializer"))
    .length(1)
    .build()
    .into()
}

fn ensure_decorator_state(
    state_val: &JsValue,
    context: &mut Context,
) -> JsResult<(JsObject, JsObject, JsObject)> {
    let state_obj = state_val
        .as_object()
        .js_expect("decorator state must be an object")?;
    let metadata = if let Some(m) = state_obj.get(js_str!("metadata"), context)?.as_object() {
        m
    } else {
        let m = JsObject::with_null_proto();
        state_obj.create_data_property_or_throw(js_str!("metadata"), m.clone(), context)?;
        m
    };
    let static_inits = if let Some(a) = state_obj.get(js_str!("staticInits"), context)?.as_object()
    {
        a
    } else {
        let a = Array::array_create(0, None, context)?;
        state_obj.create_data_property_or_throw(js_str!("staticInits"), a.clone(), context)?;
        a
    };
    let inst_inits = if let Some(a) = state_obj.get(js_str!("instInits"), context)?.as_object() {
        a
    } else {
        let a = Array::array_create(0, None, context)?;
        state_obj.create_data_property_or_throw(js_str!("instInits"), a.clone(), context)?;
        a
    };
    Ok((metadata, static_inits, inst_inits))
}

#[derive(Debug, Clone, Trace, Finalize)]
struct PublicKeyCapture {
    key: JsValue,
}

fn make_public_access(
    key: JsValue,
    has_get: bool,
    has_set: bool,
    context: &mut Context,
) -> JsObject {
    let has_fn = FunctionObjectBuilder::new(
        context.realm(),
        NativeFunction::from_copy_closure_with_captures(
            |_this, args, cap: &PublicKeyCapture, context| {
                let obj = args.get_or_undefined(0).to_object(context)?;
                let prop_key = cap.key.to_property_key(context)?;
                Ok(obj.has_property(prop_key, context)?.into())
            },
            PublicKeyCapture { key: key.clone() },
        ),
    )
    .name(js_string!("has"))
    .length(1)
    .build();

    let mut init = ObjectInitializer::new(context);
    init.property(js_str!("has"), has_fn, Attribute::all());

    if has_get {
        let get_fn = FunctionObjectBuilder::new(
            init.context().realm(),
            NativeFunction::from_copy_closure_with_captures(
                |_this, args, cap: &PublicKeyCapture, context| {
                    let obj = args.get_or_undefined(0).to_object(context)?;
                    let prop_key = cap.key.to_property_key(context)?;
                    obj.get(prop_key, context)
                },
                PublicKeyCapture { key: key.clone() },
            ),
        )
        .name(js_string!("get"))
        .length(1)
        .build();
        init.property(js_str!("get"), get_fn, Attribute::all());
    }

    if has_set {
        let set_fn = FunctionObjectBuilder::new(
            init.context().realm(),
            NativeFunction::from_copy_closure_with_captures(
                |_this, args, cap: &PublicKeyCapture, context| {
                    let obj = args.get_or_undefined(0).to_object(context)?;
                    let val = args.get_or_undefined(1).clone();
                    let prop_key = cap.key.to_property_key(context)?;
                    obj.set(prop_key, val, true, context)?;
                    Ok(JsValue::undefined())
                },
                PublicKeyCapture { key },
            ),
        )
        .name(js_string!("set"))
        .length(2)
        .build();
        init.property(js_str!("set"), set_fn, Attribute::all());
    }

    init.build()
}

/// `ApplyClassDecorator` implements the Opcode Operation for `Opcode::ApplyClassDecorator`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ApplyClassDecorator;

impl ApplyClassDecorator {
    #[inline(always)]
    pub(crate) fn operation(
        (class_reg, decorator_reg, name_reg, state_reg): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let class_val = context.vm.get_register(class_reg.into()).clone();
        let decorator_val = context.vm.get_register(decorator_reg.into()).clone();
        let name_val = context.vm.get_register(name_reg.into()).clone();
        let state_val = context.vm.get_register(state_reg.into()).clone();

        let decorator = decorator_val.as_callable().ok_or_else(|| {
            JsNativeError::typ().with_message("class decorator is not a function")
        })?;

        let (metadata, class_inits, _) = ensure_decorator_state(&state_val, context)?;
        let finished = Rc::new(Cell::new(false));
        let add_initializer = make_add_initializer(class_inits, Rc::clone(&finished), context);

        let ctx_obj = ObjectInitializer::new(context)
            .property(js_str!("kind"), js_string!("class"), Attribute::all())
            .property(js_str!("name"), name_val, Attribute::all())
            .property(js_str!("addInitializer"), add_initializer, Attribute::all())
            .property(js_str!("metadata"), metadata, Attribute::all())
            .build();

        let result = decorator.call(&JsValue::undefined(), &[class_val, ctx_obj.into()], context);
        finished.set(true);
        let result = result?;

        if !result.is_undefined() {
            if !result.is_constructor() {
                return Err(JsNativeError::typ()
                    .with_message("class decorator must return a constructor or undefined")
                    .into());
            }
            context.vm.set_register(class_reg.into(), result);
        }

        Ok(())
    }
}

impl Operation for ApplyClassDecorator {
    const NAME: &'static str = "ApplyClassDecorator";
    const INSTRUCTION: &'static str = "INST - ApplyClassDecorator";
    const COST: u8 = 8;
}

/// `ApplyElementDecorator` implements the Opcode Operation for `Opcode::ApplyElementDecorator`.
///
/// Expects `decorator_state` pushed onto the VM stack (popped immediately).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ApplyElementDecorator;

impl ApplyElementDecorator {
    #[inline(always)]
    pub(crate) fn operation(
        (target_reg, decorator_reg, name_reg, flags): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            IndexOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        // Pop state immediately so the stack stays balanced on abrupt completion.
        let state_val = context.vm.stack.pop();
        let target_val = context.vm.get_register(target_reg.into()).clone();
        let decorator_val = context.vm.get_register(decorator_reg.into()).clone();
        let name_val = context.vm.get_register(name_reg.into()).clone();

        let decorator = decorator_val.as_callable().ok_or_else(|| {
            JsNativeError::typ().with_message("class element decorator is not a function")
        })?;

        let flags_raw = u32::from(flags);
        let kind = flags_raw & 0b111;
        let is_static = (flags_raw & DECORATOR_FLAG_STATIC) != 0;
        let is_private = (flags_raw & DECORATOR_FLAG_PRIVATE) != 0;

        let kind_str = match kind {
            DECORATOR_KIND_METHOD => js_string!("method"),
            DECORATOR_KIND_GETTER => js_string!("getter"),
            DECORATOR_KIND_SETTER => js_string!("setter"),
            DECORATOR_KIND_FIELD => js_string!("field"),
            DECORATOR_KIND_ACCESSOR => js_string!("accessor"),
            _ => unreachable!("invalid decorator element kind"),
        };

        let (metadata, static_inits, inst_inits) = ensure_decorator_state(&state_val, context)?;
        let target_inits = if is_static { static_inits } else { inst_inits };
        let finished = Rc::new(Cell::new(false));
        let add_initializer = make_add_initializer(target_inits, Rc::clone(&finished), context);

        let has_get = matches!(
            kind,
            DECORATOR_KIND_METHOD
                | DECORATOR_KIND_GETTER
                | DECORATOR_KIND_FIELD
                | DECORATOR_KIND_ACCESSOR
        );
        let has_set = matches!(
            kind,
            DECORATOR_KIND_SETTER | DECORATOR_KIND_FIELD | DECORATOR_KIND_ACCESSOR
        );
        let access_obj = if is_private {
            ObjectInitializer::new(context).build()
        } else {
            make_public_access(name_val.clone(), has_get, has_set, context)
        };

        let ctx_obj = ObjectInitializer::new(context)
            .property(js_str!("kind"), kind_str, Attribute::all())
            .property(js_str!("name"), name_val, Attribute::all())
            .property(js_str!("static"), is_static, Attribute::all())
            .property(js_str!("private"), is_private, Attribute::all())
            .property(js_str!("access"), access_obj, Attribute::all())
            .property(js_str!("addInitializer"), add_initializer, Attribute::all())
            .property(js_str!("metadata"), metadata, Attribute::all())
            .build();

        let arg_target = if kind == DECORATOR_KIND_FIELD {
            JsValue::undefined()
        } else {
            target_val.clone()
        };

        let result = decorator.call(
            &JsValue::undefined(),
            &[arg_target, ctx_obj.into()],
            context,
        );
        finished.set(true);
        let result = result?;

        match kind {
            DECORATOR_KIND_METHOD | DECORATOR_KIND_GETTER | DECORATOR_KIND_SETTER => {
                if !result.is_undefined() {
                    if !result.is_callable() {
                        return Err(JsNativeError::typ()
                            .with_message("decorator must return a function or undefined")
                            .into());
                    }
                    context.vm.set_register(target_reg.into(), result);
                }
            }
            DECORATOR_KIND_FIELD => {
                if !result.is_undefined() {
                    if !result.is_callable() {
                        return Err(JsNativeError::typ()
                            .with_message("field decorator must return a function or undefined")
                            .into());
                    }
                    let list = if let Some(arr) = target_val.as_object() {
                        arr
                    } else {
                        let arr = Array::array_create(0, None, context)?;
                        context
                            .vm
                            .set_register(target_reg.into(), arr.clone().into());
                        arr
                    };
                    let len = list.length_of_array_like(context)?;
                    list.create_data_property_or_throw(len, result, context)?;
                }
            }
            DECORATOR_KIND_ACCESSOR => {
                if !result.is_undefined() {
                    let result_obj = result.as_object().ok_or_else(|| {
                        JsNativeError::typ()
                            .with_message("accessor decorator must return an object or undefined")
                    })?;
                    let target_obj = target_val
                        .as_object()
                        .js_expect("accessor decorator target must be an object")?;
                    let new_get = result_obj.get(js_str!("get"), context)?;
                    if !new_get.is_undefined() {
                        if !new_get.is_callable() {
                            return Err(JsNativeError::typ()
                                .with_message("accessor decorator get must be a function")
                                .into());
                        }
                        target_obj.set(js_str!("get"), new_get, true, context)?;
                    }
                    let new_set = result_obj.get(js_str!("set"), context)?;
                    if !new_set.is_undefined() {
                        if !new_set.is_callable() {
                            return Err(JsNativeError::typ()
                                .with_message("accessor decorator set must be a function")
                                .into());
                        }
                        target_obj.set(js_str!("set"), new_set, true, context)?;
                    }
                    let new_init = result_obj.get(js_str!("init"), context)?;
                    if !new_init.is_undefined() {
                        if !new_init.is_callable() {
                            return Err(JsNativeError::typ()
                                .with_message("accessor decorator init must be a function")
                                .into());
                        }
                        let inits = if let Some(arr) =
                            target_obj.get(js_str!("inits"), context)?.as_object()
                        {
                            arr
                        } else {
                            let arr = Array::array_create(0, None, context)?;
                            target_obj.set(js_str!("inits"), arr.clone(), true, context)?;
                            arr
                        };
                        let len = inits.length_of_array_like(context)?;
                        inits.create_data_property_or_throw(len, new_init, context)?;
                    }
                }
            }
            _ => unreachable!("invalid decorator element kind"),
        }

        Ok(())
    }
}

impl Operation for ApplyElementDecorator {
    const NAME: &'static str = "ApplyElementDecorator";
    const INSTRUCTION: &'static str = "INST - ApplyElementDecorator";
    const COST: u8 = 8;
}
