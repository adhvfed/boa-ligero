use boa_ast::scope::{BindingLocator, BindingLocatorScope};

use crate::{
    Context, JsResult, JsValue,
    environments::{Environment, missing_binding_error},
    error::JsNativeError,
    object::internal_methods::InternalMethodPropertyContext,
    property::PropertyKey,
    vm::{
        BindingReference, CallFrame,
        opcode::{IndexOperand, Operation, RegisterOperand},
    },
};

/// Resolves the binding at `index` of the current code block through the environment chain
/// and reads its value. The fast paths of the name reads fall back to it, so it stays out of
/// the interpreter loop.
#[cold]
#[inline(never)]
fn read_resolved_binding(
    index: usize,
    context: &mut Context,
) -> JsResult<(JsValue, BindingLocator)> {
    let mut binding_locator = context.vm.frame().code_block.bindings[index].clone();
    context.find_runtime_binding(&mut binding_locator)?;
    let result = context
        .get_binding(&binding_locator)?
        .ok_or_else(|| missing_binding_error(&binding_locator))?;
    Ok((result, binding_locator))
}

/// `GetName` implements the Opcode Operation for `Opcode::GetName`
///
/// Operation:
///  - Find a binding on the environment chain and store its value in dst.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetName;

impl GetName {
    #[inline(always)]
    pub(crate) fn operation(
        (value, index): (RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        if let Some(result) = Self::try_read(index, context) {
            context.vm.set_register(value.into(), result);
            return Ok(());
        }
        let (result, _) = read_resolved_binding(usize::from(index), context)?;
        context.vm.set_register(value.into(), result);
        Ok(())
    }

    /// Read an initialized declarative binding without repeating name resolution.
    ///
    /// A poisoned environment can redirect the lookup through `with` or `eval`.
    #[inline(always)]
    pub(crate) fn try_read(index: IndexOperand, context: &Context) -> Option<JsValue> {
        if !context.binding_locator_stable() {
            return None;
        }
        let binding = &context.vm.frame().code_block.bindings[usize::from(index)];
        let binding_index = binding.binding_index();
        match binding.scope() {
            BindingLocatorScope::Stack(env_index) => match context.environment_expect(env_index) {
                Environment::Declarative(env) => env.get(binding_index),
                Environment::Object(_) => None,
            },
            BindingLocatorScope::GlobalDeclarative => {
                context.vm.frame().realm.environment().get(binding_index)
            }
            BindingLocatorScope::GlobalObject => None,
        }
    }

    /// Returns a pointer to an initialized declarative binding slot without
    /// cloning its value. The pointer stays valid only while no JavaScript,
    /// GC allocation, or environment mutation occurs.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline(always)]
    pub(crate) fn try_read_slot(index: u32, context: &Context) -> Option<*const JsValue> {
        if !context.binding_locator_stable() {
            return None;
        }
        let binding = &context.vm.frame().code_block.bindings[index as usize];
        let binding_index = binding.binding_index();
        match binding.scope() {
            BindingLocatorScope::Stack(env_index) => match context.environment_expect(env_index) {
                Environment::Declarative(env) => env.jit_slot(binding_index),
                Environment::Object(_) => None,
            },
            BindingLocatorScope::GlobalDeclarative => context
                .vm
                .frame()
                .realm
                .environment()
                .jit_slot(binding_index),
            BindingLocatorScope::GlobalObject => None,
        }
    }
}

impl Operation for GetName {
    const NAME: &'static str = "GetName";
    const INSTRUCTION: &'static str = "INST - GetName";
    const COST: u8 = 4;
}

/// `GetNameGlobal` implements the Opcode Operation for `Opcode::GetNameGlobal`
///
/// Operation:
///  - Find a binding in the global object and store its value in dst.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetNameGlobal;

impl GetNameGlobal {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, index, ic_index): (RegisterOperand, IndexOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let binding_index = usize::from(index);

        // The compiler emits this opcode for global object bindings.
        // Direct eval, `with`, and later scripts' global lexical declarations
        // can redirect the lookup at runtime.
        let frame = context.vm.frame();
        let binding = &frame.code_block.bindings[binding_index];
        debug_assert!(binding.is_global());
        if frame.binding_locators_stable() && !frame.realm.is_global_lex_shadowed(binding.name()) {
            return Self::get_global(dst, ic_index, context);
        }
        Self::operation_redirected(dst, binding_index, ic_index, context)
    }

    /// Reads the binding when direct eval or `with` can redirect the lookup.
    #[cold]
    #[inline(never)]
    fn operation_redirected(
        dst: RegisterOperand,
        binding_index: usize,
        ic_index: IndexOperand,
        context: &mut Context,
    ) -> JsResult<()> {
        let mut binding_locator = context.vm.frame().code_block.bindings[binding_index].clone();
        context.find_runtime_binding(&mut binding_locator)?;

        if binding_locator.is_global() {
            return Self::get_global(dst, ic_index, context);
        }

        let result = context
            .get_binding(&binding_locator)?
            .ok_or_else(|| missing_binding_error(&binding_locator))?;

        context.vm.set_register(dst.into(), result);
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[inline(always)]
    pub(crate) fn try_read(
        index: IndexOperand,
        ic_index: IndexOperand,
        context: &Context,
    ) -> Option<JsValue> {
        let frame = context.vm.frame();
        let binding = &frame.code_block.bindings[usize::from(index)];
        if !frame.binding_locators_stable()
            || !binding.is_global()
            || frame.realm.is_global_lex_shadowed(binding.name())
        {
            return None;
        }
        Self::read_cached_global(frame, ic_index)
    }

    #[inline(always)]
    pub(crate) fn read_cached_global(frame: &CallFrame, ic_index: IndexOperand) -> Option<JsValue> {
        let object = frame.realm.global_object();
        let ic = &frame.code_block().ic[usize::from(ic_index)];
        if !object.uses_ordinary_property_reads() {
            return None;
        }
        #[cfg(not(feature = "trace"))]
        {
            // SAFETY: `frame.realm.global_object()` keeps the global object
            // alive for the duration of this call, and `read_data_unguarded`
            // runs no user code, native code, or GC allocation while its
            // unguarded references are live.
            unsafe {
                let erased = object.try_borrow_unguarded()?;
                ic.read_data_unguarded(erased)
            }
        }
        #[cfg(feature = "trace")]
        ic.read_data(&object.borrow())
    }

    /// Read a binding known to resolve to the global object.
    #[inline(always)]
    fn get_global(
        dst: RegisterOperand,
        ic_index: IndexOperand,
        context: &mut Context,
    ) -> JsResult<()> {
        if let Some(value) = Self::read_cached_global(context.vm.frame(), ic_index) {
            context.vm.set_register(dst.into(), value);
            return Ok(());
        }

        Self::get_global_slow(dst, ic_index, context)
    }

    #[cold]
    fn get_global_slow(
        dst: RegisterOperand,
        ic_index: IndexOperand,
        context: &mut Context,
    ) -> JsResult<()> {
        let object = context.global_object();
        let ic = &context.vm.frame().code_block().ic[usize::from(ic_index)];
        let name = ic.name.clone();
        let key: PropertyKey = name.clone().into();

        let context = &mut InternalMethodPropertyContext::new(context);
        let Some(result) = object.__try_get__(&key, object.clone().into(), context)? else {
            let name = name.to_std_string_escaped();
            return Err(JsNativeError::reference()
                .with_message(format!("{name} is not defined"))
                .into());
        };

        // Cache the property.
        let slot = *context.slot();
        if slot.is_cacheable() && !slot.attributes.is_accessor_descriptor() {
            let ic = &context.vm.frame().code_block.ic[usize::from(ic_index)];
            let object_borrowed = object.borrow();
            let shape = object_borrowed.shape();
            ic.set(shape, slot);
        }

        context.vm.set_register(dst.into(), result);
        Ok(())
    }
}

impl Operation for GetNameGlobal {
    const NAME: &'static str = "GetNameGlobal";
    const INSTRUCTION: &'static str = "INST - GetNameGlobal";
    const COST: u8 = 4;
}

/// `GetNameGlobalAndLocator` is the global-object version of
/// [`GetNameAndLocator`]. It keeps the reference in compact form so the
/// matching `SetNameByLocator` can use the same global property IC.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetNameGlobalAndLocator;

impl GetNameGlobalAndLocator {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, index, ic_index): (RegisterOperand, IndexOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let binding_index = usize::from(index);
        let ic_index = u32::from(ic_index);

        let frame = context.vm.frame();
        let binding = &frame.code_block.bindings[binding_index];
        if frame.binding_locators_stable()
            && binding.is_global()
            && !frame.realm.is_global_lex_shadowed(binding.name())
        {
            GetNameGlobal::get_global(dst, ic_index.into(), context)?;
            context
                .vm
                .push_binding_reference(BindingReference::Global { ic_index });
            return Ok(());
        }

        let (result, binding_locator) = read_resolved_binding(binding_index, context)?;
        context
            .vm
            .push_binding_reference(BindingReference::Locator(binding_locator));
        context.vm.set_register(dst.into(), result);
        Ok(())
    }
}

impl Operation for GetNameGlobalAndLocator {
    const NAME: &'static str = "GetNameGlobalAndLocator";
    const INSTRUCTION: &'static str = "INST - GetNameGlobalAndLocator";
    const COST: u8 = 4;
}

/// `GetLocator` implements the Opcode Operation for `Opcode::GetLocator`
///
/// Operation:
///  - Find a binding on the environment and set the `current_binding` of the current frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetLocator;

impl GetLocator {
    #[inline(always)]
    pub(crate) fn operation(index: IndexOperand, context: &mut Context) -> JsResult<()> {
        let mut binding_locator =
            context.vm.frame().code_block.bindings[usize::from(index)].clone();
        context.find_runtime_binding(&mut binding_locator)?;

        if context.vm.frame().code_block.strict() && binding_locator.is_global() {
            let name = binding_locator.name().clone();
            let object = context.global_object();
            if !object.has_property(PropertyKey::from(name.clone()), context)? {
                context
                    .vm
                    .push_binding_reference(BindingReference::Unresolvable(name));
                return Ok(());
            }
        }

        context
            .vm
            .push_binding_reference(BindingReference::Locator(binding_locator));

        Ok(())
    }
}

/// `GetLocatorGlobal` captures a global-object binding for an assignment whose
/// right-hand side may mutate the environment chain.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetLocatorGlobal;

impl GetLocatorGlobal {
    #[inline(always)]
    pub(crate) fn operation(
        (index, ic_index): (IndexOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let binding_index = usize::from(index);
        let ic_index = u32::from(ic_index);

        let frame = context.vm.frame();
        let binding = &frame.code_block.bindings[binding_index];
        if frame.binding_locators_stable()
            && binding.is_global()
            && !frame.realm.is_global_lex_shadowed(binding.name())
        {
            if context.vm.frame().code_block.strict() {
                let object = context.global_object();
                let ic = &context.vm.frame().code_block.ic[ic_index as usize];
                let found_in_ic = ic.get(object.borrow().shape()).is_some();
                if !found_in_ic {
                    let name = ic.name.clone();
                    if !object.has_property(PropertyKey::from(name.clone()), context)? {
                        context
                            .vm
                            .push_binding_reference(BindingReference::Unresolvable(name));
                        return Ok(());
                    }
                }
            }
            context
                .vm
                .push_binding_reference(BindingReference::Global { ic_index });
            return Ok(());
        }

        let mut binding_locator = context.vm.frame().code_block.bindings[binding_index].clone();
        context.find_runtime_binding(&mut binding_locator)?;
        if context.vm.frame().code_block.strict() && binding_locator.is_global() {
            let name = binding_locator.name().clone();
            let object = context.global_object();
            if !object.has_property(PropertyKey::from(name.clone()), context)? {
                context
                    .vm
                    .push_binding_reference(BindingReference::Unresolvable(name));
                return Ok(());
            }
        }
        context
            .vm
            .push_binding_reference(BindingReference::Locator(binding_locator));
        Ok(())
    }
}

impl Operation for GetLocatorGlobal {
    const NAME: &'static str = "GetLocatorGlobal";
    const INSTRUCTION: &'static str = "INST - GetLocatorGlobal";
    const COST: u8 = 4;
}

impl Operation for GetLocator {
    const NAME: &'static str = "GetLocator";
    const INSTRUCTION: &'static str = "INST - GetLocator";
    const COST: u8 = 4;
}

/// `GetNameAndLocator` implements the Opcode Operation for `Opcode::GetNameAndLocator`
///
/// Operation:
///  - Find a binding on the environment chain and store its value in dst, setting the
///    `current_binding` of the current frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetNameAndLocator;

impl GetNameAndLocator {
    #[inline(always)]
    pub(crate) fn operation(
        (value, index): (RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let mut binding_locator =
            context.vm.frame().code_block.bindings[usize::from(index)].clone();
        context.find_runtime_binding(&mut binding_locator)?;
        let result = context
            .get_binding(&binding_locator)?
            .ok_or_else(|| missing_binding_error(&binding_locator))?;

        context
            .vm
            .push_binding_reference(BindingReference::Locator(binding_locator));
        context.vm.set_register(value.into(), result);
        Ok(())
    }
}

impl Operation for GetNameAndLocator {
    const NAME: &'static str = "GetNameAndLocator";
    const INSTRUCTION: &'static str = "INST - GetNameAndLocator";
    const COST: u8 = 4;
}

/// `GetNameOrUndefined` implements the Opcode Operation for `Opcode::GetNameOrUndefined`
///
/// Operation:
///  - Find a binding on the environment chain and store its value in dst. If the binding does not exist, store undefined.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetNameOrUndefined;

impl GetNameOrUndefined {
    #[inline(always)]
    pub(crate) fn operation(
        (value, index): (RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let mut binding_locator =
            context.vm.frame().code_block.bindings[usize::from(index)].clone();

        context.find_runtime_binding(&mut binding_locator)?;

        let result = if let Some(value) = context.get_binding(&binding_locator)? {
            value
        } else if binding_locator.is_global() {
            JsValue::undefined()
        } else {
            return Err(missing_binding_error(&binding_locator).into());
        };

        context.vm.set_register(value.into(), result);
        Ok(())
    }
}

impl Operation for GetNameOrUndefined {
    const NAME: &'static str = "GetNameOrUndefined";
    const INSTRUCTION: &'static str = "INST - GetNameOrUndefined";
    const COST: u8 = 4;
}

#[cfg(test)]
mod tests {
    use indoc::indoc;

    use crate::{Context, Source, js_string};

    #[test]
    fn global_get_observes_accessors_deletion_and_dynamic_bindings() {
        let mut context = Context::default();
        let value = context
            .eval(Source::from_bytes(indoc! {r#"
                globalThis.roundValue = 1;
                function read() { return roundValue; }
                function shadow() {
                    const readHere = () => roundValue;
                    const before = readHere();
                    eval("var roundValue = 5");
                    return [before, readHere()];
                }
                const values = [read(), read(), ...shadow()];
                with ({ roundValue: 4 }) { values.push(roundValue); }
                Object.defineProperty(globalThis, "roundValue", {
                    get() { return this === globalThis ? 3 : 0; },
                });
                values.push(read());
                delete globalThis.roundValue;
                try { read(); } catch (error) { values.push(error.name); }
                values.join()
            "#}))
            .expect("evaluate global binding mutations");
        assert_eq!(value, js_string!("1,1,1,5,4,3,ReferenceError").into());
    }
}
