use std::{cell::RefCell, mem::MaybeUninit, ops::ControlFlow};

use boa_string::JsString;
use dynify::Dynify;

use super::{IndexOperand, Opcode, RegisterOperand};
#[cfg(not(feature = "trace"))]
use crate::vm::call_frame::CallFrameFlags;
use crate::{
    Context, JsError, JsExpect, JsObject, JsResult, JsValue, NativeFunction,
    builtins::{
        Number, Promise, String,
        function::{OrdinaryFunction, prepare_function_call},
        promise::PromiseCapability,
        regexp::RegExp,
    },
    error::JsNativeError,
    job::NativeAsyncJob,
    module::{ImportAttribute, Module, ModuleKind, ModuleRequest, Referrer},
    native_function::{
        NativeFunctionObject, NativeFunctionPointer, call_native_on_stack,
        is_native_function_object, leaf_of, run_leaf,
    },
    object::{FunctionObjectBuilder, internal_methods::InternalMethodCallContext},
    vm::{
        ResultPlace,
        opcode::{IntoCompletionRecord, Operation},
        source_info::NativeSourceInfo,
    },
};

/// `CallEval` implements the Opcode Operation for `Opcode::CallEval`
///
/// Operation:
///  - Call a function named "eval".
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallEval;

impl CallEval {
    #[inline(always)]
    pub(super) fn operation(
        (argument_count, scope_index): (IndexOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let func = context
            .vm
            .stack
            .calling_convention_get_function(argument_count.into());

        let Some(object) = func.as_object() else {
            return Err(JsNativeError::typ()
                .with_message("not a callable function")
                .into());
        };

        // Taken from `13.3.6.1 Runtime Semantics: Evaluation`
        //            `CallExpression : CoverCallExpressionAndAsyncArrowHead`
        //
        // <https://tc39.es/ecma262/#sec-function-calls-runtime-semantics-evaluation>
        //
        // 6. If ref is a Reference Record, IsPropertyReference(ref) is false, and ref.[[ReferencedName]] is "eval", then
        //     a. If SameValue(func, %eval%) is true, then
        let eval = context.intrinsics().objects().eval();
        if JsObject::equals(&object, &eval) {
            let arguments = context
                .vm
                .stack
                .calling_convention_pop_arguments(argument_count.into());
            let _func = context.vm.stack.pop();
            let _this = context.vm.stack.pop();
            if let Some(x) = arguments.first() {
                // i. Let argList be ? ArgumentListEvaluation of arguments.
                // ii. If argList has no elements, return undefined.
                // iii. Let evalArg be the first element of argList.
                // iv. If the source text matched by this CallExpression is strict mode code,
                //     let strictCaller be true. Otherwise let strictCaller be false.
                // v. Return ? PerformEval(evalArg, strictCaller, true).
                let strict = context.vm.frame().is_strict();
                let scope = context
                    .vm
                    .frame()
                    .code_block()
                    .constant_scope(scope_index.into());
                let result = crate::builtins::eval::Eval::perform_eval(
                    x,
                    true,
                    Some(scope),
                    strict,
                    context,
                )?;
                context.vm.stack.push(result);
            } else {
                // NOTE: This is a deviation from the spec, to optimize the case when we dont pass anything to `eval`.
                context.vm.stack.push(JsValue::undefined());
            }

            return Ok(());
        }

        object.__call__(argument_count.into()).resolve(context)?;
        Ok(())
    }
}

impl Operation for CallEval {
    const NAME: &'static str = "CallEval";
    const INSTRUCTION: &'static str = "INST - CallEval";
    const COST: u8 = 5;
}

/// `CallEvalSpread` implements the Opcode Operation for `Opcode::CallEvalSpread`
///
/// Operation:
///  - Call a function named "eval" where the arguments contain spreads.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallEvalSpread;

impl CallEvalSpread {
    #[inline(always)]
    pub(super) fn operation(index: IndexOperand, context: &mut Context) -> JsResult<()> {
        // Get the arguments that are stored as an array object on the stack.
        let arguments_array = context.vm.stack.pop();
        let arguments_array_object = arguments_array
            .as_object()
            .js_expect("arguments array in call spread function must be an object")?;
        let arguments = arguments_array_object
            .borrow()
            .properties()
            .to_dense_indexed_properties()
            .js_expect("arguments array in call spread function must be dense")?;

        let func = context.vm.stack.calling_convention_get_function(0);

        let Some(object) = func.as_object() else {
            return Err(JsNativeError::typ()
                .with_message("not a callable function")
                .into());
        };
        // Taken from `13.3.6.1 Runtime Semantics: Evaluation`
        //            `CallExpression : CoverCallExpressionAndAsyncArrowHead`
        //
        // <https://tc39.es/ecma262/#sec-function-calls-runtime-semantics-evaluation>
        //
        // 6. If ref is a Reference Record, IsPropertyReference(ref) is false, and ref.[[ReferencedName]] is "eval", then
        //     a. If SameValue(func, %eval%) is true, then
        let eval = context.intrinsics().objects().eval();
        if JsObject::equals(&object, &eval) {
            let _func = context.vm.stack.pop();
            let _this = context.vm.stack.pop();
            if let Some(x) = arguments.first() {
                // i. Let argList be ? ArgumentListEvaluation of arguments.
                // ii. If argList has no elements, return undefined.
                // iii. Let evalArg be the first element of argList.
                // iv. If the source text matched by this CallExpression is strict mode code,
                //     let strictCaller be true. Otherwise let strictCaller be false.
                // v. Return ? PerformEval(evalArg, strictCaller, true).
                let strict = context.vm.frame().is_strict();
                let scope = context.vm.frame().code_block().constant_scope(index.into());
                let result = crate::builtins::eval::Eval::perform_eval(
                    x,
                    true,
                    Some(scope),
                    strict,
                    context,
                )?;
                context.vm.stack.push(result);
            } else {
                // NOTE: This is a deviation from the spec, to optimize the case when we dont pass anything to `eval`.
                context.vm.stack.push(JsValue::undefined());
            }

            return Ok(());
        }

        let argument_count = arguments.len();
        context
            .vm
            .stack
            .calling_convention_push_arguments(&arguments);

        object.__call__(argument_count).resolve(context)?;
        Ok(())
    }
}

impl Operation for CallEvalSpread {
    const NAME: &'static str = "CallEvalSpread";
    const INSTRUCTION: &'static str = "INST - CallEvalSpread";
    const COST: u8 = 5;
}

#[cfg(not(feature = "trace"))]
pub(super) unsafe fn interpret_method_call(
    context: &mut Context,
    pc: u32,
    operands: std::ptr::NonNull<[u8]>,
    completion: &mut Option<crate::vm::CompletionRecord>,
) -> bool {
    use super::Argument as _;

    // SAFETY: The interpreter guarantees the current instruction bytes are live.
    let (argument_count, width) = IndexOperand::decode(unsafe { operands.as_ref() }, 0);
    context.vm.frame_mut().pc = pc + 1 + width as u32;
    let arg_count = usize::from(argument_count);
    let func = std::ptr::from_ref(context.vm.stack.calling_convention_get_function(arg_count));
    // SAFETY: The stack slot is live here; the borrow copies its object pointer.
    let Some(object) = (unsafe { (*func).as_object_borrowed() }) else {
        return Call::interpret_not_callable_cold(context, completion);
    };
    if !OrdinaryFunction::is_function_object(&object) {
        return Call::interpret_other_stack(arg_count, context, completion);
    }
    if !context.observes_interpreter_instructions()
        && Call::try_direct_ordinary(&object, arg_count, ResultPlace::STACK, context)
    {
        return false;
    }
    interpret_method_call_slow(argument_count, context, completion)
}

#[cfg(not(feature = "trace"))]
#[inline(never)]
fn interpret_method_call_slow(
    argument_count: IndexOperand,
    context: &mut Context,
    completion: &mut Option<crate::vm::CompletionRecord>,
) -> bool {
    if let ControlFlow::Break(record) = Call::execute::<true, false>(argument_count, context) {
        *completion = Some(record);
        true
    } else {
        false
    }
}

/// How [`Call::try_call`] ended when it did not throw.
pub(super) enum CallOutcome {
    /// The callee's frame is the current frame. Its return delivers the result.
    Entered,
    /// The result is on the stack, in the place of the call's operands.
    OnStack,
    /// The call is complete, and its operands are off the stack.
    Returned(JsValue),
}

/// `Call` implements the Opcode Operation for `Opcode::Call`
///
/// Operation:
///  - Call a function
#[derive(Debug, Clone, Copy)]
pub(crate) struct Call;

impl Call {
    fn prototype_has_native_method(
        prototype: &JsObject,
        name: JsString,
        function: NativeFunctionPointer,
    ) -> bool {
        let descriptor = prototype.borrow().properties().get(&name.into());
        let Some(value) = descriptor
            .as_ref()
            .and_then(|descriptor| descriptor.value())
        else {
            return false;
        };
        let Some(object) = value.as_object() else {
            return false;
        };
        object
            .downcast_ref::<NativeFunctionObject>()
            .is_some_and(|native| native.f.is_pointer(function))
    }

    fn emotion_hash(input: &JsString) -> JsString {
        const MULTIPLIER: u32 = 0x5bd1_e995;
        let multiply = |value: u32| value.wrapping_mul(MULTIPLIER);
        let byte = |index: usize| u32::from(input.code_unit_at(index).unwrap_or(0) & 0xff);

        let mut hash = 0u32;
        let mut offset = 0usize;
        let mut remaining = input.len();
        while remaining >= 4 {
            let mut word = byte(offset)
                | (byte(offset + 1) << 8)
                | (byte(offset + 2) << 16)
                | (byte(offset + 3) << 24);
            word = multiply(word);
            word ^= word >> 24;
            hash = multiply(word) ^ multiply(hash);
            offset += 4;
            remaining -= 4;
        }

        if remaining == 3 {
            hash ^= byte(offset + 2) << 16;
        }
        if remaining >= 2 {
            hash ^= byte(offset + 1) << 8;
        }
        if remaining >= 1 {
            hash ^= byte(offset);
            hash = multiply(hash);
        }
        hash ^= hash >> 13;
        hash = multiply(hash);
        hash ^= hash >> 15;

        let mut digits = [0u8; 7];
        let mut start = digits.len();
        loop {
            let digit = (hash % 36) as u8;
            start -= 1;
            digits[start] = if digit < 10 {
                b'0' + digit
            } else {
                b'a' + digit - 10
            };
            hash /= 36;
            if hash == 0 {
                break;
            }
        }
        JsString::from(
            std::str::from_utf8(&digits[start..]).expect("base-36 digits are always ASCII"),
        )
    }

    fn try_emotion_hash(
        ordinary: &OrdinaryFunction,
        argument_count: usize,
        context: &mut Context,
    ) -> JsResult<bool> {
        let Some(code) = ordinary.compiled_codeblock() else {
            return Ok(false);
        };
        let Some(instruction_base) = code.emotion_hash_instruction_base() else {
            return Ok(false);
        };
        #[cfg(feature = "trace")]
        if context.vm.trace || code.traceable() {
            return Ok(false);
        }
        if context.has_execution_deadline() {
            return Ok(false);
        }

        let Some(input) = context
            .vm
            .stack
            .calling_convention_get_argument(argument_count, 0)
            .and_then(JsValue::as_string)
        else {
            return Ok(false);
        };
        let realm = ordinary.realm();

        let constructors = realm.intrinsics().constructors();
        if !Self::prototype_has_native_method(
            &constructors.string().prototype(),
            crate::js_string!("charCodeAt"),
            String::char_code_at,
        ) || !Self::prototype_has_native_method(
            &constructors.number().prototype(),
            crate::js_string!("toString"),
            Number::to_string,
        ) {
            return Ok(false);
        }

        let chunks = u64::try_from(input.len() / 4).unwrap_or(u64::MAX);
        if chunks > context.runtime_limits().loop_iteration_limit() {
            return Ok(false);
        }
        context.check_runtime_limits()?;

        // The exact function proof fixes every path length: a fixed charge,
        // 102 opcodes per complete four-code-unit chunk, and a
        // remainder-specific charge. The enclosing Call opcode has already
        // been charged by the dispatcher.
        let tail = [40usize, 63, 77, 91][input.len() % 4];
        let instruction_count = usize::try_from(chunks)
            .ok()
            .and_then(|chunks| chunks.checked_mul(102))
            .and_then(|body| body.checked_add(instruction_base + tail))
            .unwrap_or(usize::MAX);
        context.consume_instruction_budget_batch(instruction_count)?;

        let result = Self::emotion_hash(&input);
        context
            .vm
            .stack
            .calling_convention_complete_fast_call(argument_count, result.into());
        #[cfg(test)]
        {
            context.vm.emotion_hash_fast_calls =
                context.vm.emotion_hash_fast_calls.saturating_add(1);
        }
        Ok(true)
    }

    /// Whether the instruction after the current call pops its result.
    fn result_is_discarded(context: &Context) -> bool {
        let frame = context.vm.frame();
        frame
            .code_block()
            .bytecode
            .canonical_bytes()
            .get(frame.pc as usize)
            == Some(&(Opcode::Pop as u8))
    }

    fn try_discarded_regexp_exec(argument_count: usize, context: &mut Context) -> JsResult<bool> {
        if !Self::result_is_discarded(context) {
            return Ok(false);
        }
        #[cfg(feature = "trace")]
        if context.vm.trace || context.vm.frame().code_block().traceable() {
            return Ok(false);
        }
        if context.check_runtime_limits().is_err() {
            return Ok(false);
        }
        if context.requires_execution_checkpoints() {
            let Some(input) = context
                .vm
                .stack
                .calling_convention_get_argument(argument_count, 0)
                .and_then(JsValue::as_string)
            else {
                return Ok(false);
            };
            let Some(this) = context
                .vm
                .stack
                .calling_convention_get_this(argument_count)
                .as_object()
            else {
                return Ok(false);
            };
            if !RegExp::try_discarded_exec_borrowed(&this, &input, context)? {
                return Ok(false);
            }
        } else {
            let stack = &context.vm.stack;
            let Some(input) = stack
                .calling_convention_get_argument(argument_count, 0)
                .and_then(JsValue::as_string_borrowed)
            else {
                return Ok(false);
            };
            let Some(this) = stack
                .calling_convention_get_this(argument_count)
                .as_object_borrowed()
            else {
                return Ok(false);
            };
            if !RegExp::try_discarded_exec_unchecked(&this, &input, context.intrinsics()) {
                return Ok(false);
            }
        }

        // Keep the stack effect of Call. The following Pop consumes the placeholder.
        context
            .vm
            .stack
            .calling_convention_complete_fast_call(argument_count, JsValue::undefined());
        Ok(true)
    }

    fn try_literal_regexp_replace(argument_count: usize, context: &mut Context) -> JsResult<bool> {
        let result = if !context.requires_execution_checkpoints()
            && context.check_runtime_limits().is_ok()
        {
            let stack = &context.vm.stack;
            let input = stack.calling_convention_get_this(argument_count);
            let Some(pattern) = stack.calling_convention_get_argument(argument_count, 0) else {
                return Ok(false);
            };
            let Some(replacement) = stack.calling_convention_get_argument(argument_count, 1) else {
                return Ok(false);
            };
            if Self::result_is_discarded(context) {
                // The following `Pop` removes the placeholder result.
                if !RegExp::try_discarded_replace_unchecked(
                    input,
                    pattern,
                    replacement,
                    context.intrinsics(),
                ) {
                    return Ok(false);
                }
                JsString::default()
            } else {
                let Some(result) = RegExp::try_replace_literal_unchecked(
                    input,
                    pattern,
                    replacement,
                    context.intrinsics(),
                ) else {
                    return Ok(false);
                };
                result
            }
        } else {
            let stack = &context.vm.stack;
            let input = stack.calling_convention_get_this(argument_count);
            let Some(pattern) = stack.calling_convention_get_argument(argument_count, 0) else {
                return Ok(false);
            };
            let Some(replacement) = stack.calling_convention_get_argument(argument_count, 1) else {
                return Ok(false);
            };
            let Some(replace) = RegExp::try_replace_literal(input, pattern, replacement, context)
            else {
                return Ok(false);
            };
            replace.run(context)?
        };
        context
            .vm
            .stack
            .calling_convention_complete_fast_call(argument_count, result.into());
        Ok(true)
    }

    /// Completes a call to the original `RegExp.prototype.exec` or
    /// `String.prototype.replace` whose result the caller discards, and removes
    /// the call's record from the stack.
    ///
    /// Returns `false`, with the stack unchanged, when the call needs the
    /// general path: another callee, a budget or a deadline, a full stack, or
    /// operands that the built-in fast paths do not take.
    #[cfg(all(feature = "jit", not(feature = "trace")))]
    pub(crate) fn try_discarded_native(argument_count: usize, context: &mut Context) -> bool {
        if context.requires_execution_checkpoints() || context.exceeds_runtime_limits() {
            return false;
        }
        let handled = {
            let stack = &context.vm.stack;
            let Some(object) = stack
                .calling_convention_get_function(argument_count)
                .as_object_borrowed()
            else {
                return false;
            };
            if !is_native_function_object(&object) {
                return false;
            }
            // SAFETY: The type was checked above. The stack slot holds a strong
            // reference to the function, and only its fields are read.
            let Some(native) = (unsafe { object.downcast_ref_unguarded::<NativeFunctionObject>() })
            else {
                return false;
            };
            if native.constructor.is_some() || native.realm.as_ref() != Some(context.realm()) {
                return false;
            }
            let this = stack.calling_convention_get_this(argument_count);
            let first = stack.calling_convention_get_argument(argument_count, 0);
            if native.f.is_pointer(RegExp::exec) {
                let (Some(this), Some(input)) = (
                    this.as_object_borrowed(),
                    first.and_then(JsValue::as_string_borrowed),
                ) else {
                    return false;
                };
                RegExp::try_discarded_exec_unchecked(&this, &input, context.intrinsics())
            } else if native.f.is_pointer(String::replace) {
                let (Some(pattern), Some(replacement)) = (
                    first,
                    stack.calling_convention_get_argument(argument_count, 1),
                ) else {
                    return false;
                };
                RegExp::try_discarded_replace_unchecked(
                    this,
                    pattern,
                    replacement,
                    context.intrinsics(),
                )
            } else {
                false
            }
        };
        if handled {
            let stack = &mut context.vm.stack;
            if argument_count <= 2 {
                let mut arguments = arrayvec::ArrayVec::<JsValue, 2>::new();
                drop(stack.calling_convention_take_call(argument_count, &mut arguments));
            } else {
                stack.calling_convention_complete_fast_call(argument_count, JsValue::undefined());
                stack.pop();
            }
        }
        handled
    }

    #[inline(always)]
    pub(crate) fn operation(
        argument_count: IndexOperand,
        context: &mut Context,
    ) -> ControlFlow<crate::vm::CompletionRecord> {
        Self::execute::<false, false>(argument_count, context)
    }

    #[inline(always)]
    pub(crate) fn execute<const SHORT_METHODS: bool, const BOXED: bool>(
        argument_count: IndexOperand,
        context: &mut Context,
    ) -> ControlFlow<crate::vm::CompletionRecord> {
        match Self::try_call::<SHORT_METHODS, BOXED>(argument_count, context) {
            Ok(CallOutcome::Entered) => Self::enter_callee(ResultPlace::STACK, context),
            Ok(CallOutcome::OnStack) => ControlFlow::Continue(()),
            Ok(CallOutcome::Returned(value)) => {
                context.vm.stack.push(value);
                ControlFlow::Continue(())
            }
            Err(error) => context.handle_error(error),
        }
    }

    /// Fast inline direct call entry for an already-verified `OrdinaryFunction` object.
    ///
    /// The caller must already have verified `!context.observes_interpreter_instructions()`
    /// and `OrdinaryFunction::is_function_object(object)`.
    #[cfg(not(feature = "trace"))]
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(super) fn try_direct_ordinary(
        object: &JsObject,
        argument_count: usize,
        result_place: ResultPlace,
        context: &mut Context,
    ) -> bool {
        if context.collects_jit_feedback() {
            return false;
        }
        // SAFETY: The caller checked `OrdinaryFunction::is_function_object(object)`.
        // Entering the frame runs no JavaScript, so nothing borrows the function mutably
        // while `function` is in use.
        let Some(function) = (unsafe { object.downcast_ref_unguarded::<OrdinaryFunction>() })
        else {
            return false;
        };
        if !function.code.enters_directly() || context.exceeds_runtime_limits() {
            return false;
        }
        let reuse_arguments = context.try_charge_argument_prologue(&function.code);
        context.vm.push_direct_frame(
            function,
            argument_count,
            reuse_arguments,
            CallFrameFlags::empty(),
            result_place,
        );
        true
    }

    /// Call the prepared operands.
    #[inline(always)]
    pub(super) fn try_call<const SHORT_METHODS: bool, const BOXED: bool>(
        argument_count: IndexOperand,
        context: &mut Context,
    ) -> JsResult<CallOutcome> {
        let argument_count = usize::from(argument_count);
        let func = std::ptr::from_ref(
            context
                .vm
                .stack
                .calling_convention_get_function(argument_count),
        );
        // SAFETY: The stack slot is live here, and the borrow copies its object
        // pointer. Each path below ends its uses of that pointer, or holds its
        // own reference to the callee, before the slot can change.
        let Some(object) = (unsafe { (*func).as_object_borrowed() }) else {
            return Err(Self::handle_not_callable());
        };

        if OrdinaryFunction::is_function_object(&object) {
            // Tiering counts entries and can start native code from a frame with
            // separate argument slots. The code's own flag comes first, because most
            // callees that cannot enter directly are short methods, which are common.
            #[cfg(not(feature = "trace"))]
            if SHORT_METHODS && !context.collects_jit_feedback() {
                // SAFETY: The type was checked above. Entering the frame only moves
                // values and changes reference counts. It runs no JavaScript, so nothing
                // borrows the function mutably while `function` is in use.
                if let Some(function) =
                    unsafe { object.downcast_ref_unguarded::<OrdinaryFunction>() }
                    && function.code.enters_directly()
                    && context.allows_direct_entry()
                {
                    // The callee stays in the header of the new frame.
                    let reuse_arguments = context.try_charge_argument_prologue(&function.code);
                    context.vm.push_direct_frame(
                        function,
                        argument_count,
                        reuse_arguments,
                        CallFrameFlags::empty(),
                        ResultPlace::STACK,
                    );
                    return Ok(CallOutcome::Entered);
                }
            }
            // SAFETY: The type was checked above.
            let function = unsafe { object.downcast_ref_unchecked::<OrdinaryFunction>() };
            #[cfg(not(feature = "trace"))]
            #[allow(clippy::collapsible_if, reason = "the block keeps its shape")]
            if SHORT_METHODS {
                if let Some(invocation) =
                    super::short_methods::invocation(&function, argument_count, context)
                {
                    match invocation.plan {
                        super::short_methods::Plan::Body(body)
                            if context.check_runtime_limits().is_ok() =>
                        {
                            let result = body.execute(
                                invocation.code,
                                &function,
                                argument_count,
                                context,
                                invocation.receiver,
                                &invocation.object.borrow(),
                            );
                            // Under a budget or deadline the call must be able to
                            // charge the callee's instructions. If they do not fit,
                            // the callee runs as a frame and stops at its own
                            // instruction.
                            if let Some((result, executed)) = result
                                && ((BOXED && !context.requires_exact_instruction_budget())
                                    || context.try_charge_callee_instructions(executed))
                            {
                                drop(function);
                                #[cfg(test)]
                                {
                                    context.vm.short_method_calls += 1;
                                }
                                context.vm.set_return_value(JsValue::undefined());
                                context
                                    .vm
                                    .stack
                                    .calling_convention_complete_fast_call(argument_count, result);
                                return Ok(CallOutcome::OnStack);
                            }
                        }
                        super::short_methods::Plan::Forward(call) => {
                            let skipped = call.skipped_instructions();
                            let prepared =
                                invocation.object.try_borrow().ok().and_then(|receiver| {
                                    call.prepare(
                                        invocation.code,
                                        &function,
                                        argument_count,
                                        context,
                                        invocation.receiver,
                                        &receiver,
                                    )
                                });
                            if let Some(prepared) = prepared
                                && ((BOXED && !context.requires_exact_instruction_budget())
                                    || context.try_charge_callee_instructions(skipped))
                            {
                                // The prepared operands resume at the terminal bytecode.
                                let callee = JsObject::clone(&object);
                                prepare_function_call::<false>(
                                    &callee,
                                    function,
                                    argument_count,
                                    &mut InternalMethodCallContext::new(context),
                                )?;
                                prepared.install(context);
                                #[cfg(test)]
                                {
                                    context.vm.prepared_forward_calls += 1;
                                    #[cfg(feature = "jit")]
                                    if BOXED {
                                        context.vm.boxed_prepared_forward_calls += 1;
                                    }
                                }
                                return Ok(CallOutcome::Entered);
                            }
                        }
                        super::short_methods::Plan::Body(_)
                        | super::short_methods::Plan::Apply(_)
                        | super::short_methods::Plan::Initializer(_) => {}
                    }
                }
            }

            // A failed short method can still use a direct frame. A boxed caller
            // goes through the same entry accounting as a general call, so it can
            // borrow the frame handles even when the callee needs argument slots.
            #[cfg(not(feature = "trace"))]
            if SHORT_METHODS
                && (BOXED || !context.collects_jit_feedback())
                && context.allows_direct_entry()
                && function.code.enters_directly_after_short_method()
            {
                let reuse_arguments = if BOXED {
                    context.can_reuse_call_arguments::<true>(&function.code)
                } else {
                    context.try_charge_argument_prologue(&function.code)
                };
                context.vm.push_direct_frame(
                    &function,
                    argument_count,
                    reuse_arguments,
                    CallFrameFlags::empty(),
                    ResultPlace::STACK,
                );
                return Ok(CallOutcome::Entered);
            }

            // The general path can complete the call and release the stack's
            // reference to the callee.
            let callee = JsObject::clone(&object);
            let completed = Self::try_emotion_hash(&function, argument_count, context);
            if !matches!(completed, Ok(false)) {
                // End the borrow before the callee's reference.
                drop(function);
                return completed.map(|_| CallOutcome::OnStack);
            }
            // Keep the argument layout on a resumed recursive call. Other
            // interpreted callers must still enter at pc 0 so the optimizing
            // tier can observe the entry and select a compiled target.
            let frame = context.vm.frame();
            let allow_boxed = BOXED
                || (frame.this_offset != 0
                    && boa_gc::Gc::ptr_eq(frame.code_block(), &function.code)
                    && context.collects_jit_feedback()
                    && !context.requires_execution_checkpoints());
            let mut context = InternalMethodCallContext::new(context);
            if allow_boxed {
                prepare_function_call::<true>(&callee, function, argument_count, &mut context)?;
            } else {
                prepare_function_call::<false>(&callee, function, argument_count, &mut context)?;
            }
            return Ok(CallOutcome::Entered);
        }
        Self::call_other(&object, argument_count, context)
    }

    /// Handle a non-object callee from an interpreter call handler.
    #[cfg(not(feature = "trace"))]
    #[cold]
    #[inline(never)]
    pub(super) fn interpret_not_callable_cold(
        context: &mut Context,
        completion: &mut Option<crate::vm::CompletionRecord>,
    ) -> bool {
        if let ControlFlow::Break(record) = context.handle_error(Self::handle_not_callable()) {
            *completion = Some(record);
            true
        } else {
            false
        }
    }

    /// Single-hop non-ordinary call path for planned call handlers (`result != ResultPlace::STACK`).
    #[cfg(not(feature = "trace"))]
    #[inline(never)]
    pub(super) fn interpret_other_planned(
        argument_count: usize,
        result: ResultPlace,
        context: &mut Context,
        completion: &mut Option<crate::vm::CompletionRecord>,
    ) -> bool {
        let func = std::ptr::from_ref(
            context
                .vm
                .stack
                .calling_convention_get_function(argument_count),
        );
        // SAFETY: The caller verified that this stack slot holds a non-ordinary JsObject.
        let object = unsafe { (*func).as_object_borrowed().unwrap_unchecked() };
        let control = match Self::call_other_impl(&object, argument_count, context) {
            Ok(CallOutcome::Returned(value)) => {
                context.deliver_call_result(result, value);
                ControlFlow::Continue(())
            }
            Ok(CallOutcome::OnStack) => {
                let value = context.vm.stack.pop();
                context.deliver_call_result(result, value);
                ControlFlow::Continue(())
            }
            Ok(CallOutcome::Entered) => Self::enter_callee(result, context),
            Err(error) => context.handle_error(error),
        };
        if let ControlFlow::Break(record) = control {
            *completion = Some(record);
            true
        } else {
            false
        }
    }

    /// Single-hop non-ordinary call path for `Opcode::Call` (`ResultPlace::STACK`).
    #[cfg(not(feature = "trace"))]
    #[inline(never)]
    pub(super) fn interpret_other_stack(
        argument_count: usize,
        context: &mut Context,
        completion: &mut Option<crate::vm::CompletionRecord>,
    ) -> bool {
        let func = std::ptr::from_ref(
            context
                .vm
                .stack
                .calling_convention_get_function(argument_count),
        );
        // SAFETY: The caller verified that this stack slot holds a non-ordinary JsObject.
        let object = unsafe { (*func).as_object_borrowed().unwrap_unchecked() };
        let control = match Self::call_other_impl(&object, argument_count, context) {
            Ok(CallOutcome::Returned(value)) => {
                context.vm.stack.push(value);
                ControlFlow::Continue(())
            }
            Ok(CallOutcome::OnStack) => ControlFlow::Continue(()),
            Ok(CallOutcome::Entered) => Self::enter_callee(ResultPlace::STACK, context),
            Err(error) => context.handle_error(error),
        };
        if let ControlFlow::Break(record) = control {
            *completion = Some(record);
            true
        } else {
            false
        }
    }

    /// Call a function that is not interpreted, mostly a built-in. The interpreter loop does not
    /// need this code inline.
    #[inline(never)]
    fn call_other(
        object: &JsObject,
        argument_count: usize,
        context: &mut Context,
    ) -> JsResult<CallOutcome> {
        Self::call_other_impl(object, argument_count, context)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn call_other_impl(
        object: &JsObject,
        argument_count: usize,
        context: &mut Context,
    ) -> JsResult<CallOutcome> {
        /// How a native function can complete without a native call.
        enum NativeFastPath<L> {
            None,
            Leaf(L),
            RegExpExec,
            StringReplace,
        }

        if !is_native_function_object(object) {
            return JsObject::clone(object)
                .__call__(argument_count)
                .resolve(context)
                .map(|complete| {
                    if complete {
                        CallOutcome::OnStack
                    } else {
                        CallOutcome::Entered
                    }
                });
        }
        // A built-in that runs on exact operand types, like `String.prototype.charCodeAt` or
        // `Math.imul`, completes here without a native call. The leaf runs after the read of
        // the function object ends, because it can borrow any object, this one among them.
        let fast_path = {
            let read = |native: &NativeFunctionObject| {
                if let Some(leaf) = leaf_of(native) {
                    return NativeFastPath::Leaf(leaf);
                }
                if native.constructor.is_none() && native.realm.as_ref() == Some(context.realm()) {
                    if native.f.is_pointer(RegExp::exec) {
                        return NativeFastPath::RegExpExec;
                    }
                    if native.f.is_pointer(String::replace) {
                        return NativeFastPath::StringReplace;
                    }
                }
                NativeFastPath::None
            };
            // SAFETY: The type was checked above. The stack slot of the function holds a
            // strong reference to it, and the read only copies fields, so nothing runs
            // while the reference is in use. A mutably borrowed object takes the guarded
            // borrow below, which panics as a call always did.
            #[cfg(not(feature = "trace"))]
            let unguarded = unsafe { object.downcast_ref_unguarded::<NativeFunctionObject>() };
            #[cfg(feature = "trace")]
            let unguarded = None;
            match unguarded {
                Some(native) => read(native),
                None => read(
                    &object
                        .downcast_ref::<NativeFunctionObject>()
                        .expect("the object should be a native function object"),
                ),
            }
        };

        match fast_path {
            NativeFastPath::Leaf(leaf) => {
                if run_leaf(leaf, argument_count, context) {
                    return Ok(CallOutcome::OnStack);
                }
            }
            NativeFastPath::RegExpExec => {
                if Self::try_discarded_regexp_exec(argument_count, context)? {
                    return Ok(CallOutcome::OnStack);
                }
            }
            NativeFastPath::StringReplace => {
                if Self::try_literal_regexp_replace(argument_count, context)? {
                    return Ok(CallOutcome::OnStack);
                }
            }
            NativeFastPath::None => {}
        }

        #[cfg(test)]
        {
            context.vm.direct_native_calls += 1;
        }
        // The function of the call on the stack is `object`.
        call_native_on_stack(None, argument_count, NativeSourceInfo::caller(), context)
            .map(CallOutcome::Returned)
    }

    /// Set the place of the new frame's result. A denied leaf also runs here.
    #[cfg(feature = "jit")]
    #[inline(always)]
    pub(super) fn enter_callee(
        result: ResultPlace,
        context: &mut Context,
    ) -> ControlFlow<crate::vm::CompletionRecord> {
        if context.active_jit_backend_id == 0 {
            context.vm.frame_mut().result_place = result;
            return ControlFlow::Continue(());
        }
        Self::run_denied_leaf(result, context)
    }

    #[cfg(feature = "jit")]
    fn run_denied_leaf(
        result: ResultPlace,
        context: &mut Context,
    ) -> ControlFlow<crate::vm::CompletionRecord> {
        let backend_id = context.active_jit_backend_id;
        let admission = context.vm.frame().code_block.jit_admission(backend_id);
        let frame_depth = context.vm.frames.len();
        if admission == crate::vm::JitAdmissionState::DeniedSmall {
            let caller = &context.vm.frames[frame_depth - 2];
            let caller_depth = frame_depth - 1;
            let caller_code_id = caller.code_block.debug_id;
            let continuation_pc = caller.pc;
            context.vm.frame_mut().mark_jit_entry_counted();
            context.vm.frame_mut().mark_jit_entry_attempted();
            if let Some(status) = crate::jit::call_prepared_leaf(
                context,
                caller_depth,
                caller_code_id,
                continuation_pc,
            ) {
                if status & crate::jit::JIT_BREAK_BIT == 0 {
                    return ControlFlow::Continue(());
                }
                return ControlFlow::Break(
                    context
                        .vm
                        .jit_pending
                        .take()
                        .expect("a prepared callee break must stash a completion record"),
                );
            }
        }
        // A prepared native leaf leaves its result on the stack.
        context.vm.frame_mut().result_place = result;
        let may_run_directly = admission == crate::vm::JitAdmissionState::DeniedLeaf
            || admission == crate::vm::JitAdmissionState::DeniedSmall
            || (admission == crate::vm::JitAdmissionState::DeniedNoLoop
                && !context.active_jit_observes_interpreted_sites);
        if !may_run_directly {
            return ControlFlow::Continue(());
        }

        context.vm.frame_mut().mark_jit_entry_counted();
        context.vm.frame_mut().mark_jit_entry_attempted();
        if matches!(
            admission,
            crate::vm::JitAdmissionState::DeniedLeaf | crate::vm::JitAdmissionState::DeniedSmall
        ) {
            crate::jit::suspend_native_runtime(|| {
                context.run_interpreter_until_frame_change(frame_depth)
            })
        } else {
            context.run_interpreter_until_frame_change(frame_depth)
        }
    }

    #[cfg(not(feature = "jit"))]
    #[inline(always)]
    pub(super) fn enter_callee(
        result: ResultPlace,
        context: &mut Context,
    ) -> ControlFlow<crate::vm::CompletionRecord> {
        context.vm.frame_mut().result_place = result;
        ControlFlow::Continue(())
    }

    #[cold]
    #[inline(never)]
    fn handle_not_callable() -> JsError {
        JsNativeError::typ()
            .with_message("not a callable function")
            .into()
    }
}

impl Operation for Call {
    const NAME: &'static str = "Call";
    const INSTRUCTION: &'static str = "INST - Call";
    const COST: u8 = 3;
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CallSpread;

impl CallSpread {
    #[inline(always)]
    pub(super) fn operation((): (), context: &mut Context) -> JsResult<()> {
        // Get the arguments that are stored as an array object on the stack.
        let arguments_array = context.vm.stack.pop();
        let arguments_array_object = arguments_array
            .as_object()
            .js_expect("arguments array in call spread function must be an object")?;
        let arguments = arguments_array_object
            .borrow()
            .properties()
            .to_dense_indexed_properties()
            .js_expect("arguments array in call spread function must be dense")?;

        let argument_count = arguments.len();
        context
            .vm
            .stack
            .calling_convention_push_arguments(&arguments);

        let func = context
            .vm
            .stack
            .calling_convention_get_function(argument_count);

        let Some(object) = func.as_object() else {
            return Err(JsNativeError::typ()
                .with_message("not a callable function")
                .into());
        };

        if let Some(function) = object.downcast_ref::<OrdinaryFunction>() {
            return prepare_function_call::<false>(
                &object,
                function,
                argument_count,
                &mut InternalMethodCallContext::new(context),
            );
        }

        object.__call__(argument_count).resolve(context)?;
        Ok(())
    }
}

impl Operation for CallSpread {
    const NAME: &'static str = "CallSpread";
    const INSTRUCTION: &'static str = "INST - CallSpread";
    const COST: u8 = 3;
}

/// Executes a proper tail call with `argument_count` arguments already staged on the stack
/// as `[this, func, arg_0, ..., arg_{n-1}]`.
fn execute_tail_call(
    argument_count: usize,
    context: &mut Context,
) -> ControlFlow<crate::vm::CompletionRecord> {
    #[cfg(not(feature = "trace"))]
    let forward_apply = context.vm.forward_apply_arguments;
    #[cfg(feature = "trace")]
    let forward_apply = false;
    if context.vm.frame().construct() || forward_apply {
        let result = Call::operation(IndexOperand::from(argument_count as u32), context);
        return IntoCompletionRecord::into_completion_record(result, context);
    }

    let func = context
        .vm
        .stack
        .calling_convention_get_function(argument_count);

    let Some(object) = func.as_object().filter(JsObject::is_callable) else {
        return context.handle_error(
            JsNativeError::typ()
                .with_message("not a callable function")
                .into(),
        );
    };

    let frame = context.vm.frame();
    let exit_early = frame.exit_early();
    let frame_pointer = frame.frame_pointer();
    let result_place = frame.result_place;
    let caller_active_runnable = (*frame.active_runnable).clone();
    let mut caller_realm = (*frame.realm).clone();

    let saved_exit_frame = if exit_early {
        context.vm.pop_frame()
    } else {
        context.vm.discard_frame();
        None
    };

    context
        .vm
        .stack
        .shift_tail_call_frame(frame_pointer, argument_count + 2);

    let base_depth = context.vm.frames.len();
    let switched_realm = *context.vm.frames[base_depth - 1].realm != caller_realm;
    if switched_realm {
        context
            .vm
            .shadow_stack
            .materialize_realm_at(base_depth, &context.vm.frames[base_depth - 1].realm);
        context.vm.frames[base_depth - 1].swap_realm(&mut caller_realm);
    }
    let prev_chain_floor = context.vm.shadow_stack.push_tail_call_barrier();
    let call_res = match object.__call__(argument_count).resolve(context) {
        Err(err) if switched_realm => Err(match err.into_opaque(context) {
            Ok(val) => JsError::from_opaque(val),
            Err(e) => e,
        }),
        other => other,
    };
    context
        .vm
        .shadow_stack
        .pop_tail_call_barrier(prev_chain_floor);
    if switched_realm {
        context.vm.frames[base_depth - 1].swap_realm(&mut caller_realm);
    }

    match call_res {
        Ok(false) => {
            if let Some(new_frame) = context.vm.frames.get_mut(base_depth) {
                if new_frame.active_runnable.is_none() && !caller_active_runnable.is_none() {
                    new_frame.set_active_runnable(caller_active_runnable);
                }
                new_frame.result_place = result_place;
                if exit_early {
                    new_frame.set_exit_early(true);
                }
            }
            ControlFlow::Continue(())
        }
        Ok(true) => {
            let result = context.vm.stack.pop();
            if exit_early {
                if let Some(mut frame) = saved_exit_frame {
                    frame.set_exit_early(true);
                    context.vm.restore_exit_frame(frame);
                }
                return ControlFlow::Break(crate::vm::CompletionRecord::Return(result));
            }
            if result_place == ResultPlace::STACK {
                context.vm.stack.push(result);
            } else {
                context.deliver_call_result(result_place, result);
            }
            ControlFlow::Continue(())
        }
        Err(err) => {
            if exit_early && let Some(mut frame) = saved_exit_frame {
                frame.set_exit_early(true);
                context.vm.restore_exit_frame(frame);
            }
            context.handle_error(err)
        }
    }
}

/// `CallTail` implements the Opcode Operation for `Opcode::CallTail`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallTail;

impl CallTail {
    #[inline(always)]
    pub(crate) fn operation(
        argument_count: IndexOperand,
        context: &mut Context,
    ) -> ControlFlow<crate::vm::CompletionRecord> {
        execute_tail_call(argument_count.into(), context)
    }
}

impl Operation for CallTail {
    const NAME: &'static str = "CallTail";
    const INSTRUCTION: &'static str = "INST - CallTail";
    const COST: u8 = 3;
}

/// `CallTailSpread` implements the Opcode Operation for `Opcode::CallTailSpread`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallTailSpread;

impl CallTailSpread {
    #[inline(always)]
    pub(super) fn operation(
        (): (),
        context: &mut Context,
    ) -> ControlFlow<crate::vm::CompletionRecord> {
        let arguments_array = context.vm.stack.pop();
        let arguments_array_object = match arguments_array
            .as_object()
            .js_expect("arguments array in call tail spread function must be an object")
        {
            Ok(obj) => obj,
            Err(err) => return context.handle_error(err.into()),
        };
        let arguments = match arguments_array_object
            .borrow()
            .properties()
            .to_dense_indexed_properties()
            .js_expect("arguments array in call tail spread function must be dense")
        {
            Ok(args) => args,
            Err(err) => return context.handle_error(err.into()),
        };

        let argument_count = arguments.len();
        context
            .vm
            .stack
            .calling_convention_push_arguments(&arguments);

        execute_tail_call(argument_count, context)
    }
}

impl Operation for CallTailSpread {
    const NAME: &'static str = "CallTailSpread";
    const INSTRUCTION: &'static str = "INST - CallTailSpread";
    const COST: u8 = 3;
}

/// `CallTailEval` implements the Opcode Operation for `Opcode::CallTailEval`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallTailEval;

impl CallTailEval {
    #[inline(always)]
    pub(super) fn operation(
        (argument_count, scope_index): (IndexOperand, IndexOperand),
        context: &mut Context,
    ) -> ControlFlow<crate::vm::CompletionRecord> {
        let func = context
            .vm
            .stack
            .calling_convention_get_function(argument_count.into());

        if let Some(object) = func.as_object() {
            let eval = context.intrinsics().objects().eval();
            if JsObject::equals(&object, &eval) {
                let result = CallEval::operation((argument_count, scope_index), context);
                return IntoCompletionRecord::into_completion_record(result, context);
            }
        }

        execute_tail_call(argument_count.into(), context)
    }
}

impl Operation for CallTailEval {
    const NAME: &'static str = "CallTailEval";
    const INSTRUCTION: &'static str = "INST - CallTailEval";
    const COST: u8 = 5;
}

/// `CallTailEvalSpread` implements the Opcode Operation for `Opcode::CallTailEvalSpread`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CallTailEvalSpread;

impl CallTailEvalSpread {
    #[inline(always)]
    pub(super) fn operation(
        scope_index: IndexOperand,
        context: &mut Context,
    ) -> ControlFlow<crate::vm::CompletionRecord> {
        let arguments_array = context.vm.stack.pop();
        let arguments_array_object = match arguments_array
            .as_object()
            .js_expect("arguments array in call tail eval spread function must be an object")
        {
            Ok(obj) => obj,
            Err(err) => return context.handle_error(err.into()),
        };
        let arguments = match arguments_array_object
            .borrow()
            .properties()
            .to_dense_indexed_properties()
            .js_expect("arguments array in call tail eval spread function must be dense")
        {
            Ok(args) => args,
            Err(err) => return context.handle_error(err.into()),
        };

        let func = context.vm.stack.calling_convention_get_function(0);
        if let Some(object) = func.as_object() {
            let eval = context.intrinsics().objects().eval();
            if JsObject::equals(&object, &eval) {
                let _func = context.vm.stack.pop();
                let _this = context.vm.stack.pop();
                if let Some(x) = arguments.first() {
                    let strict = context.vm.frame().is_strict();
                    let scope = context
                        .vm
                        .frame()
                        .code_block()
                        .constant_scope(scope_index.into());
                    match crate::builtins::eval::Eval::perform_eval(
                        x,
                        true,
                        Some(scope),
                        strict,
                        context,
                    ) {
                        Ok(result) => context.vm.stack.push(result),
                        Err(err) => return context.handle_error(err),
                    }
                } else {
                    context.vm.stack.push(JsValue::undefined());
                }
                return ControlFlow::Continue(());
            }
        }

        let argument_count = arguments.len();
        context
            .vm
            .stack
            .calling_convention_push_arguments(&arguments);

        execute_tail_call(argument_count, context)
    }
}

impl Operation for CallTailEvalSpread {
    const NAME: &'static str = "CallTailEvalSpread";
    const INSTRUCTION: &'static str = "INST - CallTailEvalSpread";
    const COST: u8 = 5;
}

/// Parses the import attributes from the options object.
fn parse_import_attributes(
    specifier: JsString,
    options: &JsValue,
    context: &mut Context,
) -> JsResult<ModuleRequest> {
    // Taken from `EvaluateImportCall`
    //
    // <https://tc39.es/ecma262/#sec-evaluate-import-call>

    // 1. Let attributes be a new empty List.
    let mut attributes = Vec::new();

    // 2. If options is not undefined, then
    if !options.is_undefined() {
        // a. If Type(options) is not Object, throw a TypeError exception.
        let Some(options_obj) = options.as_object() else {
            return Err(JsNativeError::typ()
                .with_message("import options must be an object or undefined")
                .into());
        };

        // b. Let attributesObj be ? Get(options, "with").
        let attributes_obj = options_obj.get(crate::js_str!("with"), context)?;

        // c. If attributesObj is not undefined, then
        if !attributes_obj.is_undefined() {
            // i. If Type(attributesObj) is not Object, throw a TypeError exception.
            let Some(attributes_obj) = attributes_obj.as_object() else {
                return Err(JsNativeError::typ()
                    .with_message("the 'with' option must be an object")
                    .into());
            };

            // ii. Let entries be ? EnumerableOwnProperties(attributesObj, "key+value").
            let entries = attributes_obj.enumerable_own_property_names(
                crate::property::PropertyNameKind::KeyAndValue,
                context,
            )?;

            // iii. For each entry in entries, do
            attributes.reserve(entries.len());
            for entry in entries {
                let entry = entry
                    .as_object()
                    .js_expect("entry from EnumerableOwnProperties must be an object")?;

                // 1. Let key be entry.[[Key]].
                let key = entry.get(0, context)?;
                let key_str = key
                    .as_string()
                    .js_expect("key from EnumerableOwnProperties must be a string")?
                    .clone();

                // 2. Let value be entry.[[Value]].
                let value = entry.get(1, context)?;

                // 3. If Type(value) is not String, throw a TypeError exception.
                let Some(value_str) = value.as_string() else {
                    return Err(JsNativeError::typ()
                        .with_message("import attribute value must be a string")
                        .into());
                };
                let value_str = value_str.clone();

                // 4. Append the Record { [[Key]]: key, [[Value]]: value } to attributes.
                attributes.push(ImportAttribute::new(key_str, value_str));
            }
        }
    }

    // 3. Return the Record { [[Specifier]]: specifier, [[Attributes]]: attributes }.
    Ok(ModuleRequest::new(specifier, attributes.into_boxed_slice()))
}

/// Loads the module of a dynamic import. This combines the operations:
/// - [`HostLoadImportedModule(referrer, specifierString, empty, promiseCapability).`][load]
/// - [`FinishLoadingImportedModule ( referrer, specifier, payload, result )`][finish]
/// - [`ContinueDynamicImport ( promiseCapability, moduleCompletion )`][continue]
///
/// [load]: https://tc39.es/ecma262/#sec-HostLoadImportedModule
/// [finish]: https://tc39.es/ecma262/#sec-FinishLoadingImportedModule
/// [continue]: https://tc39.es/ecma262/#sec-ContinueDynamicImport
async fn load_dyn_import(
    referrer: Referrer,
    request: ModuleRequest,
    cap: PromiseCapability,
    phase: u32,
    context: &RefCell<&mut Context>,
) -> JsResult<()> {
    let loader = context.borrow().module_loader();
    let fut = loader.load_imported_module(referrer.clone(), request.clone(), context);
    let mut stack = [MaybeUninit::<u8>::uninit(); 16];
    let mut heap = Vec::<MaybeUninit<u8>>::new();
    let completion = fut.init2(&mut stack, &mut heap).await;

    continue_dyn_import(
        referrer,
        request,
        &cap,
        phase,
        completion,
        &mut context.borrow_mut(),
    )
}

fn continue_dyn_import(
    referrer: Referrer,
    request: ModuleRequest,
    cap: &PromiseCapability,
    phase: u32,
    completion: JsResult<Module>,
    context: &mut Context,
) -> JsResult<()> {
    // `ContinueDynamicImport ( promiseCapability, moduleCompletion )`
    // https://tc39.es/ecma262/#sec-ContinueDynamicImport

    // `FinishLoadingImportedModule ( referrer, specifier, payload, result )`
    // https://tc39.es/ecma262/#sec-FinishLoadingImportedModule

    let module = match completion {
        // 1. If moduleCompletion is an abrupt completion, then
        Err(err) => {
            // a. Perform ! Call(promiseCapability.[[Reject]], undefined, « moduleCompletion.[[Value]] »).
            let err = err.into_opaque(context)?;
            cap.reject()
                .call(&JsValue::undefined(), &[err], context)
                .expect("default `reject` function cannot throw");

            // b. Return unused.
            return Ok(());
        }
        Ok(m) => m,
    };

    // 1. If result is a normal completion, then
    match referrer {
        Referrer::Module(mod_ref) => {
            let ModuleKind::SourceText(src) = mod_ref.kind() else {
                panic!("referrer cannot be a synthetic module");
            };

            let mut loaded_modules = src.loaded_modules().borrow_mut();

            //     a. If referrer.[[LoadedModules]] contains a Record whose [[Specifier]] is specifier, then
            //     b. Else,
            //         i. Append the Record { [[Specifier]]: specifier, [[Module]]: result.[[Value]] } to referrer.[[LoadedModules]].
            let entry = loaded_modules
                .entry(request)
                .or_insert_with(|| module.clone());

            //         i. Assert: That Record's [[Module]] is result.[[Value]].
            debug_assert_eq!(&module, entry);

            // Same steps apply to referrers below
        }
        Referrer::Realm(realm) => {
            let mut loaded_modules = realm.loaded_modules().borrow_mut();
            let entry = loaded_modules
                .entry(request.specifier().clone())
                .or_insert_with(|| module.clone());
            debug_assert_eq!(&module, entry);
        }
        Referrer::Script(script) => {
            let mut loaded_modules = script.loaded_modules().borrow_mut();
            let entry = loaded_modules
                .entry(request.specifier().clone())
                .or_insert_with(|| module.clone());
            debug_assert_eq!(&module, entry);
        }
    }

    // Source phase (phase == 2): resolve with `module.GetModuleSource()`,
    // or reject with a SyntaxError if not available for this module kind.
    if phase == 2 {
        match module.get_module_source() {
            Ok(source_obj) => {
                cap.resolve()
                    .call(&JsValue::undefined(), &[source_obj.into()], context)
                    .expect("default `resolve` function cannot throw");
            }
            Err(err) => {
                let err = JsError::into_opaque(err, context)?;
                cap.reject()
                    .call(&JsValue::undefined(), &[err], context)
                    .expect("default `reject` function cannot throw");
            }
        }
        return Ok(());
    }

    // 2. Let module be moduleCompletion.[[Value]].
    // 3. Let loadPromise be module.LoadRequestedModules().
    let load = module.load(context);

    // 4. Let rejectedClosure be a new Abstract Closure with parameters (reason) that captures promiseCapability and performs the following steps when called:
    // 5. Let onRejected be CreateBuiltinFunction(rejectedClosure, 1, "", « »).
    let on_rejected = FunctionObjectBuilder::new(
        context.realm(),
        NativeFunction::from_copy_closure_with_captures(
            |_, args, cap, context| {
                //     a. Perform ! Call(promiseCapability.[[Reject]], undefined, « reason »).
                cap.reject()
                    .call(&JsValue::undefined(), args, context)
                    .expect("default `reject` function cannot throw");

                //     b. Return unused.
                Ok(JsValue::undefined())
            },
            cap.clone(),
        ),
    )
    .build();

    // 6. Let linkAndEvaluateClosure be a new Abstract Closure with no parameters that captures module, promiseCapability, phase, and onRejected and performs the following steps when called:
    // 7. Let linkAndEvaluate be CreateBuiltinFunction(linkAndEvaluateClosure, 0, "", « »).
    let link_evaluate = FunctionObjectBuilder::new(
        context.realm(),
        NativeFunction::from_copy_closure_with_captures(
            |_, _, (module, cap, on_rejected, phase), context| {
                // a. Let link be Completion(module.Link()).
                // b. If link is an abrupt completion, then
                if let Err(e) = module.link(context) {
                    // i. Perform ! Call(promiseCapability.[[Reject]], undefined, « link.[[Value]] »).
                    let e = e.into_opaque(context)?;
                    cap.reject()
                        .call(&JsValue::undefined(), &[e], context)
                        .expect("default `reject` function cannot throw");
                    // ii. Return unused.
                    return Ok(JsValue::undefined());
                }

                // c. Let fulfilledClosure be a new Abstract Closure with no parameters that captures module, promiseCapability, and phase and performs the following steps when called:
                // d. Let onFulfilled be CreateBuiltinFunction(fulfilledClosure, 0, "", « »).
                let phase_val = *phase;
                let fulfill = FunctionObjectBuilder::new(
                    context.realm(),
                    NativeFunction::from_copy_closure_with_captures(
                        |_, _, (module, cap, phase), context| {
                            // i. Let namespace be GetModuleNamespace(module, phase).
                            let namespace = if *phase == 1 {
                                module.deferred_namespace(context)
                            } else {
                                module.namespace(context)
                            };

                            // ii. Perform ! Call(promiseCapability.[[Resolve]], undefined, « namespace »).
                            cap.resolve()
                                .call(&JsValue::undefined(), &[namespace.into()], context)
                                .expect("default `resolve` function cannot throw");

                            // iii. Return unused.
                            Ok(JsValue::undefined())
                        },
                        (module.clone(), cap.clone(), phase_val),
                    ),
                )
                .build();

                if phase_val == 1 {
                    // Deferred dynamic import (`import.defer()`):
                    // Only evaluate asynchronous transitive dependencies, then resolve with the
                    // deferred namespace object.
                    let async_deps =
                        module.gather_asynchronous_transitive_dependencies(&mut Vec::new());

                    if async_deps.is_empty() {
                        let resolved_cap = PromiseCapability::new(
                            &context.intrinsics().constructors().promise().constructor(),
                            context,
                        )
                        .expect("capability creation must succeed for %Promise%");
                        resolved_cap
                            .resolve()
                            .call(&JsValue::undefined(), &[], context)
                            .expect("default `resolve` function cannot throw");
                        let resolved_promise =
                            crate::object::JsPromise::from_object(resolved_cap.promise().clone())
                                .expect("promise created from %Promise% is always native");
                        Promise::perform_promise_then(
                            &resolved_promise,
                            Some(fulfill),
                            Some(on_rejected.clone()),
                            None,
                            context,
                        );
                    } else {
                        let mut promises = Vec::with_capacity(async_deps.len());
                        for dep in async_deps {
                            promises.push(dep.evaluate(context)?);
                        }
                        let state =
                            boa_gc::Gc::new(boa_gc::GcRefCell::new((promises.len(), false)));
                        for dep_promise in promises {
                            let on_dep_fulfilled = FunctionObjectBuilder::new(
                                context.realm(),
                                NativeFunction::from_copy_closure_with_captures(
                                    |_, _, (state, fulfill), context| {
                                        let should_fulfill = {
                                            let mut guard = state.borrow_mut();
                                            if guard.1 {
                                                false
                                            } else {
                                                guard.0 -= 1;
                                                if guard.0 == 0 {
                                                    guard.1 = true;
                                                    true
                                                } else {
                                                    false
                                                }
                                            }
                                        };
                                        if should_fulfill {
                                            fulfill.call(&JsValue::undefined(), &[], context)?;
                                        }
                                        Ok(JsValue::undefined())
                                    },
                                    (state.clone(), fulfill.clone()),
                                ),
                            )
                            .build();
                            let on_dep_rejected = FunctionObjectBuilder::new(
                                context.realm(),
                                NativeFunction::from_copy_closure_with_captures(
                                    |_, args, (state, on_rejected), context| {
                                        let should_reject = {
                                            let mut guard = state.borrow_mut();
                                            if guard.1 {
                                                false
                                            } else {
                                                guard.1 = true;
                                                true
                                            }
                                        };
                                        if should_reject {
                                            on_rejected.call(
                                                &JsValue::undefined(),
                                                args,
                                                context,
                                            )?;
                                        }
                                        Ok(JsValue::undefined())
                                    },
                                    (state.clone(), on_rejected.clone()),
                                ),
                            )
                            .build();
                            Promise::perform_promise_then(
                                &dep_promise,
                                Some(on_dep_fulfilled),
                                Some(on_dep_rejected),
                                None,
                                context,
                            );
                        }
                    }
                } else {
                    // c. Let evaluatePromise be module.Evaluate().
                    let evaluate = module.evaluate(context)?;

                    // f. Perform PerformPromiseThen(evaluatePromise, onFulfilled, onRejected).
                    Promise::perform_promise_then(
                        &evaluate,
                        Some(fulfill),
                        Some(on_rejected.clone()),
                        None,
                        context,
                    );
                }

                // g. Return unused.
                Ok(JsValue::undefined())
            },
            (module.clone(), cap.clone(), on_rejected.clone(), phase),
        ),
    )
    .build();

    // 8. Perform PerformPromiseThen(loadPromise, linkAndEvaluate, onRejected).
    Promise::perform_promise_then(&load, Some(link_evaluate), Some(on_rejected), None, context);

    // 9. Return unused.
    Ok(())
}

/// `ImportCall` implements the Opcode Operation for `Opcode::ImportCall`
///
/// Operation:
///  - Dynamically imports a module
#[derive(Debug, Clone, Copy)]
pub(crate) struct ImportCall;

impl ImportCall {
    #[inline(always)]
    pub(super) fn operation(
        (specifier_op, options_op, phase_op): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        // Import Calls
        // Runtime Semantics: Evaluation
        // https://tc39.es/ecma262/#sec-import-call-runtime-semantics-evaluation

        let phase: u32 = phase_op.into();

        // 1. Let referrer be GetActiveScriptOrModule().
        // 2. If referrer is null, set referrer to the current Realm Record.
        let referrer = context
            .get_active_script_or_module()
            .map_or_else(|| Referrer::Realm(context.realm().clone()), Into::into);

        // 3. Let argRef be ? Evaluation of AssignmentExpression.
        // 4. Let specifier be ? GetValue(argRef).
        let specifier = context.vm.get_register(specifier_op.into()).clone();

        // Get options if provided
        let options = context.vm.get_register(options_op.into()).clone();

        // 5. Let promiseCapability be ! NewPromiseCapability(%Promise%).
        let cap = PromiseCapability::new(
            &context.intrinsics().constructors().promise().constructor(),
            context,
        )
        .expect("operation cannot fail for the %Promise% intrinsic");
        let promise = cap.promise().clone();

        // 6. Let specifierString be Completion(ToString(specifier)).
        let specifier_str = match specifier.to_string(context) {
            Ok(s) => s,
            // 7. IfAbruptRejectPromise(specifierString, promiseCapability).
            Err(err) => {
                let err = err.into_opaque(context)?;
                cap.reject().call(&JsValue::undefined(), &[err], context)?;
                context.vm.set_register(specifier_op.into(), promise.into());
                return Ok(());
            }
        };

        let request = match parse_import_attributes(specifier_str, &options, context) {
            Ok(req) => req,
            Err(err) => {
                let err = err.into_opaque(context)?;
                cap.reject().call(&JsValue::undefined(), &[err], context)?;
                context.vm.set_register(specifier_op.into(), promise.into());
                return Ok(());
            }
        };

        // 8. Perform HostLoadImportedModule(referrer, specifierString, empty, promiseCapability).
        let realm = context.realm().clone();
        let module_loader = context.module_loader();
        let detached = module_loader.clone().load_imported_module_job(
            referrer.clone(),
            request.clone(),
            context,
        );
        let job = if let Some(job) = detached {
            NativeAsyncJob::from_future_with_realm(
                job,
                move |completion, context| {
                    let completion = completion.call(context);
                    continue_dyn_import(referrer, request, &cap, phase, completion, context)?;
                    Ok(JsValue::undefined())
                },
                realm,
            )
        } else {
            NativeAsyncJob::with_realm(
                async move |context| {
                    load_dyn_import(referrer, request, cap, phase, context).await?;
                    Ok(JsValue::undefined())
                },
                realm,
            )
        };
        context.enqueue_job(job.into());

        // 9. Return promiseCapability.[[Promise]].
        context.vm.set_register(specifier_op.into(), promise.into());

        Ok(())
    }
}

impl Operation for ImportCall {
    const NAME: &'static str = "ImportCall";
    const INSTRUCTION: &'static str = "INST - ImportCall";
    const COST: u8 = 15;
}

#[cfg(all(test, not(feature = "trace"), not(feature = "arith-instrument")))]
mod tests {
    use crate::{JsValue, Source, interpreter};

    /// Functions with a loop do not run as short methods, so a call to one enters a frame.
    const FUNCTIONS: &str = r#"
        function one(a) { var t = 0; for (var i = 0; i < 2; i++) { t += a; } return t; }
        function two(a, b) { var t = 0; for (var i = 0; i < 2; i++) { t += a - (b | 0); } return t; }
        function three(a, b, c) { var t = 0; for (var i = 0; i < 2; i++) { t += a + b + c; } return t; }
        function Pair(a, b) { this.a = a; this.b = b; }
        function Loop(a, b) { var t = 0; for (var i = 0; i < 2; i++) { t += a; } this.a = t; this.b = b; }
        function Early(a) { if (a > 2) { return { early: a }; } this.a = a; return 5; }
        var methods = { twice: function (a) { return a + a; }, total: function (a, b) { var t = 0; for (var i = 0; i < 2; i++) { t += a + b; } return t; } };
        var lazy = { get value() { var t = 0; for (var j = 0; j < 2; j++) { t++; } return t; } };
        function drive(n) {
            var s = 0;
            for (var i = 0; i < n; i++) {
                s += one(i) + two(i, 1) + three(i, 2, 3) + two(i) + one(i, 2, 3);
                s += new Pair(i, 1).a + new Loop(i, 2).a + (new Pair(i).b | 0) + (new Early(i).early | 0) + (new Early(i).a | 0);
                s += methods.twice(i) + methods.total(i, 1);
                s += [i, 1, 2].map(function (x, k, all) { var t = 0; for (var j = 0; j < 2; j++) { t += x + k; } return t + all.length; }).join("").length;
                s += [3, 1, 2].sort(function (a, b) { var t = 0; for (var j = 0; j < 2; j++) { t += a; } return a - b + t * 0; })[0];
                s += lazy.value + lazy.value;
                [1].forEach(function () { s += typeof this === "object" ? 1 : 0; }, 5);
                [1].forEach(function () { "use strict"; s += typeof this === "number" ? 1 : 0; }, 5);
            }
            return s;
        }
    "#;

    #[test]
    fn metered_calls_start_after_the_instructions_that_set_up_the_parameters() {
        let mut context = interpreter();
        context.eval(Source::from_bytes(FUNCTIONS)).unwrap();
        context.set_instruction_budget(1_000_000);
        context.replace_execution_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_secs(3600),
        ));
        let result = context.eval(Source::from_bytes("drive(10)")).unwrap();
        assert_eq!(result, JsValue::new(1026));
        assert!(context.vm.direct_calls_reusing_arguments > 30);
        assert!(context.vm.direct_constructs > 20);
        assert!(context.vm.direct_host_calls > 20);
    }

    #[cfg(feature = "jit")]
    #[test]
    fn calls_that_skip_their_parameter_setup_stop_at_the_canonical_instruction() {
        // With a collection on every allocation, a context costs about a tenth of a second,
        // and the full sweep needs about a thousand of them. It compares a cold start with a
        // warm one, which only differ in whether calls skip their parameter setup.
        if cfg!(feature = "gc-stress") {
            const CALL: &str = "one(1) + two(2, 1) + new Loop(1, 2).a + [1].map(function (x) { var t = 0; for (var j = 0; j < 2; j++) { t += x; } return t; })[0]";
            let run = |budget: usize, warm: bool| {
                let mut context = interpreter();
                context.eval(Source::from_bytes(FUNCTIONS)).unwrap();
                if warm {
                    for _ in 0..6 {
                        context.eval(Source::from_bytes(CALL)).unwrap();
                    }
                }
                context.set_instruction_budget(budget);
                let result = context.eval(Source::from_bytes(CALL));
                (
                    result.is_ok(),
                    result.ok(),
                    context.instruction_budget_remaining(),
                )
            };
            let (done, _, left) = run(1_000_000, true);
            assert!(done);
            let needed = 1_000_000 - left.expect("a budget is set");
            for budget in (1..=needed + 2).step_by(needed / 30 + 1) {
                assert_eq!(run(budget, false), run(budget, true), "budget {budget}");
            }
            return;
        }
        super::super::metering_tests::assert_fused_matches_canonical(FUNCTIONS, "drive(4)");
    }

    #[test]
    fn proper_tail_calls_preserve_stack_and_semantics() {
        const SCRIPT: &str = r#"
            "use strict";
            function sum(n, acc) {
                if (n === 0) return acc;
                return sum(n - 1, acc + 1);
            }
            function isEven(n) {
                return n === 0 ? true : isOdd(n - 1);
            }
            function isOdd(n) {
                return n === 0 ? false : isEven(n - 1);
            }
            function viaLogical(n, acc) {
                return n === 0 && acc || viaLogical(n - 1, acc + 1);
            }
            function viaCommaSpread(n, acc) {
                if (n === 0) return acc;
                return (0, viaCommaSpread)(...[n - 1, acc + 1]);
            }
            function viaTemplate(strings, n, acc) {
                if (n === 0) return acc + strings[0].length;
                return viaTemplate`x${n - 1}${acc + 1}`;
            }
            function tryCatchNotTail() {
                try {
                    return (() => { throw new Error("caught"); })();
                } catch (e) {
                    return e.message;
                }
            }
            let finallyRan = 0;
            function tryFinallyRuns() {
                try {
                    return (() => 7)();
                } finally {
                    finallyRan += 1;
                }
            }
            function finallyTail(n, acc) {
                try {
                    if (n === 0) return acc;
                } finally {
                    if (n > 0) return finallyTail(n - 1, acc + 1);
                }
            }
            function Ctor(x) {
                this.x = x;
                return (() => 42)();
            }
            function tailRevokedProxy() {
                const { proxy, revoke } = Proxy.revocable(() => 1, {});
                revoke();
                return proxy();
            }
            let proxyCaught = false;
            try {
                tailRevokedProxy();
            } catch (e) {
                proxyCaught = e instanceof TypeError;
            }
            [
                sum(25000, 0),
                isEven(25000),
                isOdd(25001),
                viaLogical(25000, 1),
                viaCommaSpread(5000, 0),
                viaTemplate`x${10000}${0}`,
                tryCatchNotTail(),
                tryFinallyRuns(),
                finallyRan,
                finallyTail(10000, 0),
                new Ctor(99).x,
                proxyCaught,
            ].join(",");
        "#;

        let expected = JsValue::from(crate::js_string!(
            "25000,true,true,25001,5000,10001,caught,7,1,10000,99,true"
        ));

        let mut interp = interpreter();
        assert_eq!(
            interp.eval(Source::from_bytes(SCRIPT)).unwrap(),
            expected,
            "interpreter PTC mismatch"
        );

        #[cfg(feature = "jit")]
        {
            let mut jit = crate::Context::default();
            jit.set_jit_thresholds(crate::jit::JitThresholds {
                function_entries: 1,
                loop_backedges: 1,
            });
            assert_eq!(
                jit.eval(Source::from_bytes(SCRIPT)).unwrap(),
                expected,
                "JIT PTC mismatch"
            );
        }
    }
}
