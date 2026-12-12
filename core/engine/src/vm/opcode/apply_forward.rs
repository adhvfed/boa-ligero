//! Compile a guarded interpreter entry for wrappers that forward `arguments`.

use std::{ops::ControlFlow, ptr::NonNull};

use arrayvec::ArrayVec;

use super::{Instruction, InstructionIterator, Opcode, short_methods::Local};
use crate::{
    Context, JsValue,
    builtins::function::{BuiltInFunctionObject, OrdinaryFunction, ThisMode},
    error::EngineError,
    js_string,
    vm::{
        CallFrameFlags, CodeBlock, CompletionRecord, Constant, ResultPlace,
        inline_cache::read_data_through_chain,
    },
};

pub(super) const ENTRY: Opcode = Opcode::Reserved18;

const REGISTER_LIMIT: usize = 12;
const VALUE_LIMIT: usize = 20;
const ARGUMENTS: usize = 1;

#[derive(Clone, Copy, Debug)]
enum Value {
    Undefined,
    Arguments,
    Receiver,
    Argument(usize),
    Global(usize),
    /// A binding of an enclosing function or block, read only when it is initialized.
    Name(usize),
    Property(usize, usize),
    Literal(usize),
    Null,
}

#[derive(Clone, Debug)]
enum Operands {
    ReceiverMethod {
        target: usize,
        apply: usize,
    },
    Planned {
        values: Box<[Value]>,
        operands: [usize; 3],
    },
}

/// Metadata for a receiver-forwarding wrapper of the shape
/// `function() { [return] this.<method>.apply(this, arguments); }`.
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReceiverApplyForward {
    pub(crate) target_ic: usize,
    pub(crate) apply_ic: usize,
    pub(crate) returns_result: bool,
}

#[derive(Clone, Debug)]
pub(super) struct ApplyForward {
    operands: Operands,
    pub(super) call_pc: u32,
    /// The instruction after the call, where the caller continues when the
    /// entry calls the target itself.
    after_call_pc: u32,
    /// The canonical instructions the entry runs in place of the ones before
    /// the call, and the call itself.
    entry_instructions: u8,
    /// Whether the wrapper returns the forwarded call's result (`true`) or
    /// discards it and returns `undefined` (`false`).
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    returns_result: bool,
}

impl ApplyForward {
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(super) const fn receiver_method(&self) -> Option<ReceiverApplyForward> {
        match self.operands {
            Operands::ReceiverMethod { target, apply } => Some(ReceiverApplyForward {
                target_ic: target,
                apply_ic: apply,
                returns_result: self.returns_result,
            }),
            Operands::Planned { .. } => None,
        }
    }

    fn compile(code: &CodeBlock) -> Option<Self> {
        if !code.is_ordinary()
            || code.is_class_constructor()
            || code.has_function_scope()
            || code.has_binding_identifier()
            || code.this_mode == ThisMode::Lexical
            || !code.handlers.is_empty()
            || code.register_count as usize > REGISTER_LIMIT
            || code
                .mapped_arguments_binding_indices
                .iter()
                .any(Option::is_some)
        {
            return None;
        }

        let mut instructions = InstructionIterator::new(&code.bytecode);
        let (
            _,
            _,
            Instruction::CreateMappedArgumentsObject { dst }
            | Instruction::CreateUnmappedArgumentsObject { dst },
        ) = instructions.next()?
        else {
            return None;
        };
        let mut values = vec![Value::Undefined, Value::Arguments];
        let mut registers = [0; REGISTER_LIMIT];
        registers[usize::from(dst)] = ARGUMENTS;
        let mut operands = ArrayVec::<_, 4>::new();

        // The prefix can inspect data and copy locals. No instruction can
        // read the arguments object except for the final, direct push to apply.
        let mut before_call = 1usize;
        while let Some((pc, _, instruction)) = instructions.next() {
            let index = before_call;
            before_call += 1;
            let (dst, value) = match instruction {
                Instruction::Move { dst, src } => {
                    registers[usize::from(dst)] = registers[usize::from(src)];
                    continue;
                }
                Instruction::PushFromRegister { src } => {
                    operands.try_push(registers[usize::from(src)]).ok()?;
                    continue;
                }
                Instruction::Call { argument_count } | Instruction::CallTail { argument_count }
                    if usize::from(argument_count) == 2 =>
                {
                    let [target, method, receiver, arguments] = operands.into_inner().ok()?;
                    let Value::Property(base, ic) = values[method] else {
                        return None;
                    };
                    if target != base
                        || receiver == ARGUMENTS
                        || arguments != ARGUMENTS
                        || code.ic[ic].name != js_string!("apply")
                    {
                        return None;
                    }

                    // The suffix may discard the result or return it directly.
                    // Neither form needs any register from the skipped prefix.
                    let (after_call_pc, _, suffix) = instructions.next()?;
                    let returns_result = match suffix {
                        Instruction::Pop => false,
                        Instruction::PopIntoRegister { dst } => {
                            let Instruction::SetAccumulator { src } = instructions.next()?.2 else {
                                return None;
                            };
                            if usize::from(dst) != usize::from(src) {
                                return None;
                            }
                            true
                        }
                        _ => return None,
                    };
                    if !matches!(instructions.next()?.2, Instruction::CheckReturn)
                        || !matches!(instructions.next()?.2, Instruction::Return)
                    {
                        return None;
                    }
                    // A receiver method needs only these two ordered property reads.
                    let operands = if let Value::Property(source, target_ic) = values[target]
                        && matches!(values[source], Value::Receiver)
                        && matches!(values[receiver], Value::Receiver)
                        && values.iter().enumerate().all(|(index, value)| {
                            index == target
                                || index == method
                                || matches!(
                                    value,
                                    Value::Receiver | Value::Arguments | Value::Undefined
                                )
                        }) {
                        Operands::ReceiverMethod {
                            target: target_ic,
                            apply: ic,
                        }
                    } else {
                        Operands::Planned {
                            values: values.into_boxed_slice(),
                            operands: [target, method, receiver],
                        }
                    };
                    #[cfg(not(all(
                        feature = "jit",
                        target_pointer_width = "64",
                        not(feature = "jsvalue-enum")
                    )))]
                    let _ = returns_result;
                    return Some(Self {
                        operands,
                        call_pc: pc as u32,
                        after_call_pc: after_call_pc as u32,
                        // The first instruction is the entry, already charged
                        // by the interpreter loop. The call is dispatched next.
                        entry_instructions: u8::try_from(index).ok()?,
                        #[cfg(all(
                            feature = "jit",
                            target_pointer_width = "64",
                            not(feature = "jsvalue-enum")
                        ))]
                        returns_result,
                    });
                }
                Instruction::This { dst } => (dst, Value::Receiver),
                Instruction::GetArgument { dst, index } => (dst, Value::Argument(index.into())),
                Instruction::StoreUndefined { dst } => (dst, Value::Undefined),
                Instruction::StoreNull { dst } => (dst, Value::Null),
                Instruction::StoreLiteral { dst, index } => (dst, Value::Literal(index.into())),
                Instruction::GetNameGlobal {
                    dst,
                    binding_index,
                    ic_index,
                } if code.bindings[usize::from(binding_index)].is_global() => {
                    (dst, Value::Global(ic_index.into()))
                }
                Instruction::GetName { dst, binding_index } => {
                    (dst, Value::Name(binding_index.into()))
                }
                Instruction::GetPropertyByName {
                    dst,
                    value,
                    ic_index,
                } => {
                    let source = registers[usize::from(value)];
                    if source == ARGUMENTS {
                        return None;
                    }
                    (dst, Value::Property(source, ic_index.into()))
                }
                _ => return None,
            };
            if values.len() == VALUE_LIMIT {
                return None;
            }
            registers[usize::from(dst)] = values.len();
            values.push(value);
        }
        None
    }

    fn receiver(context: &Context) -> Option<Local<'_>> {
        let frame = context.vm.frame();
        let receiver = &context.vm.stack.stack[frame.this_index()];
        if receiver.is_object() || frame.code_block().strict() {
            Some(Local::Borrowed(receiver))
        } else if receiver.is_null_or_undefined() {
            Some(Local::Owned(frame.realm.global_this().clone().into()))
        } else {
            None
        }
    }

    fn operands(&self, context: &Context) -> Option<[JsValue; 3]> {
        let frame = context.vm.frame();
        let code = frame.code_block();
        let undefined = JsValue::undefined();
        let (plan, operands) = match &self.operands {
            Operands::ReceiverMethod { target, apply } => {
                let receiver = Self::receiver(context)?;
                let receiver = receiver.value(&undefined);
                let object = receiver.as_object_borrowed()?;
                let target = read_data_through_chain(&object, &code.ic[*target])?;
                let target_object = target.as_object_borrowed()?;
                let method = read_data_through_chain(&target_object, &code.ic[*apply])?;
                let method_object = method.as_object_borrowed()?;
                return BuiltInFunctionObject::is_apply(&method_object)
                    .then(|| [target, method, receiver.clone()]);
            }
            Operands::Planned { values, operands } => (values, operands),
        };
        let mut values = ArrayVec::<Local<'_>, VALUE_LIMIT>::new();
        for &value in plan {
            values.push(match value {
                Value::Undefined | Value::Arguments => Local::Undefined,
                Value::Null => Local::Owned(JsValue::null()),
                Value::Literal(index) => Local::Owned(match &code.constants[index] {
                    Constant::String(value) => value.clone().into(),
                    Constant::BigInt(value) => value.clone().into(),
                    _ => return None,
                }),
                Value::Receiver => Self::receiver(context)?,
                Value::Argument(index) => context
                    .vm
                    .stack
                    .get_argument(frame, index)
                    .map_or(Local::Undefined, Local::Borrowed),
                Value::Global(ic) => {
                    if !context.binding_locator_stable()
                        || frame.realm.is_global_lex_shadowed(&code.ic[ic].name)
                    {
                        return None;
                    }
                    Local::Owned(read_data_through_chain(
                        frame.realm.global_object(),
                        &code.ic[ic],
                    )?)
                }
                Value::Name(index) => Local::Owned(super::GetName::try_read(
                    super::IndexOperand::new(u32::try_from(index).ok()?),
                    context,
                )?),
                Value::Property(source, ic) => {
                    let object = values[source].value(&undefined).as_object_borrowed()?;
                    Local::Owned(read_data_through_chain(&object, &code.ic[ic])?)
                }
            });
        }
        let method = values[operands[1]].value(&undefined).as_object_borrowed()?;
        if !BuiltInFunctionObject::is_apply(&method) {
            return None;
        }
        Some(operands.map(|index| values[index].value(&undefined).clone()))
    }
}

impl CodeBlock {
    pub(crate) fn initialize_apply_forwarding(&mut self) {
        if let Some(plan) = ApplyForward::compile(self) {
            self.bytecode.install_apply_forwarding(plan);
        }
    }
}

/// The operands of a forwarded call, after the instructions before the call were charged.
struct Prepared {
    /// The target, `apply` and the receiver.
    operands: [JsValue; 3],
    call_pc: u32,
    after_call_pc: u32,
}

/// Computes the operands of the forwarded call and charges the instructions
/// before it. Returns `None` when the canonical instructions must run instead,
/// or the error of an execution deadline that has passed.
fn prepare<const METERED: bool>(context: &mut Context) -> Result<Option<Prepared>, EngineError> {
    if context.observes_interpreter_instructions() || context.check_runtime_limits().is_err() {
        return Ok(None);
    }

    let Some(plan) = context.vm.frame().code_block().bytecode.apply_forwarding() else {
        return Ok(None);
    };
    let Some(operands) = plan.operands(context) else {
        return Ok(None);
    };
    let call_pc = plan.call_pc;
    let after_call_pc = plan.after_call_pc;
    if METERED {
        let entry_instructions = plan.entry_instructions;
        // The operands are computed without side effects, so a miss here leaves the
        // canonical instructions to run one at a time.
        if !context.try_charge_callee_instructions(entry_instructions) {
            return Ok(None);
        }
        // The call that follows can take long, so the clock is read before it.
        if context.requires_execution_checkpoints()
            && let Err(error) = context.read_clock_if_due()
        {
            context.vm.frame_mut().pc = call_pc;
            return Err(error);
        }
    }
    Ok(Some(Prepared {
        operands,
        call_pc,
        after_call_pc,
    }))
}

/// Stages the operands of the forwarded call for the canonical call
/// instruction, which calls the built-in `apply`. Returns the offset of that
/// instruction.
fn stage_canonical(context: &mut Context, prepared: Prepared) -> u32 {
    context.vm.stack.stack.extend(prepared.operands);
    context.vm.stack.push(JsValue::undefined());
    context.vm.forward_apply_arguments = true;
    prepared.call_pc
}

/// Calls the target of `apply` with the arguments of the current frame, as the
/// built-in `apply` does, without the native call. An initializer of a new
/// receiver runs without a frame. A function that needs only a frame gets one,
/// and the current frame continues after the call when it returns. Returns
/// `None`, having changed nothing, for any other target.
#[cfg(not(feature = "trace"))]
fn call_target(
    context: &mut Context,
    prepared: &Prepared,
) -> Option<ControlFlow<CompletionRecord>> {
    #[cfg(test)]
    if context.vm.direct_forwarded_apply_disabled {
        return None;
    }
    let [target, _, receiver] = &prepared.operands;
    let object = target.as_object_borrowed()?;
    if !OrdinaryFunction::is_function_object(&object) {
        return None;
    }
    if let Some(executed) =
        super::initializer::try_forwarded_initializer(&object, receiver, context)
    {
        context.charge_fused_instructions(executed);
        #[cfg(test)]
        {
            context.vm.forwarded_initializer_calls += 1;
            context.vm.direct_forwarded_apply_calls += 1;
        }
        context.vm.frame_mut().pc = prepared.after_call_pc;
        context.vm.stack.push(JsValue::undefined());
        return Some(ControlFlow::Continue(()));
    }
    if context.collects_jit_feedback() || !context.allows_direct_entry() {
        return None;
    }
    // SAFETY: The type was checked above. Entering the frame only moves values and changes
    // reference counts. It runs no JavaScript, so nothing borrows the function mutably while
    // `function` is in use, and `target` keeps the object alive.
    let function = unsafe { object.downcast_ref_unguarded::<OrdinaryFunction>() }?;
    if !function.code.enters_directly_after_short_method() {
        return None;
    }
    let arguments = context.vm.frame().arguments_range();
    let argument_count = arguments.len();
    context.vm.frame_mut().pc = prepared.after_call_pc;
    context.vm.stack.push(receiver.clone());
    context.vm.stack.push(target.clone());
    context
        .vm
        .stack
        .calling_convention_copy_arguments(arguments);
    let reuse_arguments = context.try_charge_argument_prologue(&function.code);
    #[cfg(test)]
    {
        context.vm.direct_forwarded_apply_calls += 1;
    }
    context.vm.push_direct_frame(
        function,
        argument_count,
        reuse_arguments,
        CallFrameFlags::empty(),
        ResultPlace::STACK,
    );
    Some(super::Call::enter_callee(ResultPlace::STACK, context))
}

pub(super) unsafe fn enter(
    context: &mut Context,
    pc: u32,
    _operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    match prepare::<true>(context) {
        Ok(Some(prepared)) => {
            #[cfg(not(feature = "trace"))]
            if let Some(flow) = call_target(context, &prepared) {
                if let ControlFlow::Break(record) = flow {
                    *completion = Some(record);
                    return true;
                }
                return false;
            }
            let call_pc = stage_canonical(context, prepared);
            let completed = Opcode::dispatch_canonical(context, call_pc, completion);
            context.vm.forward_apply_arguments = false;
            completed
        }
        Ok(None) => Opcode::dispatch_canonical(context, pc, completion),
        Err(error) => {
            if let ControlFlow::Break(record) = context.handle_error(error.into()) {
                *completion = Some(record);
                return true;
            }
            false
        }
    }
}

#[cfg(feature = "jit")]
pub(crate) extern "C" fn enter_native(
    context: *mut Context,
    _: u32,
    register_slot: *mut *mut JsValue,
) -> u64 {
    // SAFETY: the unmetered boxed entry supplies an exclusively borrowed VM
    // and its live register slot. The staged operands belong to this frame.
    unsafe {
        // The unmetered entry cannot charge exact instruction budgets.
        if (*context).requires_exact_instruction_budget() {
            return 0;
        }
        let Ok(Some(prepared)) = prepare::<false>(&mut *context) else {
            return 0;
        };
        let call_pc = stage_canonical(&mut *context, prepared);
        #[cfg(test)]
        {
            (*context).vm.boxed_forwarded_apply_calls += 1;
        }
        let status = super::JIT_BASELINE_UNMETERED_OPS[Opcode::Call as usize](
            context,
            call_pc,
            register_slot,
        );
        (*context).vm.forward_apply_arguments = false;
        status
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;

    use super::*;
    use crate::{Source, builtins::function::OrdinaryFunction};

    fn interpreter() -> Context {
        #[cfg(feature = "jit")]
        let mut context = Context::default();
        #[cfg(feature = "jit")]
        context.disable_jit();
        #[cfg(not(feature = "jit"))]
        let context = Context::default();
        context
    }

    fn eval(context: &mut Context, source: &str) -> JsValue {
        context
            .eval(Source::from_bytes(source))
            .expect("evaluate script")
    }

    fn compiled_plan(context: &mut Context, name: &str) {
        let object = eval(context, name).as_object().unwrap();
        let function = object.downcast_ref::<OrdinaryFunction>().unwrap();
        let code = function.codeblock();
        assert!(
            matches!(
                code.bytecode.short_method.get().and_then(Option::as_deref),
                Some(super::super::short_methods::Plan::Apply(_))
            ),
            "{code}"
        );
    }

    #[test]
    fn sloppy_and_strict_wrappers_forward_large_argument_lists() {
        let mut context = interpreter();
        eval(
            &mut context,
            indoc! {r#"
            function inspect() {
                "use strict";
                return [this === undefined, arguments.length, arguments[63]].join(",");
            }
            function sloppyForward() { return inspect.apply(undefined, arguments); }
            function strictForward() { "use strict"; return inspect.apply(this, arguments); }
            const inputs = Array.from({ length: 64 }, (_, index) => index);
        "#},
        );
        for wrapper in ["sloppyForward", "strictForward"] {
            for _ in 0..3 {
                assert_eq!(
                    eval(&mut context, &format!("{wrapper}(...inputs)")),
                    js_string!("true,64,63").into()
                );
            }
            compiled_plan(&mut context, wrapper);
        }
        assert!(context.vm.forwarded_apply_calls >= 2);
    }

    #[test]
    fn replaced_apply_receives_the_real_arguments_object() {
        let mut context = interpreter();
        eval(
            &mut context,
            indoc! {r#"
            function target(value) { return value + 1; }
            target.apply = Function.prototype.apply;
            function forward() { return target.apply(null, arguments); }
        "#},
        );
        for _ in 0..3 {
            assert_eq!(eval(&mut context, "forward(4)"), 5.into());
        }
        let hits = context.vm.forwarded_apply_calls;
        assert!(hits > 0);
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            const original = target.apply;
            const observations = [];
            target.apply = function (receiver, args) {
                observations.push(receiver === null, Object.prototype.toString.call(args), args[0]);
                return original.call(this, receiver, args);
            };
            [forward(4), observations.join(",")].join("|")
        "#}
            ),
            js_string!("5|true,[object Arguments],4").into()
        );
        assert_eq!(context.vm.forwarded_apply_calls, hits);
    }

    #[test]
    fn megamorphic_wrappers_stop_at_accessors_and_proxy_prototypes() {
        let mut context = interpreter();
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            function forward() { return this.target.apply(this, arguments); }
            const sum = Array.from({ length: 8 }, (_, index) => {
                const receiver = Object.create({ target(value) { return index + value; } });
                return forward.call(receiver, 1);
            }).reduce((a, b) => a + b);
            sum
        "#}
            ),
            36.into()
        );
        let hits = context.vm.forwarded_apply_calls + context.vm.direct_forwarded_apply_calls;
        assert_eq!(hits, 8);
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            let accesses = 0;
            const getter = { get target() { ++accesses; return value => value + 1; } };
            const proxy = new Proxy({ target(value) { return value + 2; } }, {
                get(target, property, receiver) {
                    ++accesses;
                    return Reflect.get(target, property, receiver);
                },
            });
            [forward.call(Object.create(getter), 3),
             forward.call(Object.create(proxy), 3), accesses].join(",")
        "#}
            ),
            js_string!("4,5,2").into()
        );
        assert_eq!(
            context.vm.forwarded_apply_calls + context.vm.direct_forwarded_apply_calls,
            hits
        );
    }

    #[test]
    fn escaping_mapped_and_spread_arguments_are_materialized() {
        let mut context = interpreter();
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            function target(value) { return value; }
            let escaped;
            function escape() { escaped = arguments; return target.apply(null, arguments); }
            function mapped(value) { arguments[0] = 6; return target.apply(null, arguments) + value; }
            function mappedFormal(value) { value = 9; return target.apply(null, arguments); }
            function spread() { return target.apply(...[null, arguments]); }
            [escape(3), Object.prototype.toString.call(escaped), escaped[0],
             mapped(1), mappedFormal(4), spread(7)].join(",")
        "#}
            ),
            js_string!("3,[object Arguments],3,12,9,7").into()
        );
        assert_eq!(context.vm.forwarded_apply_calls, 0);
    }

    #[test]
    fn forwarding_a_constructor_preserves_the_wrapper_and_apply_stack() {
        let mut fast = interpreter();
        let mut canonical = interpreter();
        let definition = indoc! {r#"
            function Wrapper() { this.initialize.apply(this, arguments); }
            Wrapper.prototype.initialize = function initialize(value) {
                if (value < 0) throw new Error("initializer failure");
                this.value = value;
            };
        "#};
        for context in [&mut fast, &mut canonical] {
            eval(context, definition);
            for _ in 0..3 {
                assert_eq!(eval(context, "new Wrapper(8).value"), 8.into());
            }
        }
        compiled_plan(&mut fast, "Wrapper");
        let hits = fast.vm.forwarded_apply_calls;
        assert!(hits > 0);
        canonical.set_instruction_budget(10_000);
        let source = "try { new Wrapper(-1) } catch (error) { error.stack }";
        let stack = eval(&mut fast, source);
        assert!(fast.vm.forwarded_apply_calls > hits);
        assert_eq!(stack, eval(&mut canonical, source));
        let stack = stack.as_string().unwrap().to_std_string_escaped();
        assert!(stack.contains("initialize") && stack.contains("Wrapper"));
    }

    const WRAPPERS: &str = indoc! {r#"
        function Point() { this.initialize.apply(this, arguments); }
        Point.prototype.initialize = function (x, y) {
            this.x = x ? x : 0;
            this.y = y;
            this.flag = !x;
        };
        function Branchy() { this.initialize.apply(this, arguments); }
        Branchy.prototype.initialize = function (a) {
            if (a) { this.a = a; } else { this.a = 1; this.b = 2; }
        };
        function Thrower() { this.initialize.apply(this, arguments); }
        Thrower.prototype.initialize = function (a) {
            if (a < 0) throw new Error("bad");
            this.a = a;
        };
        function build(n) {
            let out = 0;
            for (let i = 0; i < n; i++) {
                const p = new Point(i, i + 1);
                const b = new Branchy(i % 2);
                out += p.x + p.y + (p.flag ? 1 : 0) + b.a + (b.b || 0);
                try { new Thrower(i === 2 ? -1 : i); } catch (e) { out += 100; }
            }
            return out;
        }
    "#};

    #[test]
    fn metered_apply_wrappers_run_without_frames() {
        let mut context = interpreter();
        eval(&mut context, WRAPPERS);
        context.set_instruction_budget(1_000_000);
        context.replace_execution_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_secs(3600),
        ));
        eval(&mut context, "build(8)");
        assert!(context.vm.direct_forwarded_apply_calls > 10);
        assert!(context.vm.forwarded_initializer_calls > 5);
    }

    /// Runs `build(4)` and `forward(4)` with an instruction budget, with or without the direct
    /// call of the target of `apply`. Without it, the native `apply` calls the target.
    fn build_with_budget(budget: usize, direct: bool) -> (bool, Option<JsValue>, Option<usize>) {
        let mut context = interpreter();
        eval(&mut context, WRAPPERS);
        eval(&mut context, FORWARDERS);
        eval(&mut context, "build(2); forward(2)");
        context.vm.direct_forwarded_apply_disabled = !direct;
        context.set_instruction_budget(budget);
        let before = context.vm.direct_forwarded_apply_calls;
        let result = context.eval(Source::from_bytes("build(3) + forward(3)"));
        let used = context.vm.direct_forwarded_apply_calls - before;
        assert!(direct || used == 0);
        assert!(!direct || result.is_err() || used >= 15, "{used}");
        (
            result.is_ok(),
            result.ok(),
            context.instruction_budget_remaining(),
        )
    }

    const FORWARDERS: &str = indoc! {r#"
        function target(a, b) {
            "use strict";
            let t = 0;
            for (let i = 0; i < arguments.length; i++) t += arguments[i];
            if (a < 0) throw new Error("negative");
            return t + (this === undefined ? 1 : 2);
        }
        function forwardTarget() { return target.apply(this, arguments); }
        const forwardCaptured = (function () {
            let inner = target;
            return function () { return inner.apply(this, arguments); };
        })();
        function forward(n) {
            let out = 0;
            for (let i = 0; i < n; i++) {
                out += forwardTarget(i, 2, 3) + forwardTarget.call({}, i) + forwardCaptured(i, i);
                try { forwardTarget(-1); } catch (e) { out += 10; }
            }
            return out;
        }
    "#};

    #[test]
    fn a_direct_call_of_the_target_stops_where_the_native_apply_stops() {
        let (done, value, left) = build_with_budget(10_000_000, false);
        assert!(done);
        assert_eq!(build_with_budget(10_000_000, true), (done, value, left));
        let needed = 10_000_000 - left.expect("a budget is set");
        // Every budget near the end, and a sample of the others.
        let stride = if cfg!(feature = "gc-stress") {
            needed / 40 + 1
        } else {
            needed / 300 + 1
        };
        let dense_from = needed.saturating_sub(40).max(1);
        for budget in (1..dense_from)
            .step_by(stride)
            .chain(dense_from..=needed + 2)
        {
            assert_eq!(
                build_with_budget(budget, true),
                build_with_budget(budget, false),
                "budget {budget}"
            );
        }
    }

    #[test]
    fn forwarders_with_direct_calls_stop_at_the_canonical_instruction_under_metering() {
        // Each budget runs the call in a new context, which a collection on every allocation
        // makes slow, so that build runs a shorter call.
        let call = if cfg!(feature = "gc-stress") {
            "forward(1)"
        } else {
            "forward(2)"
        };
        super::super::metering_tests::assert_fused_matches_canonical(FORWARDERS, call);
    }

    /// Forwarders to many kinds of targets. `apply_forward_cases.expected` is what Node prints
    /// for `apply_forward_cases.js`.
    #[test]
    fn forwarders_match_node() {
        let source = include_str!("apply_forward_cases.js");
        let expected = include_str!("apply_forward_cases.expected").trim_end();
        let mut contexts = vec![("interpreter", interpreter())];
        let mut metered = interpreter();
        metered.set_instruction_budget(usize::MAX / 2);
        contexts.push(("metered", metered));
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        for (name, optimizing) in [("baseline", false), ("optimizing", true)] {
            let mut context = Context::builder().jit(true).build().unwrap();
            crate::jit::configure_for_tests(&mut context, optimizing);
            contexts.push((name, context));
        }
        for (mode, mut context) in contexts {
            let result = eval(&mut context, source)
                .to_string(&mut context)
                .unwrap()
                .to_std_string_escaped();
            for (line, (actual, expected)) in result.lines().zip(expected.lines()).enumerate() {
                assert_eq!(actual, expected, "{mode}, line {}", line + 1);
            }
            assert_eq!(result.lines().count(), expected.lines().count(), "{mode}");
            if matches!(mode, "interpreter" | "metered") {
                assert!(context.vm.direct_forwarded_apply_calls > 20, "{mode}");
            }
        }
    }

    /// Forwarders that call each other without end run out of frames and throw, without
    /// overflowing the native stack.
    #[test]
    fn endless_forwarding_throws_a_range_error() {
        let mut context = interpreter();
        let result = eval(
            &mut context,
            indoc! {r#"
                function step(n) { return forwardStep(n + 1); }
                function forwardStep() { return step.apply(this, arguments); }
                let caught;
                try { forwardStep(0); } catch (error) { caught = error.constructor.name; }
                caught
            "#},
        );
        assert_eq!(result, js_string!("RangeError").into());
        assert!(context.vm.direct_forwarded_apply_calls > 100);
    }

    #[test]
    fn apply_wrappers_stop_at_the_canonical_instruction_under_metering() {
        super::super::metering_tests::assert_fused_matches_canonical(WRAPPERS, "build(4)");
    }
}
