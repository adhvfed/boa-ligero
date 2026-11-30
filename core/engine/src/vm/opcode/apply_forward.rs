//! Compile a guarded interpreter entry for wrappers that forward `arguments`.

use std::ptr::NonNull;

use arrayvec::ArrayVec;

use super::{Instruction, InstructionIterator, Opcode, short_methods::Local};
use crate::{
    Context, JsObject, JsValue,
    builtins::function::{BuiltInFunctionObject, ThisMode},
    js_string,
    object::{ErasedObject, shape::slot::SlotAttributes},
    property::PropertyKey,
    vm::{CodeBlock, CompletionRecord, Constant, InlineCache},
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

#[derive(Clone, Debug)]
pub(super) struct ApplyForward {
    operands: Operands,
    pub(super) call_pc: u32,
    /// The canonical instructions the entry runs in place of the ones before
    /// the call, and the call itself.
    entry_instructions: u8,
}

impl ApplyForward {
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
                Instruction::Call { argument_count } if usize::from(argument_count) == 2 => {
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
                    match instructions.next()?.2 {
                        Instruction::Pop => {}
                        Instruction::PopIntoRegister { dst } => {
                            let Instruction::SetAccumulator { src } = instructions.next()?.2 else {
                                return None;
                            };
                            if usize::from(dst) != usize::from(src) {
                                return None;
                            }
                        }
                        _ => return None,
                    }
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
                    return Some(Self {
                        operands,
                        call_pc: pc as u32,
                        // The first instruction is the entry, already charged
                        // by the interpreter loop. The call is dispatched next.
                        entry_instructions: u8::try_from(index).ok()?,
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
                let target = read_named_data(&object, &code.ic[*target])?;
                let target_object = target.as_object_borrowed()?;
                let method = read_named_data(&target_object, &code.ic[*apply])?;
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
                    if !context.binding_locator_stable() {
                        return None;
                    }
                    Local::Owned(read_named_data(frame.realm.global_object(), &code.ic[ic])?)
                }
                Value::Property(source, ic) => {
                    let object = values[source].value(&undefined).as_object_borrowed()?;
                    Local::Owned(read_named_data(&object, &code.ic[ic])?)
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

fn read_named_data(object: &JsObject, cache: &InlineCache) -> Option<JsValue> {
    if !object.uses_ordinary_property_reads() {
        return None;
    }
    let object = object.try_borrow().ok()?;
    cache
        .read_data(&object)
        .or_else(|| read_uncached_data(&object, cache))
}

/// Resolve ordinary data properties even when many receivers share the site.
#[cold]
fn read_uncached_data(object: &ErasedObject, cache: &InlineCache) -> Option<JsValue> {
    let key = PropertyKey::from(cache.name.clone());
    if matches!(key, PropertyKey::Index(_)) {
        return None;
    }

    let mut current: Option<JsObject> = None;
    let mut depth = 0;
    loop {
        let borrowed = match &current {
            Some(holder) => {
                if !holder.uses_ordinary_property_reads() {
                    return None;
                }
                Some(holder.try_borrow().ok()?)
            }
            None => None,
        };
        let holder = borrowed.as_deref().unwrap_or(object);
        if let Some(mut slot) = holder.shape().lookup(&key) {
            if slot.attributes.is_accessor_descriptor() {
                return None;
            }
            let value = holder.properties().storage[slot.index as usize].clone();
            if depth <= 1 {
                slot.attributes |= SlotAttributes::FOUND;
                if depth == 1 {
                    slot.attributes |= SlotAttributes::PROTOTYPE;
                }
                cache.set(object.shape(), slot);
            }
            return Some(value);
        }
        let parent = holder.shape().prototype()?;
        drop(borrowed);
        current = Some(parent);
        depth += 1;
    }
}

impl CodeBlock {
    pub(crate) fn initialize_apply_forwarding(&mut self) {
        if let Some(plan) = ApplyForward::compile(self) {
            self.bytecode.install_apply_forwarding(plan);
        }
    }
}

fn stage_arguments(context: &mut Context) -> Option<u32> {
    if context.observes_interpreter_instructions() || context.check_runtime_limits().is_err() {
        return None;
    }

    let plan = context
        .vm
        .frame()
        .code_block()
        .bytecode
        .apply_forwarding()?;
    let operands = plan.operands(context)?;
    let call_pc = plan.call_pc;
    let entry_instructions = plan.entry_instructions;
    // The operands are computed without side effects, so a miss here leaves the
    // canonical instructions to run one at a time.
    if !context.try_charge_callee_instructions(entry_instructions) {
        return None;
    }
    context.vm.stack.stack.extend(operands);
    context.vm.stack.push(JsValue::undefined());
    context.vm.forward_apply_arguments = true;
    Some(call_pc)
}

pub(super) unsafe fn enter(
    context: &mut Context,
    pc: u32,
    _operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    if let Some(call_pc) = stage_arguments(context) {
        let completed = Opcode::dispatch_canonical(context, call_pc, completion);
        context.vm.forward_apply_arguments = false;
        return completed;
    }
    Opcode::dispatch_canonical(context, pc, completion)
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
        // The unmetered entry cannot charge instructions.
        if (*context).requires_execution_checkpoints() {
            return 0;
        }
        let Some(call_pc) = stage_arguments(&mut *context) else {
            return 0;
        };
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
        let hits = context.vm.forwarded_apply_calls;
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
        assert_eq!(context.vm.forwarded_apply_calls, hits);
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
        assert!(context.vm.forwarded_apply_calls > 10);
        assert!(context.vm.forwarded_initializer_calls > 5);
    }

    #[cfg(feature = "jit")]
    #[test]
    fn apply_wrappers_stop_at_the_canonical_instruction_under_metering() {
        super::super::metering_tests::assert_fused_matches_canonical(WRAPPERS, "build(4)");
    }
}
