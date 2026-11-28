//! Compiler-marked producers that write into a call's incoming slots.

use std::ptr::NonNull;

use super::{Argument, GetNameGlobal, IndexOperand, Opcode, RegisterOperand, try_read_by_name};
use crate::{Context, JsValue, vm::CompletionRecord};

pub(super) const GLOBAL: Opcode = Opcode::Reserved20;
pub(super) const NAMED: Opcode = Opcode::Reserved21;
pub(super) const ZERO: Opcode = Opcode::Reserved22;

pub(super) const fn marker_for(opcode: Opcode) -> Option<Opcode> {
    match opcode {
        Opcode::GetNameGlobal => Some(GLOBAL),
        Opcode::GetPropertyByName => Some(NAMED),
        Opcode::StoreZero => Some(ZERO),
        _ => None,
    }
}

#[inline]
fn use_canonical(context: &Context) -> bool {
    context.requires_execution_checkpoints() || context.observes_interpreter_instructions()
}

#[inline]
fn append(context: &mut Context, pc: u32, width: usize, dst: RegisterOperand, value: JsValue) {
    const PUSH_WIDTH: u32 = 1 + size_of::<u32>() as u32;

    // The temporary is dead after its canonical push.
    context.vm.set_register(dst.into(), JsValue::undefined());
    context.vm.stack.push(value);
    context.vm.frame_mut().pc = pc + 1 + width as u32 + PUSH_WIDTH;
}

pub(super) unsafe fn global(
    context: &mut Context,
    pc: u32,
    operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    if use_canonical(context) || !context.binding_locator_stable() {
        return Opcode::dispatch_canonical(context, pc, completion);
    }
    // SAFETY: The current frame retains the image through operand decoding.
    let ((dst, _, ic), width) =
        <(RegisterOperand, IndexOperand, IndexOperand)>::decode(unsafe { operands.as_ref() }, 0);
    if let Some(value) = GetNameGlobal::read_cached_global(ic, context) {
        append(context, pc, width, dst, value);
        false
    } else {
        Opcode::dispatch_canonical(context, pc, completion)
    }
}

pub(super) unsafe fn named(
    context: &mut Context,
    pc: u32,
    operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    if use_canonical(context) {
        return Opcode::dispatch_canonical(context, pc, completion);
    }
    // SAFETY: The current frame retains the image through operand decoding.
    let ((dst, object, ic), width) =
        <(RegisterOperand, RegisterOperand, IndexOperand)>::decode(unsafe { operands.as_ref() }, 0);
    let source = context.vm.get_register(object.into());
    if let Some(value) = try_read_by_name::<false>(source, context, ic) {
        append(context, pc, width, dst, value);
        false
    } else {
        Opcode::dispatch_canonical(context, pc, completion)
    }
}

pub(super) unsafe fn zero(
    context: &mut Context,
    pc: u32,
    operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    if use_canonical(context) {
        return Opcode::dispatch_canonical(context, pc, completion);
    }
    // SAFETY: The current frame retains the image through operand decoding.
    let (dst, width) = RegisterOperand::decode(unsafe { operands.as_ref() }, 0);
    append(context, pc, width, dst, JsValue::new(0));
    false
}

#[cfg(test)]
mod tests {
    use indoc::indoc;

    use super::*;
    use crate::{
        Source, builtins::function::OrdinaryFunction, js_string, vm::opcode::InstructionIterator,
    };

    #[test]
    fn planned_arguments_keep_lookup_order_and_the_arguments_layout() {
        let mut context = Context::default();
        #[cfg(feature = "jit")]
        context.disable_jit();
        let script = indoc! {r#"
            globalThis.roundValue = 2;
            function collect(first, second, third) {
                arguments[1] += 10;
                return [first, second, third].join(",");
            }
            function caller(object) {
                return collect(object.value, roundValue, 0);
            }
            function inspect() {
                roundValue = 2;
                const data = { value: 1 };
                const getter = { get value() { roundValue = 3; return 4; } };
                const proxy = new Proxy({}, {
                    get() { roundValue = 5; return 6; },
                });
                return [caller(data), caller(data), caller(getter), caller(proxy)].join("|");
            }
            caller
        "#};
        let caller = context
            .eval(Source::from_bytes(script))
            .expect("compile caller")
            .as_object()
            .expect("caller function");
        let check = |context: &mut Context| {
            assert_eq!(
                context
                    .eval(Source::from_bytes("inspect()"))
                    .expect("inspect arguments"),
                js_string!("1,12,0|1,12,0|4,13,0|6,15,0").into(),
            );
        };
        check(&mut context);

        let caller = caller
            .downcast_ref::<OrdinaryFunction>()
            .expect("ordinary function");
        let bytes = &caller.codeblock().bytecode;
        for (canonical, marker) in [
            (Opcode::GetNameGlobal, GLOBAL),
            (Opcode::GetPropertyByName, NAMED),
            (Opcode::StoreZero, ZERO),
        ] {
            assert!(
                InstructionIterator::new(bytes).any(|(pc, opcode, _)| opcode == canonical
                    && Opcode::decode(bytes.interpreter_bytes()[pc]) == marker)
            );
        }
        drop(caller);

        #[cfg(feature = "jit")]
        {
            context.enable_jit();
            context.set_jit_thresholds(crate::jit::JitThresholds {
                function_entries: 1,
                loop_backedges: 1,
            });
            check(&mut context);
            context.disable_jit();
        }

        context.set_instruction_budget(10_000);
        check(&mut context);
    }

    #[test]
    fn planned_constructor_inputs_compose_with_nested_calls_and_spread() {
        let mut context = Context::default();
        #[cfg(feature = "jit")]
        context.disable_jit();
        let script = indoc! {r#"
            function Box(value, ...tail) {
                this.result = value + tail.join(",");
            }
            function make(first, object) {
                const mutate = () => { object.value = "after"; return "done"; };
                return new Box(first ? "other" : object.value, mutate(), ...[0]).result;
            }
            function fixed(first, object) {
                const mutate = () => { object.value = "after"; return "done"; };
                return new Box(first ? "other" : object.value, mutate(), 0).result;
            }
            [make(false, { value: "before" }), fixed(false, { value: "before" }),
                fixed(true, { value: "before" })].join("|")
        "#};
        assert_eq!(
            context
                .eval(Source::from_bytes(script))
                .expect("constructors evaluate"),
            js_string!("beforedone,0|beforedone,0|otherdone,0").into(),
        );
    }
}
