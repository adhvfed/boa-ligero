//! Interpreter handlers for calls that the compiler plans with their results.
//!
//! A planned call is marked in the execution image when the canonical bytecode
//! collects its result immediately. The callee's frame then holds the place of
//! the result, and returning skips the instructions that would collect it.

use std::{ops::ControlFlow, ptr::NonNull};

use super::{
    Argument, Call, IndexOperand, New, Opcode, REGISTER_INSTRUCTION_WIDTH, call::CallOutcome, read,
};
use crate::{
    Context,
    vm::{CompletionRecord, ResultPlace},
};

const CALL_TO_REGISTER: Opcode = Opcode::Reserved20;
const CALL_AND_DISCARD: Opcode = Opcode::Reserved21;
const CALL_TO_ACCUMULATOR: Opcode = Opcode::Reserved22;
const NEW_TO_REGISTER: Opcode = Opcode::Reserved23;
const NEW_AND_DISCARD: Opcode = Opcode::Reserved24;
const NEW_TO_ACCUMULATOR: Opcode = Opcode::Reserved25;

/// The instructions that collect a planned call's result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResultCollector {
    PopIntoRegister,
    Pop,
    PopToAccumulator,
}

/// The interpreter opcode for a `Call` or `New` and the collector that follows it.
pub(super) const fn marker(construct: bool, collector: ResultCollector) -> Opcode {
    match (construct, collector) {
        (false, ResultCollector::PopIntoRegister) => CALL_TO_REGISTER,
        (false, ResultCollector::Pop) => CALL_AND_DISCARD,
        (false, ResultCollector::PopToAccumulator) => CALL_TO_ACCUMULATOR,
        (true, ResultCollector::PopIntoRegister) => NEW_TO_REGISTER,
        (true, ResultCollector::Pop) => NEW_AND_DISCARD,
        (true, ResultCollector::PopToAccumulator) => NEW_TO_ACCUMULATOR,
    }
}

pub(super) const HANDLERS: [(Opcode, super::InterpreterHandler); 6] = [
    (CALL_TO_REGISTER, interpret::<false, 0>),
    (
        CALL_AND_DISCARD,
        interpret::<false, { ResultPlace::DISCARD.to_bits() }>,
    ),
    (
        CALL_TO_ACCUMULATOR,
        interpret::<false, { ResultPlace::ACCUMULATOR.to_bits() }>,
    ),
    (NEW_TO_REGISTER, interpret::<true, 0>),
    (
        NEW_AND_DISCARD,
        interpret::<true, { ResultPlace::DISCARD.to_bits() }>,
    ),
    (
        NEW_TO_ACCUMULATOR,
        interpret::<true, { ResultPlace::ACCUMULATOR.to_bits() }>,
    ),
];

/// Whether this interpreter opcode calls or constructs with prepared operands.
#[inline]
pub(super) const fn calls(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::Call
            | Opcode::New
            | CALL_TO_REGISTER
            | CALL_AND_DISCARD
            | CALL_TO_ACCUMULATOR
            | NEW_TO_REGISTER
            | NEW_AND_DISCARD
            | NEW_TO_ACCUMULATOR
    )
}

#[cold]
#[inline(never)]
fn dispatch_canonical_cold(
    context: &mut Context,
    pc: u32,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    Opcode::dispatch_canonical(context, pc, completion)
}

/// Interpret a planned call. A `PLACE` of zero stands for the register operand
/// of the following `PopIntoRegister` instruction.
unsafe fn interpret<const CONSTRUCT: bool, const PLACE: u32>(
    context: &mut Context,
    pc: u32,
    operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    if context.observes_interpreter_instructions() {
        return dispatch_canonical_cold(context, pc, completion);
    }
    // SAFETY: The interpreter owns the operand stream through decoding.
    let operands = unsafe { operands.as_ref() };
    let (argument_count, width) = IndexOperand::decode(operands, 0);
    let result = if PLACE == 0 {
        ResultPlace::register(read::<u32>(operands, width + 1).0)
    } else {
        ResultPlace::from_bits(PLACE)
    };

    // The caller stays at the end of its call for exceptions and stack traces.
    // Delivering the result advances it.
    context.vm.frame_mut().pc = pc + REGISTER_INSTRUCTION_WIDTH;
    if !CONSTRUCT {
        let arg_count = usize::from(argument_count);
        let func = std::ptr::from_ref(context.vm.stack.calling_convention_get_function(arg_count));
        // SAFETY: The stack slot is live here; the borrow copies its object pointer.
        let Some(object) = (unsafe { (*func).as_object_borrowed() }) else {
            return Call::interpret_not_callable_cold(context, completion);
        };
        if !crate::builtins::function::OrdinaryFunction::is_function_object(&object) {
            return Call::interpret_other_planned(arg_count, result, context, completion);
        }
        if Call::try_direct_ordinary(&object, arg_count, result, context) {
            return false;
        }
    }
    interpret_slow::<CONSTRUCT>(argument_count, result, context, completion)
}

#[inline(never)]
fn interpret_slow<const CONSTRUCT: bool>(
    argument_count: IndexOperand,
    result: ResultPlace,
    context: &mut Context,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    let completed = if CONSTRUCT {
        New::try_construct(argument_count, context).map(|complete| {
            if complete {
                CallOutcome::OnStack
            } else {
                CallOutcome::Entered
            }
        })
    } else {
        Call::try_call::<true, false>(argument_count, context)
    };
    let control = match completed {
        Ok(CallOutcome::Returned(value)) => {
            context.deliver_call_result(result, value);
            ControlFlow::Continue(())
        }
        Ok(CallOutcome::OnStack) => {
            let value = context.vm.stack.pop();
            context.deliver_call_result(result, value);
            ControlFlow::Continue(())
        }
        Ok(CallOutcome::Entered) if CONSTRUCT => {
            context.vm.frame_mut().result_place = result;
            ControlFlow::Continue(())
        }
        Ok(CallOutcome::Entered) => Call::enter_callee(result, context),
        Err(error) => context.handle_error(error),
    };
    if let ControlFlow::Break(record) = control {
        *completion = Some(record);
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use indoc::indoc;

    use crate::{Context, JsValue, Source, js_string, vm::ResultPlace};

    #[test]
    fn fused_result_stops_at_the_original_budget_and_defers_to_the_clock_read() {
        let mut context = Context::default();
        let pc = context.vm.frame().pc;
        let value = JsValue::new(25);

        context.set_instruction_budget(1);
        context.deliver_call_result(ResultPlace::ACCUMULATOR, value.clone());
        assert_eq!(context.vm.frame().pc, pc);
        assert_eq!(context.instruction_budget_remaining(), Some(1));
        assert_eq!(context.vm.stack.pop(), value);

        // The clock read is due: the next dispatch reads it before the
        // collecting instructions run.
        context.set_instruction_budget(2);
        context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(1)));
        context.execution_deadline_check_countdown = 0;
        context.deliver_call_result(ResultPlace::ACCUMULATOR, value.clone());
        assert_eq!(context.vm.frame().pc, pc);
        assert_eq!(context.instruction_budget_remaining(), Some(2));
        assert_eq!(context.execution_deadline_check_countdown, 0);
        assert_eq!(context.vm.stack.pop(), value);

        // The collecting instructions end after the point where the read is
        // due, so that the next dispatch reads the clock.
        context.execution_deadline_check_countdown = 1;
        context.deliver_call_result(ResultPlace::ACCUMULATOR, value.clone());
        assert_eq!(
            context.vm.frame().pc,
            pc + ResultPlace::ACCUMULATOR.collector_width()
        );
        assert_eq!(context.instruction_budget_remaining(), Some(0));
        assert_eq!(context.execution_deadline_check_countdown, 0);
        assert_eq!(context.vm.get_return_value(), value);
    }

    #[test]
    fn planned_calls_preserve_operand_order_and_continuations() {
        let source = indoc! {r#"
            const events = [];
            const receiver = {
                method(value, suffix) {
                    if (this !== receiver) throw "receiver";
                    return value + suffix;
                }
            };
            function argument() {
                events.push("argument");
                return 10;
            }
            function raises() { throw "argument throw"; }
            function intoRegister(object, next) {
                const value = object.method(next(), 0);
                return value + 1;
            }
            function intoAccumulator(object, next) {
                return object.method(next(), null);
            }
            function discard(object, next) {
                object.method(next(), "discard");
                return "finished";
            }
            for (let i = 0; i < 10; i++) intoRegister(receiver, argument);
            events.length = 0;

            Object.defineProperty(receiver, "method", {
                get() {
                    events.push("getter");
                    return function (value, suffix) {
                        if (this !== receiver) throw "receiver";
                        events.push(String(suffix));
                        return value + 1;
                    };
                }
            });
            function Construct(value) { this.value = value; return 1; }
            const virtual = new Proxy(Construct, {
                construct(_, values) { return { value: values[0] * 2 }; }
            });
            function construct(target, next) { return new target(next()); }

            const results = [
                intoRegister(receiver, argument),
                intoAccumulator(receiver, argument),
                discard(receiver, argument),
                construct(Construct, argument).value,
                construct(virtual, argument).value,
            ];
            try { intoRegister(receiver, raises); } catch (error) { results.push(error); }

            const throwing = { method() { throw "callee throw"; } };
            try { intoRegister(throwing, argument); } catch (error) { results.push(error); }
            results.join(",") + "|" + events.join(",");
        "#};
        let expected = JsValue::from(js_string!(
            "12,11,finished,10,20,argument throw,callee throw|getter,argument,0,getter,argument,null,getter,argument,discard,argument,argument,getter,argument"
        ));

        for metered in [false, true] {
            let mut context = Context::default();
            #[cfg(feature = "jit")]
            context.disable_jit();
            if metered {
                context.set_instruction_budget(100_000);
            }
            let result = context
                .eval(Source::from_bytes(source))
                .expect("evaluate calls through each continuation");
            assert_eq!(result, expected);
        }
    }
}
