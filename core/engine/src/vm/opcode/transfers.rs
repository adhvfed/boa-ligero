//! Interpreter handlers for compiler-proven final uses of temporaries.

use std::ptr::NonNull;

use super::{Argument, Opcode, REGISTER_INSTRUCTION_WIDTH, RegisterOperand};
use crate::{Context, JsValue, vm::CompletionRecord};

pub(super) const TAKE_TO_STACK: Opcode = Opcode::Reserved15;
pub(super) const TAKE_TO_ACCUMULATOR: Opcode = Opcode::Reserved16;
pub(super) const POP_TO_ACCUMULATOR: Opcode = Opcode::Reserved17;
pub(super) const CHECKED_RETURN: Opcode = Opcode::Reserved19;
/// `SetAccumulator` that `CheckReturn` and `Return` follow.
pub(super) const RETURN_COPY: Opcode = Opcode::Reserved37;
/// A transfer to the accumulator that `CheckReturn` and `Return` follow.
pub(super) const RETURN_TAKE: Opcode = Opcode::Reserved38;

#[inline]
fn use_canonical(context: &Context) -> bool {
    context.observes_interpreter_instructions()
}

/// Charge the canonical instructions that a fused handler runs after the one
/// the interpreter loop already charged. Returns `false` when they do not fit
/// before the instruction limit or the next deadline check. The caller then
/// runs the canonical instruction, so a limit stops at the same point as with
/// one dispatch per instruction.
#[inline]
fn charge_extra(context: &mut Context, count: u8) -> bool {
    !context.requires_execution_checkpoints() || context.try_charge_fused_instructions(count)
}

pub(super) unsafe fn take_register<const PUSH: bool>(
    context: &mut Context,
    pc: u32,
    operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    if use_canonical(context) {
        return Opcode::dispatch_canonical(context, pc, completion);
    }
    // SAFETY: The interpreter owns the operand stream through decoding.
    let (src, width) = RegisterOperand::decode(unsafe { operands.as_ref() }, 0);
    context.vm.frame_mut().pc = pc + 1 + width as u32;
    let value = context.vm.take_register(src.into());
    if PUSH {
        context.vm.stack.push(value);
    } else {
        context.vm.set_return_value(value);
    }
    false
}

pub(super) unsafe fn pop_to_accumulator(
    context: &mut Context,
    pc: u32,
    _operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    if use_canonical(context) || !charge_extra(context, 1) {
        return Opcode::dispatch_canonical(context, pc, completion);
    }
    context.vm.frame_mut().pc = pc + 2 * REGISTER_INSTRUCTION_WIDTH;
    let value = context.vm.stack.pop();
    context.vm.set_return_value(value);
    false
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

#[cold]
#[inline(never)]
fn checked_return_construct_cold(
    context: &mut Context,
    pc: u32,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    if !context.vm.return_value.is_object() {
        let index = context.vm.frame().this_index();
        let receiver = &mut context.vm.stack.stack[index];
        if !receiver.is_object() {
            return Opcode::dispatch_canonical(context, pc, completion);
        }
        // The receiver's slot retires with the frame. Move it to the result.
        context.vm.return_value = std::mem::take(receiver);
    }
    if !charge_extra(context, 1) {
        return Opcode::dispatch_canonical(context, pc, completion);
    }
    let result = context.vm.take_return_value();
    context.return_from_interpreter(result, pc + 2, completion)
}

/// Return the value of a register from a function that is not a constructor.
/// The instructions that follow it are `CheckReturn` and `Return`, which have
/// no operands, so the handler runs all three. Because the frame's register
/// file is discarded immediately upon return, both `RETURN_COPY` and
/// `RETURN_TAKE` move the value out of the register without cloning it.
pub(super) unsafe fn return_register<const TAKE: bool>(
    context: &mut Context,
    pc: u32,
    operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    #[cfg(test)]
    if context.vm.fused_register_returns_disabled {
        return dispatch_canonical_cold(context, pc, completion);
    }
    if use_canonical(context) || context.vm.frame().construct() || !charge_extra(context, 2) {
        return dispatch_canonical_cold(context, pc, completion);
    }
    // SAFETY: The interpreter owns the operand stream through decoding.
    let (src, width) = RegisterOperand::decode(unsafe { operands.as_ref() }, 0);
    #[cfg(test)]
    {
        context.vm.fused_register_returns += 1;
    }
    let _ = TAKE;
    let value = context.vm.take_register(src.into());
    context.vm.return_value.overwrite(JsValue::undefined());
    context.return_from_interpreter(value, pc + 1 + width as u32 + 2, completion)
}

pub(super) unsafe fn checked_return(
    context: &mut Context,
    pc: u32,
    _operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    if use_canonical(context) {
        return dispatch_canonical_cold(context, pc, completion);
    }
    if context.vm.frame().construct() {
        return checked_return_construct_cold(context, pc, completion);
    }
    if !charge_extra(context, 1) {
        return dispatch_canonical_cold(context, pc, completion);
    }
    let result = context.vm.take_return_value();
    context.return_from_interpreter(result, pc + 2, completion)
}

#[cfg(test)]
mod tests {
    use indoc::indoc;

    use super::{super::call_operands::START_WITH_TRANSFER, *};
    use crate::{
        JsValue, Source, builtins::function::OrdinaryFunction, js_string,
        vm::opcode::InstructionIterator,
    };

    fn interpreter() -> Context {
        let mut context = Context::default();
        #[cfg(feature = "jit")]
        context.disable_jit();
        context
    }

    fn eval(context: &mut Context, source: &str) -> JsValue {
        context
            .eval(Source::from_bytes(source))
            .expect("test script evaluates")
    }

    #[test]
    fn transfers_keep_live_locals_and_argument_order() {
        let mut context = interpreter();
        eval(
            &mut context,
            indoc! {r#"
                function collect(before, after, stillLive, temporary) {
                    return [before.value, after.value, stillLive.value, temporary.value].join(",");
                }
                function pass() {
                    let current = { value: 1 };
                    return collect(
                        current,
                        (current = { value: 2 }),
                        current,
                        { value: 3 },
                    );
                }
            "#},
        );
        let result = JsValue::from(js_string!("1,2,2,3"));
        assert_eq!(eval(&mut context, "pass()"), result);

        let function = eval(&mut context, "pass").as_object().expect("function");
        let function = function
            .downcast_ref::<OrdinaryFunction>()
            .expect("ordinary");
        let bytes = &function.codeblock().bytecode;
        let mut take = 0;
        let mut pops = 0;
        for (pc, canonical, _) in InstructionIterator::new(bytes) {
            let active = Opcode::decode(bytes.interpreter_bytes()[pc]);
            if active == TAKE_TO_STACK || active == START_WITH_TRANSFER {
                assert_eq!(canonical, Opcode::PushFromRegister);
                take += 1;
            }
            if active == POP_TO_ACCUMULATOR {
                assert_eq!(canonical, Opcode::PopIntoRegister);
                pops += 1;
            }
        }
        assert!(take >= 2);
        assert_eq!(pops, 1);
        drop(function);

        context.set_instruction_budget(2_000);
        assert_eq!(eval(&mut context, "pass()"), result);
    }

    #[test]
    fn transfers_preserve_spread_optional_calls_and_finally() {
        let mut context = interpreter();
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
                    const effects = [];
                    const target = {
                        collect(a, b) {
                            effects.push(this === target, a.value, b.value);
                            return { value: a.value + b.value };
                        },
                    };
                    function forward(object) {
                        try {
                            return object?.collect(...[
                                { get value() { effects.push("getter"); return 4; } },
                                { value: 5 },
                            ]);
                        } finally {
                            effects.push("finally");
                        }
                    }
                    [forward(target).value, forward(null), effects.join(",")].join("|")
                "#},
            ),
            JsValue::from(js_string!("9||getter,true,4,5,getter,finally,finally")),
        );
    }

    #[test]
    fn checked_return_preserves_constructor_results_and_derived_errors() {
        let mut context = interpreter();
        eval(
            &mut context,
            indoc! {r#"
                function Base(result) {
                    this.original = true;
                    try { return result; } finally { this.finished = true; }
                }
                class Derived extends Base {
                    constructor(mode) {
                        if (mode === 0) return;
                        if (mode === 1) return 1;
                        if (mode === 2) return { independent: true };
                        super();
                    }
                }
                function inspect() {
                    const primitive = new Base(3);
                    const explicit = new Base({ explicit: true });
                    const caught = [0, 1].map(mode => {
                        try { new Derived(mode); } catch (error) { return error.name; }
                    });
                    return [primitive.original, primitive.finished, explicit.explicit,
                        explicit.finished, new Derived(2).independent,
                        new Derived(3).finished, ...caught].join(",");
                }
            "#},
        );
        let expected = js_string!("true,true,true,,true,true,ReferenceError,TypeError").into();
        assert_eq!(eval(&mut context, "inspect()"), expected);
        let base = eval(&mut context, "Base").as_object().expect("constructor");
        let base = base.downcast_ref::<OrdinaryFunction>().expect("ordinary");
        let bytes = &base.codeblock().bytecode;
        assert!(InstructionIterator::new(bytes).any(|(pc, opcode, _)| {
            opcode == Opcode::CheckReturn
                && Opcode::decode(bytes.interpreter_bytes()[pc]) == CHECKED_RETURN
        }));
        drop(base);
        context.set_instruction_budget(10_000);
        assert_eq!(eval(&mut context, "inspect()"), expected);
    }

    const RETURNS: &str = indoc! {r#"
        function copy(a) { var t = [a]; return a; }
        function take(a) { var t = [a, a]; return a + t.length; }
        function Built(a) { this.a = a; return a; }
        function BuiltObject(a) { this.a = a; return { b: a }; }
        function drive(n) {
            var s = 0;
            for (var i = 0; i < n; i++) {
                s += copy(i) + take(i) + new Built(i).a + new BuiltObject(i).b;
            }
            return s;
        }
    "#};

    #[test]
    fn returning_a_register_runs_as_one_instruction() {
        let mut context = interpreter();
        eval(&mut context, RETURNS);
        let marker_count = |context: &mut Context, name: &str, marker: Opcode| {
            let function = eval(context, name).as_object().expect("function");
            let function = function
                .downcast_ref::<OrdinaryFunction>()
                .expect("ordinary");
            let bytes = &function.codeblock().bytecode;
            InstructionIterator::new(bytes)
                .filter(|(pc, ..)| Opcode::decode(bytes.interpreter_bytes()[*pc]) == marker)
                .count()
        };
        assert_eq!(marker_count(&mut context, "copy", RETURN_COPY), 1);
        assert_eq!(marker_count(&mut context, "take", RETURN_TAKE), 1);
        let expected = JsValue::new(eval(&mut context, "drive(5)").as_i32().unwrap());
        assert_eq!(expected, JsValue::new(50));
        context.set_instruction_budget(1_000_000);
        let before = context.vm.fused_register_returns;
        assert_eq!(eval(&mut context, "drive(5)"), expected);
        assert!(context.vm.fused_register_returns - before >= 10);
    }

    /// Runs `drive(3)` with an instruction budget, with or without the fused return.
    fn drive_with_budget(budget: usize, fused: bool) -> (bool, Option<JsValue>, Option<usize>) {
        let mut context = interpreter();
        eval(&mut context, RETURNS);
        context.vm.fused_register_returns_disabled = !fused;
        context.set_instruction_budget(budget);
        let result = context.eval(Source::from_bytes("drive(3)"));
        let used = context.vm.fused_register_returns;
        assert!(!fused || result.is_err() || budget < 1_000 || used >= 6);
        (
            result.is_ok(),
            result.ok(),
            context.instruction_budget_remaining(),
        )
    }

    #[test]
    fn returning_a_register_stops_at_the_instruction_that_three_dispatches_stop_at() {
        let (done, _, left) = drive_with_budget(1_000_000, false);
        assert!(done);
        let needed = 1_000_000 - left.expect("a budget is set");
        assert_eq!(drive_with_budget(1_000_000, true).2, left);
        for budget in 1..=needed + 2 {
            assert_eq!(
                drive_with_budget(budget, true),
                drive_with_budget(budget, false),
                "budget {budget}"
            );
        }
    }

    #[test]
    fn transfers_stop_at_the_canonical_instruction_under_metering() {
        super::super::metering_tests::assert_fused_matches_canonical(
            indoc! {r#"
                function inner(a, b) { return { v: a + b }; }
                function pass(a) {
                    const mine = { v: a };
                    return inner(mine.v, { v: 2 }.v);
                }
                function Base(result) {
                    this.original = true;
                    return result;
                }
                class Derived extends Base {
                    constructor(mode) {
                        if (mode === 0) return;
                        super(mode);
                    }
                }
                function build(n) {
                    let out = 0;
                    for (let i = 0; i < n; i++) {
                        out += pass(i).v + new Base(i).original + new Base({ x: 1 }).x;
                        try { new Derived(0); } catch (e) { out += 1; }
                        out += new Derived(2).original;
                    }
                    return out;
                }
            "#},
            "build(6)",
        );
    }
}
