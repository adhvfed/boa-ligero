//! Interpreter loop for the operands of calls.
//!
//! The compiler appends call operands to the value stack, where they become
//! the callee's incoming slots. This loop evaluates consecutive operands in
//! one dispatch. The compiler also marks an instruction whose result only
//! passes through a temporary to the stack, and the loop then appends that
//! result directly.

use std::{ops::ControlFlow, ptr::NonNull};

use super::{
    GetName, GetNameGlobal, Opcode, REGISTER_INSTRUCTION_WIDTH, This, transfers::TAKE_TO_STACK,
};
use crate::{
    Context, JsValue,
    vm::{CallFrame, CodeBlock, CompletionRecord},
};

const PUSH_GLOBAL: Opcode = Opcode::Reserved26;
const PUSH_NAMED: Opcode = Opcode::Reserved27;
const PUSH_RECEIVER: Opcode = Opcode::Reserved28;
const PUSH_ZERO: Opcode = Opcode::Reserved29;
const PUSH_NULL: Opcode = Opcode::Reserved30;
const PUSH_LITERAL: Opcode = Opcode::Reserved31;
/// A read of a variable by its binding, such as a function that a closure
/// captured or a `let` of the script.
const PUSH_BINDING: Opcode = Opcode::Reserved53;

/// A property read that a transfer of its object and a transfer of its result
/// follow. The other opcodes also cover the instruction that puts a local, the
/// receiver, a binding, a global, or a named property in the object's register.
pub(super) const PUSH_METHOD: Opcode = Opcode::Reserved34;
const PUSH_LOCAL_METHOD: Opcode = Opcode::Reserved35;
const PUSH_RECEIVER_METHOD: Opcode = Opcode::Reserved36;
const PUSH_BINDING_METHOD: Opcode = Opcode::Reserved39;
const PUSH_GLOBAL_METHOD: Opcode = Opcode::Reserved40;
const PUSH_NAMED_METHOD: Opcode = Opcode::Reserved41;

/// A copy or a transfer that another operand or the call follows. A lone one
/// keeps its own handler.
const START_WITH_COPY: Opcode = Opcode::Reserved32;
pub(super) const START_WITH_TRANSFER: Opcode = Opcode::Reserved33;

/// The width of an instruction with two operands of four bytes.
const MOVE_WIDTH: u32 = 1 + 2 * size_of::<u32>() as u32;

/// The width of a cached property read or global read.
const READ_WIDTH: u32 = 1 + 3 * size_of::<u32>() as u32;

/// The number of operands that one dispatch can append.
const OPERAND_LIMIT: usize = 16;

/// The opcodes that start a run of operands.
pub(super) const OPCODES: [Opcode; 15] = [
    START_WITH_COPY,
    START_WITH_TRANSFER,
    PUSH_GLOBAL,
    PUSH_NAMED,
    PUSH_RECEIVER,
    PUSH_ZERO,
    PUSH_NULL,
    PUSH_LITERAL,
    PUSH_BINDING,
    PUSH_METHOD,
    PUSH_LOCAL_METHOD,
    PUSH_RECEIVER_METHOD,
    PUSH_BINDING_METHOD,
    PUSH_GLOBAL_METHOD,
    PUSH_NAMED_METHOD,
];

/// The interpreter opcode for an instruction that writes a temporary
/// immediately before it moves to the stack.
pub(super) const fn marker(producer: Opcode) -> Option<Opcode> {
    match producer {
        Opcode::GetNameGlobal => Some(PUSH_GLOBAL),
        Opcode::GetName => Some(PUSH_BINDING),
        Opcode::GetPropertyByName => Some(PUSH_NAMED),
        Opcode::This => Some(PUSH_RECEIVER),
        Opcode::StoreZero => Some(PUSH_ZERO),
        Opcode::StoreNull => Some(PUSH_NULL),
        Opcode::StoreLiteral => Some(PUSH_LITERAL),
        _ => None,
    }
}

/// The interpreter opcode for an instruction that stores a method's object
/// immediately before the method read.
pub(super) const fn method_marker(opcode: Opcode) -> Option<Opcode> {
    match opcode {
        Opcode::Move => Some(PUSH_LOCAL_METHOD),
        Opcode::This => Some(PUSH_RECEIVER_METHOD),
        Opcode::GetName => Some(PUSH_BINDING_METHOD),
        Opcode::GetNameGlobal => Some(PUSH_GLOBAL_METHOD),
        Opcode::GetPropertyByName => Some(PUSH_NAMED_METHOD),
        _ => None,
    }
}

/// Whether this interpreter opcode reads a method and its receiver directly
/// onto the operand stack.
pub(super) const fn is_method_read(opcode: Opcode) -> bool {
    matches!(
        opcode,
        PUSH_METHOD
            | PUSH_LOCAL_METHOD
            | PUSH_RECEIVER_METHOD
            | PUSH_BINDING_METHOD
            | PUSH_GLOBAL_METHOD
            | PUSH_NAMED_METHOD
    )
}

/// Find the opcode that starts a run with this operand, which another operand
/// or the call follows.
pub(super) const fn run_start(operand: Opcode) -> Option<Opcode> {
    match operand {
        Opcode::PushFromRegister => Some(START_WITH_COPY),
        TAKE_TO_STACK => Some(START_WITH_TRANSFER),
        _ => None,
    }
}

// The reads stay out of line, so a run of other operands does not need the
// registers that their guards use.

#[inline(never)]
fn read_global(frame: &CallFrame, ic_index: u32) -> Option<JsValue> {
    if !frame.binding_locators_stable()
        || frame
            .realm
            .is_global_lex_shadowed(&frame.code_block().ic[ic_index as usize].name)
    {
        return None;
    }
    GetNameGlobal::read_cached_global(frame, ic_index.into())
}

#[inline(never)]
fn read_binding(context: &Context, index: u32) -> Option<JsValue> {
    let value = GetName::try_read(index.into(), context);
    #[cfg(test)]
    if value.is_some() {
        let reads = &context.vm.binding_operand_reads;
        reads.set(reads.get() + 1);
    }
    value
}

#[inline(never)]
fn read_named(source: &JsValue, code: &CodeBlock, ic_index: u32) -> Option<JsValue> {
    let object = source.as_object_borrowed()?;
    if !object.uses_ordinary_named_reads() {
        return None;
    }
    #[cfg(not(feature = "trace"))]
    {
        // SAFETY: `source` strongly holds the object for the duration of this call,
        // and `read_data_deep_unguarded` runs no user code, native code, or GC
        // allocation while its unguarded references are live.
        unsafe {
            let erased = object.try_borrow_unguarded()?;
            code.ic[ic_index as usize].read_data_deep_unguarded(erased)
        }
    }
    #[cfg(feature = "trace")]
    code.ic[ic_index as usize].read_data_deep(&object.borrow())
}

/// Continue at `pc` after a run of operands.
#[cold]
#[inline(never)]
fn dispatch_canonical(
    context: &mut Context,
    pc: u32,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    Opcode::dispatch_canonical(context, pc, completion)
}

/// Reads the clock when it is due after a fused run of operands, before the
/// instruction at `pc`, which can take long. Returns the result of the handler
/// when the deadline has passed.
#[inline]
fn read_clock_before_slow_step(
    context: &mut Context,
    pc: u32,
    completion: &mut Option<CompletionRecord>,
) -> Option<bool> {
    let error = context.read_clock_if_due().err()?;
    context.vm.frame_mut().pc = pc;
    if let ControlFlow::Break(record) = context.handle_error(error.into()) {
        *completion = Some(record);
        return Some(true);
    }
    Some(false)
}

enum LoopExit {
    Canonical,
    YieldToVm,
    Done(Opcode),
}

/// Evaluate a run of call operands, and the call if it follows them.
///
/// # Safety
/// `pc` must be the offset of one of [`OPCODES`] in the execution image of the
/// current frame.
pub(super) unsafe fn evaluate(
    context: &mut Context,
    pc: u32,
    _operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    if context.observes_interpreter_instructions() {
        return dispatch_canonical(context, pc, completion);
    }
    if !context.requires_execution_checkpoints() {
        // SAFETY: forwarded from `evaluate`'s contract.
        unsafe { evaluate_inner::<FREE>(context, pc, completion) }
    } else if context.prepaid_instructions >= PREPAID_RUN_MINIMUM {
        // SAFETY: forwarded from `evaluate`'s contract.
        unsafe { evaluate_inner::<PREPAID>(context, pc, completion) }
    } else {
        // SAFETY: forwarded from `evaluate`'s contract.
        unsafe { evaluate_inner::<CHECKED>(context, pc, completion) }
    }
}

/// A run without an instruction budget or a deadline.
const FREE: u8 = 0;

/// A metered run that the prepaid instructions pay for. See [`evaluate_inner`].
const PREPAID: u8 = 1;

/// A metered run that charges the budget and the deadline countdown.
const CHECKED: u8 = 2;

/// The canonical instructions that each step of a run replaces, by its opcode.
/// An opcode that is not a step costs nothing.
const STEP_COSTS: [u8; 256] = {
    let mut costs = [0; 256];
    costs[Opcode::PushFromRegister as usize] = 1;
    costs[START_WITH_COPY as usize] = 1;
    costs[TAKE_TO_STACK as usize] = 1;
    costs[START_WITH_TRANSFER as usize] = 1;
    costs[PUSH_ZERO as usize] = 2;
    costs[PUSH_NULL as usize] = 2;
    costs[PUSH_RECEIVER as usize] = 2;
    costs[PUSH_LITERAL as usize] = 2;
    costs[PUSH_NAMED as usize] = 2;
    costs[PUSH_GLOBAL as usize] = 2;
    costs[PUSH_BINDING as usize] = 2;
    costs[PUSH_METHOD as usize] = 3;
    costs[PUSH_LOCAL_METHOD as usize] = 4;
    costs[PUSH_RECEIVER_METHOD as usize] = 4;
    costs[PUSH_BINDING_METHOD as usize] = 4;
    costs[PUSH_GLOBAL_METHOD as usize] = 4;
    costs[PUSH_NAMED_METHOD as usize] = 4;
    costs
};

/// The fewest prepaid instructions with which a run spends only those. With
/// fewer, a run could end too early to append more than one operand.
const PREPAID_RUN_MINIMUM: u32 = 8;

/// Inner operand-run evaluator specialized for unmetered and metered execution.
///
/// When metered, every fused step checks and charges the exact number of
/// canonical instructions it replaces, stopping before any instruction-budget
/// or execution-deadline checkpoint.
///
/// A `PREPAID` run spends fewer instructions than are prepaid. Those end before
/// the budget does and before the next clock read, so the run only subtracts
/// its instructions from them, and the clock read is not due after the run.
/// The run appends so few values that its instructions fit in all but one of
/// the prepaid instructions. A step that falls back to its canonical
/// instruction has not charged its own, so at least that many stay prepaid.
///
/// # Safety
/// Same as [`evaluate`].
unsafe fn evaluate_inner<const MODE: u8>(
    context: &mut Context,
    pc: u32,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    let metered = MODE != FREE;
    // The VM loop already charged 1 instruction for the opcode at `pc`.
    let extra_allowance = match MODE {
        FREE => u8::MAX,
        PREPAID => u8::try_from(context.prepaid_instructions - 1).unwrap_or(u8::MAX),
        _ => context.fused_instruction_allowance(),
    };
    let charge = |context: &mut Context, count: u8| {
        if MODE == PREPAID {
            context.prepaid_instructions -= u32::from(count);
        } else {
            context.charge_fused_instructions(count);
        }
    };
    let length = context.vm.stack.stack.len();
    if context.vm.stack.stack.capacity() - length < OPERAND_LIMIT {
        context.vm.stack.stack.reserve(OPERAND_LIMIT);
    }

    // SAFETY: The compiler ends every code block with a return, so the loop
    // stops inside the bytecode, and each opcode has its complete operands.
    // Register operands are in bounds for the current frame. The reservation
    // covers every appended operand, and no step runs user code, so neither
    // the frame nor the stack storage moves.
    unsafe {
        let start = context.vm.stack.stack.as_mut_ptr();
        let frame = context.vm.current_frame_ptr.as_ref();
        let bytes = frame.code_block.bytecode.interpreter_bytes();
        let registers = start.add(frame.rp as usize);
        let mut top = start.add(length);
        // No step charges more than two instructions for each value that it
        // appends, and a step can start below the limit and append two values.
        // A prepaid run with this limit therefore fits in its allowance, and
        // its steps do not check it.
        let values = if MODE == PREPAID {
            (usize::from(extra_allowance) / 2 - 1).min(OPERAND_LIMIT - 1)
        } else {
            OPERAND_LIMIT - 1
        };
        let limit = top.add(values);
        let mut instruction = bytes.as_ptr().add(pc as usize);
        let operand = |instruction: *const u8, index: usize| {
            let operand = instruction.add(1 + index * size_of::<u32>());
            u32::from_le(operand.cast::<u32>().read_unaligned())
        };
        let mut executed: u8 = 0;

        let exit = loop {
            let opcode = Opcode::decode(*instruction);
            // A method appends two operands.
            if top >= limit {
                break LoopExit::YieldToVm;
            }
            let step_cost: u8 = if metered {
                let cost = STEP_COSTS[opcode as usize];
                if MODE == CHECKED && cost > 0 && executed + cost - 1 > extra_allowance {
                    break if executed == 0 {
                        LoopExit::Canonical
                    } else {
                        LoopExit::YieldToVm
                    };
                }
                cost
            } else {
                0
            };
            let register = |index| registers.add(operand(instruction, index) as usize);
            // A marked instruction also covers the transfer after it.
            let (value, width) = match opcode {
                Opcode::PushFromRegister | START_WITH_COPY => {
                    (Some((*register(0)).clone()), REGISTER_INSTRUCTION_WIDTH)
                }
                TAKE_TO_STACK | START_WITH_TRANSFER => (
                    Some(std::mem::take(&mut *register(0))),
                    REGISTER_INSTRUCTION_WIDTH,
                ),
                PUSH_ZERO => (Some(JsValue::new(0)), 2 * REGISTER_INSTRUCTION_WIDTH),
                PUSH_NULL => (Some(JsValue::null()), 2 * REGISTER_INSTRUCTION_WIDTH),
                PUSH_RECEIVER => (
                    This::try_read_operand(frame, start).map(|receiver| (*receiver).clone()),
                    2 * REGISTER_INSTRUCTION_WIDTH,
                ),
                PUSH_LITERAL => {
                    let literal = operand(instruction, 1).into();
                    let width = MOVE_WIDTH + REGISTER_INSTRUCTION_WIDTH;
                    (Some(frame.code_block.literal(literal)), width)
                }
                PUSH_NAMED => {
                    let code = &frame.code_block;
                    let value = read_named(&*register(1), code, operand(instruction, 2));
                    (value, READ_WIDTH + REGISTER_INSTRUCTION_WIDTH)
                }
                PUSH_GLOBAL => (
                    read_global(frame, operand(instruction, 2)),
                    READ_WIDTH + REGISTER_INSTRUCTION_WIDTH,
                ),
                // The read only clones a value. It runs no JavaScript and does not
                // allocate, so the stack keeps its storage.
                PUSH_BINDING => (
                    read_binding(context, operand(instruction, 1)),
                    MOVE_WIDTH + REGISTER_INSTRUCTION_WIDTH,
                ),
                PUSH_METHOD | PUSH_LOCAL_METHOD | PUSH_RECEIVER_METHOD | PUSH_BINDING_METHOD
                | PUSH_GLOBAL_METHOD | PUSH_NAMED_METHOD => {
                    let object = match opcode {
                        PUSH_METHOD => Some(std::mem::take(&mut *register(1))),
                        PUSH_LOCAL_METHOD => Some((*register(1)).clone()),
                        PUSH_RECEIVER_METHOD => {
                            This::try_read_operand(frame, start).map(|receiver| (*receiver).clone())
                        }
                        PUSH_BINDING_METHOD => read_binding(context, operand(instruction, 1)),
                        PUSH_GLOBAL_METHOD => read_global(frame, operand(instruction, 2)),
                        _ => read_named(&*register(1), &frame.code_block, operand(instruction, 2)),
                    };
                    let Some(object) = object else {
                        break LoopExit::Canonical;
                    };
                    let prefix = match opcode {
                        PUSH_METHOD => 0,
                        PUSH_LOCAL_METHOD | PUSH_BINDING_METHOD => MOVE_WIDTH,
                        PUSH_RECEIVER_METHOD => REGISTER_INSTRUCTION_WIDTH,
                        _ => READ_WIDTH,
                    };
                    let read = instruction.add(prefix as usize);
                    let code = &frame.code_block;
                    let Some(method) = read_named(&object, code, operand(read, 2)) else {
                        // Continue at the read, which finds its object in the register.
                        (*registers.add(operand(read, 1) as usize)).overwrite(object);
                        instruction = read;
                        if metered && prefix > 0 {
                            executed += 1;
                        }
                        break LoopExit::Canonical;
                    };
                    top.write(object);
                    top = top.add(1);
                    let transfers = 2 * REGISTER_INSTRUCTION_WIDTH;
                    (Some(method), prefix + READ_WIDTH + transfers)
                }
                _ => break LoopExit::Done(opcode),
            };
            let Some(value) = value else {
                break LoopExit::Canonical;
            };
            top.write(value);
            top = top.add(1);
            instruction = instruction.add(width as usize);
            if metered {
                executed += step_cost;
            }
        };

        let stack = &mut context.vm.stack.stack;
        stack.set_len(top.offset_from(start) as usize);
        let pc = instruction.offset_from(bytes.as_ptr()) as u32;
        match exit {
            LoopExit::Canonical => {
                if metered && executed > 0 {
                    charge(context, executed);
                    if MODE == CHECKED
                        && let Some(stopped) = read_clock_before_slow_step(context, pc, completion)
                    {
                        return stopped;
                    }
                }
                dispatch_canonical(context, pc, completion)
            }
            LoopExit::YieldToVm => {
                if metered && executed > 1 {
                    charge(context, executed - 1);
                }
                context.vm.frame_mut().pc = pc;
                false
            }
            LoopExit::Done(opcode) => {
                if super::planned_calls::calls(opcode) && (!metered || executed <= extra_allowance)
                {
                    if metered {
                        charge(context, executed);
                        if MODE == CHECKED
                            && let Some(stopped) =
                                read_clock_before_slow_step(context, pc, completion)
                        {
                            return stopped;
                        }
                    }
                    let length = bytes.len() - pc as usize - 1;
                    let operands =
                        std::ptr::slice_from_raw_parts_mut(instruction.add(1).cast_mut(), length);
                    let operands = NonNull::new_unchecked(operands);
                    return opcode.dispatch_interpreter(context, pc, operands, completion);
                }
                if metered && executed > 1 {
                    charge(context, executed - 1);
                }
                context.vm.frame_mut().pc = pc;
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use indoc::indoc;

    use crate::{Context, JsValue, Source, vm::clock_probe};

    /// Calls whose callee or arguments are variables of every kind: captured
    /// by a closure, held in a register, of the script, of the global object,
    /// inside `with` (with traps that log each look-up), next to a direct
    /// `eval`, in strict code, across `yield` and `await`, before their
    /// initialization, and not defined at all. Each line of the log comes
    /// from one case.
    const BINDINGS: &str = r#"
        const log = [];
        const note = (...values) => { log.push(values.join(" ")); return values.length; };
        function captured() {
            function add(a, b) { return a + b; }
            let x = 2;
            const y = 3;
            const read = () => add(x, y) + add(y, x) + add(x, add(y, 4));
            const first = read();
            x = 10;
            return [first, read(), (() => add)()(x, y)].join();
        }
        note("captured", captured());
        function inRegisters() {
            function twice(a) { return a * 2; }
            const k = 4;
            return twice(k) + twice(twice(k));
        }
        note("registers", inRegisters());
        function globalObjectCallee(a) { return "g" + a; }
        let scriptCallee = (a, b) => "s" + a + b;
        const scriptValue = 5;
        note("script", scriptCallee(scriptValue, scriptValue), globalObjectCallee(scriptValue));
        function strict() {
            "use strict";
            const inner = (a) => this === undefined ? "undefined this " + a : "this " + a;
            const v = 7;
            return (() => inner(v))();
        }
        note("strict", strict());
        const traps = [];
        const target = {
            m(a) { return (this === target ? "target" : "other") + a; },
            v: "W",
        };
        const proxy = new Proxy(target, {
            has(t, k) { if (typeof k === "string") traps.push("has " + k); return k in t; },
            get(t, k, r) { if (typeof k === "string") traps.push("get " + k); return t[k]; },
        });
        function inWith() {
            let v = "local";
            const m = (a) => "outer" + a;
            const results = [];
            with (proxy) {
                results.push(m(v), note.length, m(v, v));
                var later = function () { return m(v); };
            }
            results.push(later());
            return results.join();
        }
        note("with", inWith(), traps.join(","));
        function withEval(code) {
            var k = (a) => "outer k" + a;
            const keep = () => k;
            eval(code);
            return k(1) + "/" + keep()(2);
        }
        note("eval", withEval("var k = (a) => 'eval k' + a"), withEval("var unrelated = 1"));
        function shadowedByEval() {
            const q = (a) => "outer q" + a;
            function inner(code) {
                eval(code);
                return q(3);
            }
            return [inner("var q = (a) => 'inner q' + a"), inner(""), q(4)].join();
        }
        note("shadowed", shadowedByEval());
        function beforeInitialization() {
            const results = [];
            const use = (...values) => values.length;
            try { results.push(use(1, later)); } catch (e) { results.push(e.constructor.name); }
            try { results.push(laterFunction(1)); } catch (e) { results.push(e.constructor.name); }
            try { results.push(use(missingEverywhere)); } catch (e) { results.push(e.constructor.name); }
            let later = 2;
            let laterFunction = (a) => a;
            const keep = () => [later, laterFunction];
            results.push(use(1, later), laterFunction(later));
            return results.join();
        }
        note("tdz", beforeInitialization(), beforeInitialization());
        function mapped(a, b) {
            const keep = () => a + b;
            arguments[0] = 9;
            return note.length + "/" + String(a) + "/" + [a, b].map((x) => x).join() + "/" + keep();
        }
        note("arguments", mapped(1, 2));
        function* generator() {
            let cap = (a) => "cap" + a;
            const keep = () => cap;
            yield cap(1);
            const sent = yield 2;
            yield cap(sent, cap);
            cap = (a) => "new" + a;
            yield cap(yield 3);
        }
        {
            const it = generator();
            const values = [it.next().value, it.next().value, it.next("S").value, it.next().value, it.next("T").value];
            note("generator", values.join());
        }
        async function asynchronous() {
            let cap = (a) => "acap" + a;
            const keep = () => cap;
            await null;
            const first = cap(await 5);
            cap = (a) => "anew" + a;
            return first + cap(await 6);
        }
        asynchronous().then((value) => note("async", value));
        const object = {
            n: 1,
            m(a, b) { return this.n + a + b; },
        };
        function methods() {
            const a = 1, b = 2;
            const keep = () => a + b;
            return object.m(a, b) + object.m(b, object.m(a, a));
        }
        note("methods", methods(), methods());
    "#;

    fn log_of(canonical: bool, budget: Option<usize>) -> (JsValue, u64) {
        clock_probe::set_canonical_dispatch(canonical);
        #[cfg_attr(not(feature = "jit"), allow(unused_mut))]
        let mut context = Context::default();
        #[cfg(feature = "jit")]
        context.disable_jit();
        if let Some(budget) = budget {
            context.set_instruction_budget(budget);
        }
        context
            .eval(Source::from_bytes(BINDINGS))
            .expect("the cases evaluate");
        context.run_jobs().expect("the jobs run");
        let log = context
            .eval(Source::from_bytes("log.join(\"\\n\")"))
            .expect("the log is a string");
        clock_probe::set_canonical_dispatch(false);
        (log, context.vm.binding_operand_reads.get())
    }

    #[test]
    fn binding_operands_match_single_dispatch_for_every_kind_of_binding() {
        let (expected, canonical_reads) = log_of(true, None);
        assert_eq!(canonical_reads, 0, "single dispatch runs no operand run");
        for budget in [None, Some(10_000_000)] {
            let (log, reads) = log_of(false, budget);
            assert_eq!(log, expected, "budget={budget:?}");
            assert!(reads >= 30, "the runs read variables: {reads}");
        }
        // The log that Node prints for the same cases, except in `with`. There
        // the specification asks the object twice whether it has each name: to
        // find the binding, and again in `GetBindingValue`. V8 asks once.
        let node = [
            "captured 19,43,13",
            "registers 24",
            "script s55 g5",
            "strict undefined this 7",
            "with otherW,0,otherW,otherW has results,has m,has m,get m,has v,has v,get v,has note,has m,has m,get m,has v,has v,get v,has v,has v,get v,has later,has m,has m,get m,has v,has v,get v",
            "eval eval k1/eval k2 outer k1/outer k2",
            "shadowed inner q3,outer q3,outer q4",
            "tdz ReferenceError,ReferenceError,ReferenceError,2,2 ReferenceError,ReferenceError,ReferenceError,2,2",
            "arguments 0/9/9,2/11",
            "generator cap1,2,capS,3,newT",
            "methods 10 10",
            "async acap5anew6",
        ]
        .join("\n");
        assert_eq!(
            expected
                .as_string()
                .expect("the log is a string")
                .to_std_string_escaped(),
            node
        );
    }

    /// Calls with up to sixteen operands that each replace two instructions,
    /// with every instruction budget, so that runs meet every number of
    /// prepaid instructions.
    #[test]
    fn long_metered_operand_runs_stop_at_every_budget() {
        let setup = indoc! {r#"
            globalThis.long = (function () {
                function count(...values) { return values.length; }
                return function (n) {
                    let total = 0;
                    for (let i = 0; i < n; i++) {
                        total += count(0, null, 7, null, 0, null, 7, null, 0, null, 7, null, 0, null);
                        total += count(i, 0, i, null, i, 7, i, 0, i, null, i, 7, i, 0, i, null);
                    }
                    return total;
                };
            })();
        "#};
        super::super::metering_tests::assert_every_budget_matches(setup, "long(3)");
    }

    /// Calls of closures with captured arguments, with every instruction
    /// budget. The variables are read in runs of two charges each.
    #[test]
    fn metered_binding_operands_stop_at_every_budget() {
        let setup = indoc! {r#"
            globalThis.drive = (function () {
                function add(a, b) { return a + b; }
                let x = 2;
                const y = 3;
                return function (n) {
                    let total = 0;
                    x = 2;
                    for (let i = 0; i < n; i++) {
                        total += add(x, y) + add(i, x);
                        x = (x + 1) & 7;
                    }
                    return total;
                };
            })();
        "#};
        super::super::metering_tests::assert_every_budget_matches(setup, "drive(6)");
    }

    #[test]
    fn metered_operand_runs_match_canonical_instruction_accounting() {
        let source = indoc! {r#"
            var globalFactor = 3;
            const helper = {
                bias: 5,
                compute(a, b, c, d, e) {
                    return a + b + (c === null ? 1 : 2) + d + e;
                },
                run(x) {
                    const direct = this.compute(x, 0, null, "ok".length, globalFactor);
                    const named = helper.compute(direct, this.bias, null, 0, globalFactor);
                    return named;
                }
            };
            function driver() {
                let sum = 0;
                for (let i = 0; i < 6; i++) {
                    if (i === 3) {
                        Object.defineProperty(helper, "bias", { get() { return 7; } });
                    }
                    sum += helper.run(i);
                }
                return sum;
            }
            driver();
        "#};

        let eval_with = |budget: usize, canonical: bool, deadline_countdown: Option<u8>| {
            let mut context = Context::default();
            #[cfg(feature = "jit")]
            context.disable_jit();
            clock_probe::set_canonical_dispatch(canonical);
            context.set_instruction_budget(budget);
            if let Some(countdown) = deadline_countdown {
                context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(60)));
                context.execution_deadline_check_countdown = countdown;
            }
            let outcome = context.eval(Source::from_bytes(source));
            clock_probe::set_canonical_dispatch(false);
            (
                outcome.is_ok(),
                outcome.ok(),
                context.instruction_budget_remaining(),
            )
        };

        let (ok, full_value, rem_fast) = eval_with(20_000, false, None);
        let (ok_obs, obs_value, rem_obs) = eval_with(20_000, true, None);
        assert!(ok && ok_obs);
        assert_eq!(full_value, obs_value);
        assert_eq!(rem_fast, rem_obs);

        let exact_needed = 20_000 - rem_obs.expect("remaining budget");
        assert!(exact_needed > 20);
        // Check a dense sweep across the entire execution plus exact boundaries.
        for budget in (1..=exact_needed + 2).step_by(5) {
            let fast = eval_with(budget, false, None);
            let canonical = eval_with(budget, true, None);
            assert_eq!(fast.0, canonical.0, "budget {budget} completion mismatch");
            assert_eq!(fast.1, canonical.1, "budget {budget} value mismatch");
            assert_eq!(fast.2, canonical.2, "budget {budget} remaining mismatch");
        }
        for budget in exact_needed.saturating_sub(12)..=exact_needed + 2 {
            for countdown in [0u8, 1, 2, 3, 4, 5, 127] {
                let fast = eval_with(budget, false, Some(countdown));
                let canonical = eval_with(budget, true, Some(countdown));
                assert_eq!(
                    fast, canonical,
                    "mismatch at budget={budget} countdown={countdown}"
                );
            }
        }
        assert!(full_value.and_then(|value| value.as_i32()).is_some());
    }

    /// Fused binding, global, and named-property method reads match canonical
    /// single-instruction dispatch on own, inherited, deep-chain, megamorphic,
    /// `with`, `Proxy`, `eval`, getter, primitive, `null`/`undefined`, and
    /// non-callable cases, including exact trap order/count and error stacks.
    #[test]
    fn fused_method_reads_match_canonical_for_edge_cases() {
        let source = indoc! {r#"
            const log = [];
            function recordError(tag, fn) {
                try {
                    fn();
                    log.push(tag + ":ok");
                } catch (e) {
                    const stack = String(e.stack || "").split("\n").slice(0, 3).join("|");
                    log.push(tag + ":" + e.name + ":" + e.message + ":" + stack);
                }
            }

            // Depth-1 and depth-3 prototype chains + own + megamorphic via captured binding.
            function Base() {}
            Base.prototype.deep = function (x) { return this.k + x; };
            function Mid() {}
            Mid.prototype = Object.create(Base.prototype);
            function Leaf(k) { this.k = k; }
            Leaf.prototype = Object.create(Mid.prototype);
            Leaf.prototype.shallow = function (x) { return this.k * 2 + x; };

            let captured = new Leaf(5);
            captured.own = function (x) { return this.k + x + 100; };
            function runCaptured() {
                let sum = 0;
                for (let i = 0; i < 4; i++) {
                    sum += captured.own(i) + captured.shallow(i) + captured.deep(i);
                }
                return sum;
            }
            log.push("captured:" + runCaptured());

            // Captured receiver switching to getter, Proxy, primitive, null, non-callable.
            const proxyTraps = [];
            const proxyReceiver = new Proxy(
                { k: 7, m(x) { return this.k + x; } },
                {
                    get(t, k, r) {
                        if (typeof k === "string") proxyTraps.push("recv.get:" + k);
                        return Reflect.get(t, k, r);
                    },
                }
            );
            let dynRecv = { k: 1, m(x) { return this.k + x; } };
            function callDyn(x) { return dynRecv.m(x); }
            log.push("dyn0:" + callDyn(1) + "," + callDyn(2));
            Object.defineProperty(dynRecv, "m", {
                get() {
                    proxyTraps.push("getter:m");
                    return function (x) { return this.k + x + 10; };
                },
            });
            log.push("dynGetter:" + callDyn(3));
            dynRecv = proxyReceiver;
            log.push("dynProxy:" + callDyn(4));
            dynRecv = "abc";
            log.push("dynPrim:" + dynRecv.toUpperCase());
            dynRecv = null;
            recordError("dynNull", () => callDyn(5));
            dynRecv = { m: 42 };
            recordError("dynNotFn", () => callDyn(6));

            // Global object method calls (`PUSH_GLOBAL_METHOD`): Math, own/inherited,
            // Proxy global property, getter on globalThis, null, and eval/with shadowing.
            globalThis.globalHolder = { k: 20, m(x) { return this.k + x; } };
            function callGlobalHolder(x) {
                return globalHolder.m(x) + Math.sqrt(16);
            }
            log.push("global0:" + callGlobalHolder(1) + "," + callGlobalHolder(2));
            globalThis.globalHolder = proxyReceiver;
            log.push("globalProxy:" + callGlobalHolder(3));
            Object.defineProperty(globalThis, "globalGetterHolder", {
                configurable: true,
                get() {
                    proxyTraps.push("global.getter");
                    return { k: 30, m(x) { return this.k + x; } };
                },
            });
            function callGlobalGetter(x) { return globalGetterHolder.m(x); }
            log.push("globalGetter:" + callGlobalGetter(1) + "," + callGlobalGetter(2));
            globalThis.globalHolder = null;
            recordError("globalNull", () => callGlobalHolder(4));
            function globalWithEval(code) {
                eval(code);
                return globalHolder.m(5);
            }
            globalThis.globalHolder = { k: 20, m(x) { return this.k + x; } };
            log.push(
                "globalEval:" +
                globalWithEval("var globalHolder = { k: 99, m(x) { return this.k + x; } }") +
                "," +
                globalWithEval("")
            );

            // `with (proxy)` must fire traps in exact spec order and count.
            const withTraps = [];
            const withTarget = {
                holder: new Proxy(
                    { k: 50, m(x) { return this.k + x; } },
                    {
                        get(t, k, r) {
                            if (typeof k === "string") withTraps.push("inner.get:" + k);
                            return Reflect.get(t, k, r);
                        },
                    }
                ),
            };
            const withProxy = new Proxy(withTarget, {
                has(t, k) {
                    if (typeof k === "string") withTraps.push("with.has:" + k);
                    return k in t;
                },
                get(t, k, r) {
                    if (typeof k === "string") withTraps.push("with.get:" + k);
                    return Reflect.get(t, k, r);
                },
            });
            function callInWith() {
                let holder = { k: 1, m(x) { return this.k + x; } };
                with (withProxy) {
                    return holder.m(7) + holder.m(8);
                }
            }
            log.push("with:" + callInWith() + ":" + withTraps.join(","));

            // Chained named-property method calls (`PUSH_NAMED_METHOD`), including
            // `dst == src` chains, conditionals, Proxy in chain, getter in chain, and null.
            function callChained(root, cond) {
                const a = root.sub.m(1);
                const b = root.deep.mid.leaf.m(2);
                const c = (cond ? root.sub : root.alt).m(3);
                return a + b + c;
            }
            const root = {
                sub: { k: 2, m(x) { return this.k + x; } },
                alt: { k: 4, m(x) { return this.k + x; } },
                deep: { mid: { leaf: { k: 8, m(x) { return this.k + x; } } } },
            };
            log.push("chain0:" + callChained(root, true) + "," + callChained(root, false));
            const proxyChain = new Proxy(root, {
                get(t, k, r) {
                    if (typeof k === "string") proxyTraps.push("chain.get:" + k);
                    return Reflect.get(t, k, r);
                },
            });
            log.push("chainProxy:" + callChained(proxyChain, false));
            const nullChain = { sub: null, alt: root.alt, deep: root.deep };
            recordError("chainNull", () => callChained(nullChain, true));

            log.push("traps:" + proxyTraps.join(","));
            log.join("\n");
        "#};

        let eval_mode = |canonical: bool, budget: Option<usize>| {
            let mut context = Context::default();
            #[cfg(feature = "jit")]
            context.disable_jit();
            clock_probe::set_canonical_dispatch(canonical);
            if let Some(budget) = budget {
                context.set_instruction_budget(budget);
            }
            let result = context
                .eval(Source::from_bytes(source))
                .expect("edge-case script should evaluate");
            clock_probe::set_canonical_dispatch(false);
            result
                .as_string()
                .expect("result is a string")
                .to_std_string_escaped()
        };

        let canonical = eval_mode(true, None);
        let fused = eval_mode(false, None);
        let metered = eval_mode(false, Some(10_000_000));
        assert_eq!(fused, canonical, "unmetered fused diverged from canonical");
        assert_eq!(metered, canonical, "metered fused diverged from canonical");
    }

    /// Fused binding, global, and named-property method reads (including
    /// mid-step fallbacks to getters and proxies) stop at the exact same
    /// canonical instruction for every budget.
    #[test]
    fn metered_fused_method_reads_stop_at_every_budget() {
        let setup = indoc! {r#"
            globalThis.gTarget = { k: 3, m(x) { return this.k + x; } };
            globalThis.runMethods = (function () {
                const captured = { k: 2, m(x) { return this.k + x; } };
                const nested = {
                    inner: { k: 5, m(x) { return this.k + x; } },
                    run(x) {
                        return this.inner.m(x);
                    },
                };
                return function (n) {
                    let sum = 0;
                    for (let i = 0; i < n; i++) {
                        const local = captured;
                        sum += captured.m(i);
                        sum += gTarget.m(i);
                        sum += nested.inner.m(i);
                        sum += nested.run(i);
                        sum += local.m(i);
                    }
                    // Also trigger mid-step fallback: binding/global/named succeeds, method is a getter.
                    const withGetter = {
                        k: 1,
                        get m() { return function (x) { return this.k + x; }; },
                    };
                    const holder = { inner: withGetter };
                    sum += holder.inner.m(n);
                    return sum;
                };
            })();
        "#};
        super::super::metering_tests::assert_every_budget_matches(setup, "runMethods(3)");
    }
}
