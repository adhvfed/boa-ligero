//! Interpreter loop for the operands of calls.
//!
//! The compiler appends call operands to the value stack, where they become
//! the callee's incoming slots. This loop evaluates consecutive operands in
//! one dispatch. The compiler also marks an instruction whose result only
//! passes through a temporary to the stack, and the loop then appends that
//! result directly.

use std::{ops::ControlFlow, ptr::NonNull};

use super::{GetNameGlobal, Opcode, REGISTER_INSTRUCTION_WIDTH, This, transfers::TAKE_TO_STACK};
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

/// A property read that a transfer of its object and a transfer of its result
/// follow. The second and third opcodes also cover the instruction that puts
/// a local or the receiver in the object's register.
pub(super) const PUSH_METHOD: Opcode = Opcode::Reserved34;
const PUSH_LOCAL_METHOD: Opcode = Opcode::Reserved35;
const PUSH_RECEIVER_METHOD: Opcode = Opcode::Reserved36;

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
pub(super) const OPCODES: [Opcode; 11] = [
    START_WITH_COPY,
    START_WITH_TRANSFER,
    PUSH_GLOBAL,
    PUSH_NAMED,
    PUSH_RECEIVER,
    PUSH_ZERO,
    PUSH_NULL,
    PUSH_LITERAL,
    PUSH_METHOD,
    PUSH_LOCAL_METHOD,
    PUSH_RECEIVER_METHOD,
];

/// The interpreter opcode for an instruction that writes a temporary
/// immediately before it moves to the stack.
pub(super) const fn marker(producer: Opcode) -> Option<Opcode> {
    match producer {
        Opcode::GetNameGlobal => Some(PUSH_GLOBAL),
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
        _ => None,
    }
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
    if !frame.binding_locators_stable() {
        return None;
    }
    GetNameGlobal::read_cached_global(frame, ic_index.into())
}

#[inline(never)]
fn read_named(source: &JsValue, code: &CodeBlock, ic_index: u32) -> Option<JsValue> {
    let object = source.as_object_borrowed()?;
    if !object.uses_ordinary_named_reads() {
        return None;
    }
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
/// Every step checks that its instructions fit in all but one of the prepaid
/// instructions before it runs. A step that falls back to its canonical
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
        let limit = top.add(OPERAND_LIMIT - 1);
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
                let cost = match opcode {
                    Opcode::PushFromRegister
                    | START_WITH_COPY
                    | TAKE_TO_STACK
                    | START_WITH_TRANSFER => 1,
                    PUSH_ZERO | PUSH_NULL | PUSH_RECEIVER | PUSH_LITERAL | PUSH_NAMED
                    | PUSH_GLOBAL => 2,
                    PUSH_METHOD => 3,
                    PUSH_LOCAL_METHOD | PUSH_RECEIVER_METHOD => 4,
                    _ => 0,
                };
                if cost > 0 && executed + cost - 1 > extra_allowance {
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
                PUSH_METHOD | PUSH_LOCAL_METHOD | PUSH_RECEIVER_METHOD => {
                    let object = match opcode {
                        PUSH_METHOD => Some(std::mem::take(&mut *register(1))),
                        PUSH_LOCAL_METHOD => Some((*register(1)).clone()),
                        _ => {
                            This::try_read_operand(frame, start).map(|receiver| (*receiver).clone())
                        }
                    };
                    let Some(object) = object else {
                        break LoopExit::Canonical;
                    };
                    let prefix = match opcode {
                        PUSH_METHOD => 0,
                        PUSH_LOCAL_METHOD => MOVE_WIDTH,
                        _ => REGISTER_INSTRUCTION_WIDTH,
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

    use crate::{Context, Source};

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
            crate::vm::clock_probe::set_canonical_dispatch(canonical);
            context.set_instruction_budget(budget);
            if let Some(countdown) = deadline_countdown {
                context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(60)));
                context.execution_deadline_check_countdown = countdown;
            }
            let outcome = context.eval(Source::from_bytes(source));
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
}
