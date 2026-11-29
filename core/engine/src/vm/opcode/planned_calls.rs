//! Interpreter handlers for calls that the compiler plans with their results.
//!
//! A planned call is marked in the execution image when the canonical bytecode
//! collects its result immediately. The callee's frame then holds the place of
//! the result, and returning skips the instructions that would collect it.

use std::{ops::ControlFlow, ptr::NonNull};

use super::{Argument, Call, IndexOperand, New, Opcode, REGISTER_INSTRUCTION_WIDTH, read};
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

/// Interpret a planned call. A `PLACE` of zero stands for the register operand
/// of the following `PopIntoRegister` instruction.
unsafe fn interpret<const CONSTRUCT: bool, const PLACE: u32>(
    context: &mut Context,
    pc: u32,
    operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    if context.requires_execution_checkpoints() || context.observes_interpreter_instructions() {
        return Opcode::dispatch_canonical(context, pc, completion);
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
    let completed = if CONSTRUCT {
        New::try_construct(argument_count, context)
    } else {
        Call::try_call::<true, false>(argument_count, context)
    };
    let control = match completed {
        Ok(true) => {
            let value = context.vm.stack.pop();
            context.vm.deliver_result(result, value);
            ControlFlow::Continue(())
        }
        Ok(false) if CONSTRUCT => {
            context.vm.frame_mut().result_place = result;
            ControlFlow::Continue(())
        }
        Ok(false) => Call::enter_callee(result, context),
        Err(error) => context.handle_error(error),
    };
    if let ControlFlow::Break(record) = control {
        *completion = Some(record);
        true
    } else {
        false
    }
}
