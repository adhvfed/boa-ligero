//! Interpreter loop for the operands of calls.
//!
//! The compiler appends call operands to the value stack, where they become
//! the callee's incoming slots. This loop evaluates consecutive operands in
//! one dispatch. The compiler also marks an instruction whose result only
//! passes through a temporary to the stack, and the loop then appends that
//! result directly.

use std::ptr::NonNull;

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
    if !object.uses_ordinary_property_reads() {
        return None;
    }
    code.ic[ic_index as usize].read_data(&object.borrow())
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
    if context.requires_execution_checkpoints() || context.observes_interpreter_instructions() {
        return dispatch_canonical(context, pc, completion);
    }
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

        let (opcode, hit) = loop {
            let opcode = Opcode::decode(*instruction);
            // A method appends two operands.
            if top >= limit {
                break (opcode, false);
            }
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
                        break (opcode, false);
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
                        break (opcode, false);
                    };
                    top.write(object);
                    top = top.add(1);
                    let transfers = 2 * REGISTER_INSTRUCTION_WIDTH;
                    (Some(method), prefix + READ_WIDTH + transfers)
                }
                _ => break (opcode, true),
            };
            let Some(value) = value else {
                break (opcode, false);
            };
            top.write(value);
            top = top.add(1);
            instruction = instruction.add(width as usize);
        };

        let stack = &mut context.vm.stack.stack;
        stack.set_len(top.offset_from(start) as usize);
        let pc = instruction.offset_from(bytes.as_ptr()) as u32;
        if !hit {
            return dispatch_canonical(context, pc, completion);
        }
        if super::planned_calls::calls(opcode) {
            let length = bytes.len() - pc as usize - 1;
            let operands =
                std::ptr::slice_from_raw_parts_mut(instruction.add(1).cast_mut(), length);
            let operands = NonNull::new_unchecked(operands);
            return opcode.dispatch_interpreter(context, pc, operands, completion);
        }
        context.vm.frame_mut().pc = pc;
        false
    }
}
