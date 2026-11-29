//! Interpreter loop for the operands of calls.
//!
//! The compiler appends call operands to the value stack, where they become
//! the callee's incoming slots. This loop evaluates consecutive operands in
//! one dispatch. The compiler also marks an instruction whose result only
//! passes through a temporary to the stack, and the loop then appends that
//! result directly.

use std::ptr::NonNull;

use super::{GetNameGlobal, Opcode, REGISTER_INSTRUCTION_WIDTH, This, transfers};
use crate::{
    Context, JsValue,
    vm::{CallFrame, CodeBlock, CompletionRecord},
};

const PUSH_GLOBAL: Opcode = Opcode::Reserved26;
const PUSH_NAMED: Opcode = Opcode::Reserved27;
const PUSH_RECEIVER: Opcode = Opcode::Reserved28;
const PUSH_ZERO: Opcode = Opcode::Reserved29;
const PUSH_NULL: Opcode = Opcode::Reserved30;

/// The number of operands that one dispatch can append.
const OPERAND_LIMIT: usize = 16;

/// The opcodes that start a run of operands.
pub(super) const OPCODES: [Opcode; 7] = [
    Opcode::PushFromRegister,
    transfers::TAKE_TO_STACK,
    PUSH_GLOBAL,
    PUSH_NAMED,
    PUSH_RECEIVER,
    PUSH_ZERO,
    PUSH_NULL,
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
        _ => None,
    }
}

#[inline(never)]
fn read_global(frame: &CallFrame, ic_index: u32) -> Option<JsValue> {
    if !frame.binding_locators_stable() {
        return None;
    }
    GetNameGlobal::read_cached_global(frame, ic_index.into())
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    reason = "keeps the own-slot guard and load in the operand loop"
)]
fn read_named(source: &JsValue, code: &CodeBlock, ic_index: u32) -> Option<JsValue> {
    let object = source.as_object_borrowed()?;
    if !object.uses_ordinary_property_reads() {
        return None;
    }
    code.ic[ic_index as usize].read_data(&object.borrow())
}

/// The reason that the operand loop stopped at an instruction.
enum Stop {
    /// Another handler continues with this instruction.
    Dispatch,
    /// The instruction needs its canonical handler.
    Miss,
    /// The instruction calls a function.
    Call(Opcode),
}

pub(super) unsafe fn evaluate(
    context: &mut Context,
    pc: u32,
    _operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    if context.requires_execution_checkpoints() || context.observes_interpreter_instructions() {
        return Opcode::dispatch_canonical(context, pc, completion);
    }

    let vm = &mut context.vm;
    let frame = vm.frames.last().expect("active frame");
    let code = frame.code_block.as_ref();
    let bytes = code.bytecode.interpreter_bytes();
    let stack = &mut vm.stack.stack;
    stack.reserve(OPERAND_LIMIT);

    // SAFETY: The compiler ends every code block with a return, so the loop
    // stops inside the bytecode, and each opcode has its complete operands.
    // Register operands are in bounds for the current frame. The reservation
    // covers every appended operand, and no step runs user code, so the stack
    // storage does not move.
    unsafe {
        let registers = stack.as_mut_ptr().add(frame.rp as usize);
        let mut top = stack.as_mut_ptr().add(stack.len());
        let limit = top.add(OPERAND_LIMIT);
        let mut instruction = bytes.as_ptr().add(pc as usize);
        let operand = |instruction: *const u8, index: usize| {
            u32::from_le(
                instruction
                    .add(1 + index * size_of::<u32>())
                    .cast::<u32>()
                    .read_unaligned(),
            )
        };

        let stop = loop {
            if top == limit {
                break Stop::Dispatch;
            }
            let opcode = Opcode::decode(*instruction);
            let (value, width) = match opcode {
                Opcode::PushFromRegister => {
                    let source = registers.add(operand(instruction, 0) as usize);
                    ((*source).clone(), 1)
                }
                transfers::TAKE_TO_STACK => {
                    let source = registers.add(operand(instruction, 0) as usize);
                    (std::mem::take(&mut *source), 1)
                }
                PUSH_ZERO => (JsValue::new(0), 2),
                PUSH_NULL => (JsValue::null(), 2),
                PUSH_NAMED => {
                    let source = registers.add(operand(instruction, 1) as usize);
                    let Some(value) = read_named(&*source, code, operand(instruction, 2)) else {
                        break Stop::Miss;
                    };
                    (value, 4)
                }
                PUSH_GLOBAL => {
                    let Some(value) = read_global(frame, operand(instruction, 2)) else {
                        break Stop::Miss;
                    };
                    (value, 4)
                }
                PUSH_RECEIVER => {
                    let Some(value) = This::try_read(frame, registers.sub(frame.rp as usize))
                    else {
                        break Stop::Miss;
                    };
                    ((*value).clone(), 2)
                }
                _ if super::planned_calls::calls(opcode) => break Stop::Call(opcode),
                _ => break Stop::Dispatch,
            };
            top.write(value);
            top = top.add(1);
            // A marked instruction also covers the transfer after it.
            instruction = instruction.add(match width {
                1 => REGISTER_INSTRUCTION_WIDTH as usize,
                2 => 2 * REGISTER_INSTRUCTION_WIDTH as usize,
                _ => 1 + 3 * size_of::<u32>() + REGISTER_INSTRUCTION_WIDTH as usize,
            });
        };

        stack.set_len(top.offset_from(stack.as_ptr()) as usize);
        let pc = instruction.offset_from(bytes.as_ptr()) as u32;
        match stop {
            Stop::Dispatch => {
                context.vm.frame_mut().pc = pc;
                false
            }
            Stop::Miss => Opcode::dispatch_canonical(context, pc, completion),
            Stop::Call(opcode) => {
                let operands = NonNull::from(&bytes[pc as usize + 1..]);
                opcode.dispatch_interpreter(context, pc, operands, completion)
            }
        }
    }
}
