//! Fixed-operand continuations for linear operations with no JS re-entry.

use cranelift_codegen::ir::{AbiParam, InstBuilder, SigRef, Type, Value, types};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;

use crate::vm::opcode::{
    GetArgument, Instruction, Move, Pop, PopIntoRegister, PushFromRegister, SetAccumulator,
    SetRegisterFromAccumulator,
};
use crate::{Context, JsValue};

pub(super) struct LinearHelpers {
    pointer_type: Type,
    operation: SigRef,
    push: SigRef,
}

impl LinearHelpers {
    pub(super) fn new(
        builder: &mut FunctionBuilder<'_>,
        module: &impl Module,
        pointer_type: Type,
    ) -> Self {
        let mut operation = module.make_signature();
        operation.params.extend([
            AbiParam::new(pointer_type),
            AbiParam::new(types::I32),
            AbiParam::new(types::I32),
        ]);
        let operation = builder.import_signature(operation);

        let mut push = module.make_signature();
        push.params.extend([
            AbiParam::new(pointer_type),
            AbiParam::new(types::I32),
            AbiParam::new(pointer_type),
        ]);
        let push = builder.import_signature(push);
        Self {
            pointer_type,
            operation,
            push,
        }
    }

    /// These operations leave the current frame and runtime limits intact.
    /// The ABI carries their decoded operands and has no continuation status.
    pub(super) fn emit(
        &self,
        builder: &mut FunctionBuilder<'_>,
        context: Value,
        register_slot: Value,
        instruction: &Instruction,
    ) -> bool {
        if let Instruction::PushFromRegister { src } = *instruction {
            let helper = builder
                .ins()
                .iconst(self.pointer_type, push as *const () as usize as i64);
            let src = builder.ins().iconst(types::I32, i64::from(u32::from(src)));
            builder
                .ins()
                .call_indirect(self.push, helper, &[context, src, register_slot]);
            return true;
        }

        type Helper = extern "C" fn(*mut Context, u32, u32);
        let (helper, first, second): (Helper, u32, u32) = match *instruction {
            Instruction::Move { dst, src } => (move_value, dst.into(), src.into()),
            Instruction::GetArgument { index, dst } => (get_argument, index.into(), dst.into()),
            Instruction::Pop => (pop, 0, 0),
            Instruction::PopIntoRegister { dst } => (pop_into_register, dst.into(), 0),
            Instruction::SetAccumulator { src } => (set_accumulator, src.into(), 0),
            Instruction::SetRegisterFromAccumulator { dst } => (load_accumulator, dst.into(), 0),
            _ => return false,
        };
        let address = builder
            .ins()
            .iconst(self.pointer_type, helper as usize as i64);
        let first = builder.ins().iconst(types::I32, i64::from(first));
        let second = builder.ins().iconst(types::I32, i64::from(second));
        builder
            .ins()
            .call_indirect(self.operation, address, &[context, first, second]);
        true
    }
}

extern "C" fn move_value(context: *mut Context, dst: u32, src: u32) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    Move::operation((dst.into(), src.into()), context);
}

extern "C" fn get_argument(context: *mut Context, index: u32, dst: u32) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    GetArgument::operation((index.into(), dst.into()), context);
}

extern "C" fn pop(context: *mut Context, _: u32, _: u32) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    Pop::operation((), context);
}

extern "C" fn pop_into_register(context: *mut Context, dst: u32, _: u32) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    PopIntoRegister::operation(dst.into(), context);
}

extern "C" fn set_accumulator(context: *mut Context, src: u32, _: u32) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    SetAccumulator::operation(src.into(), context);
}

extern "C" fn load_accumulator(context: *mut Context, dst: u32, _: u32) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    SetRegisterFromAccumulator::operation(dst.into(), context);
}

extern "C" fn push(context: *mut Context, src: u32, register_slot: *mut *mut JsValue) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    PushFromRegister::operation(src.into(), context);
    if !register_slot.is_null() {
        // SAFETY: generated code passes an aligned slot in its live activation.
        unsafe { register_slot.write(context.vm.jit_registers()) };
    }
}
