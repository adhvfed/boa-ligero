//! Fixed-operand continuations for linear operations with no JS re-entry.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, Block, InstBuilder, SigRef, Type, Value, types};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;

use crate::jit::{JitExit, JitExitKind, JitExitReason};
use crate::vm::opcode::{
    Call, GetArgument, Instruction, Move, Opcode, Pop, PopIntoRegister, PushFromRegister,
    SetAccumulator, SetRegisterFromAccumulator, This, try_read_by_name, try_write_by_name,
};
use crate::{Context, JsValue};

pub(super) struct LinearHelpers {
    pointer_type: Type,
    operation: SigRef,
    push: SigRef,
    guarded: SigRef,
    return_: SigRef,
    call: SigRef,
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
        let mut guarded = module.make_signature();
        guarded.params.extend([
            AbiParam::new(pointer_type),
            AbiParam::new(types::I32),
            AbiParam::new(types::I32),
            AbiParam::new(types::I32),
        ]);
        guarded.returns.push(AbiParam::new(types::I8));
        let guarded = builder.import_signature(guarded);

        let mut return_ = module.make_signature();
        return_
            .params
            .extend([AbiParam::new(pointer_type), AbiParam::new(types::I32)]);
        return_.returns.push(AbiParam::new(types::I64));
        let return_ = builder.import_signature(return_);
        let mut call = module.make_signature();
        call.params.extend([
            AbiParam::new(pointer_type),
            AbiParam::new(pointer_type),
            AbiParam::new(types::I32),
            AbiParam::new(types::I32),
            AbiParam::new(types::I32),
        ]);
        call.returns.push(AbiParam::new(types::I64));
        let call = builder.import_signature(call);
        Self {
            pointer_type,
            operation,
            push,
            guarded,
            return_,
            call,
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

    /// A hit completes the opcode without re-entering JS. A miss leaves the
    /// VM state untouched so the ordinary handler can execute at this PC.
    pub(super) fn emit_guarded(
        &self,
        builder: &mut FunctionBuilder<'_>,
        context: Value,
        next: Block,
        instruction: &Instruction,
    ) {
        type Helper = extern "C" fn(*mut Context, u32, u32, u32) -> u8;
        let (helper, register, object, index): (Helper, u32, u32, u32) = match *instruction {
            Instruction::This { dst } => (load_this, dst.into(), 0, 0),
            Instruction::CheckReturn => (check_return, 0, 0, 0),
            Instruction::GetPropertyByName {
                dst,
                value,
                ic_index,
            }
            | Instruction::GetPropertyByNameWithThis {
                dst,
                value,
                ic_index,
                ..
            } => (read_named_data, dst.into(), value.into(), ic_index.into()),
            Instruction::SetPropertyByName {
                value,
                object,
                ic_index,
            } => (
                write_named_data,
                value.into(),
                object.into(),
                ic_index.into(),
            ),
            _ => return,
        };
        let helper = builder
            .ins()
            .iconst(self.pointer_type, helper as usize as i64);
        let register = builder.ins().iconst(types::I32, i64::from(register));
        let object = builder.ins().iconst(types::I32, i64::from(object));
        let index = builder.ins().iconst(types::I32, i64::from(index));
        let call =
            builder
                .ins()
                .call_indirect(self.guarded, helper, &[context, register, object, index]);
        let hit = builder.inst_results(call)[0];
        let slow = builder.create_block();
        builder.ins().brif(hit, next, &[], slow, &[]);
        builder.switch_to_block(slow);
    }

    pub(super) fn emit_return(
        &self,
        builder: &mut FunctionBuilder<'_>,
        context: Value,
        next: u32,
    ) -> Value {
        let helper = builder.ins().iconst(
            self.pointer_type,
            return_from_frame as *const () as usize as i64,
        );
        let next = builder.ins().iconst(types::I32, i64::from(next));
        let call = builder
            .ins()
            .call_indirect(self.return_, helper, &[context, next]);
        builder.inst_results(call)[0]
    }

    pub(super) fn emit_call(
        &self,
        builder: &mut FunctionBuilder<'_>,
        context: Value,
        register_slot: Value,
        argument_count: u32,
        pc: u32,
        next_pc: u32,
        next: Block,
        exit: Block,
    ) {
        let helper = builder
            .ins()
            .iconst(self.pointer_type, call as *const () as usize as i64);
        let args = builder.ins().iconst(types::I32, i64::from(argument_count));
        let pc = builder.ins().iconst(types::I32, i64::from(pc));
        let continuation = builder.ins().iconst(types::I32, i64::from(next_pc));
        let call = builder.ins().call_indirect(
            self.call,
            helper,
            &[context, register_slot, args, pc, continuation],
        );
        let status = builder.inst_results(call)[0];
        let completed = builder
            .ins()
            .icmp_imm(IntCC::Equal, status, i64::from(next_pc));
        builder
            .ins()
            .brif(completed, next, &[], exit, &[status.into()]);
    }
}

extern "C" fn call(
    context: *mut Context,
    register_slot: *mut *mut JsValue,
    argument_count: u32,
    pc: u32,
    next: u32,
) -> u64 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let status = context.jit_execute_operation::<false>(pc, Opcode::Call, |context, _| {
        context.vm.frame_mut().pc = next;
        Call::operation(argument_count.into(), context)
    });
    if status != u64::from(next) {
        return status;
    }
    if context.requires_execution_checkpoints() {
        return JitExit::encode_with_reason(JitExitKind::Deopt, JitExitReason::EntryGuard, next);
    }
    // SAFETY: the unmetered activation supplies a live, aligned register slot.
    unsafe { register_slot.write(context.vm.jit_registers()) };
    status
}

extern "C" fn check_return(context: *mut Context, _: u32, _: u32, _: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    u8::from(!context.vm.frame().construct())
}

extern "C" fn return_from_frame(context: *mut Context, next: u32) -> u64 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    context.vm.frame_mut().pc = next;
    context.jit_handle_return()
}

extern "C" fn load_this(context: *mut Context, dst: u32, _: u32, _: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    u8::from(This::load_cached(dst.into(), context))
}

extern "C" fn read_named_data(context: *mut Context, dst: u32, object: u32, index: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let object = context.vm.get_register(object as usize);
    let Some(value) = try_read_by_name::<false>(object, context, index.into()) else {
        return 0;
    };
    context.vm.set_register(dst as usize, value);
    1
}

extern "C" fn write_named_data(context: *mut Context, value: u32, object: u32, index: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let object = context.vm.get_register(object as usize);
    let value = context.vm.get_register(value as usize).clone();
    u8::from(try_write_by_name(object, value, context, index.into()).is_ok())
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
