//! Fixed-operand continuations for linear operations with no JS re-entry.

use std::cell::Cell;

use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlags, SigRef, Type, Value, condcodes::IntCC, types,
};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;

use crate::jit::{CompiledEntry, JitExit, JitExitKind, JitExitReason, enter_direct_call};
use crate::vm::opcode::{
    Call, CreateMappedArgumentsObject, GetArgument, GetName, GetNameGlobal, Instruction,
    LogicalNot, Move, New, Opcode, Pop, PopIntoRegister, PushFromRegister, RegisterTransfer,
    SetAccumulator, SetRegisterFromAccumulator, This, try_read_by_name_or_chain, try_write_by_name,
};
use crate::{Context, JsValue};

/// Decoded operands and tiering state owned by the code's backend.
pub(in crate::jit) struct BoxedCallSite {
    argument_count: u32,
    pc: u32,
    next: u32,
    pub(super) probe: Cell<u8>,
}

impl BoxedCallSite {
    pub(super) const fn new(argument_count: u32, pc: u32, next: u32) -> Self {
        Self {
            argument_count,
            pc,
            next,
            probe: Cell::new(0),
        }
    }
}

pub(super) struct LinearHelpers {
    pointer_type: Type,
    operation: SigRef,
    comparison: SigRef,
    push: SigRef,
    push_pair: SigRef,
    guarded: SigRef,
    return_: SigRef,
    call: SigRef,
    discarded_call: SigRef,
    optimizing_call: Option<SigRef>,
}

impl LinearHelpers {
    pub(super) fn new(
        builder: &mut FunctionBuilder<'_>,
        module: &impl Module,
        pointer_type: Type,
        optimizing: bool,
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
        let mut push_pair = module.make_signature();
        push_pair.params.extend([
            AbiParam::new(pointer_type),
            AbiParam::new(pointer_type),
            AbiParam::new(types::I32),
            AbiParam::new(types::I32),
        ]);
        let push_pair = builder.import_signature(push_pair);
        let mut guarded = module.make_signature();
        guarded.params.extend([
            AbiParam::new(pointer_type),
            AbiParam::new(types::I32),
            AbiParam::new(types::I32),
            AbiParam::new(types::I32),
        ]);
        let comparison = builder.import_signature(guarded.clone());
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
        let mut discarded_call = call.clone();
        discarded_call.params.push(AbiParam::new(types::I32));
        let discarded_call = builder.import_signature(discarded_call);
        let optimizing_call = optimizing.then(|| {
            let mut signature = module.make_signature();
            signature.params.extend([AbiParam::new(pointer_type); 3]);
            signature.returns.push(AbiParam::new(types::I64));
            builder.import_signature(signature)
        });
        let call = builder.import_signature(call);
        Self {
            pointer_type,
            operation,
            comparison,
            push,
            push_pair,
            guarded,
            return_,
            call,
            discarded_call,
            optimizing_call,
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
        transfer: Option<RegisterTransfer>,
    ) -> bool {
        type Helper = extern "C" fn(*mut Context, u32, u32);

        if let Instruction::PushFromRegister { src } = *instruction {
            let helper = if transfer == Some(RegisterTransfer::Stack) {
                push::<true>
            } else {
                push::<false>
            };
            let helper = builder
                .ins()
                .iconst(self.pointer_type, helper as *const () as usize as i64);
            let src = builder.ins().iconst(types::I32, i64::from(u32::from(src)));
            builder
                .ins()
                .call_indirect(self.push, helper, &[context, src, register_slot]);
            return true;
        }

        let comparison = match *instruction {
            Instruction::StrictEq { dst, lhs, rhs } => {
                Some((strict_compare::<false> as *const (), dst, lhs, rhs))
            }
            Instruction::StrictNotEq { dst, lhs, rhs } => {
                Some((strict_compare::<true> as *const (), dst, lhs, rhs))
            }
            _ => None,
        };
        if let Some((helper, dst, lhs, rhs)) = comparison {
            let address = builder
                .ins()
                .iconst(self.pointer_type, helper as usize as i64);
            let dst = builder.ins().iconst(types::I32, i64::from(u32::from(dst)));
            let lhs = builder.ins().iconst(types::I32, i64::from(u32::from(lhs)));
            let rhs = builder.ins().iconst(types::I32, i64::from(u32::from(rhs)));
            builder
                .ins()
                .call_indirect(self.comparison, address, &[context, dst, lhs, rhs]);
            return true;
        }

        let (helper, first, second): (Helper, u32, u32) = match *instruction {
            Instruction::Move { dst, src } => (move_value, dst.into(), src.into()),
            Instruction::LogicalNot { value } => (logical_not, value.into(), 0),
            Instruction::GetArgument { index, dst } => (get_argument, index.into(), dst.into()),
            Instruction::CreateMappedArgumentsObject { dst } => {
                (create_mapped_arguments, dst.into(), 0)
            }
            Instruction::Pop => (pop, 0, 0),
            Instruction::PopIntoRegister { .. }
                if transfer == Some(RegisterTransfer::PopAccumulator) =>
            {
                (pop_to_accumulator, 0, 0)
            }
            Instruction::PopIntoRegister { dst } => (pop_into_register, dst.into(), 0),
            Instruction::SetAccumulator { src }
                if transfer == Some(RegisterTransfer::Accumulator) =>
            {
                (take_to_accumulator, src.into(), 0)
            }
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
        let (helper, register, object, index): (Predicate, u32, u32, u32) = match *instruction {
            Instruction::GetName { dst, binding_index } => {
                (read_binding, dst.into(), binding_index.into(), 0)
            }
            Instruction::GetNameGlobal {
                dst,
                binding_index,
                ic_index,
            } => (
                read_global_binding,
                dst.into(),
                binding_index.into(),
                ic_index.into(),
            ),
            Instruction::InstanceOf { dst, lhs, rhs } => {
                (ordinary_instance_of, dst.into(), lhs.into(), rhs.into())
            }
            Instruction::IncrementLoopIteration => (iterate, 0, 0, 0),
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
            } => (
                read_named_data::<false>,
                dst.into(),
                value.into(),
                ic_index.into(),
            ),
            Instruction::GetLengthProperty {
                dst,
                value,
                ic_index,
            } => (
                read_named_data::<true>,
                dst.into(),
                value.into(),
                ic_index.into(),
            ),
            Instruction::GetPropertyByValue {
                dst, object, key, ..
            }
            | Instruction::GetPropertyByValuePush {
                dst, object, key, ..
            } => (read_indexed_data, dst.into(), object.into(), key.into()),
            Instruction::SetPropertyByValue {
                value,
                key,
                receiver,
                object,
                ..
            } if usize::from(receiver) == usize::from(object) => {
                (write_indexed_data, value.into(), object.into(), key.into())
            }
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
        let hit = self.predicate(builder, context, helper, [register, object, index]);
        let slow = builder.create_block();
        builder.ins().brif(hit, next, &[], slow, &[]);
        builder.switch_to_block(slow);
    }

    pub(super) fn emit_branch(
        &self,
        builder: &mut FunctionBuilder<'_>,
        context: Value,
        instruction: &Instruction,
        taken: Block,
        fallthrough: Block,
    ) -> bool {
        let (helper, operands, yes, no): (Predicate, _, _, _) = match *instruction {
            Instruction::JumpIfTrue { value, .. } | Instruction::LogicalOr { value, .. } => {
                (truthy, [value.into(), 0, 0], taken, fallthrough)
            }
            Instruction::JumpIfFalse { value, .. } | Instruction::LogicalAnd { value, .. } => {
                (truthy, [value.into(), 0, 0], fallthrough, taken)
            }
            Instruction::JumpIfNotEqual { lhs, rhs, .. } => {
                (same_value, [lhs.into(), rhs.into(), 0], fallthrough, taken)
            }
            _ => return false,
        };
        let condition = self.predicate(builder, context, helper, operands);
        builder.ins().brif(condition, yes, &[], no, &[]);
        true
    }

    fn predicate(
        &self,
        builder: &mut FunctionBuilder<'_>,
        context: Value,
        helper: Predicate,
        operands: [u32; 3],
    ) -> Value {
        let helper = builder
            .ins()
            .iconst(self.pointer_type, helper as usize as i64);
        let [first, second, third] =
            operands.map(|operand| builder.ins().iconst(types::I32, i64::from(operand)));
        let call =
            builder
                .ins()
                .call_indirect(self.guarded, helper, &[context, first, second, third]);
        builder.inst_results(call)[0]
    }

    pub(super) fn emit_push_pair(
        &self,
        builder: &mut FunctionBuilder<'_>,
        context: Value,
        register_slot: Value,
        first: (u32, bool),
        second: (u32, bool),
    ) {
        let helper = match (first.1, second.1) {
            (false, false) => push_pair::<false, false>,
            (true, false) => push_pair::<true, false>,
            (false, true) => push_pair::<false, true>,
            (true, true) => push_pair::<true, true>,
        };
        let helper = builder
            .ins()
            .iconst(self.pointer_type, helper as *const () as usize as i64);
        let first = builder.ins().iconst(types::I32, i64::from(first.0));
        let second = builder.ins().iconst(types::I32, i64::from(second.0));
        builder.ins().call_indirect(
            self.push_pair,
            helper,
            &[context, register_slot, first, second],
        );
    }

    pub(super) fn emit_return(
        &self,
        builder: &mut FunctionBuilder<'_>,
        context: Value,
        next: u32,
        observe_hot_loop: bool,
    ) -> Value {
        let helper = if observe_hot_loop {
            return_from_frame::<true>
        } else {
            return_from_frame::<false>
        };
        let helper = builder
            .ins()
            .iconst(self.pointer_type, helper as *const () as usize as i64);
        let next = builder.ins().iconst(types::I32, i64::from(next));
        let call = builder
            .ins()
            .call_indirect(self.return_, helper, &[context, next]);
        builder.inst_results(call)[0]
    }

    /// Emits a `Call` or `New`. When the next instruction pops the result,
    /// `after_pop` is the PC after that `Pop`, and a built-in call that
    /// completes without a frame returns it instead of the call's own next PC.
    pub(super) fn emit_call(
        &self,
        builder: &mut FunctionBuilder<'_>,
        context: Value,
        register_slot: Value,
        (opcode, argument_count): (Opcode, u32),
        (pc, next_pc, site): (u32, u32, Option<&BoxedCallSite>),
        after_pop: Option<u32>,
    ) -> Value {
        let join = site.map(|site| {
            // The backend keeps the site at a stable address. Generated code
            // updates only the Cell while taking the ordinary call path.
            let site = builder
                .ins()
                .iconst(self.pointer_type, std::ptr::from_ref(site) as usize as i64);
            let offset = std::mem::offset_of!(BoxedCallSite, probe) as i32;
            let state = builder
                .ins()
                .load(types::I8, MemFlags::trusted(), site, offset);
            let cooling = builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThan,
                state,
                i64::from(PROBE_MISS_LIMIT),
            );
            let wait = builder.create_block();
            let probe = builder.create_block();
            let fallback = builder.create_block();
            let join = builder.create_block();
            builder.append_block_param(join, types::I64);
            builder.ins().brif(cooling, wait, &[], probe, &[]);
            builder.switch_to_block(wait);
            let decremented = builder.ins().iadd_imm(state, -1);
            builder
                .ins()
                .store(MemFlags::trusted(), decremented, site, offset);
            builder.ins().jump(fallback, &[]);
            builder.switch_to_block(probe);
            let helper = builder.ins().iconst(
                self.pointer_type,
                call_optimizing as *const () as usize as i64,
            );
            let call = builder.ins().call_indirect(
                self.optimizing_call.expect("optimizing signature"),
                helper,
                &[context, register_slot, site],
            );
            let status = builder.inst_results(call)[0];
            let took_call = builder.ins().icmp_imm(IntCC::NotEqual, status, 0);
            builder
                .ins()
                .brif(took_call, join, &[status.into()], fallback, &[]);
            builder.switch_to_block(fallback);
            join
        });
        let args = builder.ins().iconst(types::I32, i64::from(argument_count));
        let pc = builder.ins().iconst(types::I32, i64::from(pc));
        let continuation = builder.ins().iconst(types::I32, i64::from(next_pc));
        let call = if let Some(after_pop) = after_pop
            && opcode == Opcode::Call
        {
            let helper = builder.ins().iconst(
                self.pointer_type,
                call_discarded as *const () as usize as i64,
            );
            let after_pop = builder.ins().iconst(types::I32, i64::from(after_pop));
            builder.ins().call_indirect(
                self.discarded_call,
                helper,
                &[context, register_slot, args, pc, continuation, after_pop],
            )
        } else {
            let helper = match opcode {
                Opcode::Call => call::<false>,
                Opcode::New => call::<true>,
                _ => unreachable!("linear call opcode"),
            };
            let helper = builder
                .ins()
                .iconst(self.pointer_type, helper as *const () as usize as i64);
            builder.ins().call_indirect(
                self.call,
                helper,
                &[context, register_slot, args, pc, continuation],
            )
        };
        let status = builder.inst_results(call)[0];
        if let Some(join) = join {
            builder.ins().jump(join, &[status.into()]);
            builder.switch_to_block(join);
            builder.block_params(join)[0]
        } else {
            status
        }
    }
}

type Predicate = extern "C" fn(*mut Context, u32, u32, u32) -> u8;

extern "C" fn truthy(context: *mut Context, value: u32, _: u32, _: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &*context };
    u8::from(context.vm.get_register(value as usize).to_boolean())
}

extern "C" fn same_value(context: *mut Context, lhs: u32, rhs: u32, _: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &*context };
    u8::from(context.vm.get_register(lhs as usize) == context.vm.get_register(rhs as usize))
}

const PROBE_MISS_LIMIT: u8 = 8;
#[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
const PROBE_RECHECK_INTERVAL: u8 = 64;

extern "C" fn call_optimizing(
    context: *mut Context,
    register_slot: *mut *mut JsValue,
    site: *const BoxedCallSite,
) -> u64 {
    #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
    {
        // SAFETY: generated code supplies its exclusively borrowed context.
        let context = unsafe { &mut *context };
        // SAFETY: the backend retains the call site for this activation's lifetime.
        let BoxedCallSite {
            argument_count,
            pc,
            next,
            probe,
        } = unsafe { &*site };
        let state = probe.get();
        let mut viable = false;
        let status = super::optimizing::try_call_with_viability(
            context,
            *argument_count as usize,
            *pc,
            *next,
            &mut viable,
        );
        if !viable {
            probe.set(if state >= PROBE_MISS_LIMIT - 1 {
                PROBE_MISS_LIMIT + PROBE_RECHECK_INTERVAL - 1
            } else {
                state + 1
            });
        } else if state != 0 {
            probe.set(0);
        }
        if let Some(status) = status {
            if status == u64::from(*next) {
                if context.requires_exact_instruction_budget() {
                    return JitExit::encode_with_reason(
                        JitExitKind::Deopt,
                        JitExitReason::EntryGuard,
                        *next,
                    );
                }
                if context.preemption_countdown <= 0
                    && let Err(error) = context.check_jit_preemption()
                {
                    return context.jit_handle_preemption(error, *next);
                }
                // SAFETY: the baseline activation owns this aligned address.
                unsafe { register_slot.write(context.vm.jit_registers()) };
            }
            return status;
        }
    }
    #[cfg(not(all(target_pointer_width = "64", not(feature = "jsvalue-enum"))))]
    {
        // SAFETY: the backend retains the call site for this activation.
        let site = unsafe { &*site };
        let _ = (
            context,
            register_slot,
            site.argument_count,
            site.pc,
            site.next,
        );
    }
    0
}

#[inline]
extern "C" fn call<const CONSTRUCT: bool>(
    context: *mut Context,
    register_slot: *mut *mut JsValue,
    argument_count: u32,
    pc: u32,
    next: u32,
) -> u64 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
    if CONSTRUCT {
        let budget = &context.vm.frame().code_block().construct_observe_budget;
        let remaining = budget.get();
        if remaining > 0 {
            budget.set(remaining - 1);
            super::optimizing::observe_construct(context, argument_count as usize, pc);
        }
    }
    let status = context.jit_execute_operation_with_call::<false>(
        pc,
        if CONSTRUCT { Opcode::New } else { Opcode::Call },
        |context, _| {
            context.vm.frame_mut().pc = next;
            if CONSTRUCT {
                New::execute(argument_count.into(), context)
            } else {
                Call::execute::<true, true>(argument_count.into(), context)
            }
        },
        |context, depth, pc, code_id| {
            let Some(entry) = enter_direct_call(context) else {
                return context.jit_finish_call(depth, pc);
            };
            let status = match entry {
                CompiledEntry::Specialized(entry) => entry(std::ptr::from_mut(context)),
                CompiledEntry::Boxed(entry) => {
                    let start = context.vm.frame().pc;
                    let registers = context.vm.jit_registers();
                    entry(std::ptr::from_mut(context), start, registers)
                }
            };
            context.jit_finish_direct_call(depth, code_id, pc, next, status)
        },
    );
    if status != u64::from(next) {
        return status;
    }
    if context.requires_exact_instruction_budget() {
        return JitExit::encode_with_reason(JitExitKind::Deopt, JitExitReason::EntryGuard, next);
    }
    if context.preemption_countdown <= 0
        && let Err(error) = context.check_jit_preemption()
    {
        return context.jit_handle_preemption(error, next);
    }
    // SAFETY: the unmetered activation supplies a live, aligned register slot.
    unsafe { register_slot.write(context.vm.jit_registers()) };
    status
}

/// Runs a call whose result the next `Pop` discards. A built-in that completes
/// without a frame skips that `Pop` and returns `after_pop`.
extern "C" fn call_discarded(
    context: *mut Context,
    register_slot: *mut *mut JsValue,
    argument_count: u32,
    pc: u32,
    next: u32,
    after_pop: u32,
) -> u64 {
    #[cfg(not(feature = "trace"))]
    {
        // SAFETY: generated code supplies its exclusively borrowed context.
        let context = unsafe { &mut *context };
        if !context.active_jit_observes_interpreted_sites
            && Call::try_discarded_native(argument_count as usize, context)
        {
            return u64::from(after_pop);
        }
    }
    #[cfg(feature = "trace")]
    let _ = after_pop;
    call::<false>(context, register_slot, argument_count, pc, next)
}

extern "C" fn check_return(context: *mut Context, _: u32, _: u32, _: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let frame = context.vm.frame();
    if !frame.construct() || context.vm.return_value.is_object() {
        return 1;
    }
    let this = context.vm.stack.frame_this(frame);
    if !this.is_undefined() {
        let this = this.clone();
        context.vm.set_return_value(this);
        return 1;
    }
    u8::from(context.vm.return_value.is_undefined() && frame.has_this_value_cached())
}

extern "C" fn return_from_frame<const OBSERVE_HOT_LOOP: bool>(
    context: *mut Context,
    next: u32,
) -> u64 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    context.vm.frame_mut().pc = next;
    #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
    if OBSERVE_HOT_LOOP {
        super::optimizing::note_optimized_loop_heat(context);
    }
    context.jit_handle_return()
}

extern "C" fn load_this(context: *mut Context, dst: u32, _: u32, _: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    u8::from(This::try_load(dst.into(), context))
}

extern "C" fn read_named_data<const LENGTH: bool>(
    context: *mut Context,
    dst: u32,
    object: u32,
    index: u32,
) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let object = context.vm.get_register(object as usize);
    let Some(value) = try_read_by_name_or_chain::<LENGTH>(object, context, index.into()) else {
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

extern "C" fn read_binding(context: *mut Context, dst: u32, index: u32, _: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let Some(value) = GetName::try_read(index.into(), context) else {
        return 0;
    };
    context.vm.set_register(dst as usize, value);
    1
}

extern "C" fn read_global_binding(context: *mut Context, dst: u32, index: u32, ic: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let Some(value) = GetNameGlobal::try_read(index.into(), ic.into(), context) else {
        return 0;
    };
    context.vm.set_register(dst as usize, value);
    1
}

extern "C" fn ordinary_instance_of(context: *mut Context, dst: u32, lhs: u32, rhs: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let lhs = context.vm.get_register(lhs as usize);
    let rhs = context.vm.get_register(rhs as usize);
    let Some(result) = lhs.try_ordinary_instance_of(rhs, context) else {
        return 0;
    };
    context.vm.set_register(dst as usize, result.into());
    #[cfg(test)]
    {
        context.vm.boxed_instanceof_hits += 1;
    }
    1
}

extern "C" fn iterate(context: *mut Context, _: u32, _: u32, _: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    u8::from(context.consume_loop_iterations(1).is_ok())
}

extern "C" fn strict_compare<const NEGATED: bool>(
    context: *mut Context,
    dst: u32,
    lhs: u32,
    rhs: u32,
) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let vm = &mut context.vm;
    let equal = vm
        .get_register(lhs as usize)
        .strict_equals(vm.get_register(rhs as usize));
    vm.set_register(dst as usize, (equal != NEGATED).into());
}

extern "C" fn logical_not(context: *mut Context, value: u32, _: u32) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    LogicalNot::operation(value.into(), context);
}

extern "C" fn read_indexed_data(context: *mut Context, dst: u32, object: u32, key: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let vm = &mut context.vm;
    let value = (|| {
        let index = vm.get_register(key as usize).as_index()?;
        let object = vm.get_register(object as usize).as_object_borrowed()?;
        if !object.is_array() {
            return None;
        }
        object
            .borrow()
            .properties()
            .get_indexed_data_property(index)
    })();
    let Some(value) = value else { return 0 };
    vm.set_register(dst as usize, value);
    1
}

extern "C" fn write_indexed_data(context: *mut Context, value: u32, object: u32, key: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let vm = &context.vm;
    let Some(index) = vm.get_register(key as usize).as_index() else {
        return 0;
    };
    let Some(array) = vm.get_register(object as usize).as_object_borrowed() else {
        return 0;
    };
    if !array.is_array() {
        return 0;
    }
    let Ok(mut array) = array.try_borrow_mut() else {
        return 0;
    };
    u8::from(
        array
            .properties_mut()
            .replace_element(index, vm.get_register(value as usize)),
    )
}

extern "C" fn move_value(context: *mut Context, dst: u32, src: u32) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    Move::operation((dst.into(), src.into()), context);
}

extern "C" fn create_mapped_arguments(context: *mut Context, dst: u32, _: u32) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    CreateMappedArgumentsObject::operation(dst.into(), context);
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

extern "C" fn take_to_accumulator(context: *mut Context, src: u32, _: u32) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let value = context.vm.take_register(src as usize);
    context.vm.set_return_value(value);
}

extern "C" fn pop_to_accumulator(context: *mut Context, _: u32, _: u32) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let value = context.vm.stack.pop();
    context.vm.set_return_value(value);
}

extern "C" fn load_accumulator(context: *mut Context, dst: u32, _: u32) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    SetRegisterFromAccumulator::operation(dst.into(), context);
}

extern "C" fn push<const TAKE: bool>(
    context: *mut Context,
    src: u32,
    register_slot: *mut *mut JsValue,
) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    if TAKE {
        let value = context.vm.take_register(src as usize);
        context.vm.stack.push(value);
    } else {
        PushFromRegister::operation(src.into(), context);
    }
    if !register_slot.is_null() {
        // SAFETY: generated code passes an aligned slot in its live activation.
        unsafe { register_slot.write(context.vm.jit_registers()) };
    }
}

extern "C" fn push_pair<const FIRST: bool, const SECOND: bool>(
    context: *mut Context,
    register_slot: *mut *mut JsValue,
    first: u32,
    second: u32,
) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    context
        .vm
        .jit_push_register_pair::<FIRST, SECOND>(first as usize, second as usize);
    // SAFETY: the unmetered activation supplies a live, aligned register slot.
    unsafe { register_slot.write(context.vm.jit_registers()) };
}
