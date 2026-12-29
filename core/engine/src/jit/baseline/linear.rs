//! Fixed-operand continuations for linear operations with no JS re-entry.

use std::cell::Cell;

use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlags, SigRef, Type, Value, condcodes::IntCC, types,
};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;

use crate::builtins::typed_array::{typed_array_get_index, typed_array_set_index};
use crate::jit::{CompiledEntry, JitExit, JitExitKind, JitExitReason, enter_direct_call};
use crate::vm::opcode::{
    Call, CallTail, CreateMappedArgumentsObject, GetArgument, GetName, GetNameGlobal, Instruction,
    LogicalNot, Move, New, Opcode, Pop, PopIntoRegister, PushFromRegister, RegisterTransfer,
    SetAccumulator, SetRegisterFromAccumulator, StoreLiteral, This, try_get_private_field_fast,
    try_in_private_fast, try_read_by_name_or_chain, try_set_private_field_fast, try_write_by_name,
};
use crate::{Context, JsValue};

/// Maximum number of fused calls hoisted in a single counted `RegExp` loop.
#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) const MAX_FUSED_LOOP_OPS: usize = 512;

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) use crate::builtins::regexp::fused::Method;

/// One discarded `RegExp` call inside a fused counted loop.
#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[derive(Clone, Copy)]
pub(super) struct FusedRegExpOp {
    pub(super) method: Method,
    pub(super) replacement_len: usize,
    pub(super) re_kind: u8,
    pub(super) re_a: u32,
    pub(super) re_b: u32,
    pub(super) str_kind: u8,
    pub(super) str_a: u32,
    pub(super) str_b: u32,
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) enum FusedRegExpLoop {
    Counted(CountedRegExpLoop),
    MatchLengths {
        op: FusedRegExpOp,
        sum: u32,
        matched: u32,
        call_pc: u32,
    },
}

/// Counted `for (i = ...; i < limit; i++)` loop whose body consists solely of
/// fused discarded `RegExp` calls.
#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) struct CountedRegExpLoop {
    pub(super) i_reg: u32,
    pub(super) limit_reg: u32,
    pub(super) inclusive: bool,

    pub(super) ops: Box<[FusedRegExpOp]>,
}

/// Decoded operands and tiering state owned by the code's backend.
pub(in crate::jit) struct BoxedCallSite {
    argument_count: u32,
    pc: u32,
    next: u32,
    tail: bool,
    pub(super) probe: Cell<u8>,
    #[cfg(all(
        target_pointer_width = "64",
        not(feature = "jsvalue-enum"),
        not(feature = "trace")
    ))]
    fused_loop: Option<Box<FusedRegExpLoop>>,
}

impl BoxedCallSite {
    pub(super) const fn new(argument_count: u32, pc: u32, next: u32, tail: bool) -> Self {
        Self {
            argument_count,
            pc,
            next,
            tail,
            probe: Cell::new(0),
            #[cfg(all(
                target_pointer_width = "64",
                not(feature = "jsvalue-enum"),
                not(feature = "trace")
            ))]
            fused_loop: None,
        }
    }

    #[cfg(all(
        target_pointer_width = "64",
        not(feature = "jsvalue-enum"),
        not(feature = "trace")
    ))]
    pub(super) fn for_fused_loop(fused: FusedRegExpLoop) -> Self {
        Self {
            argument_count: 0,
            pc: 0,
            next: 0,
            tail: false,
            probe: Cell::new(0),
            fused_loop: Some(Box::new(fused)),
        }
    }

    #[cfg(all(
        target_pointer_width = "64",
        not(feature = "jsvalue-enum"),
        not(feature = "trace")
    ))]
    pub(super) fn fused_loop_ptr(&self) -> *const FusedRegExpLoop {
        self.fused_loop
            .as_deref()
            .map_or(std::ptr::null(), std::ptr::from_ref)
    }
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) const RE_BINDING: u8 = 0;
#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) const RE_GLOBAL: u8 = 1;
#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) const RE_LOCAL: u8 = 2;
#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) const RE_LITERAL: u8 = 3;

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) const STR_INDEXED_BINDING: u8 = 0;
#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) const STR_INDEXED_LOCAL: u8 = 1;
#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) const STR_BINDING: u8 = 2;
#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) const STR_GLOBAL: u8 = 3;
#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) const STR_LITERAL: u8 = 4;
#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
pub(super) const STR_LOCAL: u8 = 5;

pub(super) struct LinearHelpers {
    pointer_type: Type,
    operation: SigRef,
    comparison: SigRef,
    push: SigRef,
    push_pair: SigRef,
    guarded: SigRef,
    #[cfg(all(
        target_pointer_width = "64",
        not(feature = "jsvalue-enum"),
        not(feature = "trace")
    ))]
    fused_regexp: SigRef,
    #[cfg(all(
        target_pointer_width = "64",
        not(feature = "jsvalue-enum"),
        not(feature = "trace")
    ))]
    fused_regexp_loop: SigRef,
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
        #[cfg(all(
            target_pointer_width = "64",
            not(feature = "jsvalue-enum"),
            not(feature = "trace")
        ))]
        let fused_regexp = {
            let mut signature = module.make_signature();
            signature.params.extend([
                AbiParam::new(pointer_type),
                AbiParam::new(types::I64),
                AbiParam::new(types::I64),
                AbiParam::new(types::I32),
                AbiParam::new(pointer_type),
            ]);
            signature.returns.push(AbiParam::new(types::I8));
            builder.import_signature(signature)
        };
        #[cfg(all(
            target_pointer_width = "64",
            not(feature = "jsvalue-enum"),
            not(feature = "trace")
        ))]
        let fused_regexp_loop = {
            let mut signature = module.make_signature();
            signature
                .params
                .extend([AbiParam::new(pointer_type), AbiParam::new(pointer_type)]);
            signature.returns.push(AbiParam::new(types::I8));
            builder.import_signature(signature)
        };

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
            #[cfg(all(
                target_pointer_width = "64",
                not(feature = "jsvalue-enum"),
                not(feature = "trace")
            ))]
            fused_regexp,
            #[cfg(all(
                target_pointer_width = "64",
                not(feature = "jsvalue-enum"),
                not(feature = "trace")
            ))]
            fused_regexp_loop,
            return_,
            call,
            discarded_call,
            optimizing_call,
        }
    }

    #[cfg(all(
        target_pointer_width = "64",
        not(feature = "jsvalue-enum"),
        not(feature = "trace")
    ))]
    pub(super) fn emit_fused_regexp(
        &self,
        builder: &mut FunctionBuilder<'_>,
        context: Value,
        next: Block,
        op: FusedRegExpOp,
    ) {
        let FusedRegExpOp {
            method,
            replacement_len,
            re_kind,
            re_a,
            re_b,
            str_kind,
            str_a,
            str_b,
        } = op;
        let helper: extern "C" fn(*mut Context, u64, u64, u32, usize) -> u8 =
            if method == Method::Exec {
                fused_discarded_exec
            } else {
                fused_discarded_string_call
            };
        let helper = builder
            .ins()
            .iconst(self.pointer_type, helper as *const () as usize as i64);
        let re_packed = (u64::from(re_a) << 32) | u64::from(re_b);
        let str_packed = (u64::from(str_a) << 32) | u64::from(str_b);
        let tag = ((method as u32) << 16) | (u32::from(re_kind) << 8) | u32::from(str_kind);
        let re_arg = builder.ins().iconst(types::I64, re_packed as i64);
        let str_arg = builder.ins().iconst(types::I64, str_packed as i64);
        let tag_arg = builder.ins().iconst(types::I32, i64::from(tag));
        let len_arg = builder
            .ins()
            .iconst(self.pointer_type, replacement_len as i64);
        let call = builder.ins().call_indirect(
            self.fused_regexp,
            helper,
            &[context, re_arg, str_arg, tag_arg, len_arg],
        );
        let hit = builder.inst_results(call)[0];
        let slow = builder.create_block();
        builder.ins().brif(hit, next, &[], slow, &[]);
        builder.switch_to_block(slow);
    }

    #[cfg(all(
        target_pointer_width = "64",
        not(feature = "jsvalue-enum"),
        not(feature = "trace")
    ))]
    pub(super) fn emit_fused_regexp_loop(
        &self,
        builder: &mut FunctionBuilder<'_>,
        context: Value,
        exit: Block,
        unwind: Block,
        site: *const FusedRegExpLoop,
    ) {
        let helper = builder.ins().iconst(
            self.pointer_type,
            fused_regexp_loop as *const () as usize as i64,
        );
        let site = builder
            .ins()
            .iconst(self.pointer_type, site as usize as i64);
        let call = builder
            .ins()
            .call_indirect(self.fused_regexp_loop, helper, &[context, site]);
        let done = builder.inst_results(call)[0];
        // The helper has already unwound the VM on a deadline or interrupt.
        let interrupted = builder.ins().icmp_imm(IntCC::Equal, done, 2);
        let status = builder
            .ins()
            .iconst(types::I64, crate::jit::JIT_BREAK_BIT as i64);
        let resume = builder.create_block();
        builder
            .ins()
            .brif(interrupted, unwind, &[status.into()], resume, &[]);
        builder.switch_to_block(resume);
        let slow = builder.create_block();
        builder.ins().brif(done, exit, &[], slow, &[]);
        builder.switch_to_block(slow);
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
            Instruction::StoreLiteral { dst, index } => (store_literal, dst.into(), index.into()),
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
            Instruction::GetPrivateField {
                dst,
                object,
                name_index,
            } => (
                read_private_field,
                dst.into(),
                object.into(),
                name_index.into(),
            ),
            Instruction::SetPrivateField {
                value,
                object,
                name_index,
            } => (
                write_private_field,
                value.into(),
                object.into(),
                name_index.into(),
            ),
            Instruction::InPrivate { dst, index, rhs } => {
                (in_private_field, dst.into(), rhs.into(), index.into())
            }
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
                Opcode::CallTail => call_tail,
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
            tail,
            probe,
            ..
        } = unsafe { &*site };
        if *tail {
            let tail_cap = (context.runtime_limits().recursion_limit() / 2).min(256);
            if context.vm.frames.len() >= tail_cap {
                return 0;
            }
        }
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
                if context.active_jit_backend_id == 0
                    || context.requires_exact_instruction_budget()
                    || boa_gc::jit::has_active_borrows()
                {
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
            site.tail,
        );
    }
    0
}

extern "C" fn call_tail(
    context: *mut Context,
    register_slot: *mut *mut JsValue,
    argument_count: u32,
    pc: u32,
    next: u32,
) -> u64 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let status = context.jit_execute_operation_with_call::<false>(
        pc,
        Opcode::CallTail,
        |context, _| {
            context.vm.frame_mut().pc = next;
            CallTail::operation(argument_count.into(), context)
        },
        |context, depth, pc, _| context.jit_finish_call(depth, pc),
    );
    if status != u64::from(next) {
        return status;
    }
    if context.active_jit_backend_id == 0
        || context.requires_exact_instruction_budget()
        || boa_gc::jit::has_active_borrows()
    {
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
            let Some((entry, _direct_guard)) = enter_direct_call(context) else {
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
    if context.active_jit_backend_id == 0
        || context.requires_exact_instruction_budget()
        || boa_gc::jit::has_active_borrows()
    {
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
            if context.active_jit_backend_id == 0
                || context.requires_exact_instruction_budget()
                || boa_gc::jit::has_active_borrows()
            {
                return JitExit::encode_with_reason(
                    JitExitKind::Deopt,
                    JitExitReason::EntryGuard,
                    after_pop,
                );
            }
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

extern "C" fn read_private_field(context: *mut Context, dst: u32, object: u32, index: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let object = context.vm.get_register(object as usize);
    let Some(value) = try_get_private_field_fast(object, index.into(), context) else {
        return 0;
    };
    context.vm.set_register(dst as usize, value);
    1
}

extern "C" fn write_private_field(
    context: *mut Context,
    value: u32,
    object: u32,
    index: u32,
) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let val = context.vm.get_register(value as usize).clone();
    let object = context.vm.get_register(object as usize);
    u8::from(try_set_private_field_fast(object, val, index.into(), context).is_ok())
}

extern "C" fn in_private_field(context: *mut Context, dst: u32, rhs: u32, index: u32) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    let rhs = context.vm.get_register(rhs as usize);
    let Some(found) = try_in_private_fast(rhs, index.into(), context) else {
        return 0;
    };
    context.vm.set_register(dst as usize, found.into());
    1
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
            return typed_array_get_index(&object, index);
        }
        object
            .try_borrow()
            .ok()?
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
        let array = array.clone();
        let value = vm.get_register(value as usize).clone();
        return u8::from(typed_array_set_index(&array, index, &value, context));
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

extern "C" fn store_literal(context: *mut Context, dst: u32, index: u32) {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    StoreLiteral::operation((dst.into(), index.into()), context);
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[inline]
fn read_dense_array_string(
    arr: &crate::JsObject,
    key_reg: u32,
    context: &Context,
    f: impl FnOnce(&boa_string::JsString) -> bool,
) -> bool {
    if !arr.is_array() {
        return false;
    }
    let Some(index) = context.vm.get_register(key_reg as usize).as_index() else {
        return false;
    };
    let Some(s) = ({
        // SAFETY: `arr` is rooted by the active environment or register file;
        // no JS, GC allocation, or mutable borrow of `arr` runs here.
        let Some(erased) = (unsafe { arr.try_borrow_unguarded() }) else {
            return false;
        };
        let elem = match erased.properties().indexed_properties().as_ref() {
            crate::object::IndexedPropertiesRef::DenseElement(elements)
            | crate::object::IndexedPropertiesRef::DenseReadOnlyElement(elements) => {
                elements.get(index as usize)
            }
            _ => None,
        };
        elem.and_then(JsValue::as_string_borrowed)
    }) else {
        return false;
    };
    f(&s)
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[inline]
fn with_resolved_string(
    context: &Context,
    str_kind: u8,
    str_a: u32,
    str_b: u32,
    f: impl FnOnce(&boa_string::JsString) -> bool,
) -> bool {
    use crate::vm::Constant;

    match str_kind {
        STR_INDEXED_BINDING => {
            let Some(slot) = GetName::try_read_slot(str_a, context) else {
                return false;
            };
            // SAFETY: `slot` points to an initialized binding in a live
            // declarative environment and no JS or GC runs while reading it.
            let Some(arr) = (unsafe { (*slot).as_object_borrowed() }) else {
                return false;
            };
            read_dense_array_string(&arr, str_b, context, f)
        }
        STR_INDEXED_LOCAL => {
            let Some(arr) = context.vm.get_register(str_a as usize).as_object_borrowed() else {
                return false;
            };
            read_dense_array_string(&arr, str_b, context, f)
        }
        STR_BINDING => {
            let Some(slot) = GetName::try_read_slot(str_a, context) else {
                return false;
            };
            // SAFETY: `slot` points to an initialized binding in a live
            // declarative environment and no JS or GC runs while reading it.
            let Some(s) = (unsafe { (*slot).as_string_borrowed() }) else {
                return false;
            };
            f(&s)
        }
        STR_GLOBAL => {
            let Some(val) = GetNameGlobal::try_read(str_a.into(), str_b.into(), context) else {
                return false;
            };
            let Some(s) = val.as_string_borrowed() else {
                return false;
            };
            f(&s)
        }
        STR_LITERAL => {
            let Some(Constant::String(s)) = context
                .vm
                .frame()
                .code_block()
                .constants
                .get(str_a as usize)
            else {
                return false;
            };
            f(s)
        }
        STR_LOCAL => {
            let Some(s) = context.vm.get_register(str_a as usize).as_string_borrowed() else {
                return false;
            };
            f(&s)
        }
        _ => false,
    }
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
extern "C" fn fused_discarded_exec(
    context: *mut Context,
    re_packed: u64,
    str_packed: u64,
    tag: u32,
    _replacement_len: usize,
) -> u8 {
    use crate::builtins::regexp::RegExp;
    use crate::vm::Constant;

    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    if context.active_jit_observes_interpreted_sites
        || context.requires_execution_checkpoints()
        || context.exceeds_runtime_limits()
    {
        return 0;
    }

    let re_a = (re_packed >> 32) as u32;
    let re_b = re_packed as u32;
    let str_a = (str_packed >> 32) as u32;
    let str_b = str_packed as u32;
    let re_kind = (tag >> 8) as u8;
    let str_kind = tag as u8;

    let handled = match re_kind {
        RE_BINDING => {
            let Some(slot) = GetName::try_read_slot(re_a, context) else {
                return 0;
            };
            // SAFETY: `slot` points to an initialized binding in a live
            // declarative environment and no JS or GC runs while reading it.
            let Some(re) = (unsafe { (*slot).as_object_borrowed() }) else {
                return 0;
            };
            with_resolved_string(context, str_kind, str_a, str_b, |input| {
                RegExp::try_fused_discarded_exec_obj(&re, input, context.intrinsics())
            })
        }
        RE_LITERAL => {
            let constants = &context.vm.frame().code_block().constants;
            let (Some(Constant::String(source)), Some(Constant::String(flags))) =
                (constants.get(re_a as usize), constants.get(re_b as usize))
            else {
                return 0;
            };
            with_resolved_string(context, str_kind, str_a, str_b, |input| {
                RegExp::try_fused_discarded_exec_literal(source, flags, input, context.intrinsics())
            })
        }
        RE_LOCAL => {
            let Some(re) = context.vm.get_register(re_a as usize).as_object_borrowed() else {
                return 0;
            };
            with_resolved_string(context, str_kind, str_a, str_b, |input| {
                RegExp::try_fused_discarded_exec_obj(&re, input, context.intrinsics())
            })
        }
        RE_GLOBAL => {
            let Some(val) = GetNameGlobal::try_read(re_a.into(), re_b.into(), context) else {
                return 0;
            };
            let Some(re) = val.as_object_borrowed() else {
                return 0;
            };
            with_resolved_string(context, str_kind, str_a, str_b, |input| {
                RegExp::try_fused_discarded_exec_obj(&re, input, context.intrinsics())
            })
        }
        _ => false,
    };
    u8::from(handled)
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
extern "C" fn fused_discarded_string_call(
    context: *mut Context,
    re_packed: u64,
    str_packed: u64,
    tag: u32,
    replacement_len: usize,
) -> u8 {
    use crate::builtins::regexp::{RegExp, fused::FusedMatcher};
    use crate::vm::Constant;

    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    if context.active_jit_observes_interpreted_sites
        || context.requires_execution_checkpoints()
        || context.exceeds_runtime_limits()
    {
        return 0;
    }

    let re_a = (re_packed >> 32) as u32;
    let re_b = re_packed as u32;
    let str_a = (str_packed >> 32) as u32;
    let str_b = str_packed as u32;
    let re_kind = (tag >> 8) as u8;
    let str_kind = tag as u8;

    let method = match tag >> 16 {
        n if n == Method::Replace as u32 => Method::Replace,
        n if n == Method::Match as u32 => Method::Match,
        n if n == Method::Split as u32 => Method::Split,
        _ => return 0,
    };
    if !method.guarded(context) {
        return 0;
    }
    let intrinsics = context.intrinsics();
    let run = |input: &boa_string::JsString, re: &crate::JsObject| {
        let Some((matcher, _, _)) = FusedMatcher::from_object(re, intrinsics) else {
            return false;
        };
        RegExp::fused_string_call(
            method,
            replacement_len,
            &matcher,
            Some(re),
            input,
            intrinsics,
        )
    };
    let handled = with_resolved_string(context, str_kind, str_a, str_b, |input| match re_kind {
        RE_BINDING => {
            let Some(slot) = GetName::try_read_slot(re_a, context) else {
                return false;
            };
            // SAFETY: `slot` points to an initialized binding in a live
            // declarative environment and no JS or GC runs while reading it.
            let Some(re) = (unsafe { (*slot).as_object_borrowed() }) else {
                return false;
            };
            run(input, &re)
        }
        RE_LITERAL => {
            let constants = &context.vm.frame().code_block().constants;
            let (Some(Constant::String(source)), Some(Constant::String(flags))) =
                (constants.get(re_a as usize), constants.get(re_b as usize))
            else {
                return false;
            };
            FusedMatcher::literal(source, flags).is_some_and(|matcher| {
                RegExp::fused_string_call(
                    method,
                    replacement_len,
                    &matcher,
                    None,
                    input,
                    intrinsics,
                )
            })
        }
        RE_LOCAL => {
            let Some(re) = context.vm.get_register(re_a as usize).as_object_borrowed() else {
                return false;
            };
            run(input, &re)
        }
        RE_GLOBAL => {
            let Some(val) = GetNameGlobal::try_read(re_a.into(), re_b.into(), context) else {
                return false;
            };
            let Some(re) = val.as_object_borrowed() else {
                return false;
            };
            run(input, &re)
        }
        _ => false,
    });
    u8::from(handled)
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
#[allow(
    clippy::items_after_statements,
    reason = "the loop's types sit beside the code that fills them"
)]
extern "C" fn fused_regexp_loop(context: *mut Context, site: *const FusedRegExpLoop) -> u8 {
    use crate::builtins::regexp::fused::FusedMatcher;

    use boa_string::JsString;

    use crate::JsObject;

    use crate::vm::Constant;

    // SAFETY: generated code supplies its exclusively borrowed context and a
    // stable site pointer owned by the JIT backend.
    let context = unsafe { &mut *context };
    let site = unsafe { &*site };

    if context.active_jit_observes_interpreted_sites
        || context.requires_exact_instruction_budget()
        || context.exceeds_runtime_limits()
        || context.preemption_countdown <= 0
    {
        return 0;
    }

    let site = match site {
        FusedRegExpLoop::Counted(_) if context.requires_execution_checkpoints() => return 0,
        FusedRegExpLoop::Counted(site) => site,
        FusedRegExpLoop::MatchLengths {
            op,
            sum,
            matched,
            call_pc,
        } => {
            return match sum_match_lengths(context, *op, *sum, *matched) {
                None => 0,
                Some(Ok(())) => 1,
                Some(Err(error)) => {
                    context.jit_handle_preemption(error, *call_pc);
                    2
                }
            };
        }
    };
    let (Some(i_start), Some(limit_val)) = (
        context.vm.get_register(site.i_reg as usize).as_i32(),
        context.vm.get_register(site.limit_reg as usize).as_i32(),
    ) else {
        return 0;
    };
    let Some(end) = (if site.inclusive {
        limit_val.checked_add(1)
    } else {
        Some(limit_val)
    }) else {
        return 0;
    };
    if i_start >= end {
        return 1;
    }

    let ops = &*site.ops;
    if ops.is_empty() || ops.len() > MAX_FUSED_LOOP_OPS {
        return 0;
    }

    let intrinsics = context.intrinsics();
    let mut checked = [false; 4];
    for op in ops {
        if !checked[op.method as usize] {
            if !op.method.guarded(context) {
                return 0;
            }
            checked[op.method as usize] = true;
        }
    }

    struct StateSlot {
        obj: JsObject,
        last_index: u64,
        initial_i32: Option<i32>,
    }

    enum LoopInput {
        Indexed(*const JsValue),
        Const(JsString),
    }

    struct ResolvedOp {
        method: Method,
        replacement_len: usize,
        matcher: FusedMatcher,
        state_slot: Option<usize>,
        input: LoopInput,
    }

    let max_iters = i64::from(end) - i64::from(i_start);
    let loop_limit = context.runtime_limits().loop_iteration_limit();
    if loop_limit != u64::MAX {
        let remaining = loop_limit.saturating_sub(context.vm.frame().loop_iteration_count);
        if (max_iters as u64) > remaining {
            return 0;
        }
    }
    let budget = i64::from(context.preemption_countdown);
    let run_iters = max_iters.min(budget) as i32;
    let end_i = i_start + run_iters;

    let mut state_slots = Vec::<StateSlot>::with_capacity(ops.len());

    let cur = {
        let mut resolved = Vec::<ResolvedOp>::with_capacity(ops.len());
        let mut min_indexed_len = usize::MAX;
        let mut has_indexed = false;

        let constants = &context.vm.frame().code_block().constants;

        for op in ops {
            // 1. Resolve the RegExp matcher, flags, and optional mutable lastIndex slot.
            let (matcher, state_slot) = if op.re_kind == RE_LITERAL {
                let (Some(Constant::String(source)), Some(Constant::String(flags_src))) = (
                    constants.get(op.re_a as usize),
                    constants.get(op.re_b as usize),
                ) else {
                    return 0;
                };
                let Some(matcher) = FusedMatcher::literal(source, flags_src) else {
                    return 0;
                };
                // Each literal starts at lastIndex zero on every iteration.
                (matcher, None)
            } else {
                let mut resolve_obj = |obj: &JsObject| -> Option<(FusedMatcher, Option<usize>)> {
                    let (matcher, last_index, initial_i32) =
                        FusedMatcher::from_object(obj, intrinsics)?;
                    let slot = if op.method != Method::Split && matcher.stateful() {
                        if let Some(existing) = state_slots
                            .iter()
                            .position(|slot| JsObject::equals(&slot.obj, obj))
                        {
                            Some(existing)
                        } else {
                            let idx = state_slots.len();
                            state_slots.push(StateSlot {
                                obj: obj.clone(),
                                last_index,
                                initial_i32,
                            });
                            Some(idx)
                        }
                    } else {
                        None
                    };
                    Some((matcher, slot))
                };

                let resolved_re = match op.re_kind {
                    RE_BINDING => {
                        let Some(slot) = GetName::try_read_slot(op.re_a, context) else {
                            return 0;
                        };
                        // SAFETY: `slot` points to an initialized binding in a live
                        // declarative environment; no JS or GC runs here.
                        let Some(obj) = (unsafe { (*slot).as_object_borrowed() }) else {
                            return 0;
                        };
                        resolve_obj(&obj)
                    }
                    RE_LOCAL => {
                        let Some(obj) = context
                            .vm
                            .get_register(op.re_a as usize)
                            .as_object_borrowed()
                        else {
                            return 0;
                        };
                        resolve_obj(&obj)
                    }
                    RE_GLOBAL => {
                        let Some(val) =
                            GetNameGlobal::try_read(op.re_a.into(), op.re_b.into(), context)
                        else {
                            return 0;
                        };
                        let Some(obj) = val.as_object_borrowed() else {
                            return 0;
                        };
                        resolve_obj(&obj)
                    }
                    _ => None,
                };
                let Some(resolved_re) = resolved_re else {
                    return 0;
                };
                resolved_re
            };

            if matches!(op.method, Method::Match | Method::Replace) && matcher.sticky() {
                return 0;
            }

            // 2. Resolve the input string or dense array slice.
            let input = match op.str_kind {
                STR_INDEXED_BINDING | STR_INDEXED_LOCAL => {
                    let resolve_arr = |arr: &JsObject| -> Option<(*const JsValue, usize)> {
                        if !arr.is_array() {
                            return None;
                        }
                        // SAFETY: `arr` is rooted in a live environment or register;
                        // no JS, GC, or mutable borrows run inside this block.
                        let erased = unsafe { arr.try_borrow_unguarded() }?;
                        match erased.properties().indexed_properties().as_ref() {
                            crate::object::IndexedPropertiesRef::DenseElement(elems)
                            | crate::object::IndexedPropertiesRef::DenseReadOnlyElement(elems) => {
                                Some((elems.as_ptr(), elems.len()))
                            }
                            _ => None,
                        }
                    };
                    let arr_slice = if op.str_kind == STR_INDEXED_BINDING {
                        let Some(slot) = GetName::try_read_slot(op.str_a, context) else {
                            return 0;
                        };
                        // SAFETY: `slot` points to an initialized binding in a live
                        // declarative environment; no JS or GC runs here.
                        let Some(arr) = (unsafe { (*slot).as_object_borrowed() }) else {
                            return 0;
                        };
                        resolve_arr(&arr)
                    } else {
                        let Some(arr) = context
                            .vm
                            .get_register(op.str_a as usize)
                            .as_object_borrowed()
                        else {
                            return 0;
                        };
                        resolve_arr(&arr)
                    };
                    let Some((slice_ptr, slice_len)) = arr_slice else {
                        return 0;
                    };
                    if op.str_b == site.i_reg {
                        if i_start < 0 {
                            return 0;
                        }
                        has_indexed = true;
                        min_indexed_len = min_indexed_len.min(slice_len);
                        LoopInput::Indexed(slice_ptr)
                    } else {
                        let Some(idx) = context.vm.get_register(op.str_b as usize).as_index()
                        else {
                            return 0;
                        };
                        let idx = idx as usize;
                        if idx >= slice_len {
                            return 0;
                        }
                        // SAFETY: `idx < slice_len` within the live dense element buffer.
                        let Some(s) = (unsafe { (*slice_ptr.add(idx)).as_string() }) else {
                            return 0;
                        };
                        LoopInput::Const(s)
                    }
                }
                STR_BINDING => {
                    let Some(slot) = GetName::try_read_slot(op.str_a, context) else {
                        return 0;
                    };
                    // SAFETY: `slot` points to an initialized binding in a live
                    // declarative environment; no JS or GC runs here.
                    let Some(s) = (unsafe { (*slot).as_string() }) else {
                        return 0;
                    };
                    LoopInput::Const(s)
                }
                STR_GLOBAL => {
                    let Some(val) =
                        GetNameGlobal::try_read(op.str_a.into(), op.str_b.into(), context)
                    else {
                        return 0;
                    };
                    let Some(s) = val.as_string() else {
                        return 0;
                    };
                    LoopInput::Const(s)
                }
                STR_LITERAL => {
                    let Some(Constant::String(s)) = constants.get(op.str_a as usize) else {
                        return 0;
                    };
                    LoopInput::Const(s.clone())
                }
                STR_LOCAL => {
                    let Some(s) = context.vm.get_register(op.str_a as usize).as_string() else {
                        return 0;
                    };
                    LoopInput::Const(s)
                }
                _ => return 0,
            };

            if let LoopInput::Const(input) = &input
                && !matcher.can_discard(input, op.replacement_len)
            {
                return 0;
            }
            resolved.push(ResolvedOp {
                method: op.method,
                replacement_len: op.replacement_len,
                matcher,
                state_slot,
                input,
            });
        }

        let fast_end = if has_indexed {
            end_i.min(i32::try_from(min_indexed_len).unwrap_or(i32::MAX))
        } else {
            end_i
        };

        // With invariant inputs and no exec reading a carried lastIndex,
        // every iteration repeats the same matches and observable writes.
        // Execute one complete iteration in order and charge the full batch.
        let invariant = !has_indexed
            && resolved
                .iter()
                .all(|op| op.method != Method::Exec || op.state_slot.is_none());
        let mut cur = if invariant { fast_end - 1 } else { i_start };
        // No JavaScript runs inside the batch. Preserve the last successful
        // match, including across later misses, and publish it before a
        // partial batch can fall back to observable coercions or getters.
        let mut pending = None;
        if let [op] = resolved.as_slice() {
            // Keep the single expression's index in a local across matches.
            let mut last = op.state_slot.map_or(0, |slot| state_slots[slot].last_index);
            match &op.input {
                LoopInput::Const(input) => {
                    let summary = if invariant {
                        op.matcher.run(op.method, input, &mut last)
                    } else {
                        op.matcher.repeat_exec(input, &mut last, run_iters as u32)
                    };
                    if let Some(summary) = summary {
                        op.matcher.publish(summary, input, intrinsics);
                    }
                    cur = fast_end;
                }
                LoopInput::Indexed(ptr) => {
                    let mut latest = None;
                    while cur < fast_end {
                        let idx = cur as usize;
                        // SAFETY: 0 <= idx < fast_end <= min_indexed_len.
                        let Some(input) = (unsafe { (*ptr.add(idx)).as_string_borrowed() }) else {
                            break;
                        };
                        if !op.matcher.can_discard(&input, op.replacement_len) {
                            break;
                        }
                        if op.state_slot.is_none() {
                            last = 0;
                        }
                        if let Some(summary) = op.matcher.run(op.method, &input, &mut last) {
                            latest = Some((idx, summary));
                        }
                        cur += 1;
                    }
                    pending = latest.map(|(idx, summary)| (op, idx, summary));
                }
            }
            if let Some(slot) = op.state_slot {
                state_slots[slot].last_index = last;
            }
        } else {
            'batch: while cur < fast_end {
                let idx = cur as usize;
                // Check all indexed inputs before changing any object's state.
                if has_indexed
                    && resolved.iter().any(|op| match &op.input {
                        // SAFETY: 0 <= idx < fast_end <= min_indexed_len.
                        LoopInput::Indexed(ptr) => unsafe { (*ptr.add(idx)).as_string_borrowed() }
                            .is_none_or(|input| {
                                !op.matcher.can_discard(&input, op.replacement_len)
                            }),
                        LoopInput::Const(_) => false,
                    })
                {
                    break;
                }

                for op in &resolved {
                    let mut fresh = 0u64;
                    let li = match op.state_slot {
                        Some(slot_idx) => &mut state_slots[slot_idx].last_index,
                        None => &mut fresh,
                    };
                    let matched = match &op.input {
                        LoopInput::Indexed(ptr) => {
                            // SAFETY: 0 <= idx < fast_end <= min_indexed_len.
                            let Some(input) = (unsafe { (*ptr.add(idx)).as_string_borrowed() })
                            else {
                                break 'batch;
                            };
                            op.matcher.run(op.method, &input, li)
                        }
                        LoopInput::Const(input) => op.matcher.run(op.method, input, li),
                    };
                    if let Some(summary) = matched {
                        pending = Some((op, idx, summary));
                    }
                }
                cur += 1;
            }
        }
        if let Some((op, idx, summary)) = pending {
            match &op.input {
                LoopInput::Indexed(ptr) => {
                    // SAFETY: This input matched inside the checked span.
                    // No JS, GC, or array mutation can occur before publication.
                    let input = unsafe {
                        (*ptr.add(idx))
                            .as_string_borrowed()
                            .expect("matched string")
                    };
                    op.matcher.publish(summary, &input, intrinsics);
                }
                LoopInput::Const(input) => op.matcher.publish(summary, input, intrinsics),
            }
        }
        cur
    };

    let executed = cur - i_start;
    if executed > 0 {
        let consumed = context.consume_loop_iterations(executed as u64);
        debug_assert!(consumed.is_ok());
        context
            .vm
            .set_register(site.i_reg as usize, JsValue::new(cur));
        context.preemption_countdown = context.preemption_countdown.saturating_sub(executed);
        for slot in &state_slots {
            if slot.initial_i32.and_then(|old| u64::try_from(old).ok()) != Some(slot.last_index)
                && let Ok(mut obj) = slot.obj.try_borrow_mut()
            {
                obj.properties_mut()
                    .write_slot(0, JsValue::new(slot.last_index));
            }
        }
    }

    #[cfg(test)]
    if cur == end {
        crate::builtins::regexp::fused::COUNTED_BATCHES.with(|n| n.set(n.get() + 1));
    }
    u8::from(cur == end)
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
fn sum_match_lengths(
    context: &mut Context,
    op: FusedRegExpOp,
    sum: u32,
    result_reg: u32,
) -> Option<Result<(), crate::error::EngineError>> {
    use crate::builtins::regexp::fused::FusedMatcher;
    use crate::vm::Constant;
    if !op.method.guarded(context)
        || context.runtime_limits().stack_size_limit() <= context.vm.stack.len().saturating_add(3)
    {
        return None;
    }
    let receiver = match op.re_kind {
        RE_BINDING => GetName::try_read(op.re_a.into(), context)?,
        RE_GLOBAL => GetNameGlobal::try_read(op.re_a.into(), op.re_b.into(), context)?,
        RE_LOCAL => context.vm.get_register(op.re_a as usize).clone(),
        _ => return None,
    }
    .into_object()?;
    let input = match op.str_kind {
        STR_BINDING => GetName::try_read(op.str_a.into(), context)?.as_string()?,
        STR_GLOBAL => {
            GetNameGlobal::try_read(op.str_a.into(), op.str_b.into(), context)?.as_string()?
        }
        STR_LOCAL => context.vm.get_register(op.str_a as usize).as_string()?,
        STR_LITERAL => {
            let Constant::String(s) = context
                .vm
                .frame()
                .code_block()
                .constants
                .get(op.str_a as usize)?
            else {
                return None;
            };
            s.clone()
        }
        _ => return None,
    };
    let initial = context.vm.get_register(sum as usize).as_i32()?;
    let (matcher, start, _) = FusedMatcher::from_object(&receiver, context.intrinsics())?;
    Some(
        matcher
            .sum_lengths(&receiver, &input, start, initial, context)?
            .map(|(total, matches)| {
                if matches != 0 {
                    let consumed = context.consume_loop_iterations(matches);
                    debug_assert!(consumed.is_ok());
                }
                #[cfg(test)]
                MATCH_LENGTHS_REDUCTIONS.with(|n| n.set(n.get() + 1));
                context.vm.set_register(sum as usize, JsValue::new(total));
                context
                    .vm
                    .set_register(result_reg as usize, JsValue::null());
            }),
    )
}

#[cfg(all(
    test,
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
thread_local! {
    static MATCH_LENGTHS_REDUCTIONS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(all(
    test,
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
mod match_lengths_limit_tests {
    use super::MATCH_LENGTHS_REDUCTIONS;
    use crate::{
        Context, JsValue, Source,
        error::{EngineError, RuntimeLimitError},
    };

    #[test]
    fn match_lengths_reduces_inside_eval_under_finite_loop_limit() {
        let mut ctx = Context::builder().jit(true).build().unwrap();
        crate::jit::configure_for_tests(&mut ctx, false);
        ctx.runtime_limits_mut()
            .set_loop_iteration_limit(100_000_000);
        MATCH_LENGTHS_REDUCTIONS.set(0);
        let value = ctx
            .eval(Source::from_bytes(
                r#"
                const re = /[a-z]+/g;
                const s = 'alpha 123 beta 456 gamma '.repeat(20);
                function countMatches() {
                    let m, total = 0;
                    while ((m = re.exec(s)) !== null) total += m[0].length;
                    return total;
                }
                (0, eval)("countMatches() + countMatches() + countMatches()");
                "#,
            ))
            .expect("MatchLengths invoked through eval must succeed");
        assert_eq!(value, JsValue::new(840));
        assert!(
            MATCH_LENGTHS_REDUCTIONS.get() > 0,
            "sum_match_lengths must run through (0, eval) under finite loop_iteration_limit"
        );

        ctx.runtime_limits_mut().set_loop_iteration_limit(5);
        let err = ctx
            .eval(Source::from_bytes("countMatches()"))
            .expect_err("tiny loop limit must abort MatchLengths");
        assert_eq!(
            err.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
    }

    #[test]
    fn match_lengths_debits_exact_match_count_for_long_matches() {
        use crate::{NativeFunction, js_string, property::Attribute};
        use std::time::{Duration, Instant};

        let mut ctx = Context::builder().jit(true).build().unwrap();
        crate::jit::configure_for_tests(&mut ctx, false);
        let lower_countdown = NativeFunction::from_fn_ptr(|_, _, context| {
            context.preemption_countdown = 2;
            Ok(JsValue::undefined())
        })
        .to_js_function(ctx.realm());
        ctx.register_global_property(
            js_string!("setLowCountdown"),
            lower_countdown,
            Attribute::all(),
        )
        .unwrap();

        // Build input string (5 matches of length 100 each => total length 500,
        // string length 505) and warm up the functions before tightening the limit.
        ctx.eval(Source::from_bytes(
            r#"
            const re = /[a-z]+/g;
            const s = ('a'.repeat(100) + ' ').repeat(5);
            function countAndLoop(extraIters) {
                setLowCountdown();
                let m, total = 0;
                while ((m = re.exec(s)) !== null) total += m[0].length;
                for (let i = 0; i < extraIters; i++) total += 1;
                return total;
            }
            countAndLoop(1);
            countAndLoop(1);
            "#,
        ))
        .expect("warmup must succeed");

        // Under loop_iteration_limit = 20 with active deadline and preemption_countdown = 2
        // (forcing preemption refill mid-scan): 5 matches + 15 loop iterations = 20 <= 20
        // MUST succeed via sum_match_lengths, proving exact debit of 5 (not 500).
        ctx.runtime_limits_mut().set_loop_iteration_limit(20);
        ctx.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(60)));
        MATCH_LENGTHS_REDUCTIONS.set(0);
        let value = ctx.eval(Source::from_bytes("countAndLoop(15)")).expect(
            "5 long matches + 15 loop iterations must fit within loop_iteration_limit = 20",
        );
        assert_eq!(value, JsValue::new(515));
        assert!(
            MATCH_LENGTHS_REDUCTIONS.get() > 0,
            "sum_match_lengths must reduce long matches under loop_iteration_limit = 20"
        );

        // 5 matches + 16 loop iterations = 21 > 20 MUST trip LoopIteration.
        let err = ctx.eval(Source::from_bytes("countAndLoop(16)")).expect_err(
            "5 long matches + 16 loop iterations must exceed loop_iteration_limit = 20",
        );
        assert_eq!(
            err.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );

        // Limit = 3 on 5 long matches MUST trip LoopIteration inside sum_lengths.
        ctx.runtime_limits_mut().set_loop_iteration_limit(3);
        let err_inside = ctx
            .eval(Source::from_bytes("countAndLoop(0)"))
            .expect_err("5 matches must exceed loop_iteration_limit = 3");
        assert_eq!(
            err_inside.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
    }

    #[test]
    fn match_lengths_reduces_inside_eval_defined_iife() {
        let mut ctx = Context::builder().jit(true).build().unwrap();
        crate::jit::configure_for_tests(&mut ctx, false);
        ctx.runtime_limits_mut()
            .set_loop_iteration_limit(100_000_000);
        MATCH_LENGTHS_REDUCTIONS.set(0);
        let value = ctx
            .eval(Source::from_bytes(
                r#"
                (0, eval)(`(() => {
                    const re = /[a-z]+/g;
                    const s = 'alpha 123 beta 456 gamma '.repeat(20);
                    function countMatches() {
                        let m, total = 0;
                        while ((m = re.exec(s)) !== null) total += m[0].length;
                        return total;
                    }
                    return countMatches() + countMatches() + countMatches();
                })()`)
                "#,
            ))
            .expect("eval-defined IIFE with MatchLengths must succeed");
        assert_eq!(value, JsValue::new(840));
        assert!(
            MATCH_LENGTHS_REDUCTIONS.get() > 0,
            "MatchLengths must reduce inside a function defined in (0, eval)(\"(() => {{ ... }})()\")"
        );
    }
}
