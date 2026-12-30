//! Boxed baseline lowering. Each instruction commits to the traced VM register
//! file before handing control to a runtime operation or another native block.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, StackSlotData, StackSlotKind, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Switch};
use cranelift_module::{FuncId, Linkage, Module};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::vm::opcode::{
    Instruction, InstructionIterator, JIT_BASELINE_OPS, JIT_BASELINE_UNMETERED_OPS,
    RegisterTransfer,
};
use crate::vm::{CodeBlock, Opcode};
use crate::{Context, JsValue};

use super::{
    JitBackend, JitCompileBlockerKind, JitModuleFailureStage, MAX_FUNCTION_BYTECODE_INSTRUCTIONS,
    native::{NativeRejection, NativeStaticProfile},
    same_frame_jump_target,
};

mod linear;
pub(super) use linear::BoxedCallSite;

#[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
mod optimizing;
#[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
pub(super) use optimizing::{
    Tier as OptimizingTier, try_call as try_optimized_call, try_prepared_call,
};
#[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
mod primitive;
#[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
mod property;
#[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
mod ssa;
#[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
pub(super) use ssa::Prototype;

pub(super) type Entry = extern "C" fn(*mut Context, u32, *mut JsValue) -> u64;

struct Operation {
    pc: u32,
    next: u32,
    opcode: Opcode,
    instruction: Instruction,
    targets: Vec<u32>,
}

pub(super) struct Plan {
    operations: Vec<Operation>,
    pub(super) profile: NativeStaticProfile,
}

/// Preserve successful VM range reductions. When a global call loop
/// misses its guards, the original body is still available for tier-up.
fn optimizable_iteration(code: &CodeBlock, instruction: &Instruction) -> bool {
    matches!(instruction, Instruction::IncrementLoopIteration)
        || (matches!(instruction, Instruction::PureGlobalAffineLoopIteration)
            && !code.pure_range_loop_observed())
}

impl Plan {
    pub(super) fn loop_instruction_count(&self, header_pc: u32, backedge_pc: u32) -> Option<u32> {
        let header = self
            .operations
            .binary_search_by_key(&header_pc, |op| op.pc)
            .ok()?;
        let backedge = self
            .operations
            .binary_search_by_key(&backedge_pc, |op| op.pc)
            .ok()?;
        (header <= backedge && self.operations[backedge].targets.contains(&header_pc))
            .then(|| (backedge - header + 1) as u32)
    }

    pub(super) fn new(code: &CodeBlock) -> Result<Self, NativeRejection> {
        if !code.is_ordinary() {
            return Err(NativeRejection::new(
                JitCompileBlockerKind::FunctionKind,
                None,
                None,
                0,
                0,
            ));
        }

        let mut operations = Vec::new();
        let mut profile = NativeStaticProfile::default();
        let mut iter = InstructionIterator::new(&code.bytecode);
        while let Some((pc, opcode, instruction)) = iter.next() {
            if operations.len() >= MAX_FUNCTION_BYTECODE_INSTRUCTIONS {
                return Err(NativeRejection::new(
                    JitCompileBlockerKind::InstructionLimit,
                    Some(opcode),
                    Some(pc as u32),
                    operations.len(),
                    operations.len() + 1,
                ));
            }
            let mut targets = match &instruction {
                Instruction::JumpTable { addresses, .. } => {
                    addresses.iter().map(|address| address.as_u32()).collect()
                }
                _ => same_frame_jump_target(&instruction)
                    .into_iter()
                    .collect::<Vec<_>>(),
            };
            targets.sort_unstable();
            targets.dedup();
            profile.backward_branches +=
                u32::from(targets.iter().any(|target| *target < pc as u32));
            profile.call_instructions += u32::from(opcode_can_call(opcode));
            profile.property_instructions += u32::from(matches!(
                opcode,
                Opcode::GetLengthProperty
                    | Opcode::GetPropertyByName
                    | Opcode::GetPropertyByNameWithThis
                    | Opcode::GetPropertyByValue
                    | Opcode::GetPropertyByValuePush
                    | Opcode::SetPropertyByName
                    | Opcode::GetPrivateField
                    | Opcode::SetPrivateField
                    | Opcode::InPrivate
            ));
            operations.push(Operation {
                pc: pc as u32,
                next: iter.pc() as u32,
                opcode,
                instruction,
                targets,
            });
        }
        profile.bytecode_instructions = operations.len() as u32;
        if operations.is_empty() {
            return Err(NativeRejection::new(
                JitCompileBlockerKind::EmptyCodeBlock,
                None,
                None,
                0,
                0,
            ));
        }
        for operation in &operations {
            if operation.targets.iter().any(|target| {
                operations
                    .binary_search_by_key(target, |operation| operation.pc)
                    .is_err()
            }) {
                return Err(NativeRejection::new(
                    JitCompileBlockerKind::InvalidBranchTarget,
                    Some(operation.opcode),
                    Some(operation.pc),
                    operations.len(),
                    operations.len(),
                ));
            }
        }
        Ok(Self {
            operations,
            profile,
        })
    }

    /// Returns whether this baseline plan contains a fused `RegExp` loop that
    /// the baseline JIT lowers via `emit_fused_regexp_loop` (which the
    /// optimizing tier does not fuse).
    #[cfg(all(
        target_pointer_width = "64",
        not(feature = "jsvalue-enum"),
        not(feature = "trace")
    ))]
    pub(super) fn has_fused_regexp_loop(&self, code: &CodeBlock) -> bool {
        use crate::js_str;

        if !code.ic.iter().any(|ic| {
            let name = &ic.name;
            name == &js_str!("exec")
                || name == &js_str!("test")
                || name == &js_str!("replace")
                || name == &js_str!("split")
                || name == &js_str!("match")
        }) {
            return false;
        }
        let backward_targets: FxHashSet<u32> = self
            .operations
            .iter()
            .flat_map(|op| {
                op.targets
                    .iter()
                    .copied()
                    .filter(move |&target| target <= op.pc)
            })
            .collect();
        if backward_targets.is_empty() {
            return false;
        }
        let transfer_at = |pc| code.bytecode.register_transfer_at(pc);
        self.operations.iter().enumerate().any(|(index, op)| {
            FusedRegExpLoopMatch::match_at(
                &self.operations,
                index,
                code,
                &transfer_at,
                backward_targets.contains(&op.pc),
            )
            .is_some()
        })
    }

    /// Translate the function to Cranelift IR and declare it in the module of
    /// the backend.
    pub(super) fn lower(
        &self,
        backend: &mut JitBackend,
        code: &CodeBlock,
        budgeted: bool,
    ) -> Result<Lowered, JitModuleFailureStage> {
        let ptr = backend.module.target_config().pointer_type();
        let mut context = backend.module.make_context();
        let mut frontend = FunctionBuilderContext::new();
        context.func.signature.params.extend([
            AbiParam::new(ptr),
            AbiParam::new(types::I32),
            AbiParam::new(ptr),
        ]);
        context
            .func
            .signature
            .returns
            .push(AbiParam::new(types::I64));

        let mut builder = FunctionBuilder::new(&mut context.func, &mut frontend);
        let mut handler_signature = backend.module.make_signature();
        handler_signature.params.extend([
            AbiParam::new(ptr),
            AbiParam::new(types::I32),
            AbiParam::new(ptr),
        ]);
        handler_signature.returns.push(AbiParam::new(types::I64));
        let handler_signature = builder.import_signature(handler_signature);
        let entry = builder.create_block();
        let invalid_entry = builder.create_block();
        let exit = builder.create_block();
        builder.append_block_param(exit, types::I64);
        let blocks = self
            .operations
            .iter()
            .map(|operation| (operation.pc, builder.create_block()))
            .collect::<FxHashMap<_, _>>();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        let parameters = builder.block_params(entry);
        let (ctx, start_pc, registers) = (parameters[0], parameters[1], parameters[2]);
        let inline = !budgeted
            && !cfg!(feature = "trace")
            && i32::try_from(u64::from(code.register_count) * size_of::<JsValue>() as u64).is_ok()
            && cfg!(all(
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ));
        let register_slot = inline.then(|| {
            let slot = builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                ptr.bytes(),
                ptr.bytes().trailing_zeros() as u8,
            ));
            builder.ins().stack_store(registers, slot, 0);
            slot
        });
        let register_slot_addr = if let Some(slot) = register_slot {
            builder.ins().stack_addr(ptr, slot, 0)
        } else {
            builder.ins().iconst(ptr, 0)
        };
        let observe_hot_loop = backend.optimizing_calls()
            && self
                .operations
                .iter()
                .any(|operation| optimizable_iteration(code, &operation.instruction));
        let linear = inline.then(|| {
            linear::LinearHelpers::new(
                &mut builder,
                &*backend.module,
                ptr,
                backend.optimizing_calls(),
            )
        });
        // An unmetered activation validates its budget mode at entry and
        // after each generic handler that can return to generated code.
        let handlers = if inline {
            &JIT_BASELINE_UNMETERED_OPS
        } else {
            &JIT_BASELINE_OPS
        };
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        let primitive_store = primitive::store_signature(&mut builder, &*backend.module, ptr);
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        let property_copy = property::copy_signature(&mut builder, &*backend.module);
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        let mut property_caches = Vec::new();
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        let loops = backend
            .optimizing
            .as_ref()
            .filter(|_| inline && !backend.observes_interpreted_sites())
            .map(|tier| tier.loops.collect(code, &self.operations))
            .unwrap_or_default();
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        let loop_signature = optimizing::loops::Site::signature(&mut builder, &*backend.module);

        let preemption_signature = (!budgeted).then(|| {
            let mut signature = backend.module.make_signature();
            signature
                .params
                .extend([AbiParam::new(ptr), AbiParam::new(types::I32)]);
            signature.returns.push(AbiParam::new(types::I64));
            builder.import_signature(signature)
        });
        let backward_targets: FxHashSet<u32> = if preemption_signature.is_some() {
            self.operations
                .iter()
                .flat_map(|op| {
                    op.targets
                        .iter()
                        .copied()
                        .filter(move |&target| target <= op.pc)
                })
                .collect()
        } else {
            FxHashSet::default()
        };
        if let Some(signature) = preemption_signature {
            super::emit_preemption_check(&mut builder, ptr, signature, ctx, start_pc, exit);
        }

        let mut entries = Switch::new();
        entries.set_entry(0, blocks[&0]);
        if code.argument_prologue_end != 0
            && let Some(&block) = blocks.get(&code.argument_prologue_end)
        {
            entries.set_entry(u128::from(code.argument_prologue_end), block);
        }
        for operation in &self.operations {
            for &target in &operation.targets {
                if target != 0
                    && target < operation.pc
                    && !entries.entries().contains_key(&u128::from(target))
                {
                    entries.set_entry(u128::from(target), blocks[&target]);
                }
            }
        }
        entries.emit(&mut builder, start_pc, invalid_entry);

        builder.switch_to_block(invalid_entry);
        let status = builder.ins().iconst(types::I64, 0);
        builder.ins().jump(exit, &[status.into()]);

        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        let mut end_of_integer_chain = 0;
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        let mut end_of_ssa_region = 0;
        #[cfg(all(
            target_pointer_width = "64",
            not(feature = "jsvalue-enum"),
            not(feature = "trace")
        ))]
        let mut end_of_fused_regexp = 0;
        #[cfg(all(
            target_pointer_width = "64",
            not(feature = "jsvalue-enum"),
            not(feature = "trace")
        ))]
        let mut fused_loop_sites = Vec::new();
        let call_sites = (inline && backend.optimizing_calls()).then(|| {
            self.operations
                .iter()
                .filter_map(|operation| match operation.instruction {
                    Instruction::Call { argument_count } => Some(BoxedCallSite::new(
                        argument_count.into(),
                        operation.pc,
                        operation.next,
                        false,
                    )),
                    Instruction::CallTail { argument_count } => Some(BoxedCallSite::new(
                        argument_count.into(),
                        operation.pc,
                        operation.next,
                        true,
                    )),
                    _ => None,
                })
                .collect::<Box<[_]>>()
        });
        let mut sites = call_sites.as_deref().into_iter().flatten();
        let transfer_at = |pc| {
            (inline && !backend.observes_interpreted_sites())
                .then(|| code.bytecode.register_transfer_at(pc))
                .flatten()
        };
        #[cfg(not(feature = "trace"))]
        let register_blocks = inline
            && !backend.observes_interpreted_sites()
            && !cfg!(feature = "arith-instrument")
            && self
                .operations
                .iter()
                .any(|op| op.opcode == Opcode::GetPropertyByValue);
        #[cfg(not(feature = "trace"))]
        let block_signature = register_blocks.then(|| {
            let mut signature = backend.module.make_signature();
            signature.params.extend([AbiParam::new(ptr); 2]);
            signature.returns.push(AbiParam::new(types::I32));
            builder.import_signature(signature)
        });
        #[cfg(not(feature = "trace"))]
        let forwarded_apply = if inline && !backend.observes_interpreted_sites() {
            code.bytecode.apply_forward_call_pc().and_then(|pc| {
                self.operations
                    .iter()
                    .find(|operation| operation.pc == pc && operation.opcode == Opcode::Call)
            })
        } else {
            None
        };
        for (index, operation) in self.operations.iter().enumerate() {
            let call_site = if matches!(operation.opcode, Opcode::Call | Opcode::CallTail) {
                sites.next()
            } else {
                None
            };
            builder.switch_to_block(blocks[&operation.pc]);
            if let Some(signature) = preemption_signature
                && backward_targets.contains(&operation.pc)
            {
                let pc = builder.ins().iconst(types::I32, i64::from(operation.pc));
                super::emit_preemption_check(&mut builder, ptr, signature, ctx, pc, exit);
            }
            #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
            if let Some(site) = loops.iter().find(|site| site.header == operation.pc) {
                site.emit(&mut builder, loop_signature, ctx, &blocks, exit);
            }
            #[cfg(not(feature = "trace"))]
            if operation.pc == 0
                && let Some(forwarded) = forwarded_apply
                && let Some(&next) = blocks.get(&forwarded.next)
            {
                let helper = builder.ins().iconst(
                    ptr,
                    crate::vm::opcode::enter_forwarded_apply as *const () as usize as i64,
                );
                let pc = builder.ins().iconst(types::I32, i64::from(forwarded.pc));
                let call = builder.ins().call_indirect(
                    handler_signature,
                    helper,
                    &[ctx, pc, register_slot_addr],
                );
                let status = builder.inst_results(call)[0];
                let slow = builder.create_block();
                let continued = builder.create_block();
                let missed = builder.ins().icmp_imm(IntCC::Equal, status, 0);
                builder.ins().brif(missed, slow, &[], continued, &[]);
                builder.switch_to_block(continued);
                let completed =
                    builder
                        .ins()
                        .icmp_imm(IntCC::Equal, status, i64::from(forwarded.next));
                builder
                    .ins()
                    .brif(completed, next, &[], exit, &[status.into()]);
                builder.switch_to_block(slow);
            }
            #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
            if let Some(slot) = register_slot
                && let Some(prototype) = backend.ssa_prototype.as_deref()
                && index >= end_of_ssa_region
                && let Some(region) = ssa::Region::collect(&self.operations[index..])
                && let Some(&next) = blocks.get(&region.next_pc())
            {
                let registers = builder.ins().stack_load(ptr, slot, 0);
                let slow = builder.create_block();
                let target = region.target().map(|pc| blocks[&pc]);
                end_of_ssa_region = index + region.len();
                property_caches.extend(region.emit(
                    &mut builder,
                    &*backend.module,
                    ssa::Boundary {
                        code,
                        registers,
                        slow,
                        next,
                        target,
                    },
                    prototype,
                ));
                builder.switch_to_block(slow);
            }
            #[cfg(all(
                target_pointer_width = "64",
                not(feature = "jsvalue-enum"),
                not(feature = "trace")
            ))]
            if let Some(linear) = &linear
                && !backend.observes_interpreted_sites()
                && let Some(fused_loop) = FusedRegExpLoopMatch::match_at(
                    &self.operations,
                    index,
                    code,
                    &transfer_at,
                    backward_targets.contains(&operation.pc),
                )
                && let Some(&exit_block) = blocks.get(&fused_loop.exit_pc)
            {
                let site = BoxedCallSite::for_fused_loop(fused_loop.loop_data);
                let site_ptr = site.fused_loop_ptr();
                fused_loop_sites.push(site);
                linear.emit_fused_regexp_loop(&mut builder, ctx, exit_block, exit, site_ptr);
            }
            #[cfg(all(
                target_pointer_width = "64",
                not(feature = "jsvalue-enum"),
                not(feature = "trace")
            ))]
            if let Some(linear) = &linear
                && !backend.observes_interpreted_sites()
                && index >= end_of_fused_regexp
                && let Some(fused) =
                    FusedRegExpCall::match_at(&self.operations, index, code, &transfer_at)
                && let Some(&next) = blocks.get(&fused.after_pop)
            {
                end_of_fused_regexp = fused.after_pop_idx;
                linear.emit_fused_regexp(&mut builder, ctx, next, fused.op);
            }
            #[cfg(not(feature = "trace"))]
            if let Some(signature) = block_signature
                && let Some(run) = code
                    .bytecode
                    .register_run_at(operation.pc, code.argument_prologue_end)
                && run.benefits_from_boxed_dispatch()
                && let Some(&next) = blocks.get(&run.end())
            {
                use crate::vm::opcode::RegisterRun;

                let helper = builder
                    .ins()
                    .iconst(ptr, RegisterRun::enter_native as *const () as usize as i64);
                let run_ptr = builder
                    .ins()
                    .iconst(ptr, std::ptr::from_ref(run) as usize as i64);
                let call = builder
                    .ins()
                    .call_indirect(signature, helper, &[ctx, run_ptr]);
                let pc = builder.inst_results(call)[0];
                let slow = builder.create_block();
                let missed = builder.create_block();
                let completed = builder
                    .ins()
                    .icmp_imm(IntCC::Equal, pc, i64::from(run.end()));
                builder.ins().brif(completed, next, &[], missed, &[]);
                builder.switch_to_block(missed);
                let mut targets = Switch::new();
                for pc in run.guard_pcs().filter(|pc| *pc != operation.pc) {
                    targets.set_entry(u128::from(pc), blocks[&pc]);
                }
                targets.emit(&mut builder, pc, slow);
                builder.switch_to_block(slow);
            }
            let transfer = transfer_at(operation.pc);
            if let Some(linear) = &linear
                && let Instruction::PushFromRegister { src: first } = operation.instruction
                && let Some(second) = self.operations.get(index + 1)
                && let Instruction::PushFromRegister { src } = second.instruction
                && let Some(&next) = blocks.get(&second.next)
            {
                // Each bytecode still has its own block for branches and OSR
                // entries. Only the straight-line path can group these pushes.
                linear.emit_push_pair(
                    &mut builder,
                    ctx,
                    register_slot_addr,
                    (first.into(), transfer == Some(RegisterTransfer::Stack)),
                    (
                        src.into(),
                        transfer_at(second.pc) == Some(RegisterTransfer::Stack),
                    ),
                );
                builder.ins().jump(next, &[]);
                continue;
            }
            if !budgeted
                && !cfg!(feature = "trace")
                && let Instruction::Jump { address } = operation.instruction
            {
                builder.ins().jump(blocks[&address.as_u32()], &[]);
                continue;
            }

            #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
            if let Some(slot) = register_slot
                && index >= end_of_integer_chain
                && let Some(chain) = primitive::IntegerChain::collect(&self.operations[index..])
                && let Some(&next) = blocks.get(&chain.next_pc())
            {
                let registers = builder.ins().stack_load(ptr, slot, 0);
                let slow = builder.create_block();
                end_of_integer_chain = index + chain.len();
                chain.emit(&mut builder, registers, next, slow, &blocks);
                builder.switch_to_block(slow);
            }

            #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
            if let Some(slot) = register_slot
                && let Some(primitive) =
                    primitive::Primitive::from_instruction(&operation.instruction)
                && let Some(&next) = blocks.get(&operation.next)
            {
                let registers = builder.ins().stack_load(ptr, slot, 0);
                let slow = builder.create_block();
                let target = operation.targets.first().map(|pc| blocks[pc]);
                primitive.emit(&mut builder, registers, slow, next, target, primitive_store);
                builder.switch_to_block(slow);
            }

            #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
            if let Some(slot) = register_slot
                && let Some(access) = property::Access::from_instruction(&operation.instruction)
                && let Some(&next) = blocks.get(&operation.next)
            {
                let registers = builder.ins().stack_load(ptr, slot, 0);
                let miss = builder.create_block();
                property_caches.push(access.emit(
                    &mut builder,
                    code,
                    property_copy,
                    registers,
                    miss,
                    next,
                ));
                builder.switch_to_block(miss);
            }

            if let Some(linear) = &linear
                && matches!(operation.instruction, Instruction::Return)
            {
                let status =
                    linear.emit_return(&mut builder, ctx, operation.next, observe_hot_loop);
                builder.ins().jump(exit, &[status.into()]);
                continue;
            }
            let following = if transfer == Some(RegisterTransfer::PopAccumulator) {
                self.operations.get(index + 1).expect("fused return").next
            } else {
                operation.next
            };
            if let Some(linear) = &linear
                && let Some(&next) = blocks.get(&following)
            {
                if let Some(target) = operation.targets.first()
                    && linear.emit_branch(
                        &mut builder,
                        ctx,
                        &operation.instruction,
                        blocks[target],
                        next,
                    )
                {
                    continue;
                }
                if let Instruction::Call { argument_count }
                | Instruction::CallTail { argument_count }
                | Instruction::New { argument_count } = operation.instruction
                {
                    // A built-in call whose result is popped can skip the `Pop`.
                    let discarded = self
                        .operations
                        .get(index + 1)
                        .filter(|pop| {
                            operation.opcode == Opcode::Call
                                && pop.opcode == Opcode::Pop
                                && pop.pc == operation.next
                        })
                        .and_then(|pop| Some((pop.next, *blocks.get(&pop.next)?)));
                    let status = linear.emit_call(
                        &mut builder,
                        ctx,
                        register_slot_addr,
                        (operation.opcode, argument_count.into()),
                        (operation.pc, operation.next, call_site),
                        discarded.map(|(after_pop, _)| after_pop),
                    );
                    let completed =
                        builder
                            .ins()
                            .icmp_imm(IntCC::Equal, status, i64::from(operation.next));
                    if let Some((after_pop, after)) = discarded {
                        let check_skip = builder.create_block();
                        builder.ins().brif(completed, next, &[], check_skip, &[]);
                        builder.switch_to_block(check_skip);
                        let skipped =
                            builder
                                .ins()
                                .icmp_imm(IntCC::Equal, status, i64::from(after_pop));
                        builder
                            .ins()
                            .brif(skipped, after, &[], exit, &[status.into()]);
                    } else {
                        builder
                            .ins()
                            .brif(completed, next, &[], exit, &[status.into()]);
                    }
                    continue;
                }
                if linear.emit(
                    &mut builder,
                    ctx,
                    register_slot_addr,
                    &operation.instruction,
                    transfer,
                ) {
                    builder.ins().jump(next, &[]);
                    continue;
                }
                linear.emit_guarded(&mut builder, ctx, next, &operation.instruction);
            }

            let pc = builder.ins().iconst(types::I32, i64::from(operation.pc));
            let handler = handlers[operation.opcode as usize];
            let handler = builder.ins().iconst(ptr, handler as usize as i64);
            let call = builder.ins().call_indirect(
                handler_signature,
                handler,
                &[ctx, pc, register_slot_addr],
            );
            let status = builder.inst_results(call)[0];

            let fallthrough = (blocks.contains_key(&operation.next)
                && !matches!(operation.instruction, Instruction::Jump { .. }))
            .then_some(operation.next);
            let successors = fallthrough.into_iter().chain(
                operation
                    .targets
                    .iter()
                    .copied()
                    .filter(|target| Some(*target) != fallthrough),
            );
            for successor in successors {
                let check_next = builder.create_block();
                let matched = builder
                    .ins()
                    .icmp_imm(IntCC::Equal, status, i64::from(successor));
                builder
                    .ins()
                    .brif(matched, blocks[&successor], &[], check_next, &[]);
                builder.switch_to_block(check_next);
            }
            builder.ins().jump(exit, &[status.into()]);
        }
        builder.switch_to_block(exit);
        let status = builder.block_params(exit)[0];
        builder.ins().return_(&[status]);
        builder.seal_all_blocks();
        builder.finalize();

        let name = backend.next_fn_name("jit_boxed");
        backend.before_module_stage(JitModuleFailureStage::BoxedDeclare)?;
        let id = backend
            .module
            .declare_function(&name, Linkage::Local, &context.func.signature)
            .map_err(|_| JitModuleFailureStage::BoxedDeclare)?;
        backend.record_compiler_work(&context.func);
        // The IR holds the addresses of these, so the backend keeps them from
        // now on, also while another thread generates the code.
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        backend.property_caches.extend(property_caches);
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        if let Some(tier) = backend.optimizing.as_mut().filter(|_| !loops.is_empty()) {
            tier.loops.retain(loops);
        }
        if let Some(call_sites) = call_sites {
            backend.boxed_call_sites.push(call_sites);
        }
        #[cfg(all(
            target_pointer_width = "64",
            not(feature = "jsvalue-enum"),
            not(feature = "trace")
        ))]
        if !fused_loop_sites.is_empty() {
            backend
                .boxed_call_sites
                .push(fused_loop_sites.into_boxed_slice());
        }
        Ok(Lowered {
            function: id,
            context,
        })
    }
}

/// A function that is declared in the module and has IR, but no code yet.
pub(super) struct Lowered {
    pub(super) function: FuncId,
    pub(super) context: cranelift_codegen::Context,
}

impl Lowered {
    /// Generate the machine code on this thread.
    pub(super) fn compile(
        mut self,
        backend: &mut JitBackend,
    ) -> Result<(Entry, usize), JitModuleFailureStage> {
        backend.before_module_stage(JitModuleFailureStage::BoxedDefine)?;
        backend
            .module
            .define_function(self.function, &mut self.context)
            .map_err(|_| JitModuleFailureStage::BoxedDefine)?;
        backend.before_module_stage(JitModuleFailureStage::BoxedCompiledCode)?;
        let code_bytes = self
            .context
            .compiled_code()
            .ok_or(JitModuleFailureStage::BoxedCompiledCode)?
            .code_buffer()
            .len();
        Ok((finalize(backend, self.function)?, code_bytes))
    }
}

/// Make the defined code of `function` executable.
pub(super) fn finalize(
    backend: &mut JitBackend,
    function: FuncId,
) -> Result<Entry, JitModuleFailureStage> {
    backend.before_module_stage(JitModuleFailureStage::BoxedFinalize)?;
    backend
        .module
        .finalize_definitions()
        .map_err(|_| JitModuleFailureStage::BoxedFinalize)?;
    let code = backend.module.get_finalized_function(function);
    // SAFETY: `Plan::lower` declared the function with this signature. The
    // backend owns the executable allocation until all nested calls return.
    Ok(unsafe { std::mem::transmute::<*const u8, Entry>(code) })
}

fn opcode_can_call(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::Call
            | Opcode::CallSpread
            | Opcode::CallEval
            | Opcode::CallEvalSpread
            | Opcode::CallTail
            | Opcode::CallTailSpread
            | Opcode::CallTailEval
            | Opcode::CallTailEvalSpread
            | Opcode::New
            | Opcode::NewSpread
            | Opcode::SuperCall
            | Opcode::SuperCallSpread
            | Opcode::SuperCallDerived
    )
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
struct FusedRegExpCall {
    op: linear::FusedRegExpOp,
    after_pop: u32,
    after_pop_idx: usize,
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
impl FusedRegExpCall {
    fn match_at(
        operations: &[Operation],
        index: usize,
        code: &CodeBlock,
        transfer_at: &impl Fn(u32) -> Option<RegisterTransfer>,
    ) -> Option<Self> {
        // Try RegExp.prototype.exec and the String methods taking a RegExp.
        Self::match_exec(operations, index, code, transfer_at, false)
            .or_else(|| Self::match_string_method(operations, index, code, transfer_at))
            .filter(|fused| {
                // Ensure every bytecode inside the fused span flows straight through.
                (index..fused.after_pop_idx.saturating_sub(1))
                    .all(|i| operations[i].next == operations[i + 1].pc)
                    && operations
                        .get(fused.after_pop_idx)
                        .is_some_and(|op| op.pc == fused.after_pop)
            })
    }

    fn match_exec(
        operations: &[Operation],
        index: usize,
        code: &CodeBlock,
        transfer_at: &impl Fn(u32) -> Option<RegisterTransfer>,
        use_result: bool,
    ) -> Option<Self> {
        use crate::js_str;
        use crate::vm::Constant;

        let first = operations.get(index)?;
        let (re_kind, re_a, re_b, r_this, wrote_this, get_prop_idx) = match first.instruction {
            Instruction::GetName { dst, binding_index } => (
                linear::RE_BINDING,
                u32::from(binding_index),
                0u32,
                u32::from(dst),
                true,
                index + 1,
            ),
            Instruction::GetNameGlobal {
                dst,
                binding_index,
                ic_index,
            } => (
                linear::RE_GLOBAL,
                u32::from(binding_index),
                u32::from(ic_index),
                u32::from(dst),
                true,
                index + 1,
            ),
            Instruction::StoreRegexp {
                dst,
                pattern_index,
                flags_index,
            } => (
                linear::RE_LITERAL,
                u32::from(pattern_index),
                u32::from(flags_index),
                u32::from(dst),
                true,
                index + 1,
            ),
            Instruction::Move { dst, src } => (
                linear::RE_LOCAL,
                u32::from(src),
                0u32,
                u32::from(dst),
                true,
                index + 1,
            ),
            Instruction::GetPropertyByName { value, .. } => (
                linear::RE_LOCAL,
                u32::from(value),
                0u32,
                u32::from(value),
                false,
                index,
            ),
            _ => return None,
        };

        let Instruction::GetPropertyByName {
            dst: r_fn,
            value,
            ic_index,
        } = operations.get(get_prop_idx)?.instruction
        else {
            return None;
        };
        let r_fn = u32::from(r_fn);
        if u32::from(value) != r_this || r_fn == r_this {
            return None;
        }
        if code.ic.get(usize::from(ic_index))?.name != js_str!("exec") {
            return None;
        }

        let push_this = operations.get(get_prop_idx + 1)?;
        let Instruction::PushFromRegister { src: pushed_this } = push_this.instruction else {
            return None;
        };
        if u32::from(pushed_this) != r_this {
            return None;
        }
        if wrote_this && transfer_at(push_this.pc) != Some(RegisterTransfer::Stack) {
            return None;
        }

        let push_fn = operations.get(get_prop_idx + 2)?;
        let Instruction::PushFromRegister { src: pushed_fn } = push_fn.instruction else {
            return None;
        };
        if u32::from(pushed_fn) != r_fn || transfer_at(push_fn.pc) != Some(RegisterTransfer::Stack)
        {
            return None;
        }

        let arg_idx = get_prop_idx + 3;
        let (str_kind, str_a, str_b, extra_dead, call_idx) =
            match operations.get(arg_idx)?.instruction {
                Instruction::GetName {
                    dst: r_arr,
                    binding_index,
                } => {
                    let r_arr = u32::from(r_arr);
                    match operations.get(arg_idx + 1)?.instruction {
                        Instruction::GetPropertyByValue {
                            dst: r_val,
                            key,
                            receiver,
                            object,
                            ..
                        } if u32::from(receiver) == r_arr
                            && u32::from(object) == r_arr
                            && u32::from(key) != r_arr =>
                        {
                            let r_val = u32::from(r_val);
                            let key = u32::from(key);
                            if key == r_fn || (wrote_this && key == r_this) {
                                return None;
                            }
                            let push_arg = operations.get(arg_idx + 2)?;
                            let Instruction::PushFromRegister { src } = push_arg.instruction else {
                                return None;
                            };
                            if u32::from(src) != r_val
                                || transfer_at(push_arg.pc) != Some(RegisterTransfer::Stack)
                            {
                                return None;
                            }
                            (
                                linear::STR_INDEXED_BINDING,
                                u32::from(binding_index),
                                key,
                                (r_arr != r_val).then_some(r_arr),
                                arg_idx + 3,
                            )
                        }
                        Instruction::PushFromRegister { src } if u32::from(src) == r_arr => {
                            let push_arg = operations.get(arg_idx + 1)?;
                            if transfer_at(push_arg.pc) != Some(RegisterTransfer::Stack) {
                                return None;
                            }
                            (
                                linear::STR_BINDING,
                                u32::from(binding_index),
                                0,
                                None,
                                arg_idx + 2,
                            )
                        }
                        _ => return None,
                    }
                }
                Instruction::GetPropertyByValue {
                    dst: r_val,
                    key,
                    receiver,
                    object,
                    ..
                } if u32::from(receiver) == u32::from(object) => {
                    let r_val = u32::from(r_val);
                    let object = u32::from(object);
                    let key = u32::from(key);
                    if object == r_fn
                        || key == r_fn
                        || (wrote_this && (object == r_this || key == r_this))
                    {
                        return None;
                    }
                    let push_arg = operations.get(arg_idx + 1)?;
                    let Instruction::PushFromRegister { src } = push_arg.instruction else {
                        return None;
                    };
                    if u32::from(src) != r_val
                        || transfer_at(push_arg.pc) != Some(RegisterTransfer::Stack)
                    {
                        return None;
                    }
                    (linear::STR_INDEXED_LOCAL, object, key, None, arg_idx + 2)
                }
                Instruction::GetNameGlobal {
                    dst: r_val,
                    binding_index,
                    ic_index,
                } => {
                    let push_arg = operations.get(arg_idx + 1)?;
                    let Instruction::PushFromRegister { src } = push_arg.instruction else {
                        return None;
                    };
                    if u32::from(src) != u32::from(r_val)
                        || transfer_at(push_arg.pc) != Some(RegisterTransfer::Stack)
                    {
                        return None;
                    }
                    (
                        linear::STR_GLOBAL,
                        u32::from(binding_index),
                        u32::from(ic_index),
                        None,
                        arg_idx + 2,
                    )
                }
                Instruction::StoreLiteral {
                    dst: r_val,
                    index: lit_idx,
                } => {
                    if !matches!(
                        code.constants.get(usize::from(lit_idx)),
                        Some(Constant::String(_))
                    ) {
                        return None;
                    }
                    let push_arg = operations.get(arg_idx + 1)?;
                    let Instruction::PushFromRegister { src } = push_arg.instruction else {
                        return None;
                    };
                    if u32::from(src) != u32::from(r_val)
                        || transfer_at(push_arg.pc) != Some(RegisterTransfer::Stack)
                    {
                        return None;
                    }
                    (
                        linear::STR_LITERAL,
                        u32::from(lit_idx),
                        0,
                        None,
                        arg_idx + 2,
                    )
                }
                Instruction::PushFromRegister { src } => {
                    let src = u32::from(src);
                    if src == r_fn || (wrote_this && src == r_this) {
                        return None;
                    }
                    (linear::STR_LOCAL, src, 0, None, arg_idx + 1)
                }
                _ => return None,
            };

        let Instruction::Call { argument_count } = operations.get(call_idx)?.instruction else {
            return None;
        };
        if u32::from(argument_count) != 1 {
            return None;
        }
        let pop_op = operations.get(call_idx + 1)?;
        if !matches!(
            (&pop_op.instruction, use_result),
            (Instruction::Pop, false) | (Instruction::PopIntoRegister { .. }, true)
        ) {
            return None;
        }
        let after_pop_idx = call_idx + 2;
        if let Some(dead_reg) = extra_dead
            && !register_is_dead_after(operations, code, after_pop_idx, dead_reg)
        {
            return None;
        }

        Some(Self {
            op: linear::FusedRegExpOp {
                method: linear::Method::Exec,
                replacement_len: 0,
                re_kind,
                re_a,
                re_b,
                str_kind,
                str_a,
                str_b,
            },
            after_pop: pop_op.next,
            after_pop_idx,
        })
    }

    fn match_string_method(
        operations: &[Operation],
        index: usize,
        code: &CodeBlock,
        transfer_at: &impl Fn(u32) -> Option<RegisterTransfer>,
    ) -> Option<Self> {
        use crate::js_str;
        use crate::vm::Constant;

        let first = operations.get(index)?;
        let (str_kind, str_a, str_b, r_this, wrote_this, extra_dead, get_prop_idx) = match first
            .instruction
        {
            Instruction::GetName {
                dst: r_arr,
                binding_index,
            } => {
                let r_arr = u32::from(r_arr);
                match operations.get(index + 1)?.instruction {
                    Instruction::GetPropertyByValue {
                        dst: r_this,
                        key,
                        receiver,
                        object,
                        ..
                    } if u32::from(receiver) == r_arr
                        && u32::from(object) == r_arr
                        && u32::from(key) != r_arr =>
                    {
                        let r_this = u32::from(r_this);
                        (
                            linear::STR_INDEXED_BINDING,
                            u32::from(binding_index),
                            u32::from(key),
                            r_this,
                            true,
                            (r_arr != r_this).then_some(r_arr),
                            index + 2,
                        )
                    }
                    Instruction::GetPropertyByName { value, .. } if u32::from(value) == r_arr => (
                        linear::STR_BINDING,
                        u32::from(binding_index),
                        0,
                        r_arr,
                        true,
                        None,
                        index + 1,
                    ),
                    _ => return None,
                }
            }
            Instruction::GetPropertyByValue {
                dst: r_this,
                key,
                receiver,
                object,
                ..
            } if u32::from(receiver) == u32::from(object) => (
                linear::STR_INDEXED_LOCAL,
                u32::from(object),
                u32::from(key),
                u32::from(r_this),
                true,
                None,
                index + 1,
            ),
            Instruction::GetNameGlobal {
                dst: r_this,
                binding_index,
                ic_index,
            } => (
                linear::STR_GLOBAL,
                u32::from(binding_index),
                u32::from(ic_index),
                u32::from(r_this),
                true,
                None,
                index + 1,
            ),
            Instruction::StoreLiteral {
                dst: r_this,
                index: lit_idx,
            } => {
                if !matches!(
                    code.constants.get(usize::from(lit_idx)),
                    Some(Constant::String(_))
                ) {
                    return None;
                }
                (
                    linear::STR_LITERAL,
                    u32::from(lit_idx),
                    0,
                    u32::from(r_this),
                    true,
                    None,
                    index + 1,
                )
            }
            Instruction::Move { dst: r_this, src } => (
                linear::STR_LOCAL,
                u32::from(src),
                0,
                u32::from(r_this),
                true,
                None,
                index + 1,
            ),
            Instruction::GetPropertyByName { value, .. } => (
                linear::STR_LOCAL,
                u32::from(value),
                0,
                u32::from(value),
                false,
                None,
                index,
            ),
            _ => return None,
        };

        let Instruction::GetPropertyByName {
            dst: r_fn,
            value,
            ic_index,
        } = operations.get(get_prop_idx)?.instruction
        else {
            return None;
        };
        let r_fn = u32::from(r_fn);
        if u32::from(value) != r_this || r_fn == r_this {
            return None;
        }
        let name = &code.ic.get(usize::from(ic_index))?.name;
        let method = if name == &js_str!("replace") {
            linear::Method::Replace
        } else if name == &js_str!("split") {
            linear::Method::Split
        } else if name == &js_str!("match") {
            linear::Method::Match
        } else {
            return None;
        };

        let push_this = operations.get(get_prop_idx + 1)?;
        let Instruction::PushFromRegister { src: pushed_this } = push_this.instruction else {
            return None;
        };
        if u32::from(pushed_this) != r_this {
            return None;
        }
        if wrote_this && transfer_at(push_this.pc) != Some(RegisterTransfer::Stack) {
            return None;
        }

        let push_fn = operations.get(get_prop_idx + 2)?;
        let Instruction::PushFromRegister { src: pushed_fn } = push_fn.instruction else {
            return None;
        };
        if u32::from(pushed_fn) != r_fn || transfer_at(push_fn.pc) != Some(RegisterTransfer::Stack)
        {
            return None;
        }

        let arg0_idx = get_prop_idx + 3;
        let (re_kind, re_a, re_b, arg1_idx) = match operations.get(arg0_idx)?.instruction {
            Instruction::GetName {
                dst: r_pat,
                binding_index,
            } => {
                let push_pat = operations.get(arg0_idx + 1)?;
                let Instruction::PushFromRegister { src } = push_pat.instruction else {
                    return None;
                };
                if u32::from(src) != u32::from(r_pat)
                    || transfer_at(push_pat.pc) != Some(RegisterTransfer::Stack)
                {
                    return None;
                }
                (
                    linear::RE_BINDING,
                    u32::from(binding_index),
                    0,
                    arg0_idx + 2,
                )
            }
            Instruction::GetNameGlobal {
                dst: r_pat,
                binding_index,
                ic_index,
            } => {
                let push_pat = operations.get(arg0_idx + 1)?;
                let Instruction::PushFromRegister { src } = push_pat.instruction else {
                    return None;
                };
                if u32::from(src) != u32::from(r_pat)
                    || transfer_at(push_pat.pc) != Some(RegisterTransfer::Stack)
                {
                    return None;
                }
                (
                    linear::RE_GLOBAL,
                    u32::from(binding_index),
                    u32::from(ic_index),
                    arg0_idx + 2,
                )
            }
            Instruction::StoreRegexp {
                dst: r_pat,
                pattern_index,
                flags_index,
            } => {
                let push_pat = operations.get(arg0_idx + 1)?;
                let Instruction::PushFromRegister { src } = push_pat.instruction else {
                    return None;
                };
                if u32::from(src) != u32::from(r_pat)
                    || transfer_at(push_pat.pc) != Some(RegisterTransfer::Stack)
                {
                    return None;
                }
                (
                    linear::RE_LITERAL,
                    u32::from(pattern_index),
                    u32::from(flags_index),
                    arg0_idx + 2,
                )
            }
            Instruction::PushFromRegister { src } => {
                let src = u32::from(src);
                if src == r_fn
                    || (wrote_this && src == r_this)
                    || extra_dead.is_some_and(|r| r == src)
                {
                    return None;
                }
                (linear::RE_LOCAL, src, 0, arg0_idx + 1)
            }
            _ => return None,
        };

        let (call_idx, argc, replacement_len) = if method == linear::Method::Replace {
            let Instruction::StoreLiteral {
                dst: r_rep,
                index: rep_idx,
            } = operations.get(arg1_idx)?.instruction
            else {
                return None;
            };
            let Some(Constant::String(replacement)) = code.constants.get(usize::from(rep_idx))
            else {
                return None;
            };
            if replacement.contains(b'$') {
                return None;
            }
            let push_rep = operations.get(arg1_idx + 1)?;
            let Instruction::PushFromRegister { src: pushed_rep } = push_rep.instruction else {
                return None;
            };
            if u32::from(pushed_rep) != u32::from(r_rep)
                || transfer_at(push_rep.pc) != Some(RegisterTransfer::Stack)
            {
                return None;
            }

            (arg1_idx + 2, 2, replacement.len())
        } else {
            (arg1_idx, 1, 0)
        };
        let Instruction::Call { argument_count } = operations.get(call_idx)?.instruction else {
            return None;
        };
        if u32::from(argument_count) != argc {
            return None;
        }
        let pop_op = operations.get(call_idx + 1)?;
        if !matches!(pop_op.instruction, Instruction::Pop) {
            return None;
        }
        let after_pop_idx = call_idx + 2;
        if let Some(dead_reg) = extra_dead
            && !register_is_dead_after(operations, code, after_pop_idx, dead_reg)
        {
            return None;
        }

        Some(Self {
            op: linear::FusedRegExpOp {
                method,
                replacement_len,
                re_kind,
                re_a,
                re_b,
                str_kind,
                str_a,
                str_b,
            },
            after_pop: pop_op.next,
            after_pop_idx,
        })
    }
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
struct FusedRegExpLoopMatch {
    exit_pc: u32,
    loop_data: linear::FusedRegExpLoop,
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
impl FusedRegExpLoopMatch {
    /// Reduce a global exec loop to ranges when the match is only tested
    /// against null and its full-match length is added to a local number.
    /// The failed call still assigns null to the match variable.
    fn match_lengths(
        operations: &[Operation],
        index: usize,
        code: &CodeBlock,
        transfer_at: &impl Fn(u32) -> Option<RegisterTransfer>,
    ) -> Option<Self> {
        use Instruction as I;

        let call = FusedRegExpCall::match_exec(operations, index, code, transfer_at, true)?;
        let op = call.op;
        if !matches!(
            op.re_kind,
            linear::RE_LOCAL | linear::RE_BINDING | linear::RE_GLOBAL
        ) || !matches!(
            op.str_kind,
            linear::STR_LOCAL | linear::STR_BINDING | linear::STR_GLOBAL | linear::STR_LITERAL
        ) {
            return None;
        }
        let pop = call.after_pop_idx - 1;
        let end = pop + 13;
        let span = operations.get(index..end)?;
        if !span.windows(2).all(|pair| pair[0].next == pair[1].pc) {
            return None;
        }
        let tail: &[Operation; 13] = operations.get(pop..end)?.try_into().ok()?;
        let [
            I::PopIntoRegister { dst: result },
            I::Move { dst: matched, src },
            I::StoreNull { dst: null },
            I::StrictNotEq {
                dst: cond,
                lhs,
                rhs,
            },
            I::JumpIfFalse { value, address },
            I::IncrementLoopIteration,
            I::Move { dst: old, src: sum },
            I::StoreZero { dst: zero },
            I::GetPropertyByValue {
                dst: text,
                object,
                receiver,
                key,
                ..
            },
            I::GetLengthProperty {
                dst: len,
                value: string,
                ..
            },
            I::Add {
                dst: added,
                lhs: a,
                rhs: b,
            },
            I::Move {
                dst: out,
                src: total,
            },
            I::Jump { address: back },
        ] = tail.each_ref().map(|op| &op.instruction)
        else {
            return None;
        };
        if result != src
            || result != lhs
            || null != rhs
            || cond != value
            || address.as_u32() != operations.get(end)?.pc
            || matched != object
            || matched != receiver
            || key != zero
            || text != string
            || a != old
            || b != len
            || total != added
            || out != sum
            || back.as_u32() != operations[index].pc
            || matched == null
            || matched == cond
            || result == null
            || matched == old
            || matched == zero
            || old == zero
            || old == text
            || old == len
        {
            return None;
        }
        // Inputs must survive every iteration. The accumulator and match
        // binding are the only observable writes at the loop exit.
        let sum = u32::from(*sum);
        let matched = u32::from(*matched);
        let invariant = |reg| {
            (op.re_kind == linear::RE_LOCAL && op.re_a == reg)
                || (op.str_kind == linear::STR_LOCAL && op.str_a == reg)
        };
        if sum == matched || invariant(sum) || invariant(matched) {
            return None;
        }
        for ins in &span[..span.len() - 2] {
            let dst = match ins.instruction {
                I::GetName { dst, .. }
                | I::GetNameGlobal { dst, .. }
                | I::GetPropertyByName { dst, .. }
                | I::GetPropertyByValue { dst, .. }
                | I::GetLengthProperty { dst, .. }
                | I::StoreLiteral { dst, .. }
                | I::Move { dst, .. }
                | I::StoreNull { dst }
                | I::StoreZero { dst }
                | I::PopIntoRegister { dst }
                | I::Add { dst, .. }
                | I::StrictNotEq { dst, .. } => u32::from(dst),
                _ => continue,
            };
            if invariant(dst)
                || dst == sum
                || (dst != matched && !register_is_dead_after(operations, code, end, dst))
            {
                return None;
            }
        }
        Some(Self {
            exit_pc: address.as_u32(),
            loop_data: linear::FusedRegExpLoop::MatchLengths {
                op,
                sum,
                matched,
                call_pc: operations[pop - 1].pc,
            },
        })
    }

    fn match_at(
        operations: &[Operation],
        index: usize,
        code: &CodeBlock,
        transfer_at: &impl Fn(u32) -> Option<RegisterTransfer>,
        is_backward_target: bool,
    ) -> Option<Self> {
        // A counted loop jumps back to its increment, immediately before
        // the condition. Only an exec-controlled loop jumps to the call.
        let cond_op = &operations[index];
        let (lhs, rhs, inclusive) = match cond_op.instruction {
            Instruction::JumpIfNotLessThan { lhs, rhs, .. } => (lhs, rhs, false),
            Instruction::JumpIfNotLessThanOrEqual { lhs, rhs, .. } => (lhs, rhs, true),
            _ if is_backward_target => {
                return Self::match_lengths(operations, index, code, transfer_at);
            }
            _ => return None,
        };
        if index == 0 {
            return None;
        }
        let i_reg = u32::from(lhs);
        let limit_reg = u32::from(rhs);
        if limit_reg == i_reg {
            return None;
        }
        let exit_pc = *cond_op.targets.first()?;

        // Match either `let i`: `Inc(i, i)` or `var i`: `Move(t1, i); Inc(t2, t1); Move(i, t2)`.
        let (start_address, update_temps) = match operations[index - 1].instruction {
            Instruction::Inc { dst, src }
                if u32::from(dst) == i_reg
                    && u32::from(src) == i_reg
                    && operations[index - 1].next == cond_op.pc =>
            {
                (operations[index - 1].pc, None)
            }
            Instruction::Move { dst, src: t2 }
                if index >= 3
                    && u32::from(dst) == i_reg
                    && operations[index - 1].next == cond_op.pc =>
            {
                let t2 = u32::from(t2);
                let inc_op = &operations[index - 2];
                let load_op = &operations[index - 3];
                let Instruction::Inc {
                    dst: inc_dst,
                    src: t1,
                } = inc_op.instruction
                else {
                    return None;
                };
                let t1 = u32::from(t1);
                let Instruction::Move {
                    dst: load_dst,
                    src: load_src,
                } = load_op.instruction
                else {
                    return None;
                };
                if u32::from(inc_dst) != t2
                    || u32::from(load_dst) != t1
                    || u32::from(load_src) != i_reg
                    || t1 == t2
                    || t1 == i_reg
                    || t2 == i_reg
                    || t1 == limit_reg
                    || t2 == limit_reg
                    || load_op.next != inc_op.pc
                    || inc_op.next != operations[index - 1].pc
                    || !register_is_dead_after(operations, code, index, t1)
                    || !register_is_dead_after(operations, code, index, t2)
                {
                    return None;
                }
                (load_op.pc, Some([t1, t2]))
            }
            _ => return None,
        };

        let iter_op = operations.get(index + 1)?;
        if cond_op.next != iter_op.pc
            || !matches!(iter_op.instruction, Instruction::IncrementLoopIteration)
        {
            return None;
        }

        let mut ops = Vec::new();

        let mut cur = index + 2;
        if operations.get(cur)?.pc != iter_op.next {
            return None;
        }

        loop {
            let op = operations.get(cur)?;
            if let Instruction::Jump { address } = op.instruction {
                if ops.is_empty() || address.as_u32() != start_address {
                    return None;
                }
                return Some(Self {
                    exit_pc,
                    loop_data: linear::FusedRegExpLoop::Counted(linear::CountedRegExpLoop {
                        i_reg,
                        limit_reg,
                        inclusive,

                        ops: ops.into_boxed_slice(),
                    }),
                });
            }
            if ops.len() >= linear::MAX_FUSED_LOOP_OPS {
                return None;
            }
            let fused = FusedRegExpCall::match_at(operations, cur, code, transfer_at)?;

            if let Some(temps) = update_temps {
                let op = &fused.op;
                if (op.re_kind == linear::RE_LOCAL && temps.contains(&op.re_a))
                    || (matches!(op.str_kind, linear::STR_LOCAL | linear::STR_INDEXED_LOCAL)
                        && temps.contains(&op.str_a))
                    || (matches!(
                        op.str_kind,
                        linear::STR_INDEXED_BINDING | linear::STR_INDEXED_LOCAL
                    ) && temps.contains(&op.str_b))
                {
                    return None;
                }
            }
            ops.push(fused.op);
            cur = fused.after_pop_idx;
        }
    }
}

/// Conservatively proves that `reg` is not read along any control-flow path
/// reachable from `start_idx` before being overwritten or returning.
#[cfg(all(
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
fn register_is_dead_after(
    operations: &[Operation],
    code: &CodeBlock,
    start_idx: usize,
    reg: u32,
) -> bool {
    enum Effect {
        Reads,
        Overwrites,
        Unrelated,
        Unknown,
    }

    if !code.handlers.is_empty() || start_idx >= operations.len() {
        return false;
    }

    let effect_of = |instruction: &Instruction| -> Effect {
        if let Some(prim) = primitive::Primitive::from_instruction(instruction) {
            return match prim {
                primitive::Primitive::Constant(dst, _) => {
                    if u32::from(dst) == reg {
                        Effect::Overwrites
                    } else {
                        Effect::Unrelated
                    }
                }
                primitive::Primitive::Move(dst, src)
                | primitive::Primitive::Update(dst, src, _) => {
                    if u32::from(src) == reg {
                        Effect::Reads
                    } else if u32::from(dst) == reg {
                        Effect::Overwrites
                    } else {
                        Effect::Unrelated
                    }
                }
                primitive::Primitive::Binary(dst, lhs, rhs, _) => {
                    if u32::from(lhs) == reg || u32::from(rhs) == reg {
                        Effect::Reads
                    } else if u32::from(dst) == reg {
                        Effect::Overwrites
                    } else {
                        Effect::Unrelated
                    }
                }
                primitive::Primitive::IntegerBranch(lhs, rhs, _) => {
                    if u32::from(lhs) == reg || u32::from(rhs) == reg {
                        Effect::Reads
                    } else {
                        Effect::Unrelated
                    }
                }
                primitive::Primitive::BooleanBranch(value, _)
                | primitive::Primitive::NullishBranch(value, _) => {
                    if u32::from(value) == reg {
                        Effect::Reads
                    } else {
                        Effect::Unrelated
                    }
                }
            };
        }
        match *instruction {
            Instruction::GetName { dst, .. }
            | Instruction::GetNameGlobal { dst, .. }
            | Instruction::StoreLiteral { dst, .. }
            | Instruction::StoreRegexp { dst, .. }
            | Instruction::This { dst }
            | Instruction::GetArgument { dst, .. }
            | Instruction::PopIntoRegister { dst }
            | Instruction::SetRegisterFromAccumulator { dst } => {
                if u32::from(dst) == reg {
                    Effect::Overwrites
                } else {
                    Effect::Unrelated
                }
            }
            Instruction::GetPropertyByName { dst, value, .. }
            | Instruction::GetLengthProperty { dst, value, .. }
            | Instruction::GetPrivateField {
                dst, object: value, ..
            }
            | Instruction::InPrivate {
                dst, rhs: value, ..
            } => {
                if u32::from(value) == reg {
                    Effect::Reads
                } else if u32::from(dst) == reg {
                    Effect::Overwrites
                } else {
                    Effect::Unrelated
                }
            }
            Instruction::GetPropertyByNameWithThis {
                dst,
                value,
                receiver,
                ..
            } => {
                if u32::from(value) == reg || u32::from(receiver) == reg {
                    Effect::Reads
                } else if u32::from(dst) == reg {
                    Effect::Overwrites
                } else {
                    Effect::Unrelated
                }
            }
            Instruction::GetPropertyByValue {
                dst,
                key,
                receiver,
                object,
                ..
            } => {
                if u32::from(key) == reg || u32::from(receiver) == reg || u32::from(object) == reg {
                    Effect::Reads
                } else if u32::from(dst) == reg {
                    Effect::Overwrites
                } else {
                    Effect::Unrelated
                }
            }
            Instruction::PushFromRegister { src }
            | Instruction::SetAccumulator { src }
            | Instruction::SetName { src, .. }
            | Instruction::LogicalNot { value: src } => {
                if u32::from(src) == reg {
                    Effect::Reads
                } else {
                    Effect::Unrelated
                }
            }
            Instruction::SetPropertyByName { value, object, .. }
            | Instruction::SetPrivateField { value, object, .. } => {
                if u32::from(value) == reg || u32::from(object) == reg {
                    Effect::Reads
                } else {
                    Effect::Unrelated
                }
            }
            Instruction::SetPropertyByValue {
                value,
                key,
                receiver,
                object,
                ..
            } => {
                if u32::from(value) == reg
                    || u32::from(key) == reg
                    || u32::from(receiver) == reg
                    || u32::from(object) == reg
                {
                    Effect::Reads
                } else {
                    Effect::Unrelated
                }
            }
            Instruction::Pop
            | Instruction::Call { .. }
            | Instruction::New { .. }
            | Instruction::IncrementLoopIteration
            | Instruction::Jump { .. }
            | Instruction::CheckReturn
            | Instruction::Return => Effect::Unrelated,
            _ => Effect::Unknown,
        }
    };

    let mut visited = vec![false; operations.len()];
    let mut stack = vec![start_idx];
    while let Some(idx) = stack.pop() {
        if visited[idx] {
            continue;
        }
        visited[idx] = true;
        let op = &operations[idx];
        match effect_of(&op.instruction) {
            Effect::Reads | Effect::Unknown => return false,
            Effect::Overwrites => continue,
            Effect::Unrelated => {}
        }
        if matches!(op.instruction, Instruction::Return) {
            continue;
        }
        if !matches!(op.instruction, Instruction::Jump { .. }) {
            let next_idx = idx + 1;
            if next_idx < operations.len() && operations[next_idx].pc == op.next {
                stack.push(next_idx);
            } else {
                return false;
            }
        }
        for &target_pc in &op.targets {
            let Ok(target_idx) = operations.binary_search_by_key(&target_pc, |o| o.pc) else {
                return false;
            };
            stack.push(target_idx);
        }
    }
    true
}

#[cfg(test)]
mod tests;
