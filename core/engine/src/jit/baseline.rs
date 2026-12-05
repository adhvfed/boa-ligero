//! Boxed baseline lowering. Each instruction commits to the traced VM register
//! file before handing control to a runtime operation or another native block.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, StackSlotData, StackSlotKind, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Switch};
use cranelift_module::{Linkage, Module};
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

    pub(super) fn compile(
        &self,
        backend: &mut JitBackend,
        code: &CodeBlock,
        budgeted: bool,
    ) -> Result<(Entry, usize), JitModuleFailureStage> {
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
            && self.operations.iter().any(|operation| {
                matches!(operation.instruction, Instruction::IncrementLoopIteration)
            });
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
        let call_sites = (inline && backend.optimizing_calls()).then(|| {
            self.operations
                .iter()
                .filter_map(|operation| match operation.instruction {
                    Instruction::Call { argument_count } => Some(BoxedCallSite::new(
                        argument_count.into(),
                        operation.pc,
                        operation.next,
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
            let call_site = if operation.opcode == Opcode::Call {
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
                if let Instruction::Call { argument_count } | Instruction::New { argument_count } =
                    operation.instruction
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
        backend.before_module_stage(JitModuleFailureStage::BoxedDefine)?;
        backend.record_compiler_work(&context.func);
        backend
            .module
            .define_function(id, &mut context)
            .map_err(|_| JitModuleFailureStage::BoxedDefine)?;
        backend.before_module_stage(JitModuleFailureStage::BoxedCompiledCode)?;
        let code_bytes = context
            .compiled_code()
            .ok_or(JitModuleFailureStage::BoxedCompiledCode)?
            .code_buffer()
            .len();
        backend.module.clear_context(&mut context);
        backend.before_module_stage(JitModuleFailureStage::BoxedFinalize)?;
        backend
            .module
            .finalize_definitions()
            .map_err(|_| JitModuleFailureStage::BoxedFinalize)?;

        let code = backend.module.get_finalized_function(id);
        // SAFETY: the artifact has the signature declared above. The backend
        // owns the executable allocation until all nested calls have returned.
        let entry = unsafe { std::mem::transmute::<*const u8, Entry>(code) };
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        backend.property_caches.extend(property_caches);
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        if let Some(tier) = backend.optimizing.as_mut().filter(|_| !loops.is_empty()) {
            tier.loops.retain(loops);
        }
        if let Some(call_sites) = call_sites {
            backend.boxed_call_sites.push(call_sites);
        }
        Ok((entry, code_bytes))
    }
}

fn opcode_can_call(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::Call
            | Opcode::CallSpread
            | Opcode::CallEval
            | Opcode::CallEvalSpread
            | Opcode::New
            | Opcode::NewSpread
            | Opcode::SuperCall
            | Opcode::SuperCallSpread
            | Opcode::SuperCallDerived
    )
}

#[cfg(test)]
mod tests;
