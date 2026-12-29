//! Small arithmetic callbacks invoked from native array iteration. A successful
//! entry sees only the element and its index. It cannot inspect the receiver,
//! escape its arguments, throw, collect, or alter any observable state. Thus a
//! failed guard can discard the entire private output and restart at index 0.

use super::super::primitive::{Binary, Primitive, checked_integer_arithmetic};
use super::{
    CompileClock, Context, DEOPT_SENTINEL, JsObject, JsValue, MAX_CODE_BYTES, MAX_WORK,
    OrdinaryFunction, Tier, with_native_backend,
};
use crate::vm::{
    CodeBlock,
    opcode::{Instruction, InstructionIterator},
};
use cranelift_codegen::ir::{AbiParam, InstBuilder, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{Linkage, Module};

#[derive(Clone, Copy)]
pub(super) struct Kernel {
    entry: extern "C" fn(i32, i32) -> u64,
    boolean: bool,
}

impl Context {
    /// Keep the entry scoped to the live native backend. The consumer only
    /// fills an integer buffer, with no JS calls or GC points.
    pub(crate) fn with_integer_callback<R>(
        &mut self,
        callback: &JsObject,
        consume: impl FnOnce(&dyn Fn(i32, i32) -> Option<i32>, bool) -> Option<R>,
    ) -> Option<R> {
        if self.requires_exact_instruction_budget()
            || !self.allows_direct_entry()
            || self.vm.stack.len().saturating_add(5) >= self.runtime_limits().stack_size_limit()
            || self.realm().addr() != self.active_jit_realm_addr
            || !OrdinaryFunction::is_function_object(callback)
        {
            return None;
        }
        let function = callback.try_downcast_ref::<OrdinaryFunction>()?;
        let code = function.compiled_codeblock()?;
        if function.realm().addr() != self.active_jit_realm_addr
            || !code.enters_directly_after_short_method()
            || !code.handlers.is_empty()
        {
            return None;
        }
        let loop_limit = self.runtime_limits().loop_iteration_limit();
        let initial_loop_budget = if loop_limit == u64::MAX {
            u64::MAX
        } else {
            loop_limit.saturating_sub(self.vm.frame().loop_iteration_count)
        };
        let has_checkpoints = self.requires_execution_checkpoints();
        with_native_backend(self, |ctx, backend| {
            if backend.should_drop() {
                return None;
            }
            let can_compile = backend.compilation_suppression_reason().is_none();
            let tier = backend.optimizing.as_mut()?;
            let kernel = if let Some(entry) = tier.callbacks.get(&code.debug_id) {
                (*entry)?
            } else {
                if !can_compile
                    || tier.callbacks.len() >= 64
                    || tier.work >= MAX_WORK
                    || tier.code_bytes >= MAX_CODE_BYTES
                {
                    return None;
                }
                let clock = CompileClock::start();
                let entry = compile(tier, code);
                Tier::record_compile_time(&mut tier.stats, clock);
                tier.callbacks.insert(code.debug_id, entry);
                entry?
            };
            if !has_checkpoints && loop_limit == u64::MAX {
                return consume(
                    &|x, i| {
                        let bits = (kernel.entry)(x, i);
                        (bits != DEOPT_SENTINEL).then_some(bits as i32)
                    },
                    kernel.boolean,
                );
            }
            let loop_remaining = std::cell::Cell::new(initial_loop_budget);
            let result = if has_checkpoints {
                let countdown = std::cell::Cell::new(ctx.preemption_countdown.max(0));
                let out = {
                    let ctx_cell = std::cell::RefCell::new(&mut *ctx);
                    consume(
                        &|x, i| {
                            if loop_limit != u64::MAX {
                                let rem = loop_remaining.get();
                                if rem == 0 {
                                    return None;
                                }
                                loop_remaining.set(rem - 1);
                            }
                            let left = countdown.get();
                            if left <= 0 {
                                let mut ctx = ctx_cell.borrow_mut();
                                ctx.preemption_countdown = 0;
                                if ctx.check_jit_preemption().is_err() {
                                    return None;
                                }
                                countdown.set(ctx.preemption_countdown - 1);
                            } else {
                                countdown.set(left - 1);
                            }
                            let bits = (kernel.entry)(x, i);
                            (bits != DEOPT_SENTINEL).then_some(bits as i32)
                        },
                        kernel.boolean,
                    )
                };
                ctx.preemption_countdown = countdown.get();
                out
            } else {
                consume(
                    &|x, i| {
                        let rem = loop_remaining.get();
                        if rem == 0 {
                            return None;
                        }
                        loop_remaining.set(rem - 1);
                        let bits = (kernel.entry)(x, i);
                        (bits != DEOPT_SENTINEL).then_some(bits as i32)
                    },
                    kernel.boolean,
                )
            };
            if result.is_some() && loop_limit != u64::MAX {
                let consumed = initial_loop_budget - loop_remaining.get();
                if consumed != 0 {
                    ctx.consume_loop_iterations(consumed).ok()?;
                }
            }
            result
        })?
    }
}

fn compile(tier: &mut Tier, code: &CodeBlock) -> Option<Kernel> {
    if code.register_count > 32 {
        return None;
    }
    let mut ctx = tier.module.make_context();
    ctx.func
        .signature
        .params
        .extend([AbiParam::new(types::I32); 2]);
    ctx.func.signature.returns.push(AbiParam::new(types::I64));
    let mut frontend = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut frontend);
    let start = b.create_block();
    b.append_block_params_for_function_params(start);
    b.switch_to_block(start);
    let miss = b.create_block();
    b.set_cold_block(miss);
    let mut regs = [None; 32];
    let mut acc = None;
    let mut result = None;
    for (_, _, op) in InstructionIterator::new(&code.bytecode).take(32) {
        let (dst, value) = match op {
            Instruction::GetArgument { dst, index } => (
                dst,
                (*b.block_params(start).get(usize::from(index))?, false),
            ),
            Instruction::SetAccumulator { src } => {
                acc = regs[usize::from(src)];
                continue;
            }
            Instruction::SetRegisterFromAccumulator { dst } => (dst, acc?),
            // The builtin performs Call, never Construct. CheckReturn only
            // changes the result or throws for constructor frames.
            Instruction::CheckReturn => continue,
            Instruction::Return => {
                result = acc;
                break;
            }
            _ => match Primitive::from_instruction(&op)? {
                Primitive::Constant(dst, bits)
                    if bits & JsValue::JIT_KIND_MASK == JsValue::JIT_INT32_TAG =>
                {
                    (
                        dst,
                        (b.ins().iconst(types::I32, i64::from(bits as i32)), false),
                    )
                }
                Primitive::Move(dst, src) => (dst, regs[usize::from(src)]?),
                Primitive::Binary(dst, left, right, op) => {
                    let (lhs, false) = regs[usize::from(left)]? else {
                        return None;
                    };
                    let (rhs, false) = regs[usize::from(right)]? else {
                        return None;
                    };
                    let value = match op {
                        Binary::Add | Binary::Sub | Binary::Mul => {
                            let (value, overflow) =
                                checked_integer_arithmetic(&mut b, op, lhs, rhs);
                            let next = b.create_block();
                            b.ins().brif(overflow, miss, &[], next, &[]);
                            b.switch_to_block(next);
                            value
                        }
                        Binary::And => b.ins().band(lhs, rhs),
                        Binary::Or => b.ins().bor(lhs, rhs),
                        Binary::Xor => b.ins().bxor(lhs, rhs),
                        Binary::ShiftLeft => b.ins().ishl(lhs, rhs),
                        Binary::ShiftRight => b.ins().sshr(lhs, rhs),
                        Binary::Compare(cc) => b.ins().icmp(cc, lhs, rhs),
                        Binary::UnsignedShiftRight | Binary::Div => return None,
                    };
                    (dst, (value, matches!(op, Binary::Compare(_))))
                }
                _ => return None,
            },
        };
        regs[usize::from(dst)] = Some(value);
    }
    let (result, boolean) = result?;
    let output = b.ins().uextend(types::I64, result);
    b.ins().return_(&[output]);
    b.switch_to_block(miss);
    let fail = b.ins().iconst(types::I64, DEOPT_SENTINEL.cast_signed());
    b.ins().return_(&[fail]);
    b.seal_all_blocks();
    b.finalize();
    tier.work += ctx.func.dfg.num_insts();
    let name = format!("integer_callback_{}", tier.serial);
    tier.serial += 1;
    let module = &mut tier.module;
    let published = (|| {
        let id = module
            .declare_function(&name, Linkage::Local, &ctx.func.signature)
            .ok()?;
        module.define_function(id, &mut ctx).ok()?;
        let size = ctx.compiled_code()?.code_buffer().len();
        module.finalize_definitions().ok()?;
        Some((module.get_finalized_function(id), size))
    })();
    let Some((ptr, size)) = published else {
        // A partially defined function cannot be rolled back. As for graph
        // artifacts, keep prior entries alive and stop creating new ones.
        tier.work = MAX_WORK;
        return None;
    };
    tier.code_bytes += size;
    // SAFETY: The signature above uses the host calling convention, two
    // i32 parameters and one i64 result. Only the owning tier uses the entry.
    let entry = unsafe { std::mem::transmute::<*const u8, extern "C" fn(i32, i32) -> u64>(ptr) };
    Some(Kernel { entry, boolean })
}
