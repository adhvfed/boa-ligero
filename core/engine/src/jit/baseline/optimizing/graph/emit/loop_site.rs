//! Emits the entry into a compiled loop.

use super::*;

impl Emitter<'_, '_> {
    pub(super) fn emit_loop_site(
        &mut self,
        frame: &Frame<'_>,
        site: &runtime::loops::Site,
        callers: &[&Snapshot],
    ) {
        let interpret = self.builder.create_block();
        let fast_call = self.builder.create_block();
        let check_countdown = self.builder.create_block();
        let slow_attempt = self.builder.create_block();
        let slow_call = self.builder.create_block();
        let reloaded = self.builder.create_block();
        self.builder.append_block_param(reloaded, types::I32);
        self.builder.append_block_param(slow_call, WORD);
        self.builder.append_block_param(slow_call, WORD);

        let fast_slot = self.word(site.fast_entry_ptr() as usize);
        let fast_entry = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), fast_slot, 0);
        let regs_slot = frame
            .loop_regs
            .expect("loop_regs allocated whenever loop_sites is non-empty");
        let spill_mask = site.spill_registers();
        let receiver = frame.input(self.builder, 0).expect("receiver input");
        let callee = frame.inputs[1];
        let meta_slot = self.stack(2 * size_of::<NativeValue>());
        let receiver_owner = self.builder.ins().stack_addr(WORD, meta_slot, 0);
        let callee_owner =
            self.builder
                .ins()
                .stack_addr(WORD, meta_slot, size_of::<NativeValue>() as i32);
        self.builder.ins().stack_store(receiver.bits, meta_slot, 0);
        self.builder
            .ins()
            .stack_store(callee.bits, meta_slot, size_of::<NativeValue>() as i32);
        self.builder
            .ins()
            .brif(fast_entry, fast_call, &[], check_countdown, &[]);

        // Hot path: direct Cranelift fast-entry when a compiled kernel is active.
        self.builder.switch_to_block(fast_call);
        let fast_regs_ptr = self.builder.ins().stack_addr(WORD, regs_slot, 0);
        for (index, slot) in frame.registers.iter().enumerate() {
            if spill_mask & (1_u64 << index) != 0 {
                slot.get_pair(self.builder)
                    .store(self.builder, fast_regs_ptr, index);
            }
        }
        let fast_iters_ptr = if let Some(loop_iterations) = frame.loop_iterations {
            let iters_slot = frame
                .loop_iters_slot
                .expect("loop_iters_slot allocated when loop_iterations exists");
            let ptr = self.builder.ins().stack_addr(WORD, iters_slot, 0);
            let current = self.builder.use_var(loop_iterations);
            self.builder
                .ins()
                .store(MemFlags::trusted(), current, ptr, 0);
            ptr
        } else {
            self.word(0)
        };
        self.object_roots_emitted = self.object_roots_emitted.wrapping_add(1);
        self.owned_roots_emitted = self.owned_roots_emitted.wrapping_add(1);
        let fast_call_inst = self.builder.ins().call_indirect(
            self.signatures.fast_loop,
            fast_entry,
            &[
                self.activation,
                fast_regs_ptr,
                receiver.bits,
                receiver_owner,
                callee_owner,
                fast_iters_ptr,
            ],
        );
        let fast_resume = self.builder.inst_results(fast_call_inst)[0];
        let fast_miss = self.builder.create_block();
        self.builder.set_cold_block(fast_miss);
        self.builder
            .ins()
            .brif(fast_resume, reloaded, &[fast_resume.into()], fast_miss, &[]);

        // Fast-entry guard miss: clear countdown and fall through to
        // `enter_optimized_loop` reusing the already-spilled `loop_regs`.
        self.builder.switch_to_block(fast_miss);
        let counter_miss = self.word(site.countdown_ptr() as usize);
        let zero_i32 = self.builder.ins().iconst(types::I32, 0);
        self.builder
            .ins()
            .store(MemFlags::trusted(), zero_i32, counter_miss, 0);
        self.builder
            .ins()
            .jump(slow_call, &[fast_regs_ptr.into(), fast_iters_ptr.into()]);

        // Initial/delayed path: countdown before attempting compilation or entry.
        self.builder.switch_to_block(check_countdown);
        let counter = self.word(site.countdown_ptr() as usize);
        let remaining = self
            .builder
            .ins()
            .load(types::I32, MemFlags::trusted(), counter, 0);
        let remaining = self.builder.ins().iadd_imm(remaining, -1);
        self.builder
            .ins()
            .store(MemFlags::trusted(), remaining, counter, 0);
        self.builder
            .ins()
            .brif(remaining, interpret, &[], slow_attempt, &[]);

        self.builder.switch_to_block(slow_attempt);
        let slow_regs_ptr = self.builder.ins().stack_addr(WORD, regs_slot, 0);
        for (index, slot) in frame.registers.iter().enumerate() {
            if spill_mask & (1_u64 << index) != 0 {
                slot.get_pair(self.builder)
                    .store(self.builder, slow_regs_ptr, index);
            }
        }
        let slow_iters_ptr = if let Some(loop_iterations) = frame.loop_iterations {
            let iters_slot = frame
                .loop_iters_slot
                .expect("loop_iters_slot allocated when loop_iterations exists");
            let ptr = self.builder.ins().stack_addr(WORD, iters_slot, 0);
            let current = self.builder.use_var(loop_iterations);
            self.builder
                .ins()
                .store(MemFlags::trusted(), current, ptr, 0);
            ptr
        } else {
            self.word(0)
        };
        self.builder
            .ins()
            .jump(slow_call, &[slow_regs_ptr.into(), slow_iters_ptr.into()]);

        self.builder.switch_to_block(slow_call);
        let slow_params = self.builder.block_params(slow_call);
        let regs_ptr = slow_params[0];
        let iters_ptr = slow_params[1];
        let site_ptr = self.word(std::ptr::from_ref(site) as usize);
        let function_ptr = self.word(std::ptr::from_ref(frame.function.as_ref()) as usize);
        let slow_resume = self.helper(
            self.signatures.enter_loop,
            runtime::loops::enter_optimized_loop as *const () as usize,
            &[
                self.activation,
                site_ptr,
                function_ptr,
                regs_ptr,
                receiver.bits,
                receiver_owner,
                callee_owner,
                iters_ptr,
            ],
        );
        self.builder
            .ins()
            .brif(slow_resume, reloaded, &[slow_resume.into()], interpret, &[]);

        self.builder.switch_to_block(reloaded);
        let may_mutate = site.may_mutate_const_deps();
        if may_mutate {
            self.clobber();
        } else {
            self.clobber_local();
        }
        let resume = self.builder.block_params(reloaded)[0];
        let reload_regs_ptr = self.builder.ins().stack_addr(WORD, regs_slot, 0);
        if let Some(loop_iterations) = frame.loop_iterations {
            let iters_slot = frame
                .loop_iters_slot
                .expect("loop_iters_slot allocated when loop_iterations exists");
            let reload_iters_ptr = self.builder.ins().stack_addr(WORD, iters_slot, 0);
            let updated = self
                .builder
                .ins()
                .load(WORD, MemFlags::trusted(), reload_iters_ptr, 0);
            self.builder.def_var(loop_iterations, updated);
        }
        let written_mask = site.written_registers();
        let op_count = site.operation_pcs().count();
        let exit_count = site.exit_pcs().count();
        let mut dispatch = Switch::new();
        for (index, pc) in site.operation_pcs().enumerate().skip(1) {
            dispatch.set_entry((index + 1) as u128, frame.blocks[&pc]);
        }
        for (index, pc) in site.exit_pcs().enumerate() {
            dispatch.set_entry((op_count + index + 1) as u128, frame.blocks[&pc]);
        }
        let preempt_base = op_count + exit_count + 1;
        for (index, pc) in site.operation_pcs().chain(site.exit_pcs()).enumerate() {
            dispatch.set_entry((preempt_base + index) as u128, frame.misses[&pc]);
        }
        if let Some(first_exit) = site.exit_pcs().next()
            && let Some(normal_mask) = site.normal_exit_written_registers()
        {
            let fast_exit = self.builder.create_block();
            let slow_dispatch = self.builder.create_block();
            self.builder.set_cold_block(slow_dispatch);
            let normal_exit =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, resume, (op_count + 1) as i64);
            self.builder
                .ins()
                .brif(normal_exit, fast_exit, &[], slow_dispatch, &[]);

            self.builder.switch_to_block(fast_exit);
            for (index, slot) in frame.registers.iter().enumerate() {
                if normal_mask & (1_u64 << index) != 0 {
                    let value = Pair::load(self.builder, reload_regs_ptr, index);
                    slot.set_pair(self.builder, value);
                }
            }
            if may_mutate {
                self.emit_field_rep_check_point(frame.misses[&first_exit], &FieldRepDirty::Any);
                self.emit_const_deps_check_point(frame.misses[&first_exit]);
            }
            self.builder.ins().jump(frame.blocks[&first_exit], &[]);

            self.builder.switch_to_block(slow_dispatch);
        }
        for (index, slot) in frame.registers.iter().enumerate() {
            if written_mask & (1_u64 << index) != 0 {
                let value = Pair::load(self.builder, reload_regs_ptr, index);
                slot.set_pair(self.builder, value);
            }
        }
        if site.has_calls() {
            let deopt_block = self.builder.create_block();
            let switch_block = self.builder.create_block();
            self.builder.set_cold_block(deopt_block);
            let is_deopt = self.builder.ins().icmp_imm(
                IntCC::Equal,
                resume,
                i64::from(runtime::loops::DEOPT_RESUME_CODE.cast_signed()),
            );
            self.builder
                .ins()
                .brif(is_deopt, deopt_block, &[], switch_block, &[]);

            self.builder.switch_to_block(deopt_block);
            let mut state = Vec::with_capacity(frame.registers.len() + 1);
            state.extend(
                frame
                    .registers
                    .iter()
                    .map(|slot| Some(slot.snapshot_value(self.builder))),
            );
            state.push(Some(SnapshotValue::Concrete(
                frame.accumulator.get(self.builder),
            )));
            let snapshot = Snapshot {
                function: std::ptr::from_ref::<Function>(&**frame.function),
                inputs: frame.input_ptr.map_or_else(
                    || {
                        SnapshotInputs::Ssa(
                            frame
                                .inputs
                                .iter()
                                .copied()
                                .map(SnapshotValue::Concrete)
                                .collect(),
                        )
                    },
                    SnapshotInputs::Stack,
                ),
                pc: site.header,
                operands: 0,
                has_loop_count: frame.function.plan.has_loop_count,
                loop_iterations: frame
                    .loop_iterations
                    .map(|count| self.builder.use_var(count)),
                live_registers: u64::MAX,
                state,
                is_construct: frame.is_construct,
            };
            let mut materialized = FxHashMap::default();
            self.emit_capture::<true>(&snapshot, &mut materialized);
            for caller in callers.iter().rev().copied() {
                self.capture_frame(caller, &mut materialized);
            }
            self.emit_drop_lazy_vm_env_if_active(frame, true);
            self.failed();

            self.builder.switch_to_block(switch_block);
        }
        let deopt_dispatch = self.builder.create_block();
        self.builder.set_cold_block(deopt_dispatch);
        if may_mutate {
            self.emit_field_rep_check_point(deopt_dispatch, &FieldRepDirty::Any);
            self.emit_const_deps_check_point(deopt_dispatch);
        }
        dispatch.emit(self.builder, resume, interpret);

        self.builder.switch_to_block(deopt_dispatch);
        let mut miss_dispatch = Switch::new();
        for (index, pc) in site.operation_pcs().enumerate().skip(1) {
            miss_dispatch.set_entry((index + 1) as u128, frame.misses[&pc]);
        }
        for (index, pc) in site.exit_pcs().enumerate() {
            miss_dispatch.set_entry((op_count + index + 1) as u128, frame.misses[&pc]);
        }
        for (index, pc) in site.operation_pcs().chain(site.exit_pcs()).enumerate() {
            miss_dispatch.set_entry((preempt_base + index) as u128, frame.misses[&pc]);
        }
        miss_dispatch.emit(self.builder, resume, frame.misses[&site.header]);

        self.builder.switch_to_block(interpret);
    }
}
