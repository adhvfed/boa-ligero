//! Branches, runtime calls, and leaving back to the interpreter.

use super::*;

impl Emitter<'_, '_> {
    pub(super) fn emit_branch_with_edges(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        condition: Value,
        target_pc: u32,
        fallthrough_pc: u32,
        miss: Block,
    ) {
        let target_block = frame.blocks[&target_pc];
        let fallthrough_block = frame.blocks[&fallthrough_pc];
        let has_target_edge = frame.virtual_edges.contains_key(&(op_index, target_pc));
        let has_fall_edge = frame
            .virtual_edges
            .contains_key(&(op_index, fallthrough_pc));
        if !has_target_edge && !has_fall_edge {
            self.builder
                .ins()
                .brif(condition, target_block, &[], fallthrough_block, &[]);
            return;
        }
        let then_dst = if has_target_edge {
            self.builder.create_block()
        } else {
            target_block
        };
        let else_dst = if has_fall_edge {
            self.builder.create_block()
        } else {
            fallthrough_block
        };
        self.builder
            .ins()
            .brif(condition, then_dst, &[], else_dst, &[]);
        if has_target_edge {
            self.builder.switch_to_block(then_dst);
            self.emit_edge_actions(frame, op_index, target_pc, miss);
            self.builder.ins().jump(target_block, &[]);
        }
        if has_fall_edge {
            self.builder.switch_to_block(else_dst);
            self.emit_edge_actions(frame, op_index, fallthrough_pc, miss);
            self.builder.ins().jump(fallthrough_block, &[]);
        }
    }

    pub(super) fn emit_miss(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        callers: &[&Snapshot],
    ) {
        use Step as S;
        let miss = frame.misses[&op.pc];
        self.builder.seal_block(miss);
        self.builder.switch_to_block(miss);
        if self.builder.is_unreachable() {
            return;
        }
        // Variables may already have been assigned on the hit path. Forward
        // guarded branches flow from the blocks before those assignments.
        let snapshot = frame.snapshot(self.builder, op_index, op.pc, op.depth);
        if self.profiling
            && let S::Call(argc) = op.step
            && !frame.selected.virtual_closures.contains_key(&op.pc)
            && !frame.selected.vclosure_tail_calls.contains_key(&op.pc)
        {
            let callee = frame.operands[op.depth - argc - 1].get(self.builder);
            self.invoke(
                self.signatures.boundary,
                runtime::profile_boundary as *const () as usize,
                &[self.activation, callee.bits],
            );
        }
        if !callers.is_empty() {
            self.event(3);
        }
        self.capture_exit_for_frame(frame, op.pc, &snapshot);
    }

    pub(super) fn runtime_call(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        argc: usize,
        helper: usize,
        miss: Block,
    ) {
        self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
        self.dependencies
            .boundary_sites
            .push((frame.function.code().debug_id, op.pc));
        let undefined = self.immediate(JsValue::undefined().jit_bits());
        let snapshot = frame.snapshot(self.builder, op_index, op.pc, op.depth);
        let mut materialized = FxHashMap::default();
        let fast_cache = if helper == runtime::call_boundary::<false> as *const () as usize {
            let cache = Box::new(FastCallCache::default());
            let ptr = std::ptr::from_ref(cache.as_ref()) as usize;
            self.dependencies.fast_call_caches.push(cache);
            ptr
        } else {
            0
        };
        let record = self.spill_frame(&snapshot, false, &mut materialized, fast_cache);
        let next_pc = self.word(op.next as usize);
        self.builder.ins().store(
            MemFlags::trusted(),
            next_pc,
            record,
            offset_of!(SavedFrame, next_pc) as i32,
        );
        let first = op.depth - argc - 2;
        let callee = frame.operands[first + 1].get(self.builder);
        let argc = self.word(argc);
        let result = self.call_result.values(self.builder, 1);
        let saved_remaining = self.subtract_remaining_stack(frame.function.frame_stack());
        let status = self.helper(
            self.signatures.runtime_call,
            helper,
            &[self.activation, record, callee.bits, argc, result],
        );
        self.restore_remaining_stack(saved_remaining);
        self.require_nonzero(status, miss);
        let returned = self.builder.create_block();
        let finished = self.builder.create_block();
        self.builder.set_cold_block(finished);
        let success = self.builder.ins().icmp_imm(
            IntCC::Equal,
            status,
            runtime::BoundaryStatus::Returned as i64,
        );
        self.builder
            .ins()
            .brif(success, returned, &[], finished, &[]);
        self.builder.switch_to_block(finished);
        let callee_exit = self.builder.create_block();
        let other_status = self.builder.create_block();
        let is_callee_exit = self.builder.ins().icmp_imm(
            IntCC::Equal,
            status,
            runtime::BoundaryStatus::CalleeExit as i64,
        );
        self.builder
            .ins()
            .brif(is_callee_exit, callee_exit, &[], other_status, &[]);
        self.builder.switch_to_block(callee_exit);
        let after = frame.snapshot(self.builder, op_index, op.next, first);
        // What this exit creates does not exist in the other exits.
        self.capture_frame(&after, &mut materialized.clone());
        self.emit_drop_lazy_vm_env_if_active(frame, true);
        self.failed();
        self.builder.switch_to_block(other_status);
        let restore = self.builder.create_block();
        let stop = self.builder.create_block();
        let changed_limits = self.builder.ins().icmp_imm(
            IntCC::Equal,
            status,
            runtime::BoundaryStatus::Resume as i64,
        );
        self.builder
            .ins()
            .brif(changed_limits, restore, &[], stop, &[]);
        self.builder.switch_to_block(restore);
        let record = self.spill_frame(&snapshot, true, &mut materialized, 0);
        self.invoke(
            self.signatures.restore_boundary,
            runtime::restore_boundary_registers as *const () as usize,
            &[self.activation, record],
        );
        self.builder.ins().jump(stop, &[]);
        self.builder.switch_to_block(stop);
        self.emit_drop_lazy_vm_env_if_active(frame, true);
        self.failed();
        self.builder.switch_to_block(returned);
        let value = Pair::load(self.builder, result, 0);
        frame.operands[first].set(self.builder, value);
        frame.accumulator.set(self.builder, undefined);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn runtime_property_get(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        dst: crate::vm::opcode::RegisterOperand,
        receiver: Pair,
        ic_index: usize,
        miss: Block,
    ) -> Pair {
        self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
        let snapshot = frame.snapshot(self.builder, op_index, op.pc, op.depth);
        let mut materialized = FxHashMap::default();
        let record = self.spill_frame(&snapshot, false, &mut materialized, 0);
        let next_pc = self.word(op.next as usize);
        self.builder.ins().store(
            MemFlags::trusted(),
            next_pc,
            record,
            offset_of!(SavedFrame, next_pc) as i32,
        );
        let ic_and_dst = self.word((usize::from(dst) << 32) | (ic_index & 0xFFFF_FFFF));
        let result = self.call_result.values(self.builder, 1);
        let saved_remaining = self.subtract_remaining_stack(frame.function.frame_stack());
        let status = self.helper(
            self.signatures.runtime_call,
            runtime::property_get_boundary as *const () as usize,
            &[self.activation, record, receiver.bits, ic_and_dst, result],
        );
        self.restore_remaining_stack(saved_remaining);
        self.require_nonzero(status, miss);
        let returned = self.builder.create_block();
        let finished = self.builder.create_block();
        self.builder.set_cold_block(finished);
        let success = self.builder.ins().icmp_imm(
            IntCC::Equal,
            status,
            runtime::BoundaryStatus::Returned as i64,
        );
        self.builder
            .ins()
            .brif(success, returned, &[], finished, &[]);
        self.builder.switch_to_block(finished);
        let restore = self.builder.create_block();
        let stop = self.builder.create_block();
        let should_restore = self.builder.ins().icmp_imm(
            IntCC::Equal,
            status,
            runtime::BoundaryStatus::Resume as i64,
        );
        self.builder
            .ins()
            .brif(should_restore, restore, &[], stop, &[]);
        self.builder.switch_to_block(restore);
        let record = self.spill_frame(&snapshot, true, &mut materialized, 0);
        self.invoke(
            self.signatures.restore_boundary,
            runtime::restore_boundary_registers as *const () as usize,
            &[self.activation, record],
        );
        self.builder.ins().jump(stop, &[]);
        self.builder.switch_to_block(stop);
        self.emit_drop_lazy_vm_env_if_active(frame, true);
        self.failed();
        self.builder.switch_to_block(returned);
        Pair::load(self.builder, result, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn runtime_property_set(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        target: Pair,
        value: Pair,
        ic_index: usize,
        miss: Block,
    ) {
        self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
        let snapshot = frame.snapshot(self.builder, op_index, op.pc, op.depth);
        let mut materialized = FxHashMap::default();
        let record = self.spill_frame(&snapshot, false, &mut materialized, 0);
        let next_pc = self.word(op.next as usize);
        self.builder.ins().store(
            MemFlags::trusted(),
            next_pc,
            record,
            offset_of!(SavedFrame, next_pc) as i32,
        );
        let ic_word = self.word(ic_index);
        let saved_remaining = self.subtract_remaining_stack(frame.function.frame_stack());
        let status = self.helper(
            self.signatures.runtime_call,
            runtime::property_set_boundary as *const () as usize,
            &[self.activation, record, target.bits, value.bits, ic_word],
        );
        self.restore_remaining_stack(saved_remaining);
        self.require_nonzero(status, miss);
        let returned = self.builder.create_block();
        let finished = self.builder.create_block();
        self.builder.set_cold_block(finished);
        let success = self.builder.ins().icmp_imm(
            IntCC::Equal,
            status,
            runtime::BoundaryStatus::Returned as i64,
        );
        self.builder
            .ins()
            .brif(success, returned, &[], finished, &[]);
        self.builder.switch_to_block(finished);
        let restore = self.builder.create_block();
        let stop = self.builder.create_block();
        let should_restore = self.builder.ins().icmp_imm(
            IntCC::Equal,
            status,
            runtime::BoundaryStatus::Resume as i64,
        );
        self.builder
            .ins()
            .brif(should_restore, restore, &[], stop, &[]);
        self.builder.switch_to_block(restore);
        let record = self.spill_frame(&snapshot, true, &mut materialized, 0);
        self.invoke(
            self.signatures.restore_boundary,
            runtime::restore_boundary_registers as *const () as usize,
            &[self.activation, record],
        );
        self.builder.ins().jump(stop, &[]);
        self.builder.switch_to_block(stop);
        self.emit_drop_lazy_vm_env_if_active(frame, true);
        self.failed();
        self.builder.switch_to_block(returned);
    }

    pub(super) fn emit_materialize_vclosure_chain(&mut self, skip_last_lazy_env: bool) {
        if self.vclosure_frames.is_empty() {
            return;
        }
        let frames = self.vclosure_frames.clone();
        let last_idx = frames.len() - 1;
        for (idx, vf) in frames.iter().enumerate() {
            let skip_env = idx == last_idx && skip_last_lazy_env;
            if !skip_env && let Some(ref lazy) = vf.lazy_vm_env {
                if let Some(vc_id) = vf.vclosure_id {
                    let def = self.vclosure_defs[&vc_id];
                    let mat_ptr = self
                        .builder
                        .ins()
                        .stack_addr(WORD, def.materialized_slot, 0);
                    let callee_pair = Pair::load(self.builder, mat_ptr, 0);
                    let args_ptr = self.builder.ins().stack_addr(WORD, lazy.args_slot, 0);
                    callee_pair.store(self.builder, args_ptr, 1);
                }
                let init_mask = self.builder.use_var(lazy.init_mask);
                self.builder.ins().stack_store(
                    init_mask,
                    lazy.args_slot,
                    offset_of!(LazyEnvArgs, init_mask) as i32,
                );
                let args_ptr = self.builder.ins().stack_addr(WORD, lazy.args_slot, 0);
                let env_ptr = self.builder.ins().stack_addr(WORD, lazy.env_slot, 0);
                let func_ptr = self.word(vf.function_ptr);
                self.invoke(
                    self.signatures.materialize_lazy_vm_env,
                    materialize_lazy_vm_env as *const () as usize,
                    &[self.activation, func_ptr, env_ptr, args_ptr],
                );
            }
            for &vc_id in &vf.defined_vclosures {
                let def = self.vclosure_defs[&vc_id];
                let defined = self.builder.use_var(def.defined_var);
                let mat_ptr = self
                    .builder
                    .ins()
                    .stack_addr(WORD, def.materialized_slot, 0);
                let existing_bits = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    mat_ptr,
                    offset_of!(NativeValue, bits) as i32,
                );
                let not_mat = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    existing_bits,
                    JsValue::undefined().jit_bits() as i64,
                );
                let def_nz = self.builder.ins().icmp_imm(IntCC::NotEqual, defined, 0);
                let need_mat = self.builder.ins().band(def_nz, not_mat);
                let mat_block = self.builder.create_block();
                self.builder.set_cold_block(mat_block);
                let done_block = self.builder.create_block();
                self.builder.set_cold_block(done_block);
                self.builder
                    .ins()
                    .brif(need_mat, mat_block, &[], done_block, &[]);

                self.builder.switch_to_block(mat_block);
                let own_binding = if let Some(bidx) = def.own_binding_index {
                    let stored = self.builder.use_var(def.stored_var);
                    let bidx_val = self.builder.ins().iconst(types::I32, i64::from(bidx));
                    let none_val = self.builder.ins().iconst(types::I32, i64::from(u32::MAX));
                    self.builder.ins().select(stored, bidx_val, none_val)
                } else {
                    self.builder.ins().iconst(types::I32, i64::from(u32::MAX))
                };
                let fn_ptr = self.word(def.defining_function_ptr);
                let fn_idx = self.word(def.fn_index);
                let owner = self.helper(
                    self.signatures.materialize_virtual_closure,
                    materialize_virtual_closure as *const () as usize,
                    &[
                        self.activation,
                        fn_ptr,
                        fn_idx,
                        vf.captured_callee.bits,
                        own_binding,
                    ],
                );
                let pair = self.root_value(owner);
                pair.store(self.builder, mat_ptr, 0);
                self.builder.ins().jump(done_block, &[]);

                self.builder.switch_to_block(done_block);
            }
        }
    }

    // Both a callee exit and a guard miss on an elided method arm can
    // capture this frame directly, bypassing the literal's normal miss edge.
    fn deferred_exit_snapshot(&mut self, frame: &Frame<'_>, saved: &Snapshot) -> Option<Snapshot> {
        let def = self.deferred_literal_exit?;
        if def.frame_ptr != std::ptr::from_ref(frame) as usize
            || def.function_ptr != saved.function as usize
            || !saved
                .state
                .get(def.obj_reg as usize)
                .is_some_and(Option::is_some)
        {
            return None;
        }
        let bits = self.materialize_deferred_exit(def);
        let mut patched = saved.clone();
        patched.state[def.obj_reg as usize] = Some(SnapshotValue::Concrete(Pair { bits }));
        Some(patched)
    }

    pub(super) fn capture_exit_for_frame(
        &mut self,
        frame: &Frame<'_>,
        pc: u32,
        snapshot: &Snapshot,
    ) {
        let patched = self.deferred_exit_snapshot(frame, snapshot);
        let snapshot = patched.as_ref().unwrap_or(snapshot);
        let has_vclosure_chain = !self.vclosure_frames.is_empty();
        if has_vclosure_chain {
            let skip_last_lazy_env = pc == 0 && frame.vclosure_frame_pushed;
            self.emit_materialize_vclosure_chain(skip_last_lazy_env);
        }
        if frame.lazy_vm_env.is_some() {
            if pc != 0 && !has_vclosure_chain {
                self.emit_ensure_lazy_vm_env_materialized(frame, false, false);
            }
            let mut materialized = FxHashMap::default();
            self.capture_frame(snapshot, &mut materialized);
            if pc != 0 {
                self.emit_drop_lazy_vm_env_if_active(frame, true);
            }
            self.finish_exit(frame.caller_exit, &mut materialized);
        } else {
            self.capture_exit(snapshot, frame.caller_exit);
        }
    }

    pub(super) fn capture_exit(&mut self, snapshot: &Snapshot, caller_exit: Option<&CallerExit>) {
        let mut materialized = FxHashMap::default();
        self.capture_frame(snapshot, &mut materialized);
        self.finish_exit(caller_exit, &mut materialized);
    }

    pub(super) fn finish_exit(
        &mut self,
        caller_exit: Option<&CallerExit>,
        materialized: &mut FxHashMap<u32, Pair>,
    ) {
        let Some(exit) = caller_exit else {
            self.failed();
            return;
        };
        let mut args =
            Vec::with_capacity(exit.shared_virtuals.len() + exit.shared_virtual_arrays.len());
        for (id, vobj) in &exit.shared_virtuals {
            let pair = if let Some(&pair) = materialized.get(id) {
                pair
            } else {
                self.materialize_snapshot_value(&vobj.to_snapshot_value(), materialized, None)
            };
            args.push(pair.bits.into());
        }
        for (id, va) in &exit.shared_virtual_arrays {
            let pair = if let Some(&pair) = materialized.get(id) {
                pair
            } else {
                self.materialize_snapshot_value(
                    &SnapshotValue::VirtualArray(*va),
                    materialized,
                    None,
                )
            };
            args.push(pair.bits.into());
        }
        self.builder.ins().jump(exit.block, &args);
    }

    pub(super) fn emit_caller_exit_block(
        &mut self,
        frame: &Frame<'_>,
        exit: &CallerExit,
        saved: &Snapshot,
        outer_exit: Option<&CallerExit>,
    ) {
        self.builder.seal_block(exit.block);
        self.builder.switch_to_block(exit.block);
        if self.builder.is_unreachable() {
            return;
        }
        let params: Vec<Value> = self.builder.block_params(exit.block).to_vec();
        let mut materialized = FxHashMap::default();
        for (index, (id, _)) in exit.shared_virtuals.iter().enumerate() {
            materialized.insert(
                *id,
                Pair {
                    bits: params[index],
                },
            );
        }
        let va_base = exit.shared_virtuals.len();
        for (index, (id, _)) in exit.shared_virtual_arrays.iter().enumerate() {
            materialized.insert(
                *id,
                Pair {
                    bits: params[va_base + index],
                },
            );
        }
        let patched = self.deferred_exit_snapshot(frame, saved);
        let saved = patched.as_ref().unwrap_or(saved);
        if frame.lazy_vm_env.is_some() {
            self.emit_ensure_lazy_vm_env_materialized(frame, false, false);
            self.capture_frame(saved, &mut materialized);
            self.emit_drop_lazy_vm_env_if_active(frame, true);
        } else {
            self.capture_frame(saved, &mut materialized);
        }
        self.finish_exit(outer_exit, &mut materialized);
    }

    pub(super) fn capture_frame(
        &mut self,
        snapshot: &Snapshot,
        materialized: &mut FxHashMap<u32, Pair>,
    ) {
        self.emit_capture::<false>(snapshot, materialized);
    }

    pub(super) fn emit_capture<const LOOP_DEOPT: bool>(
        &mut self,
        snapshot: &Snapshot,
        materialized: &mut FxHashMap<u32, Pair>,
    ) {
        // Virtual arguments consume full input pairs. Other inline frames
        // need only the borrowed words, copied before the activation unwinds.
        let packed_inputs = matches!(snapshot.inputs, SnapshotInputs::Ssa(_))
            && !snapshot
                .state
                .iter()
                .any(|value| matches!(value, Some(SnapshotValue::VirtualArguments(..))));
        let inputs = self.spill_inputs(snapshot, materialized, packed_inputs);
        let varg_ctx = (!packed_inputs).then_some((snapshot.function, inputs));

        // Pack live registers, operands and the accumulator in order. Loop
        // kernels supply every register because their resume PC is dynamic.
        let words = snapshot.state.iter().flatten().count();
        let state = self.frame_state.borrowed_values(self.builder, words);
        for (index, value) in snapshot.state.iter().flatten().enumerate() {
            let pair = self.materialize_snapshot_value(value, materialized, varg_ctx);
            pair.store_bits(self.builder, state, index);
        }
        let function = self.word(snapshot.function as usize);
        let site = runtime::ExitSite::new(
            snapshot.pc,
            snapshot.operands,
            snapshot.is_construct,
            packed_inputs,
        );
        let site = self.builder.ins().iconst(WORD, site.0.cast_signed());
        let iterations = snapshot.loop_iterations.unwrap_or_else(|| self.word(0));
        for &(arr, idx, val, done) in &snapshot.iter_slots {
            let idx64 = self.builder.ins().uextend(WORD, idx);
            self.invoke(
                self.signatures.record_exit_iter,
                runtime::record_exit_array_iterator as *const () as usize,
                &[self.activation, arr, idx64, val, done],
            );
        }
        self.invoke(
            self.signatures.capture,
            runtime::capture_exit_frame::<LOOP_DEOPT> as *const () as usize,
            &[self.activation, function, inputs, state, site, iterations],
        );
    }

    pub(super) fn load_virtual_argument(
        &mut self,
        frame: &Frame<'_>,
        index: Value,
        miss: Block,
    ) -> Pair {
        let args = frame.inputs.get(2..).unwrap_or(&[]);
        let arg_count = args.len();
        let oob =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, index, arg_count as i64);
        self.check(oob, miss);
        match arg_count {
            0 => self.immediate(JsValue::undefined().jit_bits()),
            1 => args[0],
            2 => {
                let is_zero = self.builder.ins().icmp_imm(IntCC::Equal, index, 0);
                Pair {
                    bits: self
                        .builder
                        .ins()
                        .select(is_zero, args[0].bits, args[1].bits),
                }
            }
            _ => {
                if let Some(input_ptr) = frame.input_ptr {
                    let wide = self.builder.ins().uextend(WORD, index);
                    let slot = self.builder.ins().iadd_imm(wide, 2);
                    let offset = self
                        .builder
                        .ins()
                        .imul_imm(slot, size_of::<NativeValue>() as i64);
                    let address = self.builder.ins().iadd(input_ptr, offset);
                    Pair::load(self.builder, address, 0)
                } else {
                    let mut acc = args[arg_count - 1];
                    for i in (0..arg_count - 1).rev() {
                        let matches = self.builder.ins().icmp_imm(IntCC::Equal, index, i as i64);
                        acc = Pair {
                            bits: self.builder.ins().select(matches, args[i].bits, acc.bits),
                        };
                    }
                    acc
                }
            }
        }
    }

    pub(super) fn box_i32_value(builder: &mut FunctionBuilder<'_>, value: Value) -> Pair {
        let payload = builder.ins().uextend(WORD, value);
        let bits = builder
            .ins()
            .bor_imm(payload, JsValue::JIT_INT32_TAG as i64);
        Pair { bits }
    }

    pub(super) fn box_f64_value(builder: &mut FunctionBuilder<'_>, value: Value) -> Pair {
        let nan = builder.ins().fcmp(FloatCC::Unordered, value, value);
        let raw = builder.ins().bitcast(WORD, MemFlags::new(), value);
        let canonical = builder.ins().iconst(WORD, JsValue::nan().jit_bits() as i64);
        let bits = builder.ins().select(nan, canonical, raw);
        Pair { bits }
    }

    pub(super) fn box_bool_value(builder: &mut FunctionBuilder<'_>, value: Value) -> Pair {
        let ext = builder.ins().uextend(WORD, value);
        let bits = builder
            .ins()
            .bor_imm(ext, JsValue::from(false).jit_bits() as i64);
        Pair { bits }
    }

    pub(super) fn materialize_snapshot_value(
        &mut self,
        value: &SnapshotValue,
        materialized: &mut FxHashMap<u32, Pair>,
        varg_context: Option<(*const Function, Value)>,
    ) -> Pair {
        match value {
            SnapshotValue::Concrete(pair) => *pair,
            &SnapshotValue::I32(raw) => Self::box_i32_value(self.builder, raw),
            &SnapshotValue::F64(raw) => Self::box_f64_value(self.builder, raw),
            &SnapshotValue::Bool(raw) => Self::box_bool_value(self.builder, raw),
            SnapshotValue::Virtual(v) => {
                if let Some(&pair) = materialized.get(&v.id) {
                    return pair;
                }
                let deferred_override = v.deferred.as_ref().map(|def| {
                    let is_active = self.builder.use_var(def.active);
                    let mat_block = self.builder.create_block();
                    self.builder.set_cold_block(mat_block);
                    let keep_block = self.builder.create_block();
                    self.builder.set_cold_block(keep_block);
                    let merge_block = self.builder.create_block();
                    self.builder.set_cold_block(merge_block);
                    self.builder.append_block_param(merge_block, WORD);
                    self.builder
                        .ins()
                        .brif(is_active, mat_block, &[], keep_block, &[]);

                    self.builder.switch_to_block(mat_block);
                    let child_count = def.fields.len();
                    let child_values_ptr =
                        self.exit_fields.borrowed_values(self.builder, child_count);
                    for (idx, slot) in def.fields.iter().enumerate() {
                        let fv = slot.get(self.builder);
                        fv.store_bits(self.builder, child_values_ptr, idx);
                    }
                    let child_template_word = self.word(def.template_ptr);
                    let child_count_word = self.word(child_count);
                    let child_owner = self.helper(
                        self.signatures.read,
                        materialize_virtual_object as *const () as usize,
                        &[
                            self.activation,
                            child_template_word,
                            child_values_ptr,
                            child_count_word,
                        ],
                    );
                    let child_pair = self.root_value(child_owner);
                    self.builder
                        .ins()
                        .jump(merge_block, &[child_pair.bits.into()]);

                    self.builder.switch_to_block(keep_block);
                    let existing = v.fields[def.field_idx].get_pair(self.builder);
                    self.builder
                        .ins()
                        .jump(merge_block, &[existing.bits.into()]);

                    self.builder.switch_to_block(merge_block);
                    (def.field_idx, Pair::block_params(self.builder, merge_block))
                });
                let deferred_array_override = v.deferred_array.as_ref().map(|da| {
                    let pair = self.materialize_snapshot_value(
                        &SnapshotValue::VirtualArray(da.array),
                        materialized,
                        varg_context,
                    );
                    (da.field_idx, pair)
                });
                let count = v.fields.len();
                let values_ptr = self.exit_fields.borrowed_values(self.builder, count);
                for (index, slot) in v.fields.iter().enumerate() {
                    let field_val = if let Some((def_idx, pair)) = deferred_override
                        && index == def_idx
                    {
                        pair
                    } else if let Some((da_idx, pair)) = deferred_array_override
                        && index == da_idx
                    {
                        pair
                    } else {
                        slot.get_pair(self.builder)
                    };
                    field_val.store_bits(self.builder, values_ptr, index);
                }
                let owner = if let Some((state_var, table_ptr)) = v.states {
                    let table_word = self.word(table_ptr);
                    let state_val = self.builder.use_var(state_var);
                    let state_word = self.builder.ins().uextend(WORD, state_val);
                    self.helper(
                        self.signatures.read,
                        materialize_virtual_object_state as *const () as usize,
                        &[self.activation, table_word, state_word, values_ptr],
                    )
                } else {
                    let template_word = self.word(v.template_ptr);
                    let count_word = self.word(count);
                    self.helper(
                        self.signatures.read,
                        materialize_virtual_object as *const () as usize,
                        &[self.activation, template_word, values_ptr, count_word],
                    )
                };
                let pair = self.root_value(owner);
                materialized.insert(v.id, pair);
                pair
            }
            &SnapshotValue::VirtualArray(va) => {
                if let Some(&pair) = materialized.get(&va.id) {
                    return pair;
                }
                let fn_word = self.word(va.function_ptr);
                let base = self.builder.use_var(va.base);
                let base_and_lane = if va.lane == 0 {
                    base
                } else {
                    self.builder.ins().bor_imm(base, i64::from(va.lane) << 32)
                };
                let len = self.builder.use_var(va.len);
                let owner = self.helper(
                    self.signatures.read,
                    materialize_virtual_array as *const () as usize,
                    &[self.activation, fn_word, base_and_lane, len],
                );
                let pair = self.root_value(owner);
                materialized.insert(va.id, pair);
                pair
            }
            &SnapshotValue::VirtualArguments(id, mapped) => {
                if let Some(&pair) = materialized.get(&id) {
                    return pair;
                }
                let (function, inputs_ptr) = varg_context
                    .expect("virtual arguments can only appear in frame state, not inputs");
                let fn_word = self.word(function as usize);
                let mapped_word = self.word(usize::from(mapped));
                let owner = self.helper(
                    self.signatures.read,
                    materialize_virtual_arguments as *const () as usize,
                    &[self.activation, fn_word, inputs_ptr, mapped_word],
                );
                let pair = self.root_value(owner);
                materialized.insert(id, pair);
                pair
            }
            &SnapshotValue::VirtualClosure(vc_id) => {
                let def = self.vclosure_defs[&vc_id];
                let mat_ptr = self
                    .builder
                    .ins()
                    .stack_addr(WORD, def.materialized_slot, 0);
                Pair::load(self.builder, mat_ptr, 0)
            }
        }
    }

    fn spill_inputs(
        &mut self,
        snapshot: &Snapshot,
        materialized: &mut FxHashMap<u32, Pair>,
        packed: bool,
    ) -> Value {
        match &snapshot.inputs {
            SnapshotInputs::Stack(address) => *address,
            SnapshotInputs::Ssa(values) => {
                let ptr = if packed {
                    self.exit_inputs.borrowed_values(self.builder, values.len())
                } else {
                    self.exit_inputs.values(self.builder, values.len())
                };
                for (index, input) in values.iter().enumerate() {
                    let value = self.materialize_snapshot_value(input, materialized, None);
                    if packed {
                        value.store_bits(self.builder, ptr, index);
                    } else {
                        value.store(self.builder, ptr, index);
                    }
                }
                ptr
            }
        }
    }

    // Only VM boundaries need a mutable record. Cold deoptimization calls
    // pass the two spill pointers and site information directly.
    fn spill_frame(
        &mut self,
        snapshot: &Snapshot,
        include_registers: bool,
        materialized: &mut FxHashMap<u32, Pair>,
        fast_cache: usize,
    ) -> Value {
        // A suspended frame can forward the original owners to a nested
        // callee, and register restoration uses the original slot indices.
        let inputs = self.spill_inputs(snapshot, materialized, false);
        let state = self.frame_state.values(self.builder, snapshot.state.len());
        let first = if include_registers {
            0
        } else {
            snapshot.state.len() - snapshot.operands - 1
        };
        let varg_ctx = Some((snapshot.function, inputs));
        for (index, value) in snapshot.state.iter().enumerate().skip(first) {
            if let Some(value) = value {
                self.materialize_snapshot_value(value, materialized, varg_ctx)
                    .store(self.builder, state, index);
            }
        }
        let record = self
            .saved_frame
            .address(self.builder, size_of::<SavedFrame>());
        let function = self.word(snapshot.function as usize);
        let pc = self.word(snapshot.pc as usize);
        let next_pc = self.word(0);
        let operands = self.word(snapshot.operands);
        let fast_cache = self.word(fast_cache);
        for (offset, value) in [
            (offset_of!(SavedFrame, function), function),
            (offset_of!(SavedFrame, inputs), inputs),
            (offset_of!(SavedFrame, pc), pc),
            (offset_of!(SavedFrame, next_pc), next_pc),
            (offset_of!(SavedFrame, state), state),
            (offset_of!(SavedFrame, operands), operands),
            (offset_of!(SavedFrame, fast_cache), fast_cache),
        ] {
            self.builder
                .ins()
                .store(MemFlags::trusted(), value, record, offset as i32);
        }
        let live = self.builder.ins().iconst(
            WORD,
            if include_registers {
                snapshot.live_registers as i64
            } else {
                0
            },
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            live,
            record,
            offset_of!(SavedFrame, live_registers) as i32,
        );
        if snapshot.has_loop_count {
            let iterations = snapshot.loop_iterations.unwrap_or_else(|| self.word(0));
            self.builder.ins().store(
                MemFlags::trusted(),
                iterations,
                record,
                offset_of!(SavedFrame, loop_iterations) as i32,
            );
        }
        record
    }
}
