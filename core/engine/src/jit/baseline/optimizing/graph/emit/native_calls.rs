//! Calls out to native code, and the frames they need.

use super::*;

impl Emitter<'_, '_> {
    pub(super) fn push_active_frames(
        &mut self,
        callers: &[&Snapshot],
        saved: &Snapshot,
        caller_depth: Value,
        child_is_construct: bool,
    ) -> (Value, Option<Value>) {
        let prev = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.activation,
            offset_of!(Activation, active_frame) as i32,
        );
        let zero = self.word(0);
        let mut prev_env = None;
        let mut current = prev;
        for (index, snapshot) in callers
            .iter()
            .copied()
            .chain(std::iter::once(saved))
            .enumerate()
        {
            if index == self.active_frames.len() {
                self.active_frames
                    .push(operands::ActiveFrameSlots::default());
            }
            let slots = &mut self.active_frames[index];
            let frame_inputs = match &snapshot.inputs {
                SnapshotInputs::Stack(address) => *address,
                SnapshotInputs::Ssa(values) => {
                    let address = slots.inputs.values(self.builder, values.len());
                    for (slot, value) in values.iter().enumerate() {
                        let pair = match value {
                            SnapshotValue::Concrete(pair) => *pair,
                            &SnapshotValue::I32(raw) => Self::box_i32_value(self.builder, raw),
                            &SnapshotValue::F64(raw) => Self::box_f64_value(self.builder, raw),
                            &SnapshotValue::Bool(raw) => Self::box_bool_value(self.builder, raw),
                            _ => unreachable!(
                                "escape analysis forbids virtual inputs across materializing calls"
                            ),
                        };
                        pair.store(self.builder, address, slot);
                    }
                    address
                }
            };
            let record = slots.record.address(self.builder, size_of::<ActiveFrame>());
            let function = self.word(snapshot.function as usize);
            let pc = self.word(snapshot.pc as usize);
            let frame_depth = if index == callers.len() {
                caller_depth
            } else {
                self.builder
                    .ins()
                    .iadd_imm(caller_depth, -((callers.len() - index) as i64))
            };
            let env_ptr = if index == 0 && unsafe { &*snapshot.function }.plan.needs_vm_frame {
                let loaded = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    self.activation,
                    offset_of!(Activation, active_environments) as i32,
                );
                self.builder.ins().store(
                    MemFlags::trusted(),
                    zero,
                    self.activation,
                    offset_of!(Activation, active_environments) as i32,
                );
                prev_env = Some(loaded);
                loaded
            } else {
                zero
            };
            for (offset, value) in [
                (offset_of!(ActiveFrame, parent), current),
                (offset_of!(ActiveFrame, function), function),
                (offset_of!(ActiveFrame, inputs), frame_inputs),
                (offset_of!(ActiveFrame, pc), pc),
                (offset_of!(ActiveFrame, depth), frame_depth),
                (offset_of!(ActiveFrame, environments), env_ptr),
            ] {
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), value, record, offset as i32);
            }
            if snapshot.has_loop_count {
                let iterations = snapshot.loop_iterations.unwrap_or_else(|| self.word(0));
                self.builder.ins().store(
                    MemFlags::trusted(),
                    iterations,
                    record,
                    offset_of!(ActiveFrame, loop_iterations) as i32,
                );
            }
            let is_construct = self
                .builder
                .ins()
                .iconst(types::I8, i64::from(snapshot.is_construct));
            self.builder.ins().store(
                MemFlags::trusted(),
                is_construct,
                record,
                offset_of!(ActiveFrame, is_construct) as i32,
            );
            let child_construct = self.builder.ins().iconst(
                types::I8,
                i64::from(child_is_construct && index == callers.len()),
            );
            self.builder.ins().store(
                MemFlags::trusted(),
                child_construct,
                record,
                offset_of!(ActiveFrame, child_is_construct) as i32,
            );
            current = record;
        }
        self.builder.ins().store(
            MemFlags::trusted(),
            current,
            self.activation,
            offset_of!(Activation, active_frame) as i32,
        );
        (prev, prev_env)
    }

    pub(super) fn in_sloppy_vclosure(&self) -> bool {
        self.vclosure_targets.values().any(|t| t.has_sloppy_tail)
    }

    pub(super) fn emit_sloppy_depth_check(&mut self, depth: Value, miss: Block) {
        let max_depth = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.activation,
            offset_of!(Activation, max_depth) as i32,
        );
        let overflow = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, depth, max_depth);
        let ovf_blk = self.builder.create_block();
        let ok_blk = self.builder.create_block();
        self.builder.set_cold_block(ovf_blk);
        self.builder.ins().brif(overflow, ovf_blk, &[], ok_blk, &[]);
        self.builder.switch_to_block(ovf_blk);
        let one = self.builder.ins().iconst(types::I8, 1);
        self.builder.ins().store(
            MemFlags::trusted(),
            one,
            self.activation,
            offset_of!(Activation, stack_overflow) as i32,
        );
        self.builder.ins().jump(miss, &[]);
        self.builder.switch_to_block(ok_blk);
    }

    pub(super) fn emit_sloppy_tail_overflow_check(
        &mut self,
        next_depth: Value,
        frame_stack: usize,
        inline_stack: usize,
        miss: Block,
    ) {
        let max_depth = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.activation,
            offset_of!(Activation, max_depth) as i32,
        );
        let depth_ovf = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, next_depth, max_depth);
        let remaining = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.activation,
            offset_of!(Activation, remaining_stack) as i32,
        );
        let needed = frame_stack.saturating_add(inline_stack);
        let stack_ovf =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedLessThan, remaining, needed as i64);
        let overflow = self.builder.ins().bor(depth_ovf, stack_ovf);
        let ovf_blk = self.builder.create_block();
        let ok_blk = self.builder.create_block();
        self.builder.set_cold_block(ovf_blk);
        self.builder.ins().brif(overflow, ovf_blk, &[], ok_blk, &[]);
        self.builder.switch_to_block(ovf_blk);
        let one = self.builder.ins().iconst(types::I8, 1);
        self.builder.ins().store(
            MemFlags::trusted(),
            one,
            self.activation,
            offset_of!(Activation, stack_overflow) as i32,
        );
        self.builder.ins().jump(miss, &[]);
        self.builder.switch_to_block(ok_blk);
        let reduced = self
            .builder
            .ins()
            .iadd_imm(remaining, -(frame_stack as i64));
        self.builder.ins().store(
            MemFlags::trusted(),
            reduced,
            self.activation,
            offset_of!(Activation, remaining_stack) as i32,
        );
    }

    pub(super) fn emit_tail_call_depth_check(&mut self, depth: Value, miss: Block) {
        let tail_limit = self.builder.ins().load(
            WORD,
            IMMUTABLE_WORD,
            self.activation,
            offset_of!(Activation, tail_call_depth_limit) as i32,
        );
        let overflow = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, depth, tail_limit);
        let bounce = self.builder.create_block();
        let ok = self.builder.create_block();
        self.builder.set_cold_block(bounce);
        self.builder.ins().brif(overflow, bounce, &[], ok, &[]);
        self.builder.switch_to_block(bounce);
        let one = self.builder.ins().iconst(types::I8, 1);
        self.builder.ins().store(
            MemFlags::trusted(),
            one,
            self.activation,
            offset_of!(Activation, tail_call_bounced) as i32,
        );
        self.builder.ins().jump(miss, &[]);
        self.builder.switch_to_block(ok);
    }

    pub(super) fn subtract_remaining_stack(&mut self, amount: usize) -> Value {
        let saved = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.activation,
            offset_of!(Activation, remaining_stack) as i32,
        );
        let reduced = self.builder.ins().iadd_imm(saved, -(amount as i64));
        self.builder.ins().store(
            MemFlags::trusted(),
            reduced,
            self.activation,
            offset_of!(Activation, remaining_stack) as i32,
        );
        saved
    }

    pub(super) fn restore_remaining_stack(&mut self, saved: Value) {
        self.builder.ins().store(
            MemFlags::trusted(),
            saved,
            self.activation,
            offset_of!(Activation, remaining_stack) as i32,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_native_call(
        &mut self,
        indirect_entry: Option<Value>,
        lean_native: Option<(*const usize, LeanContract, Option<u64>)>,
        push_active_frame: bool,
        reclaim_roots: bool,
        callee_no_gc: bool,
        return_ty: KnownType,
        clobber: CallClobber<'_>,
        inputs: &[Pair],
        caller_depth: Value,
        depth: Value,
        returns: Block,
        saved: &Snapshot,
        callers: &[&Snapshot],
        caller_exit: Option<&CallerExit>,
        miss: Block,
    ) {
        let is_lean_self =
            indirect_entry.is_none() && lean_native.is_none() && self.lean_self_entry;
        let caller_stack = callers
            .iter()
            .map(|s| unsafe { (*s.function).frame_stack() })
            .sum::<usize>()
            + unsafe { (*saved.function).frame_stack() };
        let (indirect_entry, entry_ctx_arg, second_arg, saved_remaining) = if is_lean_self {
            debug_assert!(!push_active_frame);
            debug_assert_eq!(inputs.len(), self.self_arguments + 2);
            self.check_stack_floor(miss);
            self.flush_field_rep_dirty(miss);
            self.flush_const_deps_dirty(miss);
            let saved_rem = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                self.activation,
                offset_of!(Activation, remaining_stack) as i32,
            );
            let required = caller_stack.saturating_add(self.self_inline_stack);
            let stack_overflow =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedLessThan, saved_rem, required as i64);
            self.check(stack_overflow, miss);
            let reduced = self
                .builder
                .ins()
                .iadd_imm(saved_rem, -(caller_stack as i64));
            self.builder.ins().store(
                MemFlags::trusted(),
                reduced,
                self.activation,
                offset_of!(Activation, remaining_stack) as i32,
            );
            let valid_mask_arg = if let Some(slot) = self.valid_mask_slots.first().copied() {
                self.builder.use_var(slot.var)
            } else {
                self.word(0)
            };
            let second_or_holder = if self.self_arguments >= 2 {
                inputs[3].bits
            } else if let Some((_, holder_var)) = self.primary_holder {
                self.builder.use_var(holder_var)
            } else {
                self.word(JsValue::undefined().jit_bits() as usize)
            };
            (None, valid_mask_arg, second_or_holder, Some(saved_rem))
        } else if let Some((lean_entry_ptr, lean, callee_known_bits)) = lean_native {
            debug_assert!(!push_active_frame);
            debug_assert_eq!(inputs.len(), lean.arguments + 2);
            if callee_known_bits != Some(lean.primary_callee_bits) {
                let wrong_callee = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    inputs[1].bits,
                    lean.primary_callee_bits as i64,
                );
                self.check(wrong_callee, miss);
            }
            if lean.root_poison_addr != 0 {
                if let Some(expected) = lean.clean_env_gen {
                    if !(self.known_valid_masks.realm_poison_clear
                        && self.realm_clean_env_gen == Some(expected))
                    {
                        let gen_ptr = self.word(crate::environments::env_layout_gen_ptr() as usize);
                        let cur_gen =
                            self.builder
                                .ins()
                                .load(WORD, MemFlags::trusted(), gen_ptr, 0);
                        let changed =
                            self.builder
                                .ins()
                                .icmp_imm(IntCC::NotEqual, cur_gen, expected as i64);
                        self.check(changed, miss);
                        if self.realm_clean_env_gen == Some(expected) {
                            self.known_valid_masks.realm_poison_clear = true;
                        }
                    }
                } else if !(self.known_valid_masks.realm_poison_clear
                    && lean.root_poison_addr == self.root_global_poison_addr)
                {
                    let flag = self.word(lean.root_poison_addr);
                    let poisoned = self
                        .builder
                        .ins()
                        .load(types::I8, MemFlags::trusted(), flag, 0);
                    self.check(poisoned, miss);
                    if lean.root_poison_addr == self.root_global_poison_addr {
                        self.known_valid_masks.realm_poison_clear = true;
                    }
                }
            }
            self.check_stack_floor(miss);
            if lean.needs_field_rep_check {
                self.field_rep_dirty = FieldRepDirty::None;
                self.emit_field_rep_check_raw(miss);
            } else {
                self.flush_field_rep_dirty(miss);
            }
            if lean.needs_const_deps_check {
                self.flush_const_deps_dirty(miss);
            }
            let entry_slot = self.word(lean_entry_ptr as usize);
            let callee_entry = self
                .builder
                .ins()
                .load(WORD, MemFlags::trusted(), entry_slot, 0);
            self.require_nonzero(callee_entry, miss);
            let saved_rem = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                self.activation,
                offset_of!(Activation, remaining_stack) as i32,
            );
            let required = caller_stack.saturating_add(lean.inline_stack);
            let stack_overflow =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedLessThan, saved_rem, required as i64);
            self.check(stack_overflow, miss);
            let reduced = self
                .builder
                .ins()
                .iadd_imm(saved_rem, -(caller_stack as i64));
            self.builder.ins().store(
                MemFlags::trusted(),
                reduced,
                self.activation,
                offset_of!(Activation, remaining_stack) as i32,
            );
            let valid_mask_arg = self.word(0);
            let second_or_holder = if lean.arguments >= 2 {
                inputs[3].bits
            } else if lean.passes_holder_in_second {
                self.word(0)
            } else {
                self.word(JsValue::undefined().jit_bits() as usize)
            };
            (
                Some(callee_entry),
                valid_mask_arg,
                second_or_holder,
                Some(saved_rem),
            )
        } else {
            let input_ptr = self.spill_call_inputs(inputs, miss);
            let undefined = self.word(JsValue::undefined().jit_bits() as usize);
            let second = inputs.get(3).map_or(undefined, |value| value.bits);
            (indirect_entry, input_ptr, second, None)
        };
        let prev_active =
            push_active_frame.then(|| self.push_active_frames(callers, saved, caller_depth, false));
        let root_bases = reclaim_roots.then(|| {
            let obj_base = (!callee_no_gc).then(|| self.root_count::<true>());
            let own_base = self.root_count::<false>();
            (obj_base, own_base)
        });
        let first = inputs.get(2).map_or_else(
            || self.word(JsValue::undefined().jit_bits() as usize),
            |value| value.bits,
        );
        self.event(1);
        let args = [
            self.activation,
            entry_ctx_arg,
            inputs[0].bits,
            first,
            second_arg,
            depth,
        ];
        let pre_call_gen = (matches!(clobber, CallClobber::Full)
            && (self.const_mask_cache_addr != 0
                || !self.captured_slots.is_empty()
                || !self.captured_batch_vars.is_empty()))
        .then(|| {
            let gen_ptr = self.word(self.const_gen_addr);
            self.builder
                .ins()
                .load(WORD, MemFlags::trusted(), gen_ptr, 0)
        });
        let saved_remaining =
            saved_remaining.unwrap_or_else(|| self.subtract_remaining_stack(caller_stack));
        if !callee_no_gc || !return_ty.is_non_owning() {
            self.object_roots_emitted = self.object_roots_emitted.wrapping_add(1);
        }
        self.owned_roots_emitted = self.owned_roots_emitted.wrapping_add(1);
        let call = if let Some(address) = indirect_entry {
            self.builder
                .ins()
                .call_indirect(self.signatures.call, address, &args)
        } else {
            let func_ref = self.self_func.expect("predeclared self-recursive FuncRef");
            self.builder.ins().call(func_ref, &args)
        };
        self.restore_remaining_stack(saved_remaining);
        self.mark_field_rep_dirty_any();
        self.mark_const_deps_dirty();
        match clobber {
            CallClobber::Full => {
                self.clobber_after_native_call_full(pre_call_gen);
                self.last_return_known_masks = None;
                self.slot_cache_mutated.record_all();
                self.slot_cache_allocated = true;
            }
            CallClobber::SelfShapePreserving => {
                self.clobber_array_proto_clean();
                let written = self.self_written_globals.clone();
                self.clobber_written_globals(&written);
                let written_props = self.self_written_properties.clone();
                if !written_props.is_empty() {
                    self.clobber_mutable_shared_global_values();
                    self.clobber_local_const_global_for(&written_props);
                    if written_props.contains(&PROTOTYPE) {
                        self.clobber_local_instanceof_valid();
                    }
                    self.clobber_local_inherited_values_for(&written_props);
                    self.clobber_local_vconstruct_for(&written_props);
                }
                self.refresh_captured_batch_after_call();
                self.last_return_known_masks = Some(self.known_valid_masks);
                if written.is_empty() {
                    self.slot_cache_mutated
                        .record_written_properties(&written_props);
                } else {
                    self.slot_cache_mutated.record_all();
                }
                self.slot_cache_allocated = true;
            }
            CallClobber::TargetShapePreserving(shape_target) => {
                self.clobber_written_globals(&shape_target.written_globals);
                if !shape_target.written_properties.is_empty() {
                    self.clobber_mutable_shared_global_values();
                    self.clobber_local_const_global_for(&shape_target.written_properties);
                    if shape_target.written_properties.contains(&PROTOTYPE) {
                        self.clobber_local_instanceof_valid();
                    }
                    self.clobber_local_inherited_values_for(&shape_target.written_properties);
                    self.clobber_local_vconstruct_for(&shape_target.written_properties);
                }
                self.refresh_captured_batch_after_call();
                self.last_return_known_masks = Some(self.known_valid_masks);
                if shape_target.written_globals.is_empty() {
                    self.slot_cache_mutated
                        .record_written_properties(&shape_target.written_properties);
                } else {
                    self.slot_cache_mutated.record_all();
                }
                self.slot_cache_allocated = true;
            }
        }
        if let Some((prev, prev_env)) = prev_active {
            self.builder.ins().store(
                MemFlags::trusted(),
                prev,
                self.activation,
                offset_of!(Activation, active_frame) as i32,
            );
            if let Some(prev_env) = prev_env {
                self.builder.ins().store(
                    MemFlags::trusted(),
                    prev_env,
                    self.activation,
                    offset_of!(Activation, active_environments) as i32,
                );
            }
        }
        let returned = self.builder.inst_results(call)[0];
        let deopted =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, returned, runtime::DEOPT_SENTINEL as i64);
        let failed = self.builder.create_block();
        self.builder.set_cold_block(failed);
        let complete = self.builder.create_block();
        self.builder.ins().brif(deopted, failed, &[], complete, &[]);
        self.builder.switch_to_block(failed);
        self.emit_materialize_vclosure_chain(false);
        self.finish_exit(caller_exit, &mut FxHashMap::default());
        self.builder.switch_to_block(complete);
        let value = Pair { bits: returned };
        let value = if let Some((object_base, owned_base)) = root_bases {
            self.release_call_roots(value, object_base, owned_base, return_ty)
        } else {
            value
        };
        self.builder.ins().jump(returns, &[value.bits.into()]);
    }

    pub(super) fn release_call_roots(
        &mut self,
        value: Pair,
        object_base: Option<Value>,
        owned_base: Value,
        return_ty: KnownType,
    ) -> Pair {
        // Reclaim in batches on the way out of a call tree. A small
        // callee can leave its roots to an enclosing caller until either
        // table is half full. Power-of-two limits let a single branch test
        // both the largest growth and the largest absolute count.
        const BATCH: usize = 32;
        const HIGH: usize = runtime::MAX_ROOTS / 2;
        const _: () = assert!(HIGH.is_power_of_two() && BATCH.is_power_of_two() && HIGH >= BATCH);
        let shift = i64::from((HIGH / BATCH).ilog2());

        if let Some(object_base) = object_base {
            if return_ty.is_non_owning() {
                // Non-owning return values can never reference any object pushed by
                // the callee, so resetting `objects.len = object_base` unconditionally
                // reclaims all callee `ObjectRoots` in one store without a branch.
                self.set_object_count(object_base);
            } else {
                // Reclaim all callee `ObjectRoots` inline in O(1): if `obj_count > object_base`,
                // keep only `value` at `slots[object_base]` iff it is an Object, avoiding any
                // C helper call and preventing dead callee subgraphs from accumulating.
                let object_count = self.root_count::<true>();
                let grew =
                    self.builder
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThan, object_count, object_base);
                let reclaim_obj = self.create_block();
                let after_obj = self.create_block();
                self.builder
                    .ins()
                    .brif(grew, reclaim_obj, &[], after_obj, &[]);

                self.builder.switch_to_block(reclaim_obj);
                let slot_addr = self.object_root_slot(object_base);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), value.bits, slot_addr, 0);
                let tag = self.tag(value.bits);
                let is_obj = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                );
                let keep = self.builder.ins().uextend(WORD, is_obj);
                let new_len = self.builder.ins().iadd(object_base, keep);
                self.set_object_count(new_len);
                self.builder.ins().jump(after_obj, &[]);

                self.builder.switch_to_block(after_obj);
            }
        }

        // `ObjectRoots` is already reclaimed above; check only `OwnedRoots` in batches.
        let owned_count = self.root_count::<false>();
        let owned = self.builder.ins().isub(owned_count, owned_base);
        let scaled = self.builder.ins().ushr_imm(owned_count, shift);
        let combined = self.builder.ins().bor(owned, scaled);
        let any_high =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, combined, BATCH as i64);
        let done = self.builder.create_block();
        let check_reclaim = self.builder.create_block();
        self.builder.set_cold_block(check_reclaim);
        self.builder
            .ins()
            .brif(any_high, check_reclaim, &[], done, &[]);

        self.builder.switch_to_block(check_reclaim);
        let obj_cur = self.root_count::<true>();
        self.invoke(
            self.signatures.release_call_roots,
            runtime::release_call_roots as *const () as usize,
            &[self.activation, obj_cur, owned_base, value.bits],
        );
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
        value
    }

    pub(super) fn failed(&mut self) {
        for lane in 0..self.scratch_arrays_claimed {
            let (base, _, active) = self.scratch_array_vars[usize::from(lane)];
            self.cleanup_virtual_array_vars(lane, base, active);
        }
        let sentinel = self.word(runtime::DEOPT_SENTINEL as usize);
        self.builder.ins().return_(&[sentinel]);
    }

    pub(super) fn event(&mut self, event: i64) {
        if self.profiling {
            let event = self.builder.ins().iconst(types::I8, event);
            self.invoke(
                self.signatures.event,
                runtime::profile_event as *const () as usize,
                &[self.activation, event],
            );
        }
    }

    pub(super) fn invoke(
        &mut self,
        signature: SigRef,
        helper: usize,
        arguments: &[Value],
    ) -> cranelift_codegen::ir::Inst {
        let address = self.word(helper);
        let call = self
            .builder
            .ins()
            .call_indirect(signature, address, arguments);
        if arguments.contains(&self.activation) {
            match helper_root_kind(helper) {
                HelperRootKind::None => {}
                HelperRootKind::OwnedOnly => {
                    self.owned_roots_emitted = self.owned_roots_emitted.wrapping_add(1);
                }
                HelperRootKind::Both => {
                    self.object_roots_emitted = self.object_roots_emitted.wrapping_add(1);
                    self.owned_roots_emitted = self.owned_roots_emitted.wrapping_add(1);
                }
            }
        }
        if forgets_facts(helper) {
            self.clobber();
        }
        if may_widen_field_rep(helper) {
            self.mark_field_rep_dirty_any();
        }
        call
    }

    pub(super) fn helper(
        &mut self,
        signature: SigRef,
        helper: usize,
        arguments: &[Value],
    ) -> Value {
        let call = self.invoke(signature, helper, arguments);
        self.builder.inst_results(call)[0]
    }

    pub(super) fn check(&mut self, failed: Value, miss: Block) {
        let passed = self.create_block();
        self.builder.ins().brif(failed, miss, &[], passed, &[]);
        self.builder.seal_block(passed);
        self.builder.switch_to_block(passed);
    }

    pub(super) fn require_nonzero(&mut self, value: Value, miss: Block) {
        let failed = self.builder.ins().icmp_imm(IntCC::Equal, value, 0);
        self.check(failed, miss);
    }
}
