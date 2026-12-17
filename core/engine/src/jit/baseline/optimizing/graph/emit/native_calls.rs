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
            let frame_inputs = match &snapshot.inputs {
                SnapshotInputs::Stack(address) => *address,
                SnapshotInputs::Ssa(values) => {
                    let pairs: Vec<Pair> = values
                        .iter()
                        .map(|value| match value {
                            SnapshotValue::Concrete(pair) => *pair,
                            SnapshotValue::Virtual(_)
                            | SnapshotValue::VirtualArguments(..)
                            | SnapshotValue::VirtualClosure(_) => {
                                unreachable!(
                                    "escape analysis forbids virtual inputs across materializing calls"
                                )
                            }
                        })
                        .collect();
                    self.spill_values(&pairs)
                }
            };
            let slot = self.stack(size_of::<ActiveFrame>());
            let record = self.builder.ins().stack_addr(WORD, slot, 0);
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
            if let Some(iterations) = snapshot.loop_iterations {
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

    pub(super) fn emit_tail_call_depth_check(&mut self, depth: Value, miss: Block) {
        let tail_limit = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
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
        push_active_frame: bool,
        reclaim_roots: bool,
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
        let input_ptr = self.spill_values(inputs);
        let limit = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.activation,
            offset_of!(Activation, stack_floor) as i32,
        );
        let overflow = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, input_ptr, limit);
        self.check(overflow, miss);
        let prev_active =
            push_active_frame.then(|| self.push_active_frames(callers, saved, caller_depth, false));
        let root_bases =
            reclaim_roots.then(|| (self.root_count::<true>(), self.root_count::<false>()));
        let undefined = self.word(JsValue::undefined().jit_bits() as usize);
        let first = inputs.get(2).map_or(undefined, |value| value.bits);
        let second = inputs.get(3).map_or(undefined, |value| value.bits);
        let result = self.call_result.values(self.builder, 1);
        self.event(1);
        let args = [
            self.activation,
            input_ptr,
            inputs[0].bits,
            first,
            second,
            result,
            depth,
        ];
        if indirect_entry.is_none() {
            self.flush_const_mask_cache();
        }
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
        let caller_stack = callers
            .iter()
            .map(|s| unsafe { (*s.function).frame_stack() })
            .sum::<usize>()
            + unsafe { (*saved.function).frame_stack() };
        let saved_remaining = self.subtract_remaining_stack(caller_stack);
        self.roots_emitted = self.roots_emitted.wrapping_add(1);
        let call = if let Some(address) = indirect_entry {
            self.builder
                .ins()
                .call_indirect(self.signatures.call, address, &args)
        } else {
            let func_ref = self.self_func.expect("predeclared self-recursive FuncRef");
            self.builder.ins().call(func_ref, &args)
        };
        self.restore_remaining_stack(saved_remaining);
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
                    self.clobber_shared_global_values();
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
                    self.clobber_shared_global_values();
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
        let status = self.builder.inst_results(call)[0];
        let failed = self.builder.create_block();
        self.builder.set_cold_block(failed);
        let complete = self.builder.create_block();
        self.builder.ins().brif(status, complete, &[], failed, &[]);
        self.builder.switch_to_block(failed);
        self.emit_materialize_vclosure_chain(false);
        self.finish_exit(caller_exit, &mut FxHashMap::default());
        self.builder.switch_to_block(complete);
        let value = Pair::load(self.builder, result, 0);
        let value = if let Some((object_base, owned_base)) = root_bases {
            self.release_call_roots(value, object_base, owned_base)
        } else {
            value
        };
        self.builder
            .ins()
            .jump(returns, &[value.bits.into(), value.owner.into()]);
    }

    pub(super) fn release_call_roots(
        &mut self,
        value: Pair,
        object_base: Value,
        owned_base: Value,
    ) -> Pair {
        const OBJECT_THRESHOLD: i64 = 256;
        const OWNED_THRESHOLD: i64 = 512;
        const OWNED_MIN_BATCH: i64 = 16;
        const OWNED_URGENT_THRESHOLD: i64 = 1536;
        const _: () = assert!((OBJECT_THRESHOLD as usize).is_power_of_two());
        const _: () = assert!(OWNED_THRESHOLD == OBJECT_THRESHOLD * 2);

        let object_count = self.root_count::<true>();
        let owned_count = self.root_count::<false>();
        // Fast check: `object_count >= 256 || owned_count >= 512`.
        let owned_shifted = self.builder.ins().ushr_imm(owned_count, 1);
        let max_count = self.builder.ins().bor(object_count, owned_shifted);
        let any_high = self
            .builder
            .ins()
            .band_imm(max_count, !(OBJECT_THRESHOLD - 1));
        let done = self.builder.create_block();
        self.builder.append_block_param(done, WORD);
        let check_reclaim = self.builder.create_block();
        self.builder.set_cold_block(check_reclaim);
        self.builder
            .ins()
            .brif(any_high, check_reclaim, &[], done, &[value.owner.into()]);

        self.builder.switch_to_block(check_reclaim);
        let obj_high = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            object_count,
            OBJECT_THRESHOLD,
        );
        let obj_grew =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, object_count, object_base);
        let should_reclaim_objects = self.builder.ins().band(obj_high, obj_grew);
        let after_objects = self.builder.create_block();
        self.builder.set_cold_block(after_objects);
        self.builder.append_block_param(after_objects, WORD);
        let reclaim_objects = self.builder.create_block();
        self.builder.set_cold_block(reclaim_objects);
        self.builder.ins().brif(
            should_reclaim_objects,
            reclaim_objects,
            &[],
            after_objects,
            &[value.owner.into()],
        );

        self.builder.switch_to_block(reclaim_objects);
        let first = self.root_slot::<true>(object_base);
        let end = self.root_slot::<true>(object_count);
        let bytes = self.builder.ins().isub(end, first);
        let offset = self.builder.ins().isub(value.owner, first);
        let keep_object = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, offset, bytes);
        let preserve_object = self.builder.create_block();
        let drop_objects = self.builder.create_block();
        self.builder.set_cold_block(preserve_object);
        self.builder.set_cold_block(drop_objects);
        self.builder
            .ins()
            .brif(keep_object, preserve_object, &[], drop_objects, &[]);

        self.builder.switch_to_block(preserve_object);
        self.builder
            .ins()
            .store(MemFlags::trusted(), value.bits, first, 0);
        let kept_count = self.builder.ins().iadd_imm(object_base, 1);
        self.set_object_count(kept_count);
        self.builder.ins().jump(after_objects, &[first.into()]);

        self.builder.switch_to_block(drop_objects);
        self.set_object_count(object_base);
        self.builder
            .ins()
            .jump(after_objects, &[value.owner.into()]);

        self.builder.switch_to_block(after_objects);
        let owner = self.builder.block_params(after_objects)[0];

        // `owned_roots` holds only non-GC `JsString`/`BigInt`/`Symbol` values
        // (never traced by GC). Batch C-ABI reclamation to avoid calling
        // `release_call_roots` to drop 1-2 strings per recursive return.
        let owned_high = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            owned_count,
            OWNED_THRESHOLD,
        );
        let owned_grew =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, owned_count, owned_base);
        let owned_delta = self.builder.ins().isub(owned_count, owned_base);
        let owned_batch = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            owned_delta,
            OWNED_MIN_BATCH,
        );
        let owned_urgent = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            owned_count,
            OWNED_URGENT_THRESHOLD,
        );
        let owned_want = self.builder.ins().bor(owned_batch, owned_urgent);
        let owned_high_grew = self.builder.ins().band(owned_high, owned_grew);
        let should_reclaim_owned = self.builder.ins().band(owned_high_grew, owned_want);
        let reclaim_owned = self.builder.create_block();
        self.builder.set_cold_block(reclaim_owned);
        self.builder.ins().brif(
            should_reclaim_owned,
            reclaim_owned,
            &[],
            done,
            &[owner.into()],
        );

        self.builder.switch_to_block(reclaim_owned);
        // Fast-skip when the callee pushed exactly one owned root and returned
        // it (`owned_count == owned_base + 1 && owner == &roots.slots[owned_base]`):
        // `release_call_roots` would be a complete no-op.
        let owned_plus_one = self.builder.ins().iadd_imm(owned_base, 1);
        let single_root = self
            .builder
            .ins()
            .icmp(IntCC::Equal, owned_count, owned_plus_one);
        let first_owned = self.root_slot::<false>(owned_base);
        let is_first_owner = self.builder.ins().icmp(IntCC::Equal, owner, first_owned);
        let noop_reclaim = self.builder.ins().band(single_root, is_first_owner);
        let call_reclaim = self.builder.create_block();
        self.builder.set_cold_block(call_reclaim);
        self.builder
            .ins()
            .brif(noop_reclaim, done, &[owner.into()], call_reclaim, &[]);

        self.builder.switch_to_block(call_reclaim);
        let new_owner = self.helper(
            self.signatures.release_call_roots,
            runtime::release_call_roots as *const () as usize,
            &[self.activation, owned_base, owner],
        );
        self.builder.ins().jump(done, &[new_owner.into()]);

        self.builder.switch_to_block(done);
        let final_owner = self.builder.block_params(done)[0];
        Pair {
            bits: value.bits,
            owner: final_owner,
        }
    }

    pub(super) fn failed(&mut self) {
        let code = self.builder.ins().iconst(types::I8, 0);
        self.builder.ins().return_(&[code]);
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
        if arguments.contains(&self.activation) && helper_may_root(helper) {
            self.roots_emitted = self.roots_emitted.wrapping_add(1);
        }
        if forgets_facts(helper) {
            self.clobber();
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
        self.builder.switch_to_block(passed);
    }

    pub(super) fn require_nonzero(&mut self, value: Value, miss: Block) {
        let failed = self.builder.ins().icmp_imm(IntCC::Equal, value, 0);
        self.check(failed, miss);
    }
}
