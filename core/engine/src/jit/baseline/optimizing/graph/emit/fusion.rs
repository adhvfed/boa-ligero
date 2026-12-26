//! Combines several bytecodes into one emitted sequence.

use super::*;

pub(super) struct BoolBranchFusion {
    pub(super) branch_idx: usize,
    pub(super) target_pc: u32,
    pub(super) jump_on_neq: bool,
    pub(super) target_const: Option<bool>,
    pub(super) fallthrough_const: Option<bool>,
}

pub(super) struct IndexedArithFusion {
    pub(super) idx_op_index: usize,
    pub(super) lhs: super::super::RegisterOperand,
    pub(super) rhs: super::super::RegisterOperand,
    pub(super) arith: Binary,
}

impl Emitter<'_, '_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn find_leaf_object_literal_fusion(
        frame: &Frame<'_>,
        op_index: usize,
        pred_count: &[u32],
        backward_targets: &FxHashSet<u32>,
        opaque: &FxHashSet<u32>,
        loop_sites: &FxHashMap<u32, &runtime::loops::Site>,
    ) -> Option<LeafObjectLiteralFusion> {
        let ops = &frame.function.plan.operations;
        let op = &ops[op_index];
        let Step::EmptyObject(obj_reg) = op.step else {
            return None;
        };
        let keys = frame.function.plan.literals.get(&op.pc)?;
        if keys.len() != 2 {
            return None;
        }
        let can_fuse_step = |idx: usize| -> bool {
            idx < ops.len()
                && frame.can_return[idx]
                && ops[idx - 1].next == ops[idx].pc
                && ops[idx].target.is_none()
                && pred_count[idx] == 1
                && !backward_targets.contains(&ops[idx].pc)
                && !opaque.contains(&ops[idx].pc)
                && !loop_sites.contains_key(&ops[idx].pc)
                && !frame.virtual_edges.contains_key(&(idx - 1, ops[idx].pc))
                && !frame.merge_resets.contains_key(&ops[idx].pc)
        };
        let mut pending: Vec<(crate::vm::opcode::RegisterOperand, Option<LeafOperand>)> =
            Vec::new();
        let resolve = |pending: &[(crate::vm::opcode::RegisterOperand, Option<LeafOperand>)],
                       reg: crate::vm::opcode::RegisterOperand|
         -> Option<LeafOperand> {
            if u32::from(reg) == u32::from(obj_reg) {
                return None;
            }
            for &(r, val) in pending.iter().rev() {
                if u32::from(r) == u32::from(reg) {
                    return val;
                }
            }
            Some(LeafOperand::Reg(reg))
        };
        let mut arr_info: Option<(usize, u8)> = None;
        let mut concat_info: Option<(LeafOperand, LeafOperand, LeafOperand, u8)> = None;
        let mut scan = op_index + 1;
        let limit = (op_index + 9).min(ops.len());
        while scan < limit && (arr_info.is_none() || concat_info.is_none()) {
            if !can_fuse_step(scan) {
                return None;
            }
            match ops[scan].step {
                Step::Literal(dst, lit_idx) if u32::from(dst) != u32::from(obj_reg) => {
                    pending.push((dst, Some(LeafOperand::Literal(lit_idx))));
                    scan += 1;
                }
                Step::NewI32Array(arr_dst, array_index, (tmp, last_val))
                    if arr_info.is_none() && can_fuse_step(scan + 1) =>
                {
                    let Step::DefineOwnProperty(target, src, _) = ops[scan + 1].step else {
                        return None;
                    };
                    if u32::from(target) != u32::from(obj_reg)
                        || u32::from(arr_dst) != u32::from(src)
                        || u32::from(arr_dst) == u32::from(obj_reg)
                        || u32::from(tmp) == u32::from(obj_reg)
                    {
                        return None;
                    }
                    let &slot_index = frame.function.plan.literal_slots.get(&ops[scan + 1].pc)?;
                    if slot_index >= 2 {
                        return None;
                    }
                    arr_info = Some((array_index, slot_index as u8));
                    pending.push((arr_dst, None));
                    pending.push((
                        tmp,
                        Some(LeafOperand::ConstBits(JsValue::new(last_val).jit_bits())),
                    ));
                    scan += 2;
                }
                Step::Concat3(str_dst, a, b, third)
                    if concat_info.is_none() && can_fuse_step(scan + 1) =>
                {
                    let Step::DefineOwnProperty(target, src, _) = ops[scan + 1].step else {
                        return None;
                    };
                    if u32::from(target) != u32::from(obj_reg)
                        || u32::from(str_dst) != u32::from(src)
                        || u32::from(str_dst) == u32::from(obj_reg)
                    {
                        return None;
                    }
                    let &slot_index = frame.function.plan.literal_slots.get(&ops[scan + 1].pc)?;
                    if slot_index >= 2 {
                        return None;
                    }
                    let op_a = resolve(&pending, a)?;
                    let op_b = resolve(&pending, b)?;
                    let (op_c, lit_c) = match third {
                        ConcatThird::Register(c) => (resolve(&pending, c)?, None),
                        ConcatThird::Literal(c, lit_idx) => {
                            if u32::from(c) == u32::from(obj_reg) {
                                return None;
                            }
                            let save = (u32::from(c) != u32::from(str_dst)).then_some((c, lit_idx));
                            (LeafOperand::Literal(lit_idx), save)
                        }
                    };
                    concat_info = Some((op_a, op_b, op_c, slot_index as u8));
                    pending.push((str_dst, None));
                    if let Some((c, lit_idx)) = lit_c {
                        pending.push((c, Some(LeafOperand::Literal(lit_idx))));
                    }
                    scan += 2;
                }
                _ => return None,
            }
        }
        let (array_index, array_slot) = arr_info?;
        let (concat_a, concat_b, concat_c, concat_slot) = concat_info?;
        if array_slot == concat_slot {
            return None;
        }
        let end_index = scan - 1;
        let end_op = &ops[end_index];
        if !frame.blocks.contains_key(&end_op.next) {
            return None;
        }
        let live_after = frame.function.plan.live_registers(end_op.next);
        let mut seen_regs: FxHashSet<u32> = FxHashSet::default();
        let mut post_writes = Vec::new();
        for &(reg, val) in pending.iter().rev() {
            if !seen_regs.insert(u32::from(reg)) {
                continue;
            }
            if (live_after & (1_u64 << u32::from(reg))) != 0 {
                post_writes.push((reg, val?));
            }
        }
        Some(LeafObjectLiteralFusion {
            end_index,
            obj_reg,
            array_index,
            array_slot,
            concat_a,
            concat_b,
            concat_c,
            post_writes,
        })
    }

    pub(super) fn eval_leaf_operand(&mut self, frame: &Frame<'_>, operand: LeafOperand) -> Pair {
        match operand {
            LeafOperand::Reg(r) => frame.registers[usize::from(r)].get_pair(self.builder),
            LeafOperand::Literal(lit_idx) => {
                let literal = &frame.function.literals[&lit_idx];
                let bits = if let Some(name_idx) = type_name_index(literal) {
                    let owner_ptr = self.type_names + name_idx * size_of::<JsValue>();
                    // SAFETY: `self.type_names` points into `Tier::type_names: Box<[JsValue; 8]>`,
                    // which remains pinned and GC-traced for the tier's lifetime.
                    let bits = unsafe { (*(owner_ptr as *const JsValue)).jit_bits() } as usize;
                    self.word(bits)
                } else {
                    self.word(literal.jit_bits() as usize)
                };
                Pair { bits }
            }
            LeafOperand::ConstBits(bits) => self.immediate(bits),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_leaf_object_literal_fusion(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        fusion: &LeafObjectLiteralFusion,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
    ) -> bool {
        let ops = &frame.function.plan.operations;
        let op = &ops[op_index];
        let end_op = &ops[fusion.end_index];
        let miss = frame.construct_miss.unwrap_or_else(|| frame.misses[&op.pc]);
        if check_preemption {
            self.emit_preemption_check(miss);
        }
        if let Some(site) = loop_site {
            self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
            self.clobber();
            self.emit_loop_site(frame, site, callers);
        }
        let first = self.eval_leaf_operand(frame, fusion.concat_a);
        let second = self.eval_leaf_operand(frame, fusion.concat_b);
        let third = self.eval_leaf_operand(frame, fusion.concat_c);
        let keys = &frame.function.plan.literals[&op.pc];
        let meta = Box::new(ObjectLiteralMeta::new_with_i32_array(
            keys.clone(),
            fusion.array_index,
            fusion.array_slot,
        ));
        let lit_shape = meta
            .get_or_init(frame.function)
            .and_then(|(shape, _)| shape.with_shared(Clone::clone));
        let meta_ptr = self.word(std::ptr::from_ref(&*meta) as usize);
        self.dependencies.object_literals.push(meta);
        let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
        let bits = self.helper(
            self.signatures.new_object_literal_leaf,
            new_object_literal_i32_array_concat3 as *const () as usize,
            &[
                self.activation,
                function,
                meta_ptr,
                first.bits,
                second.bits,
                third.bits,
            ],
        );
        self.require_nonzero(bits, miss);
        let pair_tys = if fusion.array_slot == 0 {
            [KnownType::Object, KnownType::String]
        } else {
            [KnownType::String, KnownType::Object]
        };
        self.mark_field_rep_dirty_shape_if_widening(lit_shape, &pair_tys);
        self.invalidate_slot_cache_gc();
        let value = Pair { bits };
        frame.registers[usize::from(fusion.obj_reg)].set_pair(self.builder, value);
        for &(reg, operand) in &fusion.post_writes {
            let pair = self.eval_leaf_operand(frame, operand);
            frame.registers[usize::from(reg)].set_pair(self.builder, pair);
        }
        for fused_op in &ops[op_index..=fusion.end_index] {
            self.forget(frame.result_resets.get(&fused_op.pc));
        }
        let next = frame.blocks[&end_op.next];
        self.emit_edge_actions(frame, fusion.end_index, end_op.next, miss);
        if frame.construct_miss.is_none() {
            self.flush_field_rep_dirty(frame.misses[&end_op.next]);
            self.flush_const_deps_dirty(frame.misses[&end_op.next]);
        }
        self.builder.ins().jump(next, &[]);
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn find_deferred_object_literal_fusion(
        &self,
        frame: &Frame<'_>,
        op_index: usize,
        pred_count: &[u32],
        backward_targets: &FxHashSet<u32>,
        opaque: &FxHashSet<u32>,
        loop_sites: &FxHashMap<u32, &runtime::loops::Site>,
    ) -> Option<DeferredObjectLiteralFusion> {
        if frame.construct_miss.is_some()
            || self
                .deferred_literal_exit
                .is_some_and(|def| def.frame_ptr == std::ptr::from_ref(frame) as usize)
        {
            return None;
        }
        let ops = &frame.function.plan.operations;
        let op = &ops[op_index];
        let Step::EmptyObject(obj_reg) = op.step else {
            return None;
        };
        if !matches!(frame.registers[usize::from(obj_reg)], RegSlot::Boxed(_)) {
            return None;
        }
        let keys = frame.function.plan.literals.get(&op.pc)?;
        if keys.len() != 2 {
            return None;
        }
        if frame.virtual_edges.contains_key(&(op_index, op.next))
            || frame.merge_resets.contains_key(&op.next)
        {
            return None;
        }
        let obj_bit = 1_u64 << u32::from(obj_reg);
        let mut def0: Option<(usize, crate::vm::opcode::RegisterOperand, u8)> = None;
        let mut def1: Option<(usize, crate::vm::opcode::RegisterOperand)> = None;
        let limit = (op_index + 24).min(ops.len());
        for scan in (op_index + 1)..limit {
            let cur = &ops[scan];
            if !frame.can_return[scan]
                || ops[scan - 1].next != cur.pc
                || cur.target.is_some()
                || pred_count[scan] != 1
                || backward_targets.contains(&cur.pc)
                || opaque.contains(&cur.pc)
                || loop_sites.contains_key(&cur.pc)
                || frame.virtual_edges.contains_key(&(scan - 1, cur.pc))
                || frame.merge_resets.contains_key(&cur.pc)
            {
                return None;
            }
            if let Step::DefineOwnProperty(target, src, _) = cur.step
                && u32::from(target) == u32::from(obj_reg)
            {
                let &slot_index = frame.function.plan.literal_slots.get(&cur.pc)?;
                if slot_index >= 2 || u32::from(src) == u32::from(obj_reg) {
                    return None;
                }
                if let Some((_, _, slot0)) = def0 {
                    if slot_index as u8 == slot0 {
                        return None;
                    }
                    def1 = Some((scan, src));
                    break;
                }
                def0 = Some((scan, src, slot_index as u8));
                continue;
            }
            if ((cur.reads | cur.writes) & obj_bit) != 0 {
                return None;
            }
            match cur.step {
                Step::Return
                | Step::Jump
                | Step::Interpret
                | Step::CaseBranch(..)
                | Step::EmptyObject(..)
                | Step::Construct(..) => return None,
                Step::Call(_) => {
                    if frame.selected.boundary_calls.contains(&cur.pc)
                        || frame.selected.virtual_closures.contains_key(&cur.pc)
                        || frame.selected.vclosure_tail_calls.contains_key(&cur.pc)
                    {
                        return None;
                    }
                    if frame.selected.intrinsics.contains_key(&cur.pc) {
                        continue;
                    }
                    let site = frame.selected.calls.get(&cur.pc)?;
                    if site.boundary || site.targets.is_empty() {
                        return None;
                    }
                    let all_safe = site.targets.iter().all(|target| match target {
                        Call::SelfRecursive(_) => !self.self_materializes,
                        Call::Native(_, _, false, ..) => true,
                        Call::Inline(_, sub) => !sub.materializes,
                        _ => false,
                    });
                    if !all_safe {
                        return None;
                    }
                }
                _ => {}
            }
        }
        let (def0_index, src0, slot0) = def0?;
        let (def1_index, src1) = def1?;
        if !frame.blocks.contains_key(&ops[def1_index].next) {
            return None;
        }
        Some(DeferredObjectLiteralFusion {
            obj_reg,
            def0_index,
            def1_index,
            src0,
            src1,
            slot0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_deferred_object_literal_fusion(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        fusion: &DeferredObjectLiteralFusion,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
    ) -> bool {
        let ops = &frame.function.plan.operations;
        let op = &ops[op_index];
        let def1_op = &ops[fusion.def1_index];
        let entry_miss = frame.misses[&op.pc];
        if check_preemption {
            self.emit_preemption_check(entry_miss);
        }
        if let Some(site) = loop_site {
            self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
            self.clobber();
            self.emit_loop_site(frame, site, callers);
        }
        let keys = &frame.function.plan.literals[&op.pc];
        let meta = Box::new(ObjectLiteralMeta::new(keys.clone()));
        let lit_shape = meta
            .get_or_init(frame.function)
            .and_then(|(shape, _)| shape.with_shared(Clone::clone));
        let meta_ptr = std::ptr::from_ref(&*meta) as usize;
        self.dependencies.object_literals.push(meta);
        let function_ptr = std::ptr::from_ref(&**frame.function) as usize;

        let undef = self.immediate(JsValue::undefined().jit_bits());
        let obj_slot = frame.registers[usize::from(fusion.obj_reg)];
        obj_slot.set_pair(self.builder, undef);
        self.forget(frame.result_resets.get(&op.pc));

        let prev_deferred = self.deferred_literal_exit.replace(DeferredLiteralExit {
            frame_ptr: std::ptr::from_ref(frame) as usize,
            obj_reg: u32::from(fusion.obj_reg),
            meta_ptr,
            function_ptr,
            slot0: fusion.slot0,
            has_v0: false,
        });

        let mut cold_misses: Vec<(Block, Block, bool)> = Vec::new();
        for (k, step_op) in ops
            .iter()
            .enumerate()
            .take(fusion.def0_index)
            .skip(op_index + 1)
        {
            let deferred_miss = self.builder.create_block();
            self.builder.set_cold_block(deferred_miss);
            let step_next = self.create_block();
            let (_, fell) = self.operation_with_overrides(
                frame,
                k,
                step_op,
                callers,
                false,
                None,
                Some(step_next),
                Some(deferred_miss),
            );
            cold_misses.push((deferred_miss, frame.misses[&step_op.pc], false));
            debug_assert!(fell, "straight-line deferred literal op must fall through");
            self.builder.switch_to_block(step_next);
            if !self.field_rep_dirty.is_none() || self.const_deps_dirty {
                let post_miss = self.builder.create_block();
                self.builder.set_cold_block(post_miss);
                self.flush_field_rep_dirty(post_miss);
                self.flush_const_deps_dirty(post_miss);
                cold_misses.push((post_miss, frame.misses[&step_op.next], false));
            }
        }

        // Record slot0's value into `obj_reg` so it stays GC-rooted across `e1`.
        let v0 = frame.registers[usize::from(fusion.src0)].get_pair(self.builder);
        obj_slot.set_pair(self.builder, v0);
        self.forget(frame.result_resets.get(&ops[fusion.def0_index].pc));

        if let Some(def) = self.deferred_literal_exit.as_mut() {
            def.has_v0 = true;
        }
        for (k, step_op) in ops
            .iter()
            .enumerate()
            .take(fusion.def1_index)
            .skip(fusion.def0_index + 1)
        {
            let deferred_miss = self.builder.create_block();
            self.builder.set_cold_block(deferred_miss);
            let step_next = self.create_block();
            let (_, fell) = self.operation_with_overrides(
                frame,
                k,
                step_op,
                callers,
                false,
                None,
                Some(step_next),
                Some(deferred_miss),
            );
            cold_misses.push((deferred_miss, frame.misses[&step_op.pc], true));
            debug_assert!(fell, "straight-line deferred literal op must fall through");
            self.builder.switch_to_block(step_next);
            if !self.field_rep_dirty.is_none() || self.const_deps_dirty {
                let post_miss = self.builder.create_block();
                self.builder.set_cold_block(post_miss);
                self.flush_field_rep_dirty(post_miss);
                self.flush_const_deps_dirty(post_miss);
                cold_misses.push((post_miss, frame.misses[&step_op.next], true));
            }
        }
        self.deferred_literal_exit = prev_deferred;

        // Materialize the completed 2-field object literal in a single allocation.
        let v0_live = obj_slot.get_pair(self.builder);
        let v1_live = frame.registers[usize::from(fusion.src1)].get_pair(self.builder);
        let (a, b) = if fusion.slot0 == 0 {
            (v0_live.bits, v1_live.bits)
        } else {
            (v1_live.bits, v0_live.bits)
        };
        let func_val = self.word(function_ptr);
        let meta_val = self.word(meta_ptr);
        let t0 = frame.types.register(fusion.def0_index, fusion.src0);
        let t1 = frame.types.register(fusion.def1_index, fusion.src1);
        let pair_tys = if fusion.slot0 == 0 {
            [t0, t1]
        } else {
            [t1, t0]
        };
        #[cfg(not(feature = "trace"))]
        let inlined = unsafe { &*(meta_ptr as *const ObjectLiteralMeta) }
            .get_or_init(frame.function)
            .and_then(|(_, tpl)| tpl.as_ref())
            .and_then(|tpl| {
                self.emit_inline_nursery_alloc(
                    tpl,
                    lit_shape.as_ref(),
                    &[a, b],
                    pair_tys.iter().all(|t| t.is_non_owning()),
                    Some(&pair_tys),
                    false,
                    |this| {
                        this.helper(
                            this.signatures.fetch_captured_batch,
                            new_object_literal_2 as *const () as usize,
                            &[this.activation, func_val, meta_val, a, b],
                        )
                    },
                )
            });
        #[cfg(feature = "trace")]
        let inlined: Option<Value> = None;
        let bits = inlined.unwrap_or_else(|| {
            self.helper(
                self.signatures.fetch_captured_batch,
                new_object_literal_2 as *const () as usize,
                &[self.activation, func_val, meta_val, a, b],
            )
        });
        let def1_miss = self.builder.create_block();
        self.builder.set_cold_block(def1_miss);
        self.require_nonzero(bits, def1_miss);
        cold_misses.push((def1_miss, frame.misses[&def1_op.pc], true));
        self.mark_field_rep_dirty_shape_if_widening(lit_shape, &pair_tys);

        self.invalidate_slot_cache_gc();
        obj_slot.set_pair(self.builder, Pair { bits });
        self.forget(frame.result_resets.get(&def1_op.pc));
        let next = frame.blocks[&def1_op.next];
        self.emit_edge_actions(
            frame,
            fusion.def1_index,
            def1_op.next,
            frame.misses[&def1_op.pc],
        );
        self.flush_field_rep_dirty(frame.misses[&def1_op.next]);
        self.flush_const_deps_dirty(frame.misses[&def1_op.next]);
        self.builder.ins().jump(next, &[]);

        // Emit cold deopt materializers; each has a single dominating predecessor.
        for (deferred_miss, target_miss, has_v0) in cold_misses {
            self.builder.switch_to_block(deferred_miss);
            let undef_bits = self.word(JsValue::undefined().jit_bits() as usize);
            let (ma, mb) = if has_v0 {
                let saved_v0 = obj_slot.get_pair(self.builder).bits;
                if fusion.slot0 == 0 {
                    (saved_v0, undef_bits)
                } else {
                    (undef_bits, saved_v0)
                }
            } else {
                (undef_bits, undef_bits)
            };
            let func_v = self.word(function_ptr);
            let meta_v = self.word(meta_ptr);
            let mat_bits = self.helper(
                self.signatures.fetch_captured_batch,
                new_object_literal_2_deopt as *const () as usize,
                &[self.activation, func_v, meta_v, ma, mb],
            );
            obj_slot.set_pair(self.builder, Pair { bits: mat_bits });
            self.builder.ins().jump(target_miss, &[]);
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_literal_slot_fusion(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        target: crate::vm::opcode::RegisterOperand,
        slot_index: u32,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
    ) -> bool {
        let ops = &frame.function.plan.operations;
        let op = &ops[op_index];
        let next_index = op_index + 1;
        let next_op = &ops[next_index];
        let miss = frame.construct_miss.unwrap_or_else(|| frame.misses[&op.pc]);
        if check_preemption {
            self.emit_preemption_check(miss);
        }
        if let Some(site) = loop_site {
            self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
            self.clobber();
            self.emit_loop_site(frame, site, callers);
        }
        let target_pair = frame.registers[usize::from(target)].get_pair(self.builder);
        let owner_gc_box = self
            .builder
            .ins()
            .band_imm(target_pair.bits, JsValue::JIT_POINTER_MASK as i64);
        let data = verified_storage_data(self.builder, target_pair.bits);
        let slot_ptr = self
            .builder
            .ins()
            .iadd_imm(data, i64::from(slot_index) * size_of::<u64>() as i64);
        match op.step {
            Step::NewI32Array(_, array_index, (tmp, last_val)) => {
                let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                let index = self.word(array_index);
                self.invoke(
                    self.signatures.compact_roots,
                    new_i32_array_into_slot as *const () as usize,
                    &[self.activation, function, owner_gc_box, slot_ptr, index],
                );
                self.invalidate_slot_cache_gc();
                let last_bits = JsValue::new(last_val).jit_bits();
                frame.registers[usize::from(tmp)].set_const(self.builder, last_bits);
            }
            Step::Concat3(dst, a, b, third) => {
                let first = frame.registers[usize::from(a)].get_pair(self.builder);
                let second = frame.registers[usize::from(b)].get_pair(self.builder);
                let (third_pair, lit_dst) = match third {
                    ConcatThird::Register(c) => {
                        (frame.registers[usize::from(c)].get_pair(self.builder), None)
                    }
                    ConcatThird::Literal(c, lit_idx) => {
                        let literal = &frame.function.literals[&lit_idx];
                        let bits = if let Some(name_idx) = type_name_index(literal) {
                            let owner_ptr = self.type_names + name_idx * size_of::<JsValue>();
                            // SAFETY: `self.type_names` points into `Tier::type_names: Box<[JsValue; 8]>`,
                            // which remains pinned and GC-traced for the tier's lifetime.
                            let bits =
                                unsafe { (*(owner_ptr as *const JsValue)).jit_bits() } as usize;
                            self.word(bits)
                        } else {
                            self.word(literal.jit_bits() as usize)
                        };
                        (Pair { bits }, Some(c))
                    }
                };
                let ok = self.helper(
                    self.signatures.runtime_call,
                    concat_strings_3_into_slot as *const () as usize,
                    &[
                        owner_gc_box,
                        slot_ptr,
                        first.bits,
                        second.bits,
                        third_pair.bits,
                    ],
                );
                self.require_nonzero(ok, miss);
                self.invalidate_slot_cache_gc();
                if let Some(c) = lit_dst
                    && u32::from(c) != u32::from(dst)
                {
                    frame.registers[usize::from(c)].set_pair(self.builder, third_pair);
                }
            }
            _ => unreachable!("literal slot fusion only handles NewI32Array and Concat3"),
        }
        self.forget(frame.result_resets.get(&op.pc));
        self.forget(frame.result_resets.get(&next_op.pc));
        let next = frame.blocks[&next_op.next];
        self.emit_edge_actions(frame, next_index, next_op.next, miss);
        self.builder.ins().jump(next, &[]);
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn can_direct_dispatch_method(
        &self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        dst: crate::vm::opcode::RegisterOperand,
        src: crate::vm::opcode::RegisterOperand,
        index: usize,
        method: &MethodDispatch<'_>,
        stable_methods: u64,
    ) -> bool {
        // A single inlined target needs no selector once its prototype
        // check has moved to frame entry. Keep the usual load otherwise.
        let allow_epoch_mono = matches!(method.targets, [Call::Inline(..)] | [_, _, ..]);
        let eligible = match method.targets {
            [Call::Inline(..)] => stable_methods & self.known_valid_masks.inherited,
            [_, _, ..] => u64::MAX,
            _ => 0,
        };
        if u32::from(dst) == u32::from(src)
            || (!allow_epoch_mono && eligible == 0)
            || (self.inherited_valid_mask.is_none() && self.inherited_epoch_keys.is_empty())
        {
            return false;
        }
        let src_class = frame.classes.register(op_index, src);
        if frame.virtual_of(src_class).is_some()
            || frame.virtual_array_of(src_class).is_some()
            || (src_class != 0 && frame.const_objects.borrow().contains_key(&src_class))
        {
            return false;
        }
        let ic = &frame.function.code().ic[index];
        if ic.megamorphic.get()
            || self
                .ic_fallback_sites
                .contains(&(frame.function.code().debug_id, op.pc))
        {
            return false;
        }
        if !ic.native_own_snapshots().is_empty() {
            return false;
        }
        let inherited = ic.native_inherited_slots();
        if inherited.is_empty() {
            return false;
        }
        inherited.iter().all(|entry| {
            let matches_target = method.targets.iter().any(|target| {
                runtime::Key::from_value(&entry.value, target.function().key.arguments)
                    == Some(target.function().key)
            });
            if !matches_target {
                return false;
            }
            let key = inherited_value_key(entry);
            if allow_epoch_mono
                && self.inherited_epoch_keys.contains(&key)
                && slot_dep_is_valid(
                    entry.prototype,
                    &entry.field,
                    entry.value_bits(),
                    entry.chain_cell.as_ref(),
                )
            {
                return true;
            }
            self.inherited_valid_mask.is_some()
                && self
                    .inherited_values
                    .get(&key)
                    .is_some_and(|bit| eligible & bit != 0)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn find_direct_method_call_fusion(
        frame: &Frame<'_>,
        load_index: usize,
        dst: crate::vm::opcode::RegisterOperand,
        src: crate::vm::opcode::RegisterOperand,
        pred_count: &[u32],
        backward_targets: &FxHashSet<u32>,
        opaque: &FxHashSet<u32>,
        loop_sites: &FxHashMap<u32, &runtime::loops::Site>,
    ) -> Option<usize> {
        let ops = &frame.function.plan.operations;
        let load_op = &ops[load_index];
        let load_live = frame.function.plan.live_registers(load_op.pc);
        let mut k = load_index + 1;
        while k < ops.len() {
            let op = &ops[k];
            if !frame.can_return[k]
                || pred_count[k] != 1
                || ops[k - 1].next != op.pc
                || op.target.is_some()
                || backward_targets.contains(&op.pc)
                || opaque.contains(&op.pc)
                || loop_sites.contains_key(&op.pc)
                || frame.virtual_edges.contains_key(&(k - 1, op.pc))
                || frame.merge_resets.contains_key(&op.pc)
            {
                return None;
            }
            match op.step {
                Step::Call(argc) => {
                    if !frame.blocks.contains_key(&op.next)
                        || frame.selected.vclosure_tail_calls.contains_key(&op.pc)
                        || frame.selected.virtual_closures.contains_key(&op.pc)
                        || frame.selected.intrinsics.contains_key(&op.pc)
                    {
                        return None;
                    }
                    let site = frame.selected.calls.get(&op.pc)?;
                    if site.method.map(|m| m.pc) != Some(load_op.pc)
                        || site.boundary
                        || site.fn_call.is_some()
                    {
                        return None;
                    }
                    let first = op.depth.checked_sub(argc + 2)?;
                    if first + 1 < load_op.depth {
                        return None;
                    }
                    let call_live = frame.function.plan.live_registers(op.pc);
                    if (call_live & (1_u64 << u32::from(dst))) != 0 {
                        return None;
                    }
                    return Some(k);
                }
                Step::Push(reg) => {
                    // Only the callee operand can use the elided method register.
                    if op.depth < load_op.depth
                        || (u32::from(reg) == u32::from(dst) && op.depth != load_op.depth + 1)
                    {
                        return None;
                    }
                }
                Step::Primitive(Primitive::Constant(r, _)) => {
                    if u32::from(r) == u32::from(src)
                        || u32::from(r) == u32::from(dst)
                        || (load_live & (1_u64 << u32::from(r))) != 0
                    {
                        return None;
                    }
                }
                Step::Primitive(Primitive::Move(r, src_r)) => {
                    if u32::from(r) == u32::from(src)
                        || u32::from(r) == u32::from(dst)
                        || u32::from(src_r) == u32::from(dst)
                        || (load_live & (1_u64 << u32::from(r))) != 0
                    {
                        return None;
                    }
                }
                _ => return None,
            }
            k += 1;
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_direct_method_call_fusion(
        &mut self,
        frame: &Frame<'_>,
        load_index: usize,
        call_index: usize,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
    ) -> bool {
        let ops = &frame.function.plan.operations;
        let load_op = &ops[load_index];
        let call_op = &ops[call_index];
        let Step::Load(dst, src, index) = load_op.step else {
            unreachable!("direct method fusion starts with Step::Load");
        };
        let Step::Call(argc) = call_op.step else {
            unreachable!("direct method fusion ends with Step::Call");
        };
        let load_miss = frame
            .construct_miss
            .unwrap_or_else(|| frame.misses[&load_op.pc]);
        let call_miss = frame
            .construct_miss
            .unwrap_or_else(|| frame.misses[&call_op.pc]);
        if check_preemption {
            self.emit_preemption_check(load_miss);
        }
        if let Some(site) = loop_site {
            self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
            self.clobber();
            self.emit_loop_site(frame, site, callers);
        }
        let receiver = frame.registers[usize::from(src)].get_pair(self.builder);
        let receiver_ty = frame.reg_type(load_index, src);
        let facts = frame.receivers.get(&load_op.pc).copied();
        let zero_pair = Pair { bits: self.word(0) };
        for op in &ops[(load_index + 1)..call_index] {
            match op.step {
                Step::Push(r) => {
                    let value = if u32::from(r) == u32::from(dst) {
                        zero_pair
                    } else {
                        frame.registers[usize::from(r)].get_pair(self.builder)
                    };
                    frame.operands[op.depth].set(self.builder, value);
                }
                Step::Primitive(Primitive::Constant(r, bits)) => {
                    frame.registers[usize::from(r)].set_const(self.builder, bits);
                }
                Step::Primitive(Primitive::Move(r, src_r)) => {
                    frame.registers[usize::from(r)]
                        .move_from(self.builder, frame.registers[usize::from(src_r)]);
                }
                _ => unreachable!("unexpected op inside direct method fusion"),
            }
        }
        let direct = DirectMethodLoad {
            load_pc: load_op.pc,
            ic_index: index,
            receiver,
            receiver_ty,
            facts,
            load_miss,
        };
        if frame.construct_miss.is_none() {
            self.field_rep_dirty = FieldRepDirty::None;
            self.const_deps_dirty = false;
        }
        let ok = self.call_inner(
            frame,
            call_index,
            call_op,
            argc,
            callers,
            call_miss,
            Some(direct),
        );
        debug_assert!(ok, "direct method fusion call must succeed");
        let undefined = self.immediate(JsValue::undefined().jit_bits());
        frame.accumulator.set(self.builder, undefined);
        for op in &ops[load_index..=call_index] {
            self.forget(frame.result_resets.get(&op.pc));
        }
        let next = frame.blocks[&call_op.next];
        self.emit_edge_actions(frame, call_index, call_op.next, call_miss);
        if frame.construct_miss.is_none() {
            self.flush_field_rep_dirty(frame.misses[&call_op.next]);
            self.flush_const_deps_dirty(frame.misses[&call_op.next]);
        }
        self.builder.ins().jump(next, &[]);
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_frame_binding_init_batch(
        &mut self,
        frame: &Frame<'_>,
        start_index: usize,
        end_index: usize,
        init_count: usize,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
    ) -> bool {
        let ops = &frame.function.plan.operations;
        let first_op = &ops[start_index];
        let last_index = end_index - 1;
        let last_op = &ops[last_index];
        let miss = frame
            .construct_miss
            .unwrap_or_else(|| frame.misses[&first_op.pc]);
        if check_preemption {
            self.emit_preemption_check(miss);
        }
        if let Some(site) = loop_site {
            self.clobber();
            self.emit_loop_site(frame, site, callers);
        }
        let items_slot = self.stack(init_count * size_of::<FrameBindingInit>());
        let items_ptr = self.builder.ins().stack_addr(WORD, items_slot, 0);
        let mut has_def_var = false;
        let zero = self.word(0);
        let mut pending_regs: Vec<(usize, Pair)> = Vec::new();
        let mut init_bindings: Vec<(usize, usize)> = Vec::with_capacity(init_count);
        let mut item_idx = 0usize;
        for op in &ops[start_index..end_index] {
            match op.step {
                Step::Argument(dst, index) => {
                    let value = frame
                        .input(self.builder, index + 2)
                        .unwrap_or_else(|| self.immediate(JsValue::undefined().jit_bits()));
                    let dst_idx = usize::from(dst);
                    if let Some((_, pair)) = pending_regs.iter_mut().find(|(r, _)| *r == dst_idx) {
                        *pair = value;
                    } else {
                        pending_regs.push((dst_idx, value));
                    }
                }
                Step::Primitive(Primitive::Constant(dst, bits)) => {
                    let value = self.immediate(bits);
                    let dst_idx = usize::from(dst);
                    if let Some((_, pair)) = pending_regs.iter_mut().find(|(r, _)| *r == dst_idx) {
                        *pair = value;
                    } else {
                        pending_regs.push((dst_idx, value));
                    }
                }
                Step::Primitive(Primitive::Move(dst, src)) => {
                    let src_idx = usize::from(src);
                    let value = pending_regs
                        .iter()
                        .find(|(r, _)| *r == src_idx)
                        .map_or_else(
                            || frame.registers[src_idx].get_pair(self.builder),
                            |&(_, pair)| pair,
                        );
                    let dst_idx = usize::from(dst);
                    if let Some((_, pair)) = pending_regs.iter_mut().find(|(r, _)| *r == dst_idx) {
                        *pair = value;
                    } else {
                        pending_regs.push((dst_idx, value));
                    }
                }
                Step::PutLexical(src, binding) | Step::DefInitVar(src, binding) => {
                    let src_idx = usize::from(src);
                    let value = pending_regs
                        .iter()
                        .find(|(r, _)| *r == src_idx)
                        .map_or_else(
                            || frame.registers[src_idx].get_pair(self.builder),
                            |&(_, pair)| pair,
                        );
                    let base_off = (item_idx * size_of::<FrameBindingInit>()) as i32;
                    let flags = if frame.captured_slots.contains_key(&binding) {
                        FRAME_BINDING_INIT_WANT_SLOT
                    } else {
                        0
                    };
                    let binding_word = self.word(binding | flags);
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        binding_word,
                        items_ptr,
                        base_off + offset_of!(FrameBindingInit, binding) as i32,
                    );
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        value.bits,
                        items_ptr,
                        base_off + offset_of!(FrameBindingInit, bits) as i32,
                    );
                    init_bindings.push((item_idx, binding));
                    item_idx += 1;
                }
                Step::DefVar(binding) => {
                    has_def_var = true;
                    let base_off = (item_idx * size_of::<FrameBindingInit>()) as i32;
                    let flags = FRAME_BINDING_INIT_DEF_VAR
                        | if frame.captured_slots.contains_key(&binding) {
                            FRAME_BINDING_INIT_WANT_SLOT
                        } else {
                            0
                        };
                    let binding_word = self.word(binding | flags);
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        binding_word,
                        items_ptr,
                        base_off + offset_of!(FrameBindingInit, binding) as i32,
                    );
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        zero,
                        items_ptr,
                        base_off + offset_of!(FrameBindingInit, bits) as i32,
                    );
                    init_bindings.push((item_idx, binding));
                    item_idx += 1;
                }
                _ => unreachable!("batch contains only frame binding init and pure setup ops"),
            }
        }
        debug_assert_eq!(item_idx, init_count);
        let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
        let count_word = self.word(init_count);
        let wrote = self.helper(
            self.signatures.write_captured,
            init_frame_bindings_batch as *const () as usize,
            &[self.activation, function, items_ptr, count_word],
        );
        self.require_nonzero(wrote, miss);
        for (dst_idx, value) in pending_regs {
            frame.registers[dst_idx].set_pair(self.builder, value);
        }
        for (i, binding) in init_bindings {
            if let Some(&var) = frame.captured_slots.get(&binding) {
                let base_off = (i * size_of::<FrameBindingInit>()) as i32;
                let slot = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    items_ptr,
                    base_off + offset_of!(FrameBindingInit, slot_out) as i32,
                );
                self.builder.def_var(var, slot);
                self.nonzero.push(slot);
            }
        }
        if has_def_var {
            self.invalidate_slot_cache_all();
        }
        let next = frame.blocks.get(&last_op.next).copied().unwrap_or(miss);
        if next != miss {
            self.emit_edge_actions(frame, last_index, last_op.next, miss);
        }
        self.builder.ins().jump(next, &[]);
        next != miss
    }

    /// Detect a single-use `Step::Equal` immediately followed by a
    /// `Primitive::BooleanBranch` on the same dead destination register so the
    /// comparison can branch directly without materializing a boolean byte.
    pub(super) fn find_equal_branch_fusion(
        frame: &Frame<'_>,
        op_index: usize,
        pred_count: &[u32],
        backward_targets: &FxHashSet<u32>,
        opaque: &FxHashSet<u32>,
        loop_sites: &FxHashMap<u32, &runtime::loops::Site>,
    ) -> Option<BoolBranchFusion> {
        let ops = &frame.function.plan.operations;
        let op = &ops[op_index];
        if !frame.can_return[op_index] || op.target.is_some() {
            return None;
        }
        let (dst, invert) = match op.step {
            Step::Equal(dst, _, _, _, invert) => (dst, invert),
            Step::InstanceOf(dst, _, _) => (dst, false),
            Step::Not(dst) => (dst, true),
            _ => return None,
        };
        if u32::from(dst) >= 64 {
            return None;
        }
        Self::find_bool_branch_fusion_for(
            frame,
            op_index,
            dst,
            invert,
            pred_count,
            backward_targets,
            opaque,
            loop_sites,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn find_bool_branch_fusion_for(
        frame: &Frame<'_>,
        op_index: usize,
        dst: super::super::RegisterOperand,
        mut invert: bool,
        pred_count: &[u32],
        backward_targets: &FxHashSet<u32>,
        opaque: &FxHashSet<u32>,
        loop_sites: &FxHashMap<u32, &runtime::loops::Site>,
    ) -> Option<BoolBranchFusion> {
        let ops = &frame.function.plan.operations;
        let mut prev_idx = op_index;
        let mut branch_idx = op_index + 1;
        // Fold an optional intervening `Step::Not(dst)` (e.g. `if (!(x instanceof C))`
        // or `if (!(a === b))`) into the fused branch sense.
        if branch_idx < ops.len()
            && frame.can_return[branch_idx]
            && let Step::Not(not_reg) = ops[branch_idx].step
            && u32::from(not_reg) == u32::from(dst)
        {
            let not_op = &ops[branch_idx];
            if not_op.target.is_none()
                && ops[prev_idx].next == not_op.pc
                && pred_count[branch_idx] == 1
                && !backward_targets.contains(&not_op.pc)
                && !opaque.contains(&not_op.pc)
                && !loop_sites.contains_key(&not_op.pc)
                && !frame.virtual_edges.contains_key(&(prev_idx, not_op.pc))
                && !frame.merge_resets.contains_key(&not_op.pc)
            {
                invert = !invert;
                prev_idx = branch_idx;
                branch_idx += 1;
            }
        }
        if branch_idx >= ops.len() || !frame.can_return[branch_idx] {
            return None;
        }
        let branch_op = &ops[branch_idx];
        let Step::Primitive(Primitive::BooleanBranch(src, sense)) = branch_op.step else {
            return None;
        };
        if u32::from(src) != u32::from(dst)
            || ops[prev_idx].next != branch_op.pc
            || pred_count[branch_idx] != 1
            || backward_targets.contains(&branch_op.pc)
            || opaque.contains(&branch_op.pc)
            || loop_sites.contains_key(&branch_op.pc)
            || frame.virtual_edges.contains_key(&(prev_idx, branch_op.pc))
            || frame.merge_resets.contains_key(&branch_op.pc)
        {
            return None;
        }
        let target_pc = branch_op.target?;
        if !frame.blocks.contains_key(&target_pc)
            || !frame.blocks.contains_key(&branch_op.next)
            || frame.virtual_edges.contains_key(&(branch_idx, target_pc))
            || frame
                .virtual_edges
                .contains_key(&(branch_idx, branch_op.next))
        {
            return None;
        }
        let dst_bit = 1_u64 << u32::from(dst);
        let live_target = (frame.function.plan.live_registers(target_pc) & dst_bit) != 0;
        let live_next = (frame.function.plan.live_registers(branch_op.next) & dst_bit) != 0;
        if live_target && live_next {
            return None;
        }
        // Thread `Equal(r) -> BooleanBranch(r, sense) -> join_pc` when `join_pc` is
        // itself `BooleanBranch(r, sense2)` and `r` is dead on the threaded target
        // (the standard bytecode lowering of `if (a == b && c)` and `if (a == b || c)`).
        let mut resolved_target = target_pc;
        let mut resolved_target_const = live_target.then_some(sense);
        if live_target
            && let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc)
            && frame.can_return[t_idx]
            && !opaque.contains(&target_pc)
            && !backward_targets.contains(&target_pc)
            && !loop_sites.contains_key(&target_pc)
            && !frame.merge_resets.contains_key(&target_pc)
            && let Step::Primitive(Primitive::BooleanBranch(src2, sense2)) = ops[t_idx].step
            && u32::from(src2) == u32::from(dst)
        {
            let threaded = if sense == sense2 {
                ops[t_idx].target
            } else {
                Some(ops[t_idx].next)
            };
            if let Some(final_pc) = threaded
                && final_pc > branch_op.pc
                && frame.blocks.contains_key(&final_pc)
                && !frame.virtual_edges.contains_key(&(t_idx, final_pc))
                && !frame.virtual_edges.contains_key(&(branch_idx, final_pc))
                && (frame.function.plan.live_registers(final_pc) & dst_bit) == 0
            {
                resolved_target = final_pc;
                resolved_target_const = None;
            }
        }
        Some(BoolBranchFusion {
            branch_idx,
            target_pc: resolved_target,
            jump_on_neq: invert ^ !sense,
            target_const: resolved_target_const,
            fallthrough_const: live_next.then_some(!sense),
        })
    }

    /// Detect a pure branchless-eligible ternary diamond selecting between two
    /// own-data-property loads on the same receiver:
    ///   `[Equal(c, l, r, mode, inv);] BooleanBranch(c, sense) -> else_pc`
    ///   `then: [This(t1);] Load(res, obj, ic_a); Jump -> join_pc`
    ///   `else: [This(t2);] Load(res, obj, ic_b)` -> falls through to `join_pc`
    ///
    /// Evaluating both own-slot loads and combining via Cranelift `select`
    /// eliminates data-dependent branches and populates `slot_cache` with both
    /// fields (and `value_knowledge` with the condition result).
    pub(super) fn find_ternary_load_fusion(
        frame: &Frame<'_>,
        op_index: usize,
        pred_count: &[u32],
        backward_targets: &FxHashSet<u32>,
        opaque: &FxHashSet<u32>,
        loop_sites: &FxHashMap<u32, &runtime::loops::Site>,
    ) -> Option<TernaryLoadFusion> {
        let ops = &frame.function.plan.operations;
        let op = &ops[op_index];
        if !frame.can_return[op_index] {
            return None;
        }
        let check_interior = |idx: usize| -> bool {
            idx < ops.len()
                && frame.can_return[idx]
                && pred_count[idx] == 1
                && !backward_targets.contains(&ops[idx].pc)
                && !opaque.contains(&ops[idx].pc)
                && !loop_sites.contains_key(&ops[idx].pc)
                && !frame.merge_resets.contains_key(&ops[idx].pc)
        };
        let (branch_idx, cond, dead_cond_reg) = match op.step {
            Step::Equal(dst, left, right, mode, invert) => {
                if op.target.is_some() || u32::from(dst) >= 64 {
                    return None;
                }
                let b_idx = op_index + 1;
                if !check_interior(b_idx)
                    || op.next != ops[b_idx].pc
                    || frame.virtual_edges.contains_key(&(op_index, ops[b_idx].pc))
                {
                    return None;
                }
                let Step::Primitive(Primitive::BooleanBranch(src, sense)) = ops[b_idx].step else {
                    return None;
                };
                if u32::from(src) != u32::from(dst) {
                    return None;
                }
                (
                    b_idx,
                    TernaryCond::Equal {
                        left,
                        right,
                        mode,
                        pick_a_invert: invert ^ sense,
                    },
                    Some(dst),
                )
            }
            Step::Primitive(Primitive::BooleanBranch(src, sense)) => (
                op_index,
                TernaryCond::Bool {
                    src,
                    pick_a_invert: sense,
                },
                None,
            ),
            _ => return None,
        };

        let branch_op = &ops[branch_idx];
        let else_pc = branch_op.target?;
        let then_pc = branch_op.next;
        if frame.virtual_edges.contains_key(&(branch_idx, else_pc))
            || frame.virtual_edges.contains_key(&(branch_idx, then_pc))
        {
            return None;
        }

        // Parse arm A (fallthrough: `then_pc`).
        let a_start = branch_idx + 1;
        if !check_interior(a_start) || ops[a_start].pc != then_pc {
            return None;
        }
        let (a_this_reg, a_load_idx) = match ops[a_start].step {
            Step::This(t) => {
                let load_idx = a_start + 1;
                if ops[a_start].target.is_some()
                    || !check_interior(load_idx)
                    || ops[a_start].next != ops[load_idx].pc
                    || frame
                        .virtual_edges
                        .contains_key(&(a_start, ops[load_idx].pc))
                {
                    return None;
                }
                (Some(t), load_idx)
            }
            _ => (None, a_start),
        };
        let Step::Load(res_reg, a_obj, a_ic) = ops[a_load_idx].step else {
            return None;
        };
        if ops[a_load_idx].target.is_some()
            || !matches!(frame.registers[usize::from(res_reg)], RegSlot::Boxed(_))
        {
            return None;
        }
        if let Some(t) = a_this_reg
            && u32::from(t) != u32::from(a_obj)
        {
            return None;
        }
        let a_jump_idx = a_load_idx + 1;
        if !check_interior(a_jump_idx)
            || ops[a_load_idx].next != ops[a_jump_idx].pc
            || frame
                .virtual_edges
                .contains_key(&(a_load_idx, ops[a_jump_idx].pc))
        {
            return None;
        }
        if !matches!(ops[a_jump_idx].step, Step::Jump) {
            return None;
        }
        let join_pc = ops[a_jump_idx].target?;

        // Parse arm B (branch target: `else_pc`).
        let b_start = a_jump_idx + 1;
        if !check_interior(b_start) || ops[b_start].pc != else_pc {
            return None;
        }
        let (b_this_reg, b_load_idx) = match ops[b_start].step {
            Step::This(t) => {
                let load_idx = b_start + 1;
                if ops[b_start].target.is_some()
                    || !check_interior(load_idx)
                    || ops[b_start].next != ops[load_idx].pc
                    || frame
                        .virtual_edges
                        .contains_key(&(b_start, ops[load_idx].pc))
                {
                    return None;
                }
                (Some(t), load_idx)
            }
            _ => (None, b_start),
        };
        let Step::Load(res_reg_b, b_obj, b_ic) = ops[b_load_idx].step else {
            return None;
        };
        if u32::from(res_reg_b) != u32::from(res_reg)
            || ops[b_load_idx].target.is_some()
            || ops[b_load_idx].next != join_pc
            || !frame.blocks.contains_key(&join_pc)
            || frame.virtual_edges.contains_key(&(a_jump_idx, join_pc))
            || frame.virtual_edges.contains_key(&(b_load_idx, join_pc))
        {
            return None;
        }
        if let Some(t) = b_this_reg
            && u32::from(t) != u32::from(b_obj)
        {
            return None;
        }

        // Verify temporary registers from condition / `This` are dead at `join_pc`.
        let live_join = frame.function.plan.live_registers(join_pc);
        let dead_or_res = |r: crate::vm::opcode::RegisterOperand| -> bool {
            u32::from(r) == u32::from(res_reg)
                || (u32::from(r) < 64 && (live_join & (1_u64 << u32::from(r))) == 0)
        };
        if let Some(c) = dead_cond_reg
            && !dead_or_res(c)
        {
            return None;
        }
        if let Some(t) = a_this_reg
            && !dead_or_res(t)
        {
            return None;
        }
        if let Some(t) = b_this_reg
            && !dead_or_res(t)
        {
            return None;
        }

        // Require the exact same non-virtual receiver class on both arms and
        // pure own-data-property ICs so evaluating both loads never spurs deopts.
        let a_class = frame.classes.register(a_load_idx, a_obj);
        let b_class = frame.classes.register(b_load_idx, b_obj);
        if a_class == 0
            || a_class != b_class
            || frame.virtual_of(a_class).is_some()
            || frame.virtual_array_of(a_class).is_some()
            || frame.virtual_args_of(a_class).is_some()
            || frame.methods.contains_key(&ops[a_load_idx].pc)
            || frame.methods.contains_key(&ops[b_load_idx].pc)
        {
            return None;
        }
        let code = frame.function.code();
        for &ic_index in &[a_ic, b_ic] {
            if frame.function.string_prototype_slot(ic_index).is_some() {
                return None;
            }
            let ic = &code.ic[ic_index];
            if ic.native_own_snapshots().is_empty()
                || ic.has_observed_inherited()
                || !ic.native_inherited_slots().is_empty()
            {
                return None;
            }
        }

        let uses_this = a_this_reg.is_some() || b_this_reg.is_some();
        let receiver_reg = if a_this_reg.is_none() { a_obj } else { b_obj };
        Some(TernaryLoadFusion {
            cond,
            a_load_idx,
            b_load_idx,
            uses_this,
            receiver_reg,
            res_reg,
            a_ic,
            b_ic,
            join_pc,
        })
    }

    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn emit_ternary_arm_load(
        &mut self,
        frame: &Frame<'_>,
        load_idx: usize,
        ic_index: usize,
        receiver: Pair,
        receiver_ty: KnownType,
        src_alias: u32,
        transient: bool,
        transient_shared: bool,
        no_gc_object: bool,
        miss: Block,
    ) -> Pair {
        let op = &frame.function.plan.operations[load_idx];
        let name = &frame.function.code().ic[ic_index].name;
        if src_alias != 0
            && !self.slot_cache.is_empty()
            && let Some(cached) = self.slot_cache.get(&(src_alias, name.clone())).copied()
        {
            let direct_ok = cached.non_owning
                || (cached.object_or_null && (self.no_gc || no_gc_object))
                || match cached.kind {
                    SlotCacheKind::Rooted => true,
                    SlotCacheKind::NoGcObject => no_gc_object,
                    SlotCacheKind::TransientShared => transient || transient_shared,
                    SlotCacheKind::Transient => transient,
                };
            if direct_ok {
                return cached.value;
            }
            let upgrade_no_gc = no_gc_object && !self.no_gc;
            let upgraded = self.retain_cached_pair(cached.value, upgrade_no_gc, miss);
            let upgraded_kind = if upgrade_no_gc && !cached.non_owning {
                SlotCacheKind::NoGcObject
            } else {
                SlotCacheKind::Rooted
            };
            self.slot_cache.insert(
                (src_alias, name.clone()),
                CachedSlot {
                    value: upgraded,
                    kind: upgraded_kind,
                    is_index_or_length: cached.is_index_or_length,
                    source_facts: cached.source_facts,
                    non_owning: cached.non_owning,
                    object_or_null: cached.object_or_null,
                    dst_alias: cached.dst_alias,
                },
            );
            return upgraded;
        }
        let facts = frame.receivers.get(&op.pc).copied();
        let (value, load_non_owning, load_object_or_null) = self.load(
            frame.function,
            Some(op.pc),
            ic_index,
            receiver,
            receiver_ty,
            None,
            facts,
            transient,
            transient_shared,
            no_gc_object,
            miss,
        );
        if src_alias != 0 {
            let kind = if load_non_owning {
                SlotCacheKind::Rooted
            } else if !transient && !transient_shared {
                if no_gc_object && !self.no_gc {
                    SlotCacheKind::NoGcObject
                } else {
                    SlotCacheKind::Rooted
                }
            } else {
                SlotCacheKind::TransientShared
            };
            let is_index_or_length = *name == StaticJsStrings::LENGTH
                || matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_));
            let dst_class = frame.classes.result(load_idx, 0);
            let dst_alias = self.alias_for_class(frame, dst_class);
            self.slot_cache.insert(
                (src_alias, name.clone()),
                CachedSlot {
                    value,
                    kind,
                    is_index_or_length,
                    source_facts: None,
                    non_owning: load_non_owning,
                    object_or_null: load_object_or_null,
                    dst_alias,
                },
            );
        }
        value
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_ternary_load_fusion(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        fusion: TernaryLoadFusion,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
    ) {
        let ops = &frame.function.plan.operations;
        let op = &ops[op_index];
        let miss = frame.construct_miss.unwrap_or_else(|| frame.misses[&op.pc]);
        if check_preemption {
            self.emit_preemption_check(miss);
        }
        if let Some(site) = loop_site {
            self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
            self.clobber();
            self.emit_loop_site(frame, site, callers);
        }
        let pick_a = match fusion.cond {
            TernaryCond::Equal {
                left,
                right,
                mode,
                pick_a_invert,
            } => {
                let left_alias =
                    self.alias_for_class(frame, frame.classes.register(op_index, left));
                let right_alias =
                    self.alias_for_class(frame, frame.classes.register(op_index, right));
                self.equality_typed(
                    frame.registers[usize::from(left)],
                    frame.reg_type(op_index, left),
                    left_alias,
                    frame.registers[usize::from(right)],
                    frame.reg_type(op_index, right),
                    right_alias,
                    mode,
                    pick_a_invert,
                    miss,
                )
            }
            TernaryCond::Bool { src, pick_a_invert } => {
                let truth = self.read_bool_truth(
                    frame.registers[usize::from(src)],
                    frame.reg_type(op_index, src),
                );
                if pick_a_invert {
                    self.builder.ins().bxor_imm(truth, 1)
                } else {
                    truth
                }
            }
        };

        let (receiver, receiver_ty) = if fusion.uses_this {
            let this = frame.input(self.builder, 0).expect("this input");
            let known_object = frame.input_types.first().is_some_and(|ty| ty.is_object())
                || frame.input_virtuals.first().is_some_and(Option::is_some);
            if frame.staged_init.is_none() && !frame.function.code().strict() && !known_object {
                if let Some(checked_var) = frame.this_checked {
                    let checked = self.builder.use_var(checked_var);
                    let ok = self.builder.create_block();
                    let verify = self.builder.create_block();
                    self.builder.set_cold_block(verify);
                    self.builder.ins().brif(checked, ok, &[], verify, &[]);
                    self.builder.switch_to_block(verify);
                    let tag = self.tag(this.bits);
                    let invalid = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        tag,
                        jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                    );
                    let pass = self.builder.create_block();
                    self.builder.set_cold_block(pass);
                    self.builder.ins().brif(invalid, miss, &[], pass, &[]);
                    self.builder.switch_to_block(pass);
                    let one = self.word(1);
                    self.builder.def_var(checked_var, one);
                    self.builder.ins().jump(ok, &[]);
                    self.builder.switch_to_block(ok);
                } else {
                    let tag = self.tag(this.bits);
                    let invalid = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        tag,
                        jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                    );
                    self.check(invalid, miss);
                }
            }
            let this_ty = frame
                .input_types
                .first()
                .copied()
                .unwrap_or(KnownType::Any)
                .refine_object();
            (this, this_ty)
        } else {
            let pair = frame.registers[usize::from(fusion.receiver_reg)].get_pair(self.builder);
            let ty = frame.reg_type(op_index, fusion.receiver_reg);
            (pair, ty)
        };

        let a_pc = ops[fusion.a_load_idx].pc;
        let b_pc = ops[fusion.b_load_idx].pc;
        let is_transient = |pc: u32| {
            frame.function.plan.transient_loads.contains(&pc)
                || (frame.staged_init.is_none()
                    && frame.virtuals.is_empty()
                    && frame.function.plan.store_transient_loads.contains(&pc))
        };
        let is_transient_shared =
            |pc: u32| is_transient(pc) || frame.transient_shared_loads.contains(&pc);
        let transient = is_transient(a_pc) && is_transient(b_pc);
        let transient_shared = is_transient_shared(a_pc) && is_transient_shared(b_pc);
        let no_gc_object = self.no_gc
            || (frame.no_gc_object_loads.contains(&a_pc)
                && frame.no_gc_object_loads.contains(&b_pc));

        let Step::Load(_, a_obj, _) = ops[fusion.a_load_idx].step else {
            unreachable!();
        };
        let src_class = frame.classes.register(fusion.a_load_idx, a_obj);
        let src_alias = self.alias_for_class(frame, src_class);

        let val_a = self.emit_ternary_arm_load(
            frame,
            fusion.a_load_idx,
            fusion.a_ic,
            receiver,
            receiver_ty,
            src_alias,
            transient,
            transient_shared,
            no_gc_object,
            miss,
        );
        let val_b = self.emit_ternary_arm_load(
            frame,
            fusion.b_load_idx,
            fusion.b_ic,
            receiver,
            receiver_ty,
            src_alias,
            transient,
            transient_shared,
            no_gc_object,
            miss,
        );

        let selected = self.builder.ins().select(pick_a, val_a.bits, val_b.bits);
        frame.registers[usize::from(fusion.res_reg)]
            .set_pair(self.builder, Pair { bits: selected });
        for fused_op in &ops[op_index..=fusion.b_load_idx] {
            self.forget(frame.result_resets.get(&fused_op.pc));
        }
        self.builder.ins().jump(frame.blocks[&fusion.join_pc], &[]);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_equal_branch_fusion(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        branch_idx: usize,
        target_pc: u32,
        jump_on_neq: bool,
        target_const: Option<bool>,
        fallthrough_const: Option<bool>,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
    ) -> (Option<EqKey>, Option<(Value, bool)>) {
        let ops = &frame.function.plan.operations;
        let op = &ops[op_index];
        let branch_op = &ops[branch_idx];
        let miss = frame.construct_miss.unwrap_or_else(|| frame.misses[&op.pc]);
        if check_preemption {
            self.emit_preemption_check(miss);
        }
        if let Some(site) = loop_site {
            self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
            self.clobber();
            self.emit_loop_site(frame, site, callers);
        }
        let target_dest = frame.blocks[&target_pc];
        let fallthrough_dest = frame.blocks[&branch_op.next];
        let target_block = if target_const.is_some() {
            self.create_block()
        } else {
            target_dest
        };
        let fallthrough_block = if fallthrough_const.is_some() {
            self.create_block()
        } else {
            fallthrough_dest
        };
        let (eq_block, neq_block) = if jump_on_neq {
            (fallthrough_block, target_block)
        } else {
            (target_block, fallthrough_block)
        };
        let (dst, const_key, null_checked_bits) = match op.step {
            Step::Equal(dst, left, right, mode, _) => {
                for fused in &ops[op_index..=branch_idx] {
                    self.forget(frame.result_resets.get(&fused.pc));
                }
                let left_ty = frame.reg_type(op_index, left);
                let right_ty = frame.reg_type(op_index, right);
                let left_slot = frame.registers[usize::from(left)];
                let right_slot = frame.registers[usize::from(right)];
                let is_null_side = |t: KnownType| match mode {
                    Equality::Strict => t.is_null_const(),
                    Equality::Loose => t.is_nullish(),
                    Equality::Value => false,
                };
                let null_checked_bits = if is_null_side(right_ty)
                    && let RegSlot::Boxed(slot) = left_slot
                {
                    Some((slot.get(self.builder).bits, jump_on_neq))
                } else if is_null_side(left_ty)
                    && let RegSlot::Boxed(slot) = right_slot
                {
                    Some((slot.get(self.builder).bits, jump_on_neq))
                } else {
                    None
                };
                let left_alias =
                    self.alias_for_class(frame, frame.classes.register(op_index, left));
                let right_alias =
                    self.alias_for_class(frame, frame.classes.register(op_index, right));
                let key = self.branch_equality_typed(
                    left_slot,
                    left_ty,
                    left_alias,
                    right_slot,
                    right_ty,
                    right_alias,
                    mode,
                    eq_block,
                    neq_block,
                    miss,
                );
                (dst, key, null_checked_bits)
            }
            Step::InstanceOf(dst, left, right) => {
                let lhs_facts = frame.receivers.get(&op.pc).copied();
                let lhs_class = frame.classes.register(op_index, left);
                let rhs_class = frame.classes.register(op_index, right);
                let rhs_const_obj = (rhs_class != 0)
                    .then(|| frame.const_objects.borrow().get(&rhs_class).cloned())
                    .flatten();
                let left_pair = frame.registers[usize::from(left)].get_pair(self.builder);
                let lhs_known_object =
                    self.is_known_object(frame.reg_type(op_index, left), left_pair.bits);
                let non_null_info = if let RegSlot::Boxed(_) = frame.registers[usize::from(left)] {
                    Some((left_pair.bits, !jump_on_neq))
                } else {
                    None
                };
                let right_pair = frame.registers[usize::from(right)].get_pair(self.builder);
                for fused in &ops[op_index..=branch_idx] {
                    self.forget(frame.result_resets.get(&fused.pc));
                }
                self.emit_instance_of_branch(
                    frame,
                    left_pair,
                    lhs_class,
                    lhs_known_object,
                    right_pair,
                    rhs_const_obj.as_ref(),
                    lhs_facts,
                    eq_block,
                    neq_block,
                    miss,
                );
                (dst, None, non_null_info)
            }
            Step::Not(dst) => {
                let non_null_info = if let RegSlot::Boxed(slot) = frame.registers[usize::from(dst)]
                {
                    Some((slot.get(self.builder).bits, !jump_on_neq))
                } else {
                    None
                };
                for fused in &ops[op_index..=branch_idx] {
                    self.forget(frame.result_resets.get(&fused.pc));
                }
                if frame
                    .virtual_of(frame.classes.register(op_index, dst))
                    .is_some()
                {
                    self.builder.ins().jump(eq_block, &[]);
                } else {
                    let truth = self.read_bool_truth(
                        frame.registers[usize::from(dst)],
                        frame.reg_type(op_index, dst),
                    );
                    self.builder
                        .ins()
                        .brif(truth, eq_block, &[], neq_block, &[]);
                }
                (dst, None, non_null_info)
            }
            _ => unreachable!(
                "branch fusion starts with Step::Equal, Step::InstanceOf, or Step::Not"
            ),
        };
        if let Some(value) = target_const {
            self.builder.switch_to_block(target_block);
            let constant = self.builder.ins().iconst(types::I8, i64::from(value));
            frame.registers[usize::from(dst)].set_bool(self.builder, constant);
            self.builder.ins().jump(target_dest, &[]);
        }
        if let Some(value) = fallthrough_const {
            self.builder.switch_to_block(fallthrough_block);
            let constant = self.builder.ins().iconst(types::I8, i64::from(value));
            frame.registers[usize::from(dst)].set_bool(self.builder, constant);
            self.builder.ins().jump(fallthrough_dest, &[]);
        }
        (const_key, null_checked_bits)
    }

    /// Detects `Binary(tmp, lhs, rhs, Add|Sub)` immediately followed by
    /// `LoadIndexed(dst, obj, tmp, ic)` or `StoreIndexed(obj, tmp, src, ic)`
    /// where `tmp` is dead after the indexed operation (e.g. `arr[k + 5]`).
    ///
    /// Fusing the pair computes the unboxed `i32` index directly via checked
    /// `sadd_overflow` / `ssub_overflow`, eliminating intermediate boxing,
    /// redundant `read_exact_index` unboxing, and cold float/string fallbacks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn find_indexed_arith_fusion(
        &self,
        frame: &Frame<'_>,
        op_index: usize,
        pred_count: &[u32],
        backward_targets: &FxHashSet<u32>,
        opaque: &FxHashSet<u32>,
        loop_sites: &FxHashMap<u32, &runtime::loops::Site>,
    ) -> Option<IndexedArithFusion> {
        let ops = &frame.function.plan.operations;
        let op = &ops[op_index];
        if !frame.can_return[op_index] || op.target.is_some() {
            return None;
        }
        let Step::Primitive(Primitive::Binary(tmp, lhs, rhs, arith @ (Binary::Add | Binary::Sub))) =
            op.step
        else {
            return None;
        };
        if u32::from(tmp) >= 64 {
            return None;
        }
        let lhs_ty = frame.reg_type(op_index, lhs);
        let rhs_ty = frame.reg_type(op_index, rhs);
        if lhs_ty.is_float()
            || rhs_ty.is_float()
            || matches!(lhs_ty.kind(), KnownType::String | KnownType::TypeName)
            || matches!(rhs_ty.kind(), KnownType::String | KnownType::TypeName)
        {
            return None;
        }
        let idx_op_index = op_index + 1;
        if idx_op_index >= ops.len() || !frame.can_return[idx_op_index] {
            return None;
        }
        let idx_op = &ops[idx_op_index];
        if idx_op.target.is_some()
            || op.next != idx_op.pc
            || pred_count[idx_op_index] != 1
            || backward_targets.contains(&idx_op.pc)
            || opaque.contains(&idx_op.pc)
            || loop_sites.contains_key(&idx_op.pc)
            || frame.virtual_edges.contains_key(&(op_index, idx_op.pc))
            || frame.merge_resets.contains_key(&idx_op.pc)
            || !frame.blocks.contains_key(&idx_op.next)
        {
            return None;
        }
        if !self.allow_speculate_ic
            || self
                .ic_fallback_sites
                .contains(&(frame.function.code().debug_id, idx_op.pc))
        {
            return None;
        }
        let tmp_bit = 1_u64 << u32::from(tmp);
        let live_after = frame.function.plan.live_registers(idx_op.next);
        match idx_op.step {
            Step::LoadIndexed(dst, object, index, _) => {
                if u32::from(index) != u32::from(tmp) || u32::from(object) == u32::from(tmp) {
                    return None;
                }
                if u32::from(dst) != u32::from(tmp) && (live_after & tmp_bit) != 0 {
                    return None;
                }
                let obj_class = frame.classes.register(idx_op_index, object);
                if frame.virtual_args_of(obj_class).is_some()
                    || frame.virtual_array_of(obj_class).is_some()
                {
                    return None;
                }
            }
            Step::StoreIndexed(object, index, src, _) => {
                if u32::from(index) != u32::from(tmp)
                    || u32::from(object) == u32::from(tmp)
                    || u32::from(src) == u32::from(tmp)
                {
                    return None;
                }
                if (live_after & tmp_bit) != 0 {
                    return None;
                }
                let obj_class = frame.classes.register(idx_op_index, object);
                if frame.virtual_array_of(obj_class).is_some() {
                    return None;
                }
            }
            _ => return None,
        }
        Some(IndexedArithFusion {
            idx_op_index,
            lhs,
            rhs,
            arith,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_indexed_arith_fusion(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        fusion: &IndexedArithFusion,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
    ) -> bool {
        let ops = &frame.function.plan.operations;
        let op = &ops[op_index];
        let idx_op = &ops[fusion.idx_op_index];
        // Deopt before `Binary` (at `op.pc`) so the interpreter replays both
        // `tmp = lhs +- rhs` and the indexed access without a missing `tmp`.
        let add_miss = frame.construct_miss.unwrap_or_else(|| frame.misses[&op.pc]);
        if check_preemption {
            self.emit_preemption_check(add_miss);
        }
        if let Some(site) = loop_site {
            self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
            self.clobber();
            self.emit_loop_site(frame, site, callers);
        }

        let arith_miss = self.builder.create_block();
        self.builder.set_cold_block(arith_miss);
        let lhs_slot = frame.registers[usize::from(fusion.lhs)];
        let rhs_slot = frame.registers[usize::from(fusion.rhs)];
        let lhs_ty = frame.reg_type(op_index, fusion.lhs);
        let rhs_ty = frame.reg_type(op_index, fusion.rhs);
        let left = self.read_i32_deopt(lhs_slot, lhs_ty, arith_miss);
        let right = self.read_i32_deopt(rhs_slot, rhs_ty, arith_miss);
        let (index, overflow) = match fusion.arith {
            Binary::Add => self.builder.ins().sadd_overflow(left, right),
            Binary::Sub => self.builder.ins().ssub_overflow(left, right),
            _ => unreachable!("indexed arith fusion only matches Add/Sub"),
        };
        self.check(overflow, arith_miss);

        let array_shape_inline = frame
            .function
            .realm
            .intrinsics()
            .templates()
            .array()
            .shape()
            .jit_raw_shape(true);

        match idx_op.step {
            Step::LoadIndexed(dst, object, _, ic_index) => {
                let obj_class = frame.classes.register(fusion.idx_op_index, object);
                let obj_alias = self.alias_for_class(frame, obj_class);
                let obj_ty = frame.reg_type(fusion.idx_op_index, object);
                let known_inline_array = obj_ty.as_object_shape() == Some(array_shape_inline);
                let known_array = (obj_alias != 0)
                    .then(|| self.known_arrays.get(&obj_alias).copied())
                    .flatten()
                    .or(known_inline_array.then_some(KnownArray::Static));
                let record_var = (obj_alias != 0 && known_array.is_none())
                    .then(|| self.builder.declare_var(types::I8));
                let obj_pair = frame.registers[usize::from(object)].get_pair(self.builder);
                let transient = frame.function.plan.transient_loads.contains(&idx_op.pc)
                    || frame.transient_shared_loads.contains(&idx_op.pc)
                    || (frame.staged_init.is_none()
                        && frame.virtuals.is_empty()
                        && frame
                            .function
                            .plan
                            .store_transient_loads
                            .contains(&idx_op.pc));
                let no_gc_object = self.no_gc || frame.no_gc_object_loads.contains(&idx_op.pc);
                let observed_kind = frame
                    .function
                    .code()
                    .element_ic
                    .get(ic_index)
                    .and_then(crate::vm::ElementIC::indexed_kind);
                let value = self.load_indexed(
                    frame.function,
                    idx_op.pc,
                    obj_pair,
                    obj_ty.is_object(),
                    known_array,
                    record_var,
                    index,
                    0,
                    transient,
                    no_gc_object,
                    observed_kind,
                    add_miss,
                );
                if let Some(var) = record_var {
                    self.known_arrays
                        .insert(obj_alias, KnownArray::Guarded(var));
                } else if known_inline_array && obj_alias != 0 {
                    self.known_arrays
                        .entry(obj_alias)
                        .or_insert(KnownArray::Static);
                }
                frame.registers[usize::from(dst)].set_pair(self.builder, value);
            }
            Step::StoreIndexed(object, _, src, ic_index) => {
                let obj_class = frame.classes.register(fusion.idx_op_index, object);
                let obj_alias = self.alias_for_class(frame, obj_class);
                let obj_ty = frame.reg_type(fusion.idx_op_index, object);
                let known_inline_array = obj_ty.as_object_shape() == Some(array_shape_inline);
                let known_array = (obj_alias != 0)
                    .then(|| self.known_arrays.get(&obj_alias).copied())
                    .flatten()
                    .or(known_inline_array.then_some(KnownArray::Static));
                let record_var = (obj_alias != 0 && known_array.is_none())
                    .then(|| self.builder.declare_var(types::I8));
                let src_ty = frame.reg_type(fusion.idx_op_index, src);
                let obj_pair = frame.registers[usize::from(object)].get_pair(self.builder);
                let observed_kind = frame
                    .function
                    .code()
                    .element_ic
                    .get(ic_index)
                    .and_then(crate::vm::ElementIC::indexed_kind);
                self.store_indexed(
                    &frame.function.realm,
                    obj_pair,
                    obj_ty.is_object(),
                    known_array,
                    record_var,
                    index,
                    frame.registers[usize::from(src)],
                    src_ty,
                    observed_kind,
                    add_miss,
                );
                if let Some(var) = record_var {
                    self.known_arrays
                        .insert(obj_alias, KnownArray::Guarded(var));
                } else if known_inline_array && obj_alias != 0 {
                    self.known_arrays
                        .entry(obj_alias)
                        .or_insert(KnownArray::Static);
                }
                self.slot_cache_mutated.record_index_or_length();
                self.slot_cache_allocated = true;
                self.downgrade_hoisted_dense_arrays();
                self.slot_cache.retain(|_, entry| {
                    entry.kind == SlotCacheKind::Rooted && !entry.is_index_or_length
                });
            }
            _ => unreachable!("indexed arith fusion ends with LoadIndexed or StoreIndexed"),
        }

        self.forget(frame.result_resets.get(&op.pc));
        self.forget(frame.result_resets.get(&idx_op.pc));
        let next = frame.blocks[&idx_op.next];
        let next_miss = frame
            .construct_miss
            .unwrap_or_else(|| frame.misses[&idx_op.next]);
        self.emit_edge_actions(frame, fusion.idx_op_index, idx_op.next, next_miss);
        if frame.construct_miss.is_none() {
            self.flush_field_rep_dirty(frame.misses[&idx_op.next]);
            self.flush_const_deps_dirty(frame.misses[&idx_op.next]);
        }
        self.builder.ins().jump(next, &[]);

        // Cold deopt block if either operand was non-i32 or `lhs +- rhs` overflowed:
        // mark `idx_op.pc` as IC fallback so recompilation will not re-fuse this site.
        self.builder.switch_to_block(arith_miss);
        self.emit_ic_deopt(frame.function, idx_op.pc, true, add_miss);
        true
    }
}
