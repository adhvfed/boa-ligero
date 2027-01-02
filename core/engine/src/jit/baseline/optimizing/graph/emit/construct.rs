//! `new` expressions.

use super::*;

impl Emitter<'_, '_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn construct(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        argc: usize,
        callers: &[&Snapshot],
        miss: Block,
    ) -> bool {
        let Some(site) = frame.selected.constructs.get(&op.pc) else {
            return false;
        };
        let caller_code = frame.function.code().debug_id;
        self.dependencies.construct_sites.push((caller_code, op.pc));
        let first = op.depth - argc - 2;
        let callee = frame.operands[first + 1].get(self.builder);
        let (ordinary_site, kind, target, returns_result, pure) = match site {
            ConstructSite::Array { callee_bits } => {
                let wrong_callee =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, callee.bits, *callee_bits as i64);
                self.check(wrong_callee, miss);
                if argc == 0 {
                    if let Some((arr_pc, _, Some(expected_bits), va)) = frame.staged_deferred_array
                        && op.pc == arr_pc
                        && expected_bits == *callee_bits
                    {
                        self.init_virtual_array(va);
                        let undefined = self.immediate(JsValue::undefined().jit_bits());
                        frame.operands[first].set(self.builder, undefined);
                        return true;
                    }
                    if let Some(&(va, Some(expected_bits))) =
                        frame.virtual_array_creations.get(&op.pc)
                        && expected_bits == *callee_bits
                    {
                        self.init_virtual_array(va);
                        let undefined = self.immediate(JsValue::undefined().jit_bits());
                        frame.operands[first].set(self.builder, undefined);
                        return true;
                    }
                }
                let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                let value = if argc == 0 {
                    #[cfg(not(feature = "trace"))]
                    let inline_bits = frame.function.array_alloc.as_ref().and_then(|tpl| {
                        let zero_len = self
                            .builder
                            .ins()
                            .iconst(WORD, JsValue::from(0i32).jit_bits() as i64);
                        self.emit_inline_nursery_alloc(
                            tpl,
                            None,
                            &[zero_len],
                            true,
                            None,
                            true,
                            None,
                            |this| {
                                let owner = this.helper(
                                    this.signatures.clone,
                                    new_array as *const () as usize,
                                    &[this.activation, function],
                                );
                                this.require_nonzero(owner, miss);
                                this.root_value(owner).bits
                            },
                        )
                    });
                    #[cfg(feature = "trace")]
                    let inline_bits: Option<Value> = None;
                    if let Some(bits) = inline_bits {
                        Pair { bits }
                    } else {
                        let owner = self.helper(
                            self.signatures.clone,
                            new_array as *const () as usize,
                            &[self.activation, function],
                        );
                        self.require_nonzero(owner, miss);
                        self.root_value(owner)
                    }
                } else {
                    debug_assert_eq!(argc, 1);
                    let first_arg = frame.operands[first + 2].get(self.builder);
                    #[cfg(not(feature = "trace"))]
                    let inline_bits = frame.function.array_alloc.as_ref().map(|tpl| {
                        let fast_blk = self.create_block();
                        let slow_blk = self.builder.create_block();
                        self.builder.set_cold_block(slow_blk);
                        let done_blk = self.create_block();
                        self.builder.append_block_param(done_blk, WORD);
                        // Non-negative `Int32` values lie in `[JIT_INT32_TAG, JIT_INT32_TAG + i32::MAX]`.
                        let shifted = self
                            .builder
                            .ins()
                            .iadd_imm(first_arg.bits, -(JsValue::JIT_INT32_TAG as i64));
                        let is_nonneg_i32 = self.builder.ins().icmp_imm(
                            IntCC::UnsignedLessThanOrEqual,
                            shifted,
                            i64::from(i32::MAX),
                        );
                        self.builder
                            .ins()
                            .brif(is_nonneg_i32, fast_blk, &[], slow_blk, &[]);
                        self.builder.switch_to_block(fast_blk);
                        let fast_bits = self
                            .emit_inline_nursery_alloc(
                                tpl,
                                None,
                                &[first_arg.bits],
                                true,
                                None,
                                true,
                                None,
                                |this| {
                                    let owner = this.helper(
                                        this.signatures.construct_receiver,
                                        new_array_one as *const () as usize,
                                        &[this.activation, function, first_arg.bits],
                                    );
                                    this.require_nonzero(owner, miss);
                                    this.root_value(owner).bits
                                },
                            )
                            .expect("array inline template supports 1 length slot");
                        self.builder.ins().jump(done_blk, &[fast_bits.into()]);
                        self.builder.switch_to_block(slow_blk);
                        let slow_bits = self.with_cold(|this| {
                            let owner = this.helper(
                                this.signatures.construct_receiver,
                                new_array_one as *const () as usize,
                                &[this.activation, function, first_arg.bits],
                            );
                            this.require_nonzero(owner, miss);
                            this.root_value(owner).bits
                        });
                        self.builder.ins().jump(done_blk, &[slow_bits.into()]);
                        self.builder.switch_to_block(done_blk);
                        self.builder.block_params(done_blk)[0]
                    });
                    #[cfg(feature = "trace")]
                    let inline_bits: Option<Value> = None;
                    if let Some(bits) = inline_bits {
                        Pair { bits }
                    } else {
                        let owner = self.helper(
                            self.signatures.construct_receiver,
                            new_array_one as *const () as usize,
                            &[self.activation, function, first_arg.bits],
                        );
                        self.require_nonzero(owner, miss);
                        self.root_value(owner)
                    }
                };
                self.invalidate_slot_cache_gc();
                self.event(12);
                frame.operands[first].set(self.builder, value);
                let dst_alias = self.alias_for_class(frame, frame.classes.result(op_index, 0));
                if dst_alias != 0 {
                    self.known_arrays.insert(dst_alias, KnownArray::Static);
                }
                return true;
            }
            ConstructSite::Ordinary(site) => {
                let OrdinaryConstructSite {
                    kind,
                    target,
                    returns_result,
                    pure,
                } = &**site;
                (&**site, kind, target, *returns_result, *pure)
            }
        };
        let ctor_fn = target.function();

        // Deferred nested `FinalShapeInit` child inside a staged virtual
        // constructor (e.g. `this.color = new Color(0, 0, 0)`): validate child
        // constructor/prototype guards and stage directly into `def.fields`.
        if let Some((child_pc, child_meta_idx, _def_ctor_slot, def)) = frame.staged_deferred
            && op.pc == child_pc
            && let Call::Inline(ctor_fn, ctor_selected) = target
            && let Some(init) = ctor_fn.plan.final_shape_init.as_ref()
        {
            match &self.dependencies.virtual_construct_metas[child_meta_idx].guard {
                VirtualConstructGuard::Direct { ctor_bits, .. } => {
                    let expected = *ctor_bits;
                    let wrong_callee =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::NotEqual, callee.bits, expected as i64);
                    self.check(wrong_callee, miss);
                }
                #[cfg(not(feature = "trace"))]
                VirtualConstructGuard::ApplyForward { .. } => {
                    let ConstructKind::ApplyForward { wrapper, .. } = kind else {
                        unreachable!("mismatched virtual construct guard");
                    };
                    let wrapper_bits = JsValue::from(wrapper.clone()).jit_bits();
                    let wrong_wrapper = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        callee.bits,
                        wrapper_bits as i64,
                    );
                    self.check(wrong_wrapper, miss);
                }
            }
            self.emit_virtual_construct_guard(child_meta_idx, miss);
            let cur_depth = frame.current_depth(self.builder);
            let depth = self.builder.ins().iadd_imm(cur_depth, 1);
            if self.in_sloppy_vclosure() {
                self.emit_sloppy_depth_check(depth, miss);
            }

            let undefined = self.immediate(JsValue::undefined().jit_bits());
            for slot in def.fields.iter() {
                slot.set(self.builder, undefined);
            }
            let ctor_callee = match kind {
                #[cfg(not(feature = "trace"))]
                ConstructKind::ApplyForward { .. } => ctor_fn
                    .primary_callee_bits
                    .map_or(callee, |bits| self.immediate(bits)),
                ConstructKind::Direct => callee,
            };
            let mut inputs = Vec::with_capacity(argc + 2);
            inputs.push(undefined);
            inputs.push(ctor_callee);
            for index in 0..argc {
                inputs.push(frame.operands[first + 2 + index].get(self.builder));
            }
            let mut input_types = Vec::with_capacity(argc + 2);
            input_types.push(KnownType::Object);
            input_types.push(KnownType::Object);
            for index in 0..argc {
                input_types.push(frame.types.operand(op_index, first + 2 + index));
            }
            let ctor_returned = self.builder.create_block();
            self.builder.append_block_param(ctor_returned, WORD);
            self.dependencies.inlined_callers.push(ctor_fn.key);
            self.event(0);
            let mut saved_cache = std::mem::take(&mut self.slot_cache);
            let mut saved_mutated = std::mem::take(&mut self.slot_cache_mutated);
            let saved_allocated = self.slot_cache_allocated;
            self.slot_cache_mutated = SlotCacheMutation::None;
            self.slot_cache_allocated = false;
            let def_field_slots: Vec<FieldSlot> =
                def.fields.iter().copied().map(FieldSlot::Boxed).collect();
            self.function(
                ctor_fn,
                ctor_selected,
                FrameEntry {
                    loop_batch: None,
                    input_ptr: None,
                    inputs: &inputs,
                    depth,
                    returns: ctor_returned,
                    callers: &[],
                    caller_exit: None,
                    construct_miss: Some(miss),
                    staged_init: Some((&init.pc_to_slot, &def_field_slots)),
                    staged_deferred: None,
                    staged_deferred_array: None,
                    input_facts: &[],
                    input_types: &input_types,
                    input_virtuals: &[],
                    input_virtual_arrays: &[],
                    input_const_objects: &[],
                    input_aliases: &[],
                    return_virtual: None,
                    return_transient: None,
                    return_no_gc_object: false,
                    is_construct: false,
                    vclosure: None,
                    float_demand: FloatDemandHint::default(),
                },
            );
            let ctor_mutated = std::mem::take(&mut self.slot_cache_mutated);
            let ctor_allocated = self.slot_cache_allocated;
            saved_mutated.merge(&ctor_mutated);
            self.slot_cache_mutated = saved_mutated;
            self.slot_cache_allocated = saved_allocated || ctor_allocated;
            ctor_mutated.apply_to(&mut saved_cache, ctor_allocated);
            self.slot_cache = saved_cache;
            self.known_valid_masks = self.last_return_known_masks.take().unwrap_or_default();
            self.builder.switch_to_block(ctor_returned);
            let one = self.builder.ins().iconst(types::I8, 1);
            self.builder.def_var(def.active, one);
            frame.operands[first].set(self.builder, undefined);
            return true;
        }

        // Allocation-elided scalar replacement for non-escaping `FinalShapeInit`
        // objects: validate constructor/prototype guards inline without any
        // helper call, then evaluate field initializers directly into the
        // virtual object's SSA slots.
        if let Some(&meta_idx) = frame.virtual_constructs.get(&op.pc)
            && let Some(vobj) = frame.virtual_of(frame.classes.result(op_index, 0))
            && let Call::Inline(ctor_fn, ctor_selected) = target
            && let Some(init) = ctor_fn.plan.final_shape_init.as_ref()
        {
            match &self.dependencies.virtual_construct_metas[meta_idx].guard {
                VirtualConstructGuard::Direct { ctor_bits, .. } => {
                    let expected = *ctor_bits;
                    let wrong_callee =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::NotEqual, callee.bits, expected as i64);
                    self.check(wrong_callee, miss);
                }
                #[cfg(not(feature = "trace"))]
                VirtualConstructGuard::ApplyForward { .. } => {
                    let ConstructKind::ApplyForward { wrapper, .. } = kind else {
                        unreachable!("mismatched virtual construct guard");
                    };
                    let wrapper_bits = JsValue::from(wrapper.clone()).jit_bits();
                    let wrong_wrapper = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        callee.bits,
                        wrapper_bits as i64,
                    );
                    self.check(wrong_wrapper, miss);
                }
            }
            self.emit_virtual_construct_guard(meta_idx, miss);
            let cur_depth = frame.current_depth(self.builder);
            let depth = self.builder.ins().iadd_imm(cur_depth, 1);
            if self.in_sloppy_vclosure() {
                self.emit_sloppy_depth_check(depth, miss);
            }

            let undefined = self.immediate(JsValue::undefined().jit_bits());
            for slot in vobj.fields.borrow().iter() {
                slot.reset(self.builder, undefined);
            }
            let staged_slots: Vec<FieldSlot> = {
                let fields = vobj.fields.borrow();
                init.keys
                    .iter()
                    .map(|key| {
                        let slot_idx = vobj
                            .slot_of(key)
                            .expect("virtual object must contain all constructor init keys");
                        fields[slot_idx]
                    })
                    .collect()
            };
            let staged_deferred = if let Some(ref def) = vobj.deferred {
                let zero = self.builder.ins().iconst(types::I8, 0);
                self.builder.def_var(def.active, zero);
                for slot in def.fields.iter() {
                    slot.set(self.builder, undefined);
                }
                frame.virtual_deferred_constructs.get(&op.pc).map(
                    |&(child_pc, child_meta_idx, def_ctor_slot)| {
                        (child_pc, child_meta_idx, def_ctor_slot, def)
                    },
                )
            } else {
                None
            };
            let staged_deferred_array = if vobj.deferred_array.is_some() {
                frame.virtual_deferred_arrays.get(&op.pc).copied()
            } else {
                None
            };
            let ctor_callee = match kind {
                #[cfg(not(feature = "trace"))]
                ConstructKind::ApplyForward { .. } => ctor_fn
                    .primary_callee_bits
                    .map_or(callee, |bits| self.immediate(bits)),
                ConstructKind::Direct => callee,
            };
            let mut inputs = Vec::with_capacity(argc + 2);
            inputs.push(undefined);
            inputs.push(ctor_callee);
            for index in 0..argc {
                inputs.push(frame.operands[first + 2 + index].get(self.builder));
            }
            let mut input_types = Vec::with_capacity(argc + 2);
            input_types.push(KnownType::Object);
            input_types.push(KnownType::Object);
            for index in 0..argc {
                input_types.push(frame.types.operand(op_index, first + 2 + index));
            }
            let ctor_returned = self.builder.create_block();
            self.builder.append_block_param(ctor_returned, WORD);
            self.dependencies.inlined_callers.push(ctor_fn.key);
            self.event(0);
            let mut saved_cache = std::mem::take(&mut self.slot_cache);
            let mut saved_mutated = std::mem::take(&mut self.slot_cache_mutated);
            let saved_allocated = self.slot_cache_allocated;
            self.slot_cache_mutated = SlotCacheMutation::None;
            self.slot_cache_allocated = false;
            self.function(
                ctor_fn,
                ctor_selected,
                FrameEntry {
                    loop_batch: None,
                    input_ptr: None,
                    inputs: &inputs,
                    depth,
                    returns: ctor_returned,
                    callers: &[],
                    caller_exit: None,
                    construct_miss: Some(miss),
                    staged_init: Some((&init.pc_to_slot, &staged_slots)),
                    staged_deferred,
                    staged_deferred_array,
                    input_facts: &[],
                    input_types: &input_types,
                    input_virtuals: &[],
                    input_virtual_arrays: &[],
                    input_const_objects: &[],
                    input_aliases: &[],
                    return_virtual: None,
                    return_transient: None,
                    return_no_gc_object: false,
                    is_construct: false,
                    vclosure: None,
                    float_demand: FloatDemandHint::default(),
                },
            );
            let ctor_mutated = std::mem::take(&mut self.slot_cache_mutated);
            let ctor_allocated = self.slot_cache_allocated;
            saved_mutated.merge(&ctor_mutated);
            self.slot_cache_mutated = saved_mutated;
            self.slot_cache_allocated = saved_allocated || ctor_allocated;
            ctor_mutated.apply_to(&mut saved_cache, ctor_allocated);
            self.slot_cache = saved_cache;
            self.known_valid_masks = self.last_return_known_masks.take().unwrap_or_default();
            self.builder.switch_to_block(ctor_returned);
            if let Some(ref layout) = vobj.states {
                let init_state_id = layout
                    .state_keys
                    .iter()
                    .position(|ks| ks.as_ref() == init.keys.as_slice())
                    .expect("growing virtual state layout must contain constructor init state");
                let state_val = self.builder.ins().iconst(types::I32, init_state_id as i64);
                self.builder.def_var(layout.state_var, state_val);
            }
            frame.operands[first].set(self.builder, undefined);
            return true;
        }

        // Guard callee identity/metadata before any allocation or side effect.
        match kind {
            ConstructKind::Direct => {
                let matched = self.builder.create_block();
                if let Some(primary_bits) = ctor_fn.primary_callee_bits {
                    let other = self.builder.create_block();
                    self.builder.set_cold_block(other);
                    let is_primary =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::Equal, callee.bits, primary_bits as i64);
                    self.builder
                        .ins()
                        .brif(is_primary, matched, &[], other, &[]);
                    self.builder.switch_to_block(other);
                }
                let object = unbox_object(self.builder, miss, callee.bits, false, self.cold);
                let tag_borrow = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    object,
                    JsObject::JIT_TAG_BORROW_OFFSET as i32,
                );
                let wrong_vtable = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    tag_borrow,
                    i64::from(ctor_fn.vtable_tag),
                );
                self.check(wrong_vtable, miss);
                let realm = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    object,
                    JsObject::JIT_ORDINARY_REALM_OFFSET as i32,
                );
                let wrong_realm =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, realm, ctor_fn.realm_raw as i64);
                self.check(wrong_realm, miss);
                let code = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    object,
                    JsObject::JIT_ORDINARY_CODE_OFFSET as i32,
                );
                let matches_code =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::Equal, code, ctor_fn.code_raw as i64);
                if ctor_fn.lazy_code_raw != 0 {
                    let check_lazy = self.builder.create_block();
                    self.builder
                        .ins()
                        .brif(matches_code, matched, &[], check_lazy, &[]);
                    self.builder.switch_to_block(check_lazy);
                    let matches_lazy = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        code,
                        ctor_fn.lazy_code_raw as i64,
                    );
                    self.builder
                        .ins()
                        .brif(matches_lazy, matched, &[], miss, &[]);
                } else {
                    self.builder
                        .ins()
                        .brif(matches_code, matched, &[], miss, &[]);
                }
                self.builder.switch_to_block(matched);
            }
            #[cfg(not(feature = "trace"))]
            ConstructKind::ApplyForward { wrapper, .. } => {
                let wrapper_bits = JsValue::from(wrapper.clone()).jit_bits();
                let wrong_wrapper =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, callee.bits, wrapper_bits as i64);
                self.check(wrong_wrapper, miss);
            }
        }

        let cur_depth = frame.current_depth(self.builder);
        let depth = self.builder.ins().iadd_imm(cur_depth, 1);
        if self.in_sloppy_vclosure() {
            self.emit_sloppy_depth_check(depth, miss);
        }
        if !matches!(target, Call::Inline(..)) {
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
            self.check(overflow, miss);
        }

        // Single-call final-shape construction for pure property initializers:
        // evaluate the staged property values inline in SSA registers first,
        // then allocate the object directly in its final shape with exact-size
        // storage in a single helper call.
        if pure
            && let Call::Inline(ctor_fn, ctor_selected) = target
            && let Some(init) = ctor_fn
                .plan
                .final_shape_init
                .as_ref()
                .filter(|init| !returns_result || init.returns_non_object)
        {
            let undefined = self.immediate(JsValue::undefined().jit_bits());
            let staged_slots: Vec<Slot> = (0..init.keys.len())
                .map(|_| Slot::new(self.builder, undefined))
                .collect();
            let ctor_callee = match kind {
                #[cfg(not(feature = "trace"))]
                ConstructKind::ApplyForward { .. } => ctor_fn
                    .primary_callee_bits
                    .map_or(callee, |bits| self.immediate(bits)),
                ConstructKind::Direct => callee,
            };
            let mut inputs = Vec::with_capacity(argc + 2);
            inputs.push(undefined);
            inputs.push(ctor_callee);
            for index in 0..argc {
                inputs.push(frame.operands[first + 2 + index].get(self.builder));
            }
            let mut input_types = Vec::with_capacity(argc + 2);
            input_types.push(KnownType::Object);
            input_types.push(KnownType::Object);
            for index in 0..argc {
                input_types.push(frame.types.operand(op_index, first + 2 + index));
            }
            let ctor_returned = self.builder.create_block();
            self.builder.append_block_param(ctor_returned, WORD);
            self.dependencies.inlined_callers.push(ctor_fn.key);
            self.event(0);
            let mut saved_cache = std::mem::take(&mut self.slot_cache);
            let mut saved_mutated = std::mem::take(&mut self.slot_cache_mutated);
            self.slot_cache_mutated = SlotCacheMutation::None;
            self.slot_cache_allocated = false;
            let staged_field_slots: Vec<FieldSlot> =
                staged_slots.iter().copied().map(FieldSlot::Boxed).collect();
            let prev_staged_prim = std::mem::replace(&mut self.staged_init_all_primitive, true);
            let prev_staged_types = std::mem::replace(
                &mut self.staged_init_types,
                vec![KnownType::Bottom; staged_slots.len()],
            );
            self.function(
                ctor_fn,
                ctor_selected,
                FrameEntry {
                    loop_batch: None,
                    input_ptr: None,
                    inputs: &inputs,
                    depth,
                    returns: ctor_returned,
                    callers: &[],
                    caller_exit: None,
                    construct_miss: Some(miss),
                    staged_init: Some((&init.pc_to_slot, &staged_field_slots)),
                    staged_deferred: None,
                    staged_deferred_array: None,
                    input_facts: &[],
                    input_types: &input_types,
                    input_virtuals: &[],
                    input_virtual_arrays: &[],
                    input_const_objects: &[],
                    input_aliases: &[],
                    return_virtual: None,
                    return_transient: None,
                    return_no_gc_object: false,
                    is_construct: false,
                    vclosure: None,
                    float_demand: FloatDemandHint::default(),
                },
            );
            let staged_all_primitive =
                std::mem::replace(&mut self.staged_init_all_primitive, prev_staged_prim);
            let staged_types = std::mem::replace(&mut self.staged_init_types, prev_staged_types);
            let ctor_mutated = std::mem::take(&mut self.slot_cache_mutated);
            saved_mutated.merge(&ctor_mutated);
            self.slot_cache_mutated = saved_mutated;
            self.slot_cache_allocated = true;
            ctor_mutated.apply_to(&mut saved_cache, true);
            self.slot_cache = saved_cache;
            self.known_valid_masks = self.last_return_known_masks.take().unwrap_or_default();
            self.builder.switch_to_block(ctor_returned);
            let emit_direct = |this: &mut Self| {
                let meta = Box::new(DirectInitConstructMeta::new(
                    init.keys.clone().into_boxed_slice(),
                ));
                let meta_ptr = this.word(std::ptr::from_ref(&*meta) as usize);
                this.dependencies.direct_init_construct_caches.push(meta);
                if let &[a, b] = staged_slots.as_slice() {
                    let a = a.get(this.builder).bits;
                    let b = b.get(this.builder).bits;
                    this.helper(
                        this.signatures.fetch_captured_batch,
                        construct_initialized_direct_2 as *const () as usize,
                        &[this.activation, meta_ptr, callee.bits, a, b],
                    )
                } else {
                    let values = this.spill_borrowed_values(&staged_slots, Slot::get);
                    this.helper(
                        this.signatures.read,
                        construct_initialized_direct as *const () as usize,
                        &[this.activation, meta_ptr, callee.bits, values],
                    )
                }
            };
            let constructed = if let Some(vmeta) = VirtualConstructMeta::prepare(ordinary_site) {
                let meta_idx = self.dependencies.virtual_construct_metas.len();
                let boxed = Box::new(vmeta);
                let template_ptr = std::ptr::from_ref(&boxed.template) as usize;
                let expected_ctor_bits = match &boxed.guard {
                    VirtualConstructGuard::Direct { ctor_bits, .. } => Some(*ctor_bits),
                    #[cfg(not(feature = "trace"))]
                    VirtualConstructGuard::ApplyForward { .. } => None,
                };
                self.dependencies.virtual_construct_metas.push(boxed);
                let emit_fast_materialize = |this: &mut Self| {
                    this.emit_virtual_construct_guard(meta_idx, miss);
                    this.materialize_fields_typed(
                        template_ptr,
                        &staged_slots,
                        staged_all_primitive,
                        Some(&staged_types),
                        miss,
                        Slot::get,
                    )
                };
                if let Some(ctor_bits) = expected_ctor_bits {
                    let same_ctor = self.builder.create_block();
                    let other_ctor = self.builder.create_block();
                    self.builder.set_cold_block(other_ctor);
                    let done = self.builder.create_block();
                    self.builder.append_block_param(done, WORD);
                    let is_primary =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::Equal, callee.bits, ctor_bits as i64);
                    self.builder
                        .ins()
                        .brif(is_primary, same_ctor, &[], other_ctor, &[]);

                    self.builder.switch_to_block(same_ctor);
                    let fast_pair = emit_fast_materialize(self);
                    self.builder.ins().jump(done, &[fast_pair.bits.into()]);

                    self.builder.switch_to_block(other_ctor);
                    let slow_owner = emit_direct(self);
                    self.require_nonzero(slow_owner, miss);
                    let slow_pair = self.root_value(slow_owner);
                    self.builder.ins().jump(done, &[slow_pair.bits.into()]);

                    self.builder.switch_to_block(done);
                    Pair::block_params(self.builder, done)
                } else {
                    emit_fast_materialize(self)
                }
            } else {
                let this_owner = match kind {
                    ConstructKind::Direct => emit_direct(self),
                    #[cfg(not(feature = "trace"))]
                    ConstructKind::ApplyForward {
                        wrapper,
                        wrapper_code,
                        forward,
                    } => {
                        let values_ptr = self.spill_borrowed_values(&staged_slots, Slot::get);
                        let meta = Box::new(ApplyForwardInitConstructMeta::new(
                            wrapper.clone(),
                            wrapper_code.clone(),
                            *forward,
                            ctor_fn.key,
                            ctor_fn.primary_callee_bits,
                            init.keys.clone().into_boxed_slice(),
                        ));
                        let meta_ptr = self.word(std::ptr::from_ref(&*meta) as usize);
                        self.dependencies.apply_forward_init_metas.push(meta);
                        self.helper(
                            self.signatures.construct_receiver,
                            construct_initialized_apply_forward as *const () as usize,
                            &[self.activation, meta_ptr, values_ptr],
                        )
                    }
                };
                self.require_nonzero(this_owner, miss);
                self.root_value(this_owner)
            };
            self.event(12);
            #[cfg(test)]
            {
                let marker = self.builder.ins().iconst(types::I8, 0);
                self.invoke(
                    self.signatures.event,
                    runtime::collect_at_call as *const () as usize,
                    &[self.activation, marker],
                );
            }
            frame.operands[first].set(self.builder, constructed);
            return true;
        }

        self.invalidate_slot_cache_all();

        // For out-of-line native constructors, verify target availability and
        // machine stack headroom before allocating the receiver object.
        let native_dispatch = match target {
            Call::Native(ctor_fn, ctor_target, callee_materializes, _, _) => {
                self.dependencies.functions.push(Gc::clone(ctor_fn));
                self.dependencies.targets.push(Rc::clone(ctor_target));
                let entry_slot = if *callee_materializes {
                    self.word(ctor_target.entry_ptr() as usize)
                } else {
                    self.dependencies.pure_targets.push(Rc::clone(ctor_target));
                    self.word(ctor_target.pure_entry_ptr() as usize)
                };
                let callee_entry =
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), entry_slot, 0);
                self.require_nonzero(callee_entry, miss);
                let input_ptr = self.call_input_area(argc + 2, miss);
                Some((callee_entry, input_ptr, *callee_materializes))
            }
            Call::Inline(..) => None,
            Call::SelfRecursive(_) | Call::NativeVmFrame(..) => {
                unreachable!("constructors cannot self-recurse or require vm frame")
            }
        };

        let object_base = self.root_count::<true>();
        let owned_base = self.root_count::<false>();
        let (this_pair, target_pair) = match kind {
            ConstructKind::Direct => {
                let meta = Box::new(DirectConstructMeta::default());
                let meta_ptr = self.word(std::ptr::from_ref(&*meta) as usize);
                self.dependencies.direct_construct_caches.push(meta);
                let this_owner = self.helper(
                    self.signatures.construct_receiver,
                    construct_ordinary_receiver as *const () as usize,
                    &[self.activation, meta_ptr, callee.bits],
                );
                self.require_nonzero(this_owner, miss);
                (self.root_value(this_owner), callee)
            }
            #[cfg(not(feature = "trace"))]
            ConstructKind::ApplyForward {
                wrapper,
                wrapper_code,
                forward,
            } => {
                let meta = Box::new(ApplyForwardConstructMeta::new(
                    wrapper.clone(),
                    wrapper_code.clone(),
                    *forward,
                    ctor_fn.key,
                    ctor_fn.primary_callee_bits,
                ));
                let meta_ptr = self.word(std::ptr::from_ref(&*meta) as usize);
                self.dependencies.apply_forward_metas.push(meta);
                let target_slot_addr = self.call_result.address(self.builder, size_of::<usize>());
                let this_owner = self.helper(
                    self.signatures.construct_receiver,
                    construct_apply_forward_receiver as *const () as usize,
                    &[self.activation, meta_ptr, target_slot_addr],
                );
                self.require_nonzero(this_owner, miss);
                let this_pair = self.root_value(this_owner);
                let target_owner =
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), target_slot_addr, 0);
                (this_pair, self.root_value(target_owner))
            }
        };

        self.event(12);
        #[cfg(test)]
        {
            let marker = self.builder.ins().iconst(types::I8, 0);
            self.invoke(
                self.signatures.event,
                runtime::collect_at_call as *const () as usize,
                &[self.activation, marker],
            );
        }

        let mut inputs = Vec::with_capacity(argc + 2);
        inputs.push(this_pair);
        inputs.push(target_pair);
        for index in 0..argc {
            inputs.push(frame.operands[first + 2 + index].get(self.builder));
        }

        let saved = (!pure).then(|| frame.snapshot(self.builder, op_index, op.next, first));
        let ctor_exit = (!pure).then(|| {
            let block = self.builder.create_block();
            self.builder.set_cold_block(block);
            CallerExit {
                block,
                shared_virtuals: Vec::new(),
                shared_virtual_arrays: Vec::new(),
            }
        });

        let ctor_returned = self.builder.create_block();
        self.builder.append_block_param(ctor_returned, WORD);
        let mut saved_known_arrays = std::mem::take(&mut self.known_arrays);
        Self::downgrade_hoisted_dense_map(&mut saved_known_arrays);
        match (target, native_dispatch) {
            (Call::Inline(ctor_fn, ctor_selected), None) => {
                let mut input_types = Vec::with_capacity(argc + 2);
                input_types.push(KnownType::Object);
                input_types.push(KnownType::Object);
                for index in 0..argc {
                    input_types.push(frame.types.operand(op_index, first + 2 + index));
                }
                self.dependencies.inlined_callers.push(ctor_fn.key);
                self.event(0);
                let mut next_callers;
                let (inline_callers, inline_construct_miss, inline_is_construct) = if pure {
                    (&[][..], Some(miss), false)
                } else {
                    debug_assert!(frame.construct_miss.is_none());
                    next_callers = callers.to_vec();
                    next_callers.push(saved.as_ref().expect("non-pure construct snapshot"));
                    (&next_callers[..], None, true)
                };
                self.slot_cache.clear();
                self.private_slot_cache.clear();
                self.function(
                    ctor_fn,
                    ctor_selected,
                    FrameEntry {
                        loop_batch: None,
                        input_ptr: None,
                        inputs: &inputs,
                        depth,
                        returns: ctor_returned,
                        callers: inline_callers,
                        caller_exit: ctor_exit.as_ref(),
                        construct_miss: inline_construct_miss,
                        staged_init: None,
                        staged_deferred: None,
                        staged_deferred_array: None,
                        input_facts: &[],
                        input_types: &input_types,
                        input_virtuals: &[],
                        input_virtual_arrays: &[],
                        input_const_objects: &[],
                        input_aliases: &[],
                        return_virtual: None,
                        return_transient: None,
                        return_no_gc_object: false,
                        is_construct: inline_is_construct,
                        vclosure: None,
                        float_demand: FloatDemandHint::default(),
                    },
                );
                self.known_valid_masks = self.last_return_known_masks.take().unwrap_or_default();
            }
            (Call::Native(..), Some((callee_entry, input_ptr, callee_materializes))) => {
                for (index, value) in inputs.iter().copied().enumerate() {
                    value.store(self.builder, input_ptr, index);
                }
                let prev_active = callee_materializes.then(|| {
                    self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
                    let cur_depth = frame.current_depth(self.builder);
                    self.push_active_frames(
                        callers,
                        saved.as_ref().expect("materializing construct snapshot"),
                        cur_depth,
                        true,
                    )
                });
                let undefined = self.word(JsValue::undefined().jit_bits() as usize);
                let first_arg = inputs.get(2).map_or(undefined, |value| value.bits);
                let second_arg = inputs.get(3).map_or(undefined, |value| value.bits);
                let caller_stack = callers
                    .iter()
                    .map(|s| unsafe { (*s.function).frame_stack() })
                    .sum::<usize>()
                    + frame.function.frame_stack();
                let pre_call_gen = (self.const_mask_cache_addr != 0
                    || !self.captured_slots.is_empty()
                    || !self.captured_batch_vars.is_empty())
                .then(|| {
                    let gen_ptr = self.word(self.const_gen_addr);
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), gen_ptr, 0)
                });
                let saved_remaining = self.subtract_remaining_stack(caller_stack);
                self.event(1);
                self.object_roots_emitted = self.object_roots_emitted.wrapping_add(1);
                self.owned_roots_emitted = self.owned_roots_emitted.wrapping_add(1);
                let call = self.builder.ins().call_indirect(
                    self.signatures.call,
                    callee_entry,
                    &[
                        self.activation,
                        input_ptr,
                        inputs[0].bits,
                        first_arg,
                        second_arg,
                        depth,
                    ],
                );
                self.restore_remaining_stack(saved_remaining);
                self.mark_field_rep_dirty_any();
                self.mark_const_deps_dirty();
                self.clobber_after_native_call_full(pre_call_gen);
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
                let deopted = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    returned,
                    runtime::DEOPT_SENTINEL as i64,
                );
                let failed = self.builder.create_block();
                self.builder.set_cold_block(failed);
                let complete = self.builder.create_block();
                self.builder.ins().brif(deopted, failed, &[], complete, &[]);
                self.builder.switch_to_block(failed);
                if pure {
                    self.invoke(
                        self.signatures.rollback_construct,
                        runtime::rollback_pure_construct_exit as *const () as usize,
                        &[self.activation, object_base, owned_base],
                    );
                    self.builder.ins().jump(miss, &[]);
                } else {
                    debug_assert!(frame.construct_miss.is_none());
                    self.invoke(
                        self.signatures.mark_construct,
                        runtime::mark_top_exit_frame_construct as *const () as usize,
                        &[self.activation],
                    );
                    self.emit_materialize_vclosure_chain(false);
                    self.finish_exit(ctor_exit.as_ref(), &mut FxHashMap::default());
                }
                self.builder.switch_to_block(complete);
                self.builder.ins().jump(ctor_returned, &[returned.into()]);
            }
            _ => unreachable!("mismatched construct dispatch"),
        }
        if let (Some(ctor_exit), Some(saved)) = (ctor_exit.as_ref(), saved.as_ref()) {
            self.emit_caller_exit_block(frame, ctor_exit, saved, frame.caller_exit);
        }

        self.builder.switch_to_block(ctor_returned);
        self.known_arrays = saved_known_arrays;
        let returned = Pair::block_params(self.builder, ctor_returned);
        let constructed = if returns_result {
            let tag = self.tag(returned.bits);
            let is_object = self.builder.ins().icmp_imm(
                IntCC::Equal,
                tag,
                jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
            );
            Pair {
                bits: self
                    .builder
                    .ins()
                    .select(is_object, returned.bits, this_pair.bits),
            }
        } else {
            this_pair
        };
        let constructed = if native_dispatch.is_some() {
            self.release_call_roots(
                constructed,
                Some(object_base),
                owned_base,
                KnownType::Object,
            )
        } else {
            constructed
        };
        frame.operands[first].set(self.builder, constructed);
        true
    }
}
