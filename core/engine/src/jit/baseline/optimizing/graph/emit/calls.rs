//! Function calls: direct, inlined and closure calls.

use super::*;

pub(super) struct DispatchArm {
    block: Block,
    target_idx: usize,
    arm_shape: Option<usize>,
    arm_known_shape: Option<(usize, SharedShape)>,
    elided_bits: Option<u64>,
}

impl Emitter<'_, '_> {
    /// The caller cannot collect a closure and reuse its address. Only carry
    /// captured slot batches across iterations when all calls inline leaves,
    /// so a nested invocation cannot repopulate the same batch for another
    /// closure. Binding values and poison flags are still read at each use.
    pub(super) fn predeclare_loop_callees(&mut self, frame: &mut Frame<'_>) {
        let selected = frame.selected;
        if !selected.constructs.is_empty()
            || !selected.virtual_closures.is_empty()
            || !selected.calls.values().all(|site| {
                !site.boundary
                    && site
                        .targets
                        .iter()
                        .all(|target| matches!(target, Call::Inline(_, child) if child.depth == 1))
            })
        {
            return;
        }
        for (&pc, site) in &selected.calls {
            if site.method.is_none()
                && let [Call::Inline(callee, _)] = site.targets.as_slice()
                && callee.primary_callee_bits.is_none()
                && frame.in_loop(pc)
            {
                let bits = self.builder.declare_var(WORD);
                let batch = self.builder.declare_var(WORD);
                let zero = self.word(0);
                self.builder.def_var(bits, zero);
                self.builder.def_var(batch, zero);
                frame.loop_callees.insert(pc, LoopCallee { bits, batch });
            }
        }
    }

    pub(super) fn call(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        argc: usize,
        callers: &[&Snapshot],
        miss: Block,
    ) -> bool {
        self.call_inner(frame, op_index, op, argc, callers, miss, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn call_inner(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        argc: usize,
        callers: &[&Snapshot],
        miss: Block,
        direct_method: Option<DirectMethodLoad>,
    ) -> bool {
        if let Some(&(callee, kind)) = frame.selected.intrinsics.get(&op.pc) {
            self.intrinsic_call(frame, op_index, op, argc, callee, kind, miss);
            return true;
        }
        let Some(site) = frame.selected.calls.get(&op.pc) else {
            return false;
        };
        let targets = &site.targets;
        let caller_code = frame.function.code().debug_id;
        for target in targets {
            self.dependencies
                .call_sites
                .push((caller_code, op.pc, target.function().key));
        }
        let first = op.depth - argc - 2;
        let callee = frame.operands[first + 1].get(self.builder);
        let fallback =
            (site.boundary && frame.selected.materializes && callers.is_empty()).then(|| {
                let block = self.builder.create_block();
                self.builder.set_cold_block(block);
                block
            });
        let dispatch_miss = fallback.unwrap_or(miss);
        let can_virtual_return_call = !site.boundary
            && site.fn_call.is_none()
            && !targets.is_empty()
            && targets
                .iter()
                .all(|target| matches!(target, Call::Inline(..)));
        let can_virtual_input_call = can_virtual_return_call;
        let input_virtuals: Vec<Option<VirtualObject>> = if can_virtual_input_call {
            (first..op.depth)
                .map(|slot| {
                    frame
                        .virtual_of(frame.classes.operand(op_index, slot))
                        .cloned()
                })
                .collect()
        } else {
            Vec::new()
        };
        let input_virtual_arrays: Vec<Option<VirtualArray>> = if can_virtual_input_call {
            (first..op.depth)
                .map(|slot| frame.virtual_array_of(frame.classes.operand(op_index, slot)))
                .collect()
        } else {
            Vec::new()
        };
        let return_virtual = can_virtual_return_call
            .then(|| frame.virtual_of(frame.classes.result(op_index, 0)).cloned())
            .flatten();
        let (function, inputs, input_facts, input_types, input_const_objects, input_aliases) =
            if let Some(fn_call_bits) = site.fn_call {
                let wrong_fn_call =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, callee.bits, fn_call_bits as i64);
                self.check(wrong_fn_call, dispatch_miss);
                let actual_callee = frame.operands[first].get(self.builder);
                let cap = argc.saturating_sub(1) + 2;
                let mut inputs = Vec::with_capacity(cap);
                let mut input_facts = Vec::with_capacity(cap);
                let mut input_types = Vec::with_capacity(cap);
                let mut input_const_objects = Vec::with_capacity(cap);
                let mut input_aliases = Vec::with_capacity(cap);
                if argc >= 1 {
                    inputs.push(frame.operands[first + 2].get(self.builder));
                    let class = frame.classes.operand(op_index, first + 2);
                    input_facts.push(frame.class_facts.get(&class).copied());
                    input_types.push(frame.types.operand(op_index, first + 2));
                    input_const_objects.push(
                        (class != 0)
                            .then(|| frame.const_objects.borrow().get(&class).cloned())
                            .flatten(),
                    );
                    input_aliases.push(self.alias_for_class(frame, class));
                } else {
                    let undef = JsValue::undefined().jit_bits();
                    inputs.push(self.immediate(undef));
                    input_facts.push(None);
                    input_types.push(KnownType::Const(undef));
                    input_const_objects.push(None);
                    input_aliases.push(0);
                }
                inputs.push(actual_callee);
                input_facts.push(None);
                input_types.push(KnownType::Object);
                input_const_objects.push(None);
                input_aliases.push(0);
                if argc >= 2 {
                    for slot in (first + 3)..op.depth {
                        inputs.push(frame.operands[slot].get(self.builder));
                        let class = frame.classes.operand(op_index, slot);
                        input_facts.push(frame.class_facts.get(&class).copied());
                        input_types.push(frame.types.operand(op_index, slot));
                        input_const_objects.push(
                            (class != 0)
                                .then(|| frame.const_objects.borrow().get(&class).cloned())
                                .flatten(),
                        );
                        input_aliases.push(self.alias_for_class(frame, class));
                    }
                }
                // Sloppy-mode `Function.prototype.call(thisArg, ...)` boxes primitives and
                // substitutes `globalThis` for null/undefined. Guard `thisArg` is an object
                // before entering any sloppy callee so non-objects fall back cleanly.
                let needs_this_obj_guard = !input_types[0].is_object()
                    && site.targets.iter().any(|t| !t.function().code().strict());
                if needs_this_obj_guard {
                    let this_tag = self.tag(inputs[0].bits);
                    let not_obj = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        this_tag,
                        jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                    );
                    self.check(not_obj, dispatch_miss);
                }
                (
                    actual_callee,
                    inputs,
                    input_facts,
                    input_types,
                    input_const_objects,
                    input_aliases,
                )
            } else {
                // The callee guard is after method resolution, including a guarded
                // inherited lookup, and before any native call effects.
                let inputs = (first..op.depth)
                    .map(|index| frame.operands[index].get(self.builder))
                    .collect::<Vec<_>>();
                let input_facts = (first..op.depth)
                    .map(|slot| {
                        let class = frame.classes.operand(op_index, slot);
                        frame.class_facts.get(&class).copied()
                    })
                    .collect::<Vec<_>>();
                let input_types = (first..op.depth)
                    .map(|slot| {
                        if frame
                            .virtual_of(frame.classes.operand(op_index, slot))
                            .is_some()
                        {
                            KnownType::Object
                        } else {
                            frame.types.operand(op_index, slot)
                        }
                    })
                    .collect::<Vec<_>>();
                let input_const_objects = (first..op.depth)
                    .map(|slot| {
                        let class = frame.classes.operand(op_index, slot);
                        (class != 0)
                            .then(|| frame.const_objects.borrow().get(&class).cloned())
                            .flatten()
                    })
                    .collect::<Vec<_>>();
                let input_aliases = (first..op.depth)
                    .map(|slot| {
                        let class = frame.classes.operand(op_index, slot);
                        self.alias_for_class(frame, class)
                    })
                    .collect::<Vec<_>>();
                (
                    callee,
                    inputs,
                    input_facts,
                    input_types,
                    input_const_objects,
                    input_aliases,
                )
            };
        let saved = frame.snapshot(self.builder, op_index, op.next, first);
        let returned = self.builder.create_block();
        self.builder.append_block_param(returned, WORD);
        let exit_block = self.builder.create_block();
        self.builder.set_cold_block(exit_block);
        let mut shared_virtuals: Vec<(u32, VirtualObject)> = Vec::new();
        let mut shared_virtual_arrays: Vec<(u32, VirtualArray)> = Vec::new();
        for vobj in input_virtuals.iter().flatten() {
            if !shared_virtuals.iter().any(|(id, _)| *id == vobj.id) {
                shared_virtuals.push((vobj.id, vobj.clone()));
                self.builder.append_block_param(exit_block, WORD);
            }
            if let Some(ref da) = vobj.deferred_array
                && !shared_virtual_arrays
                    .iter()
                    .any(|(id, _)| *id == da.array.id)
            {
                shared_virtual_arrays.push((da.array.id, da.array));
                self.builder.append_block_param(exit_block, WORD);
            }
        }
        for &va in input_virtual_arrays.iter().flatten() {
            if !shared_virtual_arrays.iter().any(|(id, _)| *id == va.id) {
                shared_virtual_arrays.push((va.id, va));
                self.builder.append_block_param(exit_block, WORD);
            }
        }
        let call_exit = CallerExit {
            block: exit_block,
            shared_virtuals,
            shared_virtual_arrays,
        };
        let call_depth = frame.current_depth(self.builder);
        let entry = FrameEntry {
            loop_batch: frame.loop_callees.get(&op.pc).map(|last| last.batch),
            input_ptr: None,
            inputs: &inputs,
            depth: call_depth,
            returns: returned,
            callers,
            caller_exit: Some(&call_exit),
            construct_miss: None,
            staged_init: None,
            staged_deferred: None,
            staged_deferred_array: None,
            input_facts: &input_facts,
            input_types: &input_types,
            input_virtuals: &input_virtuals,
            input_virtual_arrays: &input_virtual_arrays,
            input_const_objects: &input_const_objects,
            input_aliases: &input_aliases,
            return_virtual: return_virtual.as_ref(),
            return_transient: frame.return_transient_calls.get(&op.pc),
            return_no_gc_object: frame.return_no_gc_object_calls.contains(&op.pc),
            is_construct: false,
            vclosure: None,
            float_demand: FloatDemandHint {
                return_float: frame.types.call_wants_float_return(op.pc),
                return_vfields_float: frame.types.call_wants_return_vfields_float(op.pc),
            },
        };
        let method_dispatch = site.method.map(|method| &frame.methods[&method.pc]);
        let (dispatch_arms, has_direct_method) = if let Some(direct) = direct_method {
            let method = method_dispatch.expect("direct method fusion requires method dispatch");
            let arms = self.emit_direct_method_dispatch(frame, &direct, method, targets, first + 1);
            (arms, true)
        } else {
            let arms = targets
                .iter()
                .enumerate()
                .map(|(index, _)| DispatchArm {
                    block: self.builder.create_block(),
                    target_idx: index,
                    arm_shape: method_dispatch.and_then(|m| m.arm_shapes[index]),
                    arm_known_shape: method_dispatch
                        .and_then(|m| m.arm_known_shapes[index].clone()),
                    elided_bits: method_dispatch.and_then(|m| m.elided[index].map(|(b, _)| b)),
                })
                .collect::<Vec<_>>();
            (arms, false)
        };
        // A guarded constant is already the exact function object. Only
        // skip identity dispatch when the sole target has that same primary
        // closure. Same-code closures may capture different environments.
        let known_callee_bits = input_const_objects
            .get(1)
            .and_then(Option::as_ref)
            .map(|obj| JsValue::from(obj.clone()).jit_bits());
        let constant_target = method_dispatch.is_none()
            && !site.boundary
            && targets.len() == 1
            && known_callee_bits.is_some()
            && targets[0].function().primary_callee_bits == known_callee_bits;
        if constant_target {
            self.builder.ins().jump(dispatch_arms[0].block, &[]);
        }
        let all_paths_selected = constant_target
            || (!site.boundary && method_dispatch.is_some_and(|m| m.all_paths_selected.get()));
        if !has_direct_method && let Some(method) = method_dispatch {
            let selector = self.builder.use_var(method.selector);
            if all_paths_selected {
                if dispatch_arms.len() == 1 {
                    self.builder.ins().jump(dispatch_arms[0].block, &[]);
                } else {
                    for index in 0..(dispatch_arms.len() - 1) {
                        let next = if index + 2 == dispatch_arms.len() {
                            dispatch_arms[dispatch_arms.len() - 1].block
                        } else {
                            self.builder.create_block()
                        };
                        let matches =
                            self.builder
                                .ins()
                                .icmp_imm(IntCC::Equal, selector, (index + 1) as i64);
                        self.builder.ins().brif(
                            matches,
                            dispatch_arms[index].block,
                            &[],
                            next,
                            &[],
                        );
                        if index + 2 < dispatch_arms.len() {
                            self.builder.switch_to_block(next);
                        }
                    }
                }
            } else {
                let by_identity = self.builder.create_block();
                self.builder.set_cold_block(by_identity);
                if dispatch_arms.len() == 1 {
                    self.builder.ins().brif(
                        selector,
                        dispatch_arms[0].block,
                        &[],
                        by_identity,
                        &[],
                    );
                } else {
                    for (index, arm) in dispatch_arms.iter().enumerate() {
                        let next = if index + 1 == dispatch_arms.len() {
                            by_identity
                        } else {
                            self.builder.create_block()
                        };
                        let matches =
                            self.builder
                                .ins()
                                .icmp_imm(IntCC::Equal, selector, (index + 1) as i64);
                        self.builder.ins().brif(matches, arm.block, &[], next, &[]);
                        if index + 1 < dispatch_arms.len() {
                            self.builder.switch_to_block(next);
                        }
                    }
                }
                self.builder.switch_to_block(by_identity);
            }
        }
        if !all_paths_selected {
            if let Some(last) = frame.loop_callees.get(&op.pc) {
                // An empty cache must also miss when the input is numeric zero.
                let previous = self.builder.use_var(last.bits);
                let valid = self.builder.ins().icmp_imm(IntCC::NotEqual, previous, 0);
                let same = self
                    .builder
                    .ins()
                    .icmp(IntCC::Equal, previous, function.bits);
                let hit = self.builder.ins().band(valid, same);
                let validate = self.builder.create_block();
                self.builder.set_cold_block(validate);
                self.builder
                    .ins()
                    .brif(hit, dispatch_arms[0].block, &[], validate, &[]);
                self.builder.switch_to_block(validate);
                // Failed validation exits the frame. A different instance of
                // the same bytecode must resolve its own captured bindings.
                self.builder.def_var(last.bits, function.bits);
                let zero = self.word(0);
                self.builder.def_var(last.batch, zero);
            }
            let is_fast_self =
                |target: &Call| callers.is_empty() && matches!(target, Call::SelfRecursive(..));
            let primary_count = targets
                .iter()
                .filter(|target| {
                    target.function().primary_callee_bits.is_some() || is_fast_self(target)
                })
                .count();
            let all_have_primary = primary_count == targets.len();
            let mut seen_primary = 0usize;
            for (arm, target) in dispatch_arms.iter().zip(targets) {
                if let Some(primary_bits) = target.function().primary_callee_bits {
                    seen_primary += 1;
                    let other = self.builder.create_block();
                    if all_have_primary && seen_primary == primary_count {
                        self.builder.set_cold_block(other);
                    }
                    let matches = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        function.bits,
                        primary_bits as i64,
                    );
                    self.builder.ins().brif(matches, arm.block, &[], other, &[]);
                    self.builder.switch_to_block(other);
                } else if is_fast_self(target) {
                    seen_primary += 1;
                    let other = self.builder.create_block();
                    if all_have_primary && seen_primary == primary_count {
                        self.builder.set_cold_block(other);
                    }
                    let matches =
                        self.builder
                            .ins()
                            .icmp(IntCC::Equal, function.bits, frame.inputs[1].bits);
                    self.builder.ins().brif(matches, arm.block, &[], other, &[]);
                    self.builder.switch_to_block(other);
                }
            }
            let object = unbox_object(self.builder, dispatch_miss, function.bits, false, self.cold);
            let tag_borrow = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                object,
                JsObject::JIT_TAG_BORROW_OFFSET as i32,
            );
            let first_tag = targets[0].function().vtable_tag;
            if targets
                .iter()
                .all(|target| target.function().vtable_tag == first_tag)
            {
                let wrong_vtable =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, tag_borrow, i64::from(first_tag));
                self.check(wrong_vtable, dispatch_miss);
            } else {
                const {
                    assert!(VTABLE_TAG_ORDINARY_CONSTRUCTOR == VTABLE_TAG_ORDINARY_FUNCTION + 1);
                }
                let shifted = self
                    .builder
                    .ins()
                    .iadd_imm(tag_borrow, -i64::from(VTABLE_TAG_ORDINARY_FUNCTION));
                let not_ordinary =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::UnsignedGreaterThan, shifted, 1);
                self.check(not_ordinary, dispatch_miss);
            }
            let realm = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                object,
                JsObject::JIT_ORDINARY_REALM_OFFSET as i32,
            );
            let expected_realm = targets[0].function().realm_raw;
            debug_assert!(
                targets
                    .iter()
                    .all(|target| target.function().realm_raw == expected_realm)
            );
            let wrong_realm =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, realm, expected_realm as i64);
            self.check(wrong_realm, dispatch_miss);
            let code = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                object,
                JsObject::JIT_ORDINARY_CODE_OFFSET as i32,
            );
            for (index, (arm, target)) in dispatch_arms.iter().zip(targets).enumerate() {
                if method_dispatch.is_some_and(|m| m.elided[index].is_some()) {
                    continue;
                }
                let other = self.builder.create_block();
                let matches = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    code,
                    target.function().code_raw as i64,
                );
                self.builder.ins().brif(matches, arm.block, &[], other, &[]);
                self.builder.switch_to_block(other);
            }
            for (index, (arm, target)) in dispatch_arms.iter().zip(targets).enumerate() {
                if method_dispatch.is_some_and(|m| m.elided[index].is_some()) {
                    continue;
                }
                let lazy = target.function().lazy_code_raw;
                if lazy != 0 {
                    let other = self.builder.create_block();
                    let matches = self.builder.ins().icmp_imm(IntCC::Equal, code, lazy as i64);
                    self.builder.ins().brif(matches, arm.block, &[], other, &[]);
                    self.builder.switch_to_block(other);
                }
            }
            self.builder.ins().jump(dispatch_miss, &[]);
        }
        let preserve_state = !site.boundary
            && fallback.is_none()
            && !targets.is_empty()
            && targets.iter().all(|target| match target {
                Call::Inline(..) | Call::Native(_, _, _, Some(_), _) => true,
                Call::SelfRecursive(_) => !self.self_materializes && self.self_preserves_shapes,
                _ => false,
            });
        let preserve_inline_cache = preserve_state;
        let preserve_known_masks = preserve_state;
        let export_inline_cache = preserve_known_masks
            && dispatch_arms.len() == 1
            && matches!(targets[dispatch_arms[0].target_idx], Call::Inline(..));
        let entry_known_masks = self.known_valid_masks;
        let mut merged_known_masks: Option<KnownValidMasks> = None;
        let mut saved_cache = if preserve_inline_cache {
            std::mem::take(&mut self.slot_cache)
        } else {
            self.slot_cache.clear();
            self.private_slot_cache.clear();
            FxHashMap::default()
        };
        let mut saved_known_arrays = std::mem::take(&mut self.known_arrays);
        if !preserve_inline_cache {
            Self::downgrade_hoisted_dense_map(&mut saved_known_arrays);
        }
        let mut exported_cache: Option<FxHashMap<(u32, JsString), CachedSlot>> = None;
        let mut exported_known_arrays: Option<FxHashMap<u32, KnownArray>> = None;
        let mut exported_value_knowledge: Option<ValueKnowledge> = None;
        let mut saved_mutated = std::mem::take(&mut self.slot_cache_mutated);
        let saved_allocated = self.slot_cache_allocated;
        let mut any_mutated = if preserve_inline_cache {
            SlotCacheMutation::None
        } else {
            SlotCacheMutation::All
        };
        let mut any_allocated = !preserve_inline_cache;
        let mut merged_field_rep_dirty = std::mem::take(&mut self.field_rep_dirty);
        let mut merged_const_deps_dirty = std::mem::take(&mut self.const_deps_dirty);
        let call_epoch = self.clobber_epoch;
        for arm in dispatch_arms {
            self.field_rep_dirty = FieldRepDirty::None;
            self.const_deps_dirty = false;
            let target = &targets[arm.target_idx];
            self.builder.seal_block(arm.block);
            self.builder.switch_to_block(arm.block);
            if targets.len() > 1 {
                self.event(4);
            }
            let arm_facts_base = self.facts.len();
            let mut arm_input_facts_override = None;
            let mut arm_input_types_override = None;
            if all_paths_selected
                && let Some(method) = method_dispatch
                && method.load_epoch.get() == Some(call_epoch)
            {
                if !input_types.is_empty() {
                    let desired_this = if let Some((known_raw, shared)) = &arm.arm_known_shape
                        && self.allow_speculate_ic
                        && shared.is_stable()
                        && shared.is_ordinary_named_reads()
                    {
                        self.record_shape_stability(shared);
                        KnownType::ObjectShape(*known_raw)
                    } else {
                        input_types[0].refine_object()
                    };
                    if input_types[0] != desired_this {
                        let mut types = input_types.clone();
                        types[0] = desired_this;
                        arm_input_types_override = Some(types);
                    }
                }
                if let Some(arm_shape) = arm.arm_shape {
                    let shape_const = self.word(arm_shape);
                    self.nonzero.push(shape_const);
                    let ordinary_writes = method.verified_ordinary_writes.get();
                    if let Some(this_facts) = input_facts.first().copied().flatten() {
                        self.builder.def_var(this_facts.shape, shape_const);
                        if ordinary_writes && let Some(ws) = this_facts.write_shape {
                            self.builder.def_var(ws, shape_const);
                        }
                    } else if !input_facts.is_empty() && matches!(target, Call::Inline(..)) {
                        let synth = ReceiverFacts::new(self.builder, ordinary_writes);
                        let zero = self.word(0);
                        self.builder.def_var(synth.shape, shape_const);
                        self.builder.def_var(synth.data, zero);
                        if let Some(ws) = synth.write_shape {
                            self.builder.def_var(ws, shape_const);
                        }
                        for var in synth.variables() {
                            self.facts.push(var);
                        }
                        let mut facts = input_facts.clone();
                        facts[0] = Some(synth);
                        arm_input_facts_override = Some(facts);
                    }
                }
            }
            if preserve_inline_cache
                && matches!(target, Call::Inline(..))
                && !saved_cache.is_empty()
            {
                self.slot_cache = saved_cache.clone();
            } else {
                self.slot_cache.clear();
                self.private_slot_cache.clear();
            }
            if matches!(target, Call::Inline(..)) && !saved_known_arrays.is_empty() {
                self.known_arrays = saved_known_arrays.clone();
            } else {
                self.known_arrays.clear();
            }
            self.known_valid_masks = entry_known_masks;
            self.collect_next_return_slot_cache = export_inline_cache;
            self.last_return_slot_cache = None;
            self.last_return_known_arrays = None;
            self.last_return_known_masks = None;
            self.last_return_value_knowledge = None;
            self.slot_cache_mutated = SlotCacheMutation::None;
            self.slot_cache_allocated = false;
            let arm_base_entry = FrameEntry {
                input_facts: arm_input_facts_override.as_deref().unwrap_or(&input_facts),
                input_types: arm_input_types_override.as_deref().unwrap_or(&input_types),
                ..entry
            };
            if let Some(entry_bits) = arm.elided_bits {
                let mut arm_inputs = inputs.clone();
                arm_inputs[1] = Pair {
                    bits: self.word(entry_bits as usize),
                };
                let arm_miss = self.builder.create_block();
                self.builder.set_cold_block(arm_miss);
                // Elided targets are currently inline-only, so one_call can
                // omit every entry guard. Exercise this edge deterministically.
                #[cfg(test)]
                if self.deferred_literal_exit.is_some()
                    && super::super::FORCE_LITERAL_ARM_MISS.get()
                {
                    let fail = self.builder.ins().iconst(types::I8, 1);
                    self.check(fail, arm_miss);
                }
                let arm_entry = FrameEntry {
                    inputs: &arm_inputs,
                    ..arm_base_entry
                };
                self.one_call(
                    target,
                    arm_entry,
                    &saved,
                    arm_miss,
                    op.is_tail_call,
                    Some(entry_bits),
                );
                self.builder.switch_to_block(arm_miss);
                let mut arm_miss_snap = frame.snapshot(self.builder, op_index, op.pc, op.depth);
                arm_miss_snap.state[frame.registers.len() + first + 1] =
                    Some(SnapshotValue::Concrete(Pair {
                        bits: self.word(entry_bits as usize),
                    }));
                self.capture_exit_for_frame(frame, op.pc, &arm_miss_snap);
            } else {
                let direct_arm_inputs = has_direct_method.then(|| {
                    let mut arm_inputs = inputs.clone();
                    arm_inputs[1] = frame.operands[first + 1].get(self.builder);
                    arm_inputs
                });
                let arm_entry = if let Some(ref arm_inputs) = direct_arm_inputs {
                    FrameEntry {
                        inputs: arm_inputs,
                        ..arm_base_entry
                    }
                } else {
                    arm_base_entry
                };
                if matches!(target, Call::SelfRecursive(_))
                    && let Some(ref tco) = frame.self_tail_call
                    && tco.pcs.contains(&op.pc)
                {
                    let tail_jump = self.builder.create_block();
                    let slow_self = self.builder.create_block();
                    self.builder.set_cold_block(slow_self);
                    let same_callee = self.builder.ins().icmp(
                        IntCC::Equal,
                        arm_entry.inputs[1].bits,
                        frame.inputs[1].bits,
                    );
                    self.builder
                        .ins()
                        .brif(same_callee, tail_jump, &[], slow_self, &[]);
                    self.builder.switch_to_block(tail_jump);
                    debug_assert!(op.is_tail_call);
                    self.emit_self_tail_call(frame, tco, arm_entry.inputs);
                    self.builder.switch_to_block(slow_self);
                    self.one_call(
                        target,
                        arm_entry,
                        &saved,
                        miss,
                        op.is_tail_call,
                        known_callee_bits,
                    );
                } else {
                    self.one_call(
                        target,
                        arm_entry,
                        &saved,
                        miss,
                        op.is_tail_call,
                        known_callee_bits,
                    );
                }
            }
            self.collect_next_return_slot_cache = false;
            if export_inline_cache {
                exported_cache = self.last_return_slot_cache.take();
                exported_known_arrays = self.last_return_known_arrays.take();
                exported_value_knowledge = self.last_return_value_knowledge.take();
            } else {
                self.last_return_slot_cache = None;
                self.last_return_known_arrays = None;
                self.last_return_value_knowledge = None;
            }
            if preserve_known_masks {
                let arm_masks = self.last_return_known_masks.take().unwrap_or_default();
                merged_known_masks =
                    Some(merged_known_masks.map_or(arm_masks, |prev| prev.intersect(arm_masks)));
            } else {
                self.last_return_known_masks = None;
            }
            self.facts.truncate(arm_facts_base);
            any_mutated.merge(&self.slot_cache_mutated);
            any_allocated |= self.slot_cache_allocated;
            merged_field_rep_dirty.merge(std::mem::take(&mut self.field_rep_dirty));
            merged_const_deps_dirty |= std::mem::take(&mut self.const_deps_dirty);
        }
        self.emit_caller_exit_block(frame, &call_exit, &saved, frame.caller_exit);
        if let Some(fallback) = fallback {
            self.field_rep_dirty = FieldRepDirty::None;
            self.const_deps_dirty = false;
            self.builder.switch_to_block(fallback);
            if op.is_tail_call {
                let cur_depth = frame.current_depth(self.builder);
                let depth = self.builder.ins().iadd_imm(cur_depth, 1);
                self.emit_tail_call_depth_check(depth, miss);
            }
            self.runtime_call(
                frame,
                op_index,
                op,
                argc,
                runtime::call_boundary::<false> as *const () as usize,
                miss,
            );
            merged_field_rep_dirty.merge(std::mem::take(&mut self.field_rep_dirty));
            merged_const_deps_dirty |= std::mem::take(&mut self.const_deps_dirty);
            let result = frame.operands[first].get(self.builder);
            self.builder.ins().jump(returned, &[result.bits.into()]);
        }
        self.builder.seal_block(returned);
        self.builder.switch_to_block(returned);
        self.field_rep_dirty = merged_field_rep_dirty;
        self.const_deps_dirty = merged_const_deps_dirty;
        saved_mutated.merge(&any_mutated);
        self.slot_cache_mutated = saved_mutated;
        self.slot_cache_allocated = saved_allocated || any_allocated;
        self.known_valid_masks = if preserve_known_masks {
            merged_known_masks.unwrap_or_default()
        } else {
            KnownValidMasks::default()
        };
        if preserve_inline_cache {
            any_mutated.apply_to(&mut saved_cache, any_allocated);
            if let Some(exported) = exported_cache {
                for ((alias, name), entry) in exported {
                    if let Some(facts) = entry.source_facts {
                        for var in facts.variables() {
                            if !self.facts.contains(&var) {
                                self.facts.push(var);
                            }
                        }
                    }
                    saved_cache
                        .entry((alias, name))
                        .and_modify(|prev| {
                            if prev.kind != SlotCacheKind::Rooted
                                && entry.kind == SlotCacheKind::Rooted
                            {
                                *prev = entry;
                            } else {
                                if entry.non_owning {
                                    prev.non_owning = true;
                                    prev.kind = SlotCacheKind::Rooted;
                                }
                                if prev.source_facts.is_none()
                                    || (prev.source_facts.is_some_and(|f| f.write_shape.is_none())
                                        && entry
                                            .source_facts
                                            .is_some_and(|f| f.write_shape.is_some()))
                                {
                                    prev.source_facts = entry.source_facts;
                                }
                                if prev.dst_alias == 0 {
                                    prev.dst_alias = entry.dst_alias;
                                }
                            }
                        })
                        .or_insert(entry);
                }
            }
            self.slot_cache = saved_cache;
            if any_mutated.has_index_or_length() {
                Self::downgrade_hoisted_dense_map(&mut saved_known_arrays);
            }
            if let Some(exported) = exported_known_arrays {
                for (alias, entry) in exported {
                    saved_known_arrays
                        .entry(alias)
                        .and_modify(|prev| {
                            if entry == KnownArray::Static {
                                *prev = KnownArray::Static;
                            }
                        })
                        .or_insert(entry);
                }
            }
            self.known_arrays = saved_known_arrays;
        } else {
            self.slot_cache.clear();
            self.private_slot_cache.clear();
            self.known_arrays = saved_known_arrays;
        }
        if let Some(exported) = exported_value_knowledge {
            self.value_knowledge.merge_from(exported);
        }
        let result = Pair::block_params(self.builder, returned);
        frame.operands[first].set(self.builder, result);
        true
    }

    pub(super) fn emit_direct_method_dispatch(
        &mut self,
        frame: &Frame<'_>,
        direct: &DirectMethodLoad,
        method: &MethodDispatch<'_>,
        targets: &[Call],
        callee_slot: usize,
    ) -> Vec<DispatchArm> {
        const MAX_SHAPE_SPECIALIZE_OPS: usize = 64;

        let ic = &frame.function.code().ic[direct.ic_index];
        let inherited = ic.native_inherited_slots();
        let mask_var = self.inherited_valid_mask;
        let known_shape_info = match direct.receiver_ty {
            KnownType::ObjectShape(raw) => Some((raw, false)),
            KnownType::ObjectShapeOrNull(raw) => Some((raw, true)),
            _ => None,
        };
        if let Some((known_raw, needs_null_check)) = known_shape_info
            && let known_clean = known_raw & !Shape::JIT_INLINE_STORAGE_BIT
            && let Some(entry) = inherited
                .iter()
                .find(|e| e.is_ordinary_named_reads() && e.receiver_shape() == known_clean)
        {
            if needs_null_check
                && !self
                    .value_knowledge
                    .non_null
                    .contains(&direct.receiver.bits)
            {
                let is_null = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    direct.receiver.bits,
                    JsValue::JIT_NULL_BITS.cast_signed(),
                );
                self.check(is_null, direct.load_miss);
                self.value_knowledge.non_null.insert(direct.receiver.bits);
            }
            let target_idx = method
                .targets
                .iter()
                .position(|target| {
                    runtime::Key::from_value(&entry.value, target.function().key.arguments)
                        == Some(target.function().key)
                })
                .expect("direct method dispatch verified target match");
            let entry_bits = entry.value_bits();
            let elide_callee = method.elided_target(target_idx, entry_bits);
            let mut used_fallback = None;
            if !self.try_epoch_inherited(entry) {
                let mask_var = mask_var
                    .expect("non-epoch direct method dispatch requires inherited_valid_mask");
                let bit_mask = self.inherited_values[&inherited_value_key(entry)];
                if (self.known_valid_masks.inherited & bit_mask) == 0 {
                    let fb = self.builder.create_block();
                    self.builder.set_cold_block(fb);
                    used_fallback = Some(fb);
                    let verified = self.create_block();
                    let verify = self.builder.create_block();
                    self.builder.set_cold_block(verify);
                    let mask = self.builder.use_var(mask_var);
                    let valid = self.builder.ins().band_imm(mask, bit_mask as i64);
                    self.builder.ins().brif(valid, verified, &[], verify, &[]);

                    self.builder.switch_to_block(verify);
                    self.verify_inherited_value(entry, fb, fb);
                    self.mark_mask_valid(mask_var, bit_mask);
                    self.builder.ins().jump(verified, &[]);

                    self.builder.seal_block(verified);
                    self.builder.switch_to_block(verified);
                    self.known_valid_masks.inherited |= bit_mask;
                }
            }
            let known_inline = (known_raw & Shape::JIT_INLINE_STORAGE_BIT) != 0;
            if known_inline && let Some(f) = direct.facts {
                let shape_const = self.word(known_raw);
                self.nonzero.push(shape_const);
                self.builder.def_var(f.shape, shape_const);
                if entry.is_ordinary_vtable()
                    && let Some(ws) = f.write_shape
                {
                    self.builder.def_var(ws, shape_const);
                }
            }
            self.event(7);
            if !elide_callee {
                let expected = self.word(entry_bits as usize);
                frame.operands[callee_slot].set(self.builder, Pair { bits: expected });
            }
            let block = self.builder.create_block();
            self.builder.ins().jump(block, &[]);
            if let Some(fb) = used_fallback {
                self.builder.switch_to_block(fb);
                self.emit_ic_deopt(frame.function, direct.load_pc, true, direct.load_miss);
            }
            let arm_known_shape = (entry.receiver_shared_shape().is_stable()
                && entry.receiver_shared_shape().is_ordinary_named_reads())
            .then(|| (known_raw, entry.receiver_shared_shape().clone()));
            let ordinary_writes_matched = entry.is_ordinary_vtable();
            self.dependencies.inherited_slots.extend(inherited);
            method.all_paths_selected.set(true);
            method.verified_ordinary_writes.set(ordinary_writes_matched);
            method.load_epoch.set(Some(self.clobber_epoch));
            return vec![DispatchArm {
                block,
                target_idx,
                arm_shape: known_inline.then_some(known_raw),
                arm_known_shape,
                elided_bits: elide_callee.then_some(entry_bits),
            }];
        }
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let proven_ordinary_by_shape = !inherited.is_empty()
            && inherited
                .iter()
                .all(NativeInheritedSlot::is_ordinary_vtable);
        let proven_reads_by_shape = !proven_ordinary_by_shape
            && !inherited.is_empty()
            && inherited
                .iter()
                .all(NativeInheritedSlot::is_ordinary_named_reads);
        let ordinary_writes = proven_ordinary_by_shape
            || (!proven_reads_by_shape
                && (direct.facts.is_some_and(|f| f.require_ordinary_writes)
                    || (self.allow_speculate_ic
                        && !ic.observed_non_ordinary()
                        && !self
                            .ic_fallback_sites
                            .contains(&(frame.function.code().debug_id, direct.load_pc)))));
        let receiver_vtable = if proven_ordinary_by_shape {
            ReceiverVtable::ProvenByShape
        } else if proven_reads_by_shape && !direct.facts.is_some_and(|f| f.require_ordinary_writes)
        {
            ReceiverVtable::ProvenReadsByShape
        } else if ordinary_writes {
            ReceiverVtable::OrdinaryWrites
        } else {
            ReceiverVtable::Checked
        };
        let all_inline =
            !inherited.is_empty() && inherited.iter().all(NativeInheritedSlot::is_inline_storage);
        let all_exact =
            !inherited.is_empty() && inherited.iter().all(NativeInheritedSlot::is_exact_shape);
        let needs_data = direct.facts.is_some()
            && (direct
                .facts
                .is_some_and(|f| f.require_ordinary_writes || f.write_shape.is_some())
                || method.targets.iter().any(|target| {
                    matches!(target, Call::Inline(f, _) if f.plan.reads_this || f.plan.writes_this)
                }));
        let known_object = self.is_known_object(direct.receiver_ty, direct.receiver.bits);
        let shape = if needs_data && !all_inline {
            self.read_receiver(
                fallback,
                direct.receiver.bits,
                direct.facts,
                receiver_vtable,
                known_object,
                false,
            )
            .shape
        } else {
            self.read_receiver_shape(
                fallback,
                direct.receiver.bits,
                direct.facts,
                receiver_vtable,
                known_object,
                false,
            )
        };
        let cmp_shape = if all_exact {
            shape
        } else {
            self.builder
                .ins()
                .band_imm(shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64))
        };
        let entry_targets: Vec<usize> = inherited
            .iter()
            .map(|entry| {
                method
                    .targets
                    .iter()
                    .position(|target| {
                        runtime::Key::from_value(&entry.value, target.function().key.arguments)
                            == Some(target.function().key)
                    })
                    .expect("direct method dispatch verified target match")
            })
            .collect();
        let mut target_shape_counts = vec![0usize; targets.len()];
        for &target_idx in &entry_targets {
            target_shape_counts[target_idx] += 1;
        }
        let specialize_target: Vec<bool> = targets
            .iter()
            .enumerate()
            .map(|(target_idx, target)| {
                target_shape_counts[target_idx] >= 2
                    && inherited.len() <= 4
                    && matches!(
                        target,
                        Call::Inline(callee, _)
                            if (callee.plan.reads_this || callee.plan.writes_this)
                                && callee.plan.operations.len() <= MAX_SHAPE_SPECIALIZE_OPS
                    )
            })
            .collect();
        let mut shared_arm_idx: Vec<Option<usize>> = vec![None; targets.len()];
        let mut dispatch_arms: Vec<DispatchArm> = Vec::with_capacity(inherited.len());
        let mut single_inherited_bit = None;
        for (idx, (entry, &target_idx)) in inherited.iter().zip(&entry_targets).enumerate() {
            let hit = self.create_block();
            let other = self.create_block();
            if idx + 1 == inherited.len() {
                self.builder.set_cold_block(other);
            }
            let expected_shape = if all_exact {
                entry
                    .exact_receiver_shape()
                    .expect("all_exact implies non-mixed receiver shape")
            } else {
                entry.receiver_shape()
            };
            let matches =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, cmp_shape, expected_shape as i64);
            self.builder.ins().brif(matches, hit, &[], other, &[]);
            self.builder.switch_to_block(hit);
            let entry_bits = entry.value_bits();
            let elide_callee = method.elided_target(target_idx, entry_bits);
            if !self.try_epoch_inherited(entry) {
                let mask_var = mask_var
                    .expect("non-epoch direct method dispatch requires inherited_valid_mask");
                let bit_mask = self.inherited_values[&inherited_value_key(entry)];
                if (self.known_valid_masks.inherited & bit_mask) == 0 {
                    if inherited.len() == 1 {
                        single_inherited_bit = Some(bit_mask);
                    }
                    let verified = self.create_block();
                    let verify = self.builder.create_block();
                    self.builder.set_cold_block(verify);
                    let mask = self.builder.use_var(mask_var);
                    let valid = self.builder.ins().band_imm(mask, bit_mask as i64);
                    self.builder.ins().brif(valid, verified, &[], verify, &[]);

                    self.builder.switch_to_block(verify);
                    self.verify_inherited_value(entry, fallback, fallback);
                    self.mark_mask_valid(mask_var, bit_mask);
                    self.builder.ins().jump(verified, &[]);

                    self.builder.seal_block(verified);
                    self.builder.switch_to_block(verified);
                }
            }
            self.event(7);
            if !elide_callee {
                let expected = self.word(entry_bits as usize);
                frame.operands[callee_slot].set(self.builder, Pair { bits: expected });
            }
            let arm_block = if specialize_target[target_idx] {
                let block = self.builder.create_block();
                let arm_known_shape = (entry.receiver_shared_shape().is_stable()
                    && entry.receiver_shared_shape().is_ordinary_named_reads())
                .then(|| (expected_shape, entry.receiver_shared_shape().clone()));
                dispatch_arms.push(DispatchArm {
                    block,
                    target_idx,
                    arm_shape: all_exact.then_some(expected_shape),
                    arm_known_shape,
                    elided_bits: elide_callee.then_some(entry_bits),
                });
                block
            } else if let Some(existing) = shared_arm_idx[target_idx] {
                dispatch_arms[existing].block
            } else {
                let block = self.builder.create_block();
                let pos = dispatch_arms.len();
                let arm_known_shape = (target_shape_counts[target_idx] == 1
                    && entry.receiver_shared_shape().is_stable()
                    && entry.receiver_shared_shape().is_ordinary_named_reads())
                .then(|| {
                    (
                        method.arm_shapes[target_idx].unwrap_or(expected_shape),
                        entry.receiver_shared_shape().clone(),
                    )
                });
                dispatch_arms.push(DispatchArm {
                    block,
                    target_idx,
                    arm_shape: method.arm_shapes[target_idx],
                    arm_known_shape,
                    elided_bits: method.elided[target_idx].map(|(b, _)| b),
                });
                shared_arm_idx[target_idx] = Some(pos);
                block
            };
            self.builder.ins().jump(arm_block, &[]);
            self.builder.switch_to_block(other);
        }
        self.builder.ins().jump(fallback, &[]);
        self.builder.switch_to_block(fallback);
        self.emit_ic_deopt(frame.function, direct.load_pc, true, direct.load_miss);
        self.dependencies.inherited_slots.extend(inherited);
        if let Some(bit_mask) = single_inherited_bit {
            self.known_valid_masks.inherited |= bit_mask;
        }
        method.all_paths_selected.set(true);
        method.verified_ordinary_writes.set(ordinary_writes);
        method.load_epoch.set(Some(self.clobber_epoch));
        dispatch_arms
    }

    pub(super) fn emit_self_tail_call(
        &mut self,
        frame: &Frame<'_>,
        tco: &SelfTailCallState,
        new_inputs: &[Pair],
    ) {
        const HIGH_WATER: i64 = (runtime::MAX_ROOTS / 2) as i64;
        const URGENT_WATER: i64 = (runtime::MAX_ROOTS - 128) as i64;
        const MIN_GROWTH: i64 = 128;

        #[cfg(test)]
        if !self.no_gc {
            let marker = self.builder.ins().iconst(types::I8, 0);
            self.invoke(
                self.signatures.event,
                runtime::collect_at_call as *const () as usize,
                &[self.activation, marker],
            );
        }

        tco.input_slots[0].set(self.builder, new_inputs[0]);
        for (slot, &pair) in tco.input_slots[2..].iter().zip(&new_inputs[2..]) {
            slot.set(self.builder, pair);
        }

        if let Some((object_base, owned_base)) = tco.entry_root_bases {
            let obj_count = self.root_count::<true>();
            let owned_count = self.root_count::<false>();
            let combined = self.builder.ins().bor(obj_count, owned_count);
            let any_high = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                combined,
                HIGH_WATER,
            );
            let done = self.builder.create_block();
            let check_compact = self.builder.create_block();
            self.builder.set_cold_block(check_compact);
            self.builder
                .ins()
                .brif(any_high, check_compact, &[], done, &[]);

            self.builder.switch_to_block(check_compact);
            let obj_high = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                obj_count,
                HIGH_WATER,
            );
            let obj_grew =
                self.builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, obj_count, object_base);
            let obj_diff = self.builder.ins().isub(obj_count, object_base);
            let obj_batch = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                obj_diff,
                MIN_GROWTH,
            );
            let obj_urgent = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                obj_count,
                URGENT_WATER,
            );
            let obj_trigger = self.builder.ins().bor(obj_batch, obj_urgent);
            let obj_need = self.builder.ins().band(obj_high, obj_grew);
            let obj_need = self.builder.ins().band(obj_need, obj_trigger);

            let owned_high = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                owned_count,
                HIGH_WATER,
            );
            let owned_grew =
                self.builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, owned_count, owned_base);
            let owned_diff = self.builder.ins().isub(owned_count, owned_base);
            let owned_batch = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                owned_diff,
                MIN_GROWTH,
            );
            let owned_urgent = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                owned_count,
                URGENT_WATER,
            );
            let owned_trigger = self.builder.ins().bor(owned_batch, owned_urgent);
            let owned_need = self.builder.ins().band(owned_high, owned_grew);
            let owned_need = self.builder.ins().band(owned_need, owned_trigger);

            let needs_compact = self.builder.ins().bor(obj_need, owned_need);
            let compact = self.builder.create_block();
            self.builder.set_cold_block(compact);
            self.builder
                .ins()
                .brif(needs_compact, compact, &[], done, &[]);

            self.builder.switch_to_block(compact);
            let buf = self.builder.ins().stack_addr(WORD, tco.compact_buf, 0);
            let this_bits = self.builder.use_var(tco.input_slots[0].0);
            self.builder
                .ins()
                .store(MemFlags::trusted(), this_bits, buf, 0);
            for (idx, slot) in tco.input_slots[2..].iter().enumerate() {
                let bits = self.builder.use_var(slot.0);
                self.builder.ins().store(
                    MemFlags::trusted(),
                    bits,
                    buf,
                    ((idx + 1) * size_of::<u64>()) as i32,
                );
            }
            let len = self.word(tco.input_slots.len() - 1);
            self.invoke(
                self.signatures.compact_roots,
                runtime::compact_loop_roots as *const () as usize,
                &[self.activation, object_base, owned_base, buf, len],
            );
            self.clobber_global_value_slots();
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
        }

        if let Some(input_buf) = tco.input_buf {
            let buf_addr = self.builder.ins().stack_addr(WORD, input_buf, 0);
            tco.input_slots[0]
                .get(self.builder)
                .store(self.builder, buf_addr, 0);
            for (idx, slot) in tco.input_slots[2..].iter().enumerate() {
                slot.get(self.builder)
                    .store(self.builder, buf_addr, idx + 2);
            }
        }

        let zero = self.word(0);
        if let Some(loop_var) = frame.loop_iterations {
            self.builder.def_var(loop_var, zero);
        }
        if let Some(checked_var) = frame.this_checked {
            self.builder.def_var(checked_var, zero);
        }
        for &var in &self.facts {
            self.builder.def_var(var, zero);
        }
        let undefined = self.immediate(JsValue::undefined().jit_bits());
        for &reg in &frame.registers {
            reg.reset(self.builder, undefined);
        }
        for &op_slot in &frame.operands {
            op_slot.set(self.builder, undefined);
        }
        frame.accumulator.set(self.builder, undefined);

        self.builder.ins().jump(frame.blocks[&0], &[]);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_vclosure_call(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        argc: usize,
        site: &VirtualClosureSite,
        callers: &[&Snapshot],
        miss: Block,
    ) {
        let def = self.vclosure_defs[&site.id];
        let defined = self.builder.use_var(def.defined_var);
        self.require_nonzero(defined, miss);

        let first = op.depth - argc - 2;
        let undefined = self.immediate(JsValue::undefined().jit_bits());
        let mut inputs = Vec::with_capacity(argc + 2);
        inputs.push(frame.operands[first].get(self.builder));
        inputs.push(undefined);
        for index in 0..argc {
            inputs.push(frame.operands[first + 2 + index].get(self.builder));
        }
        let mut input_types = Vec::with_capacity(argc + 2);
        if !site.has_tail_calls {
            input_types.push(frame.types.operand(op_index, first));
            input_types.push(KnownType::Object);
            for index in 0..argc {
                input_types.push(frame.types.operand(op_index, first + 2 + index));
            }
        }

        let saved = frame.snapshot(self.builder, op_index, op.next, first);
        let mut next_callers = Vec::with_capacity(callers.len() + 1);
        next_callers.extend_from_slice(callers);
        next_callers.push(&saved);

        let returned = self.builder.create_block();
        self.builder.append_block_param(returned, WORD);
        let exit_block = self.builder.create_block();
        self.builder.set_cold_block(exit_block);
        let call_exit = CallerExit {
            block: exit_block,
            shared_virtuals: Vec::new(),
            shared_virtual_arrays: Vec::new(),
        };

        let cur_depth = frame.current_depth(self.builder);
        let next_depth = self.builder.ins().iadd_imm(cur_depth, 1);
        if self.in_sloppy_vclosure() {
            self.emit_sloppy_depth_check(next_depth, miss);
        }
        let saved_remaining = (!op.is_tail_call
            && (site.has_sloppy_tail_calls || self.in_sloppy_vclosure()))
        .then(|| self.subtract_remaining_stack(site.callee.frame_stack()));
        self.dependencies.inlined_callers.push(site.callee.key);
        self.event(0);

        self.slot_cache.clear();
        self.private_slot_cache.clear();
        let mut saved_known_arrays = std::mem::take(&mut self.known_arrays);
        Self::downgrade_hoisted_dense_map(&mut saved_known_arrays);
        self.slot_cache_mutated = SlotCacheMutation::All;
        self.slot_cache_allocated = true;
        self.clobber_local();

        self.function(
            &site.callee,
            &site.selected,
            FrameEntry {
                loop_batch: None,
                input_ptr: None,
                inputs: &inputs,
                depth: next_depth,
                returns: returned,
                callers: &next_callers,
                caller_exit: Some(&call_exit),
                construct_miss: None,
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
                is_construct: false,
                vclosure: Some((site.id, site.has_tail_calls, site.has_sloppy_tail_calls)),
                float_demand: FloatDemandHint::default(),
            },
        );
        self.emit_caller_exit_block(frame, &call_exit, &saved, frame.caller_exit);

        self.builder.seal_block(returned);
        self.builder.switch_to_block(returned);
        if let Some(saved_rem) = saved_remaining {
            self.builder.ins().store(
                MemFlags::trusted(),
                saved_rem,
                self.activation,
                offset_of!(Activation, remaining_stack) as i32,
            );
        }
        let value = Pair::block_params(self.builder, returned);
        frame.operands[first].set(self.builder, value);
        self.known_valid_masks = KnownValidMasks::default();
        self.slot_cache.clear();
        self.private_slot_cache.clear();
        self.slot_cache_mutated = SlotCacheMutation::All;
        self.slot_cache_allocated = true;
        self.clobber_local();
        self.known_arrays = saved_known_arrays;
    }

    pub(super) fn emit_vclosure_tail_call(
        &mut self,
        frame: &Frame<'_>,
        op: &Operation,
        argc: usize,
        vc_id: u32,
        miss: Block,
    ) {
        const HIGH_WATER: i64 = (runtime::MAX_ROOTS / 2) as i64;
        const URGENT_WATER: i64 = (runtime::MAX_ROOTS - 128) as i64;
        const MIN_GROWTH: i64 = 128;

        let target = &self.vclosure_targets[&vc_id];
        let entry_block = target.entry_block;
        let input_slots = target.input_slots.clone();
        let depth_var = target.depth_var;
        let target_frame_stack = target.frame_stack;
        let target_inline_stack = target.inline_stack;
        let entry_root_bases = target.entry_root_bases;
        let compact_buf = target.compact_buf;
        let vclosure_frame_depth = target.vclosure_frame_depth;

        let sloppy_next_depth = if op.is_tail_call {
            None
        } else {
            let cur_depth = frame.current_depth(self.builder);
            let next_depth = self.builder.ins().iadd_imm(cur_depth, 1);
            self.emit_sloppy_tail_overflow_check(
                next_depth,
                target_frame_stack,
                target_inline_stack,
                miss,
            );
            Some(next_depth)
        };

        #[cfg(test)]
        {
            let marker = self.builder.ins().iconst(types::I8, 0);
            self.invoke(
                self.signatures.event,
                runtime::collect_at_call as *const () as usize,
                &[self.activation, marker],
            );
        }

        let first = op.depth - argc - 2;
        let this_val = frame.operands[first].get(self.builder);
        let arg_vals: Vec<Pair> = (0..argc)
            .map(|index| frame.operands[first + 2 + index].get(self.builder))
            .collect();
        debug_assert_eq!(input_slots.len(), argc + 2);
        input_slots[0].set(self.builder, this_val);
        for (slot, pair) in input_slots[2..].iter().zip(arg_vals) {
            slot.set(self.builder, pair);
        }

        if let Some((obj_base_var, own_base_var)) = entry_root_bases {
            let ancestor_lazies: Vec<LazyVmEnvState> = self.vclosure_frames[..vclosure_frame_depth]
                .iter()
                .filter_map(|vf| vf.lazy_vm_env.clone())
                .collect();
            let ancestor_owners: usize = ancestor_lazies.iter().map(|l| l.own_count).sum();
            let total_owners = (input_slots.len() - 1) + ancestor_owners;
            if total_owners <= MAX_LIVE_OWNERS {
                let object_base = self.builder.use_var(obj_base_var);
                let owned_base = self.builder.use_var(own_base_var);
                let obj_count = self.root_count::<true>();
                let owned_count = self.root_count::<false>();
                let combined = self.builder.ins().bor(obj_count, owned_count);
                let any_high = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    combined,
                    HIGH_WATER,
                );
                let done = self.builder.create_block();
                let check_compact = self.builder.create_block();
                self.builder.set_cold_block(check_compact);
                self.builder
                    .ins()
                    .brif(any_high, check_compact, &[], done, &[]);

                self.builder.switch_to_block(check_compact);
                let obj_high = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    obj_count,
                    HIGH_WATER,
                );
                let obj_grew =
                    self.builder
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThan, obj_count, object_base);
                let obj_diff = self.builder.ins().isub(obj_count, object_base);
                let obj_batch = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    obj_diff,
                    MIN_GROWTH,
                );
                let obj_urgent = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    obj_count,
                    URGENT_WATER,
                );
                let obj_trigger = self.builder.ins().bor(obj_batch, obj_urgent);
                let obj_need = self.builder.ins().band(obj_high, obj_grew);
                let obj_need = self.builder.ins().band(obj_need, obj_trigger);

                let owned_high = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    owned_count,
                    HIGH_WATER,
                );
                let owned_grew =
                    self.builder
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThan, owned_count, owned_base);
                let owned_diff = self.builder.ins().isub(owned_count, owned_base);
                let owned_batch = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    owned_diff,
                    MIN_GROWTH,
                );
                let owned_urgent = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    owned_count,
                    URGENT_WATER,
                );
                let owned_trigger = self.builder.ins().bor(owned_batch, owned_urgent);
                let owned_need = self.builder.ins().band(owned_high, owned_grew);
                let owned_need = self.builder.ins().band(owned_need, owned_trigger);

                let needs_compact = self.builder.ins().bor(obj_need, owned_need);
                let compact = self.builder.create_block();
                self.builder.set_cold_block(compact);
                self.builder
                    .ins()
                    .brif(needs_compact, compact, &[], done, &[]);

                self.builder.switch_to_block(compact);
                let buf = self.builder.ins().stack_addr(WORD, compact_buf, 0);
                let this_bits = self.builder.use_var(input_slots[0].0);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), this_bits, buf, 0);
                let mut cursor = 1usize;
                for slot in &input_slots[2..] {
                    let bits = self.builder.use_var(slot.0);
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        bits,
                        buf,
                        (cursor * size_of::<u64>()) as i32,
                    );
                    cursor += 1;
                }
                for lazy in &ancestor_lazies {
                    for bidx in 0..lazy.own_count {
                        let bits = self.builder.ins().stack_load(
                            WORD,
                            lazy.values_slot,
                            (bidx * size_of::<NativeValue>()) as i32,
                        );
                        self.builder.ins().store(
                            MemFlags::trusted(),
                            bits,
                            buf,
                            (cursor * size_of::<u64>()) as i32,
                        );
                        cursor += 1;
                    }
                }
                debug_assert_eq!(cursor, total_owners);
                let len = self.word(total_owners);
                self.invoke(
                    self.signatures.compact_roots,
                    runtime::compact_loop_roots as *const () as usize,
                    &[self.activation, object_base, owned_base, buf, len],
                );
                self.clobber_global_value_slots();
                self.builder.ins().jump(done, &[]);
                self.builder.switch_to_block(done);
            }
        }

        if let Some(next_depth) = sloppy_next_depth {
            self.builder.def_var(depth_var, next_depth);
        }
        self.builder.ins().jump(entry_block, &[]);
    }
}
