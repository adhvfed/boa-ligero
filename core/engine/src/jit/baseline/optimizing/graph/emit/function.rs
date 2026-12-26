//! Emits the blocks of one function.

use super::*;

impl Emitter<'_, '_> {
    /// Emits prologue type/shape guards for top-level observed receiver and
    /// argument specializations, routing any mismatch through a single cold
    /// block that flags `Activation::deopted_input_code` before exiting at PC 0.
    fn emit_root_input_guards(&mut self, frame: &Frame<'_>) {
        const SHAPE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
        let has_any = frame
            .input_types
            .iter()
            .enumerate()
            .any(|(idx, &ty)| idx < frame.inputs.len() && ty != KnownType::Any);
        if !has_any {
            return;
        }
        let guard_miss = self.builder.create_block();
        self.builder.set_cold_block(guard_miss);
        for (idx, &ty) in frame.input_types.iter().enumerate() {
            if idx >= frame.inputs.len() || ty == KnownType::Any {
                continue;
            }
            let bits = frame.inputs[idx].bits;
            match ty {
                KnownType::Int32 => {
                    let tag = self.tag(bits);
                    let bad = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        tag,
                        jit_tag(JsValue::JIT_INT32_TAG),
                    );
                    self.check(bad, guard_miss);
                }
                KnownType::Float => {
                    let bad = self.builder.ins().icmp_imm(
                        IntCC::SignedGreaterThanOrEqual,
                        bits,
                        JsValue::JIT_INT32_TAG.cast_signed(),
                    );
                    self.check(bad, guard_miss);
                }
                KnownType::Number => {
                    let bad = self.builder.ins().icmp_imm(
                        IntCC::SignedGreaterThanOrEqual,
                        bits,
                        JsValue::JIT_BOOLEAN_TAG.cast_signed(),
                    );
                    self.check(bad, guard_miss);
                }
                KnownType::Bool => {
                    let tag = self.tag(bits);
                    let bad = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        tag,
                        jit_tag(JsValue::JIT_BOOLEAN_TAG),
                    );
                    self.check(bad, guard_miss);
                }
                KnownType::ObjectShape(raw) => {
                    let obj = self
                        .builder
                        .ins()
                        .iadd_imm(bits, -(JsValue::JIT_FIRST_POINTER_TAG as i64));
                    let not_obj = self.builder.ins().icmp_imm(
                        IntCC::UnsignedGreaterThan,
                        obj,
                        JsValue::JIT_POINTER_MASK as i64,
                    );
                    self.check(not_obj, guard_miss);
                    let actual =
                        self.builder
                            .ins()
                            .load(WORD, MemFlags::trusted(), obj, SHAPE_OFFSET);
                    let exact_inline = (raw & Shape::JIT_INLINE_STORAGE_BIT) != 0;
                    let cmp_actual = if exact_inline {
                        actual
                    } else {
                        self.builder
                            .ins()
                            .band_imm(actual, !(Shape::JIT_INLINE_STORAGE_BIT as i64))
                    };
                    let bad = self
                        .builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, cmp_actual, raw as i64);
                    self.check(bad, guard_miss);
                }
                _ => {}
            }
        }
        let cont = self.create_block();
        self.builder.ins().jump(cont, &[]);
        self.builder.switch_to_block(guard_miss);
        let code_id = self
            .builder
            .ins()
            .iconst(types::I64, frame.function.code().debug_id.cast_signed());
        self.builder.ins().store(
            MemFlags::trusted(),
            code_id,
            self.activation,
            offset_of!(Activation, deopted_input_code) as i32,
        );
        let argc = self.word(frame.function.key.arguments);
        self.builder.ins().store(
            MemFlags::trusted(),
            argc,
            self.activation,
            offset_of!(Activation, deopted_input_argc) as i32,
        );
        self.builder.ins().jump(frame.misses[&0], &[]);
        self.builder.switch_to_block(cont);
    }

    #[allow(clippy::large_types_passed_by_value)]
    pub(super) fn function(
        &mut self,
        function: &Gc<Function>,
        selected: &Selected,
        entry: FrameEntry<'_>,
    ) {
        let FrameEntry {
            loop_batch,
            input_ptr,
            inputs,
            depth,
            returns,
            callers,
            caller_exit,
            construct_miss,
            staged_init,
            staged_deferred,
            staged_deferred_array,
            input_facts,
            input_types,
            input_virtuals,
            input_virtual_arrays,
            input_const_objects,
            input_aliases,
            return_virtual,
            return_transient,
            return_no_gc_object,
            is_construct,
            vclosure,
            float_demand,
        } = entry;
        let captured_callee = if vclosure.is_some() {
            self.vclosure_frames
                .last()
                .expect("defining vclosure frame")
                .captured_callee
        } else {
            inputs[1]
        };
        let vclosure_id = vclosure.map(|(id, _)| id);
        let has_vclosure_tail = vclosure.is_some_and(|(_, has_tail)| has_tail);
        let ancestor_lazy_own_slots: usize = self
            .vclosure_frames
            .iter()
            .filter_map(|vf| vf.lazy_vm_env.as_ref().map(|l| l.own_count))
            .sum();
        let collect_return = std::mem::take(&mut self.collect_next_return_slot_cache);
        let outer_return_cache = std::mem::replace(
            &mut self.return_slot_cache,
            if collect_return {
                ReturnMerge::Unvisited
            } else {
                ReturnMerge::Disabled
            },
        );
        let outer_return_known_arrays = std::mem::replace(
            &mut self.return_known_arrays,
            if collect_return {
                ReturnMerge::Unvisited
            } else {
                ReturnMerge::Disabled
            },
        );
        let outer_return_known_masks =
            std::mem::replace(&mut self.return_known_masks, ReturnMerge::Unvisited);
        let outer_value_knowledge = self.value_knowledge.clone();
        let outer_return_value_knowledge = std::mem::replace(
            &mut self.return_value_knowledge,
            if collect_return {
                ReturnMerge::Unvisited
            } else {
                ReturnMerge::Disabled
            },
        );
        self.dependencies.functions.push(Gc::clone(function));
        let code = function.code();
        let undefined = self.immediate(JsValue::undefined().jit_bits());
        let operands = (0..function.plan.stack)
            .map(|_| Slot::new(self.builder, undefined))
            .collect();
        let accumulator = Slot::new(self.builder, undefined);
        let loop_iterations = (function.plan.has_loop_count && !selected.boundary_calls.is_empty())
            .then(|| {
                let count = self.builder.declare_var(WORD);
                let zero = self.word(0);
                self.builder.def_var(count, zero);
                count
            });
        let self_tail_call_pcs: FxHashSet<u32> = if callers.is_empty()
            && construct_miss.is_none()
            && !is_construct
            && vclosure.is_none()
            && selected.virtual_closures.is_empty()
            && !code.has_function_scope()
            && !function.plan.lazy_vm_env
            && !function.plan.has_virtual_arguments
            && staged_init.is_none()
            && return_virtual.is_none()
            && inputs.len() == function.key.arguments + 2
            && function
                .plan
                .operations
                .first()
                .is_some_and(|op| op.pc == 0)
        {
            let ops = &function.plan.operations;
            ops.iter()
                .enumerate()
                .filter_map(|(idx, op)| {
                    let Step::Call(argc) = op.step else {
                        return None;
                    };
                    if argc != function.key.arguments {
                        return None;
                    }
                    let site = selected.calls.get(&op.pc)?;
                    if site.boundary
                        || !site
                            .targets
                            .iter()
                            .any(|t| matches!(t, Call::SelfRecursive(_)))
                    {
                        return None;
                    }
                    is_tail_return_after_call(ops, idx).then_some(op.pc)
                })
                .collect()
        } else {
            FxHashSet::default()
        };
        let (
            input_ptr,
            self_tail_call,
            vclosure_tail_input_slots,
            vclosure_tail_depth_var,
            vclosure_tail_entry_bases,
            vclosure_tail_compact_buf,
            root_bases,
        ) = if !self_tail_call_pcs.is_empty() {
            let input_slots: Vec<Slot> = inputs
                .iter()
                .map(|&pair| Slot::new(self.builder, pair))
                .collect();
            let (tco_input_ptr, input_buf) = if self.lean_self_entry {
                (None, None)
            } else {
                let input_buf = self.stack(inputs.len() * size_of::<NativeValue>());
                let buf_addr = self.builder.ins().stack_addr(WORD, input_buf, 0);
                for (index, &pair) in inputs.iter().enumerate() {
                    pair.store(self.builder, buf_addr, index);
                }
                (Some(buf_addr), Some(input_buf))
            };
            let depth_var = self.builder.declare_var(WORD);
            self.builder.def_var(depth_var, depth);
            let entry_root_bases = self
                .reclaims_roots
                .then(|| (self.root_count::<true>(), self.root_count::<false>()));
            let compact_buf =
                self.stack(inputs.len().saturating_sub(1) * size_of::<*const JsValue>());
            let root_bases = (self.reclaims_roots && function.plan.has_loop_count).then(|| {
                let obj_var = self.builder.declare_var(WORD);
                let own_var = self.builder.declare_var(WORD);
                let zero = self.word(0);
                self.builder.def_var(obj_var, zero);
                self.builder.def_var(own_var, zero);
                RootBases::Dynamic(obj_var, own_var)
            });
            (
                tco_input_ptr,
                Some(SelfTailCallState {
                    pcs: self_tail_call_pcs,
                    input_slots,
                    input_buf,
                    depth_var,
                    entry_root_bases,
                    compact_buf,
                }),
                None,
                None,
                None,
                None,
                root_bases,
            )
        } else if has_vclosure_tail {
            let input_slots: Vec<Slot> = inputs
                .iter()
                .map(|&pair| Slot::new(self.builder, pair))
                .collect();
            let depth_var = self.builder.declare_var(WORD);
            self.builder.def_var(depth_var, depth);
            let entry_root_bases = self.reclaims_roots.then(|| {
                let obj_var = self.builder.declare_var(WORD);
                let own_var = self.builder.declare_var(WORD);
                let obj = self.root_count::<true>();
                let own = self.root_count::<false>();
                self.builder.def_var(obj_var, obj);
                self.builder.def_var(own_var, own);
                (obj_var, own_var)
            });
            let compact_slots = (inputs.len().saturating_sub(1) + ancestor_lazy_own_slots).max(1);
            let compact_buf = self.stack(compact_slots * size_of::<*const JsValue>());
            let root_bases = (self.reclaims_roots && function.plan.has_loop_count).then(|| {
                let obj_var = self.builder.declare_var(WORD);
                let own_var = self.builder.declare_var(WORD);
                let zero = self.word(0);
                self.builder.def_var(obj_var, zero);
                self.builder.def_var(own_var, zero);
                RootBases::Dynamic(obj_var, own_var)
            });
            (
                None,
                None,
                Some(input_slots),
                Some(depth_var),
                entry_root_bases,
                Some(compact_buf),
                root_bases,
            )
        } else {
            let root_bases = (self.reclaims_roots && function.plan.has_loop_count)
                .then(|| RootBases::Static(self.root_count::<true>(), self.root_count::<false>()));
            (input_ptr, None, None, None, None, None, root_bases)
        };
        let blocks: FxHashMap<_, _> = function
            .plan
            .operations
            .iter()
            .map(|op| (op.pc, self.builder.create_block()))
            .collect();
        let misses: FxHashMap<_, _> = if construct_miss.is_none() {
            function
                .plan
                .operations
                .iter()
                .map(|op| {
                    let miss = self.builder.create_block();
                    self.builder.set_cold_block(miss);
                    (op.pc, miss)
                })
                .collect()
        } else {
            FxHashMap::default()
        };
        let loop_sites: FxHashMap<_, _> = if construct_miss.is_none()
            && !function.plan.has_virtual_arguments
            && selected.virtual_closures.is_empty()
            && self.vclosure_frames.is_empty()
            && vclosure.is_none()
        {
            function
                .plan
                .loops
                .iter()
                .filter(|site| {
                    site.all_pcs_in(&blocks)
                        && !super::super::site_skipped_for_calls(site, selected)
                })
                .map(|site| (site.header, site))
                .collect()
        } else {
            FxHashMap::default()
        };
        // A loop kernel resumes inside its loop with registers this
        // function's analysis does not see.
        let opaque = loop_sites
            .values()
            .flat_map(|site| site.operation_pcs().chain(site.exit_pcs()))
            .collect::<FxHashSet<u32>>();
        let loop_written_mask = loop_sites.values().fold(0_u64, |mask, site| {
            let extra = if site.has_calls() { u64::MAX } else { 0 };
            mask | site.written_registers() | extra
        });
        let classes = function.plan.value_classes(inputs.len(), &opaque);
        let can_return = &function.plan.can_return;
        let FrameVirtualPlan {
            virtuals,
            virtual_constructs,
            virtual_deferred_constructs,
            virtual_deferred_arrays,
            virtual_arrays,
            virtual_array_creations,
            owned_virtual_array,
            virtual_op_states,
            virtual_edges,
        } = if staged_init.is_some() {
            FrameVirtualPlan::default()
        } else {
            self.analyze_frame_virtuals(
                function,
                selected,
                &classes,
                &opaque,
                can_return,
                input_virtuals,
                input_virtual_arrays,
                return_virtual,
                undefined,
            )
        };
        if !self.no_gc
            && callers.is_empty()
            && construct_miss.is_none()
            && !is_construct
            && vclosure.is_none()
            && staged_init.is_none()
            && frame_has_no_gc_allocations(
                function,
                selected,
                &classes,
                &virtuals,
                &virtual_constructs,
                &virtual_deferred_constructs,
                &virtual_deferred_arrays,
                &virtual_array_creations,
                &virtual_edges,
                &opaque,
                &self.ic_fallback_sites,
                self.allow_speculate_ic,
            )
        {
            self.no_gc = true;
        }
        let mut virtual_args = FxHashMap::default();
        if function.plan.has_virtual_arguments {
            for (op_index, op) in function.plan.operations.iter().enumerate() {
                if let Step::VirtualArguments(_, mapped) = op.step {
                    let class = classes.result(op_index, 0);
                    let id = self.next_virtual_id;
                    self.next_virtual_id += 1;
                    virtual_args.insert(class, VirtualArguments { id, mapped });
                }
            }
        }
        let types = if virtuals.is_empty() {
            let mut fr = FieldRepContext {
                allow_speculate_ic: self.allow_speculate_ic,
                ic_fallback_sites: &self.ic_fallback_sites,
                deps: &mut self.dependencies.field_reps.deps,
                has_stability_deps: &mut self.has_stability_deps,
            };
            function.plan.value_types(
                function,
                selected,
                input_types,
                &opaque,
                function.key.arguments,
                &self.skip_const_globals,
                self.self_return_type,
                float_demand,
                None,
                Some(&mut fr),
            )
        } else {
            let mut external_vobj_ids: FxHashSet<u32> = FxHashSet::default();
            let mut forced_f64: FxHashSet<(u32, usize)> = FxHashSet::default();
            for vobj in input_virtuals.iter().flatten().chain(return_virtual) {
                external_vobj_ids.insert(vobj.id);
                for (slot_idx, slot) in vobj.fields.borrow().iter().enumerate() {
                    if matches!(slot, FieldSlot::F64(_)) {
                        forced_f64.insert((vobj.id, slot_idx));
                    }
                }
            }
            let mut class_to_vobj: FxHashMap<u32, VirtualTypeTarget> = FxHashMap::default();
            let mut unique_vobjs: FxHashMap<u32, VirtualObject> = FxHashMap::default();
            for (&class, vobj) in &virtuals {
                class_to_vobj.insert(
                    class,
                    VirtualTypeTarget {
                        id: vobj.id,
                        keys: Rc::clone(&vobj.keys),
                        growing: vobj.states.is_some(),
                    },
                );
                unique_vobjs.entry(vobj.id).or_insert_with(|| vobj.clone());
            }
            let mut copy_edges: FxHashMap<(usize, u32), Vec<(u32, u32)>> = FxHashMap::default();
            for (&edge_key, actions) in &virtual_edges {
                let mut pairs = Vec::new();
                for action in actions {
                    if let &VirtualEdgeAction::Copy { src, dst } = action
                        && let (Some(sv), Some(dv)) = (virtuals.get(&src), virtuals.get(&dst))
                        && sv.id != dv.id
                    {
                        pairs.push((sv.id, dv.id));
                    }
                }
                if !pairs.is_empty() {
                    copy_edges.insert(edge_key, pairs);
                }
            }
            let mut base_field_types: FxHashMap<u32, Vec<(KnownType, bool)>> = FxHashMap::default();
            for (&id, vobj) in &unique_vobjs {
                let init_vec = if external_vobj_ids.contains(&id) {
                    vobj.field_types
                        .borrow()
                        .iter()
                        .map(|&ty| (ty, ty.is_float()))
                        .collect()
                } else if vobj.states.is_some() {
                    vec![(KnownType::Any, false); vobj.keys.len()]
                } else {
                    let mut vec = vec![(KnownType::Bottom, false); vobj.keys.len()];
                    if let Some(ref def) = vobj.deferred {
                        vec[def.field_idx] = (KnownType::Object, false);
                    }
                    vec
                };
                base_field_types.insert(id, init_vec);
            }
            let mut final_types;
            let mut final_field_types;
            let mut pass = 0usize;
            loop {
                let mut field_types_map = base_field_types.clone();
                let mut vctx = VirtualTypeContext {
                    classes: &classes,
                    class_to_vobj: &class_to_vobj,
                    virtual_constructs: &virtual_constructs,
                    virtual_deferred_constructs: &virtual_deferred_constructs,
                    copy_edges: &copy_edges,
                    field_types: &mut field_types_map,
                    forced_f64: &forced_f64,
                };
                let mut fr = FieldRepContext {
                    allow_speculate_ic: self.allow_speculate_ic,
                    ic_fallback_sites: &self.ic_fallback_sites,
                    deps: &mut self.dependencies.field_reps.deps,
                    has_stability_deps: &mut self.has_stability_deps,
                };
                final_types = function.plan.value_types(
                    function,
                    selected,
                    input_types,
                    &opaque,
                    function.key.arguments,
                    &self.skip_const_globals,
                    self.self_return_type,
                    float_demand,
                    Some(&mut vctx),
                    Some(&mut fr),
                );
                final_field_types = field_types_map;
                let mut need_rerun = false;
                for (&id, vobj) in &unique_vobjs {
                    if external_vobj_ids.contains(&id) || vobj.states.is_some() {
                        continue;
                    }
                    let def_idx = vobj.deferred.as_ref().map(|d| d.field_idx);
                    if let Some(fields) = final_field_types.get(&id) {
                        for (slot_idx, &(ty, has_float)) in fields.iter().enumerate() {
                            if def_idx == Some(slot_idx) {
                                continue;
                            }
                            let key = (id, slot_idx);
                            if ty.is_number() && has_float {
                                if forced_f64.insert(key) && !ty.is_float() {
                                    need_rerun = true;
                                }
                            } else if forced_f64.remove(&key) {
                                need_rerun = true;
                            }
                        }
                    }
                }
                pass += 1;
                if !need_rerun || pass >= 4 {
                    break;
                }
            }
            let zero_f64 = self.builder.ins().f64const(0.0);
            for (&id, vobj) in &unique_vobjs {
                if external_vobj_ids.contains(&id) || vobj.states.is_some() {
                    continue;
                }
                if let Some(fields) = final_field_types.get(&id) {
                    let mut field_types_mut = vobj.field_types.borrow_mut();
                    let mut field_slots_mut = vobj.fields.borrow_mut();
                    for (slot_idx, &(ty, _)) in fields.iter().enumerate() {
                        if forced_f64.contains(&(id, slot_idx)) {
                            field_types_mut[slot_idx] = KnownType::Float;
                            let var = self.builder.declare_var(types::F64);
                            self.builder.def_var(var, zero_f64);
                            field_slots_mut[slot_idx] = FieldSlot::F64(var);
                        } else {
                            field_types_mut[slot_idx] = if ty == KnownType::Bottom {
                                KnownType::Any
                            } else {
                                ty
                            };
                        }
                    }
                }
            }
            final_types
        };
        let mut unboxed_kinds = types.unboxed_registers(
            &function.plan,
            code.register_count as usize,
            input_types,
            loop_written_mask,
        );
        if !virtuals.is_empty() || !virtual_args.is_empty() {
            let reg_count = code.register_count as usize;
            for op_index in 0..function.plan.operations.len() {
                let state = classes.state(op_index);
                for (r, slot_kind) in unboxed_kinds.iter_mut().enumerate().take(reg_count) {
                    if virtuals.contains_key(&state[r]) || virtual_args.contains_key(&state[r]) {
                        *slot_kind = None;
                    }
                }
            }
            for actions in virtual_edges.values() {
                for action in actions {
                    if let &VirtualEdgeAction::Materialize { loc, .. } = action
                        && loc < reg_count
                    {
                        unboxed_kinds[loc] = None;
                    }
                }
            }
        }
        let registers = unboxed_kinds
            .into_iter()
            .map(|kind| RegSlot::new(self.builder, kind, undefined))
            .collect();
        let loop_regs = (!loop_sites.is_empty())
            .then(|| self.stack(code.register_count as usize * size_of::<NativeValue>()));
        let loop_iters_slot = (!loop_sites.is_empty() && loop_iterations.is_some())
            .then(|| self.stack(size_of::<u64>()));
        let methods = selected
            .calls
            .values()
            .filter_map(|site| {
                let load = site.method?;
                let variable = self.builder.declare_var(WORD);
                let zero = self.word(0);
                self.builder.def_var(variable, zero);
                let ic = &function.code().ic[load.index];
                let own = ic.native_own_snapshots();
                let inherited = ic.native_inherited_slots();
                let all_exact = (!own.is_empty() || !inherited.is_empty())
                    && own.iter().all(NativeOwnSnapshot::is_exact_shape)
                    && inherited.iter().all(NativeInheritedSlot::is_exact_shape);
                let arm_shapes = if all_exact {
                    site.targets
                        .iter()
                        .map(|target| {
                            let mut unique_shape: Option<usize> = None;
                            for entry in &inherited {
                                if runtime::Key::from_value(
                                    &entry.value,
                                    target.function().key.arguments,
                                ) == Some(target.function().key)
                                {
                                    let shape = entry.exact_receiver_shape()?;
                                    match unique_shape {
                                        None => unique_shape = Some(shape),
                                        Some(prev) if prev == shape => {}
                                        Some(_) => return None,
                                    }
                                }
                            }
                            unique_shape
                        })
                        .collect()
                } else {
                    vec![None; site.targets.len()]
                };
                let arm_known_shapes = site
                    .targets
                    .iter()
                    .map(|target| {
                        let mut unique: Option<(usize, SharedShape)> = None;
                        for entry in &inherited {
                            if runtime::Key::from_value(
                                &entry.value,
                                target.function().key.arguments,
                            ) == Some(target.function().key)
                            {
                                let shared = entry.receiver_shared_shape();
                                if !shared.is_stable() || !shared.is_ordinary_named_reads() {
                                    return None;
                                }
                                let raw = if all_exact {
                                    entry.exact_receiver_shape()?
                                } else {
                                    entry.receiver_shape()
                                };
                                match unique {
                                    None => unique = Some((raw, shared.clone())),
                                    Some((prev_raw, _))
                                        if (prev_raw & !Shape::JIT_INLINE_STORAGE_BIT)
                                            == (raw & !Shape::JIT_INLINE_STORAGE_BIT) =>
                                    {
                                        if prev_raw != raw {
                                            unique = Some((
                                                prev_raw & !Shape::JIT_INLINE_STORAGE_BIT,
                                                shared.clone(),
                                            ));
                                        }
                                    }
                                    Some(_) => return None,
                                }
                            }
                        }
                        unique
                    })
                    .collect();
                let elided = if load.elidable {
                    site.targets
                        .iter()
                        .map(|target| {
                            if !matches!(target, Call::Inline(..)) {
                                return None;
                            }
                            let primary_bits = target.function().primary_callee_bits?;
                            let mut matched: Option<(u64, Box<JsValue>)> = None;
                            for entry in &inherited {
                                if runtime::Key::from_value(
                                    &entry.value,
                                    target.function().key.arguments,
                                ) == Some(target.function().key)
                                {
                                    let bits = entry.value_bits();
                                    let owning = (bits & JsValue::JIT_KIND_MASK)
                                        >= JsValue::JIT_FIRST_POINTER_TAG;
                                    if !owning || bits != primary_bits {
                                        return None;
                                    }
                                    if matched.is_none() {
                                        matched = Some((bits, Box::new((*entry.value).clone())));
                                    }
                                }
                            }
                            let (bits, snapshot) = matched?;
                            let owner_ptr = std::ptr::from_ref(&*snapshot) as usize;
                            self.dependencies.global_values.push(snapshot);
                            Some((bits, owner_ptr))
                        })
                        .collect()
                } else {
                    vec![None; site.targets.len()]
                };
                Some((
                    load.pc,
                    MethodDispatch {
                        selector: variable,
                        targets: &site.targets,
                        elided,
                        all_paths_selected: Cell::new(false),
                        arm_shapes,
                        arm_known_shapes,
                        load_epoch: Cell::new(None),
                        verified_ordinary_writes: Cell::new(false),
                    },
                ))
            })
            .collect();
        let facts_base = self.facts.len();
        let class_facts = self.receiver_classes(
            function,
            selected,
            &classes,
            staged_init.is_some(),
            &virtuals,
            input_facts,
            input_aliases,
        );
        let mut receivers = FxHashMap::default();
        let mut merge_resets: FxHashMap<u32, Vec<ReceiverFacts>> = FxHashMap::default();
        let mut result_resets: FxHashMap<u32, Vec<ReceiverFacts>> = FxHashMap::default();
        for (&class, &facts) in &class_facts {
            match classes.origin(class) {
                Some(ClassOrigin::Input(_)) | None => {}
                Some(ClassOrigin::Result(index)) => {
                    let pc = function.plan.operations[index].pc;
                    result_resets.entry(pc).or_default().push(facts);
                }
                Some(ClassOrigin::Merge(index)) => {
                    let pc = function.plan.operations[index].pc;
                    merge_resets.entry(pc).or_default().push(facts);
                }
            }
        }
        for (index, op) in function.plan.operations.iter().enumerate() {
            if let Some(class) = Self::receiver_class(&classes, index, op, staged_init.is_some())
                && let Some(&facts) = class_facts.get(&class)
            {
                receivers.insert(op.pc, facts);
            }
        }
        let this_known_from_caller = input_types.first().is_some_and(|ty| ty.is_object())
            || input_virtuals.first().is_some_and(Option::is_some);
        let this_checked =
            if staged_init.is_none() && !function.code().strict() && !this_known_from_caller {
                let this_ops = function
                    .plan
                    .operations
                    .iter()
                    .filter(|op| matches!(op.step, Step::This(_)))
                    .count();
                if this_ops >= 2 || (this_ops == 1 && function.plan.has_loop_count) {
                    let var = self.builder.declare_var(WORD);
                    let zero = self.word(0);
                    self.builder.def_var(var, zero);
                    Some(var)
                } else {
                    None
                }
            } else {
                None
            };
        let lazy_vm_env = if function.plan.lazy_vm_env {
            debug_assert!(
                vclosure.is_some()
                    || (callers.is_empty() && construct_miss.is_none() && caller_exit.is_none())
            );
            let ops = &function.plan.operations;
            let mut may_be_materialized = vec![false; ops.len()];
            let mut mat_pending = Vec::new();
            let mark_mat = |idx: usize, flags: &mut [bool], work: &mut Vec<usize>| {
                if !flags[idx] {
                    flags[idx] = true;
                    work.push(idx);
                }
            };
            for (idx, op) in ops.iter().enumerate() {
                let is_loop_site = loop_sites.contains_key(&op.pc);
                let materializes_here = is_loop_site
                    || (matches!(op.step, Step::GetFunction(..))
                        && !selected.elided_get_functions.contains_key(&op.pc))
                    || (matches!(op.step, Step::Call(_))
                        && (selected.boundary_calls.contains(&op.pc)
                            || selected.calls.get(&op.pc).is_some_and(|s| s.boundary)))
                    || (matches!(op.step, Step::Construct(_))
                        && selected.boundary_calls.contains(&op.pc));
                if is_loop_site {
                    mark_mat(idx, &mut may_be_materialized, &mut mat_pending);
                }
                if materializes_here {
                    if let Some(target_pc) = op.target
                        && let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc)
                    {
                        mark_mat(t_idx, &mut may_be_materialized, &mut mat_pending);
                    }
                    if op.step.falls_through()
                        && let Ok(n_idx) = ops.binary_search_by_key(&op.next, |o| o.pc)
                    {
                        mark_mat(n_idx, &mut may_be_materialized, &mut mat_pending);
                    }
                }
            }
            while let Some(idx) = mat_pending.pop() {
                let op = &ops[idx];
                if let Some(target_pc) = op.target
                    && let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc)
                {
                    mark_mat(t_idx, &mut may_be_materialized, &mut mat_pending);
                }
                if op.step.falls_through()
                    && let Ok(n_idx) = ops.binary_search_by_key(&op.next, |o| o.pc)
                {
                    mark_mat(n_idx, &mut may_be_materialized, &mut mat_pending);
                }
            }
            let env_slot = self.stack(size_of::<LazyVmEnv>());
            let active = self.builder.declare_var(types::I8);
            let zero_i8 = self.builder.ins().iconst(types::I8, 0);
            self.builder.def_var(active, zero_i8);
            self.builder
                .ins()
                .stack_store(zero_i8, env_slot, offset_of!(LazyVmEnv, active) as i32);
            let init_mask = self.builder.declare_var(WORD);
            let zero_word = self.word(0);
            self.builder.def_var(init_mask, zero_word);
            let count = function.plan.own_scope_bindings as usize;
            let args_slot = self.stack(size_of::<LazyEnvArgs>());
            let values_slot = self.stack(count.max(1) * size_of::<NativeValue>());
            let out_slots_slot = self.stack(count.max(1) * size_of::<*const JsValue>());
            if !function.code().strict() && !has_vclosure_tail {
                let this_bits = inputs[0].bits;
                let tag = self.tag(this_bits);
                let ok = self.tag_range(
                    tag,
                    JsValue::JIT_NULLISH_TAG,
                    JsValue::JIT_FIRST_POINTER_TAG,
                );
                self.require_nonzero(ok, misses[&0]);
            }
            let values_ptr = self.builder.ins().stack_addr(WORD, values_slot, 0);
            for idx in 0..count {
                undefined.store(self.builder, values_ptr, idx);
            }
            let out_slots_ptr = self.builder.ins().stack_addr(WORD, out_slots_slot, 0);
            let args_ptr = self.builder.ins().stack_addr(WORD, args_slot, 0);
            inputs[0].store(self.builder, args_ptr, 0);
            inputs[1].store(self.builder, args_ptr, 1);
            self.builder.ins().store(
                MemFlags::trusted(),
                values_ptr,
                args_ptr,
                offset_of!(LazyEnvArgs, values) as i32,
            );
            self.builder.ins().store(
                MemFlags::trusted(),
                out_slots_ptr,
                args_ptr,
                offset_of!(LazyEnvArgs, out_slots) as i32,
            );
            Some(LazyVmEnvState {
                env_slot,
                active,
                init_mask,
                own_count: count,
                args_slot,
                values_slot,
                out_slots_slot,
                may_be_materialized,
            })
        } else {
            None
        };
        if callers.is_empty() && construct_miss.is_none() && caller_exit.is_none() {
            let root_poison_addr = if self.root_global_poison_addr != 0 {
                self.root_global_poison_addr
            } else if needs_binding_env_guard_recursive(function, selected) {
                self.realm_global_poison_addr
            } else {
                0
            };
            if self.lean_self_entry {
                // External entry already validated root_poison, remaining_stack,
                // inline_depth, and FIELD_REP_GEN; direct self-calls validate
                // remaining_stack, inline_depth, and dirty field reps before calling.
                if root_poison_addr != 0 {
                    self.known_valid_masks.realm_poison_clear = true;
                }
            } else {
                if root_poison_addr != 0 {
                    self.check_realm_env_clean(root_poison_addr, misses[&0]);
                    self.known_valid_masks.realm_poison_clear = true;
                }
                let inline_stack = max_inline_stack(function, selected);
                let remaining_stack = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    self.activation,
                    offset_of!(Activation, remaining_stack) as i32,
                );
                let stack_overflow = self.builder.ins().icmp_imm(
                    IntCC::UnsignedLessThan,
                    remaining_stack,
                    inline_stack as i64,
                );
                self.check(stack_overflow, misses[&0]);
                let inline_depth = max_inline_depth(selected);
                if inline_depth > 1 {
                    let deepest = self
                        .builder
                        .ins()
                        .iadd_imm(depth, (inline_depth - 1) as i64);
                    let max_depth = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        self.activation,
                        offset_of!(Activation, max_depth) as i32,
                    );
                    let overflow =
                        self.builder
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThan, deepest, max_depth);
                    self.check(overflow, misses[&0]);
                }
                if self.has_lean_field_rep_callees {
                    self.emit_field_rep_check_raw(misses[&0]);
                } else {
                    self.emit_field_rep_check_point(misses[&0], &FieldRepDirty::Any);
                }
                self.emit_const_deps_check_point(misses[&0]);
            }
        }
        let mut backward_targets: FxHashSet<u32> = function
            .plan
            .operations
            .iter()
            .filter_map(|op| op.target.filter(|&target| target <= op.pc))
            .collect();
        if self_tail_call.is_some() || has_vclosure_tail {
            backward_targets.insert(0);
        }
        let captured_slots_base = self.captured_slots.len();
        let captured_batch_base = self.captured_batch_vars.len();
        let mut captured_counts: FxHashMap<usize, usize> = FxHashMap::default();
        let mut locally_init_bindings: FxHashSet<usize> = FxHashSet::default();
        for op in &function.plan.operations {
            if selected.vclosure_ref_loads.contains_key(&op.pc)
                || selected.vclosure_binding_stores.contains_key(&op.pc)
            {
                continue;
            }
            let binding = match op.step {
                Step::Captured(_, binding)
                | Step::StoreCaptured(_, binding)
                | Step::CaptureCapturedLocator(Some(_), binding) => Some(binding),
                Step::PutLexical(_, binding)
                | Step::DefInitVar(_, binding)
                | Step::DefVar(binding) => {
                    locally_init_bindings.insert(binding);
                    Some(binding)
                }
                Step::StoreCapturedGlobal(_, BindingRef::Captured { binding_index }) => {
                    Some(binding_index as usize)
                }
                _ => None,
            };
            if let Some(binding) = binding {
                *captured_counts.entry(binding).or_default() += 1;
            }
        }
        let mut outer_candidates: Vec<_> = captured_counts
            .iter()
            .filter_map(|(&binding, &count)| {
                if locally_init_bindings.contains(&binding) {
                    return None;
                }
                let capture = function.plan.outer_capture(code, binding)?;
                if vclosure.is_some() {
                    for vf in self.vclosure_frames.iter().rev() {
                        if vf.lazy_vm_env.is_some() && vf.own_scope_stack_idx == Some(capture.scope)
                        {
                            return None;
                        }
                        if vf.vclosure_id.is_none() {
                            break;
                        }
                    }
                }
                Some((binding, count, capture))
            })
            .collect();
        outer_candidates
            .sort_unstable_by_key(|&(binding, count, _)| (std::cmp::Reverse(count), binding));
        outer_candidates.truncate(32);
        outer_candidates.sort_unstable_by_key(|&(binding, _, capture)| (capture.scope, binding));
        let mut captured_batch = None;
        let mut zero_slot = None;
        if !outer_candidates.is_empty() {
            let count = outer_candidates.len();
            let bindings = outer_candidates
                .iter()
                .map(|&(_, _, capture)| capture)
                .collect();
            let promote_immediately = selected.recursive || selected.has_self_recursion;
            let cache = Box::new(CapturedSlotsCache::new(bindings, promote_immediately));
            let cache_addr = std::ptr::from_ref(&*cache) as usize;
            let slots_addr = cache.slots_ptr() as usize;
            self.dependencies.captured_slots_caches.push(cache);
            let frame_has_calls = function
                .plan
                .operations
                .iter()
                .any(|op| matches!(op.step, Step::Call(_) | Step::Construct(_)));
            let local_slots =
                frame_has_calls.then(|| self.stack((count + 1) * size_of::<*const JsValue>()));
            let base_var = loop_batch.filter(|_| !frame_has_calls).unwrap_or_else(|| {
                let z = *zero_slot.get_or_insert_with(|| self.word(0));
                let base_var = self.builder.declare_var(WORD);
                self.builder.def_var(base_var, z);
                base_var
            });
            self.captured_batch_vars
                .push((base_var, cache_addr, slots_addr, captured_callee.bits));
            let indices = outer_candidates
                .iter()
                .enumerate()
                .map(|(idx, &(binding, _, _))| (binding, idx))
                .collect();
            captured_batch = Some(CapturedBatch {
                base_var,
                cache_addr,
                slots_addr,
                local_slots,
                function_word: std::ptr::from_ref(&**function) as usize,
                count,
                indices,
            });
        }
        let poison_flag = if function.plan.needs_binding_env_guard()
            && !(self.lean_self_entry && callers.is_empty() && construct_miss.is_none())
        {
            let entry_miss = construct_miss.unwrap_or_else(|| misses[&0]);
            self.resolve_binding_env_guard(
                function,
                selected,
                captured_callee,
                captured_batch.as_ref(),
                entry_miss,
            )
        } else {
            None
        };
        let mut captured_slots = FxHashMap::default();
        if !captured_counts.is_empty() {
            let has_loop = !backward_targets.is_empty() || function.plan.has_loop_count;
            for (binding, count) in captured_counts {
                if captured_batch
                    .as_ref()
                    .is_some_and(|batch| batch.indices.contains_key(&binding))
                {
                    continue;
                }
                if count >= 2 || has_loop {
                    let z = *zero_slot.get_or_insert_with(|| self.word(0));
                    let var = self.builder.declare_var(WORD);
                    self.builder.def_var(var, z);
                    captured_slots.insert(binding, var);
                    self.captured_slots.push(var);
                }
            }
        }
        let empty_tco_pcs = FxHashSet::default();
        let tco_pcs_ref = self_tail_call
            .as_ref()
            .map_or(&empty_tco_pcs, |tco| &tco.pcs);
        let (return_transient_calls, transient_shared_loads) = if staged_init.is_none()
            && !function.plan.lazy_vm_env
            && function.realm.global_object().borrow().shape().is_unique()
        {
            let return_transient_calls = compute_frame_return_transient_calls(
                function,
                selected,
                &classes,
                &virtuals,
                return_transient,
                &self.ic_fallback_sites,
                self.allow_speculate_ic,
            );
            let transient_shared_loads = compute_frame_transient_shared_loads(
                function,
                selected,
                &classes,
                &types,
                &virtuals,
                &virtual_constructs,
                &virtual_edges,
                input_virtuals,
                return_virtual,
                return_transient,
                &return_transient_calls,
                self.self_preserves_shapes,
                self.self_materializes,
                &self.self_written_globals,
                &self.self_written_properties,
                &self.self_written_captured,
                tco_pcs_ref,
                &self.ic_fallback_sites,
                self.allow_speculate_ic,
                &self.skip_const_globals,
            );
            (return_transient_calls, transient_shared_loads)
        } else {
            (FxHashMap::default(), FxHashSet::default())
        };
        let (no_gc_object_loads, return_no_gc_object_calls) = if !self.no_gc
            && staged_init.is_none()
            && !function.plan.lazy_vm_env
            && !function.plan.needs_vm_frame
            && vclosure.is_none()
            && self.vclosure_frames.is_empty()
        {
            compute_frame_no_gc_object_loads(
                function,
                selected,
                &classes,
                &types,
                &virtuals,
                &virtual_constructs,
                &virtual_deferred_arrays,
                &virtual_array_creations,
                &virtual_edges,
                &opaque,
                &self.ic_fallback_sites,
                self.allow_speculate_ic,
                return_no_gc_object,
            )
        } else {
            (FxHashSet::default(), FxHashSet::default())
        };
        let may_hold_unrooted_objects = self.caller_has_unrooted_objects
            || !no_gc_object_loads.is_empty()
            || !return_no_gc_object_calls.is_empty()
            || return_no_gc_object;
        let prev_caller_has_unrooted_objects = self.caller_has_unrooted_objects;
        self.caller_has_unrooted_objects = may_hold_unrooted_objects;
        let mut frame = Frame {
            function,
            selected,
            inputs,
            input_ptr,
            registers,
            operands,
            accumulator,
            loop_iterations,
            root_bases,
            loop_max_pc: FxHashMap::default(),
            no_overflow_updates: FxHashSet::default(),
            header_roots_emitted: std::cell::RefCell::new(FxHashMap::default()),
            poison_flag,
            depth,
            returns,
            construct_miss,
            staged_init,
            staged_deferred,
            staged_deferred_array,
            blocks,
            misses,
            methods,
            loop_regs,
            loop_iters_slot,
            classes,
            types,
            input_types,
            virtuals,
            virtual_arrays,
            virtual_array_creations,
            virtual_deferred_arrays,
            owned_virtual_array,
            virtual_args,
            virtual_constructs,
            virtual_deferred_constructs,
            virtual_op_states,
            virtual_edges,
            input_virtuals,
            return_virtual,
            can_return,
            class_facts,
            receivers,
            merge_resets,
            result_resets,
            is_construct,
            caller_exit,
            this_checked,
            loop_callees: FxHashMap::default(),
            global_lexical_slots: FxHashMap::default(),
            captured_slots,
            captured_batch,
            transient_shared_loads,
            no_gc_object_loads,
            may_hold_unrooted_objects,
            return_transient_calls,
            return_no_gc_object_calls,
            const_objects: {
                let mut map = FxHashMap::default();
                for (index, opt) in input_const_objects.iter().enumerate() {
                    if let Some(obj) = opt {
                        map.insert(ValueClasses::input(index), obj.clone());
                    }
                }
                std::cell::RefCell::new(map)
            },
            const_types: std::cell::RefCell::new(FxHashMap::default()),
            class_aliases: {
                let mut map = FxHashMap::default();
                for (index, &alias) in input_aliases.iter().enumerate() {
                    if alias != 0 {
                        map.insert(ValueClasses::input(index), alias);
                    }
                }
                std::cell::RefCell::new(map)
            },
            lazy_vm_env: lazy_vm_env.clone(),
            self_tail_call,
            captured_callee,
            vclosure_id,
            vclosure_frame_pushed: !selected.virtual_closures.is_empty()
                || vclosure.is_some()
                || (!self.vclosure_frames.is_empty() && lazy_vm_env.is_some()),
            vclosure_tail_input_slots: vclosure_tail_input_slots.clone(),
            vclosure_tail_depth_var,
        };
        let mut own_defined_vclosures: Vec<u32> = Vec::new();
        if !selected.virtual_closures.is_empty() {
            let zero_i8 = self.builder.ins().iconst(types::I8, 0);
            let mut sites: Vec<&VirtualClosureSite> = selected.virtual_closures.values().collect();
            sites.sort_unstable_by_key(|site| site.id);
            for site in sites {
                let defined_var = self.builder.declare_var(types::I8);
                let stored_var = self.builder.declare_var(types::I8);
                self.builder.def_var(defined_var, zero_i8);
                self.builder.def_var(stored_var, zero_i8);
                let materialized_slot = self.stack(size_of::<NativeValue>());
                let slot_ptr = self.builder.ins().stack_addr(WORD, materialized_slot, 0);
                undefined.store(self.builder, slot_ptr, 0);
                self.vclosure_defs.insert(
                    site.id,
                    VClosureDefState {
                        fn_index: site.fn_index,
                        own_binding_index: site.own_binding_index,
                        defining_function_ptr: std::ptr::from_ref::<Function>(&**function) as usize,
                        defined_var,
                        stored_var,
                        materialized_slot,
                    },
                );
                own_defined_vclosures.push(site.id);
            }
        }
        let vclosure_frame_depth = self.vclosure_frames.len();
        if frame.vclosure_frame_pushed {
            self.vclosure_frames.push(ActiveVClosureFrame {
                vclosure_id,
                function_ptr: std::ptr::from_ref::<Function>(&**function) as usize,
                captured_callee,
                own_scope_stack_idx: function.plan.own_scope_stack_idx,
                lazy_vm_env: lazy_vm_env.clone(),
                defined_vclosures: own_defined_vclosures.clone(),
            });
        }
        if let Some((vc_id, true)) = vclosure {
            self.vclosure_targets.insert(
                vc_id,
                VClosureTailTarget {
                    entry_block: frame.blocks[&0],
                    inline_depth: max_inline_depth(selected),
                    input_slots: vclosure_tail_input_slots.expect("has_vclosure_tail input slots"),
                    depth_var: vclosure_tail_depth_var.expect("has_vclosure_tail depth var"),
                    entry_root_bases: vclosure_tail_entry_bases,
                    compact_buf: vclosure_tail_compact_buf.expect("has_vclosure_tail compact buf"),
                    vclosure_frame_depth,
                },
            );
        }
        let ops = &function.plan.operations;
        let mut pred_count = vec![0u32; ops.len()];
        if !ops.is_empty() {
            pred_count[0] = if frame.self_tail_call.is_some() || has_vclosure_tail {
                2
            } else {
                1
            };
        }
        for op in ops {
            if let Some(target_pc) = op.target
                && let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc)
            {
                pred_count[t_idx] = pred_count[t_idx].saturating_add(1);
            }
            if op.step.falls_through()
                && let Ok(n_idx) = ops.binary_search_by_key(&op.next, |o| o.pc)
            {
                pred_count[n_idx] = pred_count[n_idx].saturating_add(1);
            }
        }
        for &pc in &opaque {
            if let Ok(idx) = ops.binary_search_by_key(&pc, |o| o.pc) {
                pred_count[idx] = pred_count[idx].saturating_add(2);
            }
        }
        let mut saved_caches: FxHashMap<u32, FxHashMap<(u32, JsString), CachedSlot>> =
            FxHashMap::default();
        let mut saved_known_arrays: FxHashMap<u32, FxHashMap<u32, KnownArray>> =
            FxHashMap::default();
        let mut saved_field_aliases: FxHashMap<u32, FxHashMap<(u32, JsString), u32>> =
            FxHashMap::default();
        let mut saved_value_knowledge: FxHashMap<u32, ValueKnowledge> = FxHashMap::default();
        if opaque.contains(&0) {
            self.slot_cache.clear();
            self.known_arrays.clear();
            self.known_field_aliases.clear();
            self.value_knowledge.clear();
        } else {
            saved_caches.insert(0, std::mem::take(&mut self.slot_cache));
            saved_known_arrays.insert(0, std::mem::take(&mut self.known_arrays));
            saved_field_aliases.insert(0, std::mem::take(&mut self.known_field_aliases));
            saved_value_knowledge.insert(0, std::mem::take(&mut self.value_knowledge));
        }
        let (
            loop_clobbered_masks,
            loop_slot_effects,
            loop_max_pc,
            for_loop_entries,
            for_loop_peels,
            reducible_loops,
            no_overflow_updates,
        ) = self.compute_loop_effects(
            function,
            selected,
            &frame,
            &backward_targets,
            &opaque,
            &loop_sites,
            frame.self_tail_call.is_some(),
            has_vclosure_tail,
            frame.can_return,
            &frame.virtual_edges,
            construct_miss.is_none(),
        );
        frame.loop_max_pc = loop_max_pc;
        frame.no_overflow_updates = no_overflow_updates;
        let mut peeled_loop_state: FxHashMap<u32, PeeledLoopState> = FxHashMap::default();
        // An entry guard can reach every backedge, even a for-loop update
        // skipped by the first trip. Require stability across the entire frame,
        // including nested calls and writes through aliases.
        let frame_loop_stable = !backward_targets.is_empty()
            && loop_sites.is_empty()
            && opaque.is_empty()
            && !selected.recursive
            && selected.preserves_shapes
            && !matches!(selected.written_globals, WrittenGlobals::All)
            && !has_vclosure_tail
            && construct_miss.is_none();
        if frame_loop_stable && selected.written_globals.is_empty() && self.no_gc {
            self.predeclare_loop_callees(&mut frame);
        }
        if frame_loop_stable && selected.written_globals.is_empty() && frame.poison_flag.is_none() {
            self.predeclare_global_lexical_slots(&mut frame);
        }
        let frame_clobbered = if frame_loop_stable {
            self.clobbered_masks_for_written(
                &selected.written_globals,
                &selected.written_properties,
            )
        } else {
            KnownValidMasks::ALL
        };
        let stable_methods = if frame_loop_stable && let Some(mask) = self.inherited_valid_mask {
            self.guard_loop_methods(&frame, mask, frame_clobbered.inherited)
        } else {
            0
        };
        let stable_const_globals =
            if frame_loop_stable && let Some(mask) = self.const_global_valid_mask {
                self.guard_loop_const_globals(&frame, mask, frame_clobbered.const_global)
            } else {
                0
            };
        let stable_realm_poison = if frame_loop_stable
            && !frame_clobbered.realm_poison_clear
            && self.realm_global_poison_addr != 0
            && function.realm.environment().jit_poison_flag() as usize
                == self.realm_global_poison_addr
            && needs_binding_env_guard_recursive(function, selected)
        {
            if !self.known_valid_masks.realm_poison_clear {
                self.check_realm_env_clean(self.realm_global_poison_addr, frame.misses[&0]);
                self.known_valid_masks.realm_poison_clear = true;
            }
            true
        } else {
            false
        };
        self.known_valid_masks.inherited |= stable_methods;
        self.known_valid_masks.const_global |= stable_const_globals;
        let mut saved_masks: FxHashMap<u32, KnownValidMasks> = FxHashMap::default();
        if !opaque.contains(&0) {
            saved_masks.insert(0, self.known_valid_masks);
        }
        if callers.is_empty()
            && construct_miss.is_none()
            && !is_construct
            && vclosure.is_none()
            && !input_types.is_empty()
        {
            self.emit_root_input_guards(&frame);
        }
        self.known_valid_masks = KnownValidMasks::default();
        self.builder.ins().jump(frame.blocks[&0], &[]);
        let mut skip_until = 0usize;
        for (op_index, operation) in ops.iter().enumerate() {
            if op_index < skip_until {
                continue;
            }
            let op_block = frame.blocks[&operation.pc];
            if !backward_targets.contains(&operation.pc) && !opaque.contains(&operation.pc) {
                self.builder.seal_block(op_block);
            }
            self.builder.switch_to_block(op_block);
            if backward_targets.contains(&operation.pc) {
                frame.header_roots_emitted.borrow_mut().insert(
                    operation.pc,
                    (self.object_roots_emitted, self.owned_roots_emitted),
                );
            }
            if operation.pc == 0 {
                if has_vclosure_tail {
                    let zero_word = self.word(0);
                    let zero_i8 = self.builder.ins().iconst(types::I8, 0);
                    if let Some(loop_var) = frame.loop_iterations {
                        self.builder.def_var(loop_var, zero_word);
                    }
                    if let Some(checked_var) = frame.this_checked {
                        self.builder.def_var(checked_var, zero_word);
                    }
                    for &var in &self.facts[facts_base..] {
                        self.builder.def_var(var, zero_word);
                    }
                    for &reg in &frame.registers {
                        reg.reset(self.builder, undefined);
                    }
                    for &op_slot in &frame.operands {
                        op_slot.set(self.builder, undefined);
                    }
                    frame.accumulator.set(self.builder, undefined);
                    for &vc_id in &own_defined_vclosures {
                        let def = self.vclosure_defs[&vc_id];
                        self.builder.def_var(def.defined_var, zero_i8);
                        self.builder.def_var(def.stored_var, zero_i8);
                    }
                    if let Some(ref lazy) = frame.lazy_vm_env {
                        let this_val = frame.input(self.builder, 0).expect("vclosure this");
                        self.builder.def_var(lazy.init_mask, zero_word);
                        let values_ptr = self.builder.ins().stack_addr(WORD, lazy.values_slot, 0);
                        for idx in 0..lazy.own_count {
                            undefined.store(self.builder, values_ptr, idx);
                        }
                        let args_ptr = self.builder.ins().stack_addr(WORD, lazy.args_slot, 0);
                        this_val.store(self.builder, args_ptr, 0);
                        if !function.code().strict() {
                            let this_bits = this_val.bits;
                            let tag = self.tag(this_bits);
                            let ok = self.tag_range(
                                tag,
                                JsValue::JIT_NULLISH_TAG,
                                JsValue::JIT_FIRST_POINTER_TAG,
                            );
                            self.require_nonzero(ok, frame.misses[&0]);
                        }
                    }
                }
                if let Some(RootBases::Dynamic(obj_var, own_var)) = frame.root_bases {
                    let obj = self.root_count::<true>();
                    let own = self.root_count::<false>();
                    self.builder.def_var(obj_var, obj);
                    self.builder.def_var(own_var, own);
                }
            }
            self.forget(frame.merge_resets.get(&operation.pc));
            let peeled_incoming = if backward_targets.contains(&operation.pc) {
                peeled_loop_state.remove(&operation.pc)
            } else {
                None
            };
            self.slot_cache = if opaque.contains(&operation.pc) {
                FxHashMap::default()
            } else if backward_targets.contains(&operation.pc) {
                let (mut incoming, peel_emitted_roots) = if let Some(ref peeled) = peeled_incoming {
                    (peeled.slot_cache.clone(), peeled.peel_emitted_roots)
                } else if let Some(&cond_pc) = for_loop_entries.get(&operation.pc) {
                    (
                        saved_caches.get(&cond_pc).cloned().unwrap_or_default(),
                        true,
                    )
                } else {
                    (saved_caches.remove(&operation.pc).unwrap_or_default(), true)
                };
                if !incoming.is_empty() {
                    if let Some((mutated, clobbers_shapes, loop_alloc)) =
                        loop_slot_effects.get(&operation.pc)
                    {
                        let peeled_arrays = peeled_incoming.as_ref().map(|p| &p.known_arrays);
                        let peeled_excluded =
                            peeled_incoming.as_ref().and_then(|p| p.excluded_mut_alias);
                        mutated.apply_to_with_arrays(
                            &mut incoming,
                            *loop_alloc,
                            peeled_arrays,
                            peeled_excluded,
                        );
                        let drop_owning =
                            frame.root_bases.is_some() && (*loop_alloc || peel_emitted_roots);
                        if drop_owning {
                            let keep_transient_shared = !*loop_alloc && !*clobbers_shapes;
                            incoming.retain(|_, entry| {
                                entry.non_owning
                                    || (keep_transient_shared
                                        && entry.kind == SlotCacheKind::TransientShared)
                            });
                            if !keep_transient_shared {
                                for entry in incoming.values_mut() {
                                    entry.source_facts = None;
                                }
                            }
                        } else if *clobbers_shapes {
                            for entry in incoming.values_mut() {
                                entry.source_facts = None;
                            }
                        } else if !*loop_alloc {
                            for entry in incoming.values_mut() {
                                if !entry.non_owning && entry.kind == SlotCacheKind::Rooted {
                                    entry.kind = SlotCacheKind::NoGcObject;
                                }
                            }
                        }
                    } else {
                        incoming.clear();
                    }
                }
                incoming
            } else {
                saved_caches.remove(&operation.pc).unwrap_or_default()
            };
            self.known_arrays = if opaque.contains(&operation.pc) {
                FxHashMap::default()
            } else if backward_targets.contains(&operation.pc) {
                if reducible_loops.contains(&operation.pc) {
                    let mut incoming = if let Some(ref peeled) = peeled_incoming {
                        peeled.known_arrays.clone()
                    } else if let Some(&cond_pc) = for_loop_entries.get(&operation.pc) {
                        saved_known_arrays
                            .get(&cond_pc)
                            .cloned()
                            .unwrap_or_default()
                    } else {
                        saved_known_arrays.remove(&operation.pc).unwrap_or_default()
                    };
                    match loop_slot_effects.get(&operation.pc) {
                        Some((mutated, false, _)) if mutated.has_index_or_length() => {
                            let excluded =
                                peeled_incoming.as_ref().and_then(|p| p.excluded_mut_alias);
                            Self::downgrade_hoisted_dense_map_for(&mut incoming, excluded);
                        }
                        Some((_, false, _)) => {}
                        _ => Self::downgrade_hoisted_dense_map(&mut incoming),
                    }
                    incoming
                } else {
                    FxHashMap::default()
                }
            } else {
                saved_known_arrays.remove(&operation.pc).unwrap_or_default()
            };
            self.known_field_aliases = if opaque.contains(&operation.pc) {
                FxHashMap::default()
            } else if backward_targets.contains(&operation.pc) {
                if reducible_loops.contains(&operation.pc) {
                    let mut incoming = if let Some(ref peeled) = peeled_incoming {
                        peeled.known_field_aliases.clone()
                    } else if let Some(&cond_pc) = for_loop_entries.get(&operation.pc) {
                        saved_field_aliases
                            .get(&cond_pc)
                            .cloned()
                            .unwrap_or_default()
                    } else {
                        saved_field_aliases.remove(&operation.pc).unwrap_or_default()
                    };
                    if let Some((mutated, false, _)) = loop_slot_effects.get(&operation.pc) {
                        incoming.retain(|(_, k), _| !mutated.mutates_key(k));
                    } else {
                        incoming.clear();
                    }
                    incoming
                } else {
                    FxHashMap::default()
                }
            } else {
                saved_field_aliases.remove(&operation.pc).unwrap_or_default()
            };
            self.value_knowledge = if opaque.contains(&operation.pc) {
                ValueKnowledge::default()
            } else if backward_targets.contains(&operation.pc) {
                if !reducible_loops.contains(&operation.pc) {
                    ValueKnowledge::default()
                } else if let Some(ref peeled) = peeled_incoming {
                    peeled.value_knowledge.clone()
                } else if let Some(&cond_pc) = for_loop_entries.get(&operation.pc) {
                    saved_value_knowledge
                        .get(&cond_pc)
                        .cloned()
                        .unwrap_or_default()
                } else {
                    saved_value_knowledge
                        .remove(&operation.pc)
                        .unwrap_or_default()
                }
            } else {
                saved_value_knowledge
                    .remove(&operation.pc)
                    .unwrap_or_default()
            };
            self.known_valid_masks = if opaque.contains(&operation.pc) {
                KnownValidMasks::default()
            } else if backward_targets.contains(&operation.pc) {
                let incoming = if let Some(ref peeled) = peeled_incoming {
                    peeled.known_valid_masks
                } else if let Some(&cond_pc) = for_loop_entries.get(&operation.pc) {
                    saved_masks.get(&cond_pc).copied().unwrap_or_default()
                } else {
                    saved_masks.remove(&operation.pc).unwrap_or_default()
                };
                let clobbered = loop_clobbered_masks
                    .get(&operation.pc)
                    .copied()
                    .unwrap_or(KnownValidMasks::ALL);
                incoming.subtract(clobbered)
            } else {
                saved_masks.remove(&operation.pc).unwrap_or_default()
            };
            if backward_targets.contains(&operation.pc) {
                self.known_valid_masks.inherited |= stable_methods;
                self.known_valid_masks.const_global |= stable_const_globals;
                if stable_realm_poison {
                    self.known_valid_masks.realm_poison_clear = true;
                }
            }
            let check_preemption =
                (callers.is_empty() && construct_miss.is_none() && operation.pc == 0)
                    || backward_targets.contains(&operation.pc);
            let loop_site = loop_sites.get(&operation.pc).copied();
            let is_init_step = |op: &Operation| {
                !selected.vclosure_binding_stores.contains_key(&op.pc)
                    && matches!(
                        op.step,
                        Step::PutLexical(..) | Step::DefInitVar(..) | Step::DefVar(_)
                    )
            };
            let is_pure_setup_step = |step: &Step| match *step {
                Step::Argument(dst, _) | Step::Primitive(Primitive::Constant(dst, _)) => {
                    matches!(frame.registers[usize::from(dst)], RegSlot::Boxed(..))
                }
                Step::Primitive(Primitive::Move(dst, src)) => {
                    matches!(frame.registers[usize::from(dst)], RegSlot::Boxed(..))
                        && matches!(frame.registers[usize::from(src)], RegSlot::Boxed(..))
                }
                _ => false,
            };
            let mut batch_end = op_index + 1;
            let mut init_count = usize::from(
                frame.lazy_vm_env.is_none()
                    && frame.can_return[op_index]
                    && is_init_step(operation),
            );
            if init_count == 1 {
                let mut scan = op_index + 1;
                while scan < ops.len() && init_count < 32 && scan - op_index < 64 {
                    let prev = &ops[scan - 1];
                    let curr = &ops[scan];
                    let is_init = is_init_step(curr);
                    if !frame.can_return[scan]
                        || (!is_init && !is_pure_setup_step(&curr.step))
                        || pred_count[scan] != 1
                        || prev.next != curr.pc
                        || backward_targets.contains(&curr.pc)
                        || loop_sites.contains_key(&curr.pc)
                        || frame.virtual_edges.contains_key(&(scan - 1, curr.pc))
                        || frame.merge_resets.contains_key(&curr.pc)
                    {
                        break;
                    }
                    scan += 1;
                    if is_init {
                        init_count += 1;
                        batch_end = scan;
                    }
                }
            }
            let leaf_object_literal_fusion = if init_count < 2
                && frame.can_return[op_index]
                && operation.target.is_none()
                && matches!(operation.step, Step::EmptyObject(_))
            {
                Self::find_leaf_object_literal_fusion(
                    &frame,
                    op_index,
                    &pred_count,
                    &backward_targets,
                    &opaque,
                    &loop_sites,
                )
            } else {
                None
            };
            let deferred_object_literal_fusion = if init_count < 2
                && leaf_object_literal_fusion.is_none()
                && frame.can_return[op_index]
                && operation.target.is_none()
                && matches!(operation.step, Step::EmptyObject(_))
            {
                self.find_deferred_object_literal_fusion(
                    &frame,
                    op_index,
                    &pred_count,
                    &backward_targets,
                    &opaque,
                    &loop_sites,
                )
            } else {
                None
            };
            let literal_slot_fusion = if init_count < 2
                && leaf_object_literal_fusion.is_none()
                && deferred_object_literal_fusion.is_none()
                && frame.can_return[op_index]
                && operation.target.is_none()
                && op_index + 1 < ops.len()
            {
                let next_op = &ops[op_index + 1];
                if frame.can_return[op_index + 1]
                    && operation.next == next_op.pc
                    && next_op.target.is_none()
                    && pred_count[op_index + 1] == 1
                    && !backward_targets.contains(&next_op.pc)
                    && !opaque.contains(&next_op.pc)
                    && !loop_sites.contains_key(&next_op.pc)
                    && !frame.virtual_edges.contains_key(&(op_index, next_op.pc))
                    && !frame.merge_resets.contains_key(&next_op.pc)
                    && frame.blocks.contains_key(&next_op.next)
                    && let Step::DefineOwnProperty(target, src, _) = next_op.step
                    && let Some(&slot_index) = frame.function.plan.literal_slots.get(&next_op.pc)
                {
                    let dead_after = (frame.function.plan.live_registers(next_op.next)
                        & (1_u64 << u32::from(src)))
                        == 0;
                    let matches_producer = match operation.step {
                        Step::NewI32Array(dst, _, (tmp, _)) => {
                            dead_after
                                && u32::from(dst) == u32::from(src)
                                && u32::from(target) != u32::from(dst)
                                && u32::from(tmp) != u32::from(target)
                        }
                        Step::Concat3(dst, _, _, third) => {
                            let c_ok = match third {
                                ConcatThird::Register(_) => true,
                                ConcatThird::Literal(c, _) => u32::from(c) != u32::from(target),
                            };
                            dead_after
                                && c_ok
                                && u32::from(dst) == u32::from(src)
                                && u32::from(target) != u32::from(dst)
                        }
                        _ => false,
                    };
                    matches_producer.then_some((target, slot_index))
                } else {
                    None
                }
            } else {
                None
            };
            let direct_method_fusion = if init_count < 2
                && leaf_object_literal_fusion.is_none()
                && deferred_object_literal_fusion.is_none()
                && literal_slot_fusion.is_none()
                && frame.can_return[op_index]
                && operation.target.is_none()
                && let Step::Load(dst, src, index) = operation.step
                && let Some(method) = frame.methods.get(&operation.pc)
                && self.can_direct_dispatch_method(
                    &frame,
                    op_index,
                    operation,
                    dst,
                    src,
                    index,
                    method,
                    stable_methods,
                ) {
                Self::find_direct_method_call_fusion(
                    &frame,
                    op_index,
                    dst,
                    src,
                    &pred_count,
                    &backward_targets,
                    &opaque,
                    &loop_sites,
                )
            } else {
                None
            };
            let ternary_load_fusion = if init_count < 2
                && leaf_object_literal_fusion.is_none()
                && deferred_object_literal_fusion.is_none()
                && literal_slot_fusion.is_none()
                && direct_method_fusion.is_none()
                && !for_loop_peels.contains_key(&op_index)
            {
                Self::find_ternary_load_fusion(
                    &frame,
                    op_index,
                    &pred_count,
                    &backward_targets,
                    &opaque,
                    &loop_sites,
                )
            } else {
                None
            };
            let equal_branch_fusion = if init_count < 2
                && leaf_object_literal_fusion.is_none()
                && deferred_object_literal_fusion.is_none()
                && literal_slot_fusion.is_none()
                && direct_method_fusion.is_none()
                && ternary_load_fusion.is_none()
                && !for_loop_peels.contains_key(&op_index)
            {
                Self::find_equal_branch_fusion(
                    &frame,
                    op_index,
                    &pred_count,
                    &backward_targets,
                    &opaque,
                    &loop_sites,
                )
            } else {
                None
            };
            let indexed_arith_fusion = if init_count < 2
                && leaf_object_literal_fusion.is_none()
                && deferred_object_literal_fusion.is_none()
                && literal_slot_fusion.is_none()
                && direct_method_fusion.is_none()
                && ternary_load_fusion.is_none()
                && equal_branch_fusion.is_none()
                && !for_loop_peels.contains_key(&op_index)
            {
                self.find_indexed_arith_fusion(
                    &frame,
                    op_index,
                    &pred_count,
                    &backward_targets,
                    &opaque,
                    &loop_sites,
                )
            } else {
                None
            };
            let mut equal_branch_const_refinement: Option<(EqKey, bool)> = None;
            let mut equal_branch_non_null: Option<(Value, bool)> = None;
            let mut peel_body_known_arrays: Option<FxHashMap<u32, KnownArray>> = None;
            let mut peel_body_field_aliases: Option<FxHashMap<(u32, JsString), u32>> = None;
            let (end_index, end_op, jumped_target, fell_through) = if init_count >= 2 {
                skip_until = batch_end;
                let fell = self.emit_frame_binding_init_batch(
                    &frame,
                    op_index,
                    batch_end,
                    init_count,
                    callers,
                    check_preemption,
                    loop_site,
                );
                (batch_end - 1, &ops[batch_end - 1], None, fell)
            } else if let Some(fusion) = leaf_object_literal_fusion {
                let end_idx = fusion.end_index;
                skip_until = end_idx + 1;
                let fell = self.emit_leaf_object_literal_fusion(
                    &frame,
                    op_index,
                    &fusion,
                    callers,
                    check_preemption,
                    loop_site,
                );
                (end_idx, &ops[end_idx], None, fell)
            } else if let Some(fusion) = deferred_object_literal_fusion {
                let end_idx = fusion.def1_index;
                skip_until = end_idx + 1;
                let fell = self.emit_deferred_object_literal_fusion(
                    &frame,
                    op_index,
                    &fusion,
                    callers,
                    check_preemption,
                    loop_site,
                );
                (end_idx, &ops[end_idx], None, fell)
            } else if let Some((target, slot_index)) = literal_slot_fusion {
                skip_until = op_index + 2;
                let fell = self.emit_literal_slot_fusion(
                    &frame,
                    op_index,
                    target,
                    slot_index,
                    callers,
                    check_preemption,
                    loop_site,
                );
                (op_index + 1, &ops[op_index + 1], None, fell)
            } else if let Some(call_index) = direct_method_fusion {
                skip_until = call_index + 1;
                let fell = self.emit_direct_method_call_fusion(
                    &frame,
                    op_index,
                    call_index,
                    callers,
                    check_preemption,
                    loop_site,
                );
                (call_index, &ops[call_index], None, fell)
            } else if let Some(fusion) = ternary_load_fusion {
                skip_until = fusion.b_load_idx + 1;
                self.emit_ternary_load_fusion(
                    &frame,
                    op_index,
                    fusion,
                    callers,
                    check_preemption,
                    loop_site,
                );
                (fusion.b_load_idx, &ops[fusion.b_load_idx], None, true)
            } else if let Some(fusion::BoolBranchFusion {
                branch_idx,
                target_pc,
                jump_on_neq,
                target_const,
                fallthrough_const,
            }) = equal_branch_fusion
            {
                skip_until = branch_idx + 1;
                if Some(target_pc) != ops[branch_idx].target
                    && let Ok(final_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc)
                {
                    pred_count[final_idx] = pred_count[final_idx].saturating_add(1);
                }
                let (eq_key, null_bits) = self.emit_equal_branch_fusion(
                    &frame,
                    op_index,
                    branch_idx,
                    target_pc,
                    jump_on_neq,
                    target_const,
                    fallthrough_const,
                    callers,
                    check_preemption,
                    loop_site,
                );
                if let Some(key) = eq_key {
                    equal_branch_const_refinement = Some((key, jump_on_neq));
                }
                if let Some(non_null_info) = null_bits {
                    equal_branch_non_null = Some(non_null_info);
                }
                (branch_idx, &ops[branch_idx], Some(target_pc), true)
            } else if let Some(fusion) = indexed_arith_fusion {
                let end_idx = fusion.idx_op_index;
                skip_until = end_idx + 1;
                let fell = self.emit_indexed_arith_fusion(
                    &frame,
                    op_index,
                    &fusion,
                    callers,
                    check_preemption,
                    loop_site,
                );
                (end_idx, &ops[end_idx], None, fell)
            } else if let Some(peel) = for_loop_peels.get(&op_index).cloned() {
                let pre_peel_roots = (self.object_roots_emitted, self.owned_roots_emitted);
                let pre_peel_vk = self.value_knowledge.clone();
                let prev_recording_lengths = (peel.bounded_index.is_some()
                    || peel.excluded_index_mut.is_some())
                .then(|| self.recording_length_aliases.replace(FxHashSet::default()));
                let mut ok = true;
                for (k, peel_op) in ops
                    .iter()
                    .enumerate()
                    .take(peel.branch_idx)
                    .skip(peel.cond_idx)
                {
                    let peel_next = self.builder.create_block();
                    let (_, fell) = self.operation_with_next(
                        &frame,
                        k,
                        peel_op,
                        callers,
                        check_preemption && k == peel.cond_idx,
                        None,
                        Some(peel_next),
                    );
                    if !fell {
                        ok = false;
                        break;
                    }
                    self.builder.seal_block(peel_next);
                    self.builder.switch_to_block(peel_next);
                    if frame.construct_miss.is_none() {
                        self.flush_field_rep_dirty(frame.misses[&peel_op.next]);
                        self.flush_const_deps_dirty(frame.misses[&peel_op.next]);
                    }
                }
                let peel_length_aliases = prev_recording_lengths
                    .and_then(|prev| std::mem::replace(&mut self.recording_length_aliases, prev))
                    .unwrap_or_default();
                if ok {
                    let peel_body_entry = self.builder.create_block();
                    let peel_nullish_non_null = match ops[peel.branch_idx].step {
                        Step::Primitive(
                            Primitive::NullishBranch(src, true)
                            | Primitive::BooleanBranch(src, false),
                        ) => {
                            if let RegSlot::Boxed(slot) = frame.registers[usize::from(src)] {
                                Some(slot.get(self.builder).bits)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    let (jt, ft) = self.operation_with_next(
                        &frame,
                        peel.branch_idx,
                        &ops[peel.branch_idx],
                        callers,
                        false,
                        None,
                        Some(peel_body_entry),
                    );
                    let peel_emitted_roots =
                        (self.object_roots_emitted, self.owned_roots_emitted) != pre_peel_roots;
                    self.builder.seal_block(peel_body_entry);
                    self.builder.switch_to_block(peel_body_entry);
                    if let Some(bits) = peel_nullish_non_null {
                        self.value_knowledge.non_null.insert(bits);
                    }
                    let mut body_known_arrays = self.known_arrays.clone();
                    let mut body_field_aliases = self.known_field_aliases.clone();
                    let mut peel_excluded_mut_alias: Option<u32> = None;
                    if let Some(kind) = peel.hoist_indexed_kind
                        && !body_known_arrays.is_empty()
                    {
                        let live_body = frame.function.plan.live_registers(peel.body_pc);
                        let body_miss = frame
                            .construct_miss
                            .unwrap_or_else(|| frame.misses[&peel.body_pc]);
                        let can_speculate_body = self.allow_speculate_ic
                            && !self
                                .ic_fallback_sites
                                .contains(&(frame.function.code().debug_id, peel.body_pc));
                        let find_bits_for_alias = |this: &mut Self, alias: u32, cls_hint: u32| {
                            if alias == 0 {
                                return None;
                            }
                            if let Some(bits) = this
                                .slot_cache
                                .values()
                                .find(|e| e.dst_alias == alias)
                                .map(|e| e.value.bits)
                            {
                                return Some(bits);
                            }
                            for r in 0..frame.registers.len().min(64) {
                                if (live_body & (1_u64 << r)) == 0 {
                                    continue;
                                }
                                let reg_op = crate::vm::opcode::RegisterOperand::from(r as u32);
                                let cls = frame.classes.register(peel.branch_idx, reg_op);
                                if this.alias_for_class(&frame, cls) == alias {
                                    return Some(frame.registers[r].get_pair(this.builder).bits);
                                }
                            }
                            if cls_hint != 0
                                && let Some(ClassOrigin::Input(idx)) =
                                    frame.classes.origin(cls_hint)
                                && let Some(pair) = frame.input(this.builder, idx)
                            {
                                return Some(pair.bits);
                            }
                            None
                        };
                        let raw_candidates: Vec<(u32, KnownArray)> = body_known_arrays
                            .iter()
                            .filter(|&(alias, ka)| {
                                matches!(ka, KnownArray::Static | KnownArray::Guarded(_))
                                    && (peel.excluded_index_mut.is_none()
                                        || peel_length_aliases.contains(alias))
                            })
                            .map(|(&alias, &ka)| (alias, ka))
                            .collect();
                        let excluded_mut: Option<(u32, Value)> =
                            if let Some(ref target) = peel.excluded_index_mut {
                                if !can_speculate_body || raw_candidates.is_empty() {
                                    None
                                } else {
                                    match target {
                                        LoopIndexTarget::Direct(mut_cls) => {
                                            let mut_alias = self.alias_for_class(&frame, *mut_cls);
                                            find_bits_for_alias(self, mut_alias, *mut_cls)
                                                .map(|bits| (mut_alias, bits))
                                        }
                                        LoopIndexTarget::Field(field) => {
                                            let LoopIndexField {
                                                container_class,
                                                prop,
                                                snapshot,
                                            } = &**field;
                                            let container_alias =
                                                self.alias_for_class(&frame, *container_class);
                                            if let Some(entry) = self
                                                .slot_cache
                                                .get_mut(&(container_alias, prop.clone()))
                                            {
                                                let mut_bits = entry.value.bits;
                                                let mut_alias = if entry.dst_alias != 0 {
                                                    entry.dst_alias
                                                } else {
                                                    let a = self.fresh_alias();
                                                    if let Some(e) = self
                                                        .slot_cache
                                                        .get_mut(&(container_alias, prop.clone()))
                                                    {
                                                        e.dst_alias = a;
                                                    }
                                                    a
                                                };
                                                body_field_aliases.insert(
                                                    (container_alias, prop.clone()),
                                                    mut_alias,
                                                );
                                                Some((mut_alias, mut_bits))
                                            } else if let Some(snap) = snapshot
                                                && snap.is_ordinary_named_reads()
                                                && let Some(exact_shape) = snap.exact_shape()
                                                && let Some(container_bits) = find_bits_for_alias(
                                                    self,
                                                    container_alias,
                                                    *container_class,
                                                )
                                            {
                                                const SHAPE_OFFSET: i32 =
                                                    (JsObject::JIT_PROPERTIES_OFFSET
                                                        + offset_of!(PropertyMap, shape)
                                                        + Shape::JIT_SHARED_POINTER_OFFSET)
                                                        as i32;
                                                const STORAGE_OFFSET: i32 =
                                                    (JsObject::JIT_PROPERTIES_OFFSET
                                                        + offset_of!(PropertyMap, storage))
                                                        as i32;
                                                let guard_miss = self.builder.create_block();
                                                self.builder.set_cold_block(guard_miss);
                                                let obj_ptr = unbox_object(
                                                    self.builder,
                                                    guard_miss,
                                                    container_bits,
                                                    false,
                                                    self.cold,
                                                );
                                                let raw_shape = self.builder.ins().load(
                                                    WORD,
                                                    MemFlags::trusted(),
                                                    obj_ptr,
                                                    SHAPE_OFFSET,
                                                );
                                                let wrong_shape = self.builder.ins().icmp_imm(
                                                    IntCC::NotEqual,
                                                    raw_shape,
                                                    exact_shape as i64,
                                                );
                                                self.check(wrong_shape, guard_miss);
                                                let slot_off = (snap.index as usize) * 8;
                                                let mut_bits = if snap.is_inline_storage() {
                                                    self.builder.ins().load(
                                                        WORD,
                                                        MemFlags::trusted(),
                                                        obj_ptr,
                                                        (JsObject::JIT_PAYLOAD_OFFSET + slot_off)
                                                            as i32,
                                                    )
                                                } else {
                                                    let data = self.builder.ins().load(
                                                        WORD,
                                                        MemFlags::trusted(),
                                                        obj_ptr,
                                                        STORAGE_OFFSET
                                                            + ObjectStorage::DATA_OFFSET as i32,
                                                    );
                                                    self.builder.ins().load(
                                                        WORD,
                                                        MemFlags::trusted(),
                                                        data,
                                                        slot_off as i32,
                                                    )
                                                };
                                                let after_guard = self.builder.create_block();
                                                self.builder.ins().jump(after_guard, &[]);

                                                self.builder.switch_to_block(guard_miss);
                                                self.emit_single_site_deopt(
                                                    frame.function,
                                                    peel.body_pc,
                                                    body_miss,
                                                );

                                                self.builder.switch_to_block(after_guard);
                                                self.dependencies.own_snapshots.push(snap.clone());
                                                let mut_alias = body_field_aliases
                                                    .get(&(container_alias, prop.clone()))
                                                    .copied()
                                                    .unwrap_or_else(|| self.fresh_alias());
                                                body_field_aliases.insert(
                                                    (container_alias, prop.clone()),
                                                    mut_alias,
                                                );
                                                Some((mut_alias, mut_bits))
                                            } else {
                                                None
                                            }
                                        }
                                    }
                                }
                            } else {
                                None
                            };
                        let hoist_allowed =
                            peel.excluded_index_mut.is_none() || excluded_mut.is_some();
                        if hoist_allowed && !raw_candidates.is_empty() {
                            peel_excluded_mut_alias = excluded_mut.map(|(a, _)| a);
                            for ((owner_alias, prop), entry) in &self.slot_cache {
                                if entry.dst_alias != 0 && !entry.non_owning {
                                    body_field_aliases
                                        .insert((*owner_alias, prop.clone()), entry.dst_alias);
                                }
                            }
                            let bce_target = if peel_length_aliases.len() == 1
                                && let Some((r_i, r_bound)) = peel.bounded_index
                                && can_speculate_body
                            {
                                let idx_alias = self.alias_for_class(
                                    &frame,
                                    frame.classes.register(peel.branch_idx, r_i),
                                );
                                if idx_alias != 0 {
                                    let arr_alias =
                                        *peel_length_aliases.iter().next().expect("len 1");
                                    Some((arr_alias, idx_alias, r_i, r_bound))
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            for (alias, ka) in raw_candidates {
                                if peel_excluded_mut_alias == Some(alias) {
                                    continue;
                                }
                                let bits = find_bits_for_alias(self, alias, 0);
                                if let Some(bits) = bits {
                                    if let Some((_, mut_bits)) = excluded_mut {
                                        let alias_miss = self.builder.create_block();
                                        self.builder.set_cold_block(alias_miss);
                                        let same =
                                            self.builder.ins().icmp(IntCC::Equal, bits, mut_bits);
                                        self.check(same, alias_miss);
                                        let after_alias = self.builder.create_block();
                                        self.builder.ins().jump(after_alias, &[]);

                                        self.builder.switch_to_block(alias_miss);
                                        self.emit_single_site_deopt(
                                            frame.function,
                                            peel.body_pc,
                                            body_miss,
                                        );

                                        self.builder.switch_to_block(after_alias);
                                    }
                                    let mut hoisted = self.hoist_dense_array(bits, ka, kind);
                                    if let KnownArray::HoistedDense {
                                        ref mut excluded_mut_alias,
                                        ..
                                    } = hoisted
                                    {
                                        *excluded_mut_alias = peel_excluded_mut_alias;
                                    }
                                    if let Some((bce_arr, idx_alias, r_i, r_bound)) = bce_target
                                        && bce_arr == alias
                                        && let KnownArray::HoistedDense {
                                            len,
                                            ref mut bce_index_alias,
                                            ..
                                        } = hoisted
                                    {
                                        let bce_miss = self.builder.create_block();
                                        self.builder.set_cold_block(bce_miss);
                                        let init_i = self.read_i32(
                                            frame.registers[usize::from(r_i)],
                                            frame.reg_type(peel.branch_idx, r_i),
                                            body_miss,
                                        );
                                        let bound_i = self.read_i32(
                                            frame.registers[usize::from(r_bound)],
                                            frame.reg_type(peel.branch_idx, r_bound),
                                            body_miss,
                                        );
                                        let neg = self.builder.ins().icmp_imm(
                                            IntCC::SignedLessThan,
                                            init_i,
                                            0,
                                        );
                                        let bound64 = self.builder.ins().sextend(WORD, bound_i);
                                        let oob = self.builder.ins().icmp(
                                            IntCC::UnsignedGreaterThan,
                                            bound64,
                                            len,
                                        );
                                        let fail = self.builder.ins().bor(neg, oob);
                                        self.check(fail, bce_miss);
                                        let after_bce = self.builder.create_block();
                                        self.builder.ins().jump(after_bce, &[]);

                                        self.builder.switch_to_block(bce_miss);
                                        self.emit_single_site_deopt(
                                            frame.function,
                                            peel.body_pc,
                                            body_miss,
                                        );

                                        self.builder.switch_to_block(after_bce);
                                        *bce_index_alias = Some(idx_alias);
                                    }
                                    body_known_arrays.insert(alias, hoisted);
                                }
                            }
                        }
                    }
                    let mut peel_vk = pre_peel_vk;
                    peel_vk.int32.clone_from(&self.value_knowledge.int32);
                    peeled_loop_state.insert(
                        peel.header_pc,
                        PeeledLoopState {
                            slot_cache: self.slot_cache.clone(),
                            known_arrays: body_known_arrays.clone(),
                            known_field_aliases: body_field_aliases.clone(),
                            excluded_mut_alias: peel_excluded_mut_alias,
                            known_valid_masks: self.known_valid_masks,
                            value_knowledge: peel_vk,
                            peel_emitted_roots,
                        },
                    );
                    peel_body_known_arrays = Some(body_known_arrays);
                    peel_body_field_aliases = Some(body_field_aliases);
                    self.builder.ins().jump(frame.blocks[&peel.body_pc], &[]);
                    let _ = peel.exit_pc;
                    (
                        peel.branch_idx,
                        &ops[peel.branch_idx],
                        jt.then_some(ops[peel.branch_idx].target).flatten(),
                        ft,
                    )
                } else {
                    (op_index, operation, None, false)
                }
            } else {
                match operation.step {
                    Step::Primitive(Primitive::NullishBranch(src, true)) => {
                        if let RegSlot::Boxed(slot) = frame.registers[usize::from(src)] {
                            equal_branch_non_null = Some((slot.get(self.builder).bits, false));
                        }
                    }
                    Step::Primitive(Primitive::BooleanBranch(src, sense)) => {
                        if let RegSlot::Boxed(slot) = frame.registers[usize::from(src)] {
                            equal_branch_non_null = Some((slot.get(self.builder).bits, sense));
                        }
                    }
                    _ => {}
                }
                let (jt, ft) = self.operation(
                    &frame,
                    op_index,
                    operation,
                    callers,
                    check_preemption,
                    loop_site,
                );
                (
                    op_index,
                    operation,
                    jt.then_some(operation.target).flatten(),
                    ft,
                )
            };
            let mut push_masks = |succ_pc: u32, masks: KnownValidMasks| {
                if succ_pc > end_op.pc && !opaque.contains(&succ_pc) {
                    let edge_masks = if frame.virtual_edges.contains_key(&(end_index, succ_pc)) {
                        KnownValidMasks::default()
                    } else {
                        masks
                    };
                    saved_masks
                        .entry(succ_pc)
                        .and_modify(|existing| *existing = existing.intersect(edge_masks))
                        .or_insert(edge_masks);
                }
            };
            if let Some(target_pc) = jumped_target {
                push_masks(target_pc, self.known_valid_masks);
            }
            if fell_through {
                push_masks(end_op.next, self.known_valid_masks);
            }
            let target_pc =
                jumped_target.filter(|&succ_pc| succ_pc > end_op.pc && !opaque.contains(&succ_pc));
            let next_pc = fell_through
                .then_some(end_op.next)
                .filter(|&succ_pc| succ_pc > end_op.pc && !opaque.contains(&succ_pc));
            let mut target_non_owning_class = 0u32;
            let mut next_non_owning_class = 0u32;
            if !self.slot_cache.is_empty() && (target_pc.is_some() || next_pc.is_some()) {
                match end_op.step {
                    Step::Primitive(Primitive::NullishBranch(src, include_null)) => {
                        let class = frame.classes.register(end_index, src);
                        if include_null {
                            target_non_owning_class = class;
                        } else {
                            next_non_owning_class = class;
                        }
                    }
                    Step::Primitive(Primitive::IntegerBranch(lhs, rhs, IntCC::NotEqual)) => {
                        let lhs_ty = frame.reg_type(end_index, lhs);
                        let rhs_ty = frame.reg_type(end_index, rhs);
                        if lhs_ty.is_non_owning() {
                            next_non_owning_class = frame.classes.register(end_index, rhs);
                        } else if rhs_ty.is_non_owning() {
                            next_non_owning_class = frame.classes.register(end_index, lhs);
                        }
                    }
                    Step::CaseBranch(value, condition) => {
                        let value_ty = frame.reg_type(end_index, value);
                        let cond_ty = frame.reg_type(end_index, condition);
                        if value_ty.is_non_owning() {
                            target_non_owning_class = frame.classes.register(end_index, condition);
                        } else if cond_ty.is_non_owning() {
                            target_non_owning_class = frame.classes.register(end_index, value);
                        }
                    }
                    _ => {}
                }
            }
            let push_cache =
                |saved_caches: &mut FxHashMap<u32, FxHashMap<(u32, JsString), CachedSlot>>,
                 succ_pc: u32,
                 owned: Option<FxHashMap<(u32, JsString), CachedSlot>>,
                 cache_ref: Option<&FxHashMap<(u32, JsString), CachedSlot>>,
                 mark_non_owning: u32| {
                    let clear = frame.virtual_edges.contains_key(&(end_index, succ_pc));
                    let mut refined;
                    let (owned, cache_ref) = if !clear && mark_non_owning != 0 {
                        if let Some(mut map) = owned {
                            Self::mark_cache_non_owning(&mut map, &frame, mark_non_owning);
                            (Some(map), None)
                        } else if let Some(map) = cache_ref {
                            refined = map.clone();
                            Self::mark_cache_non_owning(&mut refined, &frame, mark_non_owning);
                            (Some(refined), None)
                        } else {
                            (None, None)
                        }
                    } else {
                        (owned, cache_ref)
                    };
                    match saved_caches.entry(succ_pc) {
                        std::collections::hash_map::Entry::Vacant(slot) => {
                            slot.insert(if clear {
                                FxHashMap::default()
                            } else if let Some(owned) = owned {
                                owned
                            } else {
                                cache_ref.cloned().unwrap_or_default()
                            });
                        }
                        std::collections::hash_map::Entry::Occupied(mut slot) => {
                            let cache = owned.as_ref().or(cache_ref);
                            if clear || cache.is_none_or(FxHashMap::is_empty) {
                                slot.get_mut().clear();
                            } else if let Some(cache) = cache {
                                Self::intersect_slot_caches(slot.get_mut(), cache);
                            }
                        }
                    }
                };
            let push_known_arrays =
                |saved_arrays: &mut FxHashMap<u32, FxHashMap<u32, KnownArray>>,
                 succ_pc: u32,
                 owned: Option<FxHashMap<u32, KnownArray>>,
                 arrays_ref: Option<&FxHashMap<u32, KnownArray>>| {
                    let clear = frame.virtual_edges.contains_key(&(end_index, succ_pc));
                    match saved_arrays.entry(succ_pc) {
                        std::collections::hash_map::Entry::Vacant(slot) => {
                            slot.insert(if clear {
                                FxHashMap::default()
                            } else if let Some(owned) = owned {
                                owned
                            } else {
                                arrays_ref.cloned().unwrap_or_default()
                            });
                        }
                        std::collections::hash_map::Entry::Occupied(mut slot) => {
                            let arrays = owned.as_ref().or(arrays_ref);
                            if clear || arrays.is_none_or(FxHashMap::is_empty) {
                                slot.get_mut().clear();
                            } else if let Some(arrays) = arrays {
                                Self::intersect_known_arrays(slot.get_mut(), arrays);
                            }
                        }
                    }
                };
            let push_field_aliases =
                |saved_aliases: &mut FxHashMap<u32, FxHashMap<(u32, JsString), u32>>,
                 succ_pc: u32,
                 owned: Option<FxHashMap<(u32, JsString), u32>>,
                 aliases_ref: Option<&FxHashMap<(u32, JsString), u32>>| {
                    let clear = frame.virtual_edges.contains_key(&(end_index, succ_pc));
                    match saved_aliases.entry(succ_pc) {
                        std::collections::hash_map::Entry::Vacant(slot) => {
                            slot.insert(if clear {
                                FxHashMap::default()
                            } else if let Some(owned) = owned {
                                owned
                            } else {
                                aliases_ref.cloned().unwrap_or_default()
                            });
                        }
                        std::collections::hash_map::Entry::Occupied(mut slot) => {
                            let aliases = owned.as_ref().or(aliases_ref);
                            if clear || aliases.is_none_or(FxHashMap::is_empty) {
                                slot.get_mut().clear();
                            } else if let Some(aliases) = aliases {
                                Self::intersect_field_aliases(slot.get_mut(), aliases);
                            }
                        }
                    }
                };
            let push_value_knowledge =
                |saved_vk: &mut FxHashMap<u32, ValueKnowledge>,
                 succ_pc: u32,
                 owned: Option<ValueKnowledge>,
                 vk_ref: Option<&ValueKnowledge>,
                 refine: Option<(EqKey, bool)>,
                 non_null_bits: Option<Value>| {
                    let clear = frame.virtual_edges.contains_key(&(end_index, succ_pc));
                    let refined_buf;
                    let (owned, vk_ref) = if !clear && (refine.is_some() || non_null_bits.is_some())
                    {
                        let mut vk = owned.or_else(|| vk_ref.cloned()).unwrap_or_default();
                        if let Some((key, truth)) = refine {
                            vk.eq.insert(key, KnownBool::constant(truth));
                        }
                        if let Some(bits) = non_null_bits {
                            vk.non_null.insert(bits);
                        }
                        refined_buf = vk;
                        (None, Some(&refined_buf))
                    } else {
                        (owned, vk_ref)
                    };
                    match saved_vk.entry(succ_pc) {
                        std::collections::hash_map::Entry::Vacant(slot) => {
                            slot.insert(if clear {
                                ValueKnowledge::default()
                            } else if let Some(owned) = owned {
                                owned
                            } else {
                                vk_ref.cloned().unwrap_or_default()
                            });
                        }
                        std::collections::hash_map::Entry::Occupied(mut slot) => {
                            let vk = owned.as_ref().or(vk_ref);
                            if clear || vk.is_none_or(ValueKnowledge::is_empty) {
                                slot.get_mut().clear();
                            } else if let Some(vk) = vk {
                                slot.get_mut().intersect(vk);
                            }
                        }
                    }
                };
            let target_vk_refine =
                equal_branch_const_refinement.map(|(key, jump_on_neq)| (key, !jump_on_neq));
            let next_vk_refine = equal_branch_const_refinement;
            let target_non_null =
                equal_branch_non_null.and_then(|(bits, jump_on_neq)| jump_on_neq.then_some(bits));
            let next_non_null = equal_branch_non_null
                .and_then(|(bits, jump_on_neq)| (!jump_on_neq).then_some(bits));
            match (target_pc, next_pc) {
                (Some(t_pc), Some(n_pc)) => {
                    push_cache(
                        &mut saved_caches,
                        t_pc,
                        None,
                        Some(&self.slot_cache),
                        target_non_owning_class,
                    );
                    let owned = std::mem::take(&mut self.slot_cache);
                    push_cache(
                        &mut saved_caches,
                        n_pc,
                        Some(owned),
                        None,
                        next_non_owning_class,
                    );
                    push_known_arrays(
                        &mut saved_known_arrays,
                        t_pc,
                        None,
                        Some(&self.known_arrays),
                    );
                    let owned_arrays = peel_body_known_arrays
                        .take()
                        .unwrap_or_else(|| std::mem::take(&mut self.known_arrays));
                    self.known_arrays.clear();
                    push_known_arrays(&mut saved_known_arrays, n_pc, Some(owned_arrays), None);
                    push_field_aliases(
                        &mut saved_field_aliases,
                        t_pc,
                        None,
                        Some(&self.known_field_aliases),
                    );
                    let owned_aliases = peel_body_field_aliases
                        .take()
                        .unwrap_or_else(|| std::mem::take(&mut self.known_field_aliases));
                    self.known_field_aliases.clear();
                    push_field_aliases(&mut saved_field_aliases, n_pc, Some(owned_aliases), None);
                    push_value_knowledge(
                        &mut saved_value_knowledge,
                        t_pc,
                        None,
                        Some(&self.value_knowledge),
                        target_vk_refine,
                        target_non_null,
                    );
                    let owned_vk = std::mem::take(&mut self.value_knowledge);
                    push_value_knowledge(
                        &mut saved_value_knowledge,
                        n_pc,
                        Some(owned_vk),
                        None,
                        next_vk_refine,
                        next_non_null,
                    );
                }
                (Some(t_pc), None) => {
                    let owned = std::mem::take(&mut self.slot_cache);
                    push_cache(
                        &mut saved_caches,
                        t_pc,
                        Some(owned),
                        None,
                        target_non_owning_class,
                    );
                    let owned_arrays = std::mem::take(&mut self.known_arrays);
                    push_known_arrays(&mut saved_known_arrays, t_pc, Some(owned_arrays), None);
                    let owned_aliases = std::mem::take(&mut self.known_field_aliases);
                    push_field_aliases(&mut saved_field_aliases, t_pc, Some(owned_aliases), None);
                    let owned_vk = std::mem::take(&mut self.value_knowledge);
                    push_value_knowledge(
                        &mut saved_value_knowledge,
                        t_pc,
                        Some(owned_vk),
                        None,
                        target_vk_refine,
                        target_non_null,
                    );
                }
                (None, Some(n_pc)) => {
                    let owned = std::mem::take(&mut self.slot_cache);
                    push_cache(
                        &mut saved_caches,
                        n_pc,
                        Some(owned),
                        None,
                        next_non_owning_class,
                    );
                    let owned_arrays = std::mem::take(&mut self.known_arrays);
                    push_known_arrays(&mut saved_known_arrays, n_pc, Some(owned_arrays), None);
                    let owned_aliases = std::mem::take(&mut self.known_field_aliases);
                    push_field_aliases(&mut saved_field_aliases, n_pc, Some(owned_aliases), None);
                    let owned_vk = std::mem::take(&mut self.value_knowledge);
                    push_value_knowledge(
                        &mut saved_value_knowledge,
                        n_pc,
                        Some(owned_vk),
                        None,
                        next_vk_refine,
                        next_non_null,
                    );
                }
                (None, None) => {
                    self.slot_cache.clear();
                    self.known_arrays.clear();
                    self.known_field_aliases.clear();
                    self.value_knowledge.clear();
                }
            }
        }
        self.slot_cache.clear();
        self.known_arrays.clear();
        self.known_field_aliases.clear();
        self.known_valid_masks = KnownValidMasks::default();
        self.value_knowledge = outer_value_knowledge;
        if construct_miss.is_none() {
            for (op_index, operation) in ops.iter().enumerate() {
                self.emit_miss(&frame, op_index, operation, callers);
            }
        }
        if let Some((vc_id, true)) = vclosure {
            self.vclosure_targets.remove(&vc_id);
        }
        if frame.vclosure_frame_pushed {
            self.vclosure_frames.pop();
        }
        self.caller_has_unrooted_objects = prev_caller_has_unrooted_objects;
        for vc_id in own_defined_vclosures {
            self.vclosure_defs.remove(&vc_id);
        }
        self.captured_slots.truncate(captured_slots_base);
        self.captured_batch_vars.truncate(captured_batch_base);
        self.facts.truncate(facts_base);
        self.last_return_slot_cache =
            std::mem::replace(&mut self.return_slot_cache, outer_return_cache).into_value();
        self.last_return_known_arrays =
            std::mem::replace(&mut self.return_known_arrays, outer_return_known_arrays)
                .into_value();
        self.last_return_known_masks =
            std::mem::replace(&mut self.return_known_masks, outer_return_known_masks).into_value();
        self.last_return_value_knowledge = std::mem::replace(
            &mut self.return_value_knowledge,
            outer_return_value_knowledge,
        )
        .into_value();
    }
}
