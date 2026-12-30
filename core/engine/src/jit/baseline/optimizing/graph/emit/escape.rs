//! Finds which allocations never escape a frame.

use super::*;

/// Maximum number of reusable literal root slots a frame can reserve.
pub(super) fn max_reusable_literal_slots(plan: &super::super::Plan) -> usize {
    // Bound analysis and the extra live roots in a frame.
    const MAX_REUSABLE_LITERALS: usize = 8;
    if cfg!(feature = "trace")
        || plan.needs_vm_frame
        || plan.lazy_vm_env
        || plan.literals.len() > MAX_REUSABLE_LITERALS
    {
        0
    } else {
        plan.literals.len()
    }
}

impl Emitter<'_, '_> {
    /// Find literal sites where a new instance can overwrite the last one.
    /// Walk *backwards* from the next allocation. A register is unsafe if its
    /// value can be observed on a path back to this site, including through
    /// copies. Paths leaving the loop may use or return the final instance.
    pub(super) fn reusable_literals(
        &mut self,
        plan: &super::super::Plan,
        undefined: Pair,
    ) -> FxHashMap<u32, Slot> {
        let mut slots = FxHashMap::default();
        let ops = &plan.operations;
        if max_reusable_literal_slots(plan) == 0 {
            return slots;
        }
        let mut preds = vec![Vec::new(); ops.len()];
        for (idx, op) in ops.iter().enumerate() {
            for pc in op
                .target
                .into_iter()
                .chain(op.step.falls_through().then_some(op.next))
            {
                if let Ok(next) = ops.binary_search_by_key(&pc, |op| op.pc) {
                    preds[next].push(idx);
                }
            }
        }
        for (start, op) in ops.iter().enumerate() {
            let Step::EmptyObject(dst) = op.step else {
                continue;
            };
            let Some(keys) = plan.literals.get(&op.pc) else {
                continue;
            };
            // The plan already proves a straight-line, private initialization.
            let Some(end) = (start + 1..ops.len()).find(|&idx| {
                let Step::DefineOwnProperty(target, ..) = ops[idx].step else {
                    return false;
                };
                u32::from(target) == u32::from(dst)
                    && plan
                        .literal_slots
                        .get(&ops[idx].pc)
                        .is_some_and(|&slot| slot as usize + 1 == keys.len())
            }) else {
                continue;
            };
            let mut unsafe_regs = vec![None; ops.len()];
            let mut pending = vec![start];
            // Any previous alias still live at the next allocation may
            // outlast the overwrite, even if only read on a later exit.
            unsafe_regs[start] = Some(op.live);
            while let Some(idx) = pending.pop() {
                let after = unsafe_regs[idx].expect("visited");
                for &pred in &preds[idx] {
                    let prev = &ops[pred];
                    let before = if pred == end {
                        // Stop at the completed instance, before traversing
                        // its own property definitions.
                        after
                    } else {
                        let reads = match prev.step {
                            Step::Primitive(Primitive::Move(..)) if after & prev.writes == 0 => 0,
                            _ => prev.reads,
                        };
                        (after & !prev.writes) | reads
                    };
                    if unsafe_regs[pred].is_none_or(|mask| before & !mask != 0) {
                        unsafe_regs[pred] = Some(unsafe_regs[pred].unwrap_or(0) | before);
                        if pred != end {
                            pending.push(pred);
                        }
                    }
                }
            }
            if unsafe_regs[end].is_some_and(|mask| mask & (1u64 << u32::from(dst)) == 0) {
                slots.insert(op.pc, Slot::new(self.builder, undefined));
            }
        }
        slots
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn analyze_frame_virtuals(
        &mut self,
        function: &Function,
        selected: &Selected,
        classes: &ValueClasses,
        opaque: &FxHashSet<u32>,
        can_return: &[bool],
        input_virtuals: &[Option<VirtualObject>],
        input_virtual_arrays: &[Option<VirtualArray>],
        return_virtual: Option<&VirtualObject>,
        undefined: Pair,
    ) -> FrameVirtualPlan {
        let mut candidates: FxHashMap<u32, VirtualSpec> = FxHashMap::default();
        let mut local_metas: FxHashMap<
            u32,
            (u32, bool, VirtualConstructMeta, Option<DeferredChildSpec>),
        > = FxHashMap::default();
        let mut local_deferred_arrays: FxHashMap<u32, (u32, DeferredArraySpec)> =
            FxHashMap::default();
        let mut init_state_lists: FxHashMap<u32, Vec<Vec<PropertyKey>>> = FxHashMap::default();
        let mut extra_state_lists: FxHashMap<u32, Vec<Vec<PropertyKey>>> = FxHashMap::default();

        for (index, opt) in input_virtuals.iter().enumerate() {
            if let Some(vobj) = opt {
                candidates.insert(ValueClasses::input(index), vobj.spec());
            }
        }

        let allowed_return_class = return_virtual.and_then(|_| {
            function
                .plan
                .operations
                .iter()
                .enumerate()
                .find_map(|(idx, op)| {
                    matches!(op.step, Step::Return).then(|| classes.accumulator(idx))
                })
        });

        for (op_index, op) in function.plan.operations.iter().enumerate() {
            if !can_return[op_index] {
                continue;
            }
            match op.step {
                Step::Construct(_) => {
                    if let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                        && let Some(meta) = VirtualConstructMeta::prepare(site)
                    {
                        let deferred = detect_staged_deferred_child(site);
                        let deferred_key = deferred
                            .as_ref()
                            .map(|d| (d.key.clone(), d.child_meta.template.final_shape_addr));
                        let deferred_field_count = deferred
                            .as_ref()
                            .map_or(0, |d| d.child_meta.template.keys.len());
                        let class = classes.result(op_index, 0);
                        if deferred.is_none()
                            && let Some(da_spec) = detect_staged_deferred_array(site)
                        {
                            local_deferred_arrays.insert(class, (op.pc, da_spec));
                        }
                        let spec = VirtualSpec {
                            base_shape_addr: meta.base_shape_addr,
                            final_shape_addr: meta.template.final_shape_addr,
                            keys: Rc::clone(&meta.template.keys),
                            deferred_key,
                            deferred_field_count,
                            growing: false,
                        };
                        init_state_lists.insert(class, vec![meta.template.keys.to_vec()]);
                        candidates.insert(class, spec);
                        local_metas.insert(class, (op.pc, true, meta, deferred));
                    }
                }
                Step::Call(_) => {
                    if let Some(site) = selected.calls.get(&op.pc)
                        && !site.boundary
                        && site.fn_call.is_none()
                        && !site.targets.is_empty()
                        && site.targets.iter().all(|t| matches!(t, Call::Inline(..)))
                    {
                        let mut combined: Option<CalleeReturnVirtual> = None;
                        let mut all_ok = true;
                        for target in &site.targets {
                            let Call::Inline(callee, callee_selected) = target else {
                                all_ok = false;
                                break;
                            };
                            let Some(crv) = callee_return_virtual(
                                callee,
                                callee_selected,
                                self.self_materializes,
                            ) else {
                                all_ok = false;
                                break;
                            };
                            match &mut combined {
                                None => combined = Some(crv),
                                Some(prev) => {
                                    let prev_def = prev
                                        .deferred
                                        .as_ref()
                                        .map(|d| (&d.key, d.child_meta.template.final_shape_addr));
                                    let cur_def = crv
                                        .deferred
                                        .as_ref()
                                        .map(|d| (&d.key, d.child_meta.template.final_shape_addr));
                                    if prev.meta.base_shape_addr != crv.meta.base_shape_addr
                                        || prev_def != cur_def
                                    {
                                        all_ok = false;
                                        break;
                                    }
                                    for ks in crv.exit_key_lists {
                                        if !prev.exit_key_lists.contains(&ks) {
                                            prev.exit_key_lists.push(ks);
                                        }
                                    }
                                    for ks in crv.all_key_lists {
                                        if !prev.all_key_lists.contains(&ks) {
                                            prev.all_key_lists.push(ks);
                                        }
                                    }
                                }
                            }
                        }
                        if all_ok
                            && let Some(crv) = combined
                            && crv.all_key_lists.len() <= MAX_VIRTUAL_STATES
                        {
                            let deferred_key = crv
                                .deferred
                                .as_ref()
                                .map(|d| (d.key.clone(), d.child_meta.template.final_shape_addr));
                            let deferred_field_count = crv
                                .deferred
                                .as_ref()
                                .map_or(0, |d| d.child_meta.template.keys.len());
                            let growing =
                                crv.exit_key_lists.len() > 1 || crv.all_key_lists.len() > 1;
                            let class = classes.result(op_index, 0);
                            let spec = VirtualSpec {
                                base_shape_addr: crv.meta.base_shape_addr,
                                final_shape_addr: crv.meta.template.final_shape_addr,
                                keys: Rc::clone(&crv.meta.template.keys),
                                deferred_key,
                                deferred_field_count,
                                growing,
                            };
                            init_state_lists.insert(class, crv.exit_key_lists);
                            if crv.all_key_lists.len() > 1 {
                                extra_state_lists.insert(class, crv.all_key_lists);
                            }
                            candidates.insert(class, spec);
                            local_metas.insert(class, (op.pc, false, crv.meta, crv.deferred));
                        }
                    }
                }
                _ => {}
            }
        }

        let ops = &function.plan.operations;
        let has_array_cand = input_virtual_arrays.iter().any(Option::is_some)
            || (usize::from(self.scratch_arrays_claimed) < runtime::SCRATCH_ARRAY_LANES
                && ops.iter().any(|op| {
                    matches!(op.step, Step::NewArray(_))
                        || (matches!(op.step, Step::Construct(0))
                            && matches!(
                                selected.constructs.get(&op.pc),
                                Some(ConstructSite::Array { .. })
                            ))
                }));
        if candidates.is_empty() && !has_array_cand {
            return FrameVirtualPlan::default();
        }
        let reachable = compute_reachable_ops(ops, opaque);
        let afters: Vec<_> = ops
            .iter()
            .enumerate()
            .map(|(idx, op)| classes.transfer_copy(idx, op))
            .collect();

        let (
            mut virtuals,
            virtual_constructs,
            virtual_deferred_constructs,
            virtual_op_states,
            virtual_edges,
            coalesced_classes,
        ) = if candidates.is_empty() {
            (
                FxHashMap::default(),
                FxHashMap::default(),
                FxHashMap::default(),
                FxHashMap::default(),
                FxHashMap::default(),
                FxHashSet::default(),
            )
        } else {
            propagate_merge_virtuals(
                function,
                classes,
                opaque,
                &reachable,
                can_return,
                &afters,
                &mut candidates,
            );

            let (mut growing_groups, virtual_op_states) = discover_growing_states(
                function,
                classes,
                &reachable,
                can_return,
                &afters,
                &mut candidates,
                &init_state_lists,
                &extra_state_lists,
                &mut local_metas,
                allowed_return_class.zip(return_virtual),
            );

            let escaped = find_escaped_classes(
                function,
                selected,
                classes,
                opaque,
                &reachable,
                can_return,
                &afters,
                &candidates,
                &growing_groups,
                &virtual_op_states,
                allowed_return_class,
                self.self_materializes,
            );

            // Materialize `VirtualStateTable` dependencies only for growing groups with
            // at least one non-escaped class.
            let mut group_tables: FxHashMap<
                (usize, DeferredKey),
                (
                    usize,
                    Rc<[Rc<[PropertyKey]>]>,
                    Rc<[usize]>,
                    Rc<[PropertyKey]>,
                ),
            > = FxHashMap::default();
            for (cls, spec) in &candidates {
                if escaped.contains(cls) || !spec.growing {
                    continue;
                }
                let gkey = spec.group_key();
                if group_tables.contains_key(&gkey) {
                    continue;
                }
                if let Some(group) = growing_groups.remove(&gkey) {
                    let table_ptr = if let Some(table) = group.table {
                        let ptr = std::ptr::from_ref(&*table) as usize;
                        self.dependencies.virtual_state_tables.push(table);
                        ptr
                    } else {
                        group
                            .existing_table_ptr
                            .expect("reused growing group must carry table_ptr")
                    };
                    group_tables.insert(
                        gkey,
                        (
                            table_ptr,
                            group.state_keys,
                            group.state_shape_addrs,
                            group.union_keys,
                        ),
                    );
                }
            }

            let mut virtuals = FxHashMap::default();
            let mut virtual_constructs = FxHashMap::default();
            let mut virtual_deferred_constructs = FxHashMap::default();
            let mut shape_templates: FxHashMap<usize, usize> = FxHashMap::default();
            let mut deferred_templates: FxHashMap<(PropertyKey, usize), (usize, usize)> =
                FxHashMap::default();

            for (index, opt) in input_virtuals.iter().enumerate() {
                if let Some(vobj) = opt {
                    let class = ValueClasses::input(index);
                    debug_assert!(
                        !escaped.contains(&class),
                        "inlined callee input virtual must not escape"
                    );
                    shape_templates.insert(vobj.final_shape_addr, vobj.template_ptr);
                    if let Some(ref d) = vobj.deferred {
                        deferred_templates.insert(
                            (d.key.clone(), d.child_shape_addr),
                            (d.template_ptr, d.fields.len()),
                        );
                    }
                    virtuals.insert(class, vobj.clone());
                }
            }

            if let (Some(ret_vobj), Some(ret_class)) = (return_virtual, allowed_return_class) {
                debug_assert!(
                    !escaped.contains(&ret_class),
                    "inlined callee return virtual must not escape"
                );
                shape_templates.insert(ret_vobj.final_shape_addr, ret_vobj.template_ptr);
                if let Some(ref d) = ret_vobj.deferred {
                    deferred_templates.insert(
                        (d.key.clone(), d.child_shape_addr),
                        (d.template_ptr, d.fields.len()),
                    );
                }
                virtuals.insert(ret_class, ret_vobj.clone());
                if let Some((op_pc, true, meta, deferred)) = local_metas.remove(&ret_class) {
                    let meta_idx = self.dependencies.virtual_construct_metas.len();
                    self.dependencies
                        .virtual_construct_metas
                        .push(Box::new(meta));
                    virtual_constructs.insert(op_pc, meta_idx);
                    if let Some(def_spec) = deferred {
                        let child_meta_idx = self.dependencies.virtual_construct_metas.len();
                        let child_box = Box::new(def_spec.child_meta);
                        let child_tpl = std::ptr::from_ref(&child_box.template) as usize;
                        let child_shape = child_box.template.final_shape_addr;
                        let child_len = child_box.template.keys.len();
                        self.dependencies.virtual_construct_metas.push(child_box);
                        deferred_templates
                            .insert((def_spec.key, child_shape), (child_tpl, child_len));
                        virtual_deferred_constructs.insert(
                            op_pc,
                            (def_spec.child_pc, child_meta_idx, def_spec.ctor_field_idx),
                        );
                    }
                } else {
                    local_metas.remove(&ret_class);
                }
            }

            let mut surviving: Vec<_> = local_metas
                .into_iter()
                .filter(|(class, _)| !escaped.contains(class))
                .collect();
            surviving.sort_unstable_by_key(|&(class, _)| class);

            // Collect all local + merge virtual specs so non-interfering Copy-connected
            // classes can share a single VirtualObject (avoiding redundant SSA vars and
            // edge-copy trampoline blocks across CFG joins).
            let mut alloc_specs: Vec<AllocVirtualSpec> = Vec::new();
            for (class, (op_pc, is_construct, meta, deferred)) in surviving {
                let meta_idx = self.dependencies.virtual_construct_metas.len();
                let boxed = Box::new(meta);
                let template_ptr = std::ptr::from_ref(&boxed.template) as usize;
                let base_shape_addr = boxed.base_shape_addr;
                let final_shape_addr = boxed.template.final_shape_addr;
                let default_keys = Rc::clone(&boxed.template.keys);
                self.dependencies.virtual_construct_metas.push(boxed);
                shape_templates.insert(final_shape_addr, template_ptr);
                if is_construct {
                    virtual_constructs.insert(op_pc, meta_idx);
                }
                let deferred_key = if let Some(def_spec) = deferred {
                    let child_meta_idx = self.dependencies.virtual_construct_metas.len();
                    let child_box = Box::new(def_spec.child_meta);
                    let child_tpl = std::ptr::from_ref(&child_box.template) as usize;
                    let child_shape = child_box.template.final_shape_addr;
                    let child_len = child_box.template.keys.len();
                    self.dependencies.virtual_construct_metas.push(child_box);
                    deferred_templates
                        .insert((def_spec.key.clone(), child_shape), (child_tpl, child_len));
                    if is_construct {
                        virtual_deferred_constructs.insert(
                            op_pc,
                            (def_spec.child_pc, child_meta_idx, def_spec.ctor_field_idx),
                        );
                    }
                    Some((def_spec.key, child_shape))
                } else {
                    None
                };
                let group_key = (base_shape_addr, deferred_key.clone());
                let (growing_table_ptr, keys) = if candidates.get(&class).is_some_and(|s| s.growing)
                    && let Some((table_ptr, _, _, union_keys)) = group_tables.get(&group_key)
                {
                    (Some(*table_ptr), Rc::clone(union_keys))
                } else {
                    (None, default_keys)
                };
                alloc_specs.push(AllocVirtualSpec {
                    class,
                    template_ptr,
                    base_shape_addr,
                    final_shape_addr,
                    keys,
                    deferred_key,
                    growing_table_ptr,
                    group_key,
                });
            }

            let mut surviving_merges: Vec<(u32, VirtualSpec)> = candidates
                .into_iter()
                .filter(|(class, _)| {
                    !escaped.contains(class)
                        && !virtuals.contains_key(class)
                        && !alloc_specs.iter().any(|s| s.class == *class)
                })
                .collect();
            surviving_merges.sort_unstable_by_key(|&(class, _)| class);
            for (class, spec) in surviving_merges {
                let group_key = spec.group_key();
                let (growing_table_ptr, keys, template_ptr) = if spec.growing {
                    let Some((table_ptr, _, _, union_keys)) = group_tables.get(&group_key) else {
                        continue;
                    };
                    let tpl = shape_templates
                        .get(&spec.final_shape_addr)
                        .copied()
                        .unwrap_or(0);
                    (Some(*table_ptr), Rc::clone(union_keys), tpl)
                } else {
                    let Some(&tpl) = shape_templates.get(&spec.final_shape_addr) else {
                        continue;
                    };
                    (None, spec.keys, tpl)
                };
                alloc_specs.push(AllocVirtualSpec {
                    class,
                    template_ptr,
                    base_shape_addr: spec.base_shape_addr,
                    final_shape_addr: spec.final_shape_addr,
                    keys,
                    deferred_key: spec.deferred_key,
                    growing_table_ptr,
                    group_key,
                });
            }

            let register_count = function.code().register_count as usize;
            let index_of = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).ok();

            let coalesced_classes = if alloc_specs.is_empty() {
                FxHashSet::default()
            } else {
                let spec_idx: FxHashMap<u32, usize> = alloc_specs
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.class, i))
                    .collect();
                let n = alloc_specs.len();
                let mut interferes: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); n];
                let mut copy_pairs: Vec<(usize, usize)> = Vec::new();
                let mut before_set: Vec<usize> = Vec::new();
                let mut after_set: Vec<usize> = Vec::new();

                let mark_clique = |set: &[usize], interferes: &mut [FxHashSet<usize>]| {
                    for i in 0..set.len() {
                        let a = set[i];
                        for &b in &set[i + 1..] {
                            if a != b {
                                interferes[a].insert(b);
                                interferes[b].insert(a);
                            }
                        }
                    }
                };

                for (op_idx, op) in ops.iter().enumerate() {
                    if !reachable[op_idx] || !can_return[op_idx] {
                        continue;
                    }
                    let state = classes.state(op_idx);
                    let live_regs = function.plan.live_registers(op.pc);
                    before_set.clear();
                    for (r, &cls) in state.iter().enumerate().take(register_count) {
                        if live_regs & (1_u64 << r) != 0
                            && let Some(&idx) = spec_idx.get(&cls)
                        {
                            before_set.push(idx);
                        }
                    }
                    for slot in 0..op.depth {
                        if let Some(&idx) = spec_idx.get(&state[MAX_REGISTERS + slot]) {
                            before_set.push(idx);
                        }
                    }
                    if let Some(&idx) = spec_idx.get(&state[ACCUMULATOR_LOCATION]) {
                        before_set.push(idx);
                    }
                    mark_clique(&before_set, &mut interferes);

                    let after = &afters[op_idx];
                    // Any virtual produced by this op (e.g. Call/Construct) executes while
                    // live-before virtuals are active and thus interferes with all of them.
                    if matches!(op.step, Step::Call(_) | Step::Construct(_)) {
                        let res = classes.result(op_idx, 0);
                        if let Some(&res_idx) = spec_idx.get(&res) {
                            for &b in &before_set {
                                if b != res_idx {
                                    interferes[res_idx].insert(b);
                                    interferes[b].insert(res_idx);
                                }
                            }
                        }
                    }

                    let fallthrough = op.step.falls_through().then_some(op.next);
                    for succ_pc in op.target.into_iter().chain(fallthrough) {
                        let Some(succ_idx) = index_of(succ_pc) else {
                            continue;
                        };
                        let succ_op = &ops[succ_idx];
                        let succ_live = function.plan.live_registers(succ_pc);
                        let succ_state = classes.state(succ_idx);
                        after_set.clear();
                        let mut visit_loc = |loc: usize| {
                            let src = after[loc];
                            let dst = succ_state[loc];
                            if let Some(&s_idx) = spec_idx.get(&src) {
                                after_set.push(s_idx);
                                if src != dst
                                    && let Some(&d_idx) = spec_idx.get(&dst)
                                    && alloc_specs[s_idx].coalescable_with(&alloc_specs[d_idx])
                                {
                                    copy_pairs.push((s_idx, d_idx));
                                }
                            }
                        };
                        for r in 0..register_count {
                            if succ_live & (1_u64 << r) != 0 {
                                visit_loc(r);
                            }
                        }
                        for slot in 0..succ_op.depth {
                            visit_loc(MAX_REGISTERS + slot);
                        }
                        visit_loc(ACCUMULATOR_LOCATION);
                        mark_clique(&after_set, &mut interferes);
                    }
                }

                let mut group_of: Vec<usize> = (0..n).collect();
                let mut groups: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
                for (a, b) in copy_pairs {
                    let ga = group_of[a];
                    let gb = group_of[b];
                    if ga == gb || !alloc_specs[a].coalescable_with(&alloc_specs[b]) {
                        continue;
                    }
                    let conflicts = groups[ga]
                        .iter()
                        .any(|&x| groups[gb].iter().any(|&y| interferes[x].contains(&y)));
                    if !conflicts {
                        let moved = std::mem::take(&mut groups[gb]);
                        for &member in &moved {
                            group_of[member] = ga;
                        }
                        groups[ga].extend(moved);
                    }
                }

                let zero_i8 = self.builder.ins().iconst(types::I8, 0);
                let zero_i32 = self.builder.ins().iconst(types::I32, 0);
                let mut coalesced_classes = FxHashSet::default();
                for members in groups {
                    let Some(&rep_idx) = members.first() else {
                        continue;
                    };
                    if members.len() > 1 {
                        for &idx in &members {
                            coalesced_classes.insert(alloc_specs[idx].class);
                        }
                    }
                    let rep = &alloc_specs[rep_idx];
                    let id = self.next_virtual_id;
                    self.next_virtual_id += 1;
                    let fields = Rc::new(std::cell::RefCell::new(
                        (0..rep.keys.len())
                            .map(|_| FieldSlot::Boxed(Slot::new(self.builder, undefined)))
                            .collect::<Vec<_>>()
                            .into_boxed_slice(),
                    ));
                    let field_types = Rc::new(std::cell::RefCell::new(
                        vec![KnownType::Any; rep.keys.len()].into_boxed_slice(),
                    ));
                    let deferred = rep
                        .deferred_key
                        .as_ref()
                        .and_then(|(def_key, child_shape)| {
                            let &(child_tpl, child_len) =
                                deferred_templates.get(&(def_key.clone(), *child_shape))?;
                            let field_idx = rep.keys.iter().position(|k| k == def_key)?;
                            let active = self.builder.declare_var(types::I8);
                            self.builder.def_var(active, zero_i8);
                            let def_fields: Rc<[Slot]> = (0..child_len)
                                .map(|_| Slot::new(self.builder, undefined))
                                .collect();
                            Some(DeferredField {
                                key: def_key.clone(),
                                field_idx,
                                active,
                                template_ptr: child_tpl,
                                child_shape_addr: *child_shape,
                                fields: def_fields,
                            })
                        });
                    let states = rep.growing_table_ptr.map(|table_ptr| {
                        let (_, ref state_keys, ref state_shape_addrs, _) =
                            group_tables[&rep.group_key];
                        let state_var = self.builder.declare_var(types::I32);
                        self.builder.def_var(state_var, zero_i32);
                        VirtualStateLayout {
                            state_var,
                            table_ptr,
                            state_keys: Rc::clone(state_keys),
                            state_shape_addrs: Rc::clone(state_shape_addrs),
                        }
                    });
                    let vobj = VirtualObject {
                        id,
                        template_ptr: rep.template_ptr,
                        base_shape_addr: rep.base_shape_addr,
                        final_shape_addr: rep.final_shape_addr,
                        keys: Rc::clone(&rep.keys),
                        fields,
                        field_types,
                        deferred,
                        deferred_array: None,
                        states,
                    };
                    for idx in members {
                        virtuals.insert(alloc_specs[idx].class, vobj.clone());
                    }
                }
                coalesced_classes
            };

            // Collect virtual edge transitions.
            let mut virtual_edges: FxHashMap<(usize, u32), Vec<VirtualEdgeAction>> =
                FxHashMap::default();

            if !virtuals.is_empty() {
                for (pred_idx, pred_op) in ops.iter().enumerate() {
                    if !reachable[pred_idx] || !can_return[pred_idx] {
                        continue;
                    }
                    let after = &afters[pred_idx];
                    let fallthrough = pred_op.step.falls_through().then_some(pred_op.next);
                    for succ_pc in pred_op.target.into_iter().chain(fallthrough) {
                        let Some(succ_idx) = index_of(succ_pc) else {
                            continue;
                        };
                        let succ_op = &ops[succ_idx];
                        let succ_live = function.plan.live_registers(succ_pc);
                        let succ_state = classes.state(succ_idx);
                        let mut actions = Vec::new();
                        let mut check_loc = |loc: usize| {
                            let src = after[loc];
                            let dst = succ_state[loc];
                            let src_vobj = virtuals.get(&src);
                            let dst_vobj = virtuals.get(&dst);
                            if let (Some(sv), Some(dv)) = (src_vobj, dst_vobj) {
                                if sv.id != dv.id {
                                    actions.push(VirtualEdgeAction::Copy { src, dst });
                                }
                            } else if dst_vobj.is_none() && src_vobj.is_some() {
                                actions.push(VirtualEdgeAction::Materialize { src, loc });
                            }
                        };
                        for r in 0..register_count {
                            if succ_live & (1_u64 << r) != 0 {
                                check_loc(r);
                            }
                        }
                        for slot in 0..succ_op.depth {
                            check_loc(MAX_REGISTERS + slot);
                        }
                        check_loc(ACCUMULATOR_LOCATION);
                        if !actions.is_empty() {
                            virtual_edges.insert((pred_idx, succ_pc), actions);
                        }
                    }
                }
            }
            (
                virtuals,
                virtual_constructs,
                virtual_deferred_constructs,
                virtual_op_states,
                virtual_edges,
                coalesced_classes,
            )
        };

        // Propagate and analyze LIFO scratch-backed `VirtualArray`s.
        let mut virtual_arrays: FxHashMap<u32, VirtualArray> = FxHashMap::default();
        let mut virtual_array_creations: FxHashMap<u32, (VirtualArray, Option<u64>)> =
            FxHashMap::default();
        let mut virtual_deferred_arrays: FxHashMap<u32, (u32, usize, Option<u64>, VirtualArray)> =
            FxHashMap::default();
        let mut owned_virtual_arrays: Vec<VirtualArray> = Vec::new();

        for (index, opt) in input_virtual_arrays.iter().enumerate() {
            if let Some(va) = opt {
                virtual_arrays.insert(ValueClasses::input(index), *va);
            }
        }
        for (index, opt) in input_virtuals.iter().enumerate() {
            if let Some(vobj) = opt
                && let Some(ref da) = vobj.deferred_array
            {
                let vobj_cls = ValueClasses::input(index);
                for (op_index, op) in ops.iter().enumerate() {
                    if !reachable[op_index] || !can_return[op_index] {
                        continue;
                    }
                    if let Step::Load(_, src, ic_index) = op.step
                        && classes.register(op_index, src) == vobj_cls
                    {
                        let key: PropertyKey = function.code().ic[ic_index].name.clone().into();
                        if key == da.key {
                            let dst_cls = classes.result(op_index, 0);
                            if dst_cls != 0 {
                                virtual_arrays.insert(dst_cls, da.array);
                            }
                        }
                    }
                }
            }
        }

        let has_tail_call = ops.iter().any(|op| op.is_tail_call);
        if usize::from(self.scratch_arrays_claimed) < runtime::SCRATCH_ARRAY_LANES && !has_tail_call
        {
            let loops: Vec<(u32, u32)> = ops
                .iter()
                .filter_map(|op| op.target.filter(|&t| t <= op.pc).map(|t| (t, op.pc)))
                .collect();
            let live_at_enclosing_header = |check_classes: &[u32], op_pc: u32| -> bool {
                loops.iter().any(|&(h, l)| {
                    if !(h <= op_pc && op_pc <= l) {
                        return false;
                    }
                    let Ok(h_idx) = ops.binary_search_by_key(&h, |o| o.pc) else {
                        return true;
                    };
                    let hop = &ops[h_idx];
                    if check_classes.contains(&classes.accumulator(h_idx)) {
                        return true;
                    }
                    for s in 0..hop.depth {
                        if check_classes.contains(&classes.operand(h_idx, s)) {
                            return true;
                        }
                    }
                    let mut live = hop.live;
                    while live != 0 {
                        let r = live.trailing_zeros() as u8;
                        live &= live - 1;
                        if check_classes.contains(&classes.register(
                            h_idx,
                            crate::vm::opcode::RegisterOperand::from(u32::from(r)),
                        )) {
                            return true;
                        }
                    }
                    false
                })
            };
            let returned_classes: FxHashSet<u32> = ops
                .iter()
                .enumerate()
                .filter(|(_, op)| matches!(op.step, Step::Return))
                .map(|(idx, _)| classes.accumulator(idx))
                .collect();
            let mut edge_classes: FxHashSet<u32> = FxHashSet::default();
            for actions in virtual_edges.values() {
                for action in actions {
                    match *action {
                        VirtualEdgeAction::Copy { src, dst } => {
                            edge_classes.insert(src);
                            edge_classes.insert(dst);
                        }
                        VirtualEdgeAction::Materialize { src, .. } => {
                            edge_classes.insert(src);
                        }
                    }
                }
            }

            // 1. Prefer deferred `VirtualArray` inside a non-escaping `VirtualObject`
            //    (e.g. `OrderedCollection` -> `this.elms = new Array()`).
            let mut deferred_cands: Vec<(u32, u32, DeferredArraySpec)> = local_deferred_arrays
                .into_iter()
                .map(|(cls, (pc, spec))| (cls, pc, spec))
                .collect();
            deferred_cands.sort_unstable_by_key(|&(cls, _, _)| cls);
            for (cls, op_pc, spec) in deferred_cands {
                if usize::from(self.scratch_arrays_claimed) >= runtime::SCRATCH_ARRAY_LANES {
                    break;
                }
                if coalesced_classes.contains(&cls)
                    || edge_classes.contains(&cls)
                    || returned_classes.contains(&cls)
                {
                    continue;
                }
                let Some(vobj) = virtuals.get(&cls) else {
                    continue;
                };
                if vobj.deferred.is_some() || vobj.deferred_array.is_some() || vobj.states.is_some()
                {
                    continue;
                }
                let Some(field_idx) = vobj.slot_of(&spec.key) else {
                    continue;
                };
                let mut check_classes = vec![cls];
                for (op_index, op) in ops.iter().enumerate() {
                    if !reachable[op_index] || !can_return[op_index] {
                        continue;
                    }
                    if let Step::Load(_, src, ic_index) = op.step
                        && classes.register(op_index, src) == cls
                    {
                        let key: PropertyKey = function.code().ic[ic_index].name.clone().into();
                        if key == spec.key {
                            let dst_cls = classes.result(op_index, 0);
                            if dst_cls != 0 && !check_classes.contains(&dst_cls) {
                                check_classes.push(dst_cls);
                            }
                        }
                    }
                }
                if live_at_enclosing_header(&check_classes, op_pc) {
                    continue;
                }
                if virtual_array_escapes(
                    function,
                    selected,
                    classes,
                    opaque,
                    &reachable,
                    can_return,
                    &afters,
                    &[],
                    Some((cls, &spec.key)),
                    self.self_materializes,
                    0,
                ) {
                    continue;
                }
                let lane = self.scratch_arrays_claimed;
                self.scratch_arrays_claimed += 1;
                let id = self.next_virtual_id;
                self.next_virtual_id += 1;
                let (base, len, active) = self.scratch_array_vars[usize::from(lane)];
                let va = VirtualArray {
                    id,
                    lane,
                    base,
                    len,
                    active,
                    function_ptr: std::ptr::from_ref(function) as usize,
                };
                owned_virtual_arrays.push(va);
                virtual_deferred_arrays.insert(
                    op_pc,
                    (
                        spec.array_pc,
                        spec.ctor_field_idx,
                        spec.array_callee_bits,
                        va,
                    ),
                );
                for &dst_cls in &check_classes[1..] {
                    virtual_arrays.insert(dst_cls, va);
                }
                if let Some(vobj_mut) = virtuals.get_mut(&cls) {
                    vobj_mut.deferred_array = Some(DeferredArray {
                        key: spec.key,
                        field_idx,
                        array: va,
                    });
                }
            }

            // 2. Otherwise try standalone non-escaping `[]` or `new Array()`.
            for (op_index, op) in ops.iter().enumerate() {
                if usize::from(self.scratch_arrays_claimed) >= runtime::SCRATCH_ARRAY_LANES {
                    break;
                }
                if !reachable[op_index] || !can_return[op_index] {
                    continue;
                }
                let array_callee_bits = match op.step {
                    Step::NewArray(_) => None,
                    Step::Construct(0) => {
                        let Some(ConstructSite::Array { callee_bits }) =
                            selected.constructs.get(&op.pc)
                        else {
                            continue;
                        };
                        Some(*callee_bits)
                    }
                    _ => continue,
                };
                let cls = classes.result(op_index, 0);
                if cls == 0
                    || virtual_arrays.contains_key(&cls)
                    || live_at_enclosing_header(&[cls], op.pc)
                {
                    continue;
                }
                if virtual_array_escapes(
                    function,
                    selected,
                    classes,
                    opaque,
                    &reachable,
                    can_return,
                    &afters,
                    &[cls],
                    None,
                    self.self_materializes,
                    0,
                ) {
                    continue;
                }
                let lane = self.scratch_arrays_claimed;
                self.scratch_arrays_claimed += 1;
                let id = self.next_virtual_id;
                self.next_virtual_id += 1;
                let (base, len, active) = self.scratch_array_vars[usize::from(lane)];
                let va = VirtualArray {
                    id,
                    lane,
                    base,
                    len,
                    active,
                    function_ptr: std::ptr::from_ref(function) as usize,
                };
                owned_virtual_arrays.push(va);
                virtual_arrays.insert(cls, va);
                virtual_array_creations.insert(op.pc, (va, array_callee_bits));
            }
        }

        FrameVirtualPlan {
            virtuals,
            virtual_constructs,
            virtual_deferred_constructs,
            virtual_deferred_arrays,
            virtual_arrays,
            virtual_array_creations,
            owned_virtual_arrays,
            virtual_op_states,
            virtual_edges,
        }
    }

    /// The class of the object a named load or store uses, if facts about it
    /// can come from an earlier guard.
    pub(super) fn receiver_class(
        classes: &ValueClasses,
        index: usize,
        op: &Operation,
        staged: bool,
    ) -> Option<u32> {
        let class = match op.step {
            Step::Load(_, src, _) => classes.register(index, src),
            Step::Store(target, _, _) if !staged => classes.register(index, target),
            Step::InstanceOf(_, left, _) => classes.register(index, left),
            _ => return None,
        };
        // An operation's own result is a new value when it runs again.
        (class != 0 && classes.origin(class) != Some(ClassOrigin::Result(index))).then_some(class)
    }

    /// Chooses the value classes whose facts are worth keeping: those used as
    /// a receiver more than once, inside a loop, linked via `slot_cache` loads
    /// or stores, or already carrying caller facts.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn receiver_classes(
        &mut self,
        function: &Gc<Function>,
        selected: &Selected,
        classes: &ValueClasses,
        staged: bool,
        virtuals: &FxHashMap<u32, VirtualObject>,
        input_facts: &[Option<ReceiverFacts>],
        input_aliases: &[u32],
    ) -> FxHashMap<u32, ReceiverFacts> {
        let operations = &function.plan.operations;
        let code = function.code();
        let loops = operations
            .iter()
            .filter_map(|op| {
                op.target
                    .filter(|&target| target <= op.pc)
                    .map(|t| t..=op.pc)
            })
            .collect::<Vec<_>>();
        let mut uses: FxHashMap<u32, (usize, bool, bool)> = FxHashMap::default();
        for (index, op) in operations.iter().enumerate() {
            let in_loop = loops.iter().any(|range| range.contains(&op.pc));
            if let Some(class) = Self::receiver_class(classes, index, op, staged)
                && !virtuals.contains_key(&class)
            {
                let entry = uses.entry(class).or_default();
                entry.0 += 1;
                entry.1 |= in_loop;
                entry.2 |= matches!(op.step, Step::Store(..));
            } else if let Step::Call(argc) = op.step
                && let Some(site) = selected.calls.get(&op.pc)
            {
                let mut reads_this = false;
                let mut writes_this = false;
                let mut reads_args = 0u8;
                let mut writes_args = 0u8;
                for target in &site.targets {
                    if let Call::Inline(callee, _) = target {
                        reads_this |= callee.plan.reads_this;
                        writes_this |= callee.plan.writes_this;
                        reads_args |= callee.plan.reads_args;
                        writes_args |= callee.plan.writes_args;
                    }
                }
                let first = op.depth - argc - 2;
                if reads_this || writes_this {
                    let receiver_slot = if site.fn_call.is_some() {
                        (argc >= 1).then_some(first + 2)
                    } else {
                        Some(first)
                    };
                    if let Some(slot) = receiver_slot {
                        let class = classes.operand(index, slot);
                        if class != 0 && !virtuals.contains_key(&class) {
                            let entry = uses.entry(class).or_default();
                            entry.0 += 1;
                            entry.1 |= in_loop;
                            entry.2 |= writes_this;
                        }
                    }
                }
                let used_args = reads_args | writes_args;
                if used_args != 0 {
                    let (arg_base, arg_count) = if site.fn_call.is_some() {
                        (first + 3, argc.saturating_sub(1))
                    } else {
                        (first + 2, argc)
                    };
                    for arg_idx in 0..arg_count.min(8) {
                        let bit = 1_u8 << arg_idx;
                        if used_args & bit != 0 {
                            let class = classes.operand(index, arg_base + arg_idx);
                            if class != 0 && !virtuals.contains_key(&class) {
                                let entry = uses.entry(class).or_default();
                                entry.0 += 1;
                                entry.1 |= in_loop;
                                entry.2 |= writes_args & bit != 0;
                            }
                        }
                    }
                }
            }
        }
        // Group `Step::Load` / `Step::Store` receiver classes that share the same
        // `(src_class, prop_name)` so multi-load chains in non-looping functions
        // keep their `ReceiverFacts` for `slot_cache` forwarding, and so read-only
        // loads preceding a write on the same cached slot allocate `write_shape`
        // (populated non-speculatively via `select`).
        let mut canonical_class: FxHashMap<u32, u32> = FxHashMap::default();
        let mut first_load_for: FxHashMap<(u32, JsString), u32> = FxHashMap::default();
        let mut slot_groups: FxHashMap<(u32, JsString), Vec<u32>> = FxHashMap::default();
        for (index, op) in operations.iter().enumerate() {
            match op.step {
                Step::Load(_, src, ic_index) => {
                    let src_class = classes.register(index, src);
                    let dst_class = classes.result(index, 0);
                    if src_class != 0
                        && dst_class != 0
                        && !virtuals.contains_key(&src_class)
                        && !virtuals.contains_key(&dst_class)
                    {
                        let canon_src = canonical_class
                            .get(&src_class)
                            .copied()
                            .unwrap_or(src_class);
                        let name = code.ic[ic_index].name.clone();
                        let canon_dst = *first_load_for
                            .entry((canon_src, name.clone()))
                            .or_insert(dst_class);
                        canonical_class.insert(dst_class, canon_dst);
                        if uses.contains_key(&dst_class) {
                            slot_groups
                                .entry((canon_src, name))
                                .or_default()
                                .push(dst_class);
                        }
                    }
                }
                Step::Store(target, val, ic_index) if !staged => {
                    let target_class = classes.register(index, target);
                    let val_class = classes.register(index, val);
                    if target_class != 0
                        && val_class != 0
                        && !virtuals.contains_key(&target_class)
                        && !virtuals.contains_key(&val_class)
                        && uses.contains_key(&val_class)
                    {
                        let canon_target = canonical_class
                            .get(&target_class)
                            .copied()
                            .unwrap_or(target_class);
                        let name = code.ic[ic_index].name.clone();
                        slot_groups
                            .entry((canon_target, name))
                            .or_default()
                            .push(val_class);
                    }
                }
                _ => {}
            }
        }
        let mut slot_linked: FxHashMap<u32, (usize, bool)> = FxHashMap::default();
        for ((src_class, name), mut group) in slot_groups {
            group.sort_unstable();
            group.dedup();
            let cached_from_caller = !self.slot_cache.is_empty()
                && matches!(classes.origin(src_class), Some(ClassOrigin::Input(input)) if {
                    input_aliases
                        .get(input)
                        .copied()
                        .is_some_and(|alias| {
                            alias != 0
                                && self
                                    .slot_cache
                                    .get(&(alias, name.clone()))
                                    .is_some_and(|entry| entry.source_facts.is_some())
                        })
                });
            if group.len() >= 2 || cached_from_caller {
                let group_writes = group
                    .iter()
                    .any(|c| uses.get(c).is_some_and(|&(_, _, w)| w));
                let boost = group.len().max(2);
                for class in group {
                    let entry = slot_linked.entry(class).or_default();
                    entry.0 = entry.0.max(boost);
                    entry.1 |= group_writes;
                }
            }
        }
        let caller_of = |class: u32| -> Option<ReceiverFacts> {
            match classes.origin(class) {
                Some(ClassOrigin::Input(input)) => input_facts.get(input).copied().flatten(),
                _ => None,
            }
        };
        let mut chosen = uses
            .into_iter()
            .filter_map(|(class, (count, in_loop, direct_writes))| {
                let linked = slot_linked.get(&class).copied();
                if count >= 2 || in_loop || caller_of(class).is_some() || linked.is_some() {
                    let priority = count.max(linked.map_or(0, |(b, _)| b));
                    let has_write_var = direct_writes || linked.is_some_and(|(_, w)| w);
                    Some((class, priority, direct_writes, has_write_var))
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        chosen.sort_unstable_by_key(|&(class, priority, ..)| (std::cmp::Reverse(priority), class));
        chosen.truncate(MAX_RECEIVER_CLASSES);
        let mut zero = None;
        let mut result: FxHashMap<u32, ReceiverFacts> = chosen
            .into_iter()
            .map(|(class, _, direct_writes, has_write_var)| {
                let facts = if let Some(caller) = caller_of(class) {
                    let write_shape = if has_write_var {
                        caller.write_shape.or_else(|| {
                            let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                            let var = self.builder.declare_var(WORD);
                            self.builder.def_var(var, z);
                            self.facts.push(var);
                            Some(var)
                        })
                    } else {
                        caller.write_shape
                    };
                    ReceiverFacts {
                        shape: caller.shape,
                        data: caller.data,
                        write_shape,
                        require_ordinary_writes: direct_writes,
                    }
                } else {
                    let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                    let facts = ReceiverFacts::new_with_write_var(
                        self.builder,
                        has_write_var,
                        direct_writes,
                    );
                    for var in facts.variables() {
                        self.builder.def_var(var, z);
                        self.facts.push(var);
                    }
                    facts
                };
                (class, facts)
            })
            .collect();
        for (input, &facts) in input_facts.iter().enumerate() {
            if let Some(caller) = facts {
                let class = ValueClasses::input(input);
                if !virtuals.contains_key(&class) {
                    result.entry(class).or_insert(caller);
                }
            }
        }
        result
    }
}
