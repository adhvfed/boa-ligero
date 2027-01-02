//! Which loads can be used without keeping the object alive.

use super::*;

pub(super) fn transient_check_name<'a>(
    name: &'a JsString,
    length_name: &'a JsString,
) -> &'a JsString {
    if matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_)) {
        length_name
    } else {
        name
    }
}

/// Identifies inlined `Step::Call` sites in `function` whose return value dies
/// without crossing any GC allocation, loop backedge, or shape-changing op,
/// returning for each eligible call PC the set of properties mutated while its
/// return value is live. An inlined callee may then elide `retain_slot` on a
/// returned shared/indexed load whose property is not in that mutated set.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_frame_return_transient_calls(
    function: &Function,
    selected: &Selected,
    classes: &ValueClasses,
    virtuals: &FxHashMap<u32, VirtualObject>,
    return_transient: Option<&WrittenProperties>,
    ic_fallback_sites: &FxHashSet<(u64, u32)>,
    allow_speculate_ic: bool,
) -> FxHashMap<u32, WrittenProperties> {
    let ops = &function.plan.operations;
    let len = ops.len();
    let mut result = FxHashMap::default();
    if len == 0 {
        return result;
    }
    let ic_table = &function.code().ic;
    let length_name = StaticJsStrings::LENGTH;
    let mut seen = vec![(0_u64, 0_u64, false); len];
    let mut worklist = Vec::new();
    for start_idx in 0..len {
        let Step::Call(argc) = ops[start_idx].step else {
            continue;
        };
        let start_op = &ops[start_idx];
        if start_op.depth >= 64 || start_op.depth < argc + 2 {
            continue;
        }
        if selected.intrinsics.contains_key(&start_op.pc)
            || virtuals.contains_key(&classes.result(start_idx, 0))
        {
            continue;
        }
        let Some(site) = selected.calls.get(&start_op.pc) else {
            continue;
        };
        if site.boundary
            || site.targets.is_empty()
            || !site.targets.iter().all(|target| {
                matches!(
                    target,
                    Call::Inline(_, sub) if sub.preserves_shapes && !sub.materializes
                )
            })
        {
            continue;
        }
        let Ok(next_idx) = ops.binary_search_by_key(&start_op.next, |o| o.pc) else {
            continue;
        };
        let first = start_op.depth - argc - 2;
        let next_depth = ops[next_idx].depth;
        let initial_stack = if next_depth >= 64 {
            1_u64 << first
        } else {
            (1_u64 << first) & ((1_u64 << next_depth) - 1)
        };
        seen.fill((0, 0, false));
        worklist.clear();
        if initial_stack != 0 {
            seen[next_idx] = (0, initial_stack, false);
            worklist.push((next_idx, 0_u64, initial_stack, false));
        }
        let mut mutated = WrittenProperties::empty();
        let mut ok = true;
        while let Some((idx, mut reg_mask, mut stack_mask, mut acc)) = worklist.pop() {
            let op = &ops[idx];
            match op.step {
                Step::Primitive(Primitive::Move(move_dst, move_src)) => {
                    let dst_m = 1_u64 << u32::from(move_dst);
                    let src_m = 1_u64 << u32::from(move_src);
                    if reg_mask & src_m != 0 {
                        reg_mask |= dst_m;
                    } else {
                        reg_mask &= !dst_m;
                    }
                }
                Step::Push(src) => {
                    if op.depth >= 64 {
                        ok = false;
                        break;
                    }
                    let bit = 1_u64 << op.depth;
                    if reg_mask & (1_u64 << u32::from(src)) != 0 {
                        stack_mask |= bit;
                    } else {
                        stack_mask &= !bit;
                    }
                }
                Step::Pop(maybe_dst) => {
                    let Some(top) = op.depth.checked_sub(1) else {
                        ok = false;
                        break;
                    };
                    if top >= 64 {
                        ok = false;
                        break;
                    }
                    let bit = 1_u64 << top;
                    let popped = stack_mask & bit != 0;
                    stack_mask &= !bit;
                    if let Some(dst) = maybe_dst {
                        let dst_m = 1_u64 << u32::from(dst);
                        if popped {
                            reg_mask |= dst_m;
                        } else {
                            reg_mask &= !dst_m;
                        }
                    }
                }
                Step::Accumulator(src) => {
                    acc = reg_mask & (1_u64 << u32::from(src)) != 0;
                }
                Step::FromAccumulator(dst) => {
                    let dst_m = 1_u64 << u32::from(dst);
                    if acc {
                        reg_mask |= dst_m;
                    } else {
                        reg_mask &= !dst_m;
                    }
                }
                Step::Call(c_argc) => {
                    if op.depth >= 64 || op.depth < c_argc + 2 {
                        ok = false;
                        break;
                    }
                    let c_first = op.depth - c_argc - 2;
                    let pop_mask = ((1_u64 << (c_argc + 2)) - 1) << c_first;
                    let arg_tracked = stack_mask & pop_mask != 0;
                    if let Some((_, kind)) = selected.intrinsics.get(&op.pc) {
                        if matches!(kind, Intrinsic::ArrayPush | Intrinsic::ArrayPop) {
                            let next_live = ops
                                .binary_search_by_key(&op.next, |o| o.pc)
                                .ok()
                                .map_or(u64::MAX, |n| ops[n].live);
                            if !acc && (stack_mask & !pop_mask) == 0 && (reg_mask & next_live) == 0
                            {
                                continue;
                            }
                            mutated.insert(&length_name);
                            stack_mask &= !pop_mask;
                            acc = false;
                        } else if !kind.may_allocate_gc() && !kind.mutates_arbitrary_objects() {
                            stack_mask &= !pop_mask;
                            acc = false;
                        } else {
                            ok = false;
                            break;
                        }
                    } else if let Some(inner) = selected.calls.get(&op.pc)
                        && !inner.boundary
                        && !inner.targets.is_empty()
                        && inner.targets.iter().all(|target| {
                            matches!(
                                target,
                                Call::Inline(_, sub)
                                    if sub.preserves_shapes
                                        && !sub.materializes
                                        && !sub.may_allocate_gc
                            )
                        })
                    {
                        for target in &inner.targets {
                            if let Call::Inline(_, sub) = target {
                                mutated.union_with(&sub.written_properties);
                            }
                        }
                        stack_mask &= !pop_mask;
                        if arg_tracked {
                            stack_mask |= 1_u64 << c_first;
                        }
                        acc = false;
                    } else {
                        ok = false;
                        break;
                    }
                }
                Step::Store(obj, val, store_index) => {
                    if selected.accessor_boundaries.contains(&op.pc) {
                        ok = false;
                        break;
                    }
                    if virtuals.contains_key(&classes.register(idx, obj)) {
                        if (reg_mask & (1_u64 << u32::from(val))) != 0 {
                            ok = false;
                            break;
                        }
                        reg_mask &= !op.writes;
                    } else {
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if !acc && stack_mask == 0 && (reg_mask & next_live) == 0 {
                            continue;
                        }
                        if allow_speculate_ic
                            && is_speculative_store_ic(
                                ic_fallback_sites,
                                function,
                                op.pc,
                                store_index,
                            )
                        {
                            mutated.insert(&ic_table[store_index].name);
                            reg_mask &= !op.writes;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                Step::StoreIndexed(..) => {
                    let next_live = ops
                        .binary_search_by_key(&op.next, |o| o.pc)
                        .ok()
                        .map_or(u64::MAX, |n| ops[n].live);
                    if !acc && stack_mask == 0 && (reg_mask & next_live) == 0 {
                        continue;
                    }
                    mutated.insert(&length_name);
                    reg_mask &= !op.writes;
                }
                Step::Return => {
                    if acc {
                        if let Some(parent_mutated) = return_transient {
                            mutated.union_with(parent_mutated);
                            continue;
                        }
                        ok = false;
                        break;
                    }
                    continue;
                }
                Step::ForOfInit(src) => {
                    if (reg_mask & (1_u64 << u32::from(src))) != 0 {
                        ok = false;
                        break;
                    }
                    reg_mask &= !op.writes;
                }
                Step::Load(_, _, _) if selected.accessor_boundaries.contains(&op.pc) => {
                    ok = false;
                    break;
                }
                Step::StoreGlobal(..)
                | Step::StoreCaptured(..)
                | Step::StoreCapturedGlobal(..)
                | Step::CaptureGlobalLocator(..)
                | Step::CaptureCapturedLocator(..)
                | Step::Load(_, _, _)
                | Step::Length(_, _, _)
                | Step::GetPrivate(_, _, _)
                | Step::SetPrivate(_, _, _)
                | Step::InPrivate(_, _, _)
                | Step::ForOfNext
                | Step::ForOfDone(_)
                | Step::ForOfValue(_)
                | Step::ForOfReturn(..)
                | Step::LoadIndexed(..)
                | Step::Global(_, _, _)
                | Step::Captured(_, _)
                | Step::Literal(_, _)
                | Step::This(_)
                | Step::LexicalThis(_)
                | Step::Argument(_, _)
                | Step::PopBinding
                | Step::CheckReturn
                | Step::TypeOf(_)
                | Step::InstanceOf(_, _, _)
                | Step::Remainder(_, _, _)
                | Step::Power(_, _, _)
                | Step::Equal(_, _, _, _, _)
                | Step::CaseBranch(_, _)
                | Step::Not(_)
                | Step::Negate(_)
                | Step::Int32(_, _)
                | Step::Primitive(_)
                | Step::Jump => {
                    reg_mask &= !op.writes;
                }
                _ => {
                    ok = false;
                    break;
                }
            }
            if reg_mask == 0 && stack_mask == 0 && !acc {
                continue;
            }
            if let Some(target_pc) = op.target {
                if target_pc <= op.pc {
                    ok = false;
                    break;
                }
                if let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc) {
                    let t_depth = ops[t_idx].depth;
                    let t_stack_mask = if t_depth >= 64 {
                        stack_mask
                    } else {
                        stack_mask & ((1_u64 << t_depth) - 1)
                    };
                    let next_reg = reg_mask & ops[t_idx].live;
                    let (sr, ss, sa) = &mut seen[t_idx];
                    if (next_reg & !*sr) != 0 || (t_stack_mask & !*ss) != 0 || (acc && !*sa) {
                        *sr |= next_reg;
                        *ss |= t_stack_mask;
                        *sa |= acc;
                        worklist.push((t_idx, *sr, *ss, *sa));
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if op.step.falls_through() {
                if let Ok(n_idx) = ops.binary_search_by_key(&op.next, |o| o.pc) {
                    let n_depth = ops[n_idx].depth;
                    let n_stack_mask = if n_depth >= 64 {
                        stack_mask
                    } else {
                        stack_mask & ((1_u64 << n_depth) - 1)
                    };
                    let next_reg = reg_mask & ops[n_idx].live;
                    let (sr, ss, sa) = &mut seen[n_idx];
                    if (next_reg & !*sr) != 0 || (n_stack_mask & !*ss) != 0 || (acc && !*sa) {
                        *sr |= next_reg;
                        *ss |= n_stack_mask;
                        *sa |= acc;
                        worklist.push((n_idx, *sr, *ss, *sa));
                    }
                } else {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            result.insert(start_op.pc, mutated);
        }
    }
    result
}

/// Identifies `Step::Load` / `Step::LoadIndexed` / outer `Step::Captured` PCs
/// in `function` whose slot pointer stays valid across pure constructs,
/// disjoint speculative stores, array mutations, and shape-preserving calls.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_frame_transient_shared_loads(
    function: &Function,
    selected: &Selected,
    classes: &ValueClasses,
    types: &ValueTypes,
    virtuals: &FxHashMap<u32, VirtualObject>,
    virtual_constructs: &FxHashMap<u32, usize>,
    virtual_edges: &FxHashMap<(usize, u32), Vec<VirtualEdgeAction>>,
    input_virtuals: &[Option<VirtualObject>],
    return_virtual: Option<&VirtualObject>,
    return_transient: Option<&WrittenProperties>,
    return_transient_calls: &FxHashMap<u32, WrittenProperties>,
    self_preserves_shapes: bool,
    self_materializes: bool,
    self_written_globals: &WrittenGlobals,
    self_written_properties: &WrittenProperties,
    self_written_captured: &WrittenProperties,
    self_tail_call_pcs: &FxHashSet<u32>,
    ic_fallback_sites: &FxHashSet<(u64, u32)>,
    allow_speculate_ic: bool,
    skip_const_globals: &FxHashSet<(usize, u32)>,
) -> FxHashSet<u32> {
    #[derive(Clone, Copy)]
    enum TransientKind<'a> {
        Property(&'a JsString),
        Captured(&'a JsString),
        Global((usize, u32), &'a JsString),
    }

    let ops = &function.plan.operations;
    let len = ops.len();
    if len == 0 {
        return FxHashSet::default();
    }
    let code = function.code();
    let frame_preserves_shapes = selected.preserves_shapes;
    let length_name = StaticJsStrings::LENGTH;
    let is_const_global = |cache: usize| -> bool {
        let is_self_written = |obj: usize, idx: u32| {
            matches!(
                self_written_globals,
                WrittenGlobals::Slots(slots) if slots.contains(&(obj, idx))
            )
        };
        if let Some((access, _)) = function.global_primitive_const(cache)
            && !skip_const_globals.contains(&(access.object, access.field.index))
            && !is_self_written(access.object, access.field.index)
        {
            return true;
        }
        if let Some((access, Some(_))) = function.global_slot_with_snapshot(cache)
            && !skip_const_globals.contains(&(access.object, access.field.index))
            && !is_self_written(access.object, access.field.index)
        {
            return true;
        }
        false
    };
    // Collect virtual object IDs whose fields may be read back without first
    // materializing (via `Step::Load`, passing as a virtual input to an inlined
    // call, returning via `return_virtual`, or copying into another read virtual
    // on a CFG edge). A transient shared load may only be stored into a non-read
    // virtual when `can_cross_backedge` holds, ensuring its owner stays alive
    // and unmutated until any later materialization clones every field.
    let mut virtual_read_ids: FxHashSet<u32> = FxHashSet::default();
    for vobj in input_virtuals.iter().flatten() {
        virtual_read_ids.insert(vobj.id);
    }
    if let Some(vobj) = return_virtual {
        virtual_read_ids.insert(vobj.id);
    }
    if !virtuals.is_empty() {
        for (idx, op) in ops.iter().enumerate() {
            match op.step {
                Step::Load(_, src, _) => {
                    if let Some(vobj) = virtuals.get(&classes.register(idx, src)) {
                        virtual_read_ids.insert(vobj.id);
                    }
                }
                Step::Call(argc) => {
                    let can_virtual_input_call = selected.calls.get(&op.pc).is_some_and(|site| {
                        !site.boundary
                            && site.fn_call.is_none()
                            && !site.targets.is_empty()
                            && site.targets.iter().all(|t| matches!(t, Call::Inline(..)))
                    });
                    if can_virtual_input_call && op.depth >= argc + 2 {
                        let first = op.depth - argc - 2;
                        for slot in first..op.depth {
                            if let Some(vobj) = virtuals.get(&classes.operand(idx, slot)) {
                                virtual_read_ids.insert(vobj.id);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for actions in virtual_edges.values() {
                for action in actions {
                    if let &VirtualEdgeAction::Copy { src, dst } = action
                        && let Some(dst_vobj) = virtuals.get(&dst)
                        && virtual_read_ids.contains(&dst_vobj.id)
                        && let Some(src_vobj) = virtuals.get(&src)
                        && virtual_read_ids.insert(src_vobj.id)
                    {
                        changed = true;
                    }
                }
            }
        }
    }
    let ic_table = &code.ic;
    let mut seen = vec![(0_u64, 0_u64, false); len];
    let mut worklist = Vec::new();
    let mut check_transient = |start_idx: usize,
                               dst: u32,
                               kind: TransientKind<'_>,
                               can_cross_gc: bool,
                               rooted_across_backedge: bool,
                               stable_across_frame: bool,
                               can_cross_backedge: bool|
     -> bool {
        let Ok(next_idx) = ops.binary_search_by_key(&ops[start_idx].next, |o| o.pc) else {
            return false;
        };
        seen.fill((0, 0, false));
        worklist.clear();
        let initial_reg = (1_u64 << dst) & ops[next_idx].live;
        if initial_reg != 0 {
            seen[next_idx] = (initial_reg, 0, false);
            worklist.push((next_idx, initial_reg, 0_u64, false));
        }
        let mut transient = true;
        while let Some((idx, mut reg_mask, mut stack_mask, mut acc)) = worklist.pop() {
            let op = &ops[idx];
            match op.step {
                Step::Primitive(Primitive::Move(move_dst, move_src)) => {
                    let dst_m = 1_u64 << u32::from(move_dst);
                    let src_m = 1_u64 << u32::from(move_src);
                    if reg_mask & src_m != 0 {
                        reg_mask |= dst_m;
                    } else {
                        reg_mask &= !dst_m;
                    }
                }
                Step::Push(src) => {
                    if op.depth >= 64 {
                        transient = false;
                        break;
                    }
                    let bit = 1_u64 << op.depth;
                    if reg_mask & (1_u64 << u32::from(src)) != 0 {
                        stack_mask |= bit;
                    } else {
                        stack_mask &= !bit;
                    }
                }
                Step::Pop(maybe_dst) => {
                    let Some(top) = op.depth.checked_sub(1) else {
                        transient = false;
                        break;
                    };
                    if top >= 64 {
                        transient = false;
                        break;
                    }
                    let bit = 1_u64 << top;
                    let popped = stack_mask & bit != 0;
                    stack_mask &= !bit;
                    if let Some(dst) = maybe_dst {
                        let dst_m = 1_u64 << u32::from(dst);
                        if popped {
                            reg_mask |= dst_m;
                        } else {
                            reg_mask &= !dst_m;
                        }
                    }
                }
                Step::Accumulator(src) => {
                    acc = reg_mask & (1_u64 << u32::from(src)) != 0;
                }
                Step::FromAccumulator(dst) => {
                    let dst_m = 1_u64 << u32::from(dst);
                    if acc {
                        reg_mask |= dst_m;
                    } else {
                        reg_mask &= !dst_m;
                    }
                }
                Step::Call(argc) => {
                    if !selected.intrinsics.contains_key(&op.pc)
                        && !selected.calls.contains_key(&op.pc)
                        && !selected.boundary_calls.contains(&op.pc)
                    {
                        // Unreached call site always deopts directly to `miss`.
                        continue;
                    }
                    if op.depth >= 64 || op.depth < argc + 2 {
                        transient = false;
                        break;
                    }
                    let first = op.depth - argc - 2;
                    let pop_mask = ((1_u64 << (argc + 2)) - 1) << first;
                    let result_may_alias = if let Some((_, intr)) = selected.intrinsics.get(&op.pc)
                    {
                        if matches!(intr, Intrinsic::ArrayPush | Intrinsic::ArrayPop) {
                            if matches!(kind, TransientKind::Property(n) if n == &length_name) {
                                let next_live = ops
                                    .binary_search_by_key(&op.next, |o| o.pc)
                                    .ok()
                                    .map_or(u64::MAX, |n| ops[n].live);
                                if !acc
                                    && (stack_mask & !pop_mask) == 0
                                    && (reg_mask & next_live) == 0
                                {
                                    continue;
                                }
                                transient = false;
                                break;
                            }
                            false
                        } else if intr.mutates_arbitrary_objects() {
                            transient = false;
                            break;
                        } else if intr.may_allocate_gc() {
                            if !can_cross_gc {
                                transient = false;
                                break;
                            }
                            true
                        } else {
                            intr.result_may_alias()
                        }
                    } else if let Some(site) = selected.calls.get(&op.pc)
                        && !site.boundary
                        && !site.targets.is_empty()
                        && site.targets.iter().all(|target| match target {
                            Call::Inline(_, sub) => {
                                sub.preserves_shapes
                                    && !sub.materializes
                                    && (can_cross_gc || !sub.may_allocate_gc)
                                    && match kind {
                                        TransientKind::Captured(name) => {
                                            !sub.written_captured.contains(name)
                                        }
                                        TransientKind::Property(name) => {
                                            !sub.written_properties.contains(name)
                                        }
                                        TransientKind::Global(slot, name) => {
                                            !sub.written_globals.contains(slot)
                                                && !sub.written_properties.contains(name)
                                        }
                                    }
                            }
                            Call::SelfRecursive(_) => {
                                can_cross_gc
                                    && self_preserves_shapes
                                    && !self_materializes
                                    && match kind {
                                        TransientKind::Captured(name) => {
                                            !self_written_captured.contains(name)
                                        }
                                        TransientKind::Property(name) => {
                                            !self_written_properties.contains(name)
                                        }
                                        TransientKind::Global(slot, name) => {
                                            !self_written_globals.contains(slot)
                                                && !self_written_properties.contains(name)
                                        }
                                    }
                            }
                            Call::Native(_, _, materializes, shape_target, callee_no_gc) => {
                                (can_cross_gc || *callee_no_gc)
                                    && !materializes
                                    && shape_target.as_ref().is_some_and(|st| match kind {
                                        TransientKind::Captured(name) => {
                                            !st.written_captured.contains(name)
                                        }
                                        TransientKind::Property(name) => {
                                            !st.written_properties.contains(name)
                                        }
                                        TransientKind::Global(slot, name) => {
                                            !st.written_globals.contains(slot)
                                                && !st.written_properties.contains(name)
                                        }
                                    })
                            }
                            Call::NativeVmFrame(..) => false,
                        })
                    {
                        !types.call_result(op.pc).is_non_owning()
                    } else {
                        transient = false;
                        break;
                    };
                    let arg_mask = if selected
                        .calls
                        .get(&op.pc)
                        .is_some_and(|site| site.fn_call.is_some())
                    {
                        pop_mask & !((1_u64 << first) | (1_u64 << (first + 1)))
                    } else {
                        pop_mask & !(1_u64 << (first + 1))
                    };
                    let arg_tracked = stack_mask & arg_mask != 0;
                    if arg_tracked && self_tail_call_pcs.contains(&op.pc) {
                        transient = false;
                        break;
                    }
                    stack_mask &= !pop_mask;
                    if arg_tracked && result_may_alias {
                        stack_mask |= 1_u64 << first;
                    }
                    acc = false;
                }
                Step::Construct(argc) => {
                    if !selected.constructs.contains_key(&op.pc)
                        && !selected.boundary_calls.contains(&op.pc)
                    {
                        // Unreached construct site always deopts directly to `miss`.
                        continue;
                    }
                    if !can_cross_gc
                        || op.depth >= 64
                        || op.depth < argc + 2
                        || selected.boundary_calls.contains(&op.pc)
                    {
                        transient = false;
                        break;
                    }
                    let pure = match selected.constructs.get(&op.pc) {
                        Some(ConstructSite::Array { .. }) => true,
                        Some(ConstructSite::Ordinary(site)) => {
                            let returns_non_object = match &site.target {
                                Call::Inline(ctor_fn, _) | Call::Native(ctor_fn, ..) => ctor_fn
                                    .plan
                                    .final_shape_init
                                    .as_ref()
                                    .is_some_and(|init| init.returns_non_object),
                                _ => false,
                            };
                            site.pure
                                && (!site.returns_result || returns_non_object)
                                && match kind {
                                    TransientKind::Property(_) => true,
                                    TransientKind::Captured(name) => match &site.target {
                                        Call::Inline(_, ctor_sel) => {
                                            !ctor_sel.written_captured.contains(name)
                                        }
                                        Call::Native(_, _, _, Some(st), _) => {
                                            !st.written_captured.contains(name)
                                        }
                                        Call::SelfRecursive(_) => {
                                            !self_written_captured.contains(name)
                                        }
                                        _ => false,
                                    },
                                    TransientKind::Global(slot, name) => match &site.target {
                                        Call::Inline(_, ctor_sel) => {
                                            !ctor_sel.written_globals.contains(slot)
                                                && !ctor_sel
                                                    .written_properties_as_staged_ctor
                                                    .contains(name)
                                        }
                                        Call::Native(_, _, _, Some(st), _) => {
                                            !st.written_globals.contains(slot)
                                                && !st.written_properties.contains(name)
                                        }
                                        Call::SelfRecursive(_) => {
                                            !self_written_globals.contains(slot)
                                                && !self_written_properties.contains(name)
                                        }
                                        _ => false,
                                    },
                                }
                        }
                        None => false,
                    };
                    if !pure {
                        transient = false;
                        break;
                    }
                    let first = op.depth - argc - 2;
                    let pop_mask = ((1_u64 << (argc + 2)) - 1) << first;
                    let arg_mask = pop_mask & !((1_u64 << first) | (1_u64 << (first + 1)));
                    if virtual_constructs.contains_key(&op.pc) && (stack_mask & arg_mask) != 0 {
                        let vclass = classes.result(idx, 0);
                        if !stable_across_frame
                            || virtuals
                                .get(&vclass)
                                .is_none_or(|vobj| virtual_read_ids.contains(&vobj.id))
                        {
                            transient = false;
                            break;
                        }
                    }
                    stack_mask &= !pop_mask;
                    acc = false;
                }
                Step::Store(obj, val, store_index) => {
                    if selected.accessor_boundaries.contains(&op.pc) {
                        transient = false;
                        break;
                    }
                    if let Some(vobj) = virtuals.get(&classes.register(idx, obj)) {
                        if (reg_mask & (1_u64 << u32::from(val))) != 0
                            && (!stable_across_frame || virtual_read_ids.contains(&vobj.id))
                        {
                            transient = false;
                            break;
                        }
                        reg_mask &= !op.writes;
                    } else if allow_speculate_ic
                        && is_speculative_store_ic(ic_fallback_sites, function, op.pc, store_index)
                        && match kind {
                            TransientKind::Captured(_) => true,
                            TransientKind::Property(check_name) => {
                                transient_check_name(&ic_table[store_index].name, &length_name)
                                    != check_name
                            }
                            TransientKind::Global(_, global_name) => {
                                &ic_table[store_index].name != global_name
                            }
                        }
                    {
                        // A speculative own-slot store cannot change shapes,
                        // reallocate storage, invoke setters, or overwrite a
                        // captured binding or different property/global slot.
                        reg_mask &= !op.writes;
                    } else {
                        if acc || stack_mask != 0 {
                            transient = false;
                            break;
                        }
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if reg_mask & next_live != 0 {
                            transient = false;
                            break;
                        }
                        continue;
                    }
                }
                Step::StoreIndexed(..) => {
                    if matches!(kind, TransientKind::Property(n) if n == &length_name) {
                        if acc || stack_mask != 0 {
                            transient = false;
                            break;
                        }
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if reg_mask & next_live != 0 {
                            transient = false;
                            break;
                        }
                        continue;
                    }
                    reg_mask &= !op.writes;
                }
                Step::StoreCaptured(_, write_binding) => {
                    if matches!(kind, TransientKind::Captured(name) if code.bindings[write_binding].name() == name)
                    {
                        if acc || stack_mask != 0 {
                            transient = false;
                            break;
                        }
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if reg_mask & next_live != 0 {
                            transient = false;
                            break;
                        }
                        continue;
                    }
                    reg_mask &= !op.writes;
                }
                Step::StoreCapturedGlobal(_, BindingRef::Captured { binding_index }) => {
                    if matches!(kind, TransientKind::Captured(name) if code.bindings[binding_index as usize].name() == name)
                    {
                        if acc || stack_mask != 0 {
                            transient = false;
                            break;
                        }
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if reg_mask & next_live != 0 {
                            transient = false;
                            break;
                        }
                        continue;
                    }
                    reg_mask &= !op.writes;
                }
                Step::StoreGlobal(_, _, cache) => {
                    let may_clobber = match kind {
                        TransientKind::Property(_) => false,
                        TransientKind::Captured(_) => {
                            cache.is_none_or(|c| function.global_writable_slot(c).is_none())
                        }
                        TransientKind::Global(target_slot, _) => {
                            let spec_disjoint = allow_speculate_ic
                                && !ic_fallback_sites.contains(&(code.debug_id, op.pc))
                                && cache
                                    .and_then(|c| function.global_writable_slot(c))
                                    .is_some_and(|a| (a.object, a.field.index) != target_slot);
                            !spec_disjoint
                        }
                    };
                    if may_clobber {
                        if acc || stack_mask != 0 {
                            transient = false;
                            break;
                        }
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if reg_mask & next_live != 0 {
                            transient = false;
                            break;
                        }
                        continue;
                    }
                    reg_mask &= !op.writes;
                }
                Step::StoreCapturedGlobal(_, BindingRef::Global { ic_index }) => {
                    let may_clobber = match kind {
                        TransientKind::Property(_) => false,
                        TransientKind::Captured(_) => {
                            function.global_writable_slot(ic_index as usize).is_none()
                        }
                        TransientKind::Global(target_slot, _) => {
                            let spec_disjoint = allow_speculate_ic
                                && !ic_fallback_sites.contains(&(code.debug_id, op.pc))
                                && function
                                    .global_writable_slot(ic_index as usize)
                                    .is_some_and(|a| (a.object, a.field.index) != target_slot);
                            !spec_disjoint
                        }
                    };
                    if may_clobber {
                        if acc || stack_mask != 0 {
                            transient = false;
                            break;
                        }
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if reg_mask & next_live != 0 {
                            transient = false;
                            break;
                        }
                        continue;
                    }
                    reg_mask &= !op.writes;
                }
                Step::EmptyObject(_)
                | Step::NewArray(_)
                | Step::NewI32Array(..)
                | Step::ConcatRange(..)
                | Step::CoerceToString(..)
                | Step::Concat3(..) => {
                    if !can_cross_gc {
                        transient = false;
                        break;
                    }
                    reg_mask &= !op.writes;
                }
                Step::LoopIteration => {
                    if !can_cross_backedge {
                        transient = false;
                        break;
                    }
                }
                Step::Return => {
                    if acc {
                        if let TransientKind::Property(check_name) = kind
                            && rooted_across_backedge
                            && return_transient.is_some_and(|mutated| !mutated.contains(check_name))
                        {
                            continue;
                        }
                        transient = false;
                        break;
                    }
                    continue;
                }
                Step::ForOfInit(src) => {
                    if (reg_mask & (1_u64 << u32::from(src))) != 0 {
                        transient = false;
                        break;
                    }
                    reg_mask &= !op.writes;
                }
                Step::Load(_, _, _) if selected.accessor_boundaries.contains(&op.pc) => {
                    transient = false;
                    break;
                }
                Step::CaptureGlobalLocator(..)
                | Step::CaptureCapturedLocator(..)
                | Step::Load(_, _, _)
                | Step::Length(_, _, _)
                | Step::GetPrivate(_, _, _)
                | Step::SetPrivate(_, _, _)
                | Step::InPrivate(_, _, _)
                | Step::ForOfNext
                | Step::ForOfDone(_)
                | Step::ForOfValue(_)
                | Step::ForOfReturn(..)
                | Step::LoadIndexed(..)
                | Step::Global(_, _, _)
                | Step::Captured(_, _)
                | Step::Literal(_, _)
                | Step::This(_)
                | Step::LexicalThis(_)
                | Step::Argument(_, _)
                | Step::PopBinding
                | Step::CheckReturn
                | Step::TypeOf(_)
                | Step::InstanceOf(_, _, _)
                | Step::Remainder(_, _, _)
                | Step::Power(_, _, _)
                | Step::Equal(_, _, _, _, _)
                | Step::CaseBranch(_, _)
                | Step::Not(_)
                | Step::Negate(_)
                | Step::Int32(_, _)
                | Step::Primitive(_)
                | Step::Jump => {
                    reg_mask &= !op.writes;
                }
                _ => {
                    transient = false;
                    break;
                }
            }
            if reg_mask == 0 && stack_mask == 0 && !acc {
                continue;
            }
            if let Some(target_pc) = op.target {
                if target_pc <= op.pc && (!can_cross_backedge || stack_mask != 0 || acc) {
                    transient = false;
                    break;
                }
                if let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc) {
                    let t_depth = ops[t_idx].depth;
                    let t_stack_mask = if t_depth >= 64 {
                        stack_mask
                    } else {
                        stack_mask & ((1_u64 << t_depth) - 1)
                    };
                    let next_reg = reg_mask & ops[t_idx].live;
                    let (sr, ss, sa) = &mut seen[t_idx];
                    if (next_reg & !*sr) != 0 || (t_stack_mask & !*ss) != 0 || (acc && !*sa) {
                        *sr |= next_reg;
                        *ss |= t_stack_mask;
                        *sa |= acc;
                        worklist.push((t_idx, *sr, *ss, *sa));
                    }
                } else {
                    transient = false;
                    break;
                }
            }
            if op.step.falls_through() {
                if let Ok(n_idx) = ops.binary_search_by_key(&op.next, |o| o.pc) {
                    let n_depth = ops[n_idx].depth;
                    let n_stack_mask = if n_depth >= 64 {
                        stack_mask
                    } else {
                        stack_mask & ((1_u64 << n_depth) - 1)
                    };
                    let next_reg = reg_mask & ops[n_idx].live;
                    let (sr, ss, sa) = &mut seen[n_idx];
                    if (next_reg & !*sr) != 0 || (n_stack_mask & !*ss) != 0 || (acc && !*sa) {
                        *sr |= next_reg;
                        *ss |= n_stack_mask;
                        *sa |= acc;
                        worklist.push((n_idx, *sr, *ss, *sa));
                    }
                } else {
                    transient = false;
                    break;
                }
            }
        }
        transient
    };

    // Pass 1: Identify transient mutable global loads before `unstable`
    // propagation so any downstream property loads treat transient globals as
    // unrooted receivers.
    let mut result = FxHashSet::default();
    for (start_idx, start_op) in ops.iter().enumerate() {
        let (Step::Global(dst, _, Some(cache))
        | Step::CaptureGlobalLocator(Some(dst), _, Some(cache))) = start_op.step
        else {
            continue;
        };
        let pc = start_op.pc;
        if function.plan.transient_loads.contains(&pc) || is_const_global(cache) {
            continue;
        }
        let Some(access) = function.global_slot(cache) else {
            continue;
        };
        let global_slot = (access.object, access.field.index);
        let global_name = &ic_table[cache].name;
        let stable_across_frame = frame_preserves_shapes
            && !selected.written_globals.contains(global_slot)
            && !selected.written_properties.contains(global_name);
        if check_transient(
            start_idx,
            u32::from(dst),
            TransientKind::Global(global_slot, global_name),
            true,
            true,
            stable_across_frame,
            frame_preserves_shapes,
        ) {
            result.insert(pc);
        }
    }

    // Pass 2: Forward dataflow:
    // - `unstable`: values that may hold an unrooted transient pointer into a
    //   mutable global/captured/unique slot or virtual object (cannot be used as
    //   a receiver for a transient shared load).
    // - `unrooted_mutable`: values that may be an unrooted transient pointer into
    //   a shared-shape or dense-array slot whose property is mutated in this
    //   frame (or returned transiently from an inlined callee). Loads from such
    //   a receiver are sound only while no GC allocation or backedge runs.
    // - `loop_local`: values allocated/rooted in the current function frame
    //   (cannot stay transient across a loop backedge because
    //   `compact_loop_roots` may drop any root pushed since function entry).
    let mut unstable = vec![(0_u64, 0_u64, false); len];
    let mut unrooted_mutable = vec![(0_u64, 0_u64, false); len];
    let mut loop_local = vec![(0_u64, 0_u64, false); len];
    let mut visited = vec![false; len];
    visited[0] = true;
    let mut uwork = vec![0usize];
    while let Some(idx) = uwork.pop() {
        let op = &ops[idx];
        let (mut ureg, mut ustack, mut uacc) = unstable[idx];
        let (mut mreg, mut mstack, mut macc) = unrooted_mutable[idx];
        let (mut lreg, mut lstack_m, mut lacc) = loop_local[idx];
        match op.step {
            Step::This(dst) => {
                let dst_m = 1_u64 << u32::from(dst);
                if input_virtuals.first().is_some_and(Option::is_some) {
                    ureg |= dst_m;
                    mreg |= dst_m;
                    lreg |= dst_m;
                } else {
                    ureg &= !dst_m;
                    mreg &= !dst_m;
                    lreg &= !dst_m;
                }
            }
            Step::Argument(dst, arg) => {
                let dst_m = 1_u64 << u32::from(dst);
                if input_virtuals.get(arg + 2).is_some_and(Option::is_some) {
                    ureg |= dst_m;
                    mreg |= dst_m;
                    lreg |= dst_m;
                } else {
                    ureg &= !dst_m;
                    mreg &= !dst_m;
                    lreg &= !dst_m;
                }
            }
            Step::Global(dst, _, cache) | Step::CaptureGlobalLocator(Some(dst), _, cache) => {
                let dst_m = 1_u64 << u32::from(dst);
                if cache.is_some_and(is_const_global) {
                    // Const-snapshot globals are permanently rooted in `dependencies.global_values`
                    // (or immediate primitives) and never use transient unrooted pointers.
                    ureg &= !dst_m;
                    mreg &= !dst_m;
                    lreg &= !dst_m;
                } else if function.plan.transient_loads.contains(&op.pc) || result.contains(&op.pc)
                {
                    ureg |= dst_m;
                    mreg |= dst_m;
                    lreg &= !dst_m;
                } else {
                    ureg &= !dst_m;
                    mreg &= !dst_m;
                    lreg |= dst_m;
                }
            }
            Step::Captured(dst, binding) => {
                let dst_m = 1_u64 << u32::from(dst);
                if function.plan.is_outer_captured(code, binding) {
                    if frame_preserves_shapes
                        && !selected
                            .written_captured
                            .contains(code.bindings[binding].name())
                    {
                        // Outer captured slot is rooted by `frame.inputs[1]` and never
                        // overwritten anywhere in this frame.
                        ureg &= !dst_m;
                        mreg &= !dst_m;
                        lreg &= !dst_m;
                    } else {
                        // May be emitted transiently while also mutated later in the frame.
                        ureg |= dst_m;
                        mreg |= dst_m;
                        lreg |= dst_m;
                    }
                } else {
                    let is_transient = function.plan.transient_loads.contains(&op.pc)
                        || function.plan.store_transient_loads.contains(&op.pc);
                    if is_transient {
                        ureg |= dst_m;
                        mreg |= dst_m;
                        lreg &= !dst_m;
                    } else {
                        ureg &= !dst_m;
                        mreg &= !dst_m;
                        lreg |= dst_m;
                    }
                }
            }
            Step::LoadIndexed(dst, arr, _, _) => {
                let dst_m = 1_u64 << u32::from(dst);
                let arr_m = 1_u64 << u32::from(arr);
                let is_transient = function.plan.transient_loads.contains(&op.pc)
                    || function.plan.store_transient_loads.contains(&op.pc);
                if is_transient || !frame_preserves_shapes || (ureg & arr_m) != 0 {
                    ureg |= dst_m;
                    mreg |= dst_m;
                    lreg |= dst_m;
                } else {
                    ureg &= !dst_m;
                    if (mreg & arr_m) != 0 || selected.written_properties.contains(&length_name) {
                        mreg |= dst_m;
                    } else {
                        mreg &= !dst_m;
                    }
                    if (lreg & arr_m) != 0 || selected.written_properties.contains(&length_name) {
                        lreg |= dst_m;
                    } else {
                        lreg &= !dst_m;
                    }
                }
            }
            Step::Load(dst, src, index) => {
                let dst_m = 1_u64 << u32::from(dst);
                let src_m = 1_u64 << u32::from(src);
                let src_virtual = virtuals.contains_key(&classes.register(idx, src));
                let maybe_unique_transient = (function.plan.transient_loads.contains(&op.pc)
                    || function.plan.store_transient_loads.contains(&op.pc))
                    && {
                        let ic = &ic_table[index];
                        ic.native_own_snapshots().is_empty()
                            && ic.native_inherited_slots().is_empty()
                    };
                let check = transient_check_name(&ic_table[index].name, &length_name);
                let prop_written = selected.written_properties.contains(check);
                if src_virtual || maybe_unique_transient || (ureg & src_m) != 0 {
                    ureg |= dst_m;
                    mreg |= dst_m;
                } else {
                    ureg &= !dst_m;
                    if (mreg & src_m) != 0 || prop_written {
                        mreg |= dst_m;
                    } else {
                        mreg &= !dst_m;
                    }
                }
                if !src_virtual && ((lreg & src_m) != 0 || prop_written) {
                    lreg |= dst_m;
                } else {
                    lreg &= !dst_m;
                }
            }
            Step::Primitive(Primitive::Move(dst, src)) => {
                let dst_m = 1_u64 << u32::from(dst);
                let src_m = 1_u64 << u32::from(src);
                if ureg & src_m != 0 {
                    ureg |= dst_m;
                } else {
                    ureg &= !dst_m;
                }
                if mreg & src_m != 0 {
                    mreg |= dst_m;
                } else {
                    mreg &= !dst_m;
                }
                if lreg & src_m != 0 {
                    lreg |= dst_m;
                } else {
                    lreg &= !dst_m;
                }
            }
            Step::Push(src) => {
                if op.depth < 64 {
                    let bit = 1_u64 << op.depth;
                    let src_m = 1_u64 << u32::from(src);
                    if ureg & src_m != 0 {
                        ustack |= bit;
                    } else {
                        ustack &= !bit;
                    }
                    if mreg & src_m != 0 {
                        mstack |= bit;
                    } else {
                        mstack &= !bit;
                    }
                    if lreg & src_m != 0 {
                        lstack_m |= bit;
                    } else {
                        lstack_m &= !bit;
                    }
                }
            }
            Step::Pop(maybe_dst) => {
                let popped_u = op
                    .depth
                    .checked_sub(1)
                    .is_none_or(|top| top >= 64 || (ustack & (1_u64 << top)) != 0);
                let popped_m = op
                    .depth
                    .checked_sub(1)
                    .is_none_or(|top| top >= 64 || (mstack & (1_u64 << top)) != 0);
                let popped_l = op
                    .depth
                    .checked_sub(1)
                    .is_none_or(|top| top >= 64 || (lstack_m & (1_u64 << top)) != 0);
                if let Some(top) = op.depth.checked_sub(1)
                    && top < 64
                {
                    let bit = 1_u64 << top;
                    ustack &= !bit;
                    mstack &= !bit;
                    lstack_m &= !bit;
                }
                if let Some(dst) = maybe_dst {
                    let dst_m = 1_u64 << u32::from(dst);
                    if popped_u {
                        ureg |= dst_m;
                    } else {
                        ureg &= !dst_m;
                    }
                    if popped_m {
                        mreg |= dst_m;
                    } else {
                        mreg &= !dst_m;
                    }
                    if popped_l {
                        lreg |= dst_m;
                    } else {
                        lreg &= !dst_m;
                    }
                }
            }
            Step::Accumulator(src) => {
                let src_m = 1_u64 << u32::from(src);
                uacc = ureg & src_m != 0;
                macc = mreg & src_m != 0;
                lacc = lreg & src_m != 0;
            }
            Step::FromAccumulator(dst) => {
                let dst_m = 1_u64 << u32::from(dst);
                if uacc {
                    ureg |= dst_m;
                } else {
                    ureg &= !dst_m;
                }
                if macc {
                    mreg |= dst_m;
                } else {
                    mreg &= !dst_m;
                }
                if lacc {
                    lreg |= dst_m;
                } else {
                    lreg &= !dst_m;
                }
            }
            Step::Call(argc) => {
                if op.depth < 64 && op.depth >= argc + 2 {
                    let first = op.depth - argc - 2;
                    let pop_mask = ((1_u64 << (argc + 2)) - 1) << first;
                    let is_fn_call = selected
                        .calls
                        .get(&op.pc)
                        .is_some_and(|site| site.fn_call.is_some());
                    let mut arg_mask = pop_mask & !(1_u64 << (first + 1));
                    if is_fn_call {
                        arg_mask &= !(1_u64 << first);
                    }
                    let non_owning = types.call_result(op.pc).is_non_owning();
                    let any_unstable = !non_owning
                        && (ustack & arg_mask != 0
                            || virtuals.contains_key(&classes.result(idx, 0)));
                    let any_mutable = !non_owning
                        && (any_unstable
                            || mstack & arg_mask != 0
                            || return_transient_calls.contains_key(&op.pc));
                    ustack &= !pop_mask;
                    mstack &= !pop_mask;
                    lstack_m &= !pop_mask;
                    if any_unstable {
                        ustack |= 1_u64 << first;
                    }
                    if any_mutable {
                        mstack |= 1_u64 << first;
                    }
                    if !non_owning {
                        lstack_m |= 1_u64 << first;
                    }
                } else {
                    ustack = u64::MAX;
                    mstack = u64::MAX;
                    lstack_m = u64::MAX;
                }
                uacc = false;
                macc = false;
                lacc = false;
            }
            Step::Construct(argc) => {
                if op.depth < 64 && op.depth >= argc + 2 {
                    let first = op.depth - argc - 2;
                    let pop_mask = ((1_u64 << (argc + 2)) - 1) << first;
                    let is_virtual = virtual_constructs.contains_key(&op.pc)
                        || virtuals.contains_key(&classes.result(idx, 0));
                    ustack &= !pop_mask;
                    mstack &= !pop_mask;
                    lstack_m &= !pop_mask;
                    if is_virtual {
                        ustack |= 1_u64 << first;
                        mstack |= 1_u64 << first;
                    }
                    lstack_m |= 1_u64 << first;
                } else {
                    ustack = u64::MAX;
                    mstack = u64::MAX;
                    lstack_m = u64::MAX;
                }
                uacc = false;
                macc = false;
                lacc = false;
            }
            Step::EmptyObject(dst) | Step::NewArray(dst) | Step::NewI32Array(dst, _, _) => {
                let dst_m = 1_u64 << u32::from(dst);
                if virtuals.contains_key(&classes.result(idx, 0)) {
                    ureg |= dst_m;
                    mreg |= dst_m;
                } else {
                    ureg &= !dst_m;
                    mreg &= !dst_m;
                }
                lreg |= dst_m;
            }
            Step::ConcatRange(..) | Step::CoerceToString(..) | Step::Concat3(..) => {
                ureg &= !op.writes;
                mreg &= !op.writes;
                lreg |= op.writes;
            }
            _ => {
                ureg &= !op.writes;
                mreg &= !op.writes;
                lreg &= !op.writes;
            }
        }
        let mut push_succ = |succ_pc: u32| {
            if let Ok(s_idx) = ops.binary_search_by_key(&succ_pc, |o| o.pc) {
                let s_depth = ops[s_idx].depth;
                let s_mask = if s_depth >= 64 {
                    u64::MAX
                } else {
                    (1_u64 << s_depth) - 1
                };
                let next_ustack = ustack & s_mask;
                let next_mutable_stack = mstack & s_mask;
                let next_loop_stack = lstack_m & s_mask;
                let next_ureg = ureg & ops[s_idx].live;
                let next_mutable_reg = mreg & ops[s_idx].live;
                let next_loop_reg = lreg & ops[s_idx].live;
                let (ur, us, ua) = &mut unstable[s_idx];
                let (mr, ms, ma) = &mut unrooted_mutable[s_idx];
                let (lr, ls, la) = &mut loop_local[s_idx];
                if !visited[s_idx]
                    || (next_ureg & !*ur) != 0
                    || (next_ustack & !*us) != 0
                    || (uacc && !*ua)
                    || (next_mutable_reg & !*mr) != 0
                    || (next_mutable_stack & !*ms) != 0
                    || (macc && !*ma)
                    || (next_loop_reg & !*lr) != 0
                    || (next_loop_stack & !*ls) != 0
                    || (lacc && !*la)
                {
                    visited[s_idx] = true;
                    *ur |= next_ureg;
                    *us |= next_ustack;
                    *ua |= uacc;
                    *mr |= next_mutable_reg;
                    *ms |= next_mutable_stack;
                    *ma |= macc;
                    *lr |= next_loop_reg;
                    *ls |= next_loop_stack;
                    *la |= lacc;
                    uwork.push(s_idx);
                }
            }
        };
        if let Some(target_pc) = op.target {
            push_succ(target_pc);
        }
        if op.step.falls_through() {
            push_succ(op.next);
        }
    }

    // Pass 3: Check property, indexed, and outer-captured loads.
    for start_idx in 0..len {
        let (
            dst,
            kind,
            can_cross_gc,
            rooted_across_backedge,
            stable_across_frame,
            can_cross_backedge,
        ) = match ops[start_idx].step {
            Step::Load(dst, src, load_index) => {
                if virtuals.contains_key(&classes.register(start_idx, src)) {
                    continue;
                }
                let src_m = 1_u64 << u32::from(src);
                if !visited[start_idx] || (unstable[start_idx].0 & src_m) != 0 {
                    continue;
                }
                let check_name = transient_check_name(&ic_table[load_index].name, &length_name);
                let can_cross_gc = (unrooted_mutable[start_idx].0 & src_m) == 0;
                let rooted_across_backedge = can_cross_gc && (loop_local[start_idx].0 & src_m) == 0;
                let stable_across_frame = frame_preserves_shapes
                    && rooted_across_backedge
                    && !selected.written_properties.contains(check_name);
                let can_cross_backedge =
                    frame_preserves_shapes && (rooted_across_backedge || !selected.may_allocate_gc);
                (
                    dst,
                    TransientKind::Property(check_name),
                    can_cross_gc,
                    rooted_across_backedge,
                    stable_across_frame,
                    can_cross_backedge,
                )
            }
            Step::LoadIndexed(dst, arr, _, _) => {
                let src_m = 1_u64 << u32::from(arr);
                if !visited[start_idx] || (unstable[start_idx].0 & src_m) != 0 {
                    continue;
                }
                let can_cross_gc = (unrooted_mutable[start_idx].0 & src_m) == 0;
                let rooted_across_backedge = can_cross_gc && (loop_local[start_idx].0 & src_m) == 0;
                let stable_across_frame = frame_preserves_shapes
                    && rooted_across_backedge
                    && !selected.written_properties.contains(&length_name);
                let can_cross_backedge =
                    frame_preserves_shapes && (rooted_across_backedge || !selected.may_allocate_gc);
                (
                    dst,
                    TransientKind::Property(&length_name),
                    can_cross_gc,
                    rooted_across_backedge,
                    stable_across_frame,
                    can_cross_backedge,
                )
            }
            Step::Captured(dst, binding) => {
                if !visited[start_idx] || !function.plan.is_outer_captured(code, binding) {
                    continue;
                }
                let check_name = code.bindings[binding].name();
                let stable_across_frame =
                    frame_preserves_shapes && !selected.written_captured.contains(check_name);
                (
                    dst,
                    TransientKind::Captured(check_name),
                    true,
                    true,
                    stable_across_frame,
                    frame_preserves_shapes,
                )
            }
            _ => continue,
        };
        let pc = ops[start_idx].pc;
        if function.plan.transient_loads.contains(&pc) {
            continue;
        }
        if check_transient(
            start_idx,
            u32::from(dst),
            kind,
            can_cross_gc,
            rooted_across_backedge,
            stable_across_frame,
            can_cross_backedge,
        ) {
            result.insert(pc);
        }
    }
    result
}

/// Identifies `Step::Load`, `Step::LoadIndexed`, `Step::Global`,
/// `Step::CaptureGlobalLocator`, and `Step::Captured` PCs — plus inlined
/// GC-free `Step::Call` PCs — in an allocating frame whose loaded/returned
/// value never reaches a GC allocation, virtual-object store, or disallowed
/// `Step::Return`.
///
/// For these loads and calls, `JsObject` values can safely skip `borrow_object`
/// rooting (`owner = 0`) while non-object owning values still clone via the cold
/// path.
#[allow(clippy::too_many_arguments)]
fn op_is_gc_free_base(
    function: &Function,
    selected: &Selected,
    op: &Operation,
    ic_fallback_sites: &FxHashSet<(u64, u32)>,
    allow_speculate_ic: bool,
) -> bool {
    if selected.accessor_boundaries.contains(&op.pc) {
        return false;
    }
    match op.step {
        Step::Construct(_) => {
            !selected.constructs.contains_key(&op.pc) && !selected.boundary_calls.contains(&op.pc)
        }
        Step::Call(_) => {
            if !selected.intrinsics.contains_key(&op.pc)
                && !selected.calls.contains_key(&op.pc)
                && !selected.boundary_calls.contains(&op.pc)
                && !selected.virtual_closures.contains_key(&op.pc)
                && !selected.vclosure_tail_calls.contains_key(&op.pc)
            {
                return true;
            }
            if let Some((_, intr)) = selected.intrinsics.get(&op.pc) {
                return !intr.may_allocate_gc();
            }
            if let Some(site) = selected.calls.get(&op.pc) {
                return !site.boundary
                    && !site.targets.is_empty()
                    && site.targets.iter().all(|target| {
                        matches!(target, Call::Inline(_, sub) if !sub.may_allocate_gc)
                            || matches!(target, Call::Native(_, _, _, _, true))
                    });
            }
            false
        }
        Step::Store(_, _, index) => {
            allow_speculate_ic
                && is_speculative_store_ic(ic_fallback_sites, function, op.pc, index)
                && function.code().ic[index]
                    .native_write_transitions()
                    .is_empty()
        }
        Step::EmptyObject(..)
        | Step::NewArray(..)
        | Step::NewI32Array(..)
        | Step::ConcatRange(..)
        | Step::CoerceToString(..)
        | Step::Concat3(..)
        | Step::GetFunction(..)
        | Step::Interpret
        | Step::DefineOwnProperty(..)
        | Step::PushArray(..)
        | Step::DefVar(..)
        | Step::DefInitVar(..)
        | Step::PutLexical(..) => false,
        _ => true,
    }
}

fn ctor_is_gc_free(
    site: &OrdinaryConstructSite,
    ignored_array_pc: Option<u32>,
    ic_fallback_sites: &FxHashSet<(u64, u32)>,
    allow_speculate_ic: bool,
) -> bool {
    let Call::Inline(ctor_fn, ctor_sel) = &site.target else {
        return false;
    };
    if !ctor_sel.may_allocate_gc {
        return true;
    }
    if ctor_sel.materializes
        || ctor_fn.plan.needs_vm_frame
        || !ctor_sel.virtual_closures.is_empty()
        || !plan_opaque_pcs(ctor_fn, ctor_sel).is_empty()
    {
        return false;
    }
    let Some(init) = ctor_fn.plan.final_shape_init.as_ref() else {
        return false;
    };
    for op in &ctor_fn.plan.operations {
        if ignored_array_pc == Some(op.pc) || init.pc_to_slot.contains_key(&op.pc) {
            continue;
        }
        if !op_is_gc_free_base(ctor_fn, ctor_sel, op, ic_fallback_sites, allow_speculate_ic) {
            return false;
        }
    }
    true
}

fn callee_no_gc_with_return_virtual(
    callee: &Function,
    callee_sel: &Selected,
    vobj: &VirtualObject,
    ic_fallback_sites: &FxHashSet<(u64, u32)>,
    allow_speculate_ic: bool,
    depth: u8,
) -> bool {
    if !callee_sel.may_allocate_gc {
        return true;
    }
    if depth > 2
        || callee_sel.materializes
        || callee.plan.needs_vm_frame
        || !callee_sel.virtual_closures.is_empty()
    {
        return false;
    }
    let opaque = plan_opaque_pcs(callee, callee_sel);
    if !opaque.is_empty() {
        return false;
    }
    let classes = callee.plan.value_classes(callee.key.arguments + 2, &opaque);
    let mut ret_class: Option<u32> = None;
    for (idx, op) in callee.plan.operations.iter().enumerate() {
        if matches!(op.step, Step::Return) {
            let cls = classes.accumulator(idx);
            if cls == 0 {
                return false;
            }
            match ret_class {
                None => ret_class = Some(cls),
                Some(prev) if prev == cls => {}
                Some(_) => return false,
            }
        }
    }
    let Some(ret_class) = ret_class else {
        return false;
    };
    let Some(ClassOrigin::Result(src_idx)) = classes.origin(ret_class) else {
        return false;
    };
    let src_op = &callee.plan.operations[src_idx];
    let origin_gc_free = match src_op.step {
        Step::Construct(_) => {
            let Some(ConstructSite::Ordinary(site)) = callee_sel.constructs.get(&src_op.pc) else {
                return false;
            };
            let ignored_arr = vobj
                .deferred_array
                .as_ref()
                .and_then(|_| detect_staged_deferred_array(site))
                .map(|spec| spec.array_pc);
            ctor_is_gc_free(site, ignored_arr, ic_fallback_sites, allow_speculate_ic)
        }
        Step::Call(_) => {
            let Some(site) = callee_sel.calls.get(&src_op.pc) else {
                return false;
            };
            if site.boundary || site.targets.len() != 1 {
                return false;
            }
            let Call::Inline(inner_fn, inner_sel) = &site.targets[0] else {
                return false;
            };
            callee_no_gc_with_return_virtual(
                inner_fn,
                inner_sel,
                vobj,
                ic_fallback_sites,
                allow_speculate_ic,
                depth + 1,
            )
        }
        _ => false,
    };
    if !origin_gc_free {
        return false;
    }
    for (idx, op) in callee.plan.operations.iter().enumerate() {
        if idx == src_idx {
            continue;
        }
        if let Step::Store(obj, _, _) = op.step
            && classes.register(idx, obj) == ret_class
        {
            continue;
        }
        if !op_is_gc_free_base(
            callee,
            callee_sel,
            op,
            ic_fallback_sites,
            allow_speculate_ic,
        ) {
            return false;
        }
    }
    true
}

/// Checks whether a root frame performs zero GC allocations once escape-analyzed
/// `VirtualObject`s and `VirtualArray`s are lowered (with no live materializations).
#[allow(clippy::too_many_arguments)]
pub(super) fn frame_has_no_gc_allocations(
    function: &Function,
    selected: &Selected,
    classes: &ValueClasses,
    virtuals: &FxHashMap<u32, VirtualObject>,
    virtual_constructs: &FxHashMap<u32, usize>,
    virtual_deferred_constructs: &FxHashMap<u32, (u32, usize, usize)>,
    virtual_deferred_arrays: &FxHashMap<u32, (u32, usize, Option<u64>, VirtualArray)>,
    virtual_array_creations: &FxHashMap<u32, (VirtualArray, Option<u64>)>,
    virtual_edges: &FxHashMap<(usize, u32), Vec<VirtualEdgeAction>>,
    opaque: &FxHashSet<u32>,
    ic_fallback_sites: &FxHashSet<(u64, u32)>,
    allow_speculate_ic: bool,
) -> bool {
    if selected.materializes
        || function.plan.needs_vm_frame
        || function.plan.lazy_vm_env
        || function.plan.has_virtual_arguments
        || !selected.virtual_closures.is_empty()
        || !opaque.is_empty()
        || !virtual_deferred_constructs.is_empty()
    {
        return false;
    }
    if virtuals
        .values()
        .any(|v| v.deferred.is_some() || v.states.is_some())
    {
        return false;
    }
    if virtual_edges
        .values()
        .flatten()
        .any(|a| matches!(a, VirtualEdgeAction::Materialize { .. }))
    {
        return false;
    }
    for (idx, op) in function.plan.operations.iter().enumerate() {
        if selected.accessor_boundaries.contains(&op.pc) {
            return false;
        }
        match op.step {
            Step::Return => {
                if virtuals.contains_key(&classes.accumulator(idx)) {
                    return false;
                }
            }
            Step::Construct(_) => {
                if virtual_array_creations.contains_key(&op.pc) {
                    continue;
                }
                if virtual_constructs.contains_key(&op.pc) {
                    let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                    else {
                        return false;
                    };
                    let ignored_arr = virtual_deferred_arrays.get(&op.pc).map(|&(pc, ..)| pc);
                    if !ctor_is_gc_free(site, ignored_arr, ic_fallback_sites, allow_speculate_ic) {
                        return false;
                    }
                    continue;
                }
                if !op_is_gc_free_base(
                    function,
                    selected,
                    op,
                    ic_fallback_sites,
                    allow_speculate_ic,
                ) {
                    return false;
                }
            }
            Step::NewArray(_) => {
                if !virtual_array_creations.contains_key(&op.pc) {
                    return false;
                }
            }
            Step::Store(obj, _, _) => {
                if virtuals.contains_key(&classes.register(idx, obj)) {
                    continue;
                }
                if !op_is_gc_free_base(
                    function,
                    selected,
                    op,
                    ic_fallback_sites,
                    allow_speculate_ic,
                ) {
                    return false;
                }
            }
            Step::Call(_) => {
                if let Some(site) = selected.calls.get(&op.pc) {
                    if site.boundary || site.targets.is_empty() {
                        return false;
                    }
                    let all_ok = site.targets.iter().all(|target| match target {
                        Call::Inline(_, sub) if !sub.may_allocate_gc => true,
                        Call::Inline(callee, sub) if site.targets.len() == 1 => {
                            virtuals.get(&classes.result(idx, 0)).is_some_and(|vobj| {
                                callee_no_gc_with_return_virtual(
                                    callee,
                                    sub,
                                    vobj,
                                    ic_fallback_sites,
                                    allow_speculate_ic,
                                    0,
                                )
                            })
                        }
                        Call::Native(_, _, _, _, true) | Call::SelfRecursive(_) => true,
                        _ => false,
                    });
                    if !all_ok {
                        return false;
                    }
                    continue;
                }
                if !op_is_gc_free_base(
                    function,
                    selected,
                    op,
                    ic_fallback_sites,
                    allow_speculate_ic,
                ) {
                    return false;
                }
            }
            _ => {
                if !op_is_gc_free_base(
                    function,
                    selected,
                    op,
                    ic_fallback_sites,
                    allow_speculate_ic,
                ) {
                    return false;
                }
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_frame_no_gc_object_loads(
    function: &Function,
    selected: &Selected,
    classes: &ValueClasses,
    types: &ValueTypes,
    virtuals: &FxHashMap<u32, VirtualObject>,
    virtual_constructs: &FxHashMap<u32, usize>,
    virtual_deferred_arrays: &FxHashMap<u32, (u32, usize, Option<u64>, VirtualArray)>,
    virtual_array_creations: &FxHashMap<u32, (VirtualArray, Option<u64>)>,
    virtual_edges: &FxHashMap<(usize, u32), Vec<VirtualEdgeAction>>,
    opaque: &FxHashSet<u32>,
    ic_fallback_sites: &FxHashSet<(u64, u32)>,
    allow_speculate_ic: bool,
    return_no_gc_object: bool,
) -> (FxHashSet<u32>, FxHashSet<u32>) {
    let ops = &function.plan.operations;
    let len = ops.len();
    if len == 0 {
        return (FxHashSet::default(), FxHashSet::default());
    }
    let edge_materializes = |idx: usize, succ_pc: u32| -> bool {
        virtual_edges.get(&(idx, succ_pc)).is_some_and(|actions| {
            actions
                .iter()
                .any(|a| matches!(a, VirtualEdgeAction::Materialize { .. }))
        })
    };
    let mut seen = vec![(0_u64, 0_u64, false); len];
    let mut worklist = Vec::new();
    let mut loads = FxHashSet::default();
    let mut calls = FxHashSet::default();
    for (start_idx, start_op) in ops.iter().enumerate() {
        let pc = start_op.pc;
        if opaque.contains(&pc) || edge_materializes(start_idx, start_op.next) {
            continue;
        }
        let Ok(next_idx) = ops.binary_search_by_key(&start_op.next, |o| o.pc) else {
            continue;
        };
        let (is_call, initial_reg, initial_stack) = match start_op.step {
            Step::Load(dst, recv, _) => {
                if selected.accessor_boundaries.contains(&pc)
                    || function.plan.transient_loads.contains(&pc)
                    || virtuals.contains_key(&classes.register(start_idx, recv))
                    || types.register(next_idx, dst).is_non_owning()
                {
                    continue;
                }
                (false, (1_u64 << u32::from(dst)) & ops[next_idx].live, 0_u64)
            }
            Step::LoadIndexed(dst, _, _, _)
            | Step::Global(dst, _, _)
            | Step::CaptureGlobalLocator(Some(dst), _, _)
            | Step::Captured(dst, _) => {
                if function.plan.transient_loads.contains(&pc)
                    || types.register(next_idx, dst).is_non_owning()
                {
                    continue;
                }
                (false, (1_u64 << u32::from(dst)) & ops[next_idx].live, 0_u64)
            }
            Step::Call(argc) => {
                if start_op.depth >= 64
                    || start_op.depth < argc + 2
                    || virtuals.contains_key(&classes.result(start_idx, 0))
                    || types.call_result(pc).is_non_owning()
                {
                    continue;
                }
                let first = start_op.depth - argc - 2;
                let next_depth = ops[next_idx].depth;
                let init_stack = if next_depth >= 64 {
                    1_u64 << first
                } else {
                    (1_u64 << first) & ((1_u64 << next_depth) - 1)
                };
                if let Some((_, Intrinsic::ArrayPop)) = selected.intrinsics.get(&pc) {
                    (false, 0_u64, init_stack)
                } else if selected.intrinsics.contains_key(&pc) {
                    continue;
                } else {
                    let Some(site) = selected.calls.get(&pc) else {
                        continue;
                    };
                    if site.boundary
                        || site.targets.is_empty()
                        || !site.targets.iter().all(
                            |target| matches!(target, Call::Inline(_, sub) if !sub.may_allocate_gc),
                        )
                    {
                        continue;
                    }
                    (true, 0_u64, init_stack)
                }
            }
            _ => continue,
        };
        seen.fill((0, 0, false));
        worklist.clear();
        if initial_reg != 0 || initial_stack != 0 {
            seen[next_idx] = (initial_reg, initial_stack, false);
            worklist.push((next_idx, initial_reg, initial_stack, false));
        }
        let mut ok = true;
        while let Some((idx, mut reg_mask, mut stack_mask, mut acc)) = worklist.pop() {
            if reg_mask == 0 && stack_mask == 0 && !acc {
                continue;
            }
            let op = &ops[idx];
            if opaque.contains(&op.pc) {
                ok = false;
                break;
            }
            match op.step {
                Step::Primitive(Primitive::Move(move_dst, move_src)) => {
                    let dst_m = 1_u64 << u32::from(move_dst);
                    let src_m = 1_u64 << u32::from(move_src);
                    if reg_mask & src_m != 0 {
                        reg_mask |= dst_m;
                    } else {
                        reg_mask &= !dst_m;
                    }
                }
                Step::Push(src) => {
                    if op.depth >= 64 {
                        ok = false;
                        break;
                    }
                    let bit = 1_u64 << op.depth;
                    if reg_mask & (1_u64 << u32::from(src)) != 0 {
                        stack_mask |= bit;
                    } else {
                        stack_mask &= !bit;
                    }
                }
                Step::Pop(maybe_dst) => {
                    let Some(top) = op.depth.checked_sub(1) else {
                        ok = false;
                        break;
                    };
                    if top >= 64 {
                        ok = false;
                        break;
                    }
                    let bit = 1_u64 << top;
                    let popped = stack_mask & bit != 0;
                    stack_mask &= !bit;
                    if let Some(dst) = maybe_dst {
                        let dst_m = 1_u64 << u32::from(dst);
                        if popped {
                            reg_mask |= dst_m;
                        } else {
                            reg_mask &= !dst_m;
                        }
                    }
                }
                Step::Accumulator(src) => {
                    acc = reg_mask & (1_u64 << u32::from(src)) != 0;
                }
                Step::FromAccumulator(dst) => {
                    let dst_m = 1_u64 << u32::from(dst);
                    if acc {
                        reg_mask |= dst_m;
                    } else {
                        reg_mask &= !dst_m;
                    }
                }
                Step::Call(argc) => {
                    if !selected.intrinsics.contains_key(&op.pc)
                        && !selected.calls.contains_key(&op.pc)
                        && !selected.boundary_calls.contains(&op.pc)
                        && !selected.virtual_closures.contains_key(&op.pc)
                        && !selected.vclosure_tail_calls.contains_key(&op.pc)
                    {
                        // Unreached call site always deopts directly to `miss`.
                        continue;
                    }
                    if op.depth >= 64 || op.depth < argc + 2 {
                        ok = false;
                        break;
                    }
                    let first = op.depth - argc - 2;
                    let pop_mask = ((1_u64 << (argc + 2)) - 1) << first;
                    let result_may_alias = if let Some((_, intr)) = selected.intrinsics.get(&op.pc)
                    {
                        if intr.may_allocate_gc() || intr.mutates_arbitrary_objects() {
                            ok = false;
                            break;
                        }
                        intr.result_may_alias()
                    } else if let Some(site) = selected.virtual_closures.get(&op.pc)
                        && !site.selected.may_allocate_gc
                        && !site.has_tail_calls
                    {
                        !types.call_result(op.pc).is_non_owning()
                    } else if let Some(site) = selected.calls.get(&op.pc)
                        && !site.boundary
                        && !site.targets.is_empty()
                        && site.targets.iter().all(|target| match target {
                            Call::Inline(_, sub) if !sub.may_allocate_gc => true,
                            Call::Inline(callee, sub) if site.targets.len() == 1 => {
                                (stack_mask & pop_mask) == 0
                                    && virtuals.get(&classes.result(idx, 0)).is_some_and(|vobj| {
                                        callee_no_gc_with_return_virtual(
                                            callee,
                                            sub,
                                            vobj,
                                            ic_fallback_sites,
                                            allow_speculate_ic,
                                            0,
                                        )
                                    })
                            }
                            Call::Native(_, _, _, _, true) => true,
                            _ => false,
                        })
                    {
                        !types.call_result(op.pc).is_non_owning()
                    } else {
                        ok = false;
                        break;
                    };
                    let arg_tracked = (stack_mask & pop_mask) != 0;
                    if arg_tracked && !virtuals.is_empty() {
                        let state = classes.state(idx);
                        let virtual_args_may_store = (first..op.depth).any(|s| {
                            let Some(vobj) = virtuals.get(&state[MAX_REGISTERS + s]) else {
                                return false;
                            };
                            let Some(site) = selected.calls.get(&op.pc) else {
                                return true;
                            };
                            site.targets.iter().any(|target| match target {
                                Call::Inline(_, sub) => vobj.keys.iter().any(|k| match k {
                                    PropertyKey::String(name) => {
                                        sub.written_properties.contains(name)
                                    }
                                    _ => true,
                                }),
                                _ => true,
                            })
                        });
                        if virtual_args_may_store {
                            ok = false;
                            break;
                        }
                    }
                    stack_mask &= !pop_mask;
                    if arg_tracked && result_may_alias {
                        stack_mask |= 1_u64 << first;
                    }
                    acc = false;
                }
                Step::Construct(argc) => {
                    if !selected.constructs.contains_key(&op.pc)
                        && !selected.boundary_calls.contains(&op.pc)
                    {
                        // Unreached construct site always deopts directly to `miss`.
                        continue;
                    }
                    if op.depth < 64 && op.depth >= argc + 2 {
                        let first = op.depth - argc - 2;
                        let pop_mask = ((1_u64 << (argc + 2)) - 1) << first;
                        let is_gc_free_virtual = if (stack_mask & pop_mask) != 0 {
                            false
                        } else if virtual_array_creations.contains_key(&op.pc) {
                            true
                        } else if virtual_constructs.contains_key(&op.pc)
                            && let Some(ConstructSite::Ordinary(site)) =
                                selected.constructs.get(&op.pc)
                        {
                            let ignored_arr =
                                virtual_deferred_arrays.get(&op.pc).map(|&(pc, ..)| pc);
                            ctor_is_gc_free(
                                site,
                                ignored_arr,
                                ic_fallback_sites,
                                allow_speculate_ic,
                            )
                        } else {
                            false
                        };
                        if is_gc_free_virtual {
                            stack_mask &= !pop_mask;
                            acc = false;
                        } else {
                            ok = false;
                            break;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                Step::NewArray(_) if virtual_array_creations.contains_key(&op.pc) => {
                    reg_mask &= !op.writes;
                }
                Step::Store(store_obj, store_val, store_index) => {
                    if selected.accessor_boundaries.contains(&op.pc) {
                        ok = false;
                        break;
                    }
                    if virtuals.contains_key(&classes.register(idx, store_obj)) {
                        if (reg_mask & (1_u64 << u32::from(store_val))) != 0 {
                            ok = false;
                            break;
                        }
                        reg_mask &= !op.writes;
                    } else if allow_speculate_ic
                        && is_speculative_store_ic(ic_fallback_sites, function, op.pc, store_index)
                    {
                        reg_mask &= !op.writes;
                    } else {
                        ok = false;
                        break;
                    }
                }
                Step::Load(_, recv, _) => {
                    if selected.accessor_boundaries.contains(&op.pc) {
                        ok = false;
                        break;
                    }
                    if virtuals
                        .get(&classes.register(idx, recv))
                        .is_some_and(|v| v.deferred.is_some())
                    {
                        ok = false;
                        break;
                    }
                    reg_mask &= !op.writes;
                }
                Step::Return => {
                    if acc && !return_no_gc_object {
                        ok = false;
                        break;
                    }
                    continue;
                }
                Step::ForOfInit(src) => {
                    if (reg_mask & (1_u64 << u32::from(src))) != 0 {
                        ok = false;
                        break;
                    }
                    reg_mask &= !op.writes;
                }
                Step::StoreIndexed(..)
                | Step::StoreCaptured(..)
                | Step::StoreGlobal(..)
                | Step::StoreCapturedGlobal(..)
                | Step::LoopIteration
                | Step::CaptureGlobalLocator(..)
                | Step::CaptureCapturedLocator(..)
                | Step::Length(..)
                | Step::GetPrivate(..)
                | Step::SetPrivate(..)
                | Step::InPrivate(..)
                | Step::ForOfNext
                | Step::ForOfDone(..)
                | Step::ForOfValue(..)
                | Step::ForOfReturn(..)
                | Step::LoadIndexed(..)
                | Step::Global(..)
                | Step::Captured(..)
                | Step::Literal(..)
                | Step::This(..)
                | Step::LexicalThis(..)
                | Step::Argument(..)
                | Step::PopBinding
                | Step::CheckReturn
                | Step::TypeOf(..)
                | Step::InstanceOf(..)
                | Step::Remainder(..)
                | Step::Power(..)
                | Step::Equal(..)
                | Step::CaseBranch(..)
                | Step::Not(..)
                | Step::Negate(..)
                | Step::Int32(..)
                | Step::Primitive(..)
                | Step::Jump => {
                    reg_mask &= !op.writes;
                }
                _ => {
                    ok = false;
                    break;
                }
            }
            if reg_mask == 0 && stack_mask == 0 && !acc {
                continue;
            }
            if let Some(target_pc) = op.target {
                if edge_materializes(idx, target_pc) {
                    ok = false;
                    break;
                }
                if let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc) {
                    let t_depth = ops[t_idx].depth;
                    let t_stack_mask = if t_depth >= 64 {
                        stack_mask
                    } else {
                        stack_mask & ((1_u64 << t_depth) - 1)
                    };
                    let next_reg = reg_mask & ops[t_idx].live;
                    let (sr, ss, sa) = &mut seen[t_idx];
                    if (next_reg & !*sr) != 0 || (t_stack_mask & !*ss) != 0 || (acc && !*sa) {
                        *sr |= next_reg;
                        *ss |= t_stack_mask;
                        *sa |= acc;
                        worklist.push((t_idx, *sr, *ss, *sa));
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if op.step.falls_through() {
                if edge_materializes(idx, op.next) {
                    ok = false;
                    break;
                }
                if let Ok(n_idx) = ops.binary_search_by_key(&op.next, |o| o.pc) {
                    let n_depth = ops[n_idx].depth;
                    let n_stack_mask = if n_depth >= 64 {
                        stack_mask
                    } else {
                        stack_mask & ((1_u64 << n_depth) - 1)
                    };
                    let next_reg = reg_mask & ops[n_idx].live;
                    let (sr, ss, sa) = &mut seen[n_idx];
                    if (next_reg & !*sr) != 0 || (n_stack_mask & !*ss) != 0 || (acc && !*sa) {
                        *sr |= next_reg;
                        *ss |= n_stack_mask;
                        *sa |= acc;
                        worklist.push((n_idx, *sr, *ss, *sa));
                    }
                } else {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            if is_call {
                calls.insert(pc);
            } else {
                loads.insert(pc);
            }
        }
    }
    (loads, calls)
}
