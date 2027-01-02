//! Questions about bytecode and helpers, answered before emitting.

use super::*;

/// Whether code after a call of `helper` must forget facts about objects.
///
/// Helpers that run no JavaScript and change no object keep them. So do the
/// helpers that record a frame for the interpreter, since generated code
/// leaves right after them.
pub(super) fn forgets_facts(helper: usize) -> bool {
    if [
        append_owned_string as *const () as usize,
        truthy as *const () as usize,
        equal as *const () as usize,
        type_of as *const () as usize,
        float_rem as *const () as usize,
        math_pow as *const () as usize,
        math_random as *const () as usize,
        length as *const () as usize,
        string_char_code_at as *const () as usize,
        string_char_at as *const () as usize,
        string_index_of_jit as *const () as usize,
        string_slice_jit as *const () as usize,
        string_split_jit as *const () as usize,
        array_join_jit as *const () as usize,
        object_keys_jit as *const () as usize,
        map_get_jit as *const () as usize,
        map_has_jit as *const () as usize,
        map_set_jit as *const () as usize,
        set_has_jit as *const () as usize,
        set_add_jit as *const () as usize,
        weakmap_get_jit as *const () as usize,
        weakmap_has_jit as *const () as usize,
        weakmap_set_jit as *const () as usize,
        dataview_get_jit::<0> as *const () as usize,
        dataview_get_jit::<1> as *const () as usize,
        dataview_get_jit::<2> as *const () as usize,
        dataview_get_jit::<3> as *const () as usize,
        dataview_get_jit::<4> as *const () as usize,
        dataview_get_jit::<5> as *const () as usize,
        dataview_get_jit::<6> as *const () as usize,
        dataview_get_jit::<7> as *const () as usize,
        dataview_get_cached::<0> as *const () as usize,
        dataview_get_cached::<1> as *const () as usize,
        dataview_get_cached::<2> as *const () as usize,
        dataview_get_cached::<3> as *const () as usize,
        dataview_get_cached::<4> as *const () as usize,
        dataview_get_cached::<5> as *const () as usize,
        dataview_get_cached::<6> as *const () as usize,
        dataview_get_cached::<7> as *const () as usize,
        dataview_set_jit::<0> as *const () as usize,
        dataview_set_jit::<1> as *const () as usize,
        dataview_set_jit::<2> as *const () as usize,
        dataview_set_jit::<3> as *const () as usize,
        dataview_set_jit::<4> as *const () as usize,
        dataview_set_jit::<5> as *const () as usize,
        dataview_set_jit::<6> as *const () as usize,
        dataview_set_jit::<7> as *const () as usize,
        get_private_field as *const () as usize,
        get_private_field_cached as *const () as usize,
        set_private_field as *const () as usize,
        set_private_field_cached as *const () as usize,
        in_private as *const () as usize,
        concat_strings as *const () as usize,
        concat_string_range as *const () as usize,
        concat_strings_3 as *const () as usize,
        concat_strings_3_into_slot as *const () as usize,
        to_number_primitive as *const () as usize,
        to_string_primitive::<false> as *const () as usize,
        to_string_primitive::<true> as *const () as usize,
        write as *const () as usize,
        write_slot as *const () as usize,
        write_object_slot as *const () as usize,
        write_new_object_slot as *const () as usize,
        write_dense_element_slot as *const () as usize,
        boa_gc::record_remembered_cold as *const () as usize,
        mark_object_storage_non_gc_owned_jit as *const () as usize,
        read as *const () as usize,
        read_unique as *const () as usize,
        read_indexed as *const () as usize,
        read_property_by_string as *const () as usize,
        write_indexed as *const () as usize,
        global as *const () as usize,
        global_declarative_slot as *const () as usize,
        instance_of as *const () as usize,
        captured_slot as *const () as usize,
        frame_captured_slot as *const () as usize,
        fetch_captured_slots_batch_cached as *const () as usize,
        binding_env_poison_flag as *const () as usize,
        frame_binding_env_poison_flag as *const () as usize,
        def_var_binding as *const () as usize,
        init_frame_binding as *const () as usize,
        init_frame_bindings_batch as *const () as usize,
        materialize_lazy_vm_env as *const () as usize,
        drop_lazy_vm_env as *const () as usize,
        get_function as *const () as usize,
        new_empty_object as *const () as usize,
        new_object_literal as *const () as usize,
        new_object_literal_i32_array_concat3 as *const () as usize,
        new_array as *const () as usize,
        new_array_one as *const () as usize,
        new_i32_array as *const () as usize,
        new_i32_array_into_slot as *const () as usize,
        push_array as *const () as usize,
        array_push as *const () as usize,
        array_push_dense_grow as *const () as usize,
        array_pop as *const () as usize,
        construct_ordinary_receiver as *const () as usize,
        construct_initialized_direct as *const () as usize,
        construct_initialized_direct_2 as *const () as usize,
        materialize_virtual_object as *const () as usize,
        materialize_virtual_object_state as *const () as usize,
        materialize_live_virtual_object as *const () as usize,
        materialize_live_virtual_object_1 as *const () as usize,
        materialize_live_virtual_object_2 as *const () as usize,
        materialize_live_virtual_object_2_any as *const () as usize,
        materialize_live_virtual_object_2_slack as *const () as usize,
        materialize_live_virtual_object_2_prim as *const () as usize,
        materialize_live_virtual_object_2_prim_slack as *const () as usize,
        materialize_live_virtual_object_3 as *const () as usize,
        materialize_live_virtual_object_3_prim as *const () as usize,
        materialize_live_virtual_object_state as *const () as usize,
        materialize_virtual_arguments as *const () as usize,
        materialize_virtual_array as *const () as usize,
        write_global as *const () as usize,
        write_global_declarative as *const () as usize,
        write_captured as *const () as usize,
        frame_write_captured as *const () as usize,
        runtime::check_preemption as *const () as usize,
        verify_field_reps as *const () as usize,
        verify_const_deps as *const () as usize,
        runtime::compact_loop_roots as *const () as usize,
        runtime::release_call_roots as *const () as usize,
        runtime::mark_top_exit_frame_construct as *const () as usize,
        runtime::clone_root as *const () as usize,
        runtime::profile_event as *const () as usize,
        runtime::profile_boundary as *const () as usize,
        runtime::capture_exit_frame::<false> as *const () as usize,
        runtime::capture_exit_frame::<true> as *const () as usize,
        runtime::record_exit_array_iterator as *const () as usize,
        runtime::restore_boundary_registers as *const () as usize,
        runtime::rollback_pure_construct_exit as *const () as usize,
    ]
    .contains(&helper)
    {
        return false;
    }
    #[cfg(test)]
    if helper == runtime::collect_at_call as *const () as usize {
        return false;
    }
    #[cfg(not(feature = "trace"))]
    if helper == construct_apply_forward_receiver as *const () as usize
        || helper == construct_initialized_apply_forward as *const () as usize
    {
        return false;
    }
    true
}

/// Whether calling `helper` may widen arbitrary [`SharedShape`] slot
/// representations (as opposed to shape-specific allocation helpers handled via
/// `mark_field_rep_dirty_shape`).
pub(super) fn may_widen_field_rep(helper: usize) -> bool {
    if [
        write as *const () as usize,
        write_global as *const () as usize,
        define_own_property as *const () as usize,
        object_assign_jit as *const () as usize,
        object_assign_cached_jit as *const () as usize,
        runtime::call_boundary::<false> as *const () as usize,
        runtime::call_boundary::<true> as *const () as usize,
        construct_initialized_direct as *const () as usize,
        construct_initialized_direct_2 as *const () as usize,
        runtime::loops::enter_optimized_loop as *const () as usize,
        materialize_live_virtual_object_state as *const () as usize,
    ]
    .contains(&helper)
    {
        return true;
    }
    #[cfg(not(feature = "trace"))]
    if helper == construct_initialized_apply_forward as *const () as usize {
        return true;
    }
    false
}

/// Which activation root buffers a runtime helper receiving `self.activation`
/// may append to.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HelperRootKind {
    None,
    /// Only appends to `Activation::roots` (`RootSlots`), never `ObjectRoots`.
    OwnedOnly,
    /// May append to `ObjectRoots` and/or `Activation::roots`.
    Both,
}

/// Classifies which root buffers a runtime helper that receives `self.activation`
/// may append to.
pub(super) fn helper_root_kind(helper: usize) -> HelperRootKind {
    if [
        append_owned_string as *const () as usize,
        write as *const () as usize,
        write_slot as *const () as usize,
        write_object_slot as *const () as usize,
        write_new_object_slot as *const () as usize,
        write_dense_element_slot as *const () as usize,
        boa_gc::record_remembered_cold as *const () as usize,
        mark_object_storage_non_gc_owned_jit as *const () as usize,
        write_indexed as *const () as usize,
        write_global as *const () as usize,
        write_global_declarative as *const () as usize,
        write_captured as *const () as usize,
        frame_binding_env_poison_flag as *const () as usize,
        frame_captured_slot as *const () as usize,
        frame_write_captured as *const () as usize,
        def_var_binding as *const () as usize,
        init_frame_binding as *const () as usize,
        init_frame_bindings_batch as *const () as usize,
        materialize_lazy_vm_env as *const () as usize,
        drop_lazy_vm_env as *const () as usize,
        array_push as *const () as usize,
        array_push_dense_grow as *const () as usize,
        map_set_jit as *const () as usize,
        set_add_jit as *const () as usize,
        string_index_of_jit as *const () as usize,
        to_number_primitive as *const () as usize,
        object_assign_jit as *const () as usize,
        object_assign_cached_jit as *const () as usize,
        runtime::check_preemption as *const () as usize,
        verify_field_reps as *const () as usize,
        verify_const_deps as *const () as usize,
        runtime::compact_loop_roots as *const () as usize,
        runtime::release_call_roots as *const () as usize,
        runtime::profile_event as *const () as usize,
        runtime::profile_boundary as *const () as usize,
        runtime::capture_exit_frame::<false> as *const () as usize,
        runtime::capture_exit_frame::<true> as *const () as usize,
        runtime::record_exit_array_iterator as *const () as usize,
        runtime::mark_top_exit_frame_construct as *const () as usize,
        runtime::rollback_pure_construct_exit as *const () as usize,
    ]
    .contains(&helper)
    {
        return HelperRootKind::None;
    }
    if [
        runtime::clone_root as *const () as usize,
        read as *const () as usize,
        read_unique as *const () as usize,
        read_indexed as *const () as usize,
        concat_strings as *const () as usize,
        concat_strings_3 as *const () as usize,
        concat_strings_3_into_slot as *const () as usize,
        concat_string_range as *const () as usize,
        to_string_primitive::<false> as *const () as usize,
        to_string_primitive::<true> as *const () as usize,
        string_char_at as *const () as usize,
        string_slice_jit as *const () as usize,
        array_join_jit as *const () as usize,
        type_of as *const () as usize,
    ]
    .contains(&helper)
    {
        return HelperRootKind::OwnedOnly;
    }
    HelperRootKind::Both
}

/// Whether `function` or any transitively inlined callee needs a binding-env
/// poison guard for global/captured accesses.
pub(super) fn needs_binding_env_guard_recursive(function: &Function, selected: &Selected) -> bool {
    if function.plan.needs_binding_env_guard() {
        return true;
    }
    for site in selected.calls.values() {
        for target in &site.targets {
            if let Call::Inline(callee, callee_selected) = target
                && needs_binding_env_guard_recursive(callee, callee_selected)
            {
                return true;
            }
        }
    }
    for site in selected.constructs.values() {
        if let ConstructSite::Ordinary(site) = site
            && let Call::Inline(callee, callee_selected) = &site.target
            && needs_binding_env_guard_recursive(callee, callee_selected)
        {
            return true;
        }
    }
    for site in selected.virtual_closures.values() {
        if needs_binding_env_guard_recursive(&site.callee, &site.selected) {
            return true;
        }
    }
    false
}

/// Summarizes direct lean `Call::Native` callees reachable in `selected`:
/// `(has_any, needs_const_deps, needs_field_reps)`.
pub(super) fn lean_native_call_needs_recursive(selected: &Selected) -> (bool, bool, bool) {
    let mut has_any = false;
    let mut needs_const = false;
    let mut needs_fr = false;
    for site in selected.calls.values() {
        for target in &site.targets {
            match target {
                Call::Inline(_, callee_selected) => {
                    let (a, c, f) = lean_native_call_needs_recursive(callee_selected);
                    has_any |= a;
                    needs_const |= c;
                    needs_fr |= f;
                }
                Call::Native(callee_fn, _, _, Some(st), _) => {
                    if st.is_lean_active()
                        && let Some(lean) = st.lean_contract()
                        && lean.arguments == callee_fn.key.arguments
                    {
                        has_any = true;
                        needs_const |= lean.needs_const_deps_check;
                        needs_fr |= lean.needs_field_rep_check;
                    }
                }
                _ => {}
            }
        }
    }
    for site in selected.constructs.values() {
        if let ConstructSite::Ordinary(site) = site
            && let Call::Inline(_, callee_selected) = &site.target
        {
            let (a, c, f) = lean_native_call_needs_recursive(callee_selected);
            has_any |= a;
            needs_const |= c;
            needs_fr |= f;
        }
    }
    for site in selected.virtual_closures.values() {
        let (a, c, f) = lean_native_call_needs_recursive(&site.selected);
        has_any |= a;
        needs_const |= c;
        needs_fr |= f;
    }
    (has_any, needs_const, needs_fr)
}

/// Whether `function` or any transitively inlined callee can enter a loop
/// kernel that makes JS calls (which could poison binding environments).
pub(super) fn has_calling_loop_site_recursive(function: &Function, selected: &Selected) -> bool {
    if !function.plan.has_virtual_arguments {
        let ops = &function.plan.operations;
        let has_pc = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).is_ok();
        if function.plan.loops.iter().any(|site| {
            site.has_js_calls()
                && site.operation_pcs().chain(site.exit_pcs()).all(has_pc)
                && !super::super::site_skipped_for_calls(site, selected)
        }) {
            return true;
        }
    }
    for site in selected.calls.values() {
        for target in &site.targets {
            if let Call::Inline(callee, callee_selected) = target
                && has_calling_loop_site_recursive(callee, callee_selected)
            {
                return true;
            }
        }
    }
    for site in selected.constructs.values() {
        if let ConstructSite::Ordinary(site) = site
            && let Call::Inline(callee, callee_selected) = &site.target
            && has_calling_loop_site_recursive(callee, callee_selected)
        {
            return true;
        }
    }
    false
}

pub(super) fn plan_opaque_pcs(function: &Function, selected: &Selected) -> FxHashSet<u32> {
    if function.plan.has_virtual_arguments {
        return FxHashSet::default();
    }
    let ops = &function.plan.operations;
    let has_pc = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).is_ok();
    function
        .plan
        .loops
        .iter()
        .filter(|site| {
            site.operation_pcs().chain(site.exit_pcs()).all(has_pc)
                && !super::super::site_skipped_for_calls(site, selected)
        })
        .flat_map(|site| site.operation_pcs().chain(site.exit_pcs()))
        .collect()
}

pub(super) fn compute_reachable_ops(ops: &[Operation], opaque: &FxHashSet<u32>) -> Vec<bool> {
    let mut reachable = vec![false; ops.len()];
    if ops.is_empty() {
        return reachable;
    }
    let index_of = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).ok();
    let mut worklist = Vec::with_capacity(ops.len());
    reachable[0] = true;
    worklist.push(0);
    for (idx, op) in ops.iter().enumerate() {
        if opaque.contains(&op.pc) && !reachable[idx] {
            reachable[idx] = true;
            worklist.push(idx);
        }
    }
    while let Some(idx) = worklist.pop() {
        let op = &ops[idx];
        let fallthrough = op.step.falls_through().then_some(op.next);
        for succ_pc in op.target.into_iter().chain(fallthrough) {
            if let Some(succ_idx) = index_of(succ_pc)
                && !reachable[succ_idx]
            {
                reachable[succ_idx] = true;
                worklist.push(succ_idx);
            }
        }
    }
    reachable
}

/// Returns true when the edge `op -> succ_pc` is a forward, pure control-flow
/// transition with zero writes or side effects, so lazy materialization can
/// safely deopt to `frame.misses[&op.pc]` if the root table is full.
pub(super) fn is_pure_control_edge(op: &Operation, succ_pc: u32) -> bool {
    succ_pc > op.pc
        && match op.step {
            Step::Jump
            | Step::Primitive(Primitive::BooleanBranch(_, _) | Primitive::NullishBranch(_, _)) => {
                true
            }
            Step::Primitive(Primitive::IntegerBranch(_, _, cc)) => cc != IntCC::NotEqual,
            _ => false,
        }
}

/// Detects a single deferred nested `FinalShapeInit` child constructed inside
/// a pure `FinalShapeInit` constructor and stored directly into `this.<key>`
/// (e.g. `this.color = new Color(0, 0, 0)` inside `IntersectionInfo`).
pub(super) fn detect_staged_deferred_child(
    site: &OrdinaryConstructSite,
) -> Option<DeferredChildSpec> {
    if !site.pure {
        return None;
    }
    let Call::Inline(ctor_fn, ctor_selected) = &site.target else {
        return None;
    };
    let init = ctor_fn.plan.final_shape_init.as_ref()?;
    let ops = &ctor_fn.plan.operations;
    let empty_opaque = FxHashSet::default();
    let ctor_classes = ctor_fn
        .plan
        .value_classes(ctor_fn.key.arguments + 2, &empty_opaque);

    for (store_idx, store_op) in ops.iter().enumerate() {
        let Step::Store(_, src, _) = store_op.step else {
            continue;
        };
        let Some(&ctor_field_idx) = init.pc_to_slot.get(&store_op.pc) else {
            continue;
        };
        let src_class = ctor_classes.register(store_idx, src);
        let Some(ClassOrigin::Result(child_idx)) = ctor_classes.origin(src_class) else {
            continue;
        };
        if child_idx >= store_idx {
            continue;
        }
        // Require straight-line flow from child construction to its staged store.
        if ops[child_idx..store_idx]
            .iter()
            .any(|op| op.target.is_some() || matches!(op.step, Step::Return))
        {
            continue;
        }
        let child_op = &ops[child_idx];
        if !matches!(child_op.step, Step::Construct(_)) {
            continue;
        }
        let Some(ConstructSite::Ordinary(child_site)) = ctor_selected.constructs.get(&child_op.pc)
        else {
            continue;
        };
        let Some(child_meta) = VirtualConstructMeta::prepare(child_site) else {
            continue;
        };
        // Ensure `src_class` is not observed anywhere else inside `ctor_fn`.
        let mut safe = true;
        for (idx, op) in ops.iter().enumerate() {
            if idx == child_idx {
                continue;
            }
            if idx == store_idx {
                if let Step::Store(target, _, _) = op.step
                    && ctor_classes.register(idx, target) == src_class
                {
                    safe = false;
                    break;
                }
                continue;
            }
            match op.step {
                Step::Push(_)
                | Step::Pop(_)
                | Step::Accumulator(_)
                | Step::FromAccumulator(_)
                | Step::Primitive(Primitive::Move(_, _)) => {}
                Step::Return => {
                    if ctor_classes.accumulator(idx) == src_class {
                        safe = false;
                        break;
                    }
                }
                _ => {
                    let state = ctor_classes.state(idx);
                    let mut reads = op.reads;
                    while reads != 0 {
                        let reg = reads.trailing_zeros() as usize;
                        reads &= reads - 1;
                        if state[reg] == src_class {
                            safe = false;
                            break;
                        }
                    }
                    if !safe {
                        break;
                    }
                    if matches!(op.step, Step::Call(_) | Step::Construct(_))
                        && (0..op.depth).any(|s| ctor_classes.operand(idx, s) == src_class)
                    {
                        safe = false;
                        break;
                    }
                }
            }
        }
        if safe {
            return Some(DeferredChildSpec {
                key: init.keys[ctor_field_idx].clone(),
                ctor_field_idx,
                child_pc: child_op.pc,
                child_meta,
            });
        }
    }
    None
}

/// Detects a single deferred empty `Array` (`new Array()` or `[]`) constructed
/// inside a pure `FinalShapeInit` constructor and stored directly into `this.<key>`
/// (e.g. `this.elms = new Array()` inside `OrderedCollection`).
pub(super) fn detect_staged_deferred_array(
    site: &OrdinaryConstructSite,
) -> Option<DeferredArraySpec> {
    if !site.pure {
        return None;
    }
    let Call::Inline(ctor_fn, ctor_selected) = &site.target else {
        return None;
    };
    let init = ctor_fn.plan.final_shape_init.as_ref()?;
    let ops = &ctor_fn.plan.operations;
    let empty_opaque = FxHashSet::default();
    let ctor_classes = ctor_fn
        .plan
        .value_classes(ctor_fn.key.arguments + 2, &empty_opaque);

    for (store_idx, store_op) in ops.iter().enumerate() {
        let Step::Store(_, src, _) = store_op.step else {
            continue;
        };
        let Some(&ctor_field_idx) = init.pc_to_slot.get(&store_op.pc) else {
            continue;
        };
        let src_class = ctor_classes.register(store_idx, src);
        let Some(ClassOrigin::Result(arr_idx)) = ctor_classes.origin(src_class) else {
            continue;
        };
        if arr_idx >= store_idx {
            continue;
        }
        if ops[arr_idx..store_idx]
            .iter()
            .any(|op| op.target.is_some() || matches!(op.step, Step::Return))
        {
            continue;
        }
        let arr_op = &ops[arr_idx];
        let array_callee_bits = match arr_op.step {
            Step::NewArray(_) => None,
            Step::Construct(0) => {
                let Some(ConstructSite::Array { callee_bits }) =
                    ctor_selected.constructs.get(&arr_op.pc)
                else {
                    continue;
                };
                Some(*callee_bits)
            }
            _ => continue,
        };
        // Ensure `src_class` is not observed anywhere else inside `ctor_fn`.
        let mut safe = true;
        for (idx, op) in ops.iter().enumerate() {
            if idx == arr_idx {
                continue;
            }
            if idx == store_idx {
                if let Step::Store(target, _, _) = op.step
                    && ctor_classes.register(idx, target) == src_class
                {
                    safe = false;
                    break;
                }
                continue;
            }
            match op.step {
                Step::Push(_)
                | Step::Pop(_)
                | Step::Accumulator(_)
                | Step::FromAccumulator(_)
                | Step::Primitive(Primitive::Move(_, _)) => {}
                Step::Return => {
                    if ctor_classes.accumulator(idx) == src_class {
                        safe = false;
                        break;
                    }
                }
                _ => {
                    let state = ctor_classes.state(idx);
                    let mut reads = op.reads;
                    while reads != 0 {
                        let reg = reads.trailing_zeros() as usize;
                        reads &= reads - 1;
                        if state[reg] == src_class {
                            safe = false;
                            break;
                        }
                    }
                    if !safe {
                        break;
                    }
                    if matches!(op.step, Step::Call(_) | Step::Construct(_))
                        && (0..op.depth).any(|s| ctor_classes.operand(idx, s) == src_class)
                    {
                        safe = false;
                        break;
                    }
                }
            }
        }
        if safe {
            return Some(DeferredArraySpec {
                key: init.keys[ctor_field_idx].clone(),
                ctor_field_idx,
                array_pc: arr_op.pc,
                array_callee_bits,
            });
        }
    }
    None
}
