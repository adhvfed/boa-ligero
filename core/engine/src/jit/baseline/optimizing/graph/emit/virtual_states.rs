//! Finds the objects that can stay unallocated across a merge or a call.

use super::*;

/// Registry of ordered own-property key sequences (states) for a growing virtual
/// object group sharing a `(base_shape_addr, deferred_key)`.
pub(super) struct StateRegistry {
    pub(super) state_lists: Vec<Vec<PropertyKey>>,
    pub(super) union_keys: Vec<PropertyKey>,
    pub(super) locked: bool,
}

impl StateRegistry {
    pub(super) fn new() -> Self {
        Self {
            state_lists: Vec::new(),
            union_keys: Vec::new(),
            locked: false,
        }
    }

    pub(super) fn from_layout(layout: &VirtualStateLayout, union_keys: &[PropertyKey]) -> Self {
        Self {
            state_lists: layout.state_keys.iter().map(|ks| ks.to_vec()).collect(),
            union_keys: union_keys.to_vec(),
            locked: true,
        }
    }

    pub(super) fn find(&self, keys: &[PropertyKey]) -> Option<usize> {
        self.state_lists.iter().position(|ks| ks.as_slice() == keys)
    }

    pub(super) fn intern(&mut self, keys: Vec<PropertyKey>) -> Option<usize> {
        if let Some(idx) = self.find(&keys) {
            return Some(idx);
        }
        if self.locked || self.state_lists.len() >= MAX_VIRTUAL_STATES {
            return None;
        }
        for key in &keys {
            if !self.union_keys.contains(key) {
                if self.union_keys.len() >= MAX_VIRTUAL_FIELDS {
                    return None;
                }
                self.union_keys.push(key.clone());
            }
        }
        let idx = self.state_lists.len();
        self.state_lists.push(keys);
        Some(idx)
    }

    pub(super) fn transition(&mut self, state_id: usize, key: &PropertyKey) -> Option<usize> {
        if self.state_lists[state_id].contains(key) {
            return Some(state_id);
        }
        let mut next = self.state_lists[state_id].clone();
        next.push(key.clone());
        self.intern(next)
    }
}

/// Discovered multi-state layout metadata for a growing virtual group before
/// Cranelift SSA variables are allocated.
pub(super) struct GrowingGroupInfo {
    pub(super) state_keys: Rc<[Rc<[PropertyKey]>]>,
    pub(super) state_shape_addrs: Rc<[usize]>,
    pub(super) union_keys: Rc<[PropertyKey]>,
    pub(super) table: Option<Box<VirtualStateTable>>,
    pub(super) existing_table_ptr: Option<usize>,
}

/// Result of analyzing a callee that returns a freshly constructed virtual
/// object (possibly growing with post-construction stores and/or a deferred child).
pub(super) struct CalleeReturnVirtual {
    pub(super) meta: VirtualConstructMeta,
    pub(super) deferred: Option<DeferredChildSpec>,
    pub(super) exit_key_lists: Vec<Vec<PropertyKey>>,
    pub(super) all_key_lists: Vec<Vec<PropertyKey>>,
}

/// Optimistically propagates `VirtualSpec` across `ClassOrigin::Merge` classes
/// whose reachable incoming classes all agree on the same `(base_shape_addr, deferred_key)`.
pub(super) fn propagate_merge_virtuals(
    function: &Function,
    classes: &ValueClasses,
    opaque: &FxHashSet<u32>,
    reachable: &[bool],
    can_return: &[bool],
    afters: &[[u32; super::super::VALUE_LOCATIONS]],
    candidates: &mut FxHashMap<u32, VirtualSpec>,
) {
    #[derive(Clone)]
    enum MergeState {
        Unknown,
        Known(VirtualSpec),
        Invalid,
    }

    let ops = &function.plan.operations;
    let register_count = function.code().register_count as usize;
    let index_of = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).ok();

    let mut merge_locs: FxHashMap<u32, (usize, usize)> = FxHashMap::default();
    for (succ_idx, op) in ops.iter().enumerate() {
        if succ_idx == 0 || !reachable[succ_idx] || !can_return[succ_idx] || opaque.contains(&op.pc)
        {
            continue;
        }
        let succ_live = function.plan.live_registers(op.pc);
        let state = classes.state(succ_idx);
        let mut consider = |loc: usize| {
            let cls = state[loc];
            if cls != 0
                && !candidates.contains_key(&cls)
                && classes.origin(cls) == Some(ClassOrigin::Merge(succ_idx))
            {
                merge_locs.insert(cls, (succ_idx, loc));
            }
        };
        for r in 0..register_count {
            if succ_live & (1_u64 << r) != 0 {
                consider(r);
            }
        }
        for slot in 0..op.depth {
            consider(MAX_REGISTERS + slot);
        }
        consider(ACCUMULATOR_LOCATION);
    }

    if merge_locs.is_empty() {
        return;
    }

    let mut preds_of: Vec<Vec<usize>> = vec![Vec::new(); ops.len()];
    for (pred_idx, op) in ops.iter().enumerate() {
        if !reachable[pred_idx] || !can_return[pred_idx] {
            continue;
        }
        let fallthrough = op.step.falls_through().then_some(op.next);
        for succ_pc in op.target.into_iter().chain(fallthrough) {
            if let Some(succ_idx) = index_of(succ_pc) {
                preds_of[succ_idx].push(pred_idx);
            }
        }
    }

    let mut merge_classes: Vec<u32> = merge_locs.keys().copied().collect();
    merge_classes.sort_unstable();
    let mut incoming: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
    let mut states: FxHashMap<u32, MergeState> = FxHashMap::default();
    for &cls in &merge_classes {
        let (succ_idx, loc) = merge_locs[&cls];
        let mut in_list = Vec::with_capacity(preds_of[succ_idx].len());
        for &pred_idx in &preds_of[succ_idx] {
            in_list.push(afters[pred_idx][loc]);
        }
        incoming.insert(cls, in_list);
        states.insert(cls, MergeState::Unknown);
    }

    let merge_spec = |prev: &mut Option<VirtualSpec>, spec: &VirtualSpec| -> bool {
        match prev {
            None => {
                *prev = Some(spec.clone());
                true
            }
            Some(existing)
                if existing.base_shape_addr == spec.base_shape_addr
                    && existing.deferred_key == spec.deferred_key =>
            {
                if existing.final_shape_addr != spec.final_shape_addr || spec.growing {
                    existing.growing = true;
                }
                true
            }
            Some(_) => false,
        }
    };

    loop {
        let mut changed = false;
        for &cls in &merge_classes {
            let cur = states[&cls].clone();
            if matches!(cur, MergeState::Invalid) {
                continue;
            }
            let ins = &incoming[&cls];
            if ins.is_empty() {
                states.insert(cls, MergeState::Invalid);
                changed = true;
                continue;
            }
            let mut resolved = match cur {
                MergeState::Known(spec) => Some(spec),
                MergeState::Unknown => None,
                MergeState::Invalid => unreachable!(),
            };
            let mut invalid = false;
            for &in_cls in ins {
                if in_cls == cls {
                    continue;
                }
                if let Some(spec) = candidates.get(&in_cls) {
                    if !merge_spec(&mut resolved, spec) {
                        invalid = true;
                        break;
                    }
                } else if let Some(in_state) = states.get(&in_cls) {
                    match in_state {
                        MergeState::Invalid => {
                            invalid = true;
                            break;
                        }
                        MergeState::Known(spec) => {
                            if !merge_spec(&mut resolved, spec) {
                                invalid = true;
                                break;
                            }
                        }
                        MergeState::Unknown => {}
                    }
                } else {
                    invalid = true;
                    break;
                }
            }
            if invalid {
                states.insert(cls, MergeState::Invalid);
                changed = true;
            } else if let Some(spec) = resolved {
                let was_different = match &states[&cls] {
                    MergeState::Unknown => true,
                    MergeState::Known(prev) => prev.growing != spec.growing,
                    MergeState::Invalid => false,
                };
                if was_different {
                    states.insert(cls, MergeState::Known(spec));
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    for &cls in &merge_classes {
        if let MergeState::Known(spec) = &states[&cls] {
            candidates.insert(cls, spec.clone());
        }
    }
}

/// Discovers exact per-path property-addition state machines for any virtual
/// candidate group `(base_shape_addr, deferred_key)` that grows after construction
/// or merges differing shapes from the same base shape.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn discover_growing_states(
    function: &Function,
    classes: &ValueClasses,
    reachable: &[bool],
    can_return: &[bool],
    afters: &[[u32; super::super::VALUE_LOCATIONS]],
    candidates: &mut FxHashMap<u32, VirtualSpec>,
    init_state_lists: &FxHashMap<u32, Vec<Vec<PropertyKey>>>,
    extra_state_lists: &FxHashMap<u32, Vec<Vec<PropertyKey>>>,
    local_metas: &mut FxHashMap<u32, (u32, bool, VirtualConstructMeta, Option<DeferredChildSpec>)>,
    return_virtual: Option<(u32, &VirtualObject)>,
) -> (
    FxHashMap<(usize, DeferredKey), GrowingGroupInfo>,
    FxHashMap<(usize, u32), u32>,
) {
    let ops = &function.plan.operations;
    let register_count = function.code().register_count as usize;
    let index_of = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).ok();

    let mut group_classes: FxHashMap<(usize, DeferredKey), Vec<u32>> = FxHashMap::default();
    let mut group_needs_growing: FxHashSet<(usize, DeferredKey)> = FxHashSet::default();
    let mut group_first_shape: FxHashMap<(usize, DeferredKey), usize> = FxHashMap::default();

    for (&cls, spec) in candidates.iter() {
        if matches!(classes.origin(cls), Some(ClassOrigin::Input(_))) {
            continue;
        }
        let gkey = spec.group_key();
        group_classes.entry(gkey.clone()).or_default().push(cls);
        if spec.growing {
            group_needs_growing.insert(gkey.clone());
        }
        if init_state_lists.get(&cls).is_some_and(|ls| ls.len() > 1)
            || extra_state_lists.get(&cls).is_some_and(|ls| ls.len() > 1)
        {
            group_needs_growing.insert(gkey.clone());
        }
        match group_first_shape.entry(gkey.clone()) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(spec.final_shape_addr);
            }
            std::collections::hash_map::Entry::Occupied(e) => {
                if *e.get() != spec.final_shape_addr {
                    group_needs_growing.insert(gkey);
                }
            }
        }
    }

    if let Some((_, ret_vobj)) = return_virtual
        && ret_vobj.states.is_some()
    {
        group_needs_growing.insert(ret_vobj.spec().group_key());
    }

    // Check for any post-construction own-property addition on a candidate class.
    for (op_index, op) in ops.iter().enumerate() {
        if !reachable[op_index] || !can_return[op_index] {
            continue;
        }
        if let Step::Store(target, _, ic_index) = op.step {
            let cls = classes.register(op_index, target);
            if matches!(classes.origin(cls), Some(ClassOrigin::Input(_))) {
                continue;
            }
            if let Some(spec) = candidates.get(&cls) {
                let key: PropertyKey = function.code().ic[ic_index].name.clone().into();
                if !spec.keys.contains(&key) {
                    group_needs_growing.insert(spec.group_key());
                }
            }
        }
    }

    if group_needs_growing.is_empty() {
        return (FxHashMap::default(), FxHashMap::default());
    }

    let mut growing_groups: FxHashMap<(usize, DeferredKey), GrowingGroupInfo> =
        FxHashMap::default();
    let mut op_states: FxHashMap<(usize, u32), u32> = FxHashMap::default();

    for gkey in group_needs_growing {
        let Some(mut members) = group_classes.remove(&gkey) else {
            continue;
        };
        members.sort_unstable();
        let member_set: FxHashSet<u32> = members.iter().copied().collect();

        let inherited_layout = return_virtual.and_then(|(_, rv)| {
            (rv.spec().group_key() == gkey)
                .then(|| rv.states.as_ref().map(|l| (l, rv.keys.as_ref())))
                .flatten()
        });

        let mut registry = if let Some((layout, union_keys)) = inherited_layout {
            StateRegistry::from_layout(layout, union_keys)
        } else {
            StateRegistry::new()
        };

        let mut ok = true;
        for &cls in &members {
            if let Some(lists) = init_state_lists.get(&cls) {
                for ks in lists {
                    if registry.intern(ks.clone()).is_none() {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                break;
            }
            if let Some(lists) = extra_state_lists.get(&cls) {
                for ks in lists {
                    if registry.intern(ks.clone()).is_none() {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }

        let mut in_masks: Vec<FxHashMap<u32, u32>> = vec![FxHashMap::default(); ops.len()];
        let mut worklist: Vec<usize> = Vec::new();
        for (op_index, op) in ops.iter().enumerate() {
            if !reachable[op_index] || !can_return[op_index] {
                continue;
            }
            if matches!(op.step, Step::Construct(_) | Step::Call(_)) {
                let res = classes.result(op_index, 0);
                if member_set.contains(&res) && init_state_lists.contains_key(&res) {
                    worklist.push(op_index);
                }
            }
        }

        while let Some(op_index) = worklist.pop() {
            let op = &ops[op_index];
            let mut out = in_masks[op_index].clone();
            match op.step {
                Step::Construct(_) | Step::Call(_) => {
                    let res = classes.result(op_index, 0);
                    if member_set.contains(&res)
                        && let Some(lists) = init_state_lists.get(&res)
                    {
                        let mut mask = 0u32;
                        for ks in lists {
                            let Some(id) = registry.find(ks) else {
                                ok = false;
                                break;
                            };
                            mask |= 1u32 << id;
                        }
                        if !ok {
                            break;
                        }
                        out.insert(res, mask);
                    }
                }
                Step::Store(target, _, ic_index) => {
                    let cls = classes.register(op_index, target);
                    if let Some(&cur_mask) = out.get(&cls) {
                        let key: PropertyKey = function.code().ic[ic_index].name.clone().into();
                        let mut new_mask = 0u32;
                        let mut bits = cur_mask;
                        while bits != 0 {
                            let s = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let Some(next_s) = registry.transition(s, &key) else {
                                ok = false;
                                break;
                            };
                            new_mask |= 1u32 << next_s;
                        }
                        if !ok {
                            break;
                        }
                        out.insert(cls, new_mask);
                    }
                }
                _ => {}
            }
            if out.is_empty() {
                continue;
            }
            let after = &afters[op_index];
            let fallthrough = op.step.falls_through().then_some(op.next);
            for succ_pc in op.target.into_iter().chain(fallthrough) {
                let Some(succ_idx) = index_of(succ_pc) else {
                    continue;
                };
                if !reachable[succ_idx] || !can_return[succ_idx] {
                    continue;
                }
                let succ_op = &ops[succ_idx];
                let succ_live = function.plan.live_registers(succ_pc);
                let succ_state = classes.state(succ_idx);
                let mut changed = false;
                let mut propagate = |loc: usize| {
                    let src = after[loc];
                    let dst = succ_state[loc];
                    if let Some(&mask) = out.get(&src)
                        && member_set.contains(&dst)
                    {
                        let entry = in_masks[succ_idx].entry(dst).or_insert(0);
                        if (*entry | mask) != *entry {
                            *entry |= mask;
                            changed = true;
                        }
                    }
                };
                for r in 0..register_count {
                    if succ_live & (1_u64 << r) != 0 {
                        propagate(r);
                    }
                }
                for slot in 0..succ_op.depth {
                    propagate(MAX_REGISTERS + slot);
                }
                propagate(ACCUMULATOR_LOCATION);
                if changed {
                    worklist.push(succ_idx);
                }
            }
        }
        if !ok || registry.state_lists.is_empty() {
            continue;
        }

        // Build or reuse the `VirtualStateTable` and widen every construct meta guard
        // in this group so prototype setter checks cover all union keys.
        let group_info = if let Some((layout, _)) = inherited_layout {
            let mut guards_ok = true;
            for &cls in &members {
                if let Some((_, true, meta, _)) = local_metas.get_mut(&cls)
                    && meta.widen_guard_keys(&registry.union_keys).is_none()
                {
                    guards_ok = false;
                    break;
                }
            }
            if !guards_ok {
                continue;
            }
            GrowingGroupInfo {
                state_keys: Rc::clone(&layout.state_keys),
                state_shape_addrs: Rc::clone(&layout.state_shape_addrs),
                union_keys: Rc::from(registry.union_keys.as_slice()),
                table: None,
                existing_table_ptr: Some(layout.table_ptr),
            }
        } else {
            let Some(&rep_cls) = members.iter().find(|cls| local_metas.contains_key(*cls)) else {
                continue;
            };
            let Some((_, _, rep_meta, _)) = local_metas.get_mut(&rep_cls) else {
                continue;
            };
            let Some(table) =
                rep_meta.extend_with_states(&registry.state_lists, &registry.union_keys)
            else {
                continue;
            };
            let mut guards_ok = true;
            for &cls in &members {
                if cls == rep_cls {
                    continue;
                }
                if let Some((_, true, meta, _)) = local_metas.get_mut(&cls)
                    && meta.widen_guard_keys(&registry.union_keys).is_none()
                {
                    guards_ok = false;
                    break;
                }
            }
            if !guards_ok {
                continue;
            }
            let state_keys: Rc<[Rc<[PropertyKey]>]> =
                table.entries.iter().map(|e| Rc::clone(&e.keys)).collect();
            let state_shape_addrs: Rc<[usize]> =
                table.entries.iter().map(|e| e.final_shape_addr).collect();
            GrowingGroupInfo {
                state_keys,
                state_shape_addrs,
                union_keys: Rc::from(registry.union_keys.as_slice()),
                table: Some(Box::new(table)),
                existing_table_ptr: None,
            }
        };

        for &cls in &members {
            if let Some(spec) = candidates.get_mut(&cls) {
                spec.keys = Rc::clone(&group_info.union_keys);
                spec.growing = true;
            }
        }
        for (op_index, map) in in_masks.into_iter().enumerate() {
            for (cls, mask) in map {
                if mask != 0 {
                    op_states.insert((op_index, cls), mask);
                }
            }
        }
        growing_groups.insert(gkey, group_info);
    }

    (growing_groups, op_states)
}

/// Returns the set of candidate `ValueClasses` in `function` that escape and
/// therefore must remain heap-allocated.
#[allow(clippy::too_many_arguments)]
pub(super) fn find_escaped_classes(
    function: &Function,
    selected: &Selected,
    classes: &ValueClasses,
    opaque: &FxHashSet<u32>,
    reachable: &[bool],
    can_return: &[bool],
    afters: &[[u32; super::super::VALUE_LOCATIONS]],
    candidates: &FxHashMap<u32, VirtualSpec>,
    growing_groups: &FxHashMap<(usize, DeferredKey), GrowingGroupInfo>,
    op_states: &FxHashMap<(usize, u32), u32>,
    allowed_return_class: Option<u32>,
    self_materializes: bool,
) -> FxHashSet<u32> {
    let mut escaped = FxHashSet::default();
    if candidates.is_empty() {
        return escaped;
    }
    let ops = &function.plan.operations;
    let register_count = function.code().register_count as usize;
    let index_of = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).ok();

    let escape = |escaped: &mut FxHashSet<u32>, class: u32| {
        if class != 0 && candidates.contains_key(&class) {
            escaped.insert(class);
        }
    };
    if function.plan.has_virtual_arguments {
        for index in 2..=function.key.arguments + 1 {
            escape(&mut escaped, ValueClasses::input(index));
        }
    }
    let escape_live_state =
        |escaped: &mut FxHashSet<u32>, state: &[u32], live_regs: u64, depth: usize| {
            for (r, &class) in state.iter().enumerate().take(register_count) {
                if live_regs & (1_u64 << r) != 0 {
                    escape(escaped, class);
                }
            }
            for slot in 0..depth {
                escape(escaped, state[MAX_REGISTERS + slot]);
            }
            escape(escaped, state[ACCUMULATOR_LOCATION]);
        };

    // Collect loop intervals `(header_idx, header_pc, latch_pc)` so lazy
    // materialization never fires for a virtual live across an enclosing loop.
    let loops: Vec<(usize, u32, u32)> = ops
        .iter()
        .filter_map(|op| {
            let target = op.target?;
            (target <= op.pc)
                .then(|| index_of(target).map(|header_idx| (header_idx, target, op.pc)))
                .flatten()
        })
        .collect();

    // Pass 1: operation-level escape checks.
    for (op_index, op) in ops.iter().enumerate() {
        if !reachable[op_index] {
            continue;
        }
        let state = classes.state(op_index);

        // Loop kernels execute outside this frame's SSA tracking.
        if opaque.contains(&op.pc) {
            for &class in state {
                escape(&mut escaped, class);
            }
        }

        // Cold blocks that can never reach `Step::Return` (e.g. `throw` paths)
        // jump straight to `miss` during lowering, materializing any live virtuals.
        if !can_return[op_index] {
            continue;
        }

        // Guard against self-clobbering: if an op produces a virtual class `res`
        // that is still live in `state` before the op runs, escape it.
        if matches!(op.step, Step::Construct(_) | Step::Call(_)) {
            let res = classes.result(op_index, 0);
            if candidates.contains_key(&res) {
                let live_regs = function.plan.live_registers(op.pc);
                let live_before = (0..register_count)
                    .any(|r| live_regs & (1_u64 << r) != 0 && state[r] == res)
                    || (0..op.depth).any(|slot| state[MAX_REGISTERS + slot] == res)
                    || state[ACCUMULATOR_LOCATION] == res;
                if live_before {
                    escaped.insert(res);
                }
            }
        }

        match op.step {
            Step::This(_)
            | Step::LexicalThis(_)
            | Step::Argument(_, _)
            | Step::Accumulator(_)
            | Step::FromAccumulator(_)
            | Step::Push(_)
            | Step::Pop(_)
            | Step::PopBinding
            | Step::DefVar(_)
            | Step::VirtualArguments(..)
            | Step::CheckReturn
            | Step::Jump
            | Step::LoopIteration
            | Step::Not(_)
            | Step::Primitive(
                Primitive::Move(_, _)
                | Primitive::Constant(_, _)
                | Primitive::BooleanBranch(_, _)
                | Primitive::NullishBranch(_, _),
            ) => {}
            Step::Load(_, src, ic_index) => {
                if selected.accessor_boundaries.contains(&op.pc) {
                    escape_live_state(
                        &mut escaped,
                        state,
                        function.plan.live_registers(op.pc),
                        op.depth,
                    );
                    continue;
                }
                let class = classes.register(op_index, src);
                if let Some(spec) = candidates.get(&class) {
                    let ic = &function.code().ic[ic_index];
                    let key: PropertyKey = ic.name.clone().into();
                    if spec.growing
                        && let Some(group) = growing_groups.get(&spec.group_key())
                        && let Some(&mask) = op_states.get(&(op_index, class))
                    {
                        let inherited_slots = ic.native_inherited_slots();
                        let mut any_supported = false;
                        let mut bits = mask;
                        while bits != 0 {
                            let s = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            if group.state_keys[s].contains(&key)
                                || inherited_slots.iter().any(|entry| {
                                    entry.receiver_shape() == group.state_shape_addrs[s]
                                })
                            {
                                any_supported = true;
                                break;
                            }
                        }
                        if !any_supported {
                            escaped.insert(class);
                        }
                    } else if spec.growing {
                        escaped.insert(class);
                    } else {
                        let own = spec.keys.contains(&key);
                        let inherited = !own
                            && ic
                                .native_inherited_slots()
                                .iter()
                                .any(|entry| entry.receiver_shape() == spec.final_shape_addr);
                        if !own && !inherited {
                            escaped.insert(class);
                        }
                    }
                }
            }
            Step::Store(target, src, ic_index) => {
                if selected.accessor_boundaries.contains(&op.pc) {
                    escape_live_state(
                        &mut escaped,
                        state,
                        function.plan.live_registers(op.pc),
                        op.depth,
                    );
                    continue;
                }
                // Virtuals cannot be stored into another object's property (no nested virtuals).
                escape(&mut escaped, classes.register(op_index, src));
                let target_class = classes.register(op_index, target);
                if let Some(spec) = candidates.get(&target_class) {
                    let key: PropertyKey = function.code().ic[ic_index].name.clone().into();
                    if spec.growing {
                        if !growing_groups.contains_key(&spec.group_key())
                            || !op_states.contains_key(&(op_index, target_class))
                            || !spec.keys.contains(&key)
                        {
                            escaped.insert(target_class);
                        }
                    } else if !spec.keys.contains(&key) {
                        escaped.insert(target_class);
                    }
                }
            }
            Step::Construct(argc) => {
                let materializes = selected.boundary_calls.contains(&op.pc)
                    || matches!(
                        selected.constructs.get(&op.pc),
                        Some(ConstructSite::Ordinary(site))
                            if matches!(site.target, Call::Native(_, _, true, _, _))
                    );
                if materializes {
                    escape_live_state(
                        &mut escaped,
                        state,
                        function.plan.live_registers(op.pc),
                        op.depth,
                    );
                } else {
                    let first = op.depth - argc - 2;
                    for slot in first..op.depth {
                        escape(&mut escaped, classes.operand(op_index, slot));
                    }
                }
            }
            Step::Call(argc) => {
                let first = op.depth - argc - 2;
                if selected.boundary_calls.contains(&op.pc) {
                    escape_live_state(
                        &mut escaped,
                        state,
                        function.plan.live_registers(op.pc),
                        op.depth,
                    );
                } else if let Some(site) = selected.calls.get(&op.pc) {
                    let materializes = site.boundary
                        || site.targets.iter().any(|target| {
                            matches!(
                                target,
                                Call::Native(_, _, true, _, _) | Call::NativeVmFrame(..)
                            ) || (matches!(target, Call::SelfRecursive(_)) && self_materializes)
                        });
                    if materializes {
                        escape_live_state(
                            &mut escaped,
                            state,
                            function.plan.live_registers(op.pc),
                            op.depth,
                        );
                    } else if site.fn_call.is_none()
                        && !site.targets.is_empty()
                        && site
                            .targets
                            .iter()
                            .all(|target| matches!(target, Call::Inline(..)))
                    {
                        // Callee function slot itself cannot be virtual.
                        escape(&mut escaped, classes.operand(op_index, first + 1));
                        for input_idx in 0..(argc + 2) {
                            if input_idx == 1 {
                                continue;
                            }
                            let class = classes.operand(op_index, first + input_idx);
                            if let Some(spec) = candidates.get(&class)
                                && !escaped.contains(&class)
                                && (spec.growing
                                    || site.targets.iter().any(|target| {
                                        let Call::Inline(callee, callee_selected) = target else {
                                            return true;
                                        };
                                        callee_input_escapes(
                                            callee,
                                            callee_selected,
                                            input_idx,
                                            spec,
                                            self_materializes,
                                        )
                                    }))
                            {
                                escaped.insert(class);
                            }
                        }
                    } else {
                        for slot in first..op.depth {
                            escape(&mut escaped, classes.operand(op_index, slot));
                        }
                    }
                } else {
                    for slot in first..op.depth {
                        escape(&mut escaped, classes.operand(op_index, slot));
                    }
                }
            }
            Step::Return => {
                let ret_class = classes.accumulator(op_index);
                if let Some(allowed) = allowed_return_class {
                    if ret_class != allowed {
                        escape(&mut escaped, ret_class);
                    }
                } else if matches!(classes.origin(ret_class), Some(ClassOrigin::Input(_))) {
                    // Input virtuals must keep caller identity, so never live-materialize on return.
                    escape(&mut escaped, ret_class);
                }
            }
            _ => {
                let mut reads = op.reads;
                while reads != 0 {
                    let reg = reads.trailing_zeros() as usize;
                    reads &= reads - 1;
                    escape(&mut escaped, state[reg]);
                }
            }
        }
    }

    // Pass 2: fixed-point CFG edge validation (virtual-to-virtual copies,
    // cold merge-loss lazy materialization, and loop root compaction limits).
    let mut live_locs: Vec<usize> =
        Vec::with_capacity(register_count + super::super::MAX_OPERANDS + 1);
    loop {
        let prev_len = escaped.len();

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
                live_locs.clear();
                for r in 0..register_count {
                    if succ_live & (1_u64 << r) != 0 {
                        live_locs.push(r);
                    }
                }
                for slot in 0..succ_op.depth {
                    live_locs.push(MAX_REGISTERS + slot);
                }
                live_locs.push(ACCUMULATOR_LOCATION);

                let pure_edge = is_pure_control_edge(pred_op, succ_pc);
                for &loc in &live_locs {
                    let src = after[loc];
                    let dst = succ_state[loc];
                    let src_ok =
                        src != 0 && candidates.contains_key(&src) && !escaped.contains(&src);
                    let dst_ok =
                        dst != 0 && candidates.contains_key(&dst) && !escaped.contains(&dst);
                    if dst_ok && src == dst {
                        continue;
                    }
                    if dst_ok && src_ok {
                        let compatible = candidates[&src].compatible_with(&candidates[&dst]);
                        let is_input = matches!(classes.origin(src), Some(ClassOrigin::Input(_)));
                        let aliased = live_locs
                            .iter()
                            .any(|&loc2| loc2 != loc && after[loc2] == src);
                        if !compatible || is_input || aliased {
                            escaped.insert(dst);
                        }
                    } else if dst_ok && !src_ok {
                        escaped.insert(dst);
                    } else if !dst_ok && src_ok {
                        let is_input = matches!(classes.origin(src), Some(ClassOrigin::Input(_)));
                        let identity_split = live_locs.iter().any(|&loc2| {
                            after[loc2] == src && {
                                let d2 = succ_state[loc2];
                                d2 != 0 && candidates.contains_key(&d2) && !escaped.contains(&d2)
                            }
                        });
                        let live_across_enclosing_loop =
                            loops.iter().any(|&(h_idx, h_pc, l_pc)| {
                                h_pc <= pred_op.pc
                                    && pred_op.pc <= l_pc
                                    && classes.state(h_idx).contains(&src)
                            });
                        if !pure_edge || is_input || identity_split || live_across_enclosing_loop {
                            escaped.insert(src);
                        }
                    }
                }
            }

            // Ensure `compact_loop_roots` never exceeds `MAX_LIVE_OWNERS`.
            if matches!(pred_op.step, Step::Jump)
                && let Some(target) = pred_op.target
                && target < pred_op.pc
                && let Some(target_idx) = index_of(target)
            {
                let target_live = function.plan.live_registers(target);
                let target_state = classes.state(target_idx);
                let mut total_slots = 0usize;
                let mut seen_virtuals: FxHashSet<u32> = FxHashSet::default();
                let mut count_loc = |loc: usize| {
                    let cls = target_state[loc];
                    if cls != 0 && candidates.contains_key(&cls) && !escaped.contains(&cls) {
                        if seen_virtuals.insert(cls) {
                            let spec = &candidates[&cls];
                            total_slots += spec.keys.len() + spec.deferred_field_count;
                        }
                    } else {
                        total_slots += 1;
                    }
                };
                for r in 0..register_count {
                    if target_live & (1_u64 << r) != 0 {
                        count_loc(r);
                    }
                }
                for slot in 0..pred_op.depth {
                    count_loc(MAX_REGISTERS + slot);
                }
                count_loc(ACCUMULATOR_LOCATION);
                if function.plan.lazy_vm_env {
                    total_slots += function.plan.own_scope_bindings as usize;
                }
                total_slots += escape::max_reusable_literal_slots(&function.plan);
                if total_slots > MAX_LIVE_OWNERS {
                    for cls in seen_virtuals {
                        escaped.insert(cls);
                    }
                }
            }
        }

        if escaped.len() == prev_len {
            break;
        }
    }

    escaped
}

/// Checks if an inlined `callee` returns a freshly constructed `FinalShapeInit`
/// object (possibly growing with post-construction stores and/or a deferred child)
/// on every `Step::Return` without letting it escape inside `callee`.
pub(super) fn callee_return_virtual(
    callee: &Function,
    callee_selected: &Selected,
    self_materializes: bool,
) -> Option<CalleeReturnVirtual> {
    let opaque = plan_opaque_pcs(callee, callee_selected);
    let classes = callee.plan.value_classes(callee.key.arguments + 2, &opaque);
    let can_return = &callee.plan.can_return;

    let mut ret_class: Option<u32> = None;
    let mut return_indices: Vec<usize> = Vec::new();
    for (op_index, op) in callee.plan.operations.iter().enumerate() {
        if matches!(op.step, Step::Return) {
            let class = classes.accumulator(op_index);
            if class == 0 {
                return None;
            }
            match ret_class {
                None => ret_class = Some(class),
                Some(prev) if prev == class => {}
                Some(_) => return None,
            }
            return_indices.push(op_index);
        }
    }
    let ret_class = ret_class?;
    let mut candidates = FxHashMap::default();
    let mut init_state_lists = FxHashMap::default();
    let mut extra_state_lists = FxHashMap::default();
    let mut local_metas = FxHashMap::default();
    let reachable = compute_reachable_ops(&callee.plan.operations, &opaque);
    let afters: Vec<_> = callee
        .plan
        .operations
        .iter()
        .enumerate()
        .map(|(idx, op)| classes.transfer_copy(idx, op))
        .collect();

    let gkey = match classes.origin(ret_class) {
        Some(ClassOrigin::Result(src_idx)) => {
            let src_op = &callee.plan.operations[src_idx];
            let (meta, deferred, init_lists, extra_lists, is_construct) = match src_op.step {
                Step::Construct(_) => {
                    let ConstructSite::Ordinary(site) =
                        callee_selected.constructs.get(&src_op.pc)?
                    else {
                        return None;
                    };
                    let meta = VirtualConstructMeta::prepare(site)?;
                    let deferred = detect_staged_deferred_child(site);
                    let init_keys = meta.template.keys.to_vec();
                    (meta, deferred, vec![init_keys], Vec::new(), true)
                }
                Step::Call(_) => {
                    let site = callee_selected.calls.get(&src_op.pc)?;
                    if site.boundary
                        || site.fn_call.is_some()
                        || site.targets.is_empty()
                        || !site.targets.iter().all(|t| matches!(t, Call::Inline(..)))
                    {
                        return None;
                    }
                    let mut combined: Option<CalleeReturnVirtual> = None;
                    for target in &site.targets {
                        let Call::Inline(sub_callee, sub_selected) = target else {
                            return None;
                        };
                        let crv =
                            callee_return_virtual(sub_callee, sub_selected, self_materializes)?;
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
                                    return None;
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
                    let combined = combined?;
                    (
                        combined.meta,
                        combined.deferred,
                        combined.exit_key_lists,
                        combined.all_key_lists,
                        false,
                    )
                }
                _ => return None,
            };

            let deferred_key = deferred
                .as_ref()
                .map(|d| (d.key.clone(), d.child_meta.template.final_shape_addr));
            let deferred_field_count = deferred
                .as_ref()
                .map_or(0, |d| d.child_meta.template.keys.len());
            let spec = VirtualSpec {
                base_shape_addr: meta.base_shape_addr,
                final_shape_addr: meta.template.final_shape_addr,
                keys: Rc::clone(&meta.template.keys),
                deferred_key,
                deferred_field_count,
                growing: init_lists.len() > 1 || extra_lists.len() > 1,
            };
            let gkey = spec.group_key();
            candidates.insert(ret_class, spec);
            init_state_lists.insert(ret_class, init_lists);
            if !extra_lists.is_empty() {
                extra_state_lists.insert(ret_class, extra_lists);
            }
            local_metas.insert(ret_class, (src_op.pc, is_construct, meta, deferred));
            gkey
        }
        Some(ClassOrigin::Merge(_)) => {
            for (op_index, op) in callee.plan.operations.iter().enumerate() {
                if !can_return[op_index] {
                    continue;
                }
                match op.step {
                    Step::Construct(_) => {
                        if let Some(ConstructSite::Ordinary(site)) =
                            callee_selected.constructs.get(&op.pc)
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
                        if let Some(site) = callee_selected.calls.get(&op.pc)
                            && !site.boundary
                            && site.fn_call.is_none()
                            && !site.targets.is_empty()
                            && site.targets.iter().all(|t| matches!(t, Call::Inline(..)))
                        {
                            let mut combined: Option<CalleeReturnVirtual> = None;
                            let mut all_ok = true;
                            for target in &site.targets {
                                let Call::Inline(sub_callee, sub_selected) = target else {
                                    all_ok = false;
                                    break;
                                };
                                let Some(crv) = callee_return_virtual(
                                    sub_callee,
                                    sub_selected,
                                    self_materializes,
                                ) else {
                                    all_ok = false;
                                    break;
                                };
                                match &mut combined {
                                    None => combined = Some(crv),
                                    Some(prev) => {
                                        let prev_def = prev.deferred.as_ref().map(|d| {
                                            (&d.key, d.child_meta.template.final_shape_addr)
                                        });
                                        let cur_def = crv.deferred.as_ref().map(|d| {
                                            (&d.key, d.child_meta.template.final_shape_addr)
                                        });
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
                                let deferred_key = crv.deferred.as_ref().map(|d| {
                                    (d.key.clone(), d.child_meta.template.final_shape_addr)
                                });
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
            if candidates.is_empty() {
                return None;
            }
            propagate_merge_virtuals(
                callee,
                &classes,
                &opaque,
                &reachable,
                can_return,
                &afters,
                &mut candidates,
            );
            candidates.get(&ret_class)?.group_key()
        }
        _ => return None,
    };

    let (growing_groups, op_states) = discover_growing_states(
        callee,
        &classes,
        &reachable,
        can_return,
        &afters,
        &mut candidates,
        &init_state_lists,
        &extra_state_lists,
        &mut local_metas,
        None,
    );

    let escaped = find_escaped_classes(
        callee,
        callee_selected,
        &classes,
        &opaque,
        &reachable,
        can_return,
        &afters,
        &candidates,
        &growing_groups,
        &op_states,
        Some(ret_class),
        self_materializes,
    );
    if escaped.contains(&ret_class) {
        return None;
    }

    let (meta, deferred) = if let Some((_, _, meta, deferred)) = local_metas.remove(&ret_class) {
        (meta, deferred)
    } else {
        local_metas
            .into_iter()
            .find_map(|(cls, (_, _, meta, deferred))| {
                candidates
                    .get(&cls)
                    .is_some_and(|spec| spec.group_key() == gkey)
                    .then_some((meta, deferred))
            })?
    };
    if let Some(group) = growing_groups.get(&gkey) {
        let mut exit_mask = 0u32;
        for &ret_idx in &return_indices {
            if let Some(&m) = op_states.get(&(ret_idx, ret_class)) {
                exit_mask |= m;
            }
        }
        let mut exit_key_lists = Vec::new();
        let mut bits = exit_mask;
        while bits != 0 {
            let s = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            exit_key_lists.push(group.state_keys[s].to_vec());
        }
        if exit_key_lists.is_empty() {
            return None;
        }
        let all_key_lists = group.state_keys.iter().map(|ks| ks.to_vec()).collect();
        Some(CalleeReturnVirtual {
            meta,
            deferred,
            exit_key_lists,
            all_key_lists,
        })
    } else {
        let keys = meta.template.keys.to_vec();
        Some(CalleeReturnVirtual {
            meta,
            deferred,
            exit_key_lists: vec![keys.clone()],
            all_key_lists: vec![keys],
        })
    }
}

/// Returns `true` if passing a virtual object with `spec` as `input_idx` into
/// inlined `callee` causes it to escape.
pub(super) fn callee_input_escapes(
    callee: &Function,
    callee_selected: &Selected,
    input_idx: usize,
    spec: &VirtualSpec,
    self_materializes: bool,
) -> bool {
    if callee_selected.materializes
        || !callee_selected.virtual_closures.is_empty()
        || input_idx >= callee.key.arguments + 2
        || spec.growing
    {
        return true;
    }
    let opaque = plan_opaque_pcs(callee, callee_selected);
    let classes = callee.plan.value_classes(callee.key.arguments + 2, &opaque);
    let can_return = &callee.plan.can_return;
    let input_class = ValueClasses::input(input_idx);
    let mut candidates = FxHashMap::default();
    candidates.insert(input_class, spec.clone());
    let reachable = compute_reachable_ops(&callee.plan.operations, &opaque);
    let afters: Vec<_> = callee
        .plan
        .operations
        .iter()
        .enumerate()
        .map(|(idx, op)| classes.transfer_copy(idx, op))
        .collect();
    let empty_groups = FxHashMap::default();
    let empty_states = FxHashMap::default();
    let escaped = find_escaped_classes(
        callee,
        callee_selected,
        &classes,
        &opaque,
        &reachable,
        can_return,
        &afters,
        &candidates,
        &empty_groups,
        &empty_states,
        None,
        self_materializes,
    );
    escaped.contains(&input_class)
}

/// Returns `true` if a LIFO scratch-backed `VirtualArray` (either standalone
/// classes in `seed_array_classes` or loaded from `seed_vobj_deferred = Some((vobj_cls, key))`)
/// escapes `function` or violates scratch-array invariants.
#[allow(clippy::too_many_arguments)]
pub(super) fn virtual_array_escapes(
    function: &Function,
    selected: &Selected,
    classes: &ValueClasses,
    opaque: &FxHashSet<u32>,
    reachable: &[bool],
    can_return: &[bool],
    afters: &[[u32; super::super::VALUE_LOCATIONS]],
    seed_array_classes: &[u32],
    seed_vobj_deferred: Option<(u32, &PropertyKey)>,
    self_materializes: bool,
    depth: u8,
) -> bool {
    if depth > 8 {
        return true;
    }
    let ops = &function.plan.operations;
    let register_count = function.code().register_count as usize;
    let index_of = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).ok();
    let array_shape_addr = function
        .realm
        .intrinsics()
        .templates()
        .array()
        .shape()
        .jit_raw_shape(false);

    let mut array_classes: FxHashSet<u32> = seed_array_classes.iter().copied().collect();
    if let Some((vobj_cls, def_key)) = seed_vobj_deferred {
        for (op_index, op) in ops.iter().enumerate() {
            if !reachable[op_index] || !can_return[op_index] {
                continue;
            }
            match op.step {
                Step::Load(_, src, ic_index) => {
                    if classes.register(op_index, src) == vobj_cls {
                        let key: PropertyKey = function.code().ic[ic_index].name.clone().into();
                        if key == *def_key {
                            let dst_cls = classes.result(op_index, 0);
                            if dst_cls == 0 {
                                return true;
                            }
                            array_classes.insert(dst_cls);
                        }
                    }
                }
                Step::Store(target, _, ic_index)
                    if classes.register(op_index, target) == vobj_cls =>
                {
                    let key: PropertyKey = function.code().ic[ic_index].name.clone().into();
                    if key == *def_key {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }

    if function.plan.has_virtual_arguments {
        for index in 2..=function.key.arguments + 1 {
            if array_classes.contains(&ValueClasses::input(index)) {
                return true;
            }
        }
    }

    let live_contains_array = |state: &[u32], live_regs: u64, op_depth: usize| -> bool {
        for (r, &cls) in state.iter().enumerate().take(register_count) {
            if live_regs & (1_u64 << r) != 0 && array_classes.contains(&cls) {
                return true;
            }
        }
        for slot in 0..op_depth {
            if array_classes.contains(&state[MAX_REGISTERS + slot]) {
                return true;
            }
        }
        array_classes.contains(&state[ACCUMULATOR_LOCATION])
    };

    for (op_index, op) in ops.iter().enumerate() {
        if !reachable[op_index] {
            continue;
        }
        let state = classes.state(op_index);
        if opaque.contains(&op.pc) && state.iter().any(|c| array_classes.contains(c)) {
            return true;
        }
        if !can_return[op_index] {
            continue;
        }
        if matches!(
            op.step,
            Step::NewArray(_) | Step::Construct(_) | Step::Call(_)
        ) {
            let res = classes.result(op_index, 0);
            if array_classes.contains(&res)
                && live_contains_array(state, function.plan.live_registers(op.pc), op.depth)
            {
                return true;
            }
        }
        match op.step {
            Step::This(_)
            | Step::LexicalThis(_)
            | Step::Argument(_, _)
            | Step::Accumulator(_)
            | Step::FromAccumulator(_)
            | Step::Push(_)
            | Step::Pop(_)
            | Step::PopBinding
            | Step::DefVar(_)
            | Step::VirtualArguments(..)
            | Step::CheckReturn
            | Step::Jump
            | Step::LoopIteration
            | Step::Length(_, _, _)
            | Step::Primitive(Primitive::Move(_, _) | Primitive::Constant(_, _)) => {}
            Step::Load(_, src, ic_index) => {
                if selected.accessor_boundaries.contains(&op.pc) {
                    if live_contains_array(state, function.plan.live_registers(op.pc), op.depth) {
                        return true;
                    }
                    continue;
                }
                let cls = classes.register(op_index, src);
                if array_classes.contains(&cls) {
                    let ic = &function.code().ic[ic_index];
                    let is_len = ic.name == StaticJsStrings::LENGTH;
                    let is_inherited = !is_len
                        && ic
                            .native_inherited_slots()
                            .iter()
                            .any(|entry| entry.receiver_shape() == array_shape_addr);
                    if !is_len && !is_inherited {
                        return true;
                    }
                }
            }
            Step::LoadIndexed(_, _, index, _) => {
                if array_classes.contains(&classes.register(op_index, index)) {
                    return true;
                }
            }
            Step::StoreIndexed(_, index, src, _) => {
                if array_classes.contains(&classes.register(op_index, index))
                    || array_classes.contains(&classes.register(op_index, src))
                {
                    return true;
                }
            }
            Step::Construct(argc) => {
                let materializes = selected.boundary_calls.contains(&op.pc)
                    || matches!(
                        selected.constructs.get(&op.pc),
                        Some(ConstructSite::Ordinary(site))
                            if matches!(site.target, Call::Native(_, _, true, _, _))
                    );
                if materializes
                    && live_contains_array(state, function.plan.live_registers(op.pc), op.depth)
                {
                    return true;
                }
                let first = op.depth - argc - 2;
                for slot in first..op.depth {
                    if array_classes.contains(&classes.operand(op_index, slot)) {
                        return true;
                    }
                }
            }
            Step::Call(argc) => {
                let first = op.depth - argc - 2;
                if selected.boundary_calls.contains(&op.pc) {
                    if live_contains_array(state, function.plan.live_registers(op.pc), op.depth) {
                        return true;
                    }
                } else if let Some((_, kind)) = selected.intrinsics.get(&op.pc) {
                    match kind {
                        Intrinsic::ArrayPush if argc == 1 => {
                            if array_classes.contains(&classes.operand(op_index, first + 1))
                                || array_classes.contains(&classes.operand(op_index, first + 2))
                            {
                                return true;
                            }
                        }
                        Intrinsic::ArrayPop if argc == 0 => {
                            if array_classes.contains(&classes.operand(op_index, first + 1)) {
                                return true;
                            }
                        }
                        _ => {
                            for slot in first..op.depth {
                                if array_classes.contains(&classes.operand(op_index, slot)) {
                                    return true;
                                }
                            }
                        }
                    }
                } else if let Some(site) = selected.calls.get(&op.pc) {
                    let materializes = site.boundary
                        || site.targets.iter().any(|target| {
                            matches!(
                                target,
                                Call::Native(_, _, true, _, _) | Call::NativeVmFrame(..)
                            ) || (matches!(target, Call::SelfRecursive(_)) && self_materializes)
                        });
                    if materializes
                        && live_contains_array(state, function.plan.live_registers(op.pc), op.depth)
                    {
                        return true;
                    }
                    if site.fn_call.is_none()
                        && !site.targets.is_empty()
                        && site
                            .targets
                            .iter()
                            .all(|target| matches!(target, Call::Inline(..)))
                    {
                        if array_classes.contains(&classes.operand(op_index, first + 1)) {
                            return true;
                        }
                        for input_idx in 0..(argc + 2) {
                            if input_idx == 1 {
                                continue;
                            }
                            let cls = classes.operand(op_index, first + input_idx);
                            if array_classes.contains(&cls) {
                                for target in &site.targets {
                                    let Call::Inline(callee, callee_sel) = target else {
                                        return true;
                                    };
                                    if callee_virtual_array_input_escapes(
                                        callee,
                                        callee_sel,
                                        input_idx,
                                        self_materializes,
                                        depth + 1,
                                    ) {
                                        return true;
                                    }
                                }
                            } else if let Some((vobj_cls, def_key)) = seed_vobj_deferred
                                && cls == vobj_cls
                            {
                                for target in &site.targets {
                                    let Call::Inline(callee, callee_sel) = target else {
                                        return true;
                                    };
                                    if callee_deferred_array_escapes(
                                        callee,
                                        callee_sel,
                                        input_idx,
                                        def_key,
                                        self_materializes,
                                        depth + 1,
                                    ) {
                                        return true;
                                    }
                                }
                            }
                        }
                    } else {
                        for slot in first..op.depth {
                            let cls = classes.operand(op_index, slot);
                            if array_classes.contains(&cls)
                                || seed_vobj_deferred.is_some_and(|(vc, _)| vc == cls)
                            {
                                return true;
                            }
                        }
                    }
                } else {
                    for slot in first..op.depth {
                        let cls = classes.operand(op_index, slot);
                        if array_classes.contains(&cls)
                            || seed_vobj_deferred.is_some_and(|(vc, _)| vc == cls)
                        {
                            return true;
                        }
                    }
                }
            }
            Step::Return => {
                if array_classes.contains(&classes.accumulator(op_index)) {
                    return true;
                }
            }
            _ => {
                let mut reads = op.reads;
                while reads != 0 {
                    let reg = reads.trailing_zeros() as usize;
                    reads &= reads - 1;
                    if array_classes.contains(&state[reg]) {
                        return true;
                    }
                }
            }
        }
    }

    // Verify no CFG edge mixes a virtual array with a non-virtual or different class.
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
            let check_loc = |loc: usize| -> bool {
                let src = after[loc];
                let dst = succ_state[loc];
                let s_arr = array_classes.contains(&src);
                let d_arr = array_classes.contains(&dst);
                (s_arr != d_arr) || (d_arr && src != dst)
            };
            for r in 0..register_count {
                if succ_live & (1_u64 << r) != 0 && check_loc(r) {
                    return true;
                }
            }
            for slot in 0..succ_op.depth {
                if check_loc(MAX_REGISTERS + slot) {
                    return true;
                }
            }
            if check_loc(ACCUMULATOR_LOCATION) {
                return true;
            }
        }
    }

    false
}

pub(super) fn callee_virtual_array_input_escapes(
    callee: &Function,
    callee_selected: &Selected,
    input_idx: usize,
    self_materializes: bool,
    depth: u8,
) -> bool {
    if callee_selected.materializes
        || !callee_selected.virtual_closures.is_empty()
        || input_idx >= callee.key.arguments + 2
    {
        return true;
    }
    let opaque = plan_opaque_pcs(callee, callee_selected);
    let classes = callee.plan.value_classes(callee.key.arguments + 2, &opaque);
    let can_return = &callee.plan.can_return;
    let reachable = compute_reachable_ops(&callee.plan.operations, &opaque);
    let afters: Vec<_> = callee
        .plan
        .operations
        .iter()
        .enumerate()
        .map(|(idx, op)| classes.transfer_copy(idx, op))
        .collect();
    let input_class = ValueClasses::input(input_idx);
    virtual_array_escapes(
        callee,
        callee_selected,
        &classes,
        &opaque,
        &reachable,
        can_return,
        &afters,
        &[input_class],
        None,
        self_materializes,
        depth,
    )
}

pub(super) fn callee_deferred_array_escapes(
    callee: &Function,
    callee_selected: &Selected,
    input_idx: usize,
    def_key: &PropertyKey,
    self_materializes: bool,
    depth: u8,
) -> bool {
    if callee_selected.materializes
        || !callee_selected.virtual_closures.is_empty()
        || input_idx >= callee.key.arguments + 2
    {
        return true;
    }
    let opaque = plan_opaque_pcs(callee, callee_selected);
    let classes = callee.plan.value_classes(callee.key.arguments + 2, &opaque);
    let can_return = &callee.plan.can_return;
    let reachable = compute_reachable_ops(&callee.plan.operations, &opaque);
    let afters: Vec<_> = callee
        .plan
        .operations
        .iter()
        .enumerate()
        .map(|(idx, op)| classes.transfer_copy(idx, op))
        .collect();
    let input_class = ValueClasses::input(input_idx);
    virtual_array_escapes(
        callee,
        callee_selected,
        &classes,
        &opaque,
        &reachable,
        can_return,
        &afters,
        &[],
        Some((input_class, def_key)),
        self_materializes,
        depth,
    )
}
