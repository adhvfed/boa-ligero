//! Declares cached slots and guards before any block is emitted.

use super::*;

impl Emitter<'_, '_> {
    /// Pre-scans `function` and all inlined callees for `SharedShape`s whose
    /// `SlotRep` may be relied upon during emission, so `emit_field_rep_check_point`
    /// can emit inline `FIELD_REP_GEN` checks before `emit_miss` seals cold blocks
    /// (and emit zero IR when no narrow `SlotRep` can be used).
    pub(super) fn predeclare_field_reps(&mut self, function: &Function, selected: &Selected) {
        use crate::object::shape::shared_shape::SlotRep;
        fn push_addr(out: &mut Vec<usize>, addr: usize) {
            if !out.contains(&addr) {
                out.push(addr);
            }
        }
        fn scan(
            function: &Function,
            selected: &Selected,
            ic_fallback_sites: &FxHashSet<(u64, u32)>,
            out: &mut Vec<usize>,
            has_stability: &mut bool,
            has_array_alloc: &mut bool,
            has_array_push_pop: &mut bool,
        ) {
            for op in &function.plan.operations {
                if selected.accessor_boundaries.contains(&op.pc) {
                    continue;
                }
                match op.step {
                    Step::Load(_, _, index) => {
                        let ic = &function.code().ic[index];
                        let own = ic.native_own_snapshots();
                        for entry in &own {
                            if entry.slot_rep() != SlotRep::Any {
                                push_addr(out, entry.shared_shape().to_addr_usize());
                                if entry.stable_slot_shape().is_some() {
                                    *has_stability = true;
                                }
                            }
                        }
                    }
                    Step::Store(_, _, index) => {
                        let ic = &function.code().ic[index];
                        for entry in ic.native_own_snapshots() {
                            if entry.writable && entry.slot_rep() != SlotRep::Any {
                                push_addr(out, entry.shared_shape().to_addr_usize());
                            }
                        }
                        if is_speculative_store_ic(ic_fallback_sites, function, op.pc, index)
                            && !ic.megamorphic.get()
                        {
                            for tr in ic.native_write_transitions() {
                                if tr.after_slot_rep() != SlotRep::Any {
                                    push_addr(out, tr.after_shared_shape().to_addr_usize());
                                }
                            }
                        }
                    }
                    Step::Call(_) => {
                        if let Some((_, Intrinsic::ArrayPush | Intrinsic::ArrayPop)) =
                            selected.intrinsics.get(&op.pc)
                        {
                            *has_array_push_pop = true;
                        }
                        if let Some(site) = selected.calls.get(&op.pc) {
                            for call in &site.targets {
                                if let Call::Inline(callee, callee_selected) = call {
                                    scan(
                                        callee,
                                        callee_selected,
                                        ic_fallback_sites,
                                        out,
                                        has_stability,
                                        has_array_alloc,
                                        has_array_push_pop,
                                    );
                                }
                            }
                        } else if let Some(site) = selected.virtual_closures.get(&op.pc) {
                            scan(
                                &site.callee,
                                &site.selected,
                                ic_fallback_sites,
                                out,
                                has_stability,
                                has_array_alloc,
                                has_array_push_pop,
                            );
                        }
                    }
                    Step::NewArray(_) => {
                        *has_array_alloc = true;
                    }
                    Step::Construct(_) => match selected.constructs.get(&op.pc) {
                        Some(ConstructSite::Array { .. }) => {
                            *has_array_alloc = true;
                        }
                        Some(ConstructSite::Ordinary(site)) => {
                            if let Call::Inline(callee, callee_selected) = &site.target {
                                scan(
                                    callee,
                                    callee_selected,
                                    ic_fallback_sites,
                                    out,
                                    has_stability,
                                    has_array_alloc,
                                    has_array_push_pop,
                                );
                            }
                        }
                        None => {}
                    },
                    _ => {}
                }
            }
        }
        if !self.allow_speculate_ic {
            return;
        }
        let mut has_array_alloc = false;
        let mut has_array_push_pop = false;
        scan(
            function,
            selected,
            &self.ic_fallback_sites,
            &mut self.potential_field_rep_shapes,
            &mut self.has_stability_deps,
            &mut has_array_alloc,
            &mut has_array_push_pop,
        );
        if has_array_alloc && has_array_push_pop {
            let array_shape = function.realm.intrinsics().templates().array().shape();
            if array_shape.is_stable() && array_shape.is_ordinary_named_reads() {
                self.has_stability_deps = true;
            }
        }
    }

    /// Pre-declares cached global and constant-object slot variables for slots
    /// loaded more than once or inside a loop body, so every `clobber()` /
    /// store / loop backedge sees and invalidates them uniformly.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn predeclare_global_values(
        &mut self,
        function: &Function,
        selected: &Selected,
        allow_epoch: bool,
        written_shared_shapes: &FxHashSet<usize>,
        written_global_slots: &FxHashSet<(usize, u32)>,
        new_const_shared_shapes: &mut Vec<usize>,
        new_const_global_slots: &mut Vec<(usize, u32)>,
    ) {
        const MAX_CACHED_GLOBALS: usize = 48;
        const MAX_CACHED_CONST_GLOBALS: usize = 64;
        fn collect_writes(
            function: &Function,
            selected: &Selected,
            written_globals: &mut FxHashSet<(usize, u32)>,
            stored_names: &mut FxHashSet<JsString>,
        ) {
            for op in &function.plan.operations {
                if selected.accessor_boundaries.contains(&op.pc) {
                    continue;
                }
                match op.step {
                    Step::Store(_, _, index) => {
                        stored_names.insert(function.code().ic[index].name.clone());
                    }
                    Step::StoreGlobal(_, _, Some(cache)) => {
                        if let Some(access) = function.global_slot(cache) {
                            written_globals.insert((access.object, access.field.index));
                        }
                    }
                    Step::StoreCapturedGlobal(_, BindingRef::Global { ic_index }) => {
                        if let Some(access) = function.global_slot(ic_index as usize) {
                            written_globals.insert((access.object, access.field.index));
                        }
                    }
                    Step::Call(_) => {
                        if let Some(site) = selected.calls.get(&op.pc) {
                            for call in &site.targets {
                                if let Call::Inline(callee, callee_selected) = call {
                                    collect_writes(
                                        callee,
                                        callee_selected,
                                        written_globals,
                                        stored_names,
                                    );
                                }
                            }
                        } else if let Some(site) = selected.virtual_closures.get(&op.pc) {
                            collect_writes(
                                &site.callee,
                                &site.selected,
                                written_globals,
                                stored_names,
                            );
                        }
                    }
                    Step::Construct(_) => {
                        if let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                            && let Call::Inline(callee, callee_selected) = &site.target
                        {
                            collect_writes(callee, callee_selected, written_globals, stored_names);
                        }
                    }
                    _ => {}
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn collect_reads(
            function: &Function,
            selected: &Selected,
            in_loop: bool,
            skip_const_globals: &FxHashSet<(usize, u32)>,
            self_written_globals: &WrittenGlobals,
            stored_names: &FxHashSet<JsString>,
            input_const_objects: &[Option<JsObject>],
            counts: &mut FxHashMap<GlobalValueKey, (u32, bool, bool, JsString)>,
        ) {
            let loops: Vec<_> = function
                .plan
                .operations
                .iter()
                .filter_map(|op| {
                    op.target
                        .filter(|&target| target <= op.pc)
                        .map(|t| t..=op.pc)
                })
                .collect();
            let empty_opaque = FxHashSet::default();
            let classes = function
                .plan
                .value_classes(function.key.arguments + 2, &empty_opaque);
            let mut const_objs: FxHashMap<u32, JsObject> = FxHashMap::default();
            for (idx, opt) in input_const_objects.iter().enumerate() {
                if let Some(obj) = opt {
                    const_objs.insert(ValueClasses::input(idx), obj.clone());
                }
            }
            let is_self_written = |obj: usize, idx: u32| {
                matches!(
                    self_written_globals,
                    WrittenGlobals::Slots(slots) if slots.contains(&(obj, idx))
                )
            };
            for (op_index, op) in function.plan.operations.iter().enumerate() {
                let op_in_loop = in_loop || loops.iter().any(|range| range.contains(&op.pc));
                match op.step {
                    Step::Global(_, _, Some(cache)) => {
                        if let Some((access, snapshot)) = function.global_slot_with_snapshot(cache)
                        {
                            let key = (
                                holder_key(access.object, &access.field, 0),
                                access.field.index,
                            );
                            let not_written = !skip_const_globals
                                .contains(&(access.object, access.field.index))
                                && !is_self_written(access.object, access.field.index);
                            let is_const = not_written
                                && (function.global_primitive_const(cache).is_some()
                                    || snapshot.is_some());
                            let prop_name = function.code().ic[cache].name.clone();
                            let entry = counts
                                .entry(key)
                                .or_insert_with(|| (0, false, true, prop_name));
                            entry.0 = entry.0.saturating_add(1);
                            entry.1 |= op_in_loop;
                            entry.2 &= is_const;
                            if not_written
                                && let Some(val) = snapshot
                                && let Some(obj) = val.as_object()
                            {
                                let dst_class = classes.result(op_index, 0);
                                if dst_class != 0 {
                                    const_objs.insert(dst_class, obj);
                                }
                            }
                        }
                    }
                    Step::CaptureGlobalLocator(Some(_), _, Some(cache)) => {
                        if let Some(access) = function.global_slot(cache) {
                            let key = (
                                holder_key(access.object, &access.field, 0),
                                access.field.index,
                            );
                            let prop_name = function.code().ic[cache].name.clone();
                            let entry = counts
                                .entry(key)
                                .or_insert_with(|| (0, false, true, prop_name));
                            entry.0 = entry.0.saturating_add(1);
                            entry.1 |= op_in_loop;
                            entry.2 = false;
                        }
                    }
                    Step::Load(_, src, index) => {
                        let src_class = classes.register(op_index, src);
                        if let Some(recv_obj) = const_objs.get(&src_class).cloned() {
                            let name = &function.code().ic[index].name;
                            let prop_key: PropertyKey = name.clone().into();
                            if !stored_names.contains(name)
                                && let Some((access, const_val)) =
                                    function.const_object_slot(&recv_obj, &prop_key)
                                && !skip_const_globals
                                    .contains(&(access.object, access.field.index))
                                && !is_self_written(access.object, access.field.index)
                            {
                                let key = (
                                    holder_key(access.object, &access.field, 0),
                                    access.field.index,
                                );
                                let entry = counts
                                    .entry(key)
                                    .or_insert_with(|| (0, false, true, name.clone()));
                                entry.0 = entry.0.saturating_add(1);
                                entry.1 |= op_in_loop;
                                if let ConstSlotValue::Snapshot(val) = const_val
                                    && let Some(val_obj) = val.as_object()
                                {
                                    let dst_class = classes.result(op_index, 0);
                                    if dst_class != 0 {
                                        const_objs.insert(dst_class, val_obj);
                                    }
                                }
                            }
                        }
                    }
                    Step::Call(argc) => {
                        if let Some(site) = selected.calls.get(&op.pc) {
                            let first = op.depth - argc - 2;
                            let callee_inputs: Vec<Option<JsObject>> = if site.fn_call.is_some() {
                                let mut v = Vec::with_capacity(argc.saturating_sub(1) + 2);
                                if argc >= 1 {
                                    let c = classes.operand(op_index, first + 2);
                                    v.push(const_objs.get(&c).cloned());
                                } else {
                                    v.push(None);
                                }
                                v.push(None);
                                if argc >= 2 {
                                    for slot in (first + 3)..op.depth {
                                        let c = classes.operand(op_index, slot);
                                        v.push(const_objs.get(&c).cloned());
                                    }
                                }
                                v
                            } else {
                                (first..op.depth)
                                    .map(|slot| {
                                        let c = classes.operand(op_index, slot);
                                        const_objs.get(&c).cloned()
                                    })
                                    .collect()
                            };
                            for call in &site.targets {
                                if let Call::Inline(callee, callee_selected) = call {
                                    collect_reads(
                                        callee,
                                        callee_selected,
                                        op_in_loop,
                                        skip_const_globals,
                                        self_written_globals,
                                        stored_names,
                                        &callee_inputs,
                                        counts,
                                    );
                                }
                            }
                        } else if let Some(site) = selected.virtual_closures.get(&op.pc) {
                            collect_reads(
                                &site.callee,
                                &site.selected,
                                op_in_loop || site.has_tail_calls,
                                skip_const_globals,
                                self_written_globals,
                                stored_names,
                                &[],
                                counts,
                            );
                        }
                    }
                    Step::Construct(_) => {
                        if let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                            && let Call::Inline(callee, callee_selected) = &site.target
                        {
                            collect_reads(
                                callee,
                                callee_selected,
                                op_in_loop,
                                skip_const_globals,
                                self_written_globals,
                                stored_names,
                                &[],
                                counts,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }

        collect_writes(
            function,
            selected,
            &mut self.skip_const_globals,
            &mut self.self_stored_names,
        );
        let mut counts = FxHashMap::default();
        collect_reads(
            function,
            selected,
            false,
            &self.skip_const_globals,
            &self.self_written_globals,
            &self.self_stored_names,
            &[],
            &mut counts,
        );
        let mut const_chosen: Vec<_> = Vec::new();
        let mut mut_chosen: Vec<_> = Vec::new();
        for (key, (count, in_loop, always_const, name)) in counts {
            if !(in_loop || count >= 2 || always_const) {
                continue;
            }
            if always_const {
                let (hkey, slot_index) = key;
                let epoch_ok = allow_epoch
                    && (hkey.1 != Shape::JIT_SHARED_TAG
                        || !written_shared_shapes.contains(&hkey.2))
                    && !written_global_slots.contains(&(hkey.0, slot_index));
                if epoch_ok {
                    self.const_global_epoch_keys.insert(key);
                    new_const_global_slots.push((hkey.0, slot_index));
                    if hkey.1 == Shape::JIT_SHARED_TAG {
                        new_const_shared_shapes.push(hkey.2);
                    }
                } else {
                    const_chosen.push((key, count, in_loop, name));
                }
            } else {
                mut_chosen.push((key, count, in_loop));
            }
        }
        const_chosen.sort_unstable_by_key(|(key, count, in_loop, _)| {
            (std::cmp::Reverse(*in_loop), std::cmp::Reverse(*count), *key)
        });
        const_chosen.truncate(MAX_CACHED_CONST_GLOBALS);
        mut_chosen.sort_unstable_by_key(|&(key, count, in_loop)| {
            (std::cmp::Reverse(in_loop), std::cmp::Reverse(count), key)
        });
        mut_chosen.truncate(MAX_CACHED_GLOBALS);
        if const_chosen.is_empty() && mut_chosen.is_empty() {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        if !const_chosen.is_empty() {
            let (mask_var, base_bit, all_bits) = self.alloc_valid_mask_range(const_chosen.len());
            self.const_global_valid_mask = Some(mask_var);
            self.const_global_all_bits = all_bits;
            for (bit_idx, (key, _, _, name)) in const_chosen.into_iter().enumerate() {
                let (hkey, slot_index) = key;
                let bit_mask = 1u64 << (base_bit + bit_idx as u32);
                self.const_global_bits.insert(key, bit_mask);
                if hkey.1 == Shape::JIT_SHARED_TAG {
                    self.const_global_shared_mask |= bit_mask;
                    *self
                        .const_global_shared_by_slot
                        .entry((hkey.2, slot_index))
                        .or_default() |= bit_mask;
                }
                *self
                    .const_global_by_object_slot
                    .entry((hkey.0, slot_index))
                    .or_default() |= bit_mask;
                *self.const_global_by_name.entry(name).or_default() |= bit_mask;
            }
        }
        for (key, _, _) in mut_chosen {
            let (hkey, _) = key;
            let holder = *self.holders.entry(hkey).or_insert_with(|| {
                let var = self.builder.declare_var(WORD);
                self.builder.def_var(var, zero);
                var
            });
            let _ = holder;
            let valid = self.builder.declare_var(WORD);
            let bits = self.builder.declare_var(WORD);
            self.builder.def_var(valid, zero);
            self.builder.def_var(bits, zero);
            self.global_values.insert(
                key,
                GlobalValueCache {
                    valid,
                    bits,
                    shape_tag: hkey.1,
                },
            );
        }
    }

    /// Pre-declares a single 64-bit validity bitmask for inherited prototype
    /// slots loaded inside loops or multiple times, so repeated method lookups
    /// skip prototype holder checks and slot value loads/comparisons once verified.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn predeclare_inherited_values(
        &mut self,
        function: &Function,
        selected: &Selected,
        allow_epoch: bool,
        written_shared_shapes: &FxHashSet<usize>,
        written_global_slots: &FxHashSet<(usize, u32)>,
        new_const_shared_shapes: &mut Vec<usize>,
        new_const_global_slots: &mut Vec<(usize, u32)>,
    ) {
        const MAX_CACHED_INHERITED: usize = 64;
        fn collect(
            function: &Function,
            selected: &Selected,
            in_loop: bool,
            counts: &mut FxHashMap<InheritedValueKey, (u32, bool, JsString)>,
        ) {
            let loops: Vec<_> = function
                .plan
                .operations
                .iter()
                .filter_map(|op| {
                    op.target
                        .filter(|&target| target <= op.pc)
                        .map(|t| t..=op.pc)
                })
                .collect();
            let ic_table = &function.code().ic;
            for op in &function.plan.operations {
                let op_in_loop = in_loop || loops.iter().any(|range| range.contains(&op.pc));
                match op.step {
                    Step::Load(_, _, index) => {
                        let prop_name = &ic_table[index].name;
                        for entry in ic_table[index].native_inherited_slots() {
                            let key = inherited_value_key(&entry);
                            let slot = counts
                                .entry(key)
                                .or_insert_with(|| (0, false, prop_name.clone()));
                            slot.0 = slot.0.saturating_add(1);
                            slot.1 |= op_in_loop;
                        }
                    }
                    Step::Call(_) => {
                        if let Some(site) = selected.calls.get(&op.pc) {
                            for call in &site.targets {
                                if let Call::Inline(callee, callee_selected) = call {
                                    collect(callee, callee_selected, op_in_loop, counts);
                                }
                            }
                        } else if let Some(site) = selected.virtual_closures.get(&op.pc) {
                            collect(
                                &site.callee,
                                &site.selected,
                                op_in_loop || site.has_tail_calls,
                                counts,
                            );
                        }
                    }
                    Step::Construct(_) => {
                        if let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                            && let Call::Inline(callee, callee_selected) = &site.target
                        {
                            collect(callee, callee_selected, op_in_loop, counts);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut counts = FxHashMap::default();
        collect(function, selected, false, &mut counts);
        let mut chosen: Vec<_> = Vec::new();
        for (key, val) in counts {
            let (hkey, slot_index, _) = key;
            let epoch_ok = allow_epoch
                && (hkey.1 != Shape::JIT_SHARED_TAG || !written_shared_shapes.contains(&hkey.2))
                && !written_global_slots.contains(&(hkey.0, slot_index));
            if epoch_ok {
                self.inherited_epoch_keys.insert(key);
                new_const_global_slots.push((hkey.0, slot_index));
                if hkey.1 == Shape::JIT_SHARED_TAG {
                    new_const_shared_shapes.push(hkey.2);
                }
            } else {
                chosen.push((key, val));
            }
        }
        chosen.sort_unstable_by_key(|(key, (count, in_loop, _))| {
            (std::cmp::Reverse(*in_loop), std::cmp::Reverse(*count), *key)
        });
        chosen.truncate(MAX_CACHED_INHERITED);
        if chosen.is_empty() {
            return;
        }
        let (mask_var, base_bit, all_bits) = self.alloc_valid_mask_range(chosen.len());
        self.inherited_valid_mask = Some(mask_var);
        self.inherited_all_bits = all_bits;
        for (bit_idx, (key, (_, _, name))) in chosen.into_iter().enumerate() {
            let bit_mask = 1u64 << (base_bit + bit_idx as u32);
            let (hkey, slot_index, _) = key;
            self.inherited_values.insert(key, bit_mask);
            if hkey.1 == Shape::JIT_SHARED_TAG {
                self.inherited_shared_mask |= bit_mask;
                *self
                    .inherited_shared_by_slot
                    .entry((hkey.2, slot_index))
                    .or_default() |= bit_mask;
            }
            *self
                .inherited_by_object_slot
                .entry((hkey.0, slot_index))
                .or_default() |= bit_mask;
            *self.inherited_by_name.entry(name).or_default() |= bit_mask;
        }
    }

    /// Check a fixed prototype and its slot without invoking any JavaScript.
    /// A changed value can still be loaded from the verified slot by the caller.
    pub(super) fn verify_inherited_value(
        &mut self,
        entry: &NativeInheritedSlot,
        miss: Block,
        replaced: Block,
    ) -> Value {
        let slot = inherited_slot_cold(self.builder, miss, entry);
        self.event(6);
        let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
        let changed = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, bits, entry.value_bits() as i64);
        let ok = self.builder.create_block();
        self.builder.set_cold_block(ok);
        self.builder.ins().brif(changed, replaced, &[], ok, &[]);
        self.builder.switch_to_block(ok);
        slot
    }

    /// Check the prototype slots of inlined methods together before entering
    /// a loop. Only the holder and target are invariant. Each call still checks
    /// its own receiver shape, including when the receiver changes every trip.
    pub(super) fn guard_loop_methods<'a>(
        &mut self,
        frame: &Frame<'a>,
        mask_var: Variable,
        clobbered: u64,
    ) -> u64 {
        let ops = &frame.function.plan.operations;
        let mut guards = Vec::new();
        let mut bits = 0;
        let mut visit =
            |function: &'a Gc<Function>, method: super::super::MethodLoad, targets: &[Call]| {
                let ic = &function.code().ic[method.index];
                if ic.megamorphic.get()
                    || self
                        .ic_fallback_sites
                        .contains(&(function.code().debug_id, method.pc))
                    || !ic.native_own_snapshots().is_empty()
                {
                    return;
                }
                let slots = ic.native_inherited_slots();
                if slots.is_empty() || slots.len() > 4 {
                    return;
                }
                for entry in slots {
                    if let Some(&bit) = self.inherited_values.get(&inherited_value_key(&entry))
                        && bit & (clobbered | bits) == 0
                        && targets.iter().any(|target| {
                            runtime::Key::from_value(&entry.value, target.function().key.arguments)
                                == Some(target.function().key)
                        })
                    {
                        bits |= bit;
                        guards.push((function, method.pc, entry));
                    }
                }
            };
        for op in ops {
            if let Some(header) = op.target
                && header <= op.pc
            {
                visit_inline_methods(frame.function, frame.selected, header..=op.pc, &mut visit);
            }
        }
        // One distinct slot already has a one-bit fast path.
        if guards.len() < 2 {
            return 0;
        }

        let ready = self.create_block();
        let verify = self.builder.create_block();
        self.builder.set_cold_block(verify);
        let mask = self.builder.use_var(mask_var);
        let valid = self.builder.ins().band_imm(mask, bits as i64);
        let all = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, valid, bits as i64);
        self.builder.ins().brif(all, ready, &[], verify, &[]);
        self.builder.switch_to_block(verify);
        let mut failures = Vec::with_capacity(guards.len());
        for (function, pc, entry) in guards {
            let fail = self.builder.create_block();
            self.builder.set_cold_block(fail);
            self.verify_inherited_value(&entry, fail, fail);
            self.dependencies.inherited_slots.push(entry);
            failures.push((function, pc, fail));
        }
        self.mark_mask_valid(mask_var, bits);
        self.builder.ins().jump(ready, &[]);
        for (function, pc, fail) in failures {
            self.builder.switch_to_block(fail);
            // Record the offending IC, but resume before any frame effects.
            self.emit_ic_deopt(function, pc, true, frame.misses[&0]);
        }
        self.builder.switch_to_block(ready);
        bits
    }

    pub(super) fn guard_loop_const_globals(
        &mut self,
        frame: &Frame<'_>,
        mask_var: Variable,
        clobbered: u64,
    ) -> u64 {
        struct Guard {
            access: GlobalSlot,
            expected_bits: u64,
            pin_object: Option<JsObject>,
            snapshot: Option<Box<JsValue>>,
        }
        #[allow(clippy::too_many_arguments)]
        fn collect(
            emitter: &Emitter<'_, '_>,
            function: &Gc<Function>,
            selected: &Selected,
            range: std::ops::RangeInclusive<u32>,
            clobbered: u64,
            bits: &mut u64,
            guards: &mut Vec<Guard>,
        ) {
            let empty_opaque = FxHashSet::default();
            let classes = function
                .plan
                .value_classes(function.key.arguments + 2, &empty_opaque);
            let mut const_objs: FxHashMap<u32, JsObject> = FxHashMap::default();
            let is_self_written = |obj: usize, idx: u32| {
                matches!(
                    &emitter.self_written_globals,
                    WrittenGlobals::Slots(slots) if slots.contains(&(obj, idx))
                )
            };
            for (op_index, op) in function.plan.operations.iter().enumerate() {
                if !range.contains(&op.pc) {
                    continue;
                }
                match op.step {
                    Step::Global(_, _, Some(cache)) => {
                        if emitter
                            .ic_fallback_sites
                            .contains(&(function.code().debug_id, op.pc))
                        {
                            continue;
                        }
                        if let Some((access, expected_bits)) =
                            function.global_primitive_const(cache)
                            && !emitter
                                .skip_const_globals
                                .contains(&(access.object, access.field.index))
                            && !is_self_written(access.object, access.field.index)
                        {
                            let hkey = holder_key(access.object, &access.field, 0);
                            if let Some((_, bit)) =
                                emitter.const_global_bit(hkey, access.field.index)
                                && bit & (clobbered | *bits) == 0
                            {
                                *bits |= bit;
                                guards.push(Guard {
                                    access,
                                    expected_bits,
                                    pin_object: None,
                                    snapshot: None,
                                });
                            }
                        } else if let Some((access, Some(snapshot))) =
                            function.global_slot_with_snapshot(cache)
                            && !emitter
                                .skip_const_globals
                                .contains(&(access.object, access.field.index))
                            && !is_self_written(access.object, access.field.index)
                        {
                            if let Some(obj) = snapshot.as_object() {
                                let dst_class = classes.result(op_index, 0);
                                if dst_class != 0 {
                                    const_objs.insert(dst_class, obj);
                                }
                            }
                            let hkey = holder_key(access.object, &access.field, 0);
                            if let Some((_, bit)) =
                                emitter.const_global_bit(hkey, access.field.index)
                                && bit & (clobbered | *bits) == 0
                            {
                                let expected_bits = snapshot.jit_bits();
                                *bits |= bit;
                                guards.push(Guard {
                                    access,
                                    expected_bits,
                                    pin_object: None,
                                    snapshot: Some(snapshot),
                                });
                            }
                        }
                    }
                    Step::Load(_, src, index) => {
                        if emitter
                            .ic_fallback_sites
                            .contains(&(function.code().debug_id, op.pc))
                        {
                            continue;
                        }
                        let src_class = classes.register(op_index, src);
                        let Some(recv_obj) = const_objs.get(&src_class).cloned() else {
                            continue;
                        };
                        let name = &function.code().ic[index].name;
                        if emitter.self_stored_names.contains(name) {
                            continue;
                        }
                        let prop_key: PropertyKey = name.clone().into();
                        if let Some((access, const_val)) =
                            function.const_object_slot(&recv_obj, &prop_key)
                            && !emitter
                                .skip_const_globals
                                .contains(&(access.object, access.field.index))
                            && !is_self_written(access.object, access.field.index)
                        {
                            let (expected_bits, snapshot) = match const_val {
                                ConstSlotValue::Primitive(b) => (b, None),
                                ConstSlotValue::Snapshot(s) => {
                                    if let Some(val_obj) = s.as_object() {
                                        let dst_class = classes.result(op_index, 0);
                                        if dst_class != 0 {
                                            const_objs.insert(dst_class, val_obj);
                                        }
                                    }
                                    (s.jit_bits(), Some(s))
                                }
                            };
                            let hkey = holder_key(access.object, &access.field, 0);
                            if let Some((_, bit)) =
                                emitter.const_global_bit(hkey, access.field.index)
                                && bit & (clobbered | *bits) == 0
                            {
                                *bits |= bit;
                                guards.push(Guard {
                                    access,
                                    expected_bits,
                                    pin_object: Some(recv_obj),
                                    snapshot,
                                });
                            }
                        }
                    }
                    Step::Call(_) => {
                        if let Some(site) = selected.calls.get(&op.pc)
                            && !site.boundary
                            && site.fn_call.is_none()
                            && !site.targets.is_empty()
                            && site.targets.len() <= 4
                            && site.targets.iter().all(|t| matches!(t, Call::Inline(..)))
                        {
                            for target in &site.targets {
                                if let Call::Inline(callee, child) = target {
                                    collect(
                                        emitter,
                                        callee,
                                        child,
                                        0..=u32::MAX,
                                        clobbered,
                                        bits,
                                        guards,
                                    );
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !self.allow_speculate_ic {
            return 0;
        }
        let ops = &frame.function.plan.operations;
        let mut guards = Vec::new();
        let mut bits = 0;
        for op in ops {
            if let Some(header) = op.target
                && header <= op.pc
            {
                collect(
                    self,
                    frame.function,
                    frame.selected,
                    header..=op.pc,
                    clobbered,
                    &mut bits,
                    &mut guards,
                );
            }
        }
        if guards.is_empty() {
            return 0;
        }

        let ready = self.create_block();
        let verify = self.builder.create_block();
        self.builder.set_cold_block(verify);
        let mask = self.builder.use_var(mask_var);
        let valid = self.builder.ins().band_imm(mask, bits as i64);
        let all = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, valid, bits as i64);
        self.builder.ins().brif(all, ready, &[], verify, &[]);

        self.builder.switch_to_block(verify);
        let mut failures = Vec::with_capacity(guards.len());
        for guard in guards {
            if let Some(pin_obj) = guard.pin_object
                && self.pinned_const_objects.insert(guard.access.object)
            {
                self.dependencies
                    .global_values
                    .push(Box::new(JsValue::from(pin_obj)));
            }
            if let Some(snapshot) = guard.snapshot {
                self.dependencies.global_values.push(snapshot);
            }
            let fail = self.builder.create_block();
            self.builder.set_cold_block(fail);
            let slot =
                fixed_named_slot_cold(self.builder, fail, guard.access.object, &guard.access.field);
            let cur_bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
            let changed =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, cur_bits, guard.expected_bits as i64);
            self.check(changed, fail);
            let obj_addr = guard.access.object;
            let slot_idx = guard.access.field.index;
            self.dependencies.global_slots.push(guard.access.field);
            self.dependencies.const_globals.push((obj_addr, slot_idx));
            failures.push((obj_addr, slot_idx, fail));
        }
        self.mark_mask_valid(mask_var, bits);
        self.builder.ins().jump(ready, &[]);

        for (obj_addr, slot_idx, fail) in failures {
            self.builder.switch_to_block(fail);
            let obj_val = self.word(obj_addr);
            let idx_val = self.word(slot_idx as usize);
            self.builder.ins().store(
                MemFlags::trusted(),
                obj_val,
                self.activation,
                offset_of!(Activation, mutated_global_object) as i32,
            );
            self.builder.ins().store(
                MemFlags::trusted(),
                idx_val,
                self.activation,
                offset_of!(Activation, mutated_global_index) as i32,
            );
            self.builder.ins().jump(frame.misses[&0], &[]);
        }
        self.builder.switch_to_block(ready);
        bits
    }

    pub(super) fn create_block(&mut self) -> Block {
        let block = self.builder.create_block();
        if self.cold {
            self.builder.set_cold_block(block);
        }
        block
    }

    #[inline]
    pub(super) fn with_cold<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let prev_cold = std::mem::replace(&mut self.cold, true);
        let result = f(self);
        self.cold = prev_cold;
        result
    }

    pub(super) fn bump_const_gen(&mut self) {
        self.mark_const_deps_dirty();
        let gen_ptr = self.word(self.const_gen_addr);
        let cur_gen = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), gen_ptr, 0);
        let next_gen = self.builder.ins().iadd_imm(cur_gen, 1);
        self.builder
            .ins()
            .store(MemFlags::trusted(), next_gen, gen_ptr, 0);
    }

    /// Allocates a contiguous range of `count` (`1..=64`) bits inside the packed
    /// `valid_mask_slots` pool, sharing a single 64-bit SSA variable across
    /// categories whenever their combined bit count fits in 64 bits.
    pub(super) fn alloc_valid_mask_range(&mut self, count: usize) -> (Variable, u32, u64) {
        debug_assert!((1..=64).contains(&count));
        let count_u32 = count as u32;
        let range_mask = |base: u32| -> u64 {
            let raw = if count_u32 == 64 {
                u64::MAX
            } else {
                (1u64 << count_u32) - 1
            };
            raw << base
        };
        // Pack into an existing slot only while all bits stay in `0..31` so
        // x86-64 `test`/`or`/`and` keep single-instruction signed `imm32` encodings
        // instead of materializing 64-bit `movabs` masks on hot guard sites.
        for slot in &mut self.valid_mask_slots {
            if slot.used_bits + count_u32 <= 31 {
                let base = slot.used_bits;
                let bits = range_mask(base);
                slot.used_bits += count_u32;
                slot.all_bits |= bits;
                return (slot.var, base, bits);
            }
        }
        assert!(
            self.valid_mask_slots.len() < 4,
            "at most 4 packed validity mask slots"
        );
        let zero = self.builder.ins().iconst(WORD, 0);
        let var = self.builder.declare_var(WORD);
        self.builder.def_var(var, zero);
        let bits = range_mask(0);
        self.valid_mask_slots.push(ValidMaskSlot {
            var,
            used_bits: count_u32,
            all_bits: bits,
            cacheable_mask: 0,
        });
        (var, 0, bits)
    }

    pub(super) fn mark_valid_mask_cacheable(&mut self, var: Option<Variable>, bits: u64) {
        if let Some(var) = var
            && bits != 0
            && let Some(slot) = self.valid_mask_slots.iter_mut().find(|s| s.var == var)
        {
            slot.cacheable_mask |= bits;
        }
    }

    fn alloc_const_mask_cache_if_needed(&mut self) -> bool {
        if self.primary_holder.is_none()
            && !self
                .valid_mask_slots
                .iter()
                .any(|slot| slot.cacheable_mask != 0)
        {
            return false;
        }
        // The generated code updates this cell through its pinned address,
        // including during recursive calls sharing the same artifact.
        // Initialize `generation` to the current `Tier::const_gen` so direct
        // lean callers that skip `compile_lean_external_entry` start synced.
        // SAFETY: `self.const_gen_addr` points to `Tier`'s live `const_gen` cell.
        let cur_gen = unsafe { *(self.const_gen_addr as *const u64) };
        let cache = Box::new(Cell::new(ConstMaskCache {
            generation: cur_gen,
            masks: [0; 4],
            primary_holder_data: 0,
        }));
        self.const_mask_cache_addr = cache.as_ptr() as usize;
        self.dependencies
            .const_deps
            .const_mask_cache
            .set(std::ptr::from_ref(&*cache));
        self.dependencies.const_mask_cache = Some(cache);
        true
    }

    pub(super) fn init_const_mask_cache(&mut self) {
        if self.alloc_const_mask_cache_if_needed() {
            self.load_const_masks_from_cache();
        }
    }

    /// Initializes validity masks and `primary_holder` inside a lean self-entry body.
    /// The external wrapper passes a generation-checked mask and holder.
    /// A direct caller from another artifact passes zero for the mask and
    /// starts with no verified facts. Self calls pass their local facts.
    pub(super) fn init_const_mask_cache_lean(
        &mut self,
        valid_mask_in: Value,
        holder_in: Option<Value>,
    ) {
        self.known_valid_masks = KnownValidMasks::default();
        self.alloc_const_mask_cache_if_needed();
        let zero = self.word(0);
        let cache_addr = (self.const_mask_cache_addr != 0 && self.self_preserves_shapes)
            .then_some(self.const_mask_cache_addr);
        for (idx, slot) in self.valid_mask_slots.iter().copied().enumerate() {
            let value = if idx == 0 {
                if let Some(addr) = cache_addr
                    && slot.cacheable_mask != 0
                {
                    let cache = self.builder.ins().iconst(WORD, addr as i64);
                    let cached_mask = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        cache,
                        offset_of!(ConstMaskCache, masks) as i32,
                    );
                    let no_in = self.builder.ins().icmp_imm(IntCC::Equal, valid_mask_in, 0);
                    self.builder.ins().select(no_in, cached_mask, valid_mask_in)
                } else {
                    valid_mask_in
                }
            } else {
                zero
            };
            self.builder.def_var(slot.var, value);
        }
        if let Some((_, holder_var)) = self.primary_holder {
            let value = if let Some(h) = holder_in {
                if let Some(addr) = cache_addr {
                    let cache = self.word(addr);
                    let cached = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        cache,
                        offset_of!(ConstMaskCache, primary_holder_data) as i32,
                    );
                    let no_in = self.builder.ins().icmp_imm(IntCC::Equal, h, 0);
                    self.builder.ins().select(no_in, cached, h)
                } else {
                    h
                }
            } else if let Some(addr) = cache_addr {
                let cache = self.word(addr);
                self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    cache,
                    offset_of!(ConstMaskCache, primary_holder_data) as i32,
                )
            } else {
                zero
            };
            self.builder.def_var(holder_var, value);
        }
    }

    /// Publish only bits verified by this guard. An intervening recursive
    /// call may already have added other bits to the same cache. Never copy
    /// the frame's entire local mask back across a generation change.
    pub(super) fn mark_mask_valid(&mut self, variable: Variable, bits: u64) {
        let local = self.builder.use_var(variable);
        let next = self.builder.ins().bor_imm(local, bits as i64);
        self.builder.def_var(variable, next);
        let (idx, slot) = self
            .valid_mask_slots
            .iter()
            .copied()
            .enumerate()
            .find(|&(_, s)| s.var == variable)
            .expect("declared validity mask");
        let shared = bits & slot.cacheable_mask;
        if shared != 0 {
            debug_assert_ne!(self.const_mask_cache_addr, 0);
            let offset = offset_of!(ConstMaskCache, masks) + idx * size_of::<u64>();
            let cache = self.word(self.const_mask_cache_addr);
            let previous = self
                .builder
                .ins()
                .load(WORD, MemFlags::trusted(), cache, offset as i32);
            let updated = self.builder.ins().bor_imm(previous, shared as i64);
            self.builder
                .ins()
                .store(MemFlags::trusted(), updated, cache, offset as i32);
        }
    }

    /// Clears `bits` in both the local SSA validity mask and this artifact's
    /// shared `ConstMaskCache` slot without bumping `Tier::const_gen`.
    pub(super) fn clear_mask_valid(&mut self, variable: Variable, bits: u64) {
        let local = self.builder.use_var(variable);
        let cleared = self.builder.ins().band_imm(local, (!bits) as i64);
        self.builder.def_var(variable, cleared);
        let (idx, slot) = self
            .valid_mask_slots
            .iter()
            .copied()
            .enumerate()
            .find(|&(_, s)| s.var == variable)
            .expect("declared validity mask");
        let shared = bits & slot.cacheable_mask;
        if shared != 0 {
            debug_assert_ne!(self.const_mask_cache_addr, 0);
            let offset = offset_of!(ConstMaskCache, masks) + idx * size_of::<u64>();
            let cache = self.word(self.const_mask_cache_addr);
            let previous = self
                .builder
                .ins()
                .load(WORD, MemFlags::trusted(), cache, offset as i32);
            let updated = self.builder.ins().band_imm(previous, (!shared) as i64);
            self.builder
                .ins()
                .store(MemFlags::trusted(), updated, cache, offset as i32);
        }
    }

    /// Only a load advances the shared cache generation. A guard may still
    /// write to a stale cache after invalidation. The next load clears these
    /// entries before reading any bits or the holder pointer.
    pub(super) fn load_const_masks_from_cache(&mut self) -> Option<Value> {
        self.known_valid_masks = KnownValidMasks::default();
        let zero = self.word(0);
        if self.const_mask_cache_addr == 0 {
            for &slot in &self.valid_mask_slots {
                self.builder.def_var(slot.var, zero);
            }
            if let Some((_, holder_var)) = self.primary_holder {
                self.builder.def_var(holder_var, zero);
            }
            return None;
        }
        let gen_ptr = self.word(self.const_gen_addr);
        let act_gen = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), gen_ptr, 0);
        let cache = self.word(self.const_mask_cache_addr);
        let cached_gen = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cache,
            offset_of!(ConstMaskCache, generation) as i32,
        );
        let same = self.builder.ins().icmp(IntCC::Equal, act_gen, cached_gen);
        let reset = self.builder.create_block();
        self.builder.set_cold_block(reset);
        let ready = self.builder.create_block();
        self.builder.ins().brif(same, ready, &[], reset, &[]);
        self.builder.switch_to_block(reset);
        for (idx, &slot) in self.valid_mask_slots.iter().enumerate() {
            if slot.cacheable_mask != 0 {
                let offset = offset_of!(ConstMaskCache, masks) + idx * size_of::<u64>();
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), zero, cache, offset as i32);
            }
        }
        if self.primary_holder.is_some() {
            self.builder.ins().store(
                MemFlags::trusted(),
                zero,
                cache,
                offset_of!(ConstMaskCache, primary_holder_data) as i32,
            );
        }
        self.builder.ins().store(
            MemFlags::trusted(),
            act_gen,
            cache,
            offset_of!(ConstMaskCache, generation) as i32,
        );
        self.builder.ins().jump(ready, &[]);
        self.builder.switch_to_block(ready);
        for (idx, &slot) in self.valid_mask_slots.iter().enumerate() {
            let value = if slot.cacheable_mask != 0 {
                let offset = offset_of!(ConstMaskCache, masks) + idx * size_of::<u64>();
                self.builder
                    .ins()
                    .load(WORD, MemFlags::trusted(), cache, offset as i32)
            } else {
                zero
            };
            self.builder.def_var(slot.var, value);
        }
        if let Some((_, holder_var)) = self.primary_holder {
            let value = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache,
                offset_of!(ConstMaskCache, primary_holder_data) as i32,
            );
            self.builder.def_var(holder_var, value);
        }
        Some(act_gen)
    }

    pub(super) fn predeclare_array_proto_clean(
        &mut self,
        function: &Function,
        selected: &Selected,
        allow_epoch: bool,
        new_const_global_slots: &mut Vec<(usize, u32)>,
    ) {
        fn find_push_meta(function: &Function, selected: &Selected) -> Option<ArrayProtoEpoch> {
            if selected
                .intrinsics
                .values()
                .any(|&(_, kind)| kind == Intrinsic::ArrayPush)
            {
                let meta = ArrayProtoMeta::new(&function.realm);
                if let Some((_, chain, array_proto_ptr, object_proto_ptr)) = meta.inline_fast_ptrs()
                    && let Some((chain_cell, array_proto, object_proto)) = meta.fast_chain_parts()
                {
                    return Some(ArrayProtoEpoch {
                        key: (chain, array_proto_ptr, object_proto_ptr),
                        chain_cell,
                        array_proto,
                        object_proto,
                    });
                }
            }
            for site in selected.calls.values() {
                for call in &site.targets {
                    if let Call::Inline(callee, callee_selected) = call
                        && let Some(found) = find_push_meta(callee, callee_selected)
                    {
                        return Some(found);
                    }
                }
            }
            for site in selected.constructs.values() {
                if let ConstructSite::Ordinary(site) = site
                    && let Call::Inline(callee, callee_selected) = &site.target
                    && let Some(found) = find_push_meta(callee, callee_selected)
                {
                    return Some(found);
                }
            }
            for site in selected.virtual_closures.values() {
                if let Some(found) = find_push_meta(&site.callee, &site.selected) {
                    return Some(found);
                }
            }
            None
        }
        let Some(epoch) = find_push_meta(function, selected) else {
            return;
        };
        let key = epoch.key;
        if allow_epoch {
            new_const_global_slots.push((key.1, u32::MAX));
            new_const_global_slots.push((key.2, u32::MAX));
            self.array_proto_epoch = Some(epoch);
            return;
        }
        let (mask_var, _, bit_mask) = self.alloc_valid_mask_range(1);
        self.array_proto_clean = Some((key, mask_var, bit_mask));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn predeclare_instanceof_valid(
        &mut self,
        function: &Function,
        selected: &Selected,
        allow_epoch: bool,
        written_shared_shapes: &FxHashSet<usize>,
        written_global_slots: &FxHashSet<(usize, u32)>,
        new_const_shared_shapes: &mut Vec<usize>,
        new_const_global_slots: &mut Vec<(usize, u32)>,
    ) {
        #[allow(clippy::too_many_arguments)]
        fn collect_instanceof(
            function: &Function,
            selected: &Selected,
            skip_const_globals: &FxHashSet<(usize, u32)>,
            self_written_globals: &WrittenGlobals,
            stored_names: &FxHashSet<JsString>,
            input_const_objects: &[Option<JsObject>],
            allow_epoch: bool,
            written_shared_shapes: &FxHashSet<usize>,
            written_global_slots: &FxHashSet<(usize, u32)>,
            epoch_bits: &mut FxHashSet<u64>,
            new_const_shared_shapes: &mut Vec<usize>,
            new_const_global_slots: &mut Vec<(usize, u32)>,
            non_epoch_count: &mut usize,
        ) {
            let empty_opaque = FxHashSet::default();
            let classes = function
                .plan
                .value_classes(function.key.arguments + 2, &empty_opaque);
            let mut const_objs: FxHashMap<u32, JsObject> = FxHashMap::default();
            for (idx, opt) in input_const_objects.iter().enumerate() {
                if let Some(obj) = opt {
                    const_objs.insert(ValueClasses::input(idx), obj.clone());
                }
            }
            let is_self_written = |obj: usize, idx: u32| {
                matches!(
                    self_written_globals,
                    WrittenGlobals::Slots(slots) if slots.contains(&(obj, idx))
                )
            };
            for (op_index, op) in function.plan.operations.iter().enumerate() {
                match op.step {
                    Step::Global(_, _, Some(cache)) => {
                        if let Some((access, Some(val))) = function.global_slot_with_snapshot(cache)
                            && !skip_const_globals.contains(&(access.object, access.field.index))
                            && !is_self_written(access.object, access.field.index)
                            && let Some(obj) = val.as_object()
                        {
                            let dst_class = classes.result(op_index, 0);
                            if dst_class != 0 {
                                const_objs.insert(dst_class, obj);
                            }
                        }
                    }
                    Step::Load(_, src, index) => {
                        let src_class = classes.register(op_index, src);
                        if let Some(recv_obj) = const_objs.get(&src_class).cloned() {
                            let name = &function.code().ic[index].name;
                            let prop_key: PropertyKey = name.clone().into();
                            if !stored_names.contains(name)
                                && let Some((access, ConstSlotValue::Snapshot(val))) =
                                    function.const_object_slot(&recv_obj, &prop_key)
                                && !skip_const_globals
                                    .contains(&(access.object, access.field.index))
                                && !is_self_written(access.object, access.field.index)
                                && let Some(val_obj) = val.as_object()
                            {
                                let dst_class = classes.result(op_index, 0);
                                if dst_class != 0 {
                                    const_objs.insert(dst_class, val_obj);
                                }
                            }
                        }
                    }
                    Step::InstanceOf(_, _, right) => {
                        let rhs_class = classes.register(op_index, right);
                        let promoted = allow_epoch
                            && rhs_class != 0
                            && const_objs.get(&rhs_class).is_some_and(|rhs_obj| {
                                let Some(info) = inspect_const_instanceof(rhs_obj) else {
                                    return false;
                                };
                                if written_global_slots
                                    .contains(&(info.rhs_obj_ptr, info.proto_index))
                                    || (info.is_shared_shape
                                        && written_shared_shapes.contains(&info.rhs_shape))
                                {
                                    return false;
                                }
                                if epoch_bits.insert(info.rhs_bits) {
                                    new_const_global_slots
                                        .push((info.rhs_obj_ptr, info.proto_index));
                                    if info.is_shared_shape {
                                        new_const_shared_shapes.push(info.rhs_shape);
                                    }
                                }
                                true
                            });
                        if !promoted {
                            *non_epoch_count = non_epoch_count.saturating_add(1);
                        }
                    }
                    Step::Call(argc) => {
                        if let Some(site) = selected.calls.get(&op.pc) {
                            let first = op.depth - argc - 2;
                            let callee_inputs: Vec<Option<JsObject>> = if site.fn_call.is_some() {
                                let mut v = Vec::with_capacity(argc.saturating_sub(1) + 2);
                                if argc >= 1 {
                                    let c = classes.operand(op_index, first + 2);
                                    v.push(const_objs.get(&c).cloned());
                                } else {
                                    v.push(None);
                                }
                                v.push(None);
                                if argc >= 2 {
                                    for slot in (first + 3)..op.depth {
                                        let c = classes.operand(op_index, slot);
                                        v.push(const_objs.get(&c).cloned());
                                    }
                                }
                                v
                            } else {
                                (first..op.depth)
                                    .map(|slot| {
                                        let c = classes.operand(op_index, slot);
                                        const_objs.get(&c).cloned()
                                    })
                                    .collect()
                            };
                            for call in &site.targets {
                                if let Call::Inline(callee, callee_selected) = call {
                                    collect_instanceof(
                                        callee,
                                        callee_selected,
                                        skip_const_globals,
                                        self_written_globals,
                                        stored_names,
                                        &callee_inputs,
                                        allow_epoch,
                                        written_shared_shapes,
                                        written_global_slots,
                                        epoch_bits,
                                        new_const_shared_shapes,
                                        new_const_global_slots,
                                        non_epoch_count,
                                    );
                                }
                            }
                        } else if let Some(site) = selected.virtual_closures.get(&op.pc) {
                            collect_instanceof(
                                &site.callee,
                                &site.selected,
                                skip_const_globals,
                                self_written_globals,
                                stored_names,
                                &[],
                                allow_epoch,
                                written_shared_shapes,
                                written_global_slots,
                                epoch_bits,
                                new_const_shared_shapes,
                                new_const_global_slots,
                                non_epoch_count,
                            );
                        }
                    }
                    Step::Construct(_) => {
                        if let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                            && let Call::Inline(callee, callee_selected) = &site.target
                        {
                            collect_instanceof(
                                callee,
                                callee_selected,
                                skip_const_globals,
                                self_written_globals,
                                stored_names,
                                &[],
                                allow_epoch,
                                written_shared_shapes,
                                written_global_slots,
                                epoch_bits,
                                new_const_shared_shapes,
                                new_const_global_slots,
                                non_epoch_count,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
        let allow_epoch = allow_epoch && !self.self_stored_names.contains(&PROTOTYPE);
        let mut epoch_bits = FxHashSet::default();
        let mut non_epoch_count = 0usize;
        collect_instanceof(
            function,
            selected,
            &self.skip_const_globals,
            &self.self_written_globals,
            &self.self_stored_names,
            &[],
            allow_epoch,
            written_shared_shapes,
            written_global_slots,
            &mut epoch_bits,
            new_const_shared_shapes,
            new_const_global_slots,
            &mut non_epoch_count,
        );
        self.instanceof_epoch_bits = epoch_bits;
        let count = non_epoch_count.min(64);
        if count == 0 {
            return;
        }
        let (mask_var, base_bit, all_bits) = self.alloc_valid_mask_range(count);
        self.instanceof_valid_mask = Some(mask_var);
        self.instanceof_all_bits = all_bits;
        self.next_instanceof_bit = base_bit as u8;
        self.instanceof_bit_limit = (base_bit + count as u32) as u8;
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(super) fn predeclare_vconstruct_valid(
        &mut self,
        function: &Function,
        selected: &Selected,
        allow_epoch: bool,
        written_shared_shapes: &FxHashSet<usize>,
        written_global_slots: &FxHashSet<(usize, u32)>,
        new_const_shared_shapes: &mut Vec<usize>,
        new_const_global_slots: &mut Vec<(usize, u32)>,
    ) -> Vec<(u64, Vec<(HolderKey, u32)>)> {
        const MAX_CACHED_VCONSTRUCT: usize = 64;
        fn collect(
            function: &Function,
            selected: &Selected,
            in_loop: bool,
            counts: &mut FxHashMap<
                VConstructGuardKey,
                (u32, bool, Vec<(HolderKey, u32, JsString)>),
            >,
        ) {
            let loops: Vec<_> = function
                .plan
                .operations
                .iter()
                .filter_map(|op| {
                    op.target
                        .filter(|&target| target <= op.pc)
                        .map(|t| t..=op.pc)
                })
                .collect();
            for (&pc, site) in &selected.constructs {
                let op_in_loop = in_loop || loops.iter().any(|range| range.contains(&pc));
                if let ConstructSite::Ordinary(site) = site {
                    if let Some(meta) = VirtualConstructMeta::prepare(site) {
                        let key = vconstruct_guard_key(&meta.guard);
                        let entry = counts
                            .entry(key)
                            .or_insert_with(|| (0, false, vconstruct_guard_watches(&meta.guard)));
                        entry.0 = entry.0.saturating_add(1);
                        entry.1 |= op_in_loop;
                    }
                    if let Call::Inline(callee, callee_selected) = &site.target {
                        collect(callee, callee_selected, op_in_loop, counts);
                    }
                }
            }
            for (&pc, site) in &selected.calls {
                let op_in_loop = in_loop || loops.iter().any(|range| range.contains(&pc));
                for call in &site.targets {
                    if let Call::Inline(callee, callee_selected) = call {
                        collect(callee, callee_selected, op_in_loop, counts);
                    }
                }
            }
            for (&pc, site) in &selected.virtual_closures {
                let op_in_loop =
                    in_loop || site.has_tail_calls || loops.iter().any(|range| range.contains(&pc));
                collect(&site.callee, &site.selected, op_in_loop, counts);
            }
        }

        let mut counts = FxHashMap::default();
        collect(function, selected, false, &mut counts);
        let mut chosen: Vec<_> = Vec::new();
        for (key, (count, in_loop, watches)) in counts {
            let epoch_ok = allow_epoch
                && watches.iter().all(|&(hkey, slot_index, _)| {
                    (hkey.1 != Shape::JIT_SHARED_TAG || !written_shared_shapes.contains(&hkey.2))
                        && !written_global_slots.contains(&(hkey.0, slot_index))
                });
            if epoch_ok {
                self.vconstruct_epoch_keys.insert(key);
                for (hkey, slot_index, _) in watches {
                    new_const_global_slots.push((hkey.0, slot_index));
                    if hkey.1 == Shape::JIT_SHARED_TAG {
                        new_const_shared_shapes.push(hkey.2);
                    }
                }
            } else {
                chosen.push((key, (count, in_loop, watches)));
            }
        }
        chosen.sort_unstable_by(|(ka, (ca, la, _)), (kb, (cb, lb, _))| {
            lb.cmp(la).then_with(|| cb.cmp(ca)).then_with(|| ka.cmp(kb))
        });
        chosen.truncate(MAX_CACHED_VCONSTRUCT);
        if chosen.is_empty() {
            return Vec::new();
        }
        let (mask_var, base_bit, all_bits) = self.alloc_valid_mask_range(chosen.len());
        self.vconstruct_valid_mask = Some(mask_var);
        self.vconstruct_all_bits = all_bits;
        let mut result = Vec::with_capacity(chosen.len());
        for (bit_idx, (key, (_, _, watches))) in chosen.into_iter().enumerate() {
            let bit_mask = 1u64 << (base_bit + bit_idx as u32);
            self.vconstruct_guards.insert(key, bit_mask);
            let mut watched_slots = Vec::with_capacity(watches.len());
            for (hkey, slot_index, name) in watches {
                watched_slots.push((hkey, slot_index));
                if hkey.1 == Shape::JIT_SHARED_TAG {
                    self.vconstruct_shared_mask |= bit_mask;
                    *self
                        .vconstruct_shared_by_slot
                        .entry((hkey.2, slot_index))
                        .or_default() |= bit_mask;
                }
                *self
                    .vconstruct_by_object_slot
                    .entry((hkey.0, slot_index))
                    .or_default() |= bit_mask;
                if matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_)) {
                    *self
                        .vconstruct_by_name
                        .entry(StaticJsStrings::LENGTH)
                        .or_default() |= bit_mask;
                }
                *self.vconstruct_by_name.entry(name).or_default() |= bit_mask;
            }
            result.push((bit_mask, watched_slots));
        }
        result
    }

    pub(super) fn predeclare_primary_holder(&mut self, function: &Function, selected: &Selected) {
        fn find_primary_holder(
            function: &Function,
            selected: &Selected,
            const_global_bits: &FxHashMap<GlobalValueKey, u64>,
            const_global_epoch_keys: &FxHashSet<GlobalValueKey>,
        ) -> Option<HolderKey> {
            for op in &function.plan.operations {
                if selected.accessor_boundaries.contains(&op.pc) {
                    continue;
                }
                match op.step {
                    Step::Global(_, _, Some(cache))
                    | Step::CaptureGlobalLocator(Some(_), _, Some(cache)) => {
                        if let Some(access) = function.global_slot(cache) {
                            let hkey = holder_key(access.object, &access.field, 0);
                            if !const_global_bits.contains_key(&(hkey, access.field.index))
                                && !const_global_epoch_keys.contains(&(hkey, access.field.index))
                            {
                                return Some(hkey);
                            }
                        }
                    }
                    Step::StoreGlobal(_, _, Some(cache)) => {
                        if let Some(access) = function.global_writable_slot(cache) {
                            return Some(holder_key(access.object, &access.field, 0));
                        }
                    }
                    Step::StoreCapturedGlobal(_, BindingRef::Global { ic_index }) => {
                        if let Some(access) = function.global_writable_slot(ic_index as usize) {
                            return Some(holder_key(access.object, &access.field, 0));
                        }
                    }
                    _ => {}
                }
            }
            for site in selected.calls.values() {
                for call in &site.targets {
                    if let Call::Inline(callee, callee_selected) = call
                        && let Some(hkey) = find_primary_holder(
                            callee,
                            callee_selected,
                            const_global_bits,
                            const_global_epoch_keys,
                        )
                    {
                        return Some(hkey);
                    }
                }
            }
            for site in selected.constructs.values() {
                if let ConstructSite::Ordinary(site) = site
                    && let Call::Inline(callee, callee_selected) = &site.target
                    && let Some(hkey) = find_primary_holder(
                        callee,
                        callee_selected,
                        const_global_bits,
                        const_global_epoch_keys,
                    )
                {
                    return Some(hkey);
                }
            }
            for site in selected.virtual_closures.values() {
                if let Some(hkey) = find_primary_holder(
                    &site.callee,
                    &site.selected,
                    const_global_bits,
                    const_global_epoch_keys,
                ) {
                    return Some(hkey);
                }
            }
            None
        }
        let Some(hkey) = find_primary_holder(
            function,
            selected,
            &self.const_global_bits,
            &self.const_global_epoch_keys,
        ) else {
            return;
        };
        let zero = self.builder.ins().iconst(WORD, 0);
        let var = *self.holders.entry(hkey).or_insert_with(|| {
            let var = self.builder.declare_var(WORD);
            self.builder.def_var(var, zero);
            var
        });
        self.primary_holder = Some((hkey, var));
    }

    pub(super) fn clobber_local_instanceof_valid(&mut self) {
        self.known_valid_masks.instanceof = 0;
        self.clear_valid_mask_bits(self.instanceof_valid_mask, self.instanceof_all_bits);
    }
}
