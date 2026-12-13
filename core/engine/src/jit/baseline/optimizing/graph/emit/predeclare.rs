//! Declares cached slots and guards before any block is emitted.

use super::*;

impl Emitter<'_, '_> {
    /// Pre-declares cached global and constant-object slot variables for slots
    /// loaded more than once or inside a loop body, so every `clobber()` /
    /// store / loop backedge sees and invalidates them uniformly.
    pub(super) fn predeclare_global_values(&mut self, function: &Function, selected: &Selected) {
        const MAX_CACHED_GLOBALS: usize = 48;
        const MAX_CACHED_CONST_GLOBALS: usize = 64;
        fn collect_writes(
            function: &Function,
            selected: &Selected,
            written_globals: &mut FxHashSet<(usize, u32)>,
            stored_names: &mut FxHashSet<JsString>,
        ) {
            for op in &function.plan.operations {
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
            counts: &mut FxHashMap<GlobalValueKey, (u32, bool, bool)>,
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
                            let entry = counts.entry(key).or_insert((0, false, true));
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
                            let entry = counts.entry(key).or_insert((0, false, true));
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
                                let entry = counts.entry(key).or_insert((0, false, true));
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
        for (key, (count, in_loop, always_const)) in counts {
            if !(in_loop || count >= 2 || always_const) {
                continue;
            }
            if always_const {
                const_chosen.push((key, count, in_loop));
            } else {
                mut_chosen.push((key, count, in_loop));
            }
        }
        const_chosen.sort_unstable_by_key(|&(key, count, in_loop)| {
            (std::cmp::Reverse(in_loop), std::cmp::Reverse(count), key)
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
            let mask_var = self.builder.declare_var(WORD);
            self.builder.def_var(mask_var, zero);
            self.const_global_valid_mask = Some(mask_var);
            for (bit_idx, (key, _, _)) in const_chosen.into_iter().enumerate() {
                let (hkey, slot_index) = key;
                let bit_mask = 1u64 << bit_idx;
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
            let owner = self.builder.declare_var(WORD);
            self.builder.def_var(valid, zero);
            self.builder.def_var(bits, zero);
            self.builder.def_var(owner, zero);
            self.global_values.insert(
                key,
                GlobalValueCache {
                    valid,
                    bits,
                    owner,
                    shape_tag: hkey.1,
                },
            );
        }
    }

    /// Pre-declares a single 64-bit validity bitmask for inherited prototype
    /// slots loaded inside loops or multiple times, so repeated method lookups
    /// skip prototype holder checks and slot value loads/comparisons once verified.
    pub(super) fn predeclare_inherited_values(&mut self, function: &Function, selected: &Selected) {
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
                            let entry_bits = entry.value_bits();
                            let entry_owning = (entry_bits & JsValue::JIT_KIND_MASK)
                                >= JsValue::JIT_FIRST_POINTER_TAG;
                            if !entry_owning {
                                continue;
                            }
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
        let mut chosen: Vec<_> = counts.into_iter().collect();
        chosen.sort_unstable_by_key(|(key, (count, in_loop, _))| {
            (std::cmp::Reverse(*in_loop), std::cmp::Reverse(*count), *key)
        });
        chosen.truncate(MAX_CACHED_INHERITED);
        if chosen.is_empty() {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        let mask_var = self.builder.declare_var(WORD);
        self.builder.def_var(mask_var, zero);
        self.inherited_valid_mask = Some(mask_var);
        for (bit_idx, (key, (_, _, name))) in chosen.into_iter().enumerate() {
            let bit_mask = 1u64 << bit_idx;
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

    pub(super) fn mark_inherited_valid(&mut self, mask_var: Variable, bits: u64) {
        let mask = self.builder.use_var(mask_var);
        let updated = self.builder.ins().bor_imm(mask, bits as i64);
        self.builder.def_var(mask_var, updated);
        self.mark_const_mask_dirty();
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
        self.mark_inherited_valid(mask_var, bits);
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
        let cur_mask = self.builder.use_var(mask_var);
        let next_mask = self.builder.ins().bor_imm(cur_mask, bits as i64);
        self.builder.def_var(mask_var, next_mask);
        self.mark_const_mask_dirty();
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

    pub(super) fn bump_const_gen(&mut self) {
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

    /// Loads cached validity bitmasks from `ConstMaskCache` if `Tier::const_gen`
    /// matches `cache.generation`, otherwise zeroes them branchlessly.
    /// Returns the loaded `Tier::const_gen` value when `const_mask_cache_addr != 0`.
    pub(super) fn load_const_masks_from_cache(&mut self) -> Option<Value> {
        self.known_valid_masks = KnownValidMasks::default();
        let zero = self.word(0);
        if let Some(dirty) = self.const_mask_dirty {
            self.builder.def_var(dirty, zero);
        }
        if self.const_mask_cache_addr == 0 {
            for mask_var in [
                self.const_global_valid_mask,
                self.inherited_valid_mask,
                self.instanceof_valid_mask,
                self.vconstruct_valid_mask,
            ]
            .into_iter()
            .flatten()
            {
                self.builder.def_var(mask_var, zero);
            }
            return None;
        }
        let gen_ptr = self.word(self.const_gen_addr);
        let act_gen = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), gen_ptr, 0);
        if let Some(entry_gen) = self.const_mask_entry_gen {
            self.builder.def_var(entry_gen, act_gen);
        }
        let cache_ptr = self.word(self.const_mask_cache_addr);
        let cache_gen = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cache_ptr,
            offset_of!(ConstMaskCache, generation) as i32,
        );
        let same = self.builder.ins().icmp(IntCC::Equal, act_gen, cache_gen);
        if let Some(mask_var) = self.const_global_valid_mask {
            if self.const_global_cacheable_mask != 0 {
                let cached = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    cache_ptr,
                    offset_of!(ConstMaskCache, const_global_mask) as i32,
                );
                let mask = self.builder.ins().select(same, cached, zero);
                self.builder.def_var(mask_var, mask);
            } else {
                self.builder.def_var(mask_var, zero);
            }
        }
        if let Some(mask_var) = self.inherited_valid_mask {
            if self.inherited_cacheable_mask != 0 {
                let cached = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    cache_ptr,
                    offset_of!(ConstMaskCache, inherited_mask) as i32,
                );
                let mask = self.builder.ins().select(same, cached, zero);
                self.builder.def_var(mask_var, mask);
            } else {
                self.builder.def_var(mask_var, zero);
            }
        }
        if let Some(mask_var) = self.instanceof_valid_mask {
            let cached = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(ConstMaskCache, instanceof_mask) as i32,
            );
            let mask = self.builder.ins().select(same, cached, zero);
            self.builder.def_var(mask_var, mask);
        }
        if let Some(mask_var) = self.vconstruct_valid_mask {
            if self.vconstruct_cacheable_mask != 0 {
                let cached = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    cache_ptr,
                    offset_of!(ConstMaskCache, vconstruct_mask) as i32,
                );
                let mask = self.builder.ins().select(same, cached, zero);
                self.builder.def_var(mask_var, mask);
            } else {
                self.builder.def_var(mask_var, zero);
            }
        }
        if let Some((_, holder_var)) = self.primary_holder {
            let cached = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(ConstMaskCache, primary_holder_data) as i32,
            );
            let data = self.builder.ins().select(same, cached, zero);
            self.builder.def_var(holder_var, data);
        }
        Some(act_gen)
    }

    pub(super) fn mark_const_mask_dirty(&mut self) {
        if let Some(dirty) = self.const_mask_dirty {
            let one = self.word(1);
            self.builder.def_var(dirty, one);
        }
    }

    pub(super) fn masked_const_var(
        &mut self,
        mask_var: Option<Variable>,
        cacheable_mask: u64,
        zero: Value,
    ) -> Value {
        let Some(var) = mask_var else {
            return zero;
        };
        if cacheable_mask == 0 {
            return zero;
        }
        let val = self.builder.use_var(var);
        if cacheable_mask == u64::MAX {
            val
        } else {
            self.builder.ins().band_imm(val, cacheable_mask as i64)
        }
    }

    /// Flushes newly verified local mask bits into `ConstMaskCache` once (at
    /// return or before self-recursion) if `dirty != 0` and `Tier::const_gen`
    /// has not changed since `const_mask_entry_gen`.
    pub(super) fn flush_const_mask_cache(&mut self) {
        let (Some(dirty_var), Some(entry_gen_var)) =
            (self.const_mask_dirty, self.const_mask_entry_gen)
        else {
            return;
        };
        let dirty = self.builder.use_var(dirty_var);
        let flush = self.builder.create_block();
        self.builder.set_cold_block(flush);
        let done = self.create_block();
        self.builder.ins().brif(dirty, flush, &[], done, &[]);

        self.builder.switch_to_block(flush);
        let gen_ptr = self.word(self.const_gen_addr);
        let act_gen = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), gen_ptr, 0);
        let entry_gen = self.builder.use_var(entry_gen_var);
        let unchanged = self.builder.ins().icmp(IntCC::Equal, act_gen, entry_gen);
        let do_flush = self.builder.create_block();
        self.builder.set_cold_block(do_flush);
        self.builder.ins().brif(unchanged, do_flush, &[], done, &[]);

        self.builder.switch_to_block(do_flush);
        let zero = self.word(0);
        let cache_ptr = self.word(self.const_mask_cache_addr);
        let cache_gen = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cache_ptr,
            offset_of!(ConstMaskCache, generation) as i32,
        );
        let same = self.builder.ins().icmp(IntCC::Equal, act_gen, cache_gen);
        let merge = self.builder.create_block();
        self.builder.set_cold_block(merge);
        let reset = self.builder.create_block();
        self.builder.set_cold_block(reset);
        self.builder.ins().brif(same, merge, &[], reset, &[]);

        self.builder.switch_to_block(reset);
        self.builder.ins().store(
            MemFlags::trusted(),
            act_gen,
            cache_ptr,
            offset_of!(ConstMaskCache, generation) as i32,
        );
        let cg = self.masked_const_var(
            self.const_global_valid_mask,
            self.const_global_cacheable_mask,
            zero,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            cg,
            cache_ptr,
            offset_of!(ConstMaskCache, const_global_mask) as i32,
        );
        let inh = self.masked_const_var(
            self.inherited_valid_mask,
            self.inherited_cacheable_mask,
            zero,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            inh,
            cache_ptr,
            offset_of!(ConstMaskCache, inherited_mask) as i32,
        );
        let io = self.masked_const_var(self.instanceof_valid_mask, u64::MAX, zero);
        self.builder.ins().store(
            MemFlags::trusted(),
            io,
            cache_ptr,
            offset_of!(ConstMaskCache, instanceof_mask) as i32,
        );
        let vc = self.masked_const_var(
            self.vconstruct_valid_mask,
            self.vconstruct_cacheable_mask,
            zero,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            vc,
            cache_ptr,
            offset_of!(ConstMaskCache, vconstruct_mask) as i32,
        );
        let ph = self
            .primary_holder
            .map_or(zero, |(_, var)| self.builder.use_var(var));
        self.builder.ins().store(
            MemFlags::trusted(),
            ph,
            cache_ptr,
            offset_of!(ConstMaskCache, primary_holder_data) as i32,
        );
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(merge);
        if let Some(mask_var) = self.const_global_valid_mask
            && self.const_global_cacheable_mask != 0
        {
            let prev = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(ConstMaskCache, const_global_mask) as i32,
            );
            let cur = self.masked_const_var(Some(mask_var), self.const_global_cacheable_mask, zero);
            let merged = self.builder.ins().bor(prev, cur);
            self.builder.ins().store(
                MemFlags::trusted(),
                merged,
                cache_ptr,
                offset_of!(ConstMaskCache, const_global_mask) as i32,
            );
        }
        if let Some(mask_var) = self.inherited_valid_mask
            && self.inherited_cacheable_mask != 0
        {
            let prev = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(ConstMaskCache, inherited_mask) as i32,
            );
            let cur = self.masked_const_var(Some(mask_var), self.inherited_cacheable_mask, zero);
            let merged = self.builder.ins().bor(prev, cur);
            self.builder.ins().store(
                MemFlags::trusted(),
                merged,
                cache_ptr,
                offset_of!(ConstMaskCache, inherited_mask) as i32,
            );
        }
        if let Some(mask_var) = self.instanceof_valid_mask {
            let prev = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(ConstMaskCache, instanceof_mask) as i32,
            );
            let cur = self.builder.use_var(mask_var);
            let merged = self.builder.ins().bor(prev, cur);
            self.builder.ins().store(
                MemFlags::trusted(),
                merged,
                cache_ptr,
                offset_of!(ConstMaskCache, instanceof_mask) as i32,
            );
        }
        if let Some(mask_var) = self.vconstruct_valid_mask
            && self.vconstruct_cacheable_mask != 0
        {
            let prev = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(ConstMaskCache, vconstruct_mask) as i32,
            );
            let cur = self.masked_const_var(Some(mask_var), self.vconstruct_cacheable_mask, zero);
            let merged = self.builder.ins().bor(prev, cur);
            self.builder.ins().store(
                MemFlags::trusted(),
                merged,
                cache_ptr,
                offset_of!(ConstMaskCache, vconstruct_mask) as i32,
            );
        }
        if let Some((_, holder_var)) = self.primary_holder {
            let prev = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(ConstMaskCache, primary_holder_data) as i32,
            );
            let cur = self.builder.use_var(holder_var);
            let has_cur = self.builder.ins().icmp_imm(IntCC::NotEqual, cur, 0);
            let merged = self.builder.ins().select(has_cur, cur, prev);
            self.builder.ins().store(
                MemFlags::trusted(),
                merged,
                cache_ptr,
                offset_of!(ConstMaskCache, primary_holder_data) as i32,
            );
        }
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
        let zero_dirty = self.word(0);
        self.builder.def_var(dirty_var, zero_dirty);
    }

    pub(super) fn predeclare_array_proto_clean(
        &mut self,
        function: &Function,
        selected: &Selected,
    ) {
        fn find_push_key(
            function: &Function,
            selected: &Selected,
        ) -> Option<(usize, usize, usize)> {
            if selected
                .intrinsics
                .values()
                .any(|&(_, kind)| kind == Intrinsic::ArrayPush)
                && let Some((_, chain, array_proto, object_proto)) =
                    ArrayProtoMeta::new(&function.realm).inline_fast_ptrs()
            {
                return Some((chain, array_proto, object_proto));
            }
            for site in selected.calls.values() {
                for call in &site.targets {
                    if let Call::Inline(callee, callee_selected) = call
                        && let Some(key) = find_push_key(callee, callee_selected)
                    {
                        return Some(key);
                    }
                }
            }
            for site in selected.constructs.values() {
                if let ConstructSite::Ordinary(site) = site
                    && let Call::Inline(callee, callee_selected) = &site.target
                    && let Some(key) = find_push_key(callee, callee_selected)
                {
                    return Some(key);
                }
            }
            for site in selected.virtual_closures.values() {
                if let Some(key) = find_push_key(&site.callee, &site.selected) {
                    return Some(key);
                }
            }
            None
        }
        let Some(key) = find_push_key(function, selected) else {
            return;
        };
        let zero = self.builder.ins().iconst(WORD, 0);
        let flag = self.builder.declare_var(WORD);
        self.builder.def_var(flag, zero);
        self.array_proto_clean = Some((key, flag));
    }

    pub(super) fn predeclare_instanceof_valid(&mut self, function: &Function, selected: &Selected) {
        fn has_instanceof(function: &Function, selected: &Selected) -> bool {
            if function
                .plan
                .operations
                .iter()
                .any(|op| matches!(op.step, Step::InstanceOf(..)))
            {
                return true;
            }
            for site in selected.calls.values() {
                for call in &site.targets {
                    if let Call::Inline(callee, callee_selected) = call
                        && has_instanceof(callee, callee_selected)
                    {
                        return true;
                    }
                }
            }
            for site in selected.constructs.values() {
                if let ConstructSite::Ordinary(site) = site
                    && let Call::Inline(callee, callee_selected) = &site.target
                    && has_instanceof(callee, callee_selected)
                {
                    return true;
                }
            }
            for site in selected.virtual_closures.values() {
                if has_instanceof(&site.callee, &site.selected) {
                    return true;
                }
            }
            false
        }
        if !has_instanceof(function, selected) {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        let mask_var = self.builder.declare_var(WORD);
        self.builder.def_var(mask_var, zero);
        self.instanceof_valid_mask = Some(mask_var);
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn predeclare_vconstruct_valid(
        &mut self,
        function: &Function,
        selected: &Selected,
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
        let mut chosen: Vec<_> = counts.into_iter().collect();
        chosen.sort_unstable_by(|(ka, (ca, la, _)), (kb, (cb, lb, _))| {
            lb.cmp(la).then_with(|| cb.cmp(ca)).then_with(|| ka.cmp(kb))
        });
        chosen.truncate(MAX_CACHED_VCONSTRUCT);
        if chosen.is_empty() {
            return Vec::new();
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        let mask_var = self.builder.declare_var(WORD);
        self.builder.def_var(mask_var, zero);
        self.vconstruct_valid_mask = Some(mask_var);
        let mut result = Vec::with_capacity(chosen.len());
        for (bit_idx, (key, (_, _, watches))) in chosen.into_iter().enumerate() {
            let bit_mask = 1u64 << bit_idx;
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
        ) -> Option<HolderKey> {
            for op in &function.plan.operations {
                match op.step {
                    Step::Global(_, _, Some(cache))
                    | Step::CaptureGlobalLocator(Some(_), _, Some(cache)) => {
                        if let Some(access) = function.global_slot(cache) {
                            let hkey = holder_key(access.object, &access.field, 0);
                            if !const_global_bits.contains_key(&(hkey, access.field.index)) {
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
                        && let Some(hkey) =
                            find_primary_holder(callee, callee_selected, const_global_bits)
                    {
                        return Some(hkey);
                    }
                }
            }
            for site in selected.constructs.values() {
                if let ConstructSite::Ordinary(site) = site
                    && let Call::Inline(callee, callee_selected) = &site.target
                    && let Some(hkey) =
                        find_primary_holder(callee, callee_selected, const_global_bits)
                {
                    return Some(hkey);
                }
            }
            for site in selected.virtual_closures.values() {
                if let Some(hkey) =
                    find_primary_holder(&site.callee, &site.selected, const_global_bits)
                {
                    return Some(hkey);
                }
            }
            None
        }
        let Some(hkey) = find_primary_holder(function, selected, &self.const_global_bits) else {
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
        if let Some(mask_var) = self.instanceof_valid_mask {
            let zero = self.builder.ins().iconst(WORD, 0);
            self.builder.def_var(mask_var, zero);
        }
    }
}
