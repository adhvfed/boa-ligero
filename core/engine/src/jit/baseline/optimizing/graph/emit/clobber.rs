//! Forgets cached values that a write or a call can change.

use super::*;

impl Emitter<'_, '_> {
    pub(super) fn clobber_array_proto_clean(&mut self) {
        if let Some((_, mask_var, bit_mask)) = self.array_proto_clean {
            self.clear_valid_mask_bits(Some(mask_var), bit_mask);
            self.known_valid_masks.array_proto_clean = false;
        }
    }

    pub(super) fn clear_valid_mask_bits(&mut self, var: Option<Variable>, clear_mask: u64) {
        let Some(mask_var) = var else { return };
        if clear_mask == 0 {
            return;
        }
        let clears_all = self
            .valid_mask_slots
            .iter()
            .find(|s| s.var == mask_var)
            .is_some_and(|s| (s.all_bits & !clear_mask) == 0);
        if clears_all {
            let zero = self.builder.ins().iconst(WORD, 0);
            self.builder.def_var(mask_var, zero);
        } else {
            let cur = self.builder.use_var(mask_var);
            let cleared = self.builder.ins().band_imm(cur, (!clear_mask) as i64);
            self.builder.def_var(mask_var, cleared);
        }
    }

    pub(super) fn clobber_local_inherited_values(&mut self) {
        self.known_valid_masks.inherited = 0;
        self.clear_valid_mask_bits(self.inherited_valid_mask, self.inherited_all_bits);
    }

    pub(super) fn clear_inherited_bits(&mut self, clear_mask: u64) {
        if clear_mask == 0 {
            return;
        }
        self.known_valid_masks.inherited &= !clear_mask;
        self.clear_valid_mask_bits(self.inherited_valid_mask, clear_mask);
    }

    /// Computes the bitmask of `by_name` entries potentially modified by `names`.
    /// Because `StaticJsStrings::LENGTH` also serves as the sentinel for integer-indexed
    /// writes (`StoreIndexed`, `ArrayPush`, `ArrayPop`), its presence invalidates `"length"`
    /// and any array-index property keys while leaving non-index named properties intact.
    pub(super) fn mask_for_written_names(
        by_name: &FxHashMap<JsString, u64>,
        names: &[JsString],
    ) -> u64 {
        let mut clear_mask = 0u64;
        let mut has_length = false;
        for name in names {
            if let Some(&bits) = by_name.get(name) {
                clear_mask |= bits;
            }
            if *name == StaticJsStrings::LENGTH {
                has_length = true;
            }
        }
        if has_length {
            for (name, &bits) in by_name {
                if matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_)) {
                    clear_mask |= bits;
                }
            }
        }
        clear_mask
    }

    /// Computes the bitmask of `by_name` entries potentially modified by an integer-indexed
    /// write (`StoreIndexed`, `ArrayPush`, `ArrayPop`): `"length"` and any array-index keys.
    pub(super) fn mask_for_indexed_write(by_name: &FxHashMap<JsString, u64>) -> u64 {
        let mut clear_mask = by_name.get(&StaticJsStrings::LENGTH).copied().unwrap_or(0);
        for (name, &bits) in by_name {
            if matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_)) {
                clear_mask |= bits;
            }
        }
        clear_mask
    }

    pub(super) fn clobber_local_inherited_values_for(&mut self, written: &WrittenProperties) {
        if self.inherited_valid_mask.is_none() || written.is_empty() {
            return;
        }
        match written {
            WrittenProperties::All => self.clobber_local_inherited_values(),
            WrittenProperties::Names(names) => {
                let clear_mask = Self::mask_for_written_names(&self.inherited_by_name, names);
                self.clear_inherited_bits(clear_mask);
            }
        }
    }

    pub(super) fn clobber_local_const_global_for(&mut self, written: &WrittenProperties) {
        if self.const_global_valid_mask.is_none() || written.is_empty() {
            return;
        }
        match written {
            WrittenProperties::All => {
                self.clear_const_global_bits(self.const_global_shared_mask);
            }
            WrittenProperties::Names(names) => {
                let clear_mask = Self::mask_for_written_names(&self.const_global_by_name, names)
                    & self.const_global_shared_mask;
                self.clear_const_global_bits(clear_mask);
            }
        }
    }

    pub(super) fn clobber_local_vconstruct_values(&mut self) {
        self.known_valid_masks.vconstruct = 0;
        self.clear_valid_mask_bits(self.vconstruct_valid_mask, self.vconstruct_all_bits);
    }

    pub(super) fn clear_vconstruct_bits(&mut self, clear_mask: u64) {
        if clear_mask == 0 {
            return;
        }
        self.known_valid_masks.vconstruct &= !clear_mask;
        self.clear_valid_mask_bits(self.vconstruct_valid_mask, clear_mask);
    }

    pub(super) fn clobber_local_vconstruct_for(&mut self, written: &WrittenProperties) {
        if self.vconstruct_valid_mask.is_none() || written.is_empty() {
            return;
        }
        match written {
            WrittenProperties::All => self.clobber_local_vconstruct_values(),
            WrittenProperties::Names(names) => {
                let clear_mask = Self::mask_for_written_names(&self.vconstruct_by_name, names);
                self.clear_vconstruct_bits(clear_mask);
            }
        }
    }

    pub(super) fn const_global_bit(
        &self,
        hkey: HolderKey,
        slot_index: u32,
    ) -> Option<(Variable, u64)> {
        let mask_var = self.const_global_valid_mask?;
        let &bit_mask = self.const_global_bits.get(&(hkey, slot_index))?;
        Some((mask_var, bit_mask))
    }

    pub(super) fn clear_const_global_bits(&mut self, clear_mask: u64) {
        if clear_mask == 0 {
            return;
        }
        self.known_valid_masks.const_global &= !clear_mask;
        self.clear_valid_mask_bits(self.const_global_valid_mask, clear_mask);
    }

    pub(super) fn fresh_alias(&mut self) -> u32 {
        let id = self.next_alias;
        self.next_alias = self.next_alias.wrapping_add(1).max(1);
        id
    }

    pub(super) fn alias_for_class(&mut self, frame: &Frame<'_>, class: u32) -> u32 {
        if class == 0 {
            return 0;
        }
        if let Some(&alias) = frame.class_aliases.borrow().get(&class) {
            return alias;
        }
        let alias = self.fresh_alias();
        frame.class_aliases.borrow_mut().insert(class, alias);
        alias
    }

    pub(super) fn mark_cache_non_owning(
        cache: &mut FxHashMap<(u32, JsString), CachedSlot>,
        frame: &Frame<'_>,
        class: u32,
    ) {
        if class == 0 || cache.is_empty() {
            return;
        }
        let alias = frame.lookup_alias(class);
        if alias == 0 {
            return;
        }
        for entry in cache.values_mut() {
            if entry.dst_alias == alias {
                entry.non_owning = true;
                entry.kind = SlotCacheKind::Rooted;
            }
        }
    }

    pub(super) fn mark_slot_cache_non_owning(&mut self, frame: &Frame<'_>, class: u32) {
        Self::mark_cache_non_owning(&mut self.slot_cache, frame, class);
    }

    pub(super) fn invalidate_slot_cache_all(&mut self) {
        self.slot_cache.clear();
        self.known_field_aliases.clear();
        self.downgrade_hoisted_dense_arrays();
        self.slot_cache_mutated.record_all();
        self.slot_cache_allocated = true;
    }

    pub(super) fn invalidate_slot_cache_gc(&mut self) {
        self.slot_cache
            .retain(|_, entry| entry.kind == SlotCacheKind::Rooted || entry.non_owning);
        self.slot_cache_allocated = true;
    }

    pub(super) fn downgrade_hoisted_dense_map(map: &mut FxHashMap<u32, KnownArray>) {
        Self::downgrade_hoisted_dense_map_for(map, None);
    }

    pub(super) fn downgrade_hoisted_dense_map_for(
        map: &mut FxHashMap<u32, KnownArray>,
        mut_alias: Option<u32>,
    ) {
        for entry in map.values_mut() {
            if let (
                Some(m),
                KnownArray::HoistedDense {
                    excluded_mut_alias: Some(ex),
                    ..
                },
            ) = (mut_alias, *entry)
                && m == ex
            {
                continue;
            }
            *entry = entry.downgrade_hoisted();
        }
    }

    pub(super) fn downgrade_hoisted_dense_arrays(&mut self) {
        Self::downgrade_hoisted_dense_map(&mut self.known_arrays);
    }

    pub(super) fn invalidate_indexed_mutation(&mut self, recv_alias: u32) {
        let mut_alias = (recv_alias != 0).then_some(recv_alias);
        self.slot_cache_mutated
            .record_index_or_length_for(recv_alias);
        self.slot_cache_allocated = true;
        Self::downgrade_hoisted_dense_map_for(&mut self.known_arrays, mut_alias);
        let known_arrays = &self.known_arrays;
        self.slot_cache.retain(|&(owner_alias, _), entry| {
            if entry.kind != SlotCacheKind::Rooted && !entry.non_owning {
                return false;
            }
            if !entry.is_index_or_length {
                return true;
            }
            mut_alias.is_some_and(|m| {
                matches!(
                    known_arrays.get(&owner_alias),
                    Some(KnownArray::HoistedDense {
                        excluded_mut_alias: Some(ex),
                        ..
                    }) if *ex == m
                )
            })
        });
    }

    pub(super) fn intersect_field_aliases(
        existing: &mut FxHashMap<(u32, JsString), u32>,
        current: &FxHashMap<(u32, JsString), u32>,
    ) {
        existing.retain(|key, alias| current.get(key) == Some(alias));
    }

    pub(super) fn intersect_known_arrays(
        existing: &mut FxHashMap<u32, KnownArray>,
        current: &FxHashMap<u32, KnownArray>,
    ) {
        existing.retain(|alias, prev| {
            let Some(&cur) = current.get(alias) else {
                return false;
            };
            if *prev == cur {
                return true;
            }
            let prev_base = prev.downgrade_hoisted();
            let cur_base = cur.downgrade_hoisted();
            if prev_base == cur_base {
                *prev = prev_base;
                true
            } else {
                false
            }
        });
    }

    pub(super) fn record_return_known_arrays(&mut self) {
        match &mut self.return_known_arrays {
            ReturnMerge::Disabled => {}
            ReturnMerge::Unvisited => {
                self.return_known_arrays = ReturnMerge::Value(self.known_arrays.clone());
            }
            ReturnMerge::Value(existing) => {
                Self::intersect_known_arrays(existing, &self.known_arrays);
            }
        }
    }

    pub(super) fn record_return_known_masks(&mut self) {
        let current = self.known_valid_masks;
        match &mut self.return_known_masks {
            ReturnMerge::Disabled => {}
            ReturnMerge::Unvisited => self.return_known_masks = ReturnMerge::Value(current),
            ReturnMerge::Value(existing) => *existing = existing.intersect(current),
        }
    }

    pub(super) fn record_return_value_knowledge(&mut self) {
        match &mut self.return_value_knowledge {
            ReturnMerge::Disabled => {}
            ReturnMerge::Unvisited => {
                self.return_value_knowledge = ReturnMerge::Value(self.value_knowledge.clone());
            }
            ReturnMerge::Value(existing) => {
                existing.intersect(&self.value_knowledge);
            }
        }
    }

    pub(super) fn intersect_slot_caches(
        existing: &mut FxHashMap<(u32, JsString), CachedSlot>,
        current: &FxHashMap<(u32, JsString), CachedSlot>,
    ) {
        existing.retain(|key, prev| {
            let Some(cur) = current.get(key) else {
                return false;
            };
            let both_non_owning = prev.non_owning && cur.non_owning;
            let both_object_or_null = prev.object_or_null && cur.object_or_null;
            if cur.value.bits != prev.value.bits {
                return false;
            }
            let Some(kind) = prev.kind.weaken(cur.kind) else {
                return false;
            };
            prev.kind = kind;
            prev.non_owning = both_non_owning;
            prev.object_or_null = both_object_or_null;
            if prev.dst_alias != cur.dst_alias {
                prev.dst_alias = 0;
            }
            prev.source_facts = match (prev.source_facts, cur.source_facts) {
                (Some(a), Some(b))
                    if a.shape == b.shape && a.data == b.data && a.write_shape == b.write_shape =>
                {
                    Some(a)
                }
                _ => None,
            };
            true
        });
    }

    pub(super) fn record_return_slot_cache(&mut self) {
        match &mut self.return_slot_cache {
            ReturnMerge::Disabled => {}
            ReturnMerge::Unvisited => {
                self.return_slot_cache = ReturnMerge::Value(self.slot_cache.clone());
            }
            ReturnMerge::Value(existing) => Self::intersect_slot_caches(existing, &self.slot_cache),
        }
    }

    pub(super) fn is_statically_rooted(
        frame: &Frame<'_>,
        op_index: usize,
        src: crate::vm::opcode::RegisterOperand,
        is_top_level: bool,
    ) -> bool {
        let src_class = frame.classes.register(op_index, src);
        if src_class == 0 {
            return false;
        }
        match frame.classes.origin(src_class) {
            Some(ClassOrigin::Input(_)) => is_top_level,
            Some(ClassOrigin::Result(def_idx)) => {
                let def_op = &frame.function.plan.operations[def_idx];
                match def_op.step {
                    Step::Literal(..)
                    | Step::EmptyObject(..)
                    | Step::NewArray(..)
                    | Step::NewI32Array(..)
                    | Step::ConcatRange(..)
                    | Step::CoerceToString(..)
                    | Step::Concat3(..)
                    | Step::GetFunction(..)
                    | Step::Construct(..)
                    | Step::CaptureCapturedLocator(Some(_), ..)
                    | Step::TypeOf(..)
                    | Step::Length(..) => true,
                    Step::Call(..) => {
                        !frame.return_transient_calls.contains_key(&def_op.pc)
                            && !frame.return_no_gc_object_calls.contains(&def_op.pc)
                            && !frame.may_hold_unrooted_objects
                    }
                    Step::Load(_, load_src, _) => {
                        let pc = def_op.pc;
                        frame.virtuals.is_empty()
                            && !frame.function.plan.transient_loads.contains(&pc)
                            && !frame.function.plan.store_transient_loads.contains(&pc)
                            && !frame.transient_shared_loads.contains(&pc)
                            && !frame.no_gc_object_loads.contains(&pc)
                            && frame
                                .virtual_args_of(frame.classes.register(def_idx, load_src))
                                .is_none()
                            && frame
                                .virtual_array_of(frame.classes.register(def_idx, load_src))
                                .is_none()
                    }
                    Step::LoadIndexed(..)
                    | Step::Captured(..)
                    | Step::Global(..)
                    | Step::CaptureGlobalLocator(Some(_), ..) => {
                        let pc = def_op.pc;
                        !frame.function.plan.transient_loads.contains(&pc)
                            && !frame.function.plan.store_transient_loads.contains(&pc)
                            && !frame.transient_shared_loads.contains(&pc)
                            && !frame.no_gc_object_loads.contains(&pc)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Forgets every fact about objects. Called after any code that can run
    /// JavaScript or change an object's layout.
    pub(super) fn clobber(&mut self) {
        self.bump_const_gen();
        self.clobber_local();
    }

    /// Forgets every local SSA object/holder/mask/captured-slot fact without
    /// bumping `Tier::const_gen` (used at inlined virtual-closure boundaries,
    /// where the body itself bumps `const_gen` if it performs a watched write).
    pub(super) fn clobber_local(&mut self) {
        self.clobber_epoch = self.clobber_epoch.wrapping_add(1);
        self.invalidate_slot_cache_all();
        self.known_valid_masks = KnownValidMasks::default();
        if self.facts.is_empty()
            && self.captured_slots.is_empty()
            && self.captured_batch_vars.is_empty()
            && self.holders.is_empty()
            && self.global_values.is_empty()
            && self.valid_mask_slots.is_empty()
        {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        for &variable in self
            .facts
            .iter()
            .chain(self.captured_slots.iter())
            .chain(self.holders.values())
        {
            self.builder.def_var(variable, zero);
        }
        for &(base_var, _, _, _) in &self.captured_batch_vars {
            self.builder.def_var(base_var, zero);
        }
        for cache in self.global_values.values() {
            self.builder.def_var(cache.valid, zero);
        }
        for &slot in &self.valid_mask_slots {
            self.builder.def_var(slot.var, zero);
        }
    }

    /// Revalidates every active lazy outer captured-slots batch pointer against
    /// its shared `CapturedSlotsCache::callee_bits`, clearing it branchlessly
    /// ONLY if it points to the shared cache (`cur == slots_addr`) and a
    /// re-entrant call to a different closure overwrote the cache slots.
    /// Frame-local stack buffers (`cur != slots_addr`) are immune to re-entrancy.
    pub(super) fn refresh_captured_batch_after_call(&mut self) {
        if self.captured_batch_vars.is_empty() {
            return;
        }
        let z = self.builder.ins().iconst(WORD, 0);
        for &(base_var, cache_addr, slots_addr, callee_bits) in &self.captured_batch_vars {
            let cur = self.builder.use_var(base_var);
            let not_shared = self
                .builder
                .ins()
                .icmp_imm(IntCC::NotEqual, cur, slots_addr as i64);
            let cache_ptr = self.builder.ins().iconst(WORD, cache_addr as i64);
            let cached_callee = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(CapturedSlotsCache, callee_bits) as i32,
            );
            let same = self
                .builder
                .ins()
                .icmp(IntCC::Equal, cached_callee, callee_bits);
            let valid = self.builder.ins().bor(not_shared, same);
            let kept = self.builder.ins().select(valid, cur, z);
            self.builder.def_var(base_var, kept);
        }
    }

    /// Clobbers local object facts after a `Call::Native` / `Call::SelfRecursive`
    /// with `CallClobber::Full`, preserving `const_global_valid_mask`,
    /// `inherited_valid_mask`, `instanceof_valid_mask`, `vconstruct_valid_mask`, and
    /// cached captured slot addresses (`self.captured_slots` / `self.captured_batch_vars`)
    /// if the callee did not bump `Tier::const_gen`.
    pub(super) fn clobber_after_native_call_full(&mut self, pre_call_gen: Option<Value>) {
        self.clobber_epoch = self.clobber_epoch.wrapping_add(1);
        self.invalidate_slot_cache_all();
        self.known_valid_masks = KnownValidMasks::default();
        let preserve_const_cache = pre_call_gen.is_some() && self.const_mask_cache_addr != 0;
        let primary_holder_key = self.primary_holder.map(|(key, _)| key);
        let mut zero = None;
        for &variable in &self.facts {
            let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
            self.builder.def_var(variable, z);
        }
        for (&key, &variable) in &self.holders {
            if preserve_const_cache && Some(key) == primary_holder_key {
                continue;
            }
            let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
            self.builder.def_var(variable, z);
        }
        for cache in self.global_values.values() {
            let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
            self.builder.def_var(cache.valid, z);
        }
        if preserve_const_cache && let Some(pre_gen) = pre_call_gen {
            for idx in 0..self.valid_mask_slots.len() {
                let slot = self.valid_mask_slots[idx];
                if slot.all_bits != slot.cacheable_mask {
                    if slot.cacheable_mask == 0 {
                        let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                        self.builder.def_var(slot.var, z);
                    } else {
                        let cur = self.builder.use_var(slot.var);
                        let kept = self.builder.ins().band_imm(cur, slot.cacheable_mask as i64);
                        self.builder.def_var(slot.var, kept);
                    }
                }
            }
            let gen_ptr = self.word(self.const_gen_addr);
            let post_gen = self
                .builder
                .ins()
                .load(WORD, MemFlags::trusted(), gen_ptr, 0);
            let changed = self.builder.ins().icmp(IntCC::NotEqual, post_gen, pre_gen);
            let reload = self.builder.create_block();
            self.builder.set_cold_block(reload);
            let done = self.builder.create_block();
            self.builder.ins().brif(changed, reload, &[], done, &[]);
            self.builder.switch_to_block(reload);
            self.load_const_masks_from_cache();
            if !self.captured_slots.is_empty() || !self.captured_batch_vars.is_empty() {
                let z = self.builder.ins().iconst(WORD, 0);
                for &variable in &self.captured_slots {
                    self.builder.def_var(variable, z);
                }
                for &(base_var, _, _, _) in &self.captured_batch_vars {
                    self.builder.def_var(base_var, z);
                }
            }
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
            self.refresh_captured_batch_after_call();
            return;
        }
        let post_gen = self.load_const_masks_from_cache();
        if !self.captured_slots.is_empty() || !self.captured_batch_vars.is_empty() {
            let z = zero.unwrap_or_else(|| self.builder.ins().iconst(WORD, 0));
            if let Some(pre_gen) = pre_call_gen {
                let post_gen = post_gen.unwrap_or_else(|| {
                    let gen_ptr = self.word(self.const_gen_addr);
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), gen_ptr, 0)
                });
                let same_gen = self.builder.ins().icmp(IntCC::Equal, post_gen, pre_gen);
                for &variable in &self.captured_slots {
                    let cur = self.builder.use_var(variable);
                    let kept = self.builder.ins().select(same_gen, cur, z);
                    self.builder.def_var(variable, kept);
                }
                for &(base_var, cache_addr, slots_addr, callee_bits) in &self.captured_batch_vars {
                    let cur = self.builder.use_var(base_var);
                    let not_shared =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::NotEqual, cur, slots_addr as i64);
                    let cache_ptr = self.builder.ins().iconst(WORD, cache_addr as i64);
                    let cached_callee = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        cache_ptr,
                        offset_of!(CapturedSlotsCache, callee_bits) as i32,
                    );
                    let same_callee =
                        self.builder
                            .ins()
                            .icmp(IntCC::Equal, cached_callee, callee_bits);
                    let valid_buf = self.builder.ins().bor(not_shared, same_callee);
                    let keep = self.builder.ins().band(same_gen, valid_buf);
                    let kept = self.builder.ins().select(keep, cur, z);
                    self.builder.def_var(base_var, kept);
                }
            } else {
                for &variable in &self.captured_slots {
                    self.builder.def_var(variable, z);
                }
                for &(base_var, _, _, _) in &self.captured_batch_vars {
                    self.builder.def_var(base_var, z);
                }
            }
        }
    }

    pub(super) fn clobber_local_global_values(&mut self) {
        self.known_valid_masks = KnownValidMasks::default();
        if self.global_values.is_empty() && self.valid_mask_slots.is_empty() {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        for cache in self.global_values.values() {
            self.builder.def_var(cache.valid, zero);
        }
        for &slot in &self.valid_mask_slots {
            self.builder.def_var(slot.var, zero);
        }
    }

    pub(super) fn clobber_global_values(&mut self) {
        self.bump_const_gen();
        self.clobber_local_global_values();
        if !self.holders.is_empty() {
            let zero = self.builder.ins().iconst(WORD, 0);
            for &variable in self.holders.values() {
                self.builder.def_var(variable, zero);
            }
        }
    }

    /// Clobbers per-receiver shape/storage facts and non-cacheable shared slots
    /// after a clean `graph::write` on an ordinary shared-shape object that is
    /// not watched by `ConstWatch` and not `"prototype"`. Leaves `const_gen`,
    /// `ConstMaskCache` cacheable bits, `holders`, and `captured_slots` intact.
    pub(super) fn clobber_after_clean_shared_write(&mut self) {
        let mut zero = None;
        for &variable in &self.facts {
            let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
            self.builder.def_var(variable, z);
        }
        for cache in self.global_values.values() {
            if cache.shape_tag == Shape::JIT_SHARED_TAG {
                let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                self.builder.def_var(cache.valid, z);
            }
        }
        let slot_cacheable = |var: Option<Variable>| -> u64 {
            var.and_then(|v| self.valid_mask_slots.iter().find(|s| s.var == v))
                .map_or(0, |s| s.cacheable_mask)
        };
        let cg_clear =
            self.const_global_shared_mask & !slot_cacheable(self.const_global_valid_mask);
        let inh_clear = self.inherited_shared_mask & !slot_cacheable(self.inherited_valid_mask);
        let vc_clear = self.vconstruct_shared_mask & !slot_cacheable(self.vconstruct_valid_mask);
        self.clear_const_global_bits(cg_clear);
        self.clear_inherited_bits(inh_clear);
        self.clear_vconstruct_bits(vc_clear);
    }

    /// Clobbers local facts, holders, and global/inherited/instanceof masks
    /// after a const-invalidating `graph::write` (which already bumped `const_gen`).
    pub(super) fn clobber_after_dirty_write(&mut self) {
        self.mark_const_deps_dirty();
        self.clobber_local_global_values();
        if !self.facts.is_empty() || !self.holders.is_empty() {
            let zero = self.builder.ins().iconst(WORD, 0);
            for &variable in self.facts.iter().chain(self.holders.values()) {
                self.builder.def_var(variable, zero);
            }
        }
    }

    /// Invalidates cached mutable global slot values after `compact_loop_roots`
    /// truncates `ObjectRoots`/`OwnedRoots`. Leaves `const_global_valid_mask`,
    /// `known_valid_masks.const_global`, and `realm_poison_clear` intact because
    /// constant global snapshots are primitives or pinned in `dependencies.global_values`
    /// and `compact_loop_roots` never mutates shapes, globals, or binding environments.
    pub(super) fn clobber_global_value_slots(&mut self) {
        if self.global_values.is_empty() {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        for cache in self.global_values.values() {
            self.builder.def_var(cache.valid, zero);
        }
    }

    pub(super) fn clobber_written_globals(&mut self, written: &WrittenGlobals) {
        self.clobber_array_proto_clean();
        if self.global_values.is_empty()
            && self.const_global_valid_mask.is_none()
            && self.inherited_valid_mask.is_none()
            && self.vconstruct_valid_mask.is_none()
        {
            return;
        }
        match written {
            WrittenGlobals::All => self.clobber_local_global_values(),
            WrittenGlobals::Slots(slots) => {
                if slots.is_empty() {
                    return;
                }
                let mut zero = None;
                for (&(hkey, slot_index), cache) in &self.global_values {
                    if slots.contains(&(hkey.0, slot_index)) {
                        let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                        self.builder.def_var(cache.valid, z);
                    }
                }
                if !self.const_global_by_object_slot.is_empty() {
                    let mut clear_mask = 0u64;
                    for slot in slots {
                        if let Some(&bits) = self.const_global_by_object_slot.get(slot) {
                            clear_mask |= bits;
                        }
                    }
                    self.clear_const_global_bits(clear_mask);
                }
                if !self.inherited_by_object_slot.is_empty() {
                    let mut clear_mask = 0u64;
                    for slot in slots {
                        if let Some(&bits) = self.inherited_by_object_slot.get(slot) {
                            clear_mask |= bits;
                        }
                    }
                    self.clear_inherited_bits(clear_mask);
                }
                if !self.vconstruct_by_object_slot.is_empty() {
                    let mut clear_mask = 0u64;
                    for slot in slots {
                        if let Some(&bits) = self.vconstruct_by_object_slot.get(slot) {
                            clear_mask |= bits;
                        }
                    }
                    self.clear_vconstruct_bits(clear_mask);
                }
            }
        }
    }

    /// Invalidates cached mutable shared-shape global slot values without wiping
    /// name-precise inherited, constant-global, or virtual-constructor validity masks.
    pub(super) fn clobber_mutable_shared_global_values(&mut self) {
        let mut zero = None;
        for cache in self.global_values.values() {
            if cache.shape_tag == Shape::JIT_SHARED_TAG {
                let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                self.builder.def_var(cache.valid, z);
            }
        }
    }

    pub(super) fn clobber_shared_global_values(&mut self) {
        self.clobber_mutable_shared_global_values();
        self.clear_const_global_bits(self.const_global_shared_mask);
        self.clear_inherited_bits(self.inherited_shared_mask);
        self.clear_vconstruct_bits(self.vconstruct_shared_mask);
    }

    pub(super) fn clobber_shared_global_values_for(&mut self, shape: usize, index: u32) {
        let mut zero = None;
        for (&(hkey, slot_index), cache) in &self.global_values {
            if cache.shape_tag == Shape::JIT_SHARED_TAG && hkey.2 == shape && slot_index == index {
                let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                self.builder.def_var(cache.valid, z);
            }
        }
        if let Some(&clear_mask) = self.const_global_shared_by_slot.get(&(shape, index)) {
            self.clear_const_global_bits(clear_mask);
        }
        if let Some(&clear_mask) = self.inherited_shared_by_slot.get(&(shape, index)) {
            self.clear_inherited_bits(clear_mask);
        }
        if let Some(&clear_mask) = self.vconstruct_shared_by_slot.get(&(shape, index)) {
            self.clear_vconstruct_bits(clear_mask);
        }
    }

    /// Records the speculative IC site that missed into `Activation` and exits
    /// to `miss` without merging a slow-path fallback back into hot SSA flow.
    pub(super) fn emit_ic_deopt(
        &mut self,
        function: &Gc<Function>,
        pc: u32,
        allow_retry: bool,
        miss: Block,
    ) {
        self.emit_ic_deopt_mode(function, pc, u8::from(allow_retry), allow_retry, miss);
    }

    /// Records a single-site speculative deopt so only `(code_id, pc)` falls
    /// back on recompile without bulk-disabling other speculative sites.
    pub(super) fn emit_single_site_deopt(&mut self, function: &Gc<Function>, pc: u32, miss: Block) {
        self.emit_ic_deopt_mode(function, pc, runtime::IC_DEOPT_SINGLE_SITE, true, miss);
    }

    fn emit_ic_deopt_mode(
        &mut self,
        function: &Gc<Function>,
        pc: u32,
        mode: u8,
        site_retry: bool,
        miss: Block,
    ) {
        let code_id = function.code().debug_id;
        if !self
            .dependencies
            .speculative_ic_sites
            .iter()
            .any(|&(c, p, _)| (c, p) == (code_id, pc))
        {
            self.dependencies
                .speculative_ic_sites
                .push((code_id, pc, site_retry));
        }
        let code_id_val = self.builder.ins().iconst(WORD, code_id as i64);
        let pc_val = self.word(pc as usize);
        let mode_val = self.builder.ins().iconst(types::I8, i64::from(mode));
        self.builder.ins().store(
            MemFlags::trusted(),
            code_id_val,
            self.activation,
            offset_of!(Activation, deopted_ic_code) as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            pc_val,
            self.activation,
            offset_of!(Activation, deopted_ic_pc) as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            mode_val,
            self.activation,
            offset_of!(Activation, deopted_ic_allow_retry) as i32,
        );
        self.builder.ins().jump(miss, &[]);
    }
}
