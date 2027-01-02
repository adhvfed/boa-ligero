//! Global bindings and binding environment guards.

use super::*;

#[derive(Clone, Copy)]
pub(super) enum BindingEnvGuard {
    FlagPtr(Value),
    CleanEnvGen(u64),
}

impl Emitter<'_, '_> {
    pub(super) fn check_realm_env_clean(&mut self, poison_addr: usize, miss: Block) {
        if let Some(expected) = self.realm_clean_env_gen
            && poison_addr == self.realm_global_poison_addr
        {
            let gen_ptr = self.word(crate::environments::env_layout_gen_ptr() as usize);
            let cur_gen = self
                .builder
                .ins()
                .load(WORD, MemFlags::trusted(), gen_ptr, 0);
            let changed = self
                .builder
                .ins()
                .icmp_imm(IntCC::NotEqual, cur_gen, expected as i64);
            self.check(changed, miss);
        } else {
            let flag = self.word(poison_addr);
            let poisoned = self
                .builder
                .ins()
                .load(types::I8, MemFlags::trusted(), flag, 0);
            self.check(poisoned, miss);
        }
    }

    pub(super) fn resolve_binding_env_guard(
        &mut self,
        function: &Gc<Function>,
        selected: &Selected,
        callee: Pair,
        captured_batch: Option<&CapturedBatch>,
        miss: Block,
    ) -> Option<BindingEnvGuard> {
        let check_once = self.root_global_poison_addr != 0
            || (!selected.materializes && !has_calling_loop_site_recursive(function, selected));
        let clean_env_gen = self.realm_clean_env_gen.filter(|_| {
            function.realm.environment().jit_poison_flag() as usize == self.realm_global_poison_addr
        });
        if let Some(expected) = clean_env_gen {
            if check_once {
                if self.root_global_poison_addr == 0 && !self.known_valid_masks.realm_poison_clear {
                    let gen_ptr = self.word(crate::environments::env_layout_gen_ptr() as usize);
                    let cur_gen = self
                        .builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), gen_ptr, 0);
                    let changed =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::NotEqual, cur_gen, expected as i64);
                    self.check(changed, miss);
                }
                return None;
            }
            return Some(BindingEnvGuard::CleanEnvGen(expected));
        }
        if check_once {
            if function.code().has_function_scope() && !function.plan.lazy_vm_env {
                let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
                let flag = self.helper(
                    self.signatures.env_poison_flag,
                    frame_binding_env_poison_flag as *const () as usize,
                    &[self.activation, func_ptr],
                );
                let poisoned = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), flag, 0);
                self.check(poisoned, miss);
            } else if let Some(primary_bits) = function.primary_callee_bits {
                let global_addr = function.realm.environment().jit_poison_flag() as usize;
                let is_primary =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::Equal, callee.bits, primary_bits as i64);
                let slow = self.builder.create_block();
                let done = self.builder.create_block();
                self.builder.set_cold_block(slow);
                if global_addr == self.root_global_poison_addr
                    || (global_addr == self.realm_global_poison_addr
                        && self.known_valid_masks.realm_poison_clear)
                {
                    self.builder.ins().brif(is_primary, done, &[], slow, &[]);
                } else {
                    let primary = self.builder.create_block();
                    self.builder.ins().brif(is_primary, primary, &[], slow, &[]);
                    self.builder.switch_to_block(primary);
                    let global_flag = self.word(global_addr);
                    let poisoned =
                        self.builder
                            .ins()
                            .load(types::I8, MemFlags::trusted(), global_flag, 0);
                    self.check(poisoned, miss);
                    self.builder.ins().jump(done, &[]);
                }

                self.builder.switch_to_block(slow);
                let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
                let flag = self.helper(
                    self.signatures.env_poison_flag,
                    binding_env_poison_flag as *const () as usize,
                    &[func_ptr, callee.bits],
                );
                let poisoned = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), flag, 0);
                self.check(poisoned, miss);
                self.builder.ins().jump(done, &[]);

                self.builder.switch_to_block(done);
            } else if let Some(batch) = captured_batch {
                let flag_offset = (batch.count * size_of::<*const JsValue>()) as i32;
                let flag = self.load_captured_batch_slot(batch, callee, flag_offset, |this| {
                    let func_ptr = this.word(std::ptr::from_ref::<Function>(&**function) as usize);
                    this.helper(
                        this.signatures.env_poison_flag,
                        binding_env_poison_flag as *const () as usize,
                        &[func_ptr, callee.bits],
                    )
                });
                let poisoned = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), flag, 0);
                self.check(poisoned, miss);
            } else {
                let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
                let flag = self.helper(
                    self.signatures.env_poison_flag,
                    binding_env_poison_flag as *const () as usize,
                    &[func_ptr, callee.bits],
                );
                let poisoned = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), flag, 0);
                self.check(poisoned, miss);
            }
            return None;
        }

        let flag = if function.code().has_function_scope() && !function.plan.lazy_vm_env {
            let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            self.helper(
                self.signatures.env_poison_flag,
                frame_binding_env_poison_flag as *const () as usize,
                &[self.activation, func_ptr],
            )
        } else if let Some(primary_bits) = function.primary_callee_bits {
            let global_flag = self.word(function.realm.environment().jit_poison_flag() as usize);
            let is_primary =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, callee.bits, primary_bits as i64);
            let slow = self.builder.create_block();
            let done = self.builder.create_block();
            self.builder.set_cold_block(slow);
            self.builder.append_block_param(done, WORD);
            self.builder
                .ins()
                .brif(is_primary, done, &[global_flag.into()], slow, &[]);

            self.builder.switch_to_block(slow);
            let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            let flag = self.helper(
                self.signatures.env_poison_flag,
                binding_env_poison_flag as *const () as usize,
                &[func_ptr, callee.bits],
            );
            self.builder.ins().jump(done, &[flag.into()]);

            self.builder.switch_to_block(done);
            self.builder.block_params(done)[0]
        } else if let Some(batch) = captured_batch {
            let flag_offset = (batch.count * size_of::<*const JsValue>()) as i32;
            self.load_captured_batch_slot(batch, callee, flag_offset, |this| {
                let func_ptr = this.word(std::ptr::from_ref::<Function>(&**function) as usize);
                this.helper(
                    this.signatures.env_poison_flag,
                    binding_env_poison_flag as *const () as usize,
                    &[func_ptr, callee.bits],
                )
            })
        } else {
            let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            self.helper(
                self.signatures.env_poison_flag,
                binding_env_poison_flag as *const () as usize,
                &[func_ptr, callee.bits],
            )
        };
        Some(BindingEnvGuard::FlagPtr(flag))
    }

    pub(super) fn guard_binding_env(&mut self, guard: BindingEnvGuard, miss: Block) {
        match guard {
            BindingEnvGuard::FlagPtr(poison_flag) => {
                let poisoned =
                    self.builder
                        .ins()
                        .load(types::I8, MemFlags::trusted(), poison_flag, 0);
                self.check(poisoned, miss);
            }
            BindingEnvGuard::CleanEnvGen(expected) => {
                let gen_ptr = self.word(crate::environments::env_layout_gen_ptr() as usize);
                let cur_gen = self
                    .builder
                    .ins()
                    .load(WORD, MemFlags::trusted(), gen_ptr, 0);
                let changed =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, cur_gen, expected as i64);
                self.check(changed, miss);
            }
        }
    }

    fn global_lexical_slot(&mut self, function: &Function, index: u32) -> Value {
        let env = self.word(std::ptr::from_ref(&**function.realm.environment()) as usize);
        let index = self.word(index as usize);
        self.helper(
            self.signatures.env_poison_flag,
            global_declarative_slot as *const () as usize,
            &[env, index],
        )
    }

    fn global_lexical_slot_fast(
        &mut self,
        function: &Function,
        index: u32,
        miss: Block,
    ) -> Option<Value> {
        let slot_ptr = function.realm.environment().jit_slot(index)?;
        let expected = crate::realm::Realm::global_env_resize_gen();
        let gen_ptr = self.word(crate::realm::Realm::global_env_resize_gen_ptr() as usize);
        let cur = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), gen_ptr, 0);
        let changed = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, cur, expected as i64);
        self.check(changed, miss);
        Some(self.word(slot_ptr as usize))
    }

    /// Resolve slots once per invocation when the frame cannot re-enter the
    /// interpreter or change the bindings. Check for an uninitialized slot
    /// only at its actual read, which might be on an untaken branch.
    pub(super) fn predeclare_global_lexical_slots(&mut self, frame: &mut Frame<'_>) {
        for op in &frame.function.plan.operations {
            if let Step::Global(_, binding, None) = op.step
                && frame.in_loop(op.pc)
            {
                let index = frame.function.code().bindings[binding].binding_index();
                frame
                    .global_lexical_slots
                    .entry(index)
                    .or_insert_with(|| self.global_lexical_slot(frame.function, index));
            }
        }
    }

    pub(super) fn checked_lexical_slot(
        &mut self,
        frame: &Frame<'_>,
        binding: usize,
        miss: Block,
    ) -> Value {
        let function = frame.function;
        if let Some(poison_flag) = frame.poison_flag {
            self.guard_binding_env(poison_flag, miss);
        }
        let index = function.code().bindings[binding].binding_index();
        if let Some(&cached) = frame.global_lexical_slots.get(&index) {
            self.require_nonzero(cached, miss);
            cached
        } else if let Some(fast) = self.global_lexical_slot_fast(function, index, miss) {
            fast
        } else {
            let slow = self.global_lexical_slot(function, index);
            self.require_nonzero(slow, miss);
            slow
        }
    }

    pub(super) fn load_global(
        &mut self,
        frame: &Frame<'_>,
        pc: u32,
        binding: usize,
        cache: Option<usize>,
        miss: Block,
    ) -> (Pair, Option<JsObject>) {
        let function = frame.function;
        let callee = frame.captured_callee;
        let poison_flag = frame.poison_flag;
        let transient = (frame.selected.accessor_boundaries.is_empty()
            && function.plan.transient_loads.contains(&pc))
            || frame.transient_shared_loads.contains(&pc);
        let no_gc_object = self.no_gc || frame.no_gc_object_loads.contains(&pc);
        let Some(cache) = cache else {
            let slot = self.checked_lexical_slot(frame, binding, miss);
            self.event(8);
            return (
                self.load_binding_slot(slot, transient, no_gc_object, miss),
                None,
            );
        };
        let speculate_ic = self.allow_speculate_ic
            && !self
                .ic_fallback_sites
                .contains(&(function.code().debug_id, pc));
        let is_self_written = |obj: usize, idx: u32| {
            matches!(
                &self.self_written_globals,
                WrittenGlobals::Slots(slots) if slots.contains(&(obj, idx))
            )
        };
        if let Some((access, expected_bits)) =
            function
                .global_primitive_const(cache)
                .filter(|(access, _)| {
                    !self
                        .skip_const_globals
                        .contains(&(access.object, access.field.index))
                        && !is_self_written(access.object, access.field.index)
                })
        {
            let hkey = holder_key(access.object, &access.field, 0);
            let const_bit = self.const_global_bit(hkey, access.field.index);
            let cached = if const_bit.is_none() {
                self.global_values.get(&(hkey, access.field.index)).copied()
            } else {
                None
            };
            if let Some(poison_flag) = poison_flag {
                self.guard_binding_env(poison_flag, miss);
            }
            if self.try_epoch_const_global(hkey, access.object, &access.field, expected_bits) {
                self.event(8);
                return (self.immediate(expected_bits), None);
            }
            if let Some((_, bit_mask)) = const_bit
                && (self.known_valid_masks.const_global & bit_mask) != 0
            {
                return (self.immediate(expected_bits), None);
            }
            let done = self.builder.create_block();
            if let Some((mask_var, bit_mask)) = const_bit {
                let miss_cache = self.builder.create_block();
                self.builder.set_cold_block(miss_cache);
                let cur_mask = self.builder.use_var(mask_var);
                let valid = self.builder.ins().band_imm(cur_mask, bit_mask as i64);
                self.builder.ins().brif(valid, done, &[], miss_cache, &[]);
                self.builder.switch_to_block(miss_cache);
            } else if let Some(cached) = cached {
                let miss_cache = self.builder.create_block();
                self.builder.set_cold_block(miss_cache);
                let valid = self.builder.use_var(cached.valid);
                self.builder.ins().brif(valid, done, &[], miss_cache, &[]);
                self.builder.switch_to_block(miss_cache);
            }
            let fallback = self.builder.create_block();
            self.builder.set_cold_block(fallback);
            let mutated = self.builder.create_block();
            self.builder.set_cold_block(mutated);
            let slot = if const_bit.is_some() {
                fixed_named_slot_cold(self.builder, fallback, access.object, &access.field)
            } else {
                let holder = self.holder(access.object, &access.field);
                let publish_to = self.holder_cache_address(access.object, &access.field);
                fixed_named_slot_cached(
                    self.builder,
                    fallback,
                    access.object,
                    &access.field,
                    Some(StorageCache {
                        variable: holder,
                        nonzero: &mut self.nonzero,
                        publish_to,
                    }),
                )
            };
            let obj_addr = access.object;
            let slot_idx = access.field.index;
            self.dependencies.global_slots.push(access.field);
            self.dependencies.const_globals.push((obj_addr, slot_idx));
            self.event(8);
            let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
            let changed = self
                .builder
                .ins()
                .icmp_imm(IntCC::NotEqual, bits, expected_bits as i64);
            let ok = self.builder.create_block();
            if const_bit.is_some() || cached.is_some() {
                self.builder.set_cold_block(ok);
            }
            self.builder.ins().brif(changed, mutated, &[], ok, &[]);

            self.builder.switch_to_block(fallback);
            if speculate_ic {
                self.emit_ic_deopt(function, pc, false, miss);
            } else {
                let prev_cold = std::mem::replace(&mut self.cold, true);
                let slow_val = self.load_global_slow(function, callee, cache, miss);
                self.cold = prev_cold;
                let slow_changed = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    slow_val.bits,
                    expected_bits as i64,
                );
                self.builder
                    .ins()
                    .brif(slow_changed, mutated, &[], done, &[]);
            }

            self.builder.switch_to_block(mutated);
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
            self.builder.ins().jump(miss, &[]);

            self.builder.switch_to_block(ok);
            if let Some((mask_var, bit_mask)) = const_bit {
                self.mark_mask_valid(mask_var, bit_mask);
            } else if let Some(cached) = cached {
                let one = self.word(1);
                let val = self.immediate(expected_bits);
                self.builder.def_var(cached.valid, one);
                self.builder.def_var(cached.bits, val.bits);
            }
            self.builder.ins().jump(done, &[]);

            self.builder.switch_to_block(done);
            if speculate_ic && let Some((_, bit_mask)) = const_bit {
                self.known_valid_masks.const_global |= bit_mask;
            }
            return (self.immediate(expected_bits), None);
        }
        if let Some((access, snapshot)) = function.global_slot_with_snapshot(cache) {
            let obj_addr = access.object;
            let slot_idx = access.field.index;
            let hkey = holder_key(obj_addr, &access.field, 0);
            let const_bit = self.const_global_bit(hkey, slot_idx);
            let cached = self.global_values.get(&(hkey, slot_idx)).copied();
            if !self.skip_const_globals.contains(&(obj_addr, slot_idx))
                && !is_self_written(obj_addr, slot_idx)
                && let Some(snapshot) = snapshot
            {
                let expected_bits = snapshot.jit_bits();
                let const_obj = snapshot.as_object();
                self.dependencies.global_values.push(snapshot);
                self.dependencies.const_globals.push((obj_addr, slot_idx));
                if let Some(poison_flag) = poison_flag {
                    self.guard_binding_env(poison_flag, miss);
                }
                if self.try_epoch_const_global(hkey, obj_addr, &access.field, expected_bits) {
                    self.event(8);
                    return (
                        Pair {
                            bits: self.word(expected_bits as usize),
                        },
                        const_obj,
                    );
                }
                if let Some((_, bit_mask)) = const_bit
                    && (self.known_valid_masks.const_global & bit_mask) != 0
                {
                    return (
                        Pair {
                            bits: self.word(expected_bits as usize),
                        },
                        const_obj,
                    );
                }
                let done = self.builder.create_block();
                if let Some((mask_var, bit_mask)) = const_bit {
                    let miss_cache = self.builder.create_block();
                    self.builder.set_cold_block(miss_cache);
                    let cur_mask = self.builder.use_var(mask_var);
                    let valid = self.builder.ins().band_imm(cur_mask, bit_mask as i64);
                    self.builder.ins().brif(valid, done, &[], miss_cache, &[]);
                    self.builder.switch_to_block(miss_cache);
                } else if let Some(cached) = cached {
                    let miss_cache = self.builder.create_block();
                    self.builder.set_cold_block(miss_cache);
                    let valid = self.builder.use_var(cached.valid);
                    self.builder.ins().brif(valid, done, &[], miss_cache, &[]);
                    self.builder.switch_to_block(miss_cache);
                }
                let fallback = self.builder.create_block();
                self.builder.set_cold_block(fallback);
                let mutated = self.builder.create_block();
                self.builder.set_cold_block(mutated);
                let slot = if const_bit.is_some() {
                    fixed_named_slot_cold(self.builder, fallback, obj_addr, &access.field)
                } else {
                    let holder = self.holder(obj_addr, &access.field);
                    let publish_to = self.holder_cache_address(obj_addr, &access.field);
                    fixed_named_slot_cached(
                        self.builder,
                        fallback,
                        obj_addr,
                        &access.field,
                        Some(StorageCache {
                            variable: holder,
                            nonzero: &mut self.nonzero,
                            publish_to,
                        }),
                    )
                };
                self.dependencies.global_slots.push(access.field);
                self.event(8);
                let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let changed =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, bits, expected_bits as i64);
                let ok = self.builder.create_block();
                if const_bit.is_some() || cached.is_some() {
                    self.builder.set_cold_block(ok);
                }
                self.builder.ins().brif(changed, mutated, &[], ok, &[]);

                self.builder.switch_to_block(fallback);
                if speculate_ic {
                    self.emit_ic_deopt(function, pc, false, miss);
                } else {
                    let prev_cold = std::mem::replace(&mut self.cold, true);
                    let slow_val = self.load_global_slow(function, callee, cache, miss);
                    self.cold = prev_cold;
                    let slow_changed = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        slow_val.bits,
                        expected_bits as i64,
                    );
                    self.builder
                        .ins()
                        .brif(slow_changed, mutated, &[], done, &[]);
                }

                self.builder.switch_to_block(mutated);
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
                self.builder.ins().jump(miss, &[]);

                self.builder.switch_to_block(ok);
                if let Some((mask_var, bit_mask)) = const_bit {
                    self.mark_mask_valid(mask_var, bit_mask);
                } else if let Some(cached) = cached {
                    let one = self.word(1);
                    let bits_const = self.word(expected_bits as usize);
                    self.builder.def_var(cached.valid, one);
                    self.builder.def_var(cached.bits, bits_const);
                }
                self.builder.ins().jump(done, &[]);

                self.builder.switch_to_block(done);
                if speculate_ic && let Some((_, bit_mask)) = const_bit {
                    self.known_valid_masks.const_global |= bit_mask;
                }
                return (
                    Pair {
                        bits: self.word(expected_bits as usize),
                    },
                    const_obj,
                );
            }
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, WORD);
            if let Some(cached) = cached {
                let hit = self.builder.create_block();
                let miss_cache = self.builder.create_block();
                let valid = self.builder.use_var(cached.valid);
                self.builder.ins().brif(valid, hit, &[], miss_cache, &[]);
                self.builder.switch_to_block(hit);
                let bits = self.builder.use_var(cached.bits);
                self.builder.ins().jump(joined, &[bits.into()]);
                self.builder.switch_to_block(miss_cache);
            }
            if let Some(poison_flag) = poison_flag {
                self.guard_binding_env(poison_flag, miss);
            }
            let fallback = self.builder.create_block();
            self.builder.set_cold_block(fallback);
            let holder = self.holder(obj_addr, &access.field);
            let publish_to = self.holder_cache_address(obj_addr, &access.field);
            let slot = fixed_named_slot_cached(
                self.builder,
                fallback,
                obj_addr,
                &access.field,
                Some(StorageCache {
                    variable: holder,
                    nonzero: &mut self.nonzero,
                    publish_to,
                }),
            );
            self.dependencies.global_slots.push(access.field);
            self.event(8);
            let skip_retain = transient;
            let populate_cache = cached.filter(|_| !skip_retain && (!no_gc_object || self.no_gc));
            let retain_target = if populate_cache.is_some() {
                let fast_loaded = self.builder.create_block();
                self.builder.append_block_param(fast_loaded, WORD);
                fast_loaded
            } else {
                joined
            };
            if skip_retain {
                let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                self.builder.ins().jump(retain_target, &[bits.into()]);
            } else {
                self.retain_slot_no_gc(slot, no_gc_object, retain_target, miss);
            }
            if let Some(cached) = populate_cache {
                self.builder.switch_to_block(retain_target);
                let value = Pair::block_params(self.builder, retain_target);
                let one = self.word(1);
                self.builder.def_var(cached.valid, one);
                self.builder.def_var(cached.bits, value.bits);
                self.builder.ins().jump(joined, &[value.bits.into()]);
            }
            self.builder.switch_to_block(fallback);
            if speculate_ic {
                self.emit_ic_deopt(function, pc, false, miss);
            } else {
                let value = self.load_global_slow(function, callee, cache, miss);
                self.builder.ins().jump(joined, &[value.bits.into()]);
            }
            self.builder.switch_to_block(joined);
            (Pair::block_params(self.builder, joined), None)
        } else {
            (self.load_global_slow(function, callee, cache, miss), None)
        }
    }

    pub(super) fn global_slot_prev_non_owning(
        &self,
        frame: &Frame<'_>,
        op_index: usize,
        cache: usize,
    ) -> bool {
        let ops = &frame.function.plan.operations;
        let Some(target) = frame.function.global_writable_slot(cache) else {
            return false;
        };
        let mut verified_reg: Option<u32> = None;
        let mut idx = op_index;
        while idx > 0 {
            let cur_pc = ops[idx].pc;
            if ops.iter().any(|op| op.target == Some(cur_pc)) {
                return false;
            }
            idx -= 1;
            let prev = &ops[idx];
            if !prev.step.falls_through() || prev.target.is_some() {
                return false;
            }
            match prev.step {
                Step::Primitive(Primitive::Update(_, src, _)) if verified_reg.is_none() => {
                    verified_reg = Some(u32::from(src));
                }
                Step::CaptureGlobalLocator(Some(dst), _, Some(load_cache))
                | Step::Global(dst, _, Some(load_cache))
                    if verified_reg == Some(u32::from(dst)) =>
                {
                    let load_speculates = self.allow_speculate_ic
                        && !self
                            .ic_fallback_sites
                            .contains(&(frame.function.code().debug_id, prev.pc));
                    return load_speculates
                        && frame.function.global_slot(load_cache).is_some_and(|load| {
                            load.object == target.object && load.field.index == target.field.index
                        });
                }
                Step::PopBinding | Step::Accumulator(_) => {}
                Step::Primitive(Primitive::Move(dst, _) | Primitive::Constant(dst, _))
                    if verified_reg != Some(u32::from(dst)) => {}
                _ => return false,
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn store_global(
        &mut self,
        function: &Gc<Function>,
        pc: u32,
        poison_flag: Option<BindingEnvGuard>,
        binding: usize,
        cache: Option<usize>,
        src: Pair,
        src_kind: WriteSrcKind,
        prev_non_owning: bool,
        miss: Block,
    ) {
        if let Some(poison_flag) = poison_flag {
            self.guard_binding_env(poison_flag, miss);
        }
        if let Some(cache) = cache {
            if let Some(access) = function.global_writable_slot(cache) {
                let speculate_ic = self.allow_speculate_ic
                    && !self
                        .ic_fallback_sites
                        .contains(&(function.code().debug_id, pc));
                let fallback = self.builder.create_block();
                self.builder.set_cold_block(fallback);
                let done = self.builder.create_block();
                let holder = self.holder(access.object, &access.field);
                let publish_to = self.holder_cache_address(access.object, &access.field);
                let slot = fixed_named_slot_cached(
                    self.builder,
                    fallback,
                    access.object,
                    &access.field,
                    Some(StorageCache {
                        variable: holder,
                        nonzero: &mut self.nonzero,
                        publish_to,
                    }),
                );
                let field_index = access.field.index;
                self.dependencies.global_slots.push(access.field);
                let mut zero = None;
                for (&(hkey, slot_index), cached) in &self.global_values {
                    if hkey.0 == access.object && slot_index == field_index {
                        let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                        self.builder.def_var(cached.valid, z);
                    }
                }
                if let Some(&clear_mask) = self
                    .const_global_by_object_slot
                    .get(&(access.object, field_index))
                {
                    self.clear_const_global_bits(clear_mask);
                }
                if let Some(&clear_mask) = self
                    .inherited_by_object_slot
                    .get(&(access.object, field_index))
                {
                    self.clear_inherited_bits(clear_mask);
                }
                if let Some(&clear_mask) = self
                    .vconstruct_by_object_slot
                    .get(&(access.object, field_index))
                {
                    self.clear_vconstruct_bits(clear_mask);
                }
                if self
                    .const_global_slots
                    .contains(&(access.object, field_index))
                {
                    self.bump_const_gen();
                } else {
                    self.spec_written_global_slots
                        .push((access.object, field_index));
                }
                let owner = self.word(access.object);
                let prev_kind = if prev_non_owning {
                    PrevSlotKind::NonOwning
                } else {
                    PrevSlotKind::Any
                };
                self.emit_write_object_slot_at(owner, slot, 0, src, src_kind, prev_kind, done);
                self.builder.switch_to_block(fallback);
                if speculate_ic {
                    self.emit_ic_deopt(function, pc, false, miss);
                } else {
                    let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
                    let index = self.word(cache);
                    let wrote = self.helper(
                        self.signatures.write_global,
                        write_global as *const () as usize,
                        &[func_ptr, index, src.bits],
                    );
                    self.require_nonzero(wrote, miss);
                    self.clobber_global_values();
                    self.builder.ins().jump(done, &[]);
                }
                self.builder.switch_to_block(done);
                return;
            }
            let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            let index = self.word(cache);
            let wrote = self.helper(
                self.signatures.write_global,
                write_global as *const () as usize,
                &[func_ptr, index, src.bits],
            );
            self.require_nonzero(wrote, miss);
            self.clobber_global_values();
        } else {
            let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            let index = self.word(binding);
            let wrote = self.helper(
                self.signatures.write_global,
                write_global_declarative as *const () as usize,
                &[func_ptr, index, src.bits],
            );
            self.require_nonzero(wrote, miss);
            self.clobber_global_values();
        }
    }
}
