//! Property loads and stores.

use super::*;

impl Emitter<'_, '_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_const_property(
        &mut self,
        function: &Gc<Function>,
        pc: u32,
        index: usize,
        receiver: Pair,
        const_obj: &JsObject,
        access: GlobalSlot,
        const_val: ConstSlotValue,
        method: Option<&MethodDispatch<'_>>,
        miss: Block,
    ) -> (Pair, Option<JsObject>) {
        let speculate_ic = (method.is_some() || self.allow_speculate_ic)
            && !self
                .ic_fallback_sites
                .contains(&(function.code().debug_id, pc));
        let obj_addr = access.object;
        let slot_idx = access.field.index;
        if self.pinned_const_objects.insert(obj_addr) {
            self.dependencies
                .global_values
                .push(Box::new(JsValue::from(const_obj.clone())));
        }
        let (expected_bits, owner_ptr, next_const_obj, method_index) = match const_val {
            ConstSlotValue::Primitive(bits) => (bits, 0, None, None),
            ConstSlotValue::Snapshot(snapshot) => {
                let bits = snapshot.jit_bits();
                let owner = std::ptr::from_ref(&*snapshot) as usize;
                let next_obj = snapshot.as_object();
                let m_idx = method.and_then(|method| {
                    method.targets.iter().enumerate().find_map(|(idx, target)| {
                        let matches_key =
                            runtime::Key::from_value(&snapshot, target.function().key.arguments)
                                == Some(target.function().key);
                        let elided_ok = method
                            .elided
                            .get(idx)
                            .copied()
                            .flatten()
                            .is_none_or(|(elided_bits, _)| elided_bits == bits);
                        (matches_key && elided_ok).then_some(idx)
                    })
                });
                self.dependencies.global_values.push(snapshot);
                (bits, owner, next_obj, m_idx)
            }
        };
        let hkey = holder_key(obj_addr, &access.field, 0);
        let const_bit = self.const_global_bit(hkey, slot_idx);
        if let Some((_, bit_mask)) = const_bit
            && (self.known_valid_masks.const_global & bit_mask) != 0
        {
            if let Some(method) = method {
                if let Some(idx) = method_index {
                    let selector = self.word(idx + 1);
                    self.builder.def_var(method.selector, selector);
                    self.event(7);
                    method.all_paths_selected.set(true);
                } else {
                    let no_target = self.word(0);
                    self.builder.def_var(method.selector, no_target);
                    method.all_paths_selected.set(false);
                }
                method.verified_ordinary_writes.set(false);
            }
            return (
                Pair {
                    bits: self.word(expected_bits as usize),
                    owner: self.word(owner_ptr),
                },
                next_const_obj,
            );
        }
        let cached = if const_bit.is_none() {
            self.global_values.get(&(hkey, slot_idx)).copied()
        } else {
            None
        };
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
            fixed_named_slot_cached(
                self.builder,
                fallback,
                obj_addr,
                &access.field,
                Some(StorageCache {
                    variable: holder,
                    nonzero: &mut self.nonzero,
                    dirty: None,
                }),
            )
        };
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
            self.emit_ic_deopt(function, pc, method.is_some(), miss);
        } else {
            let prev_cold = std::mem::replace(&mut self.cold, true);
            let slow_val = self.load(
                function, None, index, receiver, false, None, None, false, false, false, miss,
            );
            self.cold = prev_cold;
            let slow_changed =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, slow_val.bits, expected_bits as i64);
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
            let cur_mask = self.builder.use_var(mask_var);
            let next_mask = self.builder.ins().bor_imm(cur_mask, bit_mask as i64);
            self.builder.def_var(mask_var, next_mask);
            self.mark_const_mask_dirty();
        } else if let Some(cached) = cached {
            let one = self.word(1);
            let bits_const = self.word(expected_bits as usize);
            let owner_const = self.word(owner_ptr);
            self.builder.def_var(cached.valid, one);
            self.builder.def_var(cached.bits, bits_const);
            self.builder.def_var(cached.owner, owner_const);
        }
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
        if speculate_ic && let Some((_, bit_mask)) = const_bit {
            self.known_valid_masks.const_global |= bit_mask;
        }
        if let Some(method) = method {
            if let Some(idx) = method_index {
                let selector = self.word(idx + 1);
                self.builder.def_var(method.selector, selector);
                self.event(7);
                method.all_paths_selected.set(true);
            } else {
                let no_target = self.word(0);
                self.builder.def_var(method.selector, no_target);
                method.all_paths_selected.set(false);
            }
            method.verified_ordinary_writes.set(false);
        }
        (
            Pair {
                bits: self.word(expected_bits as usize),
                owner: self.word(owner_ptr),
            },
            next_const_obj,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub(super) fn load(
        &mut self,
        function: &Gc<Function>,
        pc: Option<u32>,
        index: usize,
        receiver: Pair,
        known_object: bool,
        method: Option<&MethodDispatch<'_>>,
        facts: Option<ReceiverFacts>,
        transient: bool,
        transient_shared: bool,
        no_gc_object: bool,
        miss: Block,
    ) -> Pair {
        if let Some(method) = method {
            let no_target = self.word(0);
            self.builder.def_var(method.selector, no_target);
        }
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let joined = self.create_block();
        self.builder.append_block_param(joined, WORD);
        self.builder.append_block_param(joined, WORD);
        let ic = &function.code().ic[index];
        let cache = ic.native_own_slot();
        let inherited = ic.native_inherited_slots();
        let slots = self.create_block();
        self.builder.append_block_param(slots, WORD);
        let own_slots = if transient_shared && !transient {
            let block = self.create_block();
            self.builder.append_block_param(block, WORD);
            block
        } else {
            slots
        };
        let own = ic.native_own_snapshots();
        let has_ic_snapshot = !own.is_empty() || !inherited.is_empty();
        let inherited_ready = !inherited.is_empty() || !ic.has_observed_inherited();
        let allow_ic_retry = method.is_some();
        let speculate_ic = (method.is_some()
            || (self.allow_speculate_ic
                && (own.len() + inherited.len() == 1
                    || (!own.is_empty() && !own.is_full() && inherited.is_empty())
                    || (!inherited.is_empty() && !inherited.is_full() && own.is_empty()))))
            && pc.is_some_and(|pc| {
                has_ic_snapshot
                    && !ic.megamorphic.get()
                    && inherited_ready
                    && !self
                        .ic_fallback_sites
                        .contains(&(function.code().debug_id, pc))
            });
        let string_proto = (!known_object && !speculate_ic)
            .then(|| function.string_prototype_slot(index))
            .flatten();
        let has_string_proto = string_proto.is_some();
        if let Some((proto_slot, snapshot)) = string_proto {
            let kind = self.kind(receiver.bits);
            let is_string =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, kind, JsValue::JIT_STRING_TAG as i64);
            let string_hit = self.create_block();
            let string_cold = has_ic_snapshot;
            if string_cold {
                self.builder.set_cold_block(string_hit);
            }
            let object_path = self.create_block();
            self.builder
                .ins()
                .brif(is_string, string_hit, &[], object_path, &[]);
            self.builder.switch_to_block(string_hit);
            let slot = if string_cold {
                fixed_named_slot_cold(self.builder, fallback, proto_slot.object, &proto_slot.field)
            } else {
                let holder = self.holder(proto_slot.object, &proto_slot.field);
                fixed_named_slot_cached(
                    self.builder,
                    fallback,
                    proto_slot.object,
                    &proto_slot.field,
                    Some(StorageCache {
                        variable: holder,
                        nonzero: &mut self.nonzero,
                        dirty: None,
                    }),
                )
            };
            self.dependencies.global_slots.push(proto_slot.field);
            self.event(6);
            if let Some(snapshot) = snapshot {
                let expected_bits = snapshot.jit_bits();
                let owner_ptr = std::ptr::from_ref(&*snapshot) as usize;
                self.dependencies.global_values.push(snapshot);
                let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let changed =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, bits, expected_bits as i64);
                let replaced = self.builder.create_block();
                self.builder.set_cold_block(replaced);
                let owner = self.word(owner_ptr);
                self.builder.ins().brif(
                    changed,
                    replaced,
                    &[],
                    joined,
                    &[bits.into(), owner.into()],
                );
                self.builder.switch_to_block(replaced);
            }
            self.builder.ins().jump(slots, &[slot.into()]);
            self.builder.switch_to_block(object_path);
        }
        let method_all_selected = method.is_some_and(|method| {
            speculate_ic
                && own.is_empty()
                && !inherited.is_empty()
                && !has_string_proto
                && inherited.iter().all(|entry| {
                    method.targets.iter().any(|target| {
                        runtime::Key::from_value(&entry.value, target.function().key.arguments)
                            == Some(target.function().key)
                    })
                })
        });
        let mono_shape = if speculate_ic && !has_string_proto {
            if own.len() == 1 && inherited.is_empty() {
                Some(own[0].shape())
            } else if inherited.len() == 1 && own.is_empty() {
                Some(inherited[0].receiver_shape())
            } else {
                None
            }
        } else {
            None
        };
        let ordinary_writes =
            facts.is_some_and(|f| f.require_ordinary_writes) && speculate_ic && !has_string_proto;
        let use_inherited_cache = !speculate_ic
            && (!inherited.is_empty() || ic.has_observed_inherited() || method.is_some());
        let try_inherited_cache = use_inherited_cache.then(|| {
            let block = self.builder.create_block();
            self.builder.set_cold_block(block);
            block
        });
        let inherited_miss = try_inherited_cache.unwrap_or(fallback);
        let unique_cache = (own.is_empty() && inherited.is_empty()).then(|| {
            let cache = Box::new(UniqueOwnCache::default());
            let cache_ptr = std::ptr::from_ref(&*cache) as usize;
            let slot_ptr = cache.slot_ptr() as usize;
            self.dependencies.unique_own_caches.push(cache);
            let block = self.create_block();
            (cache_ptr, slot_ptr, block)
        });
        let check_tag = unique_cache.is_some();
        let receiver_miss = unique_cache.map_or(fallback, |(_, _, block)| block);
        let inherited_only = own.is_empty() && !inherited.is_empty();
        let needs_data = facts.is_some()
            && (ordinary_writes
                || facts.is_some_and(|f| f.write_shape.is_some())
                || method.is_some_and(|m| {
                    m.targets.iter().any(|target| {
                        matches!(target, Call::Inline(f, _) if f.plan.reads_this || f.plan.writes_this)
                    })
                }));
        let (shape, prepared_opt) = if inherited_only && !needs_data {
            (
                self.read_receiver_shape(
                    receiver_miss,
                    receiver.bits,
                    facts,
                    ordinary_writes,
                    known_object,
                    check_tag,
                ),
                None,
            )
        } else {
            let prepared = self.read_receiver(
                receiver_miss,
                receiver.bits,
                facts,
                ordinary_writes,
                known_object,
                check_tag,
            );
            (prepared.shape, Some(prepared))
        };
        let mut single_inherited_bit = None;
        for entry in &inherited {
            let hit = self.create_block();
            let other = self.create_block();
            let matches =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, shape, entry.receiver_shape() as i64);
            self.builder.ins().brif(matches, hit, &[], other, &[]);
            self.builder.switch_to_block(hit);
            let method_index = method.and_then(|method| {
                method.targets.iter().position(|target| {
                    runtime::Key::from_value(&entry.value, target.function().key.arguments)
                        == Some(target.function().key)
                })
            });
            let entry_bits = entry.value_bits();
            let entry_owning =
                (entry_bits & JsValue::JIT_KIND_MASK) >= JsValue::JIT_FIRST_POINTER_TAG;
            let elide_callee = method
                .is_some_and(|m| method_index.is_some_and(|idx| m.elided_target(idx, entry_bits)));
            let cached_bit = if method_index.is_some() || entry_owning {
                self.inherited_values
                    .get(&inherited_value_key(entry))
                    .copied()
            } else {
                None
            };
            if let (Some(mask_var), Some(bit_mask)) = (self.inherited_valid_mask, cached_bit) {
                if (self.known_valid_masks.inherited & bit_mask) != 0 {
                    if let (Some(method), Some(index)) = (method, method_index) {
                        let selector = self.word(index + 1);
                        self.builder.def_var(method.selector, selector);
                        self.event(7);
                    }
                    if elide_callee {
                        let zero = self.word(0);
                        self.builder.ins().jump(joined, &[zero.into(), zero.into()]);
                    } else {
                        let expected = self.word(entry_bits as usize);
                        let owner = if entry_owning {
                            self.word(std::ptr::from_ref(&*entry.value) as usize)
                        } else {
                            self.word(0)
                        };
                        self.builder
                            .ins()
                            .jump(joined, &[expected.into(), owner.into()]);
                    }
                } else {
                    if inherited_only
                        && inherited.len() == 1
                        && speculate_ic
                        && !has_string_proto
                        && method_all_selected
                    {
                        single_inherited_bit = Some(bit_mask);
                    }
                    let verified = self.create_block();
                    let verify = self.builder.create_block();
                    self.builder.set_cold_block(verify);
                    let mask = self.builder.use_var(mask_var);
                    let valid = self.builder.ins().band_imm(mask, bit_mask as i64);
                    self.builder.ins().brif(valid, verified, &[], verify, &[]);

                    self.builder.switch_to_block(verify);
                    let replaced = self.builder.create_block();
                    self.builder.set_cold_block(replaced);
                    let slot = self.verify_inherited_value(entry, inherited_miss, replaced);
                    self.mark_inherited_valid(mask_var, bit_mask);
                    self.builder.ins().jump(verified, &[]);

                    self.builder.switch_to_block(replaced);
                    if method_all_selected {
                        self.builder.ins().jump(fallback, &[]);
                    } else {
                        self.builder.ins().jump(slots, &[slot.into()]);
                    }

                    self.builder.switch_to_block(verified);
                    if let (Some(method), Some(index)) = (method, method_index) {
                        let selector = self.word(index + 1);
                        self.builder.def_var(method.selector, selector);
                        self.event(7);
                    }
                    if elide_callee {
                        let zero = self.word(0);
                        self.builder.ins().jump(joined, &[zero.into(), zero.into()]);
                    } else {
                        let expected = self.word(entry_bits as usize);
                        let owner = if entry_owning {
                            self.word(std::ptr::from_ref(&*entry.value) as usize)
                        } else {
                            self.word(0)
                        };
                        self.builder
                            .ins()
                            .jump(joined, &[expected.into(), owner.into()]);
                    }
                }
            } else {
                let holder = self.inherited_holder(entry);
                let slot = inherited_slot_cached(
                    self.builder,
                    inherited_miss,
                    entry,
                    Some(StorageCache {
                        variable: holder,
                        nonzero: &mut self.nonzero,
                        dirty: None,
                    }),
                );
                self.event(6);
                if method_index.is_some() || entry_owning {
                    // Shapes fix the location of the property, while this guard
                    // verifies its value. Using the GC-rooted snapshot skips
                    // pushing the object into `Activation.objects`.
                    let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                    let changed =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::NotEqual, bits, entry_bits as i64);
                    let replaced = self.builder.create_block();
                    self.builder.set_cold_block(replaced);
                    self.check(changed, replaced);
                    if let (Some(method), Some(index)) = (method, method_index) {
                        let selector = self.word(index + 1);
                        self.builder.def_var(method.selector, selector);
                        self.event(7);
                    }
                    if elide_callee {
                        let zero = self.word(0);
                        self.builder.ins().jump(joined, &[zero.into(), zero.into()]);
                    } else {
                        let owner = if entry_owning {
                            self.word(std::ptr::from_ref(&*entry.value) as usize)
                        } else {
                            self.word(0)
                        };
                        self.builder
                            .ins()
                            .jump(joined, &[bits.into(), owner.into()]);
                    }
                    self.builder.switch_to_block(replaced);
                    if method_all_selected {
                        self.builder.ins().jump(fallback, &[]);
                    } else {
                        self.builder.ins().jump(slots, &[slot.into()]);
                    }
                } else {
                    self.builder.ins().jump(slots, &[slot.into()]);
                }
            }
            self.builder.switch_to_block(other);
        }
        if speculate_ic && own.is_empty() {
            self.builder.ins().jump(fallback, &[]);
        } else {
            let prepared = prepared_opt.unwrap_or_else(|| {
                let data = self.verified_data(receiver.bits, facts);
                ReadReceiver::known(shape, data, shape)
            });
            // A site that read from several layouts keeps one slot guard for each.
            for (idx, entry) in own.iter().enumerate() {
                let hit = self.create_block();
                let other = self.create_block();
                if idx + 1 == own.len() {
                    self.builder.set_cold_block(other);
                }
                let matches =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::Equal, prepared.shape, entry.shape() as i64);
                self.builder.ins().brif(matches, hit, &[], other, &[]);
                self.builder.switch_to_block(hit);
                let slot = prepared.indexed_slot(self.builder, fallback, entry.index);
                self.event(10);
                self.builder.ins().jump(own_slots, &[slot.into()]);
                self.builder.switch_to_block(other);
            }
            if speculate_ic {
                self.builder.ins().jump(fallback, &[]);
            } else if let Some(try_inherited_cache) = try_inherited_cache {
                let slot = prepared.slot(self.builder, try_inherited_cache, &cache);
                self.builder.ins().jump(own_slots, &[slot.into()]);
                self.builder.switch_to_block(try_inherited_cache);
                let inherited_cache = ic.native_inherited_cache();
                let slot = prepared.inherited_cache_slot(self.builder, fallback, &inherited_cache);
                self.event(6);
                self.builder.ins().jump(slots, &[slot.into()]);
                self.dependencies.inherited_caches.push(inherited_cache);
                self.dependencies.caches.push(cache);
            } else {
                let slot = prepared.slot(self.builder, fallback, &cache);
                self.builder.ins().jump(own_slots, &[slot.into()]);
                self.dependencies.caches.push(cache);
            }
        }
        if let Some((_, slot_ptr, try_unique)) = unique_cache {
            self.builder.switch_to_block(try_unique);
            let slot = unique_own_slot(
                self.builder,
                fallback,
                receiver.bits,
                slot_ptr,
                offset_of!(UniqueOwnSlot, shape),
                offset_of!(UniqueOwnSlot, version_ptr),
                offset_of!(UniqueOwnSlot, version),
                offset_of!(UniqueOwnSlot, index),
            );
            self.event(10);
            self.builder.ins().jump(slots, &[slot.into()]);
        }
        self.dependencies.own_snapshots.extend(own);
        self.dependencies.inherited_slots.extend(inherited);
        self.builder.switch_to_block(slots);
        let slot = self.builder.block_params(slots)[0];
        if transient {
            let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
            self.builder.ins().jump(joined, &[bits.into(), slot.into()]);
        } else {
            self.retain_slot_no_gc(slot, no_gc_object, joined, miss);
        }
        if own_slots != slots {
            self.builder.switch_to_block(own_slots);
            let slot = self.builder.block_params(own_slots)[0];
            let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
            self.builder.ins().jump(joined, &[bits.into(), slot.into()]);
        }
        self.builder.switch_to_block(fallback);
        if speculate_ic {
            self.emit_ic_deopt(
                function,
                pc.expect("speculate_ic requires pc"),
                allow_ic_retry,
                miss,
            );
        } else {
            if !check_tag && let Some(facts) = facts {
                let zero = self.word(0);
                self.builder.def_var(facts.shape, zero);
                if let Some(ws) = facts.write_shape {
                    self.builder.def_var(ws, zero);
                }
            }
            let function = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            let index = self.word(index);
            let owner = if let Some((cache_ptr, _, _)) = unique_cache {
                let unique_cache_word = self.word(cache_ptr);
                self.helper(
                    self.signatures.materialize_live_2,
                    read_unique as *const () as usize,
                    &[
                        self.activation,
                        function,
                        index,
                        receiver.bits,
                        receiver.owner,
                        unique_cache_word,
                    ],
                )
            } else {
                self.helper(
                    self.signatures.global,
                    read as *const () as usize,
                    &[
                        self.activation,
                        function,
                        index,
                        receiver.bits,
                        receiver.owner,
                    ],
                )
            };
            self.require_nonzero(owner, miss);
            let found = self.root_value(owner);
            self.builder
                .ins()
                .jump(joined, &[found.bits.into(), found.owner.into()]);
        }
        self.builder.switch_to_block(joined);
        if let Some(bit_mask) = single_inherited_bit {
            self.known_valid_masks.inherited |= bit_mask;
        }
        if let Some(method) = method {
            method.all_paths_selected.set(method_all_selected);
            method.verified_ordinary_writes.set(ordinary_writes);
            if method_all_selected {
                method.load_epoch.set(Some(self.clobber_epoch));
            }
        }
        if let (Some(shape_addr), Some(facts)) = (mono_shape, facts) {
            let shape_const = self.word(shape_addr);
            self.nonzero.push(shape_const);
            self.builder.def_var(facts.shape, shape_const);
            if ordinary_writes && let Some(ws) = facts.write_shape {
                self.builder.def_var(ws, shape_const);
            }
        }
        Pair::block_params(self.builder, joined)
    }

    pub(super) fn emit_virtual_construct_guard(&mut self, meta_idx: usize, miss: Block) {
        let guard_key =
            vconstruct_guard_key(&self.dependencies.virtual_construct_metas[meta_idx].guard);
        if let (Some(mask_var), Some(&bit_mask)) = (
            self.vconstruct_valid_mask,
            self.vconstruct_guards.get(&guard_key),
        ) {
            if (self.known_valid_masks.vconstruct & bit_mask) != 0 {
                return;
            }
            let mask = self.builder.use_var(mask_var);
            let cached = self.builder.ins().band_imm(mask, bit_mask as i64);
            let verify = self.builder.create_block();
            self.builder.set_cold_block(verify);
            let ok = self.create_block();
            self.builder.ins().brif(cached, ok, &[], verify, &[]);

            self.builder.switch_to_block(verify);
            let prev_cold = self.cold;
            self.cold = true;
            self.emit_virtual_construct_guard_body(meta_idx, miss, false);
            self.cold = prev_cold;
            let cur_mask = self.builder.use_var(mask_var);
            let updated_mask = self.builder.ins().bor_imm(cur_mask, bit_mask as i64);
            self.builder.def_var(mask_var, updated_mask);
            if (self.vconstruct_cacheable_mask & bit_mask) != 0 {
                self.mark_const_mask_dirty();
            }
            self.builder.ins().jump(ok, &[]);

            self.builder.switch_to_block(ok);
            self.known_valid_masks.vconstruct |= bit_mask;
            return;
        }
        self.emit_virtual_construct_guard_body(meta_idx, miss, true);
    }

    pub(super) fn emit_virtual_construct_guard_body(
        &mut self,
        meta_idx: usize,
        miss: Block,
        use_holder_cache: bool,
    ) {
        let clone_field = |field: &NativeNamedSlot| NativeNamedSlot {
            shape: field.shape.clone(),
            index: field.index,
            version: field.version,
        };
        match &self.dependencies.virtual_construct_metas[meta_idx].guard {
            VirtualConstructGuard::Direct {
                ctor_obj_ptr,
                ctor_proto_field,
                expected_proto_bits,
                chain_cell,
                ..
            } => {
                let ctor_obj_ptr = *ctor_obj_ptr;
                let ctor_proto_field = clone_field(ctor_proto_field);
                let expected_proto_bits = *expected_proto_bits;
                let chain_valid_ptr = chain_cell.valid_ptr() as usize;

                let holder = use_holder_cache.then(|| self.holder(ctor_obj_ptr, &ctor_proto_field));
                let cache = holder.map(|variable| StorageCache {
                    variable,
                    nonzero: &mut self.nonzero,
                    dirty: None,
                });
                let slot = fixed_named_slot_cached(
                    self.builder,
                    miss,
                    ctor_obj_ptr,
                    &ctor_proto_field,
                    cache,
                );
                let proto_bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let wrong_proto = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    proto_bits,
                    expected_proto_bits as i64,
                );
                self.check(wrong_proto, miss);
                let valid_ptr = self.word(chain_valid_ptr);
                let valid = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), valid_ptr, 0);
                self.require_nonzero(valid, miss);
            }
            #[cfg(not(feature = "trace"))]
            VirtualConstructGuard::ApplyForward {
                wrapper_obj_ptr,
                wrapper_proto_field,
                expected_proto_bits,
                proto_obj_ptr,
                proto_target_field,
                expected_target_bits,
                target_obj_ptr,
                target_shape_addr,
                fn_proto_obj_ptr,
                fn_proto_apply_field,
                expected_apply_bits,
                chain_cell,
                fn_proto_chain,
                ..
            } => {
                let wrapper_obj_ptr = *wrapper_obj_ptr;
                let wrapper_proto_field = clone_field(wrapper_proto_field);
                let expected_proto_bits = *expected_proto_bits;
                let proto_obj_ptr = *proto_obj_ptr;
                let proto_target_field = clone_field(proto_target_field);
                let expected_target_bits = *expected_target_bits;
                let target_obj_ptr = *target_obj_ptr;
                let target_shape_addr = *target_shape_addr;
                let fn_proto_obj_ptr = *fn_proto_obj_ptr;
                let fn_proto_apply_field = clone_field(fn_proto_apply_field);
                let expected_apply_bits = *expected_apply_bits;
                let chain_valid_ptr = chain_cell.valid_ptr() as usize;
                let fn_proto_chain_valid_ptr = fn_proto_chain.valid_ptr() as usize;

                let holder =
                    use_holder_cache.then(|| self.holder(wrapper_obj_ptr, &wrapper_proto_field));
                let cache = holder.map(|variable| StorageCache {
                    variable,
                    nonzero: &mut self.nonzero,
                    dirty: None,
                });
                let slot = fixed_named_slot_cached(
                    self.builder,
                    miss,
                    wrapper_obj_ptr,
                    &wrapper_proto_field,
                    cache,
                );
                let proto_bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let wrong_proto = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    proto_bits,
                    expected_proto_bits as i64,
                );
                self.check(wrong_proto, miss);

                let holder =
                    use_holder_cache.then(|| self.holder(proto_obj_ptr, &proto_target_field));
                let cache = holder.map(|variable| StorageCache {
                    variable,
                    nonzero: &mut self.nonzero,
                    dirty: None,
                });
                let slot = fixed_named_slot_cached(
                    self.builder,
                    miss,
                    proto_obj_ptr,
                    &proto_target_field,
                    cache,
                );
                let target_bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let wrong_target = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    target_bits,
                    expected_target_bits as i64,
                );
                self.check(wrong_target, miss);

                let shape_offset =
                    (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
                let target_obj = self.word(target_obj_ptr);
                let borrow = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    target_obj,
                    JsObject::JIT_BORROW_OFFSET as i32,
                );
                let borrowed = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    borrow,
                    GcRefCell::<ErasedObject>::UNBORROWED as i64,
                );
                self.check(borrowed, miss);
                let actual_shape = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    target_obj,
                    shape_offset + Shape::JIT_SHARED_POINTER_OFFSET as i32,
                );
                let wrong_shape = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    actual_shape,
                    target_shape_addr as i64,
                );
                self.check(wrong_shape, miss);

                let holder =
                    use_holder_cache.then(|| self.holder(fn_proto_obj_ptr, &fn_proto_apply_field));
                let cache = holder.map(|variable| StorageCache {
                    variable,
                    nonzero: &mut self.nonzero,
                    dirty: None,
                });
                let slot = fixed_named_slot_cached(
                    self.builder,
                    miss,
                    fn_proto_obj_ptr,
                    &fn_proto_apply_field,
                    cache,
                );
                let apply_bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let wrong_apply = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    apply_bits,
                    expected_apply_bits as i64,
                );
                self.check(wrong_apply, miss);

                let valid_ptr = self.word(chain_valid_ptr);
                let valid = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), valid_ptr, 0);
                self.require_nonzero(valid, miss);
                let fn_valid_ptr = self.word(fn_proto_chain_valid_ptr);
                let fn_valid =
                    self.builder
                        .ins()
                        .load(types::I8, MemFlags::trusted(), fn_valid_ptr, 0);
                self.require_nonzero(fn_valid, miss);
            }
        }
    }

    pub(super) fn load_virtual_inherited_for_shape(
        &mut self,
        function: &Gc<Function>,
        index: usize,
        receiver_shape: usize,
        method: Option<&MethodDispatch<'_>>,
        miss: Block,
    ) -> Pair {
        if let Some(method) = method {
            let no_target = self.word(0);
            self.builder.def_var(method.selector, no_target);
        }
        let ic = &function.code().ic[index];
        let entry = ic
            .native_inherited_slots()
            .into_iter()
            .find(|entry| entry.receiver_shape() == receiver_shape)
            .expect("escape analysis verified inherited slot for virtual receiver");
        let method_index = method.and_then(|method| {
            method.targets.iter().position(|target| {
                runtime::Key::from_value(&entry.value, target.function().key.arguments)
                    == Some(target.function().key)
            })
        });
        let entry_bits = entry.value_bits();
        let entry_owning = (entry_bits & JsValue::JIT_KIND_MASK) >= JsValue::JIT_FIRST_POINTER_TAG;
        let elide_callee = method
            .is_some_and(|m| method_index.is_some_and(|idx| m.elided_target(idx, entry_bits)));
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        self.builder.append_block_param(joined, WORD);
        let cached_bit = if method_index.is_some() || entry_owning {
            self.inherited_values
                .get(&inherited_value_key(&entry))
                .copied()
        } else {
            None
        };
        if let (Some(mask_var), Some(bit_mask)) = (self.inherited_valid_mask, cached_bit) {
            if (self.known_valid_masks.inherited & bit_mask) != 0 {
                if let (Some(method), Some(target_index)) = (method, method_index) {
                    let selector = self.word(target_index + 1);
                    self.builder.def_var(method.selector, selector);
                    self.event(7);
                }
                if elide_callee {
                    let zero = self.word(0);
                    self.builder.ins().jump(joined, &[zero.into(), zero.into()]);
                } else {
                    let expected = self.word(entry_bits as usize);
                    let owner = if entry_owning {
                        self.word(std::ptr::from_ref(&*entry.value) as usize)
                    } else {
                        self.word(0)
                    };
                    self.builder
                        .ins()
                        .jump(joined, &[expected.into(), owner.into()]);
                }
            } else {
                let verified = self.builder.create_block();
                let verify = self.builder.create_block();
                self.builder.set_cold_block(verify);
                let mask = self.builder.use_var(mask_var);
                let valid = self.builder.ins().band_imm(mask, bit_mask as i64);
                self.builder.ins().brif(valid, verified, &[], verify, &[]);

                self.builder.switch_to_block(verify);
                let replaced = self.builder.create_block();
                self.builder.set_cold_block(replaced);
                let slot = self.verify_inherited_value(&entry, miss, replaced);
                self.mark_inherited_valid(mask_var, bit_mask);
                self.builder.ins().jump(verified, &[]);

                self.builder.switch_to_block(replaced);
                self.retain_slot(slot, joined, miss);

                self.builder.switch_to_block(verified);
                if let (Some(method), Some(target_index)) = (method, method_index) {
                    let selector = self.word(target_index + 1);
                    self.builder.def_var(method.selector, selector);
                    self.event(7);
                }
                if elide_callee {
                    let zero = self.word(0);
                    self.builder.ins().jump(joined, &[zero.into(), zero.into()]);
                } else {
                    let expected = self.word(entry_bits as usize);
                    let owner = if entry_owning {
                        self.word(std::ptr::from_ref(&*entry.value) as usize)
                    } else {
                        self.word(0)
                    };
                    self.builder
                        .ins()
                        .jump(joined, &[expected.into(), owner.into()]);
                }
            }
        } else {
            let holder = self.inherited_holder(&entry);
            let slot = inherited_slot_cached(
                self.builder,
                miss,
                &entry,
                Some(StorageCache {
                    variable: holder,
                    nonzero: &mut self.nonzero,
                    dirty: None,
                }),
            );
            self.event(6);
            if method_index.is_some() || entry_owning {
                let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let changed = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, bits, entry_bits as i64);
                let replaced = self.builder.create_block();
                self.builder.set_cold_block(replaced);
                self.check(changed, replaced);
                if let (Some(method), Some(target_index)) = (method, method_index) {
                    let selector = self.word(target_index + 1);
                    self.builder.def_var(method.selector, selector);
                    self.event(7);
                }
                if elide_callee {
                    let zero = self.word(0);
                    self.builder.ins().jump(joined, &[zero.into(), zero.into()]);
                } else {
                    let owner = if entry_owning {
                        self.word(std::ptr::from_ref(&*entry.value) as usize)
                    } else {
                        self.word(0)
                    };
                    self.builder
                        .ins()
                        .jump(joined, &[bits.into(), owner.into()]);
                }
                self.builder.switch_to_block(replaced);
            }
            self.retain_slot(slot, joined, miss);
        }
        self.dependencies.inherited_slots.push(entry);
        self.builder.switch_to_block(joined);
        Pair::block_params(self.builder, joined)
    }

    /// Non-object pointers (strings, symbols and big integers) need the Rust
    /// ownership path. As in `is_owning`, compare the signed boxed word.
    pub(super) fn primitive_or_object(&mut self, bits: Value) -> Value {
        self.builder
            .ins()
            .icmp_imm(IntCC::SignedLessThan, bits, JsValue::JIT_STRING_TAG as i64)
    }

    pub(super) fn emit_write_slot(
        &mut self,
        slot: Value,
        src: Pair,
        src_kind: WriteSrcKind,
        prev_non_owning: bool,
        done: Block,
    ) {
        if prev_non_owning {
            match src_kind {
                WriteSrcKind::NonOwning | WriteSrcKind::Nullish => {
                    self.builder
                        .ins()
                        .store(MemFlags::trusted(), src.bits, slot, 0);
                    self.builder.ins().jump(done, &[]);
                    return;
                }
                WriteSrcKind::Object => {
                    let slow_owned = self.builder.create_block();
                    self.builder.set_cold_block(slow_owned);
                    let src_ptr = self
                        .builder
                        .ins()
                        .band_imm(src.bits, JsValue::JIT_POINTER_MASK as i64);
                    let rc = self.builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        src_ptr,
                        JsObject::JIT_REF_COUNT_OFFSET as i32,
                    );
                    let new_rc = self.builder.ins().iadd_imm(rc, 1);
                    let masked_rc = self
                        .builder
                        .ins()
                        .band_imm(new_rc, i64::from(JsObject::JIT_REF_COUNT_MASK));
                    let overflow = self.builder.ins().icmp_imm(IntCC::Equal, masked_rc, 0);
                    let store_rc = self.builder.create_block();
                    self.builder
                        .ins()
                        .brif(overflow, slow_owned, &[], store_rc, &[]);

                    self.builder.switch_to_block(store_rc);
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        new_rc,
                        src_ptr,
                        JsObject::JIT_REF_COUNT_OFFSET as i32,
                    );
                    self.builder
                        .ins()
                        .store(MemFlags::trusted(), src.bits, slot, 0);
                    self.builder.ins().jump(done, &[]);

                    self.builder.switch_to_block(slow_owned);
                    self.invoke(
                        self.signatures.write_slot,
                        write_slot as *const () as usize,
                        &[slot, src.bits, src.owner],
                    );
                    self.builder.ins().jump(done, &[]);
                    return;
                }
                WriteSrcKind::Any => {
                    let src_owns = is_owning(self.builder, src.bits);
                    let primitive = self.builder.create_block();
                    let owned = self.builder.create_block();
                    self.builder
                        .ins()
                        .brif(src_owns, owned, &[], primitive, &[]);

                    self.builder.switch_to_block(primitive);
                    self.builder
                        .ins()
                        .store(MemFlags::trusted(), src.bits, slot, 0);
                    self.builder.ins().jump(done, &[]);

                    self.builder.switch_to_block(owned);
                    let src_is_obj = self.primitive_or_object(src.bits);
                    let inc_src = self.builder.create_block();
                    let slow_owned = self.builder.create_block();
                    self.builder.set_cold_block(slow_owned);
                    self.builder
                        .ins()
                        .brif(src_is_obj, inc_src, &[], slow_owned, &[]);

                    self.builder.switch_to_block(inc_src);
                    let src_ptr = self
                        .builder
                        .ins()
                        .band_imm(src.bits, JsValue::JIT_POINTER_MASK as i64);
                    let rc = self.builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        src_ptr,
                        JsObject::JIT_REF_COUNT_OFFSET as i32,
                    );
                    let new_rc = self.builder.ins().iadd_imm(rc, 1);
                    let masked_rc = self
                        .builder
                        .ins()
                        .band_imm(new_rc, i64::from(JsObject::JIT_REF_COUNT_MASK));
                    let overflow = self.builder.ins().icmp_imm(IntCC::Equal, masked_rc, 0);
                    let store_rc = self.builder.create_block();
                    self.builder
                        .ins()
                        .brif(overflow, slow_owned, &[], store_rc, &[]);

                    self.builder.switch_to_block(store_rc);
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        new_rc,
                        src_ptr,
                        JsObject::JIT_REF_COUNT_OFFSET as i32,
                    );
                    self.builder
                        .ins()
                        .store(MemFlags::trusted(), src.bits, slot, 0);
                    self.builder.ins().jump(done, &[]);

                    self.builder.switch_to_block(slow_owned);
                    self.invoke(
                        self.signatures.write_slot,
                        write_slot as *const () as usize,
                        &[slot, src.bits, src.owner],
                    );
                    self.builder.ins().jump(done, &[]);
                    return;
                }
            }
        }
        let previous = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
        let changed = self.builder.ins().icmp(IntCC::NotEqual, src.bits, previous);
        let replace = self.builder.create_block();
        self.builder.ins().brif(changed, replace, &[], done, &[]);
        self.builder.switch_to_block(replace);

        match src_kind {
            WriteSrcKind::Object => {
                let prev_fast = self.primitive_or_object(previous);
                let fast_object = self.builder.create_block();
                let slow_owned = self.builder.create_block();
                self.builder.set_cold_block(slow_owned);
                self.builder
                    .ins()
                    .brif(prev_fast, fast_object, &[], slow_owned, &[]);

                self.builder.switch_to_block(fast_object);
                let src_ptr = self
                    .builder
                    .ins()
                    .band_imm(src.bits, JsValue::JIT_POINTER_MASK as i64);
                let rc = self.builder.ins().load(
                    types::I32,
                    MemFlags::trusted(),
                    src_ptr,
                    JsObject::JIT_REF_COUNT_OFFSET as i32,
                );
                let new_rc = self.builder.ins().iadd_imm(rc, 1);
                let masked_rc = self
                    .builder
                    .ins()
                    .band_imm(new_rc, i64::from(JsObject::JIT_REF_COUNT_MASK));
                let overflow = self.builder.ins().icmp_imm(IntCC::Equal, masked_rc, 0);
                let store_rc = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(overflow, slow_owned, &[], store_rc, &[]);

                self.builder.switch_to_block(store_rc);
                self.builder.ins().store(
                    MemFlags::trusted(),
                    new_rc,
                    src_ptr,
                    JsObject::JIT_REF_COUNT_OFFSET as i32,
                );
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, slot, 0);
                let prev_is_obj = is_owning(self.builder, previous);
                let dec_prev = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(prev_is_obj, dec_prev, &[], done, &[]);

                self.builder.switch_to_block(dec_prev);
                let prev_ptr = self
                    .builder
                    .ins()
                    .band_imm(previous, JsValue::JIT_POINTER_MASK as i64);
                let prev_rc = self.builder.ins().load(
                    types::I32,
                    MemFlags::trusted(),
                    prev_ptr,
                    JsObject::JIT_REF_COUNT_OFFSET as i32,
                );
                let dec_rc = self.builder.ins().iadd_imm(prev_rc, -1);
                self.builder.ins().store(
                    MemFlags::trusted(),
                    dec_rc,
                    prev_ptr,
                    JsObject::JIT_REF_COUNT_OFFSET as i32,
                );
                self.builder.ins().jump(done, &[]);

                self.builder.switch_to_block(slow_owned);
                self.invoke(
                    self.signatures.write_slot,
                    write_slot as *const () as usize,
                    &[slot, src.bits, src.owner],
                );
                self.builder.ins().jump(done, &[]);
            }
            WriteSrcKind::NonOwning | WriteSrcKind::Nullish => {
                let may_own = is_owning(self.builder, previous);
                let owned = self.builder.create_block();
                if src_kind == WriteSrcKind::NonOwning {
                    self.builder.set_cold_block(owned);
                }
                let primitive = self.builder.create_block();
                self.builder.ins().brif(may_own, owned, &[], primitive, &[]);
                self.builder.switch_to_block(primitive);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, slot, 0);
                self.builder.ins().jump(done, &[]);

                self.builder.switch_to_block(owned);
                let prev_is_obj = self.primitive_or_object(previous);
                let fast_object = self.builder.create_block();
                if src_kind == WriteSrcKind::NonOwning {
                    self.builder.set_cold_block(fast_object);
                }
                let slow_owned = self.builder.create_block();
                self.builder.set_cold_block(slow_owned);
                self.builder
                    .ins()
                    .brif(prev_is_obj, fast_object, &[], slow_owned, &[]);

                self.builder.switch_to_block(fast_object);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, slot, 0);
                let prev_ptr = self
                    .builder
                    .ins()
                    .band_imm(previous, JsValue::JIT_POINTER_MASK as i64);
                let prev_rc = self.builder.ins().load(
                    types::I32,
                    MemFlags::trusted(),
                    prev_ptr,
                    JsObject::JIT_REF_COUNT_OFFSET as i32,
                );
                let dec_rc = self.builder.ins().iadd_imm(prev_rc, -1);
                self.builder.ins().store(
                    MemFlags::trusted(),
                    dec_rc,
                    prev_ptr,
                    JsObject::JIT_REF_COUNT_OFFSET as i32,
                );
                self.builder.ins().jump(done, &[]);

                self.builder.switch_to_block(slow_owned);
                self.invoke(
                    self.signatures.write_slot,
                    write_slot as *const () as usize,
                    &[slot, src.bits, src.owner],
                );
                self.builder.ins().jump(done, &[]);
            }
            WriteSrcKind::Any => {
                // Signed order puts all non-owning values below the first
                // pointer tag, including negative doubles. Compare whole
                // words here and defer subtype checks to the owning path.
                let largest = self.builder.ins().smax(src.bits, previous);
                let owns = is_owning(self.builder, largest);
                let primitive = self.builder.create_block();
                let owned = self.builder.create_block();
                self.builder.ins().brif(owns, owned, &[], primitive, &[]);

                self.builder.switch_to_block(primitive);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, slot, 0);
                self.builder.ins().jump(done, &[]);

                self.builder.switch_to_block(owned);
                let fast_ok = self.primitive_or_object(largest);
                let fast_object = self.builder.create_block();
                let slow_owned = self.builder.create_block();
                self.builder.set_cold_block(slow_owned);
                self.builder
                    .ins()
                    .brif(fast_ok, fast_object, &[], slow_owned, &[]);

                self.builder.switch_to_block(fast_object);
                // At least one object and no other pointer subtypes.
                let src_is_obj = is_owning(self.builder, src.bits);
                let inc_src = self.builder.create_block();
                let store_prim_over_obj = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(src_is_obj, inc_src, &[], store_prim_over_obj, &[]);

                let dec_prev = self.builder.create_block();
                self.builder.switch_to_block(store_prim_over_obj);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, slot, 0);
                self.builder.ins().jump(dec_prev, &[]);

                self.builder.switch_to_block(inc_src);
                let src_ptr = self
                    .builder
                    .ins()
                    .band_imm(src.bits, JsValue::JIT_POINTER_MASK as i64);
                let rc = self.builder.ins().load(
                    types::I32,
                    MemFlags::trusted(),
                    src_ptr,
                    JsObject::JIT_REF_COUNT_OFFSET as i32,
                );
                let new_rc = self.builder.ins().iadd_imm(rc, 1);
                let masked_rc = self
                    .builder
                    .ins()
                    .band_imm(new_rc, i64::from(JsObject::JIT_REF_COUNT_MASK));
                let overflow = self.builder.ins().icmp_imm(IntCC::Equal, masked_rc, 0);
                let store_rc = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(overflow, slow_owned, &[], store_rc, &[]);

                self.builder.switch_to_block(store_rc);
                self.builder.ins().store(
                    MemFlags::trusted(),
                    new_rc,
                    src_ptr,
                    JsObject::JIT_REF_COUNT_OFFSET as i32,
                );
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, slot, 0);
                let prev_is_obj = is_owning(self.builder, previous);
                self.builder
                    .ins()
                    .brif(prev_is_obj, dec_prev, &[], done, &[]);

                self.builder.switch_to_block(dec_prev);
                let prev_ptr = self
                    .builder
                    .ins()
                    .band_imm(previous, JsValue::JIT_POINTER_MASK as i64);
                let prev_rc = self.builder.ins().load(
                    types::I32,
                    MemFlags::trusted(),
                    prev_ptr,
                    JsObject::JIT_REF_COUNT_OFFSET as i32,
                );
                let dec_rc = self.builder.ins().iadd_imm(prev_rc, -1);
                self.builder.ins().store(
                    MemFlags::trusted(),
                    dec_rc,
                    prev_ptr,
                    JsObject::JIT_REF_COUNT_OFFSET as i32,
                );
                self.builder.ins().jump(done, &[]);

                self.builder.switch_to_block(slow_owned);
                self.invoke(
                    self.signatures.write_slot,
                    write_slot as *const () as usize,
                    &[slot, src.bits, src.owner],
                );
                self.builder.ins().jump(done, &[]);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn store(
        &mut self,
        function: &Gc<Function>,
        pc: u32,
        index: usize,
        target: Pair,
        known_object: bool,
        src: Pair,
        src_kind: WriteSrcKind,
        prev_non_owning: bool,
        facts: Option<ReceiverFacts>,
        miss: Block,
    ) -> Option<Value> {
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let done = self.builder.create_block();
        let ic = &function.code().ic[index];
        let cache = ic.native_own_slot();
        let own: Vec<_> = ic
            .native_own_snapshots()
            .into_iter()
            .filter(|entry| entry.writable)
            .collect();
        let speculate_ic = self.allow_speculate_ic
            && is_speculative_store_ic(&self.ic_fallback_sites, function, pc, index);
        let mono_shape = (speculate_ic && own.len() == 1).then(|| own[0].shape());
        let slots = self.builder.create_block();
        self.builder.append_block_param(slots, WORD);
        let prepared = self.write_receiver(fallback, target.bits, facts, known_object, false);
        for (idx, entry) in own.iter().enumerate() {
            let hit = self.builder.create_block();
            let other = self.builder.create_block();
            if idx + 1 == own.len() {
                self.builder.set_cold_block(other);
            }
            let matches =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, prepared.shape, entry.shape() as i64);
            self.builder.ins().brif(matches, hit, &[], other, &[]);
            self.builder.switch_to_block(hit);
            let slot = prepared.indexed_slot(self.builder, entry.index);
            self.clobber_shared_global_values_for(entry.shape(), entry.index);
            if ic.name == PROTOTYPE || self.const_shared_shapes.contains(&entry.shape()) {
                self.bump_const_gen();
            } else {
                self.spec_written_shapes.push(entry.shape());
            }
            self.builder.ins().jump(slots, &[slot.into()]);
            self.builder.switch_to_block(other);
        }
        if speculate_ic {
            self.builder.ins().jump(fallback, &[]);
        } else {
            let slot = prepared.slot(self.builder, fallback, &cache);
            self.clobber_shared_global_values();
            self.bump_const_gen();
            self.builder.ins().jump(slots, &[slot.into()]);
            self.dependencies.caches.push(cache);
        }
        self.dependencies.own_snapshots.extend(own);
        self.builder.switch_to_block(slots);
        let slot = self.builder.block_params(slots)[0];
        self.event(9);
        self.emit_write_slot(slot, src, src_kind, prev_non_owning, done);
        self.builder.switch_to_block(fallback);
        if speculate_ic {
            self.emit_ic_deopt(function, pc, false, miss);
        } else {
            let store_cache = Box::new(StoreCache::default());
            let cache_ptr = self.word(std::ptr::from_ref(&*store_cache) as usize);
            self.dependencies.store_caches.push(store_cache);
            let function = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            let index = self.word(index);
            let wrote = self.helper(
                self.signatures.call,
                write as *const () as usize,
                &[
                    self.activation,
                    cache_ptr,
                    function,
                    index,
                    target.owner,
                    src.bits,
                    src.owner,
                ],
            );
            self.require_nonzero(wrote, miss);
            let dirty_write = self.builder.create_block();
            self.builder.set_cold_block(dirty_write);
            let clean_write = self.builder.create_block();
            let is_dirty = self.builder.ins().icmp_imm(IntCC::NotEqual, wrote, 1);
            self.builder
                .ins()
                .brif(is_dirty, dirty_write, &[], clean_write, &[]);
            self.builder.switch_to_block(clean_write);
            self.clobber_after_clean_shared_write();
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(dirty_write);
            self.clobber_after_dirty_write();
            self.builder.ins().jump(done, &[]);
        }
        self.builder.switch_to_block(done);
        if let (Some(shape_addr), Some(facts)) = (mono_shape, facts) {
            let shape_const = self.word(shape_addr);
            self.nonzero.push(shape_const);
            self.builder.def_var(facts.shape, shape_const);
            if let Some(ws) = facts.write_shape {
                self.builder.def_var(ws, shape_const);
            }
        }
        speculate_ic.then_some(slot)
    }
}
