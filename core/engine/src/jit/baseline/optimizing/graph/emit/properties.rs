//! Property loads and stores.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PrevSlotKind {
    Any,
    NonOwning,
    Object,
    ObjectOrNull,
}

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
        let (expected_bits, next_const_obj, method_index) = match const_val {
            ConstSlotValue::Primitive(bits) => (bits, None, None),
            ConstSlotValue::Snapshot(snapshot) => {
                let bits = snapshot.jit_bits();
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
                (bits, next_obj, m_idx)
            }
        };
        let hkey = holder_key(obj_addr, &access.field, 0);
        let const_bit = self.const_global_bit(hkey, slot_idx);
        let epoch_ok = self.try_epoch_const_global(hkey, obj_addr, &access.field, expected_bits);
        if epoch_ok
            || (const_bit
                .is_some_and(|(_, bit_mask)| (self.known_valid_masks.const_global & bit_mask) != 0))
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
                    publish_to: None,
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
            let (slow_val, _, _) = self.load(
                function,
                None,
                index,
                receiver,
                KnownType::Any,
                None,
                None,
                false,
                false,
                false,
                miss,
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
            },
            next_const_obj,
        )
    }

    fn ensure_word_block(&mut self, slot: &mut Option<Block>) -> Block {
        *slot.get_or_insert_with(|| {
            let block = self.create_block();
            self.builder.append_block_param(block, WORD);
            block
        })
    }

    #[inline]
    pub(super) fn is_known_object(&self, ty: KnownType, bits: Value) -> bool {
        ty.is_object()
            || (ty.is_object_or_null()
                && !ty.is_null_const()
                && self.value_knowledge.non_null.contains(&bits))
    }

    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub(super) fn load(
        &mut self,
        function: &Gc<Function>,
        pc: Option<u32>,
        index: usize,
        receiver: Pair,
        receiver_ty: KnownType,
        method: Option<&MethodDispatch<'_>>,
        facts: Option<ReceiverFacts>,
        transient: bool,
        transient_shared: bool,
        no_gc_object: bool,
        miss: Block,
    ) -> (Pair, bool, bool) {
        let known_object = self.is_known_object(receiver_ty, receiver.bits);
        let known_shape_info = match receiver_ty {
            KnownType::ObjectShape(raw) => Some((raw, false)),
            KnownType::ObjectShapeOrNull(raw) => Some((raw, true)),
            _ => None,
        };
        if let Some(method) = method {
            let no_target = self.word(0);
            self.builder.def_var(method.selector, no_target);
        }
        let ic = &function.code().ic[index];
        let own_slots_separate = transient_shared && !transient;
        let mut own = ic.native_own_snapshots();
        if let Some((known_raw, needs_null_check)) = known_shape_info
            && let known_clean = known_raw & !Shape::JIT_INLINE_STORAGE_BIT
        {
            let resolved_own = if method.is_some() {
                None
            } else if let Some(entry) = own
                .iter()
                .find(|e| e.shape() == known_clean && e.is_ordinary_named_reads())
            {
                Some((
                    entry.shared_shape().clone(),
                    entry.index,
                    entry.is_inline_storage(),
                    entry.is_ordinary_vtable(),
                ))
            } else if let Some(recv_shape) =
                lookup_known_shape(&self.dependencies.field_reps.deps, known_clean).cloned()
                && recv_shape.is_stable()
                && recv_shape.is_ordinary_named_reads()
                && let Some(slot) = recv_shape.lookup(&PropertyKey::from(ic.name.clone()))
                && !slot.attributes.is_accessor_descriptor()
            {
                self.record_shape_stability(&recv_shape);
                let is_ord_vtable = recv_shape.is_ordinary_vtable();
                Some((recv_shape, slot.index, false, is_ord_vtable))
            } else {
                None
            };
            if let Some((entry_shape, entry_index, entry_inline_storage, entry_ord_vtable)) =
                resolved_own
            {
                if needs_null_check && !self.value_knowledge.non_null.contains(&receiver.bits) {
                    let is_null = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        receiver.bits,
                        JsValue::JIT_NULL_BITS.cast_signed(),
                    );
                    self.check(is_null, miss);
                    self.value_knowledge.non_null.insert(receiver.bits);
                }
                let known_inline = (known_raw & Shape::JIT_INLINE_STORAGE_BIT) != 0;
                let object = self.verified_object_ptr(receiver.bits, true);
                if known_inline && let Some(f) = facts {
                    let shape_const = self.word(known_raw);
                    self.nonzero.push(shape_const);
                    self.builder.def_var(f.shape, shape_const);
                    if entry_ord_vtable && let Some(write_shape) = f.write_shape {
                        self.builder.def_var(write_shape, shape_const);
                    }
                }
                let bits = if known_inline {
                    let offset = (JsObject::JIT_PAYLOAD_OFFSET
                        + entry_index as usize * size_of::<JsValue>())
                        as i32;
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), object, offset)
                } else if entry_inline_storage {
                    const SHAPE_OFFSET: i32 =
                        (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
                    if let Some(f) = facts {
                        let known = self.builder.use_var(f.shape);
                        let check_blk = self.create_block();
                        let ready_blk = self.create_block();
                        self.builder
                            .ins()
                            .brif(known, ready_blk, &[], check_blk, &[]);
                        self.builder.switch_to_block(check_blk);
                        let shape_byte = self.builder.ins().load(
                            types::I8,
                            MemFlags::trusted(),
                            object,
                            SHAPE_OFFSET,
                        );
                        let is_inline = self
                            .builder
                            .ins()
                            .band_imm(shape_byte, Shape::JIT_INLINE_STORAGE_BIT as i64);
                        let not_inline = self.builder.ins().icmp_imm(IntCC::Equal, is_inline, 0);
                        self.check(not_inline, miss);
                        let shape_const = self.word(known_clean | Shape::JIT_INLINE_STORAGE_BIT);
                        self.nonzero.push(shape_const);
                        self.builder.def_var(f.shape, shape_const);
                        if entry_ord_vtable && let Some(write_shape) = f.write_shape {
                            self.builder.def_var(write_shape, shape_const);
                        }
                        self.builder.ins().jump(ready_blk, &[]);
                        self.builder.switch_to_block(ready_blk);
                    } else {
                        let shape_byte = self.builder.ins().load(
                            types::I8,
                            MemFlags::trusted(),
                            object,
                            SHAPE_OFFSET,
                        );
                        let is_inline = self
                            .builder
                            .ins()
                            .band_imm(shape_byte, Shape::JIT_INLINE_STORAGE_BIT as i64);
                        let not_inline = self.builder.ins().icmp_imm(IntCC::Equal, is_inline, 0);
                        self.check(not_inline, miss);
                    }
                    let offset = (JsObject::JIT_PAYLOAD_OFFSET
                        + entry_index as usize * size_of::<JsValue>())
                        as i32;
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), object, offset)
                } else {
                    const SHAPE_OFFSET: i32 =
                        (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
                    const STORAGE_DATA_OFFSET: i32 = (JsObject::JIT_PROPERTIES_OFFSET
                        + offset_of!(PropertyMap, storage)
                        + ObjectStorage::DATA_OFFSET)
                        as i32;
                    let shape_byte = self.builder.ins().load(
                        types::I8,
                        MemFlags::trusted(),
                        object,
                        SHAPE_OFFSET,
                    );
                    let is_inline = self
                        .builder
                        .ins()
                        .band_imm(shape_byte, Shape::JIT_INLINE_STORAGE_BIT as i64);
                    let inline_blk = self.create_block();
                    let ool_blk = self.builder.create_block();
                    self.builder.set_cold_block(ool_blk);
                    let done_blk = self.create_block();
                    self.builder.append_block_param(done_blk, WORD);
                    self.builder
                        .ins()
                        .brif(is_inline, inline_blk, &[], ool_blk, &[]);
                    self.builder.switch_to_block(inline_blk);
                    let in_off = (JsObject::JIT_PAYLOAD_OFFSET
                        + entry_index as usize * size_of::<JsValue>())
                        as i32;
                    let in_val = self
                        .builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), object, in_off);
                    self.builder.ins().jump(done_blk, &[in_val.into()]);
                    self.builder.switch_to_block(ool_blk);
                    let data = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        object,
                        STORAGE_DATA_OFFSET,
                    );
                    let ool_off = (entry_index as usize * size_of::<JsValue>()) as i32;
                    let ool_val = self
                        .builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), data, ool_off);
                    self.builder.ins().jump(done_blk, &[ool_val.into()]);
                    self.builder.switch_to_block(done_blk);
                    self.builder.block_params(done_blk)[0]
                };
                self.event(10);
                let rep = entry_shape.slot_rep(entry_index);
                let is_non_owning = rep.is_non_owning();
                let is_object = rep == crate::object::shape::shared_shape::SlotRep::Object;
                let is_obj_or_null = matches!(
                    rep,
                    crate::object::shape::shared_shape::SlotRep::Object
                        | crate::object::shape::shared_shape::SlotRep::ObjectOrNull
                );
                if is_non_owning {
                    self.record_field_rep(
                        &entry_shape,
                        entry_index,
                        crate::object::shape::shared_shape::SlotRep::NonOwning,
                    );
                } else if is_object && !transient {
                    self.record_field_rep(
                        &entry_shape,
                        entry_index,
                        crate::object::shape::shared_shape::SlotRep::Object,
                    );
                } else if is_obj_or_null {
                    self.record_field_rep(&entry_shape, entry_index, rep);
                }
                let skip_retain = is_non_owning || (is_obj_or_null && (self.no_gc || no_gc_object));
                if !transient && !own_slots_separate && !skip_retain {
                    if is_object {
                        self.borrow_object(bits, miss);
                        self.event(5);
                        return (Pair { bits }, false, true);
                    }
                    let retain_done = self.create_block();
                    self.builder.append_block_param(retain_done, WORD);
                    self.retain_loaded_bits_no_gc(bits, no_gc_object, retain_done, miss);
                    self.builder.switch_to_block(retain_done);
                    let retained = self.builder.block_params(retain_done)[0];
                    return (Pair { bits: retained }, false, is_obj_or_null);
                }
                return (Pair { bits }, is_non_owning, is_obj_or_null);
            }
            let inherited = ic.native_inherited_slots();
            if let Some(entry) = inherited
                .into_iter()
                .find(|e| e.receiver_shape() == known_clean && e.is_ordinary_named_reads())
                && let entry_bits = entry.value_bits()
            {
                let epoch_ok = self.try_epoch_inherited(&entry);
                let mask_entry = (!epoch_ok).then(|| {
                    self.inherited_valid_mask.zip(
                        self.inherited_values
                            .get(&inherited_value_key(&entry))
                            .copied(),
                    )
                });
                if epoch_ok || mask_entry.flatten().is_some() {
                    let method_index = method.and_then(|method| {
                        method.targets.iter().position(|target| {
                            runtime::Key::from_value(&entry.value, target.function().key.arguments)
                                == Some(target.function().key)
                        })
                    });
                    if method.is_none() || method_index.is_some() {
                        if needs_null_check
                            && !self.value_knowledge.non_null.contains(&receiver.bits)
                        {
                            let is_null = self.builder.ins().icmp_imm(
                                IntCC::Equal,
                                receiver.bits,
                                JsValue::JIT_NULL_BITS.cast_signed(),
                            );
                            self.check(is_null, miss);
                            self.value_knowledge.non_null.insert(receiver.bits);
                        }
                        if let Some((mask_var, bit_mask)) = mask_entry.flatten()
                            && (self.known_valid_masks.inherited & bit_mask) == 0
                        {
                            let verified = self.create_block();
                            let verify = self.builder.create_block();
                            self.builder.set_cold_block(verify);
                            let mask = self.builder.use_var(mask_var);
                            let valid = self.builder.ins().band_imm(mask, bit_mask as i64);
                            self.builder.ins().brif(valid, verified, &[], verify, &[]);

                            self.builder.switch_to_block(verify);
                            self.verify_inherited_value(&entry, miss, miss);
                            self.mark_mask_valid(mask_var, bit_mask);
                            self.builder.ins().jump(verified, &[]);

                            self.builder.seal_block(verified);
                            self.builder.switch_to_block(verified);
                            self.known_valid_masks.inherited |= bit_mask;
                        }
                        let mut elide_callee = false;
                        if let (Some(method), Some(idx)) = (method, method_index) {
                            let selector = self.word(idx + 1);
                            self.builder.def_var(method.selector, selector);
                            self.event(7);
                            method.all_paths_selected.set(true);
                            method
                                .verified_ordinary_writes
                                .set(entry.is_ordinary_vtable());
                            elide_callee = method.elided_target(idx, entry_bits);
                        }
                        let inh_non_owning =
                            (entry_bits & JsValue::JIT_KIND_MASK) < JsValue::JIT_FIRST_POINTER_TAG;
                        let inh_obj_or_null = entry.value.is_object() || entry.value.is_null();
                        self.dependencies.inherited_slots.push(entry);
                        self.event(6);
                        let expected = if elide_callee {
                            self.word(0)
                        } else {
                            self.word(entry_bits as usize)
                        };
                        return (Pair { bits: expected }, inh_non_owning, inh_obj_or_null);
                    }
                }
            }
            if method.is_none() {
                let missing = ic.native_missing_slots();
                if let Some(entry) = missing
                    .into_iter()
                    .find(|e| e.receiver_shape() == known_clean && e.is_ordinary_vtable())
                {
                    if needs_null_check && !self.value_knowledge.non_null.contains(&receiver.bits) {
                        let is_null = self.builder.ins().icmp_imm(
                            IntCC::Equal,
                            receiver.bits,
                            JsValue::JIT_NULL_BITS.cast_signed(),
                        );
                        self.check(is_null, miss);
                        self.value_knowledge.non_null.insert(receiver.bits);
                    }
                    let valid_addr = self.word(entry.chain_cell.valid_ptr() as usize);
                    let valid =
                        self.builder
                            .ins()
                            .load(types::I8, MemFlags::trusted(), valid_addr, 0);
                    self.require_nonzero(valid, miss);
                    self.dependencies.missing_slots.push(entry);
                    return (
                        Pair {
                            bits: self.word(JsValue::undefined().jit_bits() as usize),
                        },
                        true,
                        false,
                    );
                }
            }
        }
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let joined = self.create_block();
        self.builder.append_block_param(joined, WORD);
        let cache = ic.native_own_slot();
        // Probe the shared direct map instead of walking a short PIC first.
        if cache.is_megamorphic() {
            own.clear();
        }
        let inherited = ic.native_inherited_slots();
        let missing = if method.is_none() {
            ic.native_missing_slots()
        } else {
            arrayvec::ArrayVec::new()
        };
        let mut slots: Option<Block> = None;
        let mut own_slots: Option<Block> = None;
        let has_ic_snapshot = !own.is_empty() || !inherited.is_empty() || !missing.is_empty();
        let inherited_ready =
            !inherited.is_empty() || !missing.is_empty() || !ic.has_observed_inherited();
        let allow_ic_retry = method.is_some()
            || (!ic.megamorphic.get()
                && own.len() + inherited.len() + missing.len() < own.capacity());
        let speculate_ic = (method.is_some()
            || (self.allow_speculate_ic
                && !own.is_full()
                && !inherited.is_full()
                && !missing.is_full()
                && own.len() + inherited.len() + missing.len() < own.capacity()))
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
            let tag = self.tag(receiver.bits);
            let is_string =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, tag, jit_tag(JsValue::JIT_STRING_TAG));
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
                        publish_to: None,
                    }),
                )
            };
            self.dependencies.global_slots.push(proto_slot.field);
            self.event(6);
            if let Some(snapshot) = snapshot {
                let expected_bits = snapshot.jit_bits();
                self.dependencies.global_values.push(snapshot);
                let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let changed =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, bits, expected_bits as i64);
                let replaced = self.builder.create_block();
                self.builder.set_cold_block(replaced);
                self.builder
                    .ins()
                    .brif(changed, replaced, &[], joined, &[bits.into()]);
                self.builder.switch_to_block(replaced);
            }
            let slots_blk = self.ensure_word_block(&mut slots);
            self.builder.ins().jump(slots_blk, &[slot.into()]);
            self.builder.switch_to_block(object_path);
        }
        let speculate_inherited_values = speculate_ic
            && !has_string_proto
            && !inherited.is_empty()
            && !own.is_full()
            && !inherited.is_full()
            && own.len() + inherited.len() < own.capacity()
            && inherited
                .iter()
                .all(|e| KnownType::inherited_value_known_type(&e.value) != KnownType::Any);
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
        let all_inline = !has_string_proto
            && (!own.is_empty() || !inherited.is_empty() || !missing.is_empty())
            && own.iter().all(NativeOwnSnapshot::is_inline_storage)
            && inherited.iter().all(NativeInheritedSlot::is_inline_storage)
            && missing.iter().all(NativeMissingSlot::is_inline_storage);
        let all_exact = !has_string_proto
            && (!own.is_empty() || !inherited.is_empty() || !missing.is_empty())
            && own.iter().all(NativeOwnSnapshot::is_exact_shape)
            && inherited.iter().all(NativeInheritedSlot::is_exact_shape)
            && missing.iter().all(NativeMissingSlot::is_exact_shape);
        let mono_shape = if speculate_ic && !has_string_proto {
            if own.len() == 1 && inherited.is_empty() && missing.is_empty() {
                own[0].exact_shape()
            } else if inherited.len() == 1 && own.is_empty() && missing.is_empty() {
                inherited[0].exact_receiver_shape()
            } else if missing.len() == 1 && own.is_empty() && inherited.is_empty() {
                missing[0].exact_receiver_shape()
            } else {
                None
            }
        } else {
            None
        };
        let proven_ordinary_by_shape = speculate_ic
            && !has_string_proto
            && (!own.is_empty() || !inherited.is_empty() || !missing.is_empty())
            && own.iter().all(NativeOwnSnapshot::is_ordinary_vtable)
            && inherited
                .iter()
                .all(NativeInheritedSlot::is_ordinary_vtable)
            && missing.iter().all(NativeMissingSlot::is_ordinary_vtable);
        let proven_reads_by_shape = !proven_ordinary_by_shape
            && speculate_ic
            && !has_string_proto
            && (!own.is_empty() || !inherited.is_empty() || !missing.is_empty())
            && own.iter().all(NativeOwnSnapshot::is_ordinary_named_reads)
            && inherited
                .iter()
                .all(NativeInheritedSlot::is_ordinary_named_reads)
            && missing
                .iter()
                .all(NativeMissingSlot::is_ordinary_named_reads);
        let ordinary_writes = proven_ordinary_by_shape
            || (speculate_ic
                && !has_string_proto
                && (facts.is_some_and(|f| f.require_ordinary_writes)
                    || (!ic.observed_non_ordinary()
                        && (!own.is_empty() || !inherited.is_empty() || !missing.is_empty()))));
        let receiver_vtable = if proven_ordinary_by_shape {
            ReceiverVtable::ProvenByShape
        } else if proven_reads_by_shape && !facts.is_some_and(|f| f.require_ordinary_writes) {
            ReceiverVtable::ProvenReadsByShape
        } else if ordinary_writes {
            ReceiverVtable::OrdinaryWrites
        } else {
            ReceiverVtable::Checked
        };
        let use_inherited_cache = !speculate_ic
            && (!inherited.is_empty() || ic.has_observed_inherited() || method.is_some());
        let try_inherited_cache = use_inherited_cache.then(|| {
            let block = self.builder.create_block();
            self.builder.set_cold_block(block);
            block
        });
        let inherited_miss = try_inherited_cache.unwrap_or(fallback);
        let unique_cache = (!cache.is_megamorphic()
            && own.is_empty()
            && inherited.is_empty()
            && missing.is_empty())
        .then(|| {
            let cache = Box::new(UniqueOwnCache::default());
            let cache_ptr = std::ptr::from_ref(&*cache) as usize;
            let slot_ptr = cache.slot_ptr() as usize;
            self.dependencies.unique_own_caches.push(cache);
            let block = self.create_block();
            self.builder.append_block_param(block, WORD);
            self.builder.append_block_param(block, WORD);
            (cache_ptr, slot_ptr, block)
        });
        let check_tag = unique_cache.is_some();
        let unique_miss = unique_cache.map(|(_, _, block)| block);
        let inherited_only = own.is_empty() && (!inherited.is_empty() || !missing.is_empty());
        let needs_data = facts.is_some()
            && (facts.is_some_and(|f| f.require_ordinary_writes || f.write_shape.is_some())
                || method.is_some_and(|m| {
                    m.targets.iter().any(|target| {
                        matches!(target, Call::Inline(f, _) if f.plan.reads_this || f.plan.writes_this)
                    })
                }));
        let (shape, inline_object, prepared_opt) = if (inherited_only && !needs_data) || all_inline
        {
            let shape = self.read_receiver_shape(
                fallback,
                receiver.bits,
                facts,
                receiver_vtable,
                known_object,
                check_tag,
            );
            let inline_object = (all_inline && !own.is_empty())
                .then(|| self.verified_object_ptr(receiver.bits, known_object));
            (shape, inline_object, None)
        } else {
            let prepared = self.read_receiver_with_unique(
                fallback,
                unique_miss,
                receiver.bits,
                facts,
                receiver_vtable,
                known_object,
                check_tag,
            );
            (prepared.shape, None, Some(prepared))
        };
        let cmp_shape = if all_exact || (own.is_empty() && inherited.is_empty()) {
            shape
        } else {
            self.builder
                .ins()
                .band_imm(shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64))
        };
        let mut single_inherited_bit = None;
        for entry in &inherited {
            let hit = self.create_block();
            let other = self.create_block();
            let expected_shape = if all_exact {
                entry
                    .exact_receiver_shape()
                    .expect("all_exact implies non-mixed receiver shape")
            } else {
                entry.receiver_shape()
            };
            let matches =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, cmp_shape, expected_shape as i64);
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
            let cached_bit = self
                .inherited_values
                .get(&inherited_value_key(entry))
                .copied();
            if self.try_epoch_inherited(entry) {
                self.event(6);
                if let (Some(method), Some(index)) = (method, method_index) {
                    let selector = self.word(index + 1);
                    self.builder.def_var(method.selector, selector);
                    self.event(7);
                }
                if elide_callee {
                    let zero = self.word(0);
                    self.builder.ins().jump(joined, &[zero.into()]);
                } else {
                    let expected = self.word(entry_bits as usize);
                    self.builder.ins().jump(joined, &[expected.into()]);
                }
            } else if let (Some(mask_var), Some(bit_mask)) = (self.inherited_valid_mask, cached_bit)
            {
                if (self.known_valid_masks.inherited & bit_mask) != 0 {
                    if let (Some(method), Some(index)) = (method, method_index) {
                        let selector = self.word(index + 1);
                        self.builder.def_var(method.selector, selector);
                        self.event(7);
                    }
                    if elide_callee {
                        let zero = self.word(0);
                        self.builder.ins().jump(joined, &[zero.into()]);
                    } else {
                        let expected = self.word(entry_bits as usize);
                        self.builder.ins().jump(joined, &[expected.into()]);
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
                    self.mark_mask_valid(mask_var, bit_mask);
                    self.builder.ins().jump(verified, &[]);

                    self.builder.switch_to_block(replaced);
                    if method_all_selected || speculate_inherited_values {
                        self.builder.ins().jump(fallback, &[]);
                    } else {
                        let slots_blk = self.ensure_word_block(&mut slots);
                        self.builder.ins().jump(slots_blk, &[slot.into()]);
                    }

                    self.builder.switch_to_block(verified);
                    if let (Some(method), Some(index)) = (method, method_index) {
                        let selector = self.word(index + 1);
                        self.builder.def_var(method.selector, selector);
                        self.event(7);
                    }
                    if elide_callee {
                        let zero = self.word(0);
                        self.builder.ins().jump(joined, &[zero.into()]);
                    } else {
                        let expected = self.word(entry_bits as usize);
                        self.builder.ins().jump(joined, &[expected.into()]);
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
                        publish_to: None,
                    }),
                );
                self.event(6);
                if method_index.is_some() || entry_owning || speculate_inherited_values {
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
                        self.builder.ins().jump(joined, &[zero.into()]);
                    } else {
                        self.builder.ins().jump(joined, &[bits.into()]);
                    }
                    self.builder.switch_to_block(replaced);
                    if method_all_selected || speculate_inherited_values {
                        self.builder.ins().jump(fallback, &[]);
                    } else {
                        let slots_blk = self.ensure_word_block(&mut slots);
                        self.builder.ins().jump(slots_blk, &[slot.into()]);
                    }
                } else {
                    let slots_blk = self.ensure_word_block(&mut slots);
                    self.builder.ins().jump(slots_blk, &[slot.into()]);
                }
            }
            self.builder.switch_to_block(other);
        }
        for entry in &missing {
            let hit = self.create_block();
            let other = self.create_block();
            let expected_shape = if all_exact {
                entry
                    .exact_receiver_shape()
                    .expect("all_exact implies non-mixed receiver shape")
            } else {
                entry.receiver_shape()
            };
            let matches =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, cmp_shape, expected_shape as i64);
            self.builder.ins().brif(matches, hit, &[], other, &[]);
            self.builder.switch_to_block(hit);
            let valid_addr = self.word(entry.chain_cell.valid_ptr() as usize);
            let valid = self
                .builder
                .ins()
                .load(types::I8, MemFlags::trusted(), valid_addr, 0);
            self.require_nonzero(valid, fallback);
            let undef = self.word(JsValue::undefined().jit_bits() as usize);
            self.builder.ins().jump(joined, &[undef.into()]);
            self.builder.switch_to_block(other);
        }
        let mut inline_retain = None;
        let own_entries_non_owning = speculate_ic
            && !own.is_empty()
            && !has_string_proto
            && own.iter().all(|e| e.slot_rep().is_non_owning());
        let own_entries_object = speculate_ic
            && !own.is_empty()
            && !has_string_proto
            && own
                .iter()
                .all(|e| e.slot_rep() == crate::object::shape::shared_shape::SlotRep::Object);
        let own_entries_object_or_null = speculate_ic
            && !own.is_empty()
            && !has_string_proto
            && own.iter().all(|e| {
                matches!(
                    e.slot_rep(),
                    crate::object::shape::shared_shape::SlotRep::Object
                        | crate::object::shape::shared_shape::SlotRep::ObjectOrNull
                )
            });
        let inherited_all_non_owning = inherited.is_empty()
            || (speculate_inherited_values
                && inherited.iter().all(|e| {
                    (e.value_bits() & JsValue::JIT_KIND_MASK) < JsValue::JIT_FIRST_POINTER_TAG
                }));
        let inherited_all_object_or_null = inherited.is_empty()
            || (speculate_inherited_values
                && inherited
                    .iter()
                    .all(|e| e.value.is_object() || e.value.is_null()));
        let all_own_non_owning =
            own_entries_non_owning && inherited.is_empty() && missing.is_empty();
        let all_own_object = own_entries_object && inherited.is_empty() && missing.is_empty();
        let all_own_object_or_null =
            own_entries_object_or_null && inherited.is_empty() && missing.is_empty();
        let all_load_non_owning = speculate_ic
            && !has_string_proto
            && (own.is_empty() || own_entries_non_owning)
            && inherited_all_non_owning
            && (!own.is_empty() || !inherited.is_empty() || !missing.is_empty());
        let all_load_object_or_null = speculate_ic
            && !has_string_proto
            && missing.is_empty()
            && (own.is_empty() || own_entries_object_or_null)
            && inherited_all_object_or_null
            && (!own.is_empty() || !inherited.is_empty());
        if own_entries_non_owning {
            for entry in &own {
                self.record_field_rep(
                    entry.shared_shape(),
                    entry.index,
                    crate::object::shape::shared_shape::SlotRep::NonOwning,
                );
            }
        } else if own_entries_object && (!transient || all_load_object_or_null) {
            for entry in &own {
                self.record_field_rep(
                    entry.shared_shape(),
                    entry.index,
                    crate::object::shape::shared_shape::SlotRep::Object,
                );
            }
        } else if own_entries_object_or_null
            && (all_load_object_or_null || (!transient && (self.no_gc || no_gc_object)))
        {
            for entry in &own {
                self.record_field_rep(
                    entry.shared_shape(),
                    entry.index,
                    crate::object::shape::shared_shape::SlotRep::ObjectOrNull,
                );
            }
        }
        let skip_retain_on_load = all_own_non_owning
            || ((all_own_object || all_own_object_or_null) && (self.no_gc || no_gc_object));
        let skip_retain_on_inline_own = own_entries_non_owning
            || ((own_entries_object || own_entries_object_or_null) && (self.no_gc || no_gc_object));
        if speculate_ic && own.is_empty() {
            self.builder.ins().jump(fallback, &[]);
        } else if let Some(object) = inline_object {
            if !transient && !own_slots_separate && !skip_retain_on_inline_own {
                let block = self.builder.create_block();
                self.builder.append_block_param(block, WORD);
                inline_retain = Some(block);
            }
            let mut own_slot_blocks: Vec<(u32, Block)> = Vec::with_capacity(own.len());
            for (idx, entry) in own.iter().enumerate() {
                let hit = if let Some(&(_, existing)) =
                    own_slot_blocks.iter().find(|&&(i, _)| i == entry.index)
                {
                    existing
                } else {
                    let blk = self.create_block();
                    own_slot_blocks.push((entry.index, blk));
                    blk
                };
                let other = self.create_block();
                if idx + 1 == own.len() {
                    self.builder.set_cold_block(other);
                }
                let matches =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::Equal, shape, entry.shape_inline() as i64);
                self.builder.ins().brif(matches, hit, &[], other, &[]);
                self.builder.switch_to_block(other);
            }
            if speculate_ic {
                self.builder.ins().jump(fallback, &[]);
            } else {
                let data = self.verified_data(receiver.bits, facts);
                let prepared = ReadReceiver::known(shape, data, shape);
                if let Some(try_inherited_cache) = try_inherited_cache {
                    let slot = prepared.slot(self.builder, try_inherited_cache, &cache);
                    let target = self.ensure_word_block(if own_slots_separate {
                        &mut own_slots
                    } else {
                        &mut slots
                    });
                    self.builder.ins().jump(target, &[slot.into()]);
                    self.builder.switch_to_block(try_inherited_cache);
                    let inherited_cache = ic.native_inherited_cache();
                    let slot =
                        prepared.inherited_cache_slot(self.builder, fallback, &inherited_cache);
                    self.event(6);
                    let slots_blk = self.ensure_word_block(&mut slots);
                    self.builder.ins().jump(slots_blk, &[slot.into()]);
                    self.dependencies.inherited_caches.push(inherited_cache);
                    self.dependencies.caches.push(cache);
                } else {
                    let slot = prepared.slot(self.builder, fallback, &cache);
                    let target = self.ensure_word_block(if own_slots_separate {
                        &mut own_slots
                    } else {
                        &mut slots
                    });
                    self.builder.ins().jump(target, &[slot.into()]);
                    self.dependencies.caches.push(cache);
                }
            }
            for (entry_index, hit) in own_slot_blocks {
                self.builder.switch_to_block(hit);
                let offset = (JsObject::JIT_PAYLOAD_OFFSET
                    + entry_index as usize * size_of::<JsValue>())
                    as i32;
                let bits = self
                    .builder
                    .ins()
                    .load(WORD, MemFlags::trusted(), object, offset);
                self.event(10);
                if let Some(retain_blk) = inline_retain {
                    self.builder.ins().jump(retain_blk, &[bits.into()]);
                } else {
                    self.builder.ins().jump(joined, &[bits.into()]);
                }
            }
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
                let expected_shape = if all_exact {
                    entry
                        .exact_shape()
                        .expect("all_exact implies non-mixed own shape")
                } else {
                    entry.shape()
                };
                let matches =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::Equal, cmp_shape, expected_shape as i64);
                self.builder.ins().brif(matches, hit, &[], other, &[]);
                self.builder.switch_to_block(hit);
                let slot = prepared.indexed_slot(self.builder, fallback, entry.index);
                self.event(10);
                let target = self.ensure_word_block(if own_slots_separate {
                    &mut own_slots
                } else {
                    &mut slots
                });
                self.builder.ins().jump(target, &[slot.into()]);
                self.builder.switch_to_block(other);
            }
            if speculate_ic {
                self.builder.ins().jump(fallback, &[]);
            } else if let Some(try_inherited_cache) = try_inherited_cache {
                let slot = prepared.slot(self.builder, try_inherited_cache, &cache);
                let target = self.ensure_word_block(if own_slots_separate {
                    &mut own_slots
                } else {
                    &mut slots
                });
                self.builder.ins().jump(target, &[slot.into()]);
                self.builder.switch_to_block(try_inherited_cache);
                let inherited_cache = ic.native_inherited_cache();
                let slot = prepared.inherited_cache_slot(self.builder, fallback, &inherited_cache);
                self.event(6);
                let slots_blk = self.ensure_word_block(&mut slots);
                self.builder.ins().jump(slots_blk, &[slot.into()]);
                self.dependencies.inherited_caches.push(inherited_cache);
                self.dependencies.caches.push(cache);
            } else {
                let slot = prepared.slot(self.builder, fallback, &cache);
                let target = self.ensure_word_block(if own_slots_separate {
                    &mut own_slots
                } else {
                    &mut slots
                });
                self.builder.ins().jump(target, &[slot.into()]);
                self.dependencies.caches.push(cache);
            }
        }
        if let Some((_, slot_ptr, try_unique)) = unique_cache {
            self.builder.switch_to_block(try_unique);
            let &[object, actual_shape] = self.builder.block_params(try_unique) else {
                unreachable!()
            };
            let slot = unique_own_slot(
                self.builder,
                fallback,
                object,
                actual_shape,
                slot_ptr,
                offset_of!(UniqueOwnSlot, shape),
                offset_of!(UniqueOwnSlot, version_ptr),
                offset_of!(UniqueOwnSlot, version),
                offset_of!(UniqueOwnSlot, index),
            );
            self.event(10);
            let slots_blk = self.ensure_word_block(&mut slots);
            self.builder.ins().jump(slots_blk, &[slot.into()]);
        }
        self.dependencies.own_snapshots.extend(own);
        self.dependencies.inherited_slots.extend(inherited);
        self.dependencies.missing_slots.extend(missing);
        if let Some(slots) = slots {
            self.builder.switch_to_block(slots);
            let slot = self.builder.block_params(slots)[0];
            if transient || skip_retain_on_load {
                let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                self.builder.ins().jump(joined, &[bits.into()]);
            } else if all_own_object {
                let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                self.borrow_object(bits, miss);
                self.event(5);
                self.builder.ins().jump(joined, &[bits.into()]);
            } else {
                self.retain_slot_no_gc(slot, no_gc_object, joined, miss);
            }
        }
        if let Some(own_slots) = own_slots {
            self.builder.switch_to_block(own_slots);
            let slot = self.builder.block_params(own_slots)[0];
            let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
            self.builder.ins().jump(joined, &[bits.into()]);
        }
        if let Some(retain_blk) = inline_retain {
            self.builder.switch_to_block(retain_blk);
            let bits = self.builder.block_params(retain_blk)[0];
            if own_entries_object {
                self.borrow_object(bits, miss);
                self.event(5);
                self.builder.ins().jump(joined, &[bits.into()]);
            } else {
                self.retain_loaded_bits_no_gc(bits, no_gc_object, joined, miss);
            }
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
                    self.signatures.fetch_captured_batch,
                    read_unique as *const () as usize,
                    &[
                        self.activation,
                        function,
                        index,
                        receiver.bits,
                        unique_cache_word,
                    ],
                )
            } else {
                self.helper(
                    self.signatures.read,
                    read as *const () as usize,
                    &[self.activation, function, index, receiver.bits],
                )
            };
            self.require_nonzero(owner, miss);
            let found = self.root_value(owner);
            self.builder.ins().jump(joined, &[found.bits.into()]);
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
        if speculate_ic && !has_string_proto && !known_object {
            self.value_knowledge.non_null.insert(receiver.bits);
        }
        (
            Pair::block_params(self.builder, joined),
            all_load_non_owning,
            all_load_object_or_null,
        )
    }

    pub(super) fn emit_virtual_construct_guard(&mut self, meta_idx: usize, miss: Block) {
        if self.try_epoch_vconstruct(meta_idx) {
            return;
        }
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
            self.mark_mask_valid(mask_var, bit_mask);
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
                    publish_to: None,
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
                    publish_to: None,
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
                    publish_to: None,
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
                let raw_shape = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    target_obj,
                    shape_offset + Shape::JIT_SHARED_POINTER_OFFSET as i32,
                );
                let actual_shape = self
                    .builder
                    .ins()
                    .band_imm(raw_shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64));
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
                    publish_to: None,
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
        let cached_bit = if method_index.is_some() || entry_owning {
            self.inherited_values
                .get(&inherited_value_key(&entry))
                .copied()
        } else {
            None
        };
        if (method_index.is_some() || entry_owning) && self.try_epoch_inherited(&entry) {
            self.event(6);
            if let (Some(method), Some(target_index)) = (method, method_index) {
                let selector = self.word(target_index + 1);
                self.builder.def_var(method.selector, selector);
                self.event(7);
            }
            if elide_callee {
                let zero = self.word(0);
                self.builder.ins().jump(joined, &[zero.into()]);
            } else {
                let expected = self.word(entry_bits as usize);
                self.builder.ins().jump(joined, &[expected.into()]);
            }
        } else if let (Some(mask_var), Some(bit_mask)) = (self.inherited_valid_mask, cached_bit) {
            if (self.known_valid_masks.inherited & bit_mask) != 0 {
                if let (Some(method), Some(target_index)) = (method, method_index) {
                    let selector = self.word(target_index + 1);
                    self.builder.def_var(method.selector, selector);
                    self.event(7);
                }
                if elide_callee {
                    let zero = self.word(0);
                    self.builder.ins().jump(joined, &[zero.into()]);
                } else {
                    let expected = self.word(entry_bits as usize);
                    self.builder.ins().jump(joined, &[expected.into()]);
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
                self.mark_mask_valid(mask_var, bit_mask);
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
                    self.builder.ins().jump(joined, &[zero.into()]);
                } else {
                    let expected = self.word(entry_bits as usize);
                    self.builder.ins().jump(joined, &[expected.into()]);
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
                    publish_to: None,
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
                    self.builder.ins().jump(joined, &[zero.into()]);
                } else {
                    self.builder.ins().jump(joined, &[bits.into()]);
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

    /// Retain a known object before publishing a new owning slot. The
    /// fallback must see unchanged counts and the original slot on overflow.
    fn retain_gc_box(&mut self, ptr: Value, overflow: Block) {
        let offset = JsObject::JIT_REF_COUNT_OFFSET as i32;
        let rc = self
            .builder
            .ins()
            .load(types::I32, MemFlags::trusted(), ptr, offset);
        let next = self.builder.ins().iadd_imm(rc, 1);
        let count = self
            .builder
            .ins()
            .band_imm(next, i64::from(JsObject::JIT_REF_COUNT_MASK));
        let wrapped = self.builder.ins().icmp_imm(IntCC::Equal, count, 0);
        self.check(wrapped, overflow);
        self.builder
            .ins()
            .store(MemFlags::trusted(), next, ptr, offset);
        let mask = i64::from(
            JsObject::JIT_REF_COUNT_MASK
                | JsObject::JIT_IN_UNCOUNTED_LIST_BIT
                | JsObject::JIT_IN_RC_CANDIDATES_BIT,
        );
        let masked = self.builder.ins().band_imm(rc, mask);
        let need_record = self.builder.ins().icmp_imm(
            IntCC::Equal,
            masked,
            i64::from(JsObject::JIT_IN_UNCOUNTED_LIST_BIT),
        );
        let record = self.builder.create_block();
        let retained = self.builder.create_block();
        self.builder.set_cold_block(record);
        self.builder
            .ins()
            .brif(need_record, record, &[], retained, &[]);
        self.builder.switch_to_block(record);
        self.invoke(
            self.signatures.write_barrier,
            boa_gc::record_rc_candidate_cold as *const () as usize,
            &[ptr],
        );
        self.builder.ins().jump(retained, &[]);
        self.builder.switch_to_block(retained);
    }

    fn release_gc_box(&mut self, ptr: Value) {
        let offset = JsObject::JIT_REF_COUNT_OFFSET as i32;
        let rc = self
            .builder
            .ins()
            .load(types::I32, MemFlags::trusted(), ptr, offset);
        let next = self.builder.ins().iadd_imm(rc, -1);
        self.builder
            .ins()
            .store(MemFlags::trusted(), next, ptr, offset);
    }

    pub(super) fn retain_object(&mut self, bits: Value, overflow: Block) {
        let ptr = self
            .builder
            .ins()
            .band_imm(bits, JsValue::JIT_POINTER_MASK as i64);
        self.retain_gc_box(ptr, overflow);
    }

    fn release_object(&mut self, bits: Value) {
        let ptr = self
            .builder
            .ins()
            .band_imm(bits, JsValue::JIT_POINTER_MASK as i64);
        self.release_gc_box(ptr);
    }

    /// Emits the 1-bit generational write barrier on `owner` (`GcBox` pointer) after storing an
    /// uncounted `JsObject` (or any `< JIT_STRING_TAG` value when `src_bits` is `Some`) into
    /// `owner`'s `ObjectStorage`. Jumps to `done`.
    pub(super) fn emit_object_write_barrier(
        &mut self,
        owner: Value,
        src_bits: Option<Value>,
        done: Block,
    ) {
        let rc = self.builder.ins().load(
            types::I32,
            MemFlags::trusted(),
            owner,
            JsObject::JIT_REF_COUNT_OFFSET as i32,
        );
        let needs = self
            .builder
            .ins()
            .band_imm(rc, i64::from(JsObject::JIT_NEEDS_BARRIER_BIT));
        let cold = self.builder.create_block();
        self.builder.set_cold_block(cold);
        self.builder.ins().brif(needs, cold, &[], done, &[]);
        self.builder.switch_to_block(cold);
        if let Some(bits) = src_bits {
            // Caller verified `bits < JIT_STRING_TAG`, so `bits >= JIT_FIRST_POINTER_TAG` holds
            // iff `bits` is a `JsObject`.
            let is_obj = is_owning(self.builder, bits);
            let record = self.builder.create_block();
            self.builder.set_cold_block(record);
            self.builder.ins().brif(is_obj, record, &[], done, &[]);
            self.builder.switch_to_block(record);
        }
        self.invoke(
            self.signatures.write_barrier,
            boa_gc::record_remembered_cold as *const () as usize,
            &[owner],
        );
        self.builder.ins().jump(done, &[]);
    }

    /// Initializes a brand-new (uninitialized) heap-owned `ObjectStorage` property slot during an
    /// inline shape transition. `JsObject` edges are uncounted and guarded by the generational
    /// write barrier; only `JsString`/`JsSymbol`/`JsBigInt` fall back to `write_new_object_slot`.
    #[allow(clippy::too_many_arguments)]
    fn emit_write_new_object_slot_at(
        &mut self,
        owner: Value,
        base: Value,
        offset: i32,
        src: Pair,
        src_kind: WriteSrcKind,
        done: Block,
    ) {
        if matches!(src_kind, WriteSrcKind::NonOwning | WriteSrcKind::Nullish) {
            self.builder
                .ins()
                .store(MemFlags::trusted(), src.bits, base, offset);
            self.builder.ins().jump(done, &[]);
            return;
        }
        if src_kind == WriteSrcKind::Object {
            self.builder
                .ins()
                .store(MemFlags::trusted(), src.bits, base, offset);
            self.emit_object_write_barrier(owner, None, done);
            return;
        }
        if src_kind == WriteSrcKind::ObjectOrNull {
            self.builder
                .ins()
                .store(MemFlags::trusted(), src.bits, base, offset);
            self.emit_object_write_barrier(owner, Some(src.bits), done);
            return;
        }
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let fast_block = self.create_block();
        let fast = self.primitive_or_object(src.bits);
        self.builder
            .ins()
            .brif(fast, fast_block, &[], fallback, &[]);
        self.builder.switch_to_block(fast_block);
        self.builder
            .ins()
            .store(MemFlags::trusted(), src.bits, base, offset);
        self.emit_object_write_barrier(owner, Some(src.bits), done);

        self.builder.switch_to_block(fallback);
        let slot = if offset == 0 {
            base
        } else {
            self.builder.ins().iadd_imm(base, i64::from(offset))
        };
        self.invoke(
            self.signatures.write_object_slot,
            write_new_object_slot as *const () as usize,
            &[owner, slot, src.bits],
        );
        self.builder.ins().jump(done, &[]);
    }

    /// Overwrites an initialized heap-owned `ObjectStorage` slot inside `owner` (`GcBox` pointer).
    /// `JsObject` values require zero refcount traffic (only the 1-bit generational write barrier
    /// on `owner`); only `JsString`/`JsSymbol`/`JsBigInt` in either `old` or `src` call
    /// `write_object_slot`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_write_object_slot_at(
        &mut self,
        owner: Value,
        base: Value,
        offset: i32,
        src: Pair,
        src_kind: WriteSrcKind,
        prev_kind: PrevSlotKind,
        done: Block,
    ) {
        if matches!(
            prev_kind,
            PrevSlotKind::NonOwning | PrevSlotKind::Object | PrevSlotKind::ObjectOrNull
        ) {
            if matches!(src_kind, WriteSrcKind::NonOwning | WriteSrcKind::Nullish) {
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, base, offset);
                self.builder.ins().jump(done, &[]);
                return;
            }
            if src_kind == WriteSrcKind::Object {
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, base, offset);
                self.emit_object_write_barrier(owner, None, done);
                return;
            }
            if src_kind == WriteSrcKind::ObjectOrNull {
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, base, offset);
                self.emit_object_write_barrier(owner, Some(src.bits), done);
                return;
            }
            let fallback = self.builder.create_block();
            self.builder.set_cold_block(fallback);
            let fast_block = self.create_block();
            let fast = self.primitive_or_object(src.bits);
            self.builder
                .ins()
                .brif(fast, fast_block, &[], fallback, &[]);
            self.builder.switch_to_block(fast_block);
            self.builder
                .ins()
                .store(MemFlags::trusted(), src.bits, base, offset);
            self.emit_object_write_barrier(owner, Some(src.bits), done);

            self.builder.switch_to_block(fallback);
            let slot = if offset == 0 {
                base
            } else {
                self.builder.ins().iadd_imm(base, i64::from(offset))
            };
            self.invoke(
                self.signatures.write_object_slot,
                write_object_slot as *const () as usize,
                &[owner, slot, src.bits],
            );
            self.builder.ins().jump(done, &[]);
            return;
        }

        // `prev_kind == PrevSlotKind::Any`: load `old` so we catch any non-GC-owned
        // (`JsString`/`JsSymbol`/`JsBigInt`) value being overwritten or written.
        let old = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), base, offset);
        let largest = if src_kind == WriteSrcKind::Any {
            self.builder.ins().smax(src.bits, old)
        } else {
            old
        };
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let fast_block = self.create_block();
        let fast = self.primitive_or_object(largest);
        self.builder
            .ins()
            .brif(fast, fast_block, &[], fallback, &[]);
        self.builder.switch_to_block(fast_block);
        self.builder
            .ins()
            .store(MemFlags::trusted(), src.bits, base, offset);
        match src_kind {
            WriteSrcKind::NonOwning | WriteSrcKind::Nullish => {
                self.builder.ins().jump(done, &[]);
            }
            WriteSrcKind::Object => {
                self.emit_object_write_barrier(owner, None, done);
            }
            WriteSrcKind::ObjectOrNull | WriteSrcKind::Any => {
                self.emit_object_write_barrier(owner, Some(src.bits), done);
            }
        }

        self.builder.switch_to_block(fallback);
        let slot = if offset == 0 {
            base
        } else {
            self.builder.ins().iadd_imm(base, i64::from(offset))
        };
        self.invoke(
            self.signatures.write_object_slot,
            write_object_slot as *const () as usize,
            &[owner, slot, src.bits],
        );
        self.builder.ins().jump(done, &[]);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_write_slot(
        &mut self,
        slot: Value,
        src: Pair,
        src_kind: WriteSrcKind,
        prev_non_owning: bool,
        cold_rc: bool,
        done: Block,
    ) {
        let prev_kind = if prev_non_owning {
            PrevSlotKind::NonOwning
        } else {
            PrevSlotKind::Any
        };
        self.emit_write_slot_at(slot, 0, src, src_kind, prev_kind, cold_rc, done);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_write_slot_at(
        &mut self,
        base: Value,
        offset: i32,
        src: Pair,
        src_kind: WriteSrcKind,
        prev_kind: PrevSlotKind,
        cold_rc: bool,
        done: Block,
    ) {
        let cold_rc = cold_rc || src_kind == WriteSrcKind::NonOwning;
        let previous = (prev_kind != PrevSlotKind::NonOwning).then(|| {
            self.builder
                .ins()
                .load(WORD, MemFlags::trusted(), base, offset)
        });
        if let Some(old) = previous
            && src_kind != WriteSrcKind::NonOwning
        {
            // Avoid ownership traffic on self-assignment and repeated clears.
            // A primitive overwrite already needs just the old ownership test.
            let unchanged = self.builder.ins().icmp(IntCC::Equal, src.bits, old);
            self.check(unchanged, done);
        }

        if prev_kind == PrevSlotKind::Object && src_kind == WriteSrcKind::Object {
            let old = previous.expect("PrevSlotKind::Object loads old value");
            let fallback = self.builder.create_block();
            self.builder.set_cold_block(fallback);
            let prev_cold = self.cold;
            if cold_rc {
                self.cold = true;
            }
            self.retain_object(src.bits, fallback);
            self.cold = prev_cold;
            self.builder
                .ins()
                .store(MemFlags::trusted(), src.bits, base, offset);
            self.release_object(old);
            self.builder.ins().jump(done, &[]);

            self.builder.switch_to_block(fallback);
            let slot = if offset == 0 {
                base
            } else {
                self.builder.ins().iadd_imm(base, i64::from(offset))
            };
            self.invoke(
                self.signatures.write_slot,
                write_slot as *const () as usize,
                &[slot, src.bits],
            );
            self.builder.ins().jump(done, &[]);
            return;
        }

        // Signed ordering places primitives below objects and other owning
        // values above them. Inspect only the words whose types are unknown.
        let largest = match (src_kind, previous) {
            (WriteSrcKind::Any | WriteSrcKind::ObjectOrNull, Some(old)) => {
                Some(self.builder.ins().smax(src.bits, old))
            }
            (WriteSrcKind::Any | WriteSrcKind::ObjectOrNull, None) => Some(src.bits),
            (WriteSrcKind::NonOwning | WriteSrcKind::Nullish, None) => {
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, base, offset);
                self.builder.ins().jump(done, &[]);
                return;
            }
            (_, old) => old,
        };
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        if let Some(word) = largest {
            if src_kind != WriteSrcKind::Object {
                let owns = is_owning(self.builder, word);
                let owned = self.create_block();
                if cold_rc {
                    self.builder.set_cold_block(owned);
                }
                let primitive = self.create_block();
                self.builder.ins().brif(owns, owned, &[], primitive, &[]);
                self.builder.switch_to_block(primitive);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, base, offset);
                self.builder.ins().jump(done, &[]);
                self.builder.switch_to_block(owned);
            }
            let fast = self.primitive_or_object(word);
            let objects = self.create_block();
            if cold_rc {
                self.builder.set_cold_block(objects);
            }
            self.builder.ins().brif(fast, objects, &[], fallback, &[]);
            self.builder.switch_to_block(objects);
        }

        // At least one word is an object, and neither needs the general
        // clone/drop path. With a primitive source the old word must be an
        // object, so go directly to its release without testing it again.
        let may_retain = matches!(
            src_kind,
            WriteSrcKind::Any | WriteSrcKind::Object | WriteSrcKind::ObjectOrNull
        );
        let release = previous.filter(|_| may_retain).map(|_| {
            let block = self.create_block();
            if cold_rc {
                self.builder.set_cold_block(block);
            }
            block
        });
        if matches!(src_kind, WriteSrcKind::Any | WriteSrcKind::ObjectOrNull)
            && let Some(release) = release
        {
            let owns = is_owning(self.builder, src.bits);
            let retain = self.create_block();
            let overwrite = self.create_block();
            if cold_rc {
                self.builder.set_cold_block(retain);
                self.builder.set_cold_block(overwrite);
            }
            self.builder.ins().brif(owns, retain, &[], overwrite, &[]);
            self.builder.switch_to_block(overwrite);
            self.builder
                .ins()
                .store(MemFlags::trusted(), src.bits, base, offset);
            self.builder.ins().jump(release, &[]);
            self.builder.switch_to_block(retain);
        }
        if may_retain {
            let prev_cold = self.cold;
            if cold_rc {
                self.cold = true;
            }
            self.retain_object(src.bits, fallback);
            self.cold = prev_cold;
        }
        self.builder
            .ins()
            .store(MemFlags::trusted(), src.bits, base, offset);
        if let Some(old) = previous {
            if let Some(release) = release {
                let owns = is_owning(self.builder, old);
                self.builder.ins().brif(owns, release, &[], done, &[]);
                self.builder.switch_to_block(release);
            }
            self.release_object(old);
        }
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(fallback);
        let slot = if offset == 0 {
            base
        } else {
            self.builder.ins().iadd_imm(base, i64::from(offset))
        };
        self.invoke(
            self.signatures.write_slot,
            write_slot as *const () as usize,
            &[slot, src.bits],
        );
        self.builder.ins().jump(done, &[]);
    }

    fn emit_slot_rep_guard(
        &mut self,
        src_bits: Value,
        src_ty: KnownType,
        rep: crate::object::shape::shared_shape::SlotRep,
        fail: Block,
    ) {
        use crate::object::shape::shared_shape::SlotRep;
        match rep {
            SlotRep::Any => {}
            SlotRep::Int32 => {
                if src_ty.is_int32() {
                    return;
                }
                let tag = self.tag(src_bits);
                let not_i32 = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    tag,
                    jit_tag(JsValue::JIT_INT32_TAG),
                );
                self.check(not_i32, fail);
            }
            SlotRep::Number => {
                if src_ty.is_number() {
                    return;
                }
                let signed_tag = self.builder.ins().sshr_imm(src_bits, i64::from(TAG_SHIFT));
                let not_num = self.builder.ins().icmp_imm(
                    IntCC::SignedGreaterThanOrEqual,
                    signed_tag,
                    jit_tag(JsValue::JIT_BOOLEAN_TAG),
                );
                self.check(not_num, fail);
            }
            SlotRep::Bool => {
                if src_ty.is_bool() {
                    return;
                }
                let tag = self.tag(src_bits);
                let not_bool = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    tag,
                    jit_tag(JsValue::JIT_BOOLEAN_TAG),
                );
                self.check(not_bool, fail);
            }
            SlotRep::NonOwning => {
                if src_ty.is_non_owning() {
                    return;
                }
                let signed_tag = self.builder.ins().sshr_imm(src_bits, i64::from(TAG_SHIFT));
                let is_owning = self.builder.ins().icmp_imm(
                    IntCC::SignedGreaterThanOrEqual,
                    signed_tag,
                    jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                );
                self.check(is_owning, fail);
            }
            SlotRep::Object => {
                if src_ty.is_object() {
                    return;
                }
                let tag = self.tag(src_bits);
                let not_obj = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    tag,
                    jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                );
                self.check(not_obj, fail);
            }
            SlotRep::ObjectOrNull => {
                if src_ty.is_object_or_null() {
                    return;
                }
                // `VALUE_NULL == MASK_OBJECT - 1` and object pointers are >= 4-byte aligned,
                // so `((bits + 1) >> 48) == (MASK_OBJECT >> 48)` holds iff `bits` is `null`
                // or a `JsObject` — 3 instructions with zero 64-bit immediates.
                let shifted = self.builder.ins().iadd_imm(src_bits, 1);
                let tag = self.tag(shifted);
                let bad = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    tag,
                    jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                );
                self.check(bad, fail);
            }
        }
    }

    fn emit_slot_rep_and_shape_guard(
        &mut self,
        src_bits: Value,
        src_ty: KnownType,
        rep: crate::object::shape::shared_shape::SlotRep,
        raw_slot_shape: usize,
        fail: Block,
    ) {
        use crate::object::shape::shared_shape::SlotRep;
        const SHAPE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
        if !matches!(rep, SlotRep::Object | SlotRep::ObjectOrNull) || raw_slot_shape == usize::MAX {
            self.emit_slot_rep_guard(src_bits, src_ty, rep, fail);
            return;
        }
        let allow_null = rep == SlotRep::ObjectOrNull;
        if allow_null && src_ty.is_null_const() {
            return;
        }
        let exact_inline = (raw_slot_shape & Shape::JIT_INLINE_STORAGE_BIT) != 0;
        let shape_matches_static = |t: usize| {
            t == raw_slot_shape
                || (!exact_inline && (t & !Shape::JIT_INLINE_STORAGE_BIT) == raw_slot_shape)
        };
        if raw_slot_shape != 0
            && (src_ty.as_object_shape().is_some_and(shape_matches_static)
                || (allow_null
                    && src_ty
                        .as_object_shape_or_null()
                        .is_some_and(shape_matches_static)))
        {
            return;
        }
        if raw_slot_shape == 0 {
            if allow_null {
                let not_null = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    src_bits,
                    JsValue::JIT_NULL_BITS.cast_signed(),
                );
                self.check(not_null, fail);
            } else {
                let dead = self.create_block();
                self.builder.ins().jump(fail, &[]);
                self.builder.switch_to_block(dead);
            }
            return;
        }
        let src_known_object = self.is_known_object(src_ty, src_bits);
        let ok_blk = (allow_null && !src_known_object).then(|| {
            let is_null = self.builder.ins().icmp_imm(
                IntCC::Equal,
                src_bits,
                JsValue::JIT_NULL_BITS.cast_signed(),
            );
            let ok = self.create_block();
            let check_obj = self.create_block();
            self.builder.ins().brif(is_null, ok, &[], check_obj, &[]);
            self.builder.switch_to_block(check_obj);
            ok
        });
        let obj = if src_known_object || (allow_null && src_ty.is_object_or_null()) {
            self.verified_object_ptr(src_bits, true)
        } else {
            let obj = self
                .builder
                .ins()
                .iadd_imm(src_bits, -(JsValue::JIT_FIRST_POINTER_TAG as i64));
            let not_obj = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThan,
                obj,
                JsValue::JIT_POINTER_MASK as i64,
            );
            self.check(not_obj, fail);
            obj
        };
        let actual = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), obj, SHAPE_OFFSET);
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
            .icmp_imm(IntCC::NotEqual, cmp_actual, raw_slot_shape as i64);
        self.check(bad, fail);
        if let Some(ok) = ok_blk {
            self.builder.ins().jump(ok, &[]);
            self.builder.switch_to_block(ok);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn store(
        &mut self,
        function: &Gc<Function>,
        pc: u32,
        index: usize,
        target: Pair,
        target_ty: KnownType,
        src: Pair,
        src_ty: KnownType,
        src_kind: WriteSrcKind,
        prev_non_owning: bool,
        facts: Option<ReceiverFacts>,
        miss: Block,
    ) -> bool {
        let known_object = self.is_known_object(target_ty, target.bits);
        let known_shape_info = match target_ty {
            KnownType::ObjectShape(raw) => Some((raw, false)),
            KnownType::ObjectShapeOrNull(raw) => Some((raw, true)),
            _ => None,
        };
        let ic = &function.code().ic[index];
        let mut own: Vec<_> = ic
            .native_own_snapshots()
            .into_iter()
            .filter(|entry| entry.writable)
            .collect();
        if let Some((known_raw, needs_null_check)) = known_shape_info
            && let known_clean = known_raw & !Shape::JIT_INLINE_STORAGE_BIT
        {
            let resolved_own = if let Some(entry) = own
                .iter()
                .find(|e| e.shape() == known_clean && e.is_ordinary_vtable())
            {
                Some((
                    entry.shared_shape().clone(),
                    entry.index,
                    entry.is_inline_storage(),
                    false,
                ))
            } else if let Some(recv_shape) =
                lookup_known_shape(&self.dependencies.field_reps.deps, known_clean).cloned()
                && recv_shape.is_stable()
                && recv_shape.is_ordinary_vtable()
                && let Some(slot) = recv_shape.lookup(&PropertyKey::from(ic.name.clone()))
                && slot
                    .attributes
                    .contains(crate::object::shape::slot::SlotAttributes::WRITABLE)
                && !slot.attributes.is_accessor_descriptor()
            {
                self.record_shape_stability(&recv_shape);
                Some((recv_shape, slot.index, false, true))
            } else {
                None
            };
            if let Some((entry_shape, entry_index, entry_inline_storage, entry_from_cold)) =
                resolved_own
            {
                if needs_null_check && !self.value_knowledge.non_null.contains(&target.bits) {
                    let is_null = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        target.bits,
                        JsValue::JIT_NULL_BITS.cast_signed(),
                    );
                    self.check(is_null, miss);
                    self.value_knowledge.non_null.insert(target.bits);
                }
                let known_inline = (known_raw & Shape::JIT_INLINE_STORAGE_BIT) != 0;
                let object = self.verified_object_ptr(target.bits, true);
                let entry_rep = entry_shape.slot_rep(entry_index);
                if entry_rep != crate::object::shape::shared_shape::SlotRep::Any {
                    self.record_field_rep(&entry_shape, entry_index, entry_rep);
                    self.emit_slot_rep_and_shape_guard(
                        src.bits,
                        src_ty,
                        entry_rep,
                        entry_shape.raw_slot_shape(entry_index),
                        miss,
                    );
                }
                self.clobber_shared_global_values_for(known_clean, entry_index);
                if ic.name == PROTOTYPE || self.const_shared_shapes.contains(&known_clean) {
                    self.bump_const_gen();
                } else {
                    self.spec_written_shapes.push(known_clean);
                }
                let prev_kind = if prev_non_owning || entry_rep.is_non_owning() {
                    PrevSlotKind::NonOwning
                } else if entry_rep == crate::object::shape::shared_shape::SlotRep::Object {
                    PrevSlotKind::Object
                } else if entry_rep == crate::object::shape::shared_shape::SlotRep::ObjectOrNull {
                    PrevSlotKind::ObjectOrNull
                } else {
                    PrevSlotKind::Any
                };
                let eff_src_kind = if entry_rep.is_non_owning() {
                    WriteSrcKind::NonOwning
                } else if entry_rep == crate::object::shape::shared_shape::SlotRep::Object {
                    WriteSrcKind::Object
                } else if entry_rep == crate::object::shape::shared_shape::SlotRep::ObjectOrNull
                    && src_kind == WriteSrcKind::Any
                {
                    WriteSrcKind::ObjectOrNull
                } else {
                    src_kind
                };
                let (slot_base, offset) = if known_inline {
                    (
                        object,
                        (JsObject::JIT_PAYLOAD_OFFSET + entry_index as usize * size_of::<JsValue>())
                            as i32,
                    )
                } else if entry_inline_storage {
                    const SHAPE_OFFSET: i32 =
                        (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
                    if let Some(f) = facts {
                        let known = self.builder.use_var(f.shape);
                        let check_blk = self.create_block();
                        let ready_blk = self.create_block();
                        self.builder
                            .ins()
                            .brif(known, ready_blk, &[], check_blk, &[]);
                        self.builder.switch_to_block(check_blk);
                        let shape_byte = self.builder.ins().load(
                            types::I8,
                            MemFlags::trusted(),
                            object,
                            SHAPE_OFFSET,
                        );
                        let is_inline = self
                            .builder
                            .ins()
                            .band_imm(shape_byte, Shape::JIT_INLINE_STORAGE_BIT as i64);
                        let not_inline = self.builder.ins().icmp_imm(IntCC::Equal, is_inline, 0);
                        self.check(not_inline, miss);
                        let shape_const = self.word(known_clean | Shape::JIT_INLINE_STORAGE_BIT);
                        self.nonzero.push(shape_const);
                        self.builder.def_var(f.shape, shape_const);
                        if let Some(ws) = f.write_shape {
                            self.builder.def_var(ws, shape_const);
                        }
                        self.builder.ins().jump(ready_blk, &[]);
                        self.builder.switch_to_block(ready_blk);
                    } else {
                        let shape_byte = self.builder.ins().load(
                            types::I8,
                            MemFlags::trusted(),
                            object,
                            SHAPE_OFFSET,
                        );
                        let is_inline = self
                            .builder
                            .ins()
                            .band_imm(shape_byte, Shape::JIT_INLINE_STORAGE_BIT as i64);
                        let not_inline = self.builder.ins().icmp_imm(IntCC::Equal, is_inline, 0);
                        self.check(not_inline, miss);
                    }
                    (
                        object,
                        (JsObject::JIT_PAYLOAD_OFFSET + entry_index as usize * size_of::<JsValue>())
                            as i32,
                    )
                } else if entry_from_cold {
                    const SHAPE_OFFSET: i32 =
                        (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
                    const STORAGE_DATA_OFFSET: i32 = (JsObject::JIT_PROPERTIES_OFFSET
                        + offset_of!(PropertyMap, storage)
                        + ObjectStorage::DATA_OFFSET)
                        as i32;
                    let shape_byte = self.builder.ins().load(
                        types::I8,
                        MemFlags::trusted(),
                        object,
                        SHAPE_OFFSET,
                    );
                    let is_inline = self
                        .builder
                        .ins()
                        .band_imm(shape_byte, Shape::JIT_INLINE_STORAGE_BIT as i64);
                    let inline_blk = self.create_block();
                    let ool_blk = self.builder.create_block();
                    self.builder.set_cold_block(ool_blk);
                    let addr_blk = self.create_block();
                    self.builder.append_block_param(addr_blk, WORD);
                    self.builder
                        .ins()
                        .brif(is_inline, inline_blk, &[], ool_blk, &[]);
                    self.builder.switch_to_block(inline_blk);
                    let in_ptr = self.builder.ins().iadd_imm(
                        object,
                        (JsObject::JIT_PAYLOAD_OFFSET + entry_index as usize * size_of::<JsValue>())
                            as i64,
                    );
                    self.builder.ins().jump(addr_blk, &[in_ptr.into()]);
                    self.builder.switch_to_block(ool_blk);
                    let data = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        object,
                        STORAGE_DATA_OFFSET,
                    );
                    let ool_ptr = self
                        .builder
                        .ins()
                        .iadd_imm(data, (entry_index as usize * size_of::<JsValue>()) as i64);
                    self.builder.ins().jump(addr_blk, &[ool_ptr.into()]);
                    self.builder.switch_to_block(addr_blk);
                    (self.builder.block_params(addr_blk)[0], 0)
                } else {
                    const STORAGE_DATA_OFFSET: i32 = (JsObject::JIT_PROPERTIES_OFFSET
                        + offset_of!(PropertyMap, storage)
                        + ObjectStorage::DATA_OFFSET)
                        as i32;
                    let data = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        object,
                        STORAGE_DATA_OFFSET,
                    );
                    (data, (entry_index as usize * size_of::<JsValue>()) as i32)
                };
                let done = self.builder.create_block();
                self.event(9);
                self.emit_write_object_slot_at(
                    object,
                    slot_base,
                    offset,
                    src,
                    eff_src_kind,
                    prev_kind,
                    done,
                );
                self.builder.switch_to_block(done);
                if known_inline && let Some(facts) = facts {
                    let shape_const = self.word(known_raw);
                    self.nonzero.push(shape_const);
                    self.builder.def_var(facts.shape, shape_const);
                    if let Some(ws) = facts.write_shape {
                        self.builder.def_var(ws, shape_const);
                    }
                }
                return true;
            }
        }
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let done = self.builder.create_block();
        let cache = ic.native_own_slot();
        // Probe the shared direct map instead of walking a short PIC first.
        if cache.is_megamorphic() {
            own.clear();
        }
        let transitions: Vec<_> = if ic.megamorphic.get() {
            Vec::new()
        } else {
            ic.native_write_transitions().into_iter().collect()
        };
        let speculate_ic = self.allow_speculate_ic
            && is_speculative_store_ic(&self.ic_fallback_sites, function, pc, index);
        let has_transitions = !transitions.is_empty();
        let all_inline = (!own.is_empty() || has_transitions)
            && own.iter().all(NativeOwnSnapshot::is_inline_storage)
            && transitions
                .iter()
                .all(NativeWriteTransition::is_inline_storage);
        let all_exact = (!own.is_empty() || has_transitions)
            && own.iter().all(NativeOwnSnapshot::is_exact_shape)
            && transitions
                .iter()
                .all(NativeWriteTransition::is_exact_shape);
        let mono_shape = if speculate_ic && own.len() == 1 && !has_transitions {
            own[0].exact_shape()
        } else {
            None
        };
        let all_own_non_owning =
            speculate_ic && !own.is_empty() && own.iter().all(|e| e.slot_rep().is_non_owning());
        let all_own_object = speculate_ic
            && !own.is_empty()
            && own
                .iter()
                .all(|e| e.slot_rep() == crate::object::shape::shared_shape::SlotRep::Object);
        let all_own_object_or_null = speculate_ic
            && !own.is_empty()
            && own.iter().all(|e| {
                matches!(
                    e.slot_rep(),
                    crate::object::shape::shared_shape::SlotRep::Object
                        | crate::object::shape::shared_shape::SlotRep::ObjectOrNull
                )
            });
        let own_prev_kind = if prev_non_owning || all_own_non_owning {
            PrevSlotKind::NonOwning
        } else if all_own_object {
            PrevSlotKind::Object
        } else if all_own_object_or_null {
            PrevSlotKind::ObjectOrNull
        } else {
            PrevSlotKind::Any
        };
        let own_src_kind = if all_own_non_owning {
            WriteSrcKind::NonOwning
        } else if all_own_object {
            WriteSrcKind::Object
        } else if all_own_object_or_null && src_kind == WriteSrcKind::Any {
            WriteSrcKind::ObjectOrNull
        } else {
            src_kind
        };
        let needs_own_slots = !own.is_empty() || !speculate_ic;
        let uniform_own_offset = (speculate_ic
            && !own.is_empty()
            && own.iter().all(|entry| entry.index == own[0].index))
        .then(|| {
            let base = if all_inline {
                JsObject::JIT_PAYLOAD_OFFSET
            } else {
                0
            };
            (base + own[0].index as usize * size_of::<JsValue>()) as i32
        });
        let slots = needs_own_slots.then(|| {
            let block = self.builder.create_block();
            if uniform_own_offset.is_none() {
                self.builder.append_block_param(block, WORD);
            }
            block
        });
        let proven_ordinary_by_shape = speculate_ic
            && (!own.is_empty() || has_transitions)
            && own.iter().all(NativeOwnSnapshot::is_ordinary_vtable)
            && transitions
                .iter()
                .all(NativeWriteTransition::is_ordinary_vtable);
        let (shape, inline_object, prepared_opt) = if all_inline {
            let (shape, object) = self.write_receiver_inline_object(
                fallback,
                target.bits,
                facts,
                proven_ordinary_by_shape,
                known_object,
                false,
            );
            (shape, Some(object), None)
        } else {
            let prepared = self.write_receiver(
                fallback,
                target.bits,
                facts,
                proven_ordinary_by_shape,
                known_object,
                false,
            );
            (prepared.shape, None, Some(prepared))
        };
        let owner_object =
            inline_object.unwrap_or_else(|| self.verified_object_ptr(target.bits, known_object));
        let cmp_shape = if all_exact || (own.is_empty() && !has_transitions) {
            shape
        } else {
            self.builder
                .ins()
                .band_imm(shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64))
        };
        for (idx, entry) in own.iter().enumerate() {
            let hit = self.builder.create_block();
            let other = self.builder.create_block();
            if idx + 1 == own.len() {
                self.builder.set_cold_block(other);
            }
            let expected_shape = if all_exact {
                entry
                    .exact_shape()
                    .expect("all_exact implies non-mixed own shape")
            } else {
                entry.shape()
            };
            let matches =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, cmp_shape, expected_shape as i64);
            self.builder.ins().brif(matches, hit, &[], other, &[]);
            self.builder.switch_to_block(hit);
            let entry_rep = entry.slot_rep();
            if entry_rep != crate::object::shape::shared_shape::SlotRep::Any {
                if speculate_ic {
                    self.record_field_rep(entry.shared_shape(), entry.index, entry_rep);
                }
                let guard_fail = if speculate_ic { miss } else { fallback };
                self.emit_slot_rep_and_shape_guard(
                    src.bits,
                    src_ty,
                    entry_rep,
                    entry.raw_slot_shape(),
                    guard_fail,
                );
            }
            self.clobber_shared_global_values_for(entry.shape(), entry.index);
            if ic.name == PROTOTYPE || self.const_shared_shapes.contains(&entry.shape()) {
                self.bump_const_gen();
            } else {
                self.spec_written_shapes.push(entry.shape());
            }
            let slots_block = slots.expect("own snapshots require slots block");
            if uniform_own_offset.is_some() {
                self.builder.ins().jump(slots_block, &[]);
            } else {
                let slot = if let Some(object) = inline_object {
                    self.builder.ins().iadd_imm(
                        object,
                        (JsObject::JIT_PAYLOAD_OFFSET + entry.index as usize * size_of::<JsValue>())
                            as i64,
                    )
                } else {
                    prepared_opt
                        .expect("non-inline write prepares receiver")
                        .indexed_slot(self.builder, entry.index)
                };
                self.builder.ins().jump(slots_block, &[slot.into()]);
            }
            self.builder.switch_to_block(other);
        }
        if !transitions.is_empty() {
            const SHAPE_OFFSET: i32 =
                (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
            const LENGTH_OFFSET: i32 = (JsObject::JIT_PROPERTIES_OFFSET
                + offset_of!(PropertyMap, storage)
                + ObjectStorage::LENGTH_OFFSET) as i32;
            const CAPACITY_OFFSET: i32 = (JsObject::JIT_PROPERTIES_OFFSET
                + offset_of!(PropertyMap, storage)
                + ObjectStorage::CAPACITY_OFFSET) as i32;

            for (idx, tr) in transitions.iter().enumerate() {
                let tr_hit = self.create_block();
                let tr_other = self.create_block();
                if idx + 1 == transitions.len() {
                    self.builder.set_cold_block(tr_other);
                }
                let expected_before = if all_exact {
                    tr.exact_before_shape()
                        .expect("all_exact implies non-mixed transition")
                } else {
                    tr.before_shape()
                };
                let matches =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::Equal, cmp_shape, expected_before as i64);
                self.builder.ins().brif(matches, tr_hit, &[], tr_other, &[]);
                self.builder.switch_to_block(tr_hit);

                let object = owner_object;

                if let Some(chain_ptr) = tr.chain_valid_ptr() {
                    let cell_addr = self.word(chain_ptr as usize);
                    let valid =
                        self.builder
                            .ins()
                            .load(types::I8, MemFlags::trusted(), cell_addr, 0);
                    let invalid = self.builder.ins().icmp_imm(IntCC::Equal, valid, 0);
                    self.check(invalid, fallback);
                }
                let cur_len =
                    self.builder
                        .ins()
                        .load(types::I32, MemFlags::trusted(), object, LENGTH_OFFSET);
                let wrong_len =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, cur_len, i64::from(tr.index));
                self.check(wrong_len, fallback);

                let raw_cap = self.builder.ins().load(
                    types::I32,
                    MemFlags::trusted(),
                    object,
                    CAPACITY_OFFSET,
                );
                let non_ext = self
                    .builder
                    .ins()
                    .band_imm(raw_cap, i64::from(ObjectStorage::JIT_NON_EXTENSIBLE_TAG));
                self.check(non_ext, fallback);
                let cap = self
                    .builder
                    .ins()
                    .band_imm(raw_cap, i64::from(ObjectStorage::JIT_CAPACITY_MASK));
                let full = self.builder.ins().icmp_imm(
                    IntCC::UnsignedLessThanOrEqual,
                    cap,
                    i64::from(tr.index),
                );
                self.check(full, fallback);

                let after_rep = tr.after_slot_rep();
                if after_rep != crate::object::shape::shared_shape::SlotRep::Any {
                    if speculate_ic {
                        self.record_field_rep(tr.after_shared_shape(), tr.index, after_rep);
                    }
                    let guard_fail = if speculate_ic { miss } else { fallback };
                    self.emit_slot_rep_and_shape_guard(
                        src.bits,
                        src_ty,
                        after_rep,
                        tr.after_raw_slot_shape(),
                        guard_fail,
                    );
                }

                // `PropertyMap` stores `SharedShape` as an uncounted GC-graph edge (kept alive
                // by `self.dependencies.write_transitions` and full Phase 2 mark), so transitions
                // between shared shapes require no shape RC updates.
                let (slot_base, slot_offset) = if let Some(object) = inline_object {
                    (
                        object,
                        (JsObject::JIT_PAYLOAD_OFFSET + tr.index as usize * size_of::<JsValue>())
                            as i32,
                    )
                } else {
                    (
                        prepared_opt
                            .expect("non-inline transition prepares receiver")
                            .data,
                        (tr.index as usize * size_of::<JsValue>()) as i32,
                    )
                };
                let tr_src_kind = if after_rep.is_non_owning() {
                    WriteSrcKind::NonOwning
                } else if after_rep == crate::object::shape::shared_shape::SlotRep::Object {
                    WriteSrcKind::Object
                } else if after_rep == crate::object::shape::shared_shape::SlotRep::ObjectOrNull
                    && src_kind == WriteSrcKind::Any
                {
                    WriteSrcKind::ObjectOrNull
                } else {
                    src_kind
                };
                let tr_commit = self.create_block();
                self.emit_write_new_object_slot_at(
                    object,
                    slot_base,
                    slot_offset,
                    src,
                    tr_src_kind,
                    tr_commit,
                );
                self.builder.switch_to_block(tr_commit);

                let next_len = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(tr.index + 1));
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), next_len, object, LENGTH_OFFSET);
                let after_shape = if all_exact {
                    self.word(
                        tr.exact_after_shape()
                            .expect("all_exact implies non-mixed transition"),
                    )
                } else {
                    let after_gc_box = self.word(tr.after_shape());
                    let inline_bit = self
                        .builder
                        .ins()
                        .band_imm(shape, Shape::JIT_INLINE_STORAGE_BIT as i64);
                    self.builder.ins().bor(after_gc_box, inline_bit)
                };
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), after_shape, object, SHAPE_OFFSET);
                self.event(9);

                let invalidates_const = ic.name == PROTOTYPE
                    || self.const_shared_shapes.contains(&tr.before_identity())
                    || self.const_shared_shapes.contains(&tr.after_identity());
                if invalidates_const {
                    self.bump_const_gen();
                    self.clobber_after_dirty_write();
                } else {
                    self.spec_written_shapes.push(tr.before_identity());
                    self.spec_written_shapes.push(tr.after_identity());
                    self.clobber_after_clean_shared_write();
                }
                if let Some(f) = facts {
                    self.nonzero.push(after_shape);
                    self.builder.def_var(f.shape, after_shape);
                    if let Some(prepared) = prepared_opt {
                        self.builder.def_var(f.data, prepared.data);
                    }
                    if let Some(ws) = f.write_shape {
                        self.builder.def_var(ws, after_shape);
                    }
                }
                self.builder.ins().jump(done, &[]);
                self.builder.switch_to_block(tr_other);
            }
            self.dependencies.write_transitions.extend(transitions);
        }
        if speculate_ic {
            self.builder.ins().jump(fallback, &[]);
        } else {
            let prepared = prepared_opt.unwrap_or_else(|| {
                let data = self.verified_data(target.bits, facts);
                WriteReceiver::known(shape, data)
            });
            let slot = prepared.slot(self.builder, fallback, &cache, src.bits);
            self.clobber_shared_global_values();
            self.bump_const_gen();
            self.builder.ins().jump(
                slots.expect("non-speculative store requires slots block"),
                &[slot.into()],
            );
            self.dependencies.caches.push(cache);
        }
        self.dependencies.own_snapshots.extend(own);
        if let Some(slots_block) = slots {
            self.builder.switch_to_block(slots_block);
            self.event(9);
            if let Some(offset) = uniform_own_offset {
                let base = inline_object.unwrap_or_else(|| {
                    prepared_opt
                        .expect("non-inline write prepares receiver")
                        .data
                });
                self.emit_write_object_slot_at(
                    owner_object,
                    base,
                    offset,
                    src,
                    own_src_kind,
                    own_prev_kind,
                    done,
                );
            } else {
                let slot = self.builder.block_params(slots_block)[0];
                self.emit_write_object_slot_at(
                    owner_object,
                    slot,
                    0,
                    src,
                    own_src_kind,
                    own_prev_kind,
                    done,
                );
            }
        }
        self.builder.switch_to_block(fallback);
        self.with_cold(|this| {
            if speculate_ic {
                this.emit_ic_deopt(function, pc, false, miss);
            } else {
                let store_cache = Box::new(StoreCache::default());
                let cache_ptr = this.word(std::ptr::from_ref(&*store_cache) as usize);
                this.dependencies.store_caches.push(store_cache);
                let function = this.word(std::ptr::from_ref::<Function>(&**function) as usize);
                let index = this.word(index);
                let wrote = this.helper(
                    this.signatures.write,
                    write as *const () as usize,
                    &[
                        this.activation,
                        cache_ptr,
                        function,
                        index,
                        target.bits,
                        src.bits,
                    ],
                );
                this.require_nonzero(wrote, miss);
                let dirty_write = this.create_block();
                let clean_write = this.create_block();
                let is_dirty = this.builder.ins().icmp_imm(IntCC::NotEqual, wrote, 1);
                this.builder
                    .ins()
                    .brif(is_dirty, dirty_write, &[], clean_write, &[]);
                this.builder.switch_to_block(clean_write);
                this.clobber_after_clean_shared_write();
                this.builder.ins().jump(done, &[]);
                this.builder.switch_to_block(dirty_write);
                this.clobber_after_dirty_write();
                this.builder.ins().jump(done, &[]);
            }
        });
        self.builder.switch_to_block(done);
        if let (Some(shape_addr), Some(facts)) = (mono_shape, facts) {
            let shape_const = self.word(shape_addr);
            self.nonzero.push(shape_const);
            self.builder.def_var(facts.shape, shape_const);
            if let Some(ws) = facts.write_shape {
                self.builder.def_var(ws, shape_const);
            }
        }
        speculate_ic && !has_transitions && slots.is_some()
    }
}
