//! `instanceof`.

use super::*;

impl Emitter<'_, '_> {
    pub(super) fn emit_instance_of_bool(
        &mut self,
        lhs: Pair,
        lhs_known_object: bool,
        rhs: Pair,
        rhs_const_bits: Option<u64>,
        lhs_facts: Option<ReceiverFacts>,
        miss: Block,
    ) -> Value {
        const SHAPE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
        const STORAGE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage)) as i32;

        let (cache_ptr, slot_ptr, bit_entry) = if let Some(const_bits) = rhs_const_bits
            && let Some(&cached) = self.const_instanceof_caches.get(&const_bits)
        {
            cached
        } else {
            let cache = Box::new(InstanceOfCache::default());
            let cache_ptr = std::ptr::from_ref(&*cache) as usize;
            let slot_ptr = cache.slot_ptr() as usize;
            self.dependencies.instanceof_caches.push(cache);
            let bit_entry = self.instanceof_valid_mask.and_then(|mask_var| {
                (self.next_instanceof_bit < 64).then(|| {
                    let bit = self.next_instanceof_bit;
                    self.next_instanceof_bit += 1;
                    (mask_var, 1u64 << bit)
                })
            });
            if let Some(const_bits) = rhs_const_bits {
                self.const_instanceof_caches
                    .insert(const_bits, (cache_ptr, slot_ptr, bit_entry));
            }
            (cache_ptr, slot_ptr, bit_entry)
        };

        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let done = self.builder.create_block();
        self.builder.append_block_param(done, types::I8);

        let slot_addr = self.word(slot_ptr);
        let const_rhs_guarded = rhs_const_bits.is_some() && bit_entry.is_some();
        if !const_rhs_guarded {
            let cached_rhs_bits = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                slot_addr,
                offset_of!(InstanceOfSlot, rhs_bits) as i32,
            );
            // `cached_rhs_bits` is 0 until initialized; a live object value always
            // has nonzero tag bits, so one comparison checks both initialization
            // and constructor identity (including its immutable vtable).
            let wrong_rhs = self
                .builder
                .ins()
                .icmp(IntCC::NotEqual, rhs.bits, cached_rhs_bits);
            self.check(wrong_rhs, fallback);
        }

        let after_rhs_proto = self.builder.create_block();
        if let Some((mask_var, bit_mask)) = bit_entry {
            let cur_mask = self.builder.use_var(mask_var);
            let is_valid = self.builder.ins().band_imm(cur_mask, bit_mask as i64);
            let verify_rhs = self.builder.create_block();
            self.builder.set_cold_block(verify_rhs);
            if lhs_known_object {
                self.builder
                    .ins()
                    .brif(is_valid, after_rhs_proto, &[], verify_rhs, &[]);
            } else {
                let fast_lhs = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(is_valid, fast_lhs, &[], verify_rhs, &[]);

                self.builder.switch_to_block(fast_lhs);
                let lhs_kind_fast = self.kind(lhs.bits);
                let lhs_is_obj_fast = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    lhs_kind_fast,
                    JsValue::JIT_FIRST_POINTER_TAG as i64,
                );
                let zero_fast = self.builder.ins().iconst(types::I8, 0);
                self.builder.ins().brif(
                    lhs_is_obj_fast,
                    after_rhs_proto,
                    &[],
                    done,
                    &[zero_fast.into()],
                );
            }
            self.builder.switch_to_block(verify_rhs);
            if const_rhs_guarded {
                let cached_rhs_bits = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    slot_addr,
                    offset_of!(InstanceOfSlot, rhs_bits) as i32,
                );
                let wrong_rhs = self
                    .builder
                    .ins()
                    .icmp(IntCC::NotEqual, rhs.bits, cached_rhs_bits);
                self.check(wrong_rhs, fallback);
            }
        }

        let rhs_obj = self
            .builder
            .ins()
            .band_imm(rhs.bits, JsValue::JIT_POINTER_MASK as i64);
        let rhs_borrow = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            rhs_obj,
            JsObject::JIT_BORROW_OFFSET as i32,
        );
        let rhs_borrowed = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            rhs_borrow,
            GcRefCell::<ErasedObject>::UNBORROWED as i64,
        );
        self.check(rhs_borrowed, fallback);
        // `InstanceOfCache::owner` pins the cached `Shape` (either `SharedShape`
        // or `UniqueShape`, both stored at `Shape::JIT_SHARED_POINTER_OFFSET`),
        // so pointer equality against `cached_rhs_shape` proves both variant
        // tag and shape identity.
        let rhs_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            rhs_obj,
            SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
        );
        let cached_rhs_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, rhs_shape) as i32,
        );
        let wrong_shape = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, rhs_shape, cached_rhs_shape);
        self.check(wrong_shape, fallback);
        let rhs_version_ptr = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, rhs_version_ptr) as i32,
        );
        let check_rhs_version = self.builder.create_block();
        let rhs_shape_ok = self.builder.create_block();
        if bit_entry.is_some() {
            self.builder.set_cold_block(check_rhs_version);
            self.builder.set_cold_block(rhs_shape_ok);
        }
        self.builder
            .ins()
            .brif(rhs_version_ptr, check_rhs_version, &[], rhs_shape_ok, &[]);
        self.builder.switch_to_block(check_rhs_version);
        let actual_rhs_version =
            self.builder
                .ins()
                .load(types::I64, MemFlags::trusted(), rhs_version_ptr, 0);
        let cached_rhs_version = self.builder.ins().load(
            types::I64,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, rhs_version) as i32,
        );
        let wrong_version =
            self.builder
                .ins()
                .icmp(IntCC::NotEqual, actual_rhs_version, cached_rhs_version);
        self.check(wrong_version, fallback);
        self.builder.ins().jump(rhs_shape_ok, &[]);
        self.builder.switch_to_block(rhs_shape_ok);

        if !lhs_known_object {
            let lhs_kind = self.kind(lhs.bits);
            let lhs_is_obj = self.builder.ins().icmp_imm(
                IntCC::Equal,
                lhs_kind,
                JsValue::JIT_FIRST_POINTER_TAG as i64,
            );
            let check_proto = self.builder.create_block();
            if bit_entry.is_some() {
                self.builder.set_cold_block(check_proto);
            }
            let zero = self.builder.ins().iconst(types::I8, 0);
            self.builder
                .ins()
                .brif(lhs_is_obj, check_proto, &[], done, &[zero.into()]);
            self.builder.switch_to_block(check_proto);
        }

        // The guarded shape (plus layout version for UniqueShape) fixes
        // `prototype`'s slot offset and guarantees `rhs`'s storage contains it.
        let rhs_data = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            rhs_obj,
            STORAGE_OFFSET + ObjectStorage::DATA_OFFSET as i32,
        );
        let proto_offset = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, proto_offset) as i32,
        );
        let proto_addr = self.builder.ins().iadd(rhs_data, proto_offset);
        let proto_bits = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), proto_addr, 0);
        let expected_proto_bits = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, expected_proto_bits) as i32,
        );
        let proto_changed =
            self.builder
                .ins()
                .icmp(IntCC::NotEqual, proto_bits, expected_proto_bits);
        self.check(proto_changed, fallback);
        if let Some((mask_var, bit_mask)) = bit_entry {
            // Also validate any cached `lhs_miss_chain_valid_ptr` once here so
            // hot miss-shape hits skip the double-indirection chain check while
            // `bit_mask` remains valid under `Tier::const_gen`.
            let verify_miss_chain_ptr = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                slot_addr,
                offset_of!(InstanceOfSlot, lhs_miss_chain_valid_ptr) as i32,
            );
            let verify_miss_chain = self.builder.create_block();
            self.builder.set_cold_block(verify_miss_chain);
            let set_valid_bit = self.builder.create_block();
            self.builder.set_cold_block(set_valid_bit);
            self.builder.ins().brif(
                verify_miss_chain_ptr,
                verify_miss_chain,
                &[],
                set_valid_bit,
                &[],
            );
            self.builder.switch_to_block(verify_miss_chain);
            let verify_miss_valid =
                self.builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), verify_miss_chain_ptr, 0);
            self.builder
                .ins()
                .brif(verify_miss_valid, set_valid_bit, &[], fallback, &[]);
            self.builder.switch_to_block(set_valid_bit);
            let cur_mask = self.builder.use_var(mask_var);
            let next_mask = self.builder.ins().bor_imm(cur_mask, bit_mask as i64);
            self.builder.def_var(mask_var, next_mask);
            self.mark_const_mask_dirty();
        }
        self.builder.ins().jump(after_rhs_proto, &[]);

        self.builder.switch_to_block(after_rhs_proto);
        let lhs_obj = self
            .builder
            .ins()
            .band_imm(lhs.bits, JsValue::JIT_POINTER_MASK as i64);
        let loop_head = self.builder.create_block();
        self.builder.set_cold_block(loop_head);
        self.builder.append_block_param(loop_head, WORD);

        let have_lhs_shape = self.builder.create_block();
        self.builder.append_block_param(have_lhs_shape, WORD);

        // Every vtable that sets `facts.shape` (`property_reads != READS_NONE`)
        // uses `ordinary_get_prototype_of`, so a known shared shape skips all
        // receiver borrow/vtable/shape checks.
        if let Some(shape) = lhs_facts.map(|facts| facts.shape) {
            let known = self.builder.use_var(shape);
            let verify_lhs = self.builder.create_block();
            self.builder
                .ins()
                .brif(known, have_lhs_shape, &[known.into()], verify_lhs, &[]);
            self.builder.switch_to_block(verify_lhs);
        }

        let lhs_borrow = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lhs_obj,
            JsObject::JIT_BORROW_OFFSET as i32,
        );
        let lhs_borrowed = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            lhs_borrow,
            GcRefCell::<ErasedObject>::UNBORROWED as i64,
        );
        self.check(lhs_borrowed, fallback);
        let lhs_vtable = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lhs_obj,
            JsObject::JIT_VTABLE_OFFSET as i32,
        );
        // Every vtable with `property_reads != 0` uses `ordinary_get_prototype_of`
        // (only `Proxy` and `ModuleNamespace` override `__get_prototype_of__`,
        // and both have `property_reads == READS_NONE == 0`) and satisfies
        // `ReadReceiver`'s `facts.shape` invariant.
        let lhs_reads = self.builder.ins().load(
            types::I8,
            MemFlags::trusted(),
            lhs_vtable,
            offset_of!(InternalObjectMethods, property_reads) as i32,
        );
        let check_lhs_shape_ordinary = self.builder.create_block();
        let non_ordinary_vtable = self.builder.create_block();
        self.builder.set_cold_block(non_ordinary_vtable);
        self.builder.ins().brif(
            lhs_reads,
            check_lhs_shape_ordinary,
            &[],
            non_ordinary_vtable,
            &[],
        );

        self.builder.switch_to_block(non_ordinary_vtable);
        let lhs_get_proto = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lhs_vtable,
            offset_of!(InternalObjectMethods, __get_prototype_of__) as i32,
        );
        let is_ordinary_proto_lhs = self.builder.ins().icmp_imm(
            IntCC::Equal,
            lhs_get_proto,
            ordinary_get_prototype_of as *const () as usize as i64,
        );
        let check_lhs_shape_other = self.builder.create_block();
        self.builder.set_cold_block(check_lhs_shape_other);
        self.builder.ins().brif(
            is_ordinary_proto_lhs,
            check_lhs_shape_other,
            &[],
            loop_head,
            &[lhs_obj.into()],
        );

        self.builder.switch_to_block(check_lhs_shape_other);
        let lhs_shape_other = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lhs_obj,
            SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
        );
        self.builder
            .ins()
            .jump(have_lhs_shape, &[lhs_shape_other.into()]);

        self.builder.switch_to_block(check_lhs_shape_ordinary);
        // Load the shape pointer directly without checking `JIT_SHARED_TAG`:
        // `cached_hit_shape` and `cached_miss_shape` are pinned `SharedShape`
        // pointers, so a `UniqueShape` pointer is disjoint and always misses
        // into `slow_walk` where `JIT_SHARED_TAG` is verified and `lhs_facts`
        // is cleared before fallback.
        let lhs_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lhs_obj,
            SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
        );
        if let Some(facts) = lhs_facts {
            let lhs_data = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                lhs_obj,
                STORAGE_OFFSET + ObjectStorage::DATA_OFFSET as i32,
            );
            self.nonzero.push(lhs_shape);
            self.nonzero.push(lhs_data);
            self.builder.def_var(facts.shape, lhs_shape);
            self.builder.def_var(facts.data, lhs_data);
            if let Some(write_shape) = facts.write_shape {
                let is_ordinary_vtable = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    lhs_vtable,
                    (&raw const ORDINARY_INTERNAL_METHODS) as usize as i64,
                );
                let zero = self.word(0);
                let ws = self
                    .builder
                    .ins()
                    .select(is_ordinary_vtable, lhs_shape, zero);
                self.builder.def_var(write_shape, ws);
            }
        }
        self.builder.ins().jump(have_lhs_shape, &[lhs_shape.into()]);

        self.builder.switch_to_block(have_lhs_shape);
        let lhs_shape = self.builder.block_params(have_lhs_shape)[0];
        let cached_hit_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, lhs_hit_shape) as i32,
        );
        let one = self.builder.ins().iconst(types::I8, 1);
        let hit_1hop = self
            .builder
            .ins()
            .icmp(IntCC::Equal, lhs_shape, cached_hit_shape);
        let check_miss = self.builder.create_block();
        self.builder
            .ins()
            .brif(hit_1hop, done, &[one.into()], check_miss, &[]);

        self.builder.switch_to_block(check_miss);
        let cached_miss_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, lhs_miss_shape) as i32,
        );
        let hit_miss_shape = self
            .builder
            .ins()
            .icmp(IntCC::Equal, lhs_shape, cached_miss_shape);
        let slow_walk = self.builder.create_block();
        self.builder.set_cold_block(slow_walk);
        if bit_entry.is_some() {
            let zero_miss = self.builder.ins().iconst(types::I8, 0);
            self.builder
                .ins()
                .brif(hit_miss_shape, done, &[zero_miss.into()], slow_walk, &[]);
        } else {
            let check_miss_chain = self.builder.create_block();
            self.builder
                .ins()
                .brif(hit_miss_shape, check_miss_chain, &[], slow_walk, &[]);

            self.builder.switch_to_block(check_miss_chain);
            let miss_chain_ptr = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                slot_addr,
                offset_of!(InstanceOfSlot, lhs_miss_chain_valid_ptr) as i32,
            );
            let miss_chain_valid =
                self.builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), miss_chain_ptr, 0);
            let zero_miss = self.builder.ins().iconst(types::I8, 0);
            self.builder
                .ins()
                .brif(miss_chain_valid, done, &[zero_miss.into()], fallback, &[]);
        }

        self.builder.switch_to_block(slow_walk);
        let slow_lhs_tag = self.builder.ins().band_imm(lhs_shape, Shape::JIT_TAG_MASK);
        let slow_not_shared =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, slow_lhs_tag, Shape::JIT_SHARED_TAG);
        if let Some(facts) = lhs_facts {
            let unique_fallback = self.builder.create_block();
            self.builder.set_cold_block(unique_fallback);
            let slow_shared = self.builder.create_block();
            self.builder
                .ins()
                .brif(slow_not_shared, unique_fallback, &[], slow_shared, &[]);
            self.builder.switch_to_block(unique_fallback);
            let zero = self.word(0);
            self.builder.def_var(facts.shape, zero);
            self.builder.def_var(facts.data, zero);
            if let Some(ws) = facts.write_shape {
                self.builder.def_var(ws, zero);
            }
            self.builder.ins().jump(fallback, &[]);
            self.builder.switch_to_block(slow_shared);
        } else {
            self.check(slow_not_shared, fallback);
        }
        let slow_expected_proto_bits = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, expected_proto_bits) as i32,
        );
        let expected_proto = self
            .builder
            .ins()
            .band_imm(slow_expected_proto_bits, JsValue::JIT_POINTER_MASK as i64);
        let first_parent = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lhs_shape,
            SharedShape::JIT_PROTOTYPE_OFFSET as i32,
        );
        let matched_first = self
            .builder
            .ins()
            .icmp(IntCC::Equal, first_parent, expected_proto);
        let check_populate = self.builder.create_block();
        let walk_next = self.builder.create_block();
        self.builder
            .ins()
            .brif(matched_first, check_populate, &[], walk_next, &[]);

        self.builder.switch_to_block(check_populate);
        // Populate `lhs_hit_shape` once via fallback when the first direct
        // instance arrives after caching `rhs` on a non-instance.
        let uncached_lhs = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, cached_hit_shape, 0);
        self.builder
            .ins()
            .brif(uncached_lhs, fallback, &[], done, &[one.into()]);

        self.builder.switch_to_block(walk_next);
        let first_null = self.builder.ins().icmp_imm(IntCC::Equal, first_parent, 0);
        let zero2 = self.builder.ins().iconst(types::I8, 0);
        let check_populate_miss = self.builder.create_block();
        self.builder
            .ins()
            .brif(first_null, done, &[zero2.into()], check_populate_miss, &[]);

        self.builder.switch_to_block(check_populate_miss);
        let uncached_miss = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, cached_miss_shape, 0);
        self.builder.ins().brif(
            uncached_miss,
            fallback,
            &[],
            loop_head,
            &[first_parent.into()],
        );

        self.builder.switch_to_block(loop_head);
        let cursor = self.builder.block_params(loop_head)[0];
        let loop_expected_proto_bits = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, expected_proto_bits) as i32,
        );
        let expected_proto_loop = self
            .builder
            .ins()
            .band_imm(loop_expected_proto_bits, JsValue::JIT_POINTER_MASK as i64);
        let cursor_borrow = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cursor,
            JsObject::JIT_BORROW_OFFSET as i32,
        );
        let cursor_borrowed = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            cursor_borrow,
            GcRefCell::<ErasedObject>::UNBORROWED as i64,
        );
        self.check(cursor_borrowed, fallback);
        let cursor_vtable = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cursor,
            JsObject::JIT_VTABLE_OFFSET as i32,
        );
        let get_proto = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cursor_vtable,
            offset_of!(InternalObjectMethods, __get_prototype_of__) as i32,
        );
        let non_ordinary_proto = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            get_proto,
            ordinary_get_prototype_of as *const () as usize as i64,
        );
        self.check(non_ordinary_proto, fallback);
        let cursor_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cursor,
            SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
        );
        let cursor_shape_tag = self
            .builder
            .ins()
            .band_imm(cursor_shape, Shape::JIT_TAG_MASK);
        let cursor_not_shared =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, cursor_shape_tag, Shape::JIT_SHARED_TAG);
        self.check(cursor_not_shared, fallback);
        let parent = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cursor_shape,
            SharedShape::JIT_PROTOTYPE_OFFSET as i32,
        );
        let matched = self
            .builder
            .ins()
            .icmp(IntCC::Equal, parent, expected_proto_loop);
        let one_loop = self.builder.ins().iconst(types::I8, 1);
        let not_matched = self.builder.create_block();
        self.builder
            .ins()
            .brif(matched, done, &[one_loop.into()], not_matched, &[]);
        self.builder.switch_to_block(not_matched);
        let is_null = self.builder.ins().icmp_imm(IntCC::Equal, parent, 0);
        let zero_loop = self.builder.ins().iconst(types::I8, 0);
        self.builder.ins().brif(
            is_null,
            done,
            &[zero_loop.into()],
            loop_head,
            &[parent.into()],
        );

        self.builder.switch_to_block(fallback);
        let cache_word = self.word(cache_ptr);
        let status = self.helper(
            self.signatures.instance_of,
            instance_of as *const () as usize,
            &[cache_word, lhs.bits, rhs.bits],
        );
        if bit_entry.is_some() {
            self.bump_const_gen();
        }
        let deopt = self.builder.ins().icmp_imm(IntCC::Equal, status, 2);
        let ok = self.builder.create_block();
        self.builder.set_cold_block(ok);
        self.builder.ins().brif(deopt, miss, &[], ok, &[]);
        self.builder.switch_to_block(ok);
        if let Some((mask_var, bit_mask)) = bit_entry {
            let cur_mask = self.builder.use_var(mask_var);
            let cleared = self.builder.ins().band_imm(cur_mask, (!bit_mask) as i64);
            self.builder.def_var(mask_var, cleared);
        }
        self.builder.ins().jump(done, &[status.into()]);

        self.builder.switch_to_block(done);
        self.builder.block_params(done)[0]
    }
}
