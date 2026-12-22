//! `instanceof`.

use super::*;

impl Emitter<'_, '_> {
    #[allow(clippy::type_complexity)]
    fn find_compile_instanceof_shapes(
        frame: &Frame<'_>,
        lhs_class: u32,
        expected_proto: &JsObject,
    ) -> (
        Option<(usize, SharedShape)>,
        Option<(usize, SharedShape, Rc<ChainCell>)>,
    ) {
        let mut hit: Option<(usize, SharedShape)> = None;
        let mut miss: Option<(usize, SharedShape, Rc<ChainCell>)> = None;

        if lhs_class != 0 {
            for (idx, op) in frame.function.plan.operations.iter().enumerate() {
                let (Step::Load(_, src, ic_idx) | Step::Store(src, _, ic_idx)) = op.step else {
                    continue;
                };
                if frame.classes.register(idx, src) != lhs_class {
                    continue;
                }
                for snap in frame.function.code().ic[ic_idx].native_own_snapshots() {
                    if !snap.is_ordinary_named_reads() {
                        continue;
                    }
                    let Some(exact) = snap.exact_shape() else {
                        continue;
                    };
                    let shared = snap.shared_shape();
                    if hit.is_none() && shared.prototype().as_ref() == Some(expected_proto) {
                        hit = Some((exact, shared.clone()));
                    } else if miss.is_none()
                        && shared.prototype().as_ref() != Some(expected_proto)
                        && let Some(cell) = find_const_instanceof_miss_chain(shared, expected_proto)
                    {
                        miss = Some((exact, shared.clone(), cell));
                    }
                    if hit.is_some() && miss.is_some() {
                        return (hit, miss);
                    }
                }
            }
        }
        if hit.is_none() {
            for ic_idx in 0..frame.function.code().ic.len() {
                for snap in frame.function.code().ic[ic_idx].native_own_snapshots() {
                    if !snap.is_ordinary_named_reads() {
                        continue;
                    }
                    let Some(exact) = snap.exact_shape() else {
                        continue;
                    };
                    let shared = snap.shared_shape();
                    if shared.prototype().as_ref() == Some(expected_proto) {
                        hit = Some((exact, shared.clone()));
                        break;
                    }
                }
                if hit.is_some() {
                    break;
                }
            }
        }
        (hit, miss)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_instance_of_bool(
        &mut self,
        frame: &Frame<'_>,
        lhs: Pair,
        lhs_class: u32,
        lhs_known_object: bool,
        rhs: Pair,
        rhs_const_obj: Option<&JsObject>,
        lhs_facts: Option<ReceiverFacts>,
        miss: Block,
    ) -> Value {
        let true_block = self.builder.create_block();
        let false_block = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.append_block_param(done, types::I8);
        self.emit_instance_of_branch(
            frame,
            lhs,
            lhs_class,
            lhs_known_object,
            rhs,
            rhs_const_obj,
            lhs_facts,
            true_block,
            false_block,
            miss,
        );
        self.builder.switch_to_block(true_block);
        let one = self.builder.ins().iconst(types::I8, 1);
        self.builder.ins().jump(done, &[one.into()]);
        self.builder.switch_to_block(false_block);
        let zero = self.builder.ins().iconst(types::I8, 0);
        self.builder.ins().jump(done, &[zero.into()]);
        self.builder.switch_to_block(done);
        self.builder.block_params(done)[0]
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_instance_of_branch(
        &mut self,
        frame: &Frame<'_>,
        lhs: Pair,
        lhs_class: u32,
        lhs_known_object: bool,
        rhs: Pair,
        rhs_const_obj: Option<&JsObject>,
        lhs_facts: Option<ReceiverFacts>,
        true_block: Block,
        false_block: Block,
        miss: Block,
    ) {
        const SHAPE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
        const STORAGE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage)) as i32;

        let rhs_const_bits = rhs_const_obj.map(|obj| JsValue::from(obj.clone()).jit_bits());
        let entry = if let Some(const_bits) = rhs_const_bits
            && let Some(&cached) = self.const_instanceof_caches.get(&const_bits)
        {
            cached
        } else if let Some(const_bits) = rhs_const_bits
            && self.instanceof_epoch_bits.contains(&const_bits)
            && let Some(rhs_obj) = rhs_const_obj
            && let Some(info) = inspect_const_instanceof(rhs_obj)
        {
            let (hit, miss_shape) =
                Self::find_compile_instanceof_shapes(frame, lhs_class, &info.expected_proto);
            let compile_hit_shape = hit.as_ref().map_or(0, |&(id, _)| id);
            let compile_miss_shape = miss_shape.as_ref().map_or(0, |&(id, _, _)| id);
            let cache = Box::new(InstanceOfCache::from_const_info(&info, hit, miss_shape));
            let cache_ptr = std::ptr::from_ref(&*cache) as usize;
            let slot_ptr = cache.slot_ptr() as usize;
            self.dependencies.instanceof_caches.push(cache);
            self.register_epoch_instanceof(&info, cache_ptr);
            let entry = ConstInstanceOfCacheEntry {
                cache_ptr,
                slot_ptr,
                bit_entry: None,
                epoch_expected_proto_ptr: Some(info.expected_proto_ptr),
                compile_hit_shape,
                compile_miss_shape,
            };
            self.const_instanceof_caches.insert(const_bits, entry);
            entry
        } else {
            let cache = Box::new(InstanceOfCache::default());
            let cache_ptr = std::ptr::from_ref(&*cache) as usize;
            let slot_ptr = cache.slot_ptr() as usize;
            self.dependencies.instanceof_caches.push(cache);
            let bit_entry = self.instanceof_valid_mask.and_then(|mask_var| {
                (self.next_instanceof_bit < self.instanceof_bit_limit).then(|| {
                    let bit = self.next_instanceof_bit;
                    self.next_instanceof_bit += 1;
                    (mask_var, 1u64 << bit)
                })
            });
            let entry = ConstInstanceOfCacheEntry {
                cache_ptr,
                slot_ptr,
                bit_entry,
                epoch_expected_proto_ptr: None,
                compile_hit_shape: 0,
                compile_miss_shape: 0,
            };
            if let Some(const_bits) = rhs_const_bits {
                self.const_instanceof_caches.insert(const_bits, entry);
            }
            entry
        };
        let ConstInstanceOfCacheEntry {
            cache_ptr,
            slot_ptr,
            bit_entry,
            epoch_expected_proto_ptr,
            compile_hit_shape,
            compile_miss_shape,
        } = entry;
        let epoch_verified = epoch_expected_proto_ptr.is_some();

        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);

        let after_rhs_proto = self.builder.create_block();
        if epoch_verified {
            if lhs_known_object {
                self.builder.ins().jump(after_rhs_proto, &[]);
            } else {
                let lhs_tag = self.tag(lhs.bits);
                let lhs_is_obj = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    lhs_tag,
                    jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                );
                self.builder
                    .ins()
                    .brif(lhs_is_obj, after_rhs_proto, &[], false_block, &[]);
            }
        } else {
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
                    let lhs_tag_fast = self.tag(lhs.bits);
                    let lhs_is_obj_fast = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        lhs_tag_fast,
                        jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                    );
                    self.builder.ins().brif(
                        lhs_is_obj_fast,
                        after_rhs_proto,
                        &[],
                        false_block,
                        &[],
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
                    let wrong_rhs =
                        self.builder
                            .ins()
                            .icmp(IntCC::NotEqual, rhs.bits, cached_rhs_bits);
                    self.check(wrong_rhs, fallback);
                }
            }

            let rhs_obj = self
                .builder
                .ins()
                .band_imm(rhs.bits, JsValue::JIT_POINTER_MASK as i64);
            // `InstanceOfCache::owner` pins the cached `Shape` (either `SharedShape`
            // or `UniqueShape`, both stored at `Shape::JIT_SHARED_POINTER_OFFSET`),
            // so pointer equality against `cached_rhs_shape` proves both variant
            // tag and shape identity.
            let raw_rhs_shape = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                rhs_obj,
                SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
            );
            let rhs_shape = self
                .builder
                .ins()
                .band_imm(raw_rhs_shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64));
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
                let lhs_tag = self.tag(lhs.bits);
                let lhs_is_obj = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    lhs_tag,
                    jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                );
                let check_proto = self.builder.create_block();
                if bit_entry.is_some() {
                    self.builder.set_cold_block(check_proto);
                }
                self.builder
                    .ins()
                    .brif(lhs_is_obj, check_proto, &[], false_block, &[]);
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
                let verify_miss_valid = self.builder.ins().load(
                    types::I8,
                    MemFlags::trusted(),
                    verify_miss_chain_ptr,
                    0,
                );
                self.builder
                    .ins()
                    .brif(verify_miss_valid, set_valid_bit, &[], fallback, &[]);
                self.builder.switch_to_block(set_valid_bit);
                self.mark_mask_valid(mask_var, bit_mask);
            }
            self.builder.ins().jump(after_rhs_proto, &[]);
        }

        self.builder.switch_to_block(after_rhs_proto);
        let lhs_obj = self
            .builder
            .ins()
            .iadd_imm(lhs.bits, -(JsValue::JIT_FIRST_POINTER_TAG as i64));
        let loop_head = self.builder.create_block();
        self.builder.set_cold_block(loop_head);
        self.builder.append_block_param(loop_head, WORD);

        // Load `lhs`'s raw shape pointer directly without loading its vtable
        // word: `cached_hit_shape` and `cached_miss_shape` are only populated
        // for `SharedShape`s with `ShapeFlags::ORDINARY_NAMED_READS` (which
        // permanently excludes `Proxy`, `ModuleNamespace`, and `UniqueShape`,
        // proves `ordinary_get_prototype_of`, and satisfies `facts.shape`).
        // Any other receiver misses both cached shapes and checks its vtable
        // and shape tag in cold `slow_walk`.
        let lhs_raw_shape = if let Some(facts) = lhs_facts {
            let known = self.builder.use_var(facts.shape);
            let have_lhs_shape = self.builder.create_block();
            self.builder.append_block_param(have_lhs_shape, WORD);
            let load_lhs_shape = self.builder.create_block();
            self.builder
                .ins()
                .brif(known, have_lhs_shape, &[known.into()], load_lhs_shape, &[]);
            self.builder.switch_to_block(load_lhs_shape);
            let loaded = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                lhs_obj,
                SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
            );
            self.builder.ins().jump(have_lhs_shape, &[loaded.into()]);
            self.builder.switch_to_block(have_lhs_shape);
            self.builder.block_params(have_lhs_shape)[0]
        } else {
            self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                lhs_obj,
                SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
            )
        };

        let (hit_1hop, dynamic_hit_shape) = if compile_hit_shape != 0 {
            (
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_raw_shape, compile_hit_shape as i64),
                None,
            )
        } else {
            let slot_addr = self.word(slot_ptr);
            let cached_hit_shape = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                slot_addr,
                offset_of!(InstanceOfSlot, lhs_hit_shape) as i32,
            );
            (
                self.builder
                    .ins()
                    .icmp(IntCC::Equal, lhs_raw_shape, cached_hit_shape),
                Some(cached_hit_shape),
            )
        };
        let check_miss = self.builder.create_block();
        if let Some(facts) = lhs_facts {
            let hit_record = self.builder.create_block();
            self.builder
                .ins()
                .brif(hit_1hop, hit_record, &[], check_miss, &[]);
            self.builder.switch_to_block(hit_record);
            self.nonzero.push(lhs_raw_shape);
            self.builder.def_var(facts.shape, lhs_raw_shape);
            self.builder.ins().jump(true_block, &[]);
        } else {
            self.builder
                .ins()
                .brif(hit_1hop, true_block, &[], check_miss, &[]);
        }

        self.builder.switch_to_block(check_miss);
        let (hit_miss_shape, dynamic_miss_shape) = if compile_miss_shape != 0 {
            (
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_raw_shape, compile_miss_shape as i64),
                None,
            )
        } else {
            let slot_addr = self.word(slot_ptr);
            let cached_miss_shape = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                slot_addr,
                offset_of!(InstanceOfSlot, lhs_miss_shape) as i32,
            );
            (
                self.builder
                    .ins()
                    .icmp(IntCC::Equal, lhs_raw_shape, cached_miss_shape),
                Some(cached_miss_shape),
            )
        };
        let slow_walk = self.builder.create_block();
        self.builder.set_cold_block(slow_walk);
        if epoch_verified || bit_entry.is_some() {
            if let Some(facts) = lhs_facts {
                let miss_record = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(hit_miss_shape, miss_record, &[], slow_walk, &[]);
                self.builder.switch_to_block(miss_record);
                self.nonzero.push(lhs_raw_shape);
                self.builder.def_var(facts.shape, lhs_raw_shape);
                self.builder.ins().jump(false_block, &[]);
            } else {
                self.builder
                    .ins()
                    .brif(hit_miss_shape, false_block, &[], slow_walk, &[]);
            }
        } else {
            let check_miss_chain = self.builder.create_block();
            self.builder
                .ins()
                .brif(hit_miss_shape, check_miss_chain, &[], slow_walk, &[]);

            self.builder.switch_to_block(check_miss_chain);
            let slot_addr = self.word(slot_ptr);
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
            if let Some(facts) = lhs_facts {
                let miss_record = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(miss_chain_valid, miss_record, &[], fallback, &[]);
                self.builder.switch_to_block(miss_record);
                self.nonzero.push(lhs_raw_shape);
                self.builder.def_var(facts.shape, lhs_raw_shape);
                self.builder.ins().jump(false_block, &[]);
            } else {
                self.builder
                    .ins()
                    .brif(miss_chain_valid, false_block, &[], fallback, &[]);
            }
        }

        self.builder.switch_to_block(slow_walk);
        let lhs_tb = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lhs_obj,
            JsObject::JIT_TAG_BORROW_OFFSET as i32,
        );
        let lhs_bad_proto_or_borrowed = self
            .builder
            .ins()
            .band_imm(lhs_tb, VTABLE_MASK_BORROW_OR_NON_ORDINARY_PROTO);
        self.check(lhs_bad_proto_or_borrowed, fallback);
        let lhs_shape = self
            .builder
            .ins()
            .band_imm(lhs_raw_shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64));
        let slow_lhs_tag = self.builder.ins().band_imm(lhs_shape, Shape::JIT_TAG_MASK);
        let slow_not_shared =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, slow_lhs_tag, Shape::JIT_SHARED_TAG);
        self.check(slow_not_shared, fallback);
        if let Some(facts) = lhs_facts {
            let not_reads_named = self
                .builder
                .ins()
                .band_imm(lhs_tb, VTABLE_MASK_BORROW_OR_NOT_READS_NAMED);
            let prev_shape = self.builder.use_var(facts.shape);
            let next_shape = self
                .builder
                .ins()
                .select(not_reads_named, prev_shape, lhs_raw_shape);
            self.builder.def_var(facts.shape, next_shape);
        }
        let expected_proto = if let Some(ptr) = epoch_expected_proto_ptr {
            self.word(ptr)
        } else {
            let slot_addr = self.word(slot_ptr);
            let slow_expected_proto_bits = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                slot_addr,
                offset_of!(InstanceOfSlot, expected_proto_bits) as i32,
            );
            self.builder
                .ins()
                .band_imm(slow_expected_proto_bits, JsValue::JIT_POINTER_MASK as i64)
        };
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
        let walk_next = self.builder.create_block();
        if let Some(cached_hit_shape) = dynamic_hit_shape {
            let check_populate = self.builder.create_block();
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
                .brif(uncached_lhs, fallback, &[], true_block, &[]);
        } else {
            self.builder
                .ins()
                .brif(matched_first, true_block, &[], walk_next, &[]);
        }

        self.builder.switch_to_block(walk_next);
        let first_null = self.builder.ins().icmp_imm(IntCC::Equal, first_parent, 0);
        if let Some(cached_miss_shape) = dynamic_miss_shape {
            let check_populate_miss = self.builder.create_block();
            self.builder
                .ins()
                .brif(first_null, false_block, &[], check_populate_miss, &[]);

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
        } else {
            self.builder.ins().brif(
                first_null,
                false_block,
                &[],
                loop_head,
                &[first_parent.into()],
            );
        }

        self.builder.switch_to_block(loop_head);
        let cursor = self.builder.block_params(loop_head)[0];
        let expected_proto_loop = if let Some(ptr) = epoch_expected_proto_ptr {
            self.word(ptr)
        } else {
            let slot_addr = self.word(slot_ptr);
            let loop_expected_proto_bits = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                slot_addr,
                offset_of!(InstanceOfSlot, expected_proto_bits) as i32,
            );
            self.builder
                .ins()
                .band_imm(loop_expected_proto_bits, JsValue::JIT_POINTER_MASK as i64)
        };
        let cursor_tb = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cursor,
            JsObject::JIT_TAG_BORROW_OFFSET as i32,
        );
        let cursor_bad = self
            .builder
            .ins()
            .band_imm(cursor_tb, VTABLE_MASK_BORROW_OR_NON_ORDINARY_PROTO);
        self.check(cursor_bad, fallback);
        let raw_cursor_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cursor,
            SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
        );
        let cursor_shape = self
            .builder
            .ins()
            .band_imm(raw_cursor_shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64));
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
        let not_matched = self.builder.create_block();
        self.builder
            .ins()
            .brif(matched, true_block, &[], not_matched, &[]);
        self.builder.switch_to_block(not_matched);
        let is_null = self.builder.ins().icmp_imm(IntCC::Equal, parent, 0);
        self.builder
            .ins()
            .brif(is_null, false_block, &[], loop_head, &[parent.into()]);

        self.builder.switch_to_block(fallback);
        let cache_word = self.word(cache_ptr);
        let status = self.helper(
            self.signatures.instance_of,
            instance_of as *const () as usize,
            &[cache_word, lhs.bits, rhs.bits],
        );
        if let Some((mask_var, bit_mask)) = bit_entry {
            self.clear_mask_valid(mask_var, bit_mask);
        }
        let deopt = self.builder.ins().icmp_imm(IntCC::Equal, status, 2);
        let ok = self.builder.create_block();
        self.builder.set_cold_block(ok);
        self.builder.ins().brif(deopt, miss, &[], ok, &[]);
        self.builder.switch_to_block(ok);
        self.builder
            .ins()
            .brif(status, true_block, &[], false_block, &[]);
    }
}
