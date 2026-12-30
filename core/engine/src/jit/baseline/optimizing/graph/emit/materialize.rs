//! Allocates virtual objects when real ones are needed.

use super::*;

impl Emitter<'_, '_> {
    pub(super) fn ensure_deferred_materialized(&mut self, vobj: &VirtualObject, miss: Block) {
        let Some(ref def) = vobj.deferred else {
            return;
        };
        let active = self.builder.use_var(def.active);
        let mat_block = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.set_cold_block(mat_block);
        self.builder.ins().brif(active, mat_block, &[], done, &[]);
        self.builder.switch_to_block(mat_block);
        let child_pair = self.materialize_fields(def.template_ptr, &def.fields, miss, Slot::get);
        let FieldSlot::Boxed(parent_slot) = vobj.fields.borrow()[def.field_idx] else {
            unreachable!("deferred field must stay boxed");
        };
        parent_slot.set(self.builder, child_pair);
        let zero = self.builder.ins().iconst(types::I8, 0);
        self.builder.def_var(def.active, zero);
        let undef = self.immediate(JsValue::undefined().jit_bits());
        for slot in def.fields.iter() {
            slot.set(self.builder, undef);
        }
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_growing_virtual(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        pc: u32,
        index: usize,
        src_class: u32,
        vobj: &VirtualObject,
        layout: &VirtualStateLayout,
        key: &PropertyKey,
        miss: Block,
    ) -> Pair {
        let mask = frame
            .virtual_op_states
            .get(&(op_index, src_class))
            .copied()
            .expect("growing virtual load must have state mask");
        let own_slot = vobj.slot_of(key);
        let mut own_states: Vec<usize> = Vec::new();
        let mut missing_states: Vec<usize> = Vec::new();
        let mut bits = mask;
        while bits != 0 {
            let s = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if own_slot.is_some() && layout.state_keys[s].contains(key) {
                own_states.push(s);
            } else {
                missing_states.push(s);
            }
        }
        let method = frame.methods.get(&pc);
        if missing_states.is_empty() {
            let slot_idx = own_slot.expect("own states require union slot");
            if let Some(method) = method {
                let no_target = self.word(0);
                self.builder.def_var(method.selector, no_target);
            }
            if vobj
                .deferred
                .as_ref()
                .is_some_and(|d| d.field_idx == slot_idx)
            {
                self.ensure_deferred_materialized(vobj, miss);
            }
            return vobj.fields.borrow()[slot_idx].get_pair(self.builder);
        }

        let ic = &frame.function.code().ic[index];
        let inherited_slots = ic.native_inherited_slots();
        let mut cached_missing: Vec<usize> = Vec::new();
        let mut has_uncached_missing = false;
        for &s in &missing_states {
            let shape_addr = layout.state_shape_addrs[s];
            if inherited_slots
                .iter()
                .any(|entry| entry.receiver_shape() == shape_addr)
            {
                cached_missing.push(s);
            } else {
                has_uncached_missing = true;
            }
        }

        if own_states.is_empty() {
            if cached_missing.len() == 1 && !has_uncached_missing {
                return self.load_virtual_inherited_for_shape(
                    frame.function,
                    index,
                    layout.state_shape_addrs[cached_missing[0]],
                    method,
                    miss,
                );
            }
            let cur_state = self.builder.use_var(layout.state_var);
            let done = self.builder.create_block();
            self.builder.append_block_param(done, WORD);
            for &s in &cached_missing {
                let hit = self.builder.create_block();
                let next = self.builder.create_block();
                let matches = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::Equal, cur_state, s as i64);
                self.builder.ins().brif(matches, hit, &[], next, &[]);
                self.builder.switch_to_block(hit);
                let val = self.load_virtual_inherited_for_shape(
                    frame.function,
                    index,
                    layout.state_shape_addrs[s],
                    method,
                    miss,
                );
                self.builder.ins().jump(done, &[val.bits.into()]);
                self.builder.switch_to_block(next);
            }
            self.builder.ins().jump(miss, &[]);
            self.builder.switch_to_block(done);
            return Pair::block_params(self.builder, done);
        }

        // Mixed own and missing states.
        if let Some(method) = method {
            let no_target = self.word(0);
            self.builder.def_var(method.selector, no_target);
        }
        let slot_idx = own_slot.expect("own states require union slot");
        let cur_state = self.builder.use_var(layout.state_var);
        let own_block = self.builder.create_block();
        let missing_block = self.builder.create_block();
        if cached_missing.is_empty() {
            self.builder.set_cold_block(missing_block);
        }
        let done = self.builder.create_block();
        self.builder.append_block_param(done, WORD);

        if missing_states.len() == 1 {
            let is_missing =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, cur_state, missing_states[0] as i64);
            self.builder
                .ins()
                .brif(is_missing, missing_block, &[], own_block, &[]);
        } else if own_states.len() == 1 {
            let is_own = self
                .builder
                .ins()
                .icmp_imm(IntCC::Equal, cur_state, own_states[0] as i64);
            self.builder
                .ins()
                .brif(is_own, own_block, &[], missing_block, &[]);
        } else {
            let own_mask = own_states.iter().fold(0u32, |m, &s| m | (1u32 << s));
            let one = self.builder.ins().iconst(types::I32, 1);
            let bit = self.builder.ins().ishl(one, cur_state);
            let is_own = self.builder.ins().band_imm(bit, i64::from(own_mask));
            self.builder
                .ins()
                .brif(is_own, own_block, &[], missing_block, &[]);
        }

        self.builder.switch_to_block(own_block);
        if vobj
            .deferred
            .as_ref()
            .is_some_and(|d| d.field_idx == slot_idx)
        {
            self.ensure_deferred_materialized(vobj, miss);
        }
        let own_val = vobj.fields.borrow()[slot_idx].get_pair(self.builder);
        self.builder.ins().jump(done, &[own_val.bits.into()]);

        self.builder.switch_to_block(missing_block);
        if cached_missing.len() == 1 && !has_uncached_missing {
            let val = self.load_virtual_inherited_for_shape(
                frame.function,
                index,
                layout.state_shape_addrs[cached_missing[0]],
                method,
                miss,
            );
            self.builder.ins().jump(done, &[val.bits.into()]);
        } else {
            for &s in &cached_missing {
                let hit = self.builder.create_block();
                let next = self.builder.create_block();
                let matches = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::Equal, cur_state, s as i64);
                self.builder.ins().brif(matches, hit, &[], next, &[]);
                self.builder.switch_to_block(hit);
                let val = self.load_virtual_inherited_for_shape(
                    frame.function,
                    index,
                    layout.state_shape_addrs[s],
                    method,
                    miss,
                );
                self.builder.ins().jump(done, &[val.bits.into()]);
                self.builder.switch_to_block(next);
            }
            self.builder.ins().jump(miss, &[]);
        }

        self.builder.switch_to_block(done);
        Pair::block_params(self.builder, done)
    }

    /// Materialize a fixed shape, passing small field lists in registers.
    pub(super) fn materialize_fields<T: Copy>(
        &mut self,
        template: usize,
        fields: &[T],
        miss: Block,
        load: impl Fn(T, &mut FunctionBuilder<'_>) -> Pair,
    ) -> Pair {
        self.materialize_fields_inner(template, fields, false, None, None, miss, load)
    }

    /// Materialize a fixed shape whose fields are known to be non-owning primitives when
    /// `all_primitive` is true, dispatching 2- and 3-field shapes to the primitive-only helpers.
    pub(super) fn materialize_fields_typed<T: Copy>(
        &mut self,
        template: usize,
        fields: &[T],
        all_primitive: bool,
        field_types: Option<&[KnownType]>,
        miss: Block,
        load: impl Fn(T, &mut FunctionBuilder<'_>) -> Pair,
    ) -> Pair {
        self.materialize_fields_inner(
            template,
            fields,
            all_primitive,
            field_types,
            None,
            miss,
            load,
        )
    }

    /// Emits an inline bump-pointer / bitmap nursery allocation for a fixed-shape
    /// ordinary object with `field_vals.len()` initial inline properties, falling
    /// back to the cold `slow_helper` on nursery refill, `MAX_ROOTS` exhaustion,
    /// `gc-stress`/null `fast_gc`, string/symbol/bigint fields, or `SlotRep` /
    /// `slot_shape` widening.
    #[cfg(not(feature = "trace"))]
    #[allow(clippy::too_many_arguments, clippy::similar_names)]
    pub(super) fn emit_inline_nursery_alloc<T: crate::object::NativeObject>(
        &mut self,
        tpl: &crate::object::JitInlineTemplate<T>,
        shape: Option<&SharedShape>,
        field_vals: &[Value],
        all_primitive: bool,
        field_types: Option<&[KnownType]>,
        skip_slot_rep_checks: bool,
        reusable: Option<Slot>,
        emit_slow: impl FnOnce(&mut Self) -> Value,
    ) -> Option<Value> {
        use crate::object::shape::shared_shape::SlotRep;

        #[derive(Clone, Copy)]
        enum SlotCheck {
            None,
            Bounds(u64, u64),
            ObjectShape {
                min_u: u64,
                span: u64,
                allow_null: bool,
                expected_shape: usize,
                need_bounds: bool,
            },
        }

        let n = field_vals.len();
        if n == 0 || n > 8 || tpl.inline_capacity() < n {
            return None;
        }

        let mut checks = [SlotCheck::None; 8];
        let mut non_string_indices = [false; 8];
        let mut any_non_string_check = false;

        if !skip_slot_rep_checks {
            let shared = shape?;
            let observed = shared.owning_slots() | shared.non_object_slots();
            let mask = (1u64 << n) - 1;
            if (observed & mask) != mask {
                return None;
            }

            for i in 0..n {
                let rep = shared.slot_rep(i as u32);
                let ty = field_types.and_then(|tys| tys.get(i).copied());
                match rep {
                    SlotRep::Any => {
                        checks[i] = SlotCheck::None;
                        let known_no_str = all_primitive
                            || ty.is_some_and(|t| {
                                t.is_non_owning()
                                    || t.is_static_string()
                                    || matches!(
                                        t,
                                        KnownType::Object
                                            | KnownType::ObjectShape(_)
                                            | KnownType::ObjectOrNull
                                            | KnownType::ObjectShapeOrNull(_)
                                    )
                            });
                        if !known_no_str {
                            non_string_indices[i] = true;
                            any_non_string_check = true;
                        }
                    }
                    SlotRep::Int32 | SlotRep::Number | SlotRep::Bool | SlotRep::NonOwning => {
                        let satisfied = ty.is_some_and(|t| match rep {
                            SlotRep::Int32 => matches!(t, KnownType::Int32),
                            SlotRep::Number => {
                                matches!(t, KnownType::Int32 | KnownType::Float | KnownType::Number)
                            }
                            SlotRep::Bool => matches!(t, KnownType::Bool),
                            SlotRep::NonOwning => t.is_non_owning(),
                            _ => false,
                        });
                        if !satisfied {
                            let (lo, hi) = rep.jit_signed_bounds();
                            let min_u = lo.cast_unsigned();
                            let span = hi.cast_unsigned().wrapping_sub(min_u);
                            checks[i] = SlotCheck::Bounds(min_u, span);
                        }
                    }
                    SlotRep::Object | SlotRep::ObjectOrNull => {
                        let raw_ss = shared.raw_slot_shape(i as u32);
                        if raw_ss == 0 {
                            // Shape not yet observed on this slot; let helper observe it first.
                            return None;
                        }
                        let expected_shape = if raw_ss == usize::MAX { 0 } else { raw_ss };
                        let allow_null = matches!(rep, SlotRep::ObjectOrNull);
                        let bounds_satisfied = ty.is_some_and(|t| match rep {
                            SlotRep::Object => {
                                matches!(t, KnownType::Object | KnownType::ObjectShape(_))
                            }
                            SlotRep::ObjectOrNull => matches!(
                                t,
                                KnownType::Object
                                    | KnownType::ObjectShape(_)
                                    | KnownType::ObjectOrNull
                                    | KnownType::ObjectShapeOrNull(_)
                            ),
                            _ => false,
                        });
                        let shape_satisfied = expected_shape == 0
                            || ty.is_some_and(|t| match t {
                                KnownType::ObjectShape(s) => {
                                    (s & (expected_shape | !Shape::JIT_INLINE_STORAGE_BIT))
                                        == expected_shape
                                }
                                KnownType::ObjectShapeOrNull(s) if allow_null => {
                                    (s & (expected_shape | !Shape::JIT_INLINE_STORAGE_BIT))
                                        == expected_shape
                                }
                                _ => false,
                            });
                        if bounds_satisfied && shape_satisfied {
                            checks[i] = SlotCheck::None;
                        } else if shape_satisfied {
                            let (lo, hi) = rep.jit_signed_bounds();
                            let min_u = lo.cast_unsigned();
                            let span = hi.cast_unsigned().wrapping_sub(min_u);
                            checks[i] = SlotCheck::Bounds(min_u, span);
                        } else {
                            let (lo, hi) = rep.jit_signed_bounds();
                            let min_u = lo.cast_unsigned();
                            let span = hi.cast_unsigned().wrapping_sub(min_u);
                            checks[i] = SlotCheck::ObjectShape {
                                min_u,
                                span,
                                allow_null,
                                expected_shape,
                                need_bounds: !bounds_satisfied,
                            };
                        }
                    }
                }
            }
        }

        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let done = self.builder.create_block();
        self.builder.append_block_param(done, WORD);

        // 1. Check no SlotRep::Any field is a Symbol / BigInt; strings are retained inline below.
        let mut candidate_max_val: Option<Value> = None;
        if any_non_string_check {
            for i in 0..n {
                if non_string_indices[i] {
                    candidate_max_val = Some(match candidate_max_val {
                        None => field_vals[i],
                        Some(prev) => self.builder.ins().smax(prev, field_vals[i]),
                    });
                }
            }
            if let Some(mv) = candidate_max_val {
                let is_sym_or_above = self.builder.ins().icmp_imm(
                    IntCC::SignedGreaterThanOrEqual,
                    mv,
                    JsValue::JIT_SYMBOL_TAG.cast_signed(),
                );
                self.check(is_sym_or_above, slow);
            }
        }

        // 2. Per-slot SlotRep bounds & object-shape checks.
        for i in 0..n {
            let val = field_vals[i];
            match checks[i] {
                SlotCheck::None => {}
                SlotCheck::Bounds(min_u, span) => {
                    let diff = self
                        .builder
                        .ins()
                        .iadd_imm(val, min_u.wrapping_neg().cast_signed());
                    let oob = self.builder.ins().icmp_imm(
                        IntCC::UnsignedGreaterThan,
                        diff,
                        span.cast_signed(),
                    );
                    self.check(oob, slow);
                }
                SlotCheck::ObjectShape {
                    min_u,
                    span,
                    allow_null,
                    expected_shape,
                    need_bounds,
                } => {
                    if need_bounds {
                        let diff = self
                            .builder
                            .ins()
                            .iadd_imm(val, min_u.wrapping_neg().cast_signed());
                        let oob = self.builder.ins().icmp_imm(
                            IntCC::UnsignedGreaterThan,
                            diff,
                            span.cast_signed(),
                        );
                        self.check(oob, slow);
                    }
                    let after_shape = if allow_null {
                        let check_blk = self.create_block();
                        let skip_blk = self.create_block();
                        let is_null = self.builder.ins().icmp_imm(
                            IntCC::Equal,
                            val,
                            JsValue::JIT_NULL_BITS.cast_signed(),
                        );
                        self.builder
                            .ins()
                            .brif(is_null, skip_blk, &[], check_blk, &[]);
                        self.builder.seal_block(check_blk);
                        self.builder.switch_to_block(check_blk);
                        Some(skip_blk)
                    } else {
                        None
                    };
                    let obj_ptr = self
                        .builder
                        .ins()
                        .band_imm(val, JsValue::JIT_POINTER_MASK.cast_signed());
                    let actual_shape = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        obj_ptr,
                        JsObject::JIT_SHAPE_OFFSET as i32,
                    );
                    let mask_bits = (expected_shape | !Shape::JIT_INLINE_STORAGE_BIT) as i64;
                    let masked = self.builder.ins().band_imm(actual_shape, mask_bits);
                    let mismatch =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::NotEqual, masked, expected_shape as i64);
                    self.check(mismatch, slow);
                    if let Some(skip_blk) = after_shape {
                        self.builder.ins().jump(skip_blk, &[]);
                        self.builder.seal_block(skip_blk);
                        self.builder.switch_to_block(skip_blk);
                    }
                }
            }
        }

        // A private instance can be refilled after the *same* SlotRep and
        // shape checks as a fresh allocation. Save only successfully rooted
        // inline instances. A slow allocation can have another layout.
        let reusable = reusable.filter(|_| all_primitive && !skip_slot_rep_checks);
        if let Some(saved) = reusable {
            let previous = saved.get(self.builder).bits;
            let allocate = self.builder.create_block();
            self.builder.set_cold_block(allocate);
            let refill = self.builder.create_block();
            let empty = self.builder.ins().icmp_imm(
                IntCC::Equal,
                previous,
                JsValue::undefined().jit_bits().cast_signed(),
            );
            self.builder.ins().brif(empty, allocate, &[], refill, &[]);
            self.builder.switch_to_block(refill);
            // Only the inline path below publishes a reusable pointer.
            // No JS operation can access this instance before its last trip.
            let object = self.verified_object_ptr(previous, true);
            for (index, &bits) in field_vals.iter().enumerate() {
                self.builder.ins().store(
                    MemFlags::trusted(),
                    bits,
                    object,
                    (JsObject::JIT_PAYLOAD_OFFSET + index * size_of::<u64>()) as i32,
                );
            }
            self.builder.ins().jump(done, &[previous.into()]);
            self.builder.switch_to_block(allocate);
        }

        // 3. Only a fresh allocation needs space in `ObjectRoots`.
        let obj_idx = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.objects,
            offset_of!(ObjectRoots, len) as i32,
        );
        let roots_full = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            obj_idx,
            crate::jit::baseline::optimizing::MAX_ROOTS as i64,
        );
        self.check(roots_full, slow);

        // 4. Load `fast_gc` pointer from `Activation` (invariant across activation).
        let fast_gc = self.builder.ins().load(
            WORD,
            MemFlags::trusted().with_readonly(),
            self.activation,
            offset_of!(Activation, fast_gc) as i32,
        );
        let gc_null = self.builder.ins().icmp_imm(IntCC::Equal, fast_gc, 0);
        self.check(gc_null, slow);

        // 5. Locate `BoaGc::arena::nursery_alloc[class]` and verify `head_size`.
        let class = tpl.class();
        let stride = (class * boa_gc::jit::BOX_ALIGNMENT) as i64;
        let alloc_off =
            (boa_gc::jit::NURSERY_ALLOC_OFFSET + class * boa_gc::jit::NURSERY_ALLOC_STRIDE) as i64;
        let alloc_ptr = self.builder.ins().iadd_imm(fast_gc, alloc_off);
        let head_size = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            alloc_ptr,
            boa_gc::jit::NURSERY_HEAD_SIZE_OFFSET as i32,
        );
        let wrong_head = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            head_size,
            crate::object::JitInlineTemplate::<T>::head_size() as i64,
        );
        self.check(wrong_head, slow);

        // 6. Pop a slot from bump nursery (`ptr < end`) or recycled bitmap (`bits != 0`).
        let ptr = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            alloc_ptr,
            boa_gc::jit::NURSERY_PTR_OFFSET as i32,
        );
        let end = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            alloc_ptr,
            boa_gc::jit::NURSERY_END_OFFSET as i32,
        );
        let is_bump = self.builder.ins().icmp(IntCC::UnsignedLessThan, ptr, end);

        let bump_blk = self.create_block();
        let init_blk = self.create_block();
        self.builder.append_block_param(init_blk, WORD);

        if class >= boa_gc::jit::BITMAP_MIN_CLASS {
            let bitmap_blk = self.create_block();
            self.builder
                .ins()
                .brif(is_bump, bump_blk, &[], bitmap_blk, &[]);
            self.builder.seal_block(bump_blk);
            self.builder.seal_block(bitmap_blk);

            self.builder.switch_to_block(bump_blk);
            let next_ptr = self.builder.ins().iadd_imm(ptr, stride);
            self.builder.ins().store(
                MemFlags::trusted(),
                next_ptr,
                alloc_ptr,
                boa_gc::jit::NURSERY_PTR_OFFSET as i32,
            );
            self.builder.ins().jump(init_blk, &[ptr.into()]);

            self.builder.switch_to_block(bitmap_blk);
            let bits = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                alloc_ptr,
                boa_gc::jit::NURSERY_BITS_OFFSET as i32,
            );
            let no_bits = self.builder.ins().icmp_imm(IntCC::Equal, bits, 0);
            self.check(no_bits, slow);
            let bit = self.builder.ins().ctz(bits);
            let bits_m1 = self.builder.ins().iadd_imm(bits, -1);
            let next_bits = self.builder.ins().band(bits, bits_m1);
            self.builder.ins().store(
                MemFlags::trusted(),
                next_bits,
                alloc_ptr,
                boa_gc::jit::NURSERY_BITS_OFFSET as i32,
            );
            let slot_off = if (stride as u64).is_power_of_two() {
                self.builder
                    .ins()
                    .ishl_imm(bit, i64::from(stride.trailing_zeros()))
            } else {
                self.builder.ins().imul_imm(bit, stride)
            };
            let bitmap_slot = self.builder.ins().iadd(ptr, slot_off);
            self.builder.ins().jump(init_blk, &[bitmap_slot.into()]);
        } else {
            self.builder.ins().brif(is_bump, bump_blk, &[], slow, &[]);
            self.builder.seal_block(bump_blk);

            self.builder.switch_to_block(bump_blk);
            let next_ptr = self.builder.ins().iadd_imm(ptr, stride);
            self.builder.ins().store(
                MemFlags::trusted(),
                next_ptr,
                alloc_ptr,
                boa_gc::jit::NURSERY_PTR_OFFSET as i32,
            );
            self.builder.ins().jump(init_blk, &[ptr.into()]);
        }

        // 7. Initialize template header, inline payload pointer, fields, and root slot.
        self.builder.seal_block(init_blk);
        self.builder.switch_to_block(init_blk);
        let slot = self.builder.block_params(init_blk)[0];
        let payload = self
            .builder
            .ins()
            .iadd_imm(slot, JsObject::JIT_PAYLOAD_OFFSET as i64);
        let words = tpl.words();
        // The template is immutable and retained by the compiled artifact.
        // Copy adjacent header words together, excluding the instance-specific
        // storage pointer. Neither the template nor a GC slot needs 16-byte
        // alignment, so only mark these accesses non-trapping.
        let source = self.word(words.as_ptr() as usize);
        let flags = MemFlags::new().with_notrap();
        let pointer = JsObject::JIT_STORAGE_DATA_OFFSET / size_of::<u64>();
        let mut index = 0;
        while index < words.len() {
            let offset = (index * size_of::<u64>()) as i32;
            let value = if index == pointer {
                index += 1;
                payload
            } else if index + 1 < words.len() && index + 1 != pointer {
                index += 2;
                self.builder
                    .ins()
                    .load(types::I64X2, flags.with_readonly(), source, offset)
            } else {
                let word = self.word(words[index] as usize);
                index += 1;
                word
            };
            self.builder.ins().store(flags, value, slot, offset);
        }
        for (i, &val) in field_vals.iter().enumerate() {
            let off = (JsObject::JIT_PAYLOAD_OFFSET + i * size_of::<u64>()) as i32;
            self.builder
                .ins()
                .store(MemFlags::trusted(), val, slot, off);
        }
        if let Some(mv) = candidate_max_val {
            let has_str = self.builder.ins().icmp_imm(
                IntCC::SignedGreaterThanOrEqual,
                mv,
                JsValue::JIT_STRING_TAG.cast_signed(),
            );
            let retain_blk = self.create_block();
            let after_retain = self.create_block();
            self.builder
                .ins()
                .brif(has_str, retain_blk, &[], after_retain, &[]);
            self.builder.seal_block(retain_blk);
            self.builder.switch_to_block(retain_blk);
            let has_heap = self.builder.declare_var(types::I8);
            let zero_i8 = self.builder.ins().iconst(types::I8, 0);
            let one_i8 = self.builder.ins().iconst(types::I8, 1);
            self.builder.def_var(has_heap, zero_i8);
            for i in 0..n {
                if !non_string_indices[i] {
                    continue;
                }
                let val = field_vals[i];
                let is_str = self.builder.ins().icmp_imm(
                    IntCC::SignedGreaterThanOrEqual,
                    val,
                    JsValue::JIT_STRING_TAG.cast_signed(),
                );
                let str_blk = self.create_block();
                let next_blk = self.create_block();
                self.builder.ins().brif(is_str, str_blk, &[], next_blk, &[]);
                self.builder.seal_block(str_blk);
                self.builder.switch_to_block(str_blk);
                let sptr = self
                    .builder
                    .ins()
                    .band_imm(val, JsValue::JIT_POINTER_MASK.cast_signed());
                let shdr = self.builder.ins().load(WORD, MemFlags::trusted(), sptr, 0);
                let is_static = self
                    .builder
                    .ins()
                    .band_imm(shdr, JsString::JIT_STATIC_FLAG.cast_signed());
                let inc_blk = self.create_block();
                self.builder.set_cold_block(inc_blk);
                self.builder
                    .ins()
                    .brif(is_static, next_blk, &[], inc_blk, &[]);
                self.builder.seal_block(inc_blk);
                self.builder.switch_to_block(inc_blk);
                let rc = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    sptr,
                    JsString::JIT_REFCOUNT_OFFSET as i32,
                );
                let next_rc = self.builder.ins().iadd_imm(rc, 1);
                let rc_overflow = self.builder.ins().icmp_imm(IntCC::Equal, next_rc, 0);
                self.check(rc_overflow, slow);
                self.builder.ins().store(
                    MemFlags::trusted(),
                    next_rc,
                    sptr,
                    JsString::JIT_REFCOUNT_OFFSET as i32,
                );
                self.builder.def_var(has_heap, one_i8);
                self.builder.ins().jump(next_blk, &[]);
                self.builder.seal_block(next_blk);
                self.builder.switch_to_block(next_blk);
            }
            let any_heap = self.builder.use_var(has_heap);
            let mark_blk = self.create_block();
            self.builder.set_cold_block(mark_blk);
            self.builder
                .ins()
                .brif(any_heap, mark_blk, &[], after_retain, &[]);
            self.builder.seal_block(mark_blk);
            self.builder.switch_to_block(mark_blk);
            // Inline `mark_object_storage_non_gc_owned` + `Arena::mark_nursery_non_trivial`
            // without a C call or register spills. `tpl` always sets `IN_UNCOUNTED_LIST_BIT`.
            debug_assert_ne!(
                (words[0] as u32) & boa_gc::jit::IN_UNCOUNTED_LIST_BIT,
                0,
                "JitInlineTemplate must set IN_UNCOUNTED_LIST_BIT"
            );
            let cap = self.builder.ins().load(
                types::I32,
                MemFlags::trusted(),
                slot,
                JsObject::JIT_STORAGE_CAPACITY_OFFSET as i32,
            );
            let cap_marked = self
                .builder
                .ins()
                .bor_imm(cap, i64::from(ObjectStorage::JIT_HAS_NON_GC_OWNED_TAG));
            self.builder.ins().store(
                MemFlags::trusted(),
                cap_marked,
                slot,
                JsObject::JIT_STORAGE_CAPACITY_OFFSET as i32,
            );
            let hdr_rc = self.builder.ins().load(
                types::I32,
                MemFlags::trusted(),
                slot,
                boa_gc::jit::GC_HEADER_REF_COUNT_OFFSET as i32,
            );
            let clear_mask = !(boa_gc::jit::TRIVIAL_DROP_BIT | boa_gc::jit::LEAF_TRACE_BIT);
            let hdr_cleared = self.builder.ins().band_imm(hdr_rc, i64::from(clear_mask));
            self.builder.ins().store(
                MemFlags::trusted(),
                hdr_cleared,
                slot,
                boa_gc::jit::GC_HEADER_REF_COUNT_OFFSET as i32,
            );
            let page_mask = !(boa_gc::jit::PAGE_SIZE - 1);
            let page = self.builder.ins().band_imm(slot, page_mask as i64);
            if class >= boa_gc::jit::BITMAP_MIN_CLASS {
                let page_off = self
                    .builder
                    .ins()
                    .band_imm(slot, (boa_gc::jit::PAGE_SIZE - 1) as i64);
                let slot_off = self
                    .builder
                    .ins()
                    .iadd_imm(page_off, -(boa_gc::jit::PAGE_FIRST_SLOT as i64));
                let recip = i64::from(boa_gc::jit::slot_recip(class));
                let prod = self.builder.ins().imul_imm(slot_off, recip);
                let idx = self
                    .builder
                    .ins()
                    .ushr_imm(prod, i64::from(boa_gc::jit::SLOT_RECIP_SHIFT));
                let word_idx = self.builder.ins().ushr_imm(idx, 6);
                let word_byte_off = self.builder.ins().ishl_imm(word_idx, 3);
                let bits_base = self
                    .builder
                    .ins()
                    .iadd_imm(page, boa_gc::jit::PAGE_NON_TRIVIAL_DROP_BITS_OFFSET as i64);
                let word_addr = self.builder.ins().iadd(bits_base, word_byte_off);
                let bit_idx = self.builder.ins().band_imm(idx, 63);
                let one_word = self.word(1);
                let bit_mask = self.builder.ins().ishl(one_word, bit_idx);
                let old_bits = self
                    .builder
                    .ins()
                    .load(WORD, MemFlags::trusted(), word_addr, 0);
                let new_bits = self.builder.ins().bor(old_bits, bit_mask);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), new_bits, word_addr, 0);
            }
            self.builder.ins().store(
                MemFlags::trusted(),
                one_i8,
                page,
                boa_gc::jit::PAGE_HAS_NON_TRIVIAL_DROP_OFFSET as i32,
            );
            self.builder.ins().jump(after_retain, &[]);
            self.builder.seal_block(after_retain);
            self.builder.switch_to_block(after_retain);
        }
        let obj_bits = self
            .builder
            .ins()
            .bor_imm(slot, JsValue::JIT_FIRST_POINTER_TAG.cast_signed());
        let slots_base = self
            .builder
            .ins()
            .iadd_imm(self.objects, offset_of!(ObjectRoots, slots) as i64);
        let root_off = self.builder.ins().ishl_imm(obj_idx, 3);
        let root_addr = self.builder.ins().iadd(slots_base, root_off);
        self.builder
            .ins()
            .store(MemFlags::trusted(), obj_bits, root_addr, 0);
        let next_idx = self.builder.ins().iadd_imm(obj_idx, 1);
        self.builder.ins().store(
            MemFlags::trusted(),
            next_idx,
            self.objects,
            offset_of!(ObjectRoots, len) as i32,
        );
        self.object_roots_emitted = self.object_roots_emitted.wrapping_add(1);
        if let Some(saved) = reusable {
            saved.set(self.builder, Pair { bits: obj_bits });
        }
        self.builder.ins().jump(done, &[obj_bits.into()]);

        // 8. Cold fallback helper.
        self.builder.seal_block(slow);
        self.builder.switch_to_block(slow);
        let slow_bits = emit_slow(self);
        self.builder.ins().jump(done, &[slow_bits.into()]);

        self.builder.seal_block(done);
        self.builder.switch_to_block(done);
        Some(self.builder.block_params(done)[0])
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn materialize_fields_inner<T: Copy>(
        &mut self,
        template_addr: usize,
        fields: &[T],
        all_primitive: bool,
        field_types: Option<&[KnownType]>,
        #[cfg_attr(feature = "trace", allow(unused_variables))] reusable: Option<Slot>,
        miss: Block,
        load: impl Fn(T, &mut FunctionBuilder<'_>) -> Pair,
    ) -> Pair {
        // SAFETY: `template_addr` points to a boxed `MaterializeTemplate` owned by
        // the artifact dependencies for the duration of compilation.
        let template_ref = unsafe { &*(template_addr as *const MaterializeTemplate) };
        let template_shape = template_ref.final_shape.with_shared(Clone::clone);
        let has_slack = template_ref
            .inline_alloc
            .as_ref()
            .is_some_and(|tpl| tpl.inline_capacity() != fields.len());
        let template = self.word(template_addr);
        let bits = match *fields {
            [a] => {
                let a = load(a, self.builder).bits;
                #[cfg(not(feature = "trace"))]
                let inlined = template_ref.inline_alloc.as_ref().and_then(|tpl| {
                    self.emit_inline_nursery_alloc(
                        tpl,
                        template_shape.as_ref(),
                        &[a],
                        all_primitive,
                        field_types,
                        false,
                        reusable,
                        |this| {
                            this.helper(
                                this.signatures.construct_receiver,
                                materialize_live_virtual_object_1 as *const () as usize,
                                &[this.activation, template, a],
                            )
                        },
                    )
                });
                #[cfg(feature = "trace")]
                let inlined: Option<Value> = None;
                inlined.unwrap_or_else(|| {
                    self.helper(
                        self.signatures.construct_receiver,
                        materialize_live_virtual_object_1 as *const () as usize,
                        &[self.activation, template, a],
                    )
                })
            }
            [a, b] => {
                let a = load(a, self.builder).bits;
                let b = load(b, self.builder).bits;
                let exact_any_2 = !all_primitive
                    && !has_slack
                    && template_ref
                        .inline_alloc
                        .as_ref()
                        .is_some_and(crate::object::JitInlineTemplate::matches_exact_slots::<2>)
                    && template_shape.as_ref().is_some_and(|s| {
                        use crate::object::shape::shared_shape::SlotRep;
                        let observed = s.owning_slots() | s.non_object_slots();
                        (observed & 0b11) == 0b11
                            && s.slot_rep(0) == SlotRep::Any
                            && s.slot_rep(1) == SlotRep::Any
                    });
                let helper = if exact_any_2 {
                    materialize_live_virtual_object_2_any as *const () as usize
                } else {
                    match (all_primitive, has_slack) {
                        (true, false) => {
                            materialize_live_virtual_object_2_prim as *const () as usize
                        }
                        (true, true) => {
                            materialize_live_virtual_object_2_prim_slack as *const () as usize
                        }
                        (false, false) => materialize_live_virtual_object_2 as *const () as usize,
                        (false, true) => {
                            materialize_live_virtual_object_2_slack as *const () as usize
                        }
                    }
                };
                #[cfg(not(feature = "trace"))]
                let inlined = template_ref.inline_alloc.as_ref().and_then(|tpl| {
                    self.emit_inline_nursery_alloc(
                        tpl,
                        template_shape.as_ref(),
                        &[a, b],
                        all_primitive,
                        field_types,
                        false,
                        reusable,
                        |this| {
                            this.helper(
                                this.signatures.read,
                                helper,
                                &[this.activation, template, a, b],
                            )
                        },
                    )
                });
                #[cfg(feature = "trace")]
                let inlined: Option<Value> = None;
                inlined.unwrap_or_else(|| {
                    self.helper(
                        self.signatures.read,
                        helper,
                        &[self.activation, template, a, b],
                    )
                })
            }
            [a, b, c] => {
                let a = load(a, self.builder).bits;
                let b = load(b, self.builder).bits;
                let c = load(c, self.builder).bits;
                let helper = if all_primitive {
                    materialize_live_virtual_object_3_prim as *const () as usize
                } else {
                    materialize_live_virtual_object_3 as *const () as usize
                };
                #[cfg(not(feature = "trace"))]
                let inlined = template_ref.inline_alloc.as_ref().and_then(|tpl| {
                    self.emit_inline_nursery_alloc(
                        tpl,
                        template_shape.as_ref(),
                        &[a, b, c],
                        all_primitive,
                        field_types,
                        false,
                        reusable,
                        |this| {
                            this.helper(
                                this.signatures.fetch_captured_batch,
                                helper,
                                &[this.activation, template, a, b, c],
                            )
                        },
                    )
                });
                #[cfg(feature = "trace")]
                let inlined: Option<Value> = None;
                inlined.unwrap_or_else(|| {
                    self.helper(
                        self.signatures.fetch_captured_batch,
                        helper,
                        &[self.activation, template, a, b, c],
                    )
                })
            }
            _ => {
                #[cfg(not(feature = "trace"))]
                let inlined = if fields.len() <= 8
                    && let Some(tpl) = template_ref.inline_alloc.as_ref()
                {
                    let loaded_vals: Vec<Value> =
                        fields.iter().map(|&f| load(f, self.builder).bits).collect();
                    self.emit_inline_nursery_alloc(
                        tpl,
                        template_shape.as_ref(),
                        &loaded_vals,
                        all_primitive,
                        field_types,
                        false,
                        reusable,
                        |this| {
                            let values = this.spill_borrowed_values(fields, &load);
                            let count = this.word(fields.len());
                            this.helper(
                                this.signatures.read,
                                materialize_live_virtual_object as *const () as usize,
                                &[this.activation, template, values, count],
                            )
                        },
                    )
                } else {
                    None
                };
                #[cfg(feature = "trace")]
                let inlined: Option<Value> = None;
                inlined.unwrap_or_else(|| {
                    let values = self.spill_borrowed_values(fields, load);
                    let count = self.word(fields.len());
                    self.helper(
                        self.signatures.read,
                        materialize_live_virtual_object as *const () as usize,
                        &[self.activation, template, values, count],
                    )
                })
            }
        };
        self.require_nonzero(bits, miss);
        if let Some(tys) = field_types {
            self.mark_field_rep_dirty_shape_if_widening(template_shape, tys);
        } else {
            self.mark_field_rep_dirty_shape(template_shape);
        }
        Pair { bits }
    }

    pub(super) fn emit_materialize_live_virtual(
        &mut self,
        vobj: &VirtualObject,
        miss: Block,
    ) -> Pair {
        self.ensure_deferred_materialized(vobj, miss);
        let vfields: Vec<FieldSlot> = vobj.fields.borrow().iter().copied().collect();
        let pair = if let Some(ref layout) = vobj.states {
            let state_val = self.builder.use_var(layout.state_var);
            #[cfg(not(feature = "trace"))]
            let inline_bits = {
                // SAFETY: `layout.table_ptr` points to a `VirtualStateTable` pinned inside
                // `self.dependencies.virtual_state_tables` for the lifetime of this function.
                let table = unsafe { &*(layout.table_ptr as *const VirtualStateTable) };
                let eligible = table.entries.len() <= 6
                    && table
                        .entries
                        .iter()
                        .any(|e| e.inline_alloc.is_some() && !e.slot_order.is_empty());
                if eligible {
                    let field_tys: Vec<KnownType> = vobj.field_types.borrow().to_vec();
                    let table_word = self.word(layout.table_ptr);
                    let done = self.create_block();
                    self.builder.append_block_param(done, WORD);
                    let slow_state = self.builder.create_block();
                    self.builder.set_cold_block(slow_state);
                    let mut next_check = None;
                    let mut any_inline = false;
                    for (s_idx, entry) in table.entries.iter().enumerate() {
                        let Some(tpl) = entry.inline_alloc.as_ref() else {
                            continue;
                        };
                        let Some(shared) = entry.final_shape.to_shared() else {
                            continue;
                        };
                        let n = entry.slot_order.len();
                        if n == 0 || n > 8 || tpl.inline_capacity() < n {
                            continue;
                        }
                        if (shared.owning_slots() | shared.non_object_slots()) & ((1u64 << n) - 1)
                            != ((1u64 << n) - 1)
                        {
                            continue;
                        }
                        if let Some(prev_next) = next_check.take() {
                            self.builder.switch_to_block(prev_next);
                        }
                        let hit = self.create_block();
                        let miss_state = self.create_block();
                        let matches =
                            self.builder
                                .ins()
                                .icmp_imm(IntCC::Equal, state_val, s_idx as i64);
                        self.builder.ins().brif(matches, hit, &[], miss_state, &[]);
                        self.builder.switch_to_block(hit);
                        let ordered_vals: Vec<Value> = entry
                            .slot_order
                            .iter()
                            .map(|&src| vfields[src].get_pair(self.builder).bits)
                            .collect();
                        let ordered_tys: Vec<KnownType> = entry
                            .slot_order
                            .iter()
                            .map(|&src| field_tys.get(src).copied().unwrap_or(KnownType::Any))
                            .collect();
                        let all_prim = entry
                            .slot_order
                            .iter()
                            .all(|&src| matches!(vfields[src], FieldSlot::F64(_)));
                        if let Some(bits) = self.emit_inline_nursery_alloc(
                            tpl,
                            Some(&shared),
                            &ordered_vals,
                            all_prim,
                            Some(&ordered_tys),
                            false,
                            None,
                            |this| {
                                let values_ptr =
                                    this.spill_borrowed_values(&vfields, FieldSlot::get_pair);
                                let state_word = this.builder.ins().uextend(WORD, state_val);
                                this.helper(
                                    this.signatures.read,
                                    materialize_live_virtual_object_state as *const () as usize,
                                    &[this.activation, table_word, state_word, values_ptr],
                                )
                            },
                        ) {
                            any_inline = true;
                            self.builder.ins().jump(done, &[bits.into()]);
                        } else {
                            self.builder.ins().jump(slow_state, &[]);
                        }
                        next_check = Some(miss_state);
                    }
                    if let Some(last_miss) = next_check {
                        self.builder.switch_to_block(last_miss);
                    }
                    self.builder.ins().jump(slow_state, &[]);
                    self.builder.switch_to_block(slow_state);
                    let slow_bits = self.with_cold(|this| {
                        let values_ptr = this.spill_borrowed_values(&vfields, FieldSlot::get_pair);
                        let state_word = this.builder.ins().uextend(WORD, state_val);
                        this.helper(
                            this.signatures.read,
                            materialize_live_virtual_object_state as *const () as usize,
                            &[this.activation, table_word, state_word, values_ptr],
                        )
                    });
                    self.builder.ins().jump(done, &[slow_bits.into()]);
                    self.builder.switch_to_block(done);
                    let bits = self.builder.block_params(done)[0];
                    self.require_nonzero(bits, miss);
                    let _ = any_inline;
                    Some(Pair { bits })
                } else {
                    None
                }
            };
            #[cfg(feature = "trace")]
            let inline_bits: Option<Pair> = None;
            let pair = if let Some(pair) = inline_bits {
                pair
            } else {
                let values_ptr = self.spill_borrowed_values(&vfields, FieldSlot::get_pair);
                let table_word = self.word(layout.table_ptr);
                let state_word = self.builder.ins().uextend(WORD, state_val);
                let bits = self.helper(
                    self.signatures.read,
                    materialize_live_virtual_object_state as *const () as usize,
                    &[self.activation, table_word, state_word, values_ptr],
                );
                self.require_nonzero(bits, miss);
                Pair { bits }
            };
            // SAFETY: `layout.table_ptr` points to a `VirtualStateTable` pinned inside
            // `self.dependencies.virtual_state_tables` for the lifetime of this function.
            let table = unsafe { &*(layout.table_ptr as *const VirtualStateTable) };
            for entry in &table.entries {
                self.mark_field_rep_dirty_shape(entry.final_shape.with_shared(Clone::clone));
            }
            pair
        } else {
            let all_primitive = vfields.iter().all(|f| matches!(f, FieldSlot::F64(_)));
            self.materialize_fields_inner(
                vobj.template_ptr,
                &vfields,
                all_primitive,
                None,
                None,
                miss,
                FieldSlot::get_pair,
            )
        };
        self.event(12);
        pair
    }

    pub(super) fn emit_edge_actions(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        succ_pc: u32,
        miss: Block,
    ) {
        enum CopyVal {
            Pair(Pair),
            F64(Value),
        }

        let Some(actions) = frame.virtual_edges.get(&(op_index, succ_pc)) else {
            return;
        };
        // 1. Materialize all merge-loss virtuals before mutating any slots or
        //    virtual fields, deduplicating by `vobj.id` to preserve `===`.
        let mut materialized_ids: FxHashMap<u32, Pair> = FxHashMap::default();
        let mut mat_writes: Vec<(usize, Pair)> = Vec::new();
        for action in actions {
            if let &VirtualEdgeAction::Materialize { src, loc } = action {
                let vobj = frame
                    .virtual_of(src)
                    .expect("materialized edge source must be virtual");
                let pair = if let Some(&existing) = materialized_ids.get(&vobj.id) {
                    existing
                } else {
                    let pair = self.emit_materialize_live_virtual(vobj, miss);
                    materialized_ids.insert(vobj.id, pair);
                    pair
                };
                mat_writes.push((loc, pair));
            }
        }
        // 2. Read all `Copy` source fields, deferred children, and state vars
        //    before writing destinations (parallel-copy semantics).
        let mut copy_reads = Vec::new();
        for action in actions {
            if let &VirtualEdgeAction::Copy { src, dst } = action {
                let src_vobj = frame
                    .virtual_of(src)
                    .expect("copy edge source must be virtual");
                let dst_vobj = frame
                    .virtual_of(dst)
                    .expect("copy edge destination must be virtual");
                let src_fields = src_vobj.fields.borrow();
                debug_assert_eq!(src_fields.len(), dst_vobj.fields.borrow().len());
                let values: Vec<CopyVal> = src_fields
                    .iter()
                    .map(|slot| match *slot {
                        FieldSlot::Boxed(s) => CopyVal::Pair(s.get(self.builder)),
                        FieldSlot::F64(v) => CopyVal::F64(self.builder.use_var(v)),
                    })
                    .collect();
                let deferred_read = match (&src_vobj.deferred, &dst_vobj.deferred) {
                    (Some(sdef), Some(ddef)) => {
                        debug_assert_eq!(sdef.fields.len(), ddef.fields.len());
                        let active = self.builder.use_var(sdef.active);
                        let def_vals: Vec<Pair> = sdef
                            .fields
                            .iter()
                            .map(|slot| slot.get(self.builder))
                            .collect();
                        Some((active, def_vals))
                    }
                    _ => None,
                };
                let state_read = match (&src_vobj.states, &dst_vobj.states) {
                    (Some(sl), Some(_)) => Some(self.builder.use_var(sl.state_var)),
                    _ => None,
                };
                copy_reads.push((dst_vobj, values, deferred_read, state_read));
            }
        }
        // 3. Store materialized boxed values into destination locations.
        let reg_count = frame.registers.len();
        for (loc, pair) in mat_writes {
            if loc < reg_count {
                frame.registers[loc].set_pair(self.builder, pair);
            } else if loc == ACCUMULATOR_LOCATION {
                frame.accumulator.set(self.builder, pair);
            } else {
                frame.operands[loc - MAX_REGISTERS].set(self.builder, pair);
            }
        }
        // 4. Write all parallel virtual copies.
        for (dst_vobj, values, deferred_read, state_read) in copy_reads {
            let dst_fields: Vec<FieldSlot> = dst_vobj.fields.borrow().iter().copied().collect();
            for (slot, val) in dst_fields.into_iter().zip(values) {
                match (slot, val) {
                    (FieldSlot::Boxed(d), CopyVal::Pair(p)) => d.set(self.builder, p),
                    (FieldSlot::Boxed(d), CopyVal::F64(v)) => {
                        let bits = self.float_bits(v);
                        d.set(self.builder, Pair { bits });
                    }
                    (FieldSlot::F64(d), CopyVal::F64(v)) => self.builder.def_var(d, v),
                    (FieldSlot::F64(d), CopyVal::Pair(p)) => {
                        let v = self.number_unchecked(p);
                        self.builder.def_var(d, v);
                    }
                }
            }
            if let (Some(ddef), Some((active, def_vals))) = (&dst_vobj.deferred, deferred_read) {
                self.builder.def_var(ddef.active, active);
                for (slot, pair) in ddef.fields.iter().zip(def_vals) {
                    slot.set(self.builder, pair);
                }
            }
            if let (Some(dl), Some(state_val)) = (&dst_vobj.states, state_read) {
                self.builder.def_var(dl.state_var, state_val);
            }
        }
        if frame.construct_miss.is_none() {
            self.flush_field_rep_dirty(frame.misses[&succ_pc]);
            self.flush_const_deps_dirty(frame.misses[&succ_pc]);
        }
    }
}
