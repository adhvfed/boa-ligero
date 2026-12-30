//! Loose and strict equality.

use super::*;

#[inline]
fn is_interned_string_bits(bits: u64) -> bool {
    if (bits & JsValue::JIT_KIND_MASK) != JsValue::JIT_STRING_TAG {
        return false;
    }
    let ptr = (bits & JsValue::JIT_POINTER_MASK) as *const u64;
    // SAFETY: `KnownType::Const` holds a live JIT-pinned `JsValue` word whose
    // `JsString` allocation begins with `StringHeader`.
    !ptr.is_null() && (unsafe { *ptr } & JsString::JIT_INTERNED_FLAG) != 0
}

impl Emitter<'_, '_> {
    fn emit_interned_const_string_eq_branch(
        &mut self,
        other_bits: Value,
        const_bits: u64,
        mode: Equality,
        eq_block: Block,
        neq_block: Block,
        miss: Block,
    ) {
        let same_word = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, other_bits, const_bits as i64);
        let check_str = self.create_block();
        self.builder
            .ins()
            .brif(same_word, eq_block, &[], check_str, &[]);

        self.builder.switch_to_block(check_str);
        let other_tag = self.tag(other_bits);
        let is_str =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, other_tag, jit_tag(JsValue::JIT_STRING_TAG));
        let check_hdr = self.create_block();
        self.builder
            .ins()
            .brif(is_str, check_hdr, &[], neq_block, &[]);

        self.builder.switch_to_block(check_hdr);
        let other_ptr = self
            .builder
            .ins()
            .band_imm(other_bits, JsValue::JIT_POINTER_MASK as i64);
        let other_hdr = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), other_ptr, 0);
        let is_interned = self
            .builder
            .ins()
            .band_imm(other_hdr, JsString::JIT_INTERNED_FLAG as i64);
        let non_interned = self.builder.create_block();
        self.builder.set_cold_block(non_interned);
        self.builder
            .ins()
            .brif(is_interned, neq_block, &[], non_interned, &[]);

        self.builder.switch_to_block(non_interned);
        self.with_cold(|this| {
            let const_val = this.builder.ins().iconst(WORD, const_bits as i64);
            let joined = this.builder.create_block();
            this.builder.append_block_param(joined, types::I8);
            let slow = this.builder.create_block();
            this.builder.set_cold_block(slow);
            this.emit_distinct_string_eq(other_bits, const_val, joined, slow);

            this.builder.switch_to_block(slow);
            let helper_res = this.equality_helper(
                Pair { bits: other_bits },
                Pair { bits: const_val },
                mode,
                miss,
            );
            this.builder.ins().jump(joined, &[helper_res.into()]);

            this.builder.switch_to_block(joined);
            let res = this.builder.block_params(joined)[0];
            this.builder.ins().brif(res, eq_block, &[], neq_block, &[]);
        });
    }

    fn resolve_eq_operand(
        &mut self,
        slot: RegSlot,
        ty: KnownType,
        alias: u32,
    ) -> (Option<EqOperand>, KnownType) {
        if let Some(bits) = ty.as_const_bits() {
            return (Some(EqOperand::ConstBits(bits)), ty);
        }
        if matches!(slot, RegSlot::Boxed(_)) {
            let bits = slot.get_pair(self.builder).bits;
            if let cranelift_codegen::ir::ValueDef::Result(inst, 0) =
                self.builder.func.dfg.value_def(bits)
                && let cranelift_codegen::ir::InstructionData::UnaryImm {
                    opcode: cranelift_codegen::ir::Opcode::Iconst,
                    imm,
                } = self.builder.func.dfg.insts[inst]
            {
                let const_bits = imm.bits() as u64;
                let refined_ty = if ty == KnownType::TypeName {
                    ty
                } else {
                    KnownType::Const(const_bits)
                };
                return (Some(EqOperand::ConstBits(const_bits)), refined_ty);
            }
            if alias != 0 {
                return (Some(EqOperand::Alias(alias)), ty);
            }
            return (Some(EqOperand::Ssa(bits)), ty);
        }
        (None, ty)
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_eq_key(
        &mut self,
        left_slot: RegSlot,
        left_ty: KnownType,
        left_alias: u32,
        right_slot: RegSlot,
        right_ty: KnownType,
        right_alias: u32,
        mode: Equality,
    ) -> (Option<EqKey>, KnownType, KnownType) {
        let (lhs, left_ty) = self.resolve_eq_operand(left_slot, left_ty, left_alias);
        let (rhs, right_ty) = self.resolve_eq_operand(right_slot, right_ty, right_alias);
        let key = if matches!(mode, Equality::Strict | Equality::Loose)
            && let (Some(a), Some(b)) = (lhs, rhs)
            && !(matches!(a, EqOperand::ConstBits(_)) && matches!(b, EqOperand::ConstBits(_)))
        {
            Some(canonical_eq_key(a, b, mode))
        } else {
            None
        };
        (key, left_ty, right_ty)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn equality_typed(
        &mut self,
        left_slot: RegSlot,
        left_ty: KnownType,
        left_alias: u32,
        right_slot: RegSlot,
        right_ty: KnownType,
        right_alias: u32,
        mode: Equality,
        invert: bool,
        miss: Block,
    ) -> Value {
        let int_cc = if invert {
            IntCC::NotEqual
        } else {
            IntCC::Equal
        };
        let (eq_key, left_ty, right_ty) = self.resolve_eq_key(
            left_slot,
            left_ty,
            left_alias,
            right_slot,
            right_ty,
            right_alias,
            mode,
        );
        if let Some(key) = eq_key {
            if let Some(&known) = self.value_knowledge.eq.get(&key) {
                return match known.ssa {
                    None => self
                        .builder
                        .ins()
                        .iconst(types::I8, i64::from(known.flag ^ invert)),
                    Some(val) => {
                        if known.flag == invert {
                            val
                        } else {
                            self.builder.ins().bxor_imm(val, 1)
                        }
                    }
                };
            }
            if let (EqOperand::Ssa(bits), EqOperand::ConstBits(const_bits)) = (key.0, key.1)
                && let Some(k) = KnownType::Const(const_bits).as_const_i32()
                && let Some(&i32_val) = self.value_knowledge.int32.get(&bits)
            {
                let res = self.builder.ins().icmp_imm(int_cc, i32_val, i64::from(k));
                self.value_knowledge
                    .eq
                    .insert(key, KnownBool::ssa(res, invert));
                return res;
            }
            let res = self.equality_typed_uncached(
                left_slot, left_ty, right_slot, right_ty, mode, invert, miss,
            );
            self.value_knowledge
                .eq
                .insert(key, KnownBool::ssa(res, invert));
            return res;
        }
        self.equality_typed_uncached(left_slot, left_ty, right_slot, right_ty, mode, invert, miss)
    }

    #[allow(clippy::too_many_arguments)]
    fn equality_typed_uncached(
        &mut self,
        left_slot: RegSlot,
        left_ty: KnownType,
        right_slot: RegSlot,
        right_ty: KnownType,
        mode: Equality,
        invert: bool,
        miss: Block,
    ) -> Value {
        let int_cc = if invert {
            IntCC::NotEqual
        } else {
            IntCC::Equal
        };
        if left_ty.is_int32() && right_ty.is_int32() {
            let left = self.read_i32(left_slot, left_ty, miss);
            let right = self.read_i32(right_slot, right_ty, miss);
            return self.builder.ins().icmp(int_cc, left, right);
        }
        if left_ty.is_bool() && right_ty.is_bool() {
            let left = self.read_bool_truth(left_slot, left_ty);
            let right = self.read_bool_truth(right_slot, right_ty);
            return self.builder.ins().icmp(int_cc, left, right);
        }
        if left_ty == KnownType::TypeName && right_ty == KnownType::TypeName {
            let left = left_slot.get_pair(self.builder);
            let right = right_slot.get_pair(self.builder);
            return self.builder.ins().icmp(int_cc, left.bits, right.bits);
        }
        if !matches!(mode, Equality::Value) && left_ty.is_number() && right_ty.is_number() {
            let float_cc = if invert {
                FloatCC::NotEqual
            } else {
                FloatCC::Equal
            };
            if left_ty.is_float() || right_ty.is_float() {
                let left = self.read_f64(left_slot, left_ty, miss);
                let right = self.read_f64(right_slot, right_ty, miss);
                return self.builder.ins().fcmp(float_cc, left, right);
            }
            // At least one operand is `KnownType::Number` (dynamically Int32 or
            // Float64) and neither is statically Float. Keep Int32 on the fast
            // path and put Float64 in a cold block, matching `arithmetic.rs`.
            let float = self.builder.create_block();
            self.builder.set_cold_block(float);
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, types::I8);
            let left = self.read_i32(left_slot, left_ty, float);
            let right = self.read_i32(right_slot, right_ty, float);
            let result = self.builder.ins().icmp(int_cc, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
            self.builder.switch_to_block(float);
            self.with_cold(|this| {
                let left =
                    this.read_f64_after_int32_fail(left_slot, left_ty, right_ty.is_int32(), miss);
                let right =
                    this.read_f64_after_int32_fail(right_slot, right_ty, left_ty.is_int32(), miss);
                let result = this.builder.ins().fcmp(float_cc, left, right);
                this.builder.ins().jump(joined, &[result.into()]);
            });
            self.builder.switch_to_block(joined);
            return self.builder.block_params(joined)[0];
        }
        if matches!(mode, Equality::Strict | Equality::Value)
            && (left_ty.is_word_eq() || right_ty.is_word_eq())
        {
            if (left_ty.is_null_const() && right_ty.is_object_or_null())
                || (right_ty.is_null_const() && left_ty.is_object_or_null())
            {
                let obj = if left_ty.is_null_const() {
                    right_slot
                } else {
                    left_slot
                }
                .get_pair(self.builder);
                let is_null = self.builder.ins().band_imm(obj.bits, 1);
                let cc = if invert {
                    IntCC::Equal
                } else {
                    IntCC::NotEqual
                };
                return self.builder.ins().icmp_imm(cc, is_null, 0);
            }
            let left = left_slot.get_pair(self.builder);
            let right = right_slot.get_pair(self.builder);
            return self.builder.ins().icmp(int_cc, left.bits, right.bits);
        }
        if matches!(mode, Equality::Strict | Equality::Value) {
            let interned_const = left_ty
                .as_const_bits()
                .filter(|&b| is_interned_string_bits(b))
                .map(|b| (b, right_slot))
                .or_else(|| {
                    right_ty
                        .as_const_bits()
                        .filter(|&b| is_interned_string_bits(b))
                        .map(|b| (b, left_slot))
                });
            if let Some((const_bits, other_slot)) = interned_const {
                let other = other_slot.get_pair(self.builder);
                let eq_blk = self.create_block();
                let neq_blk = self.create_block();
                let done = self.create_block();
                self.builder.append_block_param(done, types::I8);
                self.emit_interned_const_string_eq_branch(
                    other.bits, const_bits, mode, eq_blk, neq_blk, miss,
                );
                self.builder.switch_to_block(eq_blk);
                let eq_val = self.builder.ins().iconst(types::I8, i64::from(!invert));
                self.builder.ins().jump(done, &[eq_val.into()]);
                self.builder.switch_to_block(neq_blk);
                let neq_val = self.builder.ins().iconst(types::I8, i64::from(invert));
                self.builder.ins().jump(done, &[neq_val.into()]);
                self.builder.switch_to_block(done);
                return self.builder.block_params(done)[0];
            }
        }
        if matches!(mode, Equality::Loose) {
            if left_ty.is_nullish() {
                return self.loose_eq_nullish(right_slot, right_ty, invert);
            }
            if right_ty.is_nullish() {
                return self.loose_eq_nullish(left_slot, left_ty, invert);
            }
            if (left_ty.is_object() && right_ty.is_object())
                || (!cfg!(feature = "annex-b")
                    && left_ty.is_object_or_null()
                    && right_ty.is_object_or_null())
            {
                let left = left_slot.get_pair(self.builder);
                let right = right_slot.get_pair(self.builder);
                return self.builder.ins().icmp(int_cc, left.bits, right.bits);
            }
        }
        self.equality_typed_slow(left_slot, left_ty, right_slot, right_ty, mode, invert, miss)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn branch_equality_typed(
        &mut self,
        left_slot: RegSlot,
        left_ty: KnownType,
        left_alias: u32,
        right_slot: RegSlot,
        right_ty: KnownType,
        right_alias: u32,
        mode: Equality,
        eq_block: Block,
        neq_block: Block,
        miss: Block,
    ) -> Option<EqKey> {
        let (const_key, left_ty, right_ty) = self.resolve_eq_key(
            left_slot,
            left_ty,
            left_alias,
            right_slot,
            right_ty,
            right_alias,
            mode,
        );
        if let Some(key) = const_key {
            if let Some(&known) = self.value_knowledge.eq.get(&key) {
                match known.ssa {
                    None => {
                        let flag = self.builder.ins().iconst(types::I8, i64::from(known.flag));
                        self.builder.ins().brif(flag, eq_block, &[], neq_block, &[]);
                    }
                    Some(val) if !known.flag => {
                        self.builder.ins().brif(val, eq_block, &[], neq_block, &[]);
                    }
                    Some(val) => {
                        self.builder.ins().brif(val, neq_block, &[], eq_block, &[]);
                    }
                }
                return Some(key);
            }
            if let (EqOperand::Ssa(bits), EqOperand::ConstBits(const_bits)) = (key.0, key.1)
                && let Some(k) = KnownType::Const(const_bits).as_const_i32()
                && let Some(&i32_val) = self.value_knowledge.int32.get(&bits)
            {
                let eq = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::Equal, i32_val, i64::from(k));
                self.builder.ins().brif(eq, eq_block, &[], neq_block, &[]);
                return Some(key);
            }
        }
        if left_ty == KnownType::TypeName && right_ty == KnownType::TypeName {
            let left = left_slot.get_pair(self.builder);
            let right = right_slot.get_pair(self.builder);
            let eq = self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
            self.builder.ins().brif(eq, eq_block, &[], neq_block, &[]);
            return const_key;
        }
        if matches!(mode, Equality::Strict | Equality::Value) {
            let interned_const = left_ty
                .as_const_bits()
                .filter(|&b| is_interned_string_bits(b))
                .map(|b| (b, right_slot))
                .or_else(|| {
                    right_ty
                        .as_const_bits()
                        .filter(|&b| is_interned_string_bits(b))
                        .map(|b| (b, left_slot))
                });
            if let Some((const_bits, other_slot)) = interned_const {
                let other = other_slot.get_pair(self.builder);
                self.emit_interned_const_string_eq_branch(
                    other.bits, const_bits, mode, eq_block, neq_block, miss,
                );
                return const_key;
            }
        }
        if !matches!(mode, Equality::Value) && left_ty.is_number() && right_ty.is_number() {
            if left_ty.is_int32() && right_ty.is_int32() {
                let left = self.read_i32(left_slot, left_ty, miss);
                let right = self.read_i32(right_slot, right_ty, miss);
                let eq = self.builder.ins().icmp(IntCC::Equal, left, right);
                self.builder.ins().brif(eq, eq_block, &[], neq_block, &[]);
                return const_key;
            }
            if left_ty.is_float() || right_ty.is_float() {
                let left = self.read_f64(left_slot, left_ty, miss);
                let right = self.read_f64(right_slot, right_ty, miss);
                let eq = self.builder.ins().fcmp(FloatCC::Equal, left, right);
                self.builder.ins().brif(eq, eq_block, &[], neq_block, &[]);
                return const_key;
            }
            let float = self.builder.create_block();
            self.builder.set_cold_block(float);
            let left = self.read_i32(left_slot, left_ty, float);
            let right = self.read_i32(right_slot, right_ty, float);
            let eq = self.builder.ins().icmp(IntCC::Equal, left, right);
            self.builder.ins().brif(eq, eq_block, &[], neq_block, &[]);
            self.builder.switch_to_block(float);
            self.with_cold(|this| {
                let left =
                    this.read_f64_after_int32_fail(left_slot, left_ty, right_ty.is_int32(), miss);
                let right =
                    this.read_f64_after_int32_fail(right_slot, right_ty, left_ty.is_int32(), miss);
                let eq = this.builder.ins().fcmp(FloatCC::Equal, left, right);
                this.builder.ins().brif(eq, eq_block, &[], neq_block, &[]);
            });
            return const_key;
        }
        if matches!(mode, Equality::Strict)
            && ((left_ty.is_int32() && !right_ty.is_number())
                || (right_ty.is_int32() && !left_ty.is_number()))
        {
            let (known_slot, known_ty, other_slot) = if left_ty.is_int32() {
                (left_slot, left_ty, right_slot)
            } else {
                (right_slot, right_ty, left_slot)
            };
            let other = other_slot.get_pair(self.builder);
            let other_tag = self.tag(other.bits);
            let is_float = self.builder.ins().icmp_imm(
                IntCC::SignedLessThan,
                other_tag,
                jit_tag(JsValue::JIT_INT32_TAG),
            );
            let int_block = self.create_block();
            let float_block = self.builder.create_block();
            self.builder.set_cold_block(float_block);
            self.builder
                .ins()
                .brif(is_float, float_block, &[], int_block, &[]);

            self.builder.switch_to_block(int_block);
            let known_bits = if let Some(value) = known_ty.as_const_i32() {
                self.builder
                    .ins()
                    .iconst(WORD, JsValue::from(value).jit_bits() as i64)
            } else {
                known_slot.get_pair(self.builder).bits
            };
            let same_word = self
                .builder
                .ins()
                .icmp(IntCC::Equal, known_bits, other.bits);
            self.builder
                .ins()
                .brif(same_word, eq_block, &[], neq_block, &[]);

            self.builder.switch_to_block(float_block);
            self.with_cold(|this| {
                let known_f64 = this.read_f64(known_slot, known_ty, miss);
                let other_f64 = this
                    .builder
                    .ins()
                    .bitcast(types::F64, MemFlags::new(), other.bits);
                let eq = this
                    .builder
                    .ins()
                    .fcmp(FloatCC::Equal, known_f64, other_f64);
                this.builder.ins().brif(eq, eq_block, &[], neq_block, &[]);
            });
            return const_key;
        }
        if matches!(mode, Equality::Loose)
            && !left_ty.is_nullish()
            && !right_ty.is_nullish()
            && ((left_ty.is_int32() && !right_ty.is_number())
                || (right_ty.is_int32() && !left_ty.is_number()))
        {
            const DIFF_TAG: i64 =
                ((JsValue::JIT_INT32_TAG ^ JsValue::JIT_NULLISH_TAG) >> TAG_SHIFT) as i64;
            const TAG_MASK: i64 = {
                assert!((DIFF_TAG as u64).is_power_of_two());
                !DIFF_TAG
            };
            const MATCH_TAG: i64 = jit_tag(JsValue::JIT_INT32_TAG) & TAG_MASK;
            let int_pair = |builder: &mut FunctionBuilder<'_>, slot: RegSlot, ty: KnownType| {
                if let Some(value) = ty.as_const_i32() {
                    Pair {
                        bits: builder
                            .ins()
                            .iconst(WORD, JsValue::from(value).jit_bits() as i64),
                    }
                } else {
                    slot.get_pair(builder)
                }
            };
            let (left, right, known_slot, known_ty, other) = if left_ty.is_int32() {
                let left = int_pair(self.builder, left_slot, left_ty);
                let right = right_slot.get_pair(self.builder);
                (left, right, left_slot, left_ty, right)
            } else {
                let left = left_slot.get_pair(self.builder);
                let right = int_pair(self.builder, right_slot, right_ty);
                (left, right, right_slot, right_ty, left)
            };
            let other_tag = self.tag(other.bits);
            let masked_tag = self.builder.ins().band_imm(other_tag, TAG_MASK);
            let fast = self
                .builder
                .ins()
                .icmp_imm(IntCC::Equal, masked_tag, MATCH_TAG);
            let fast_block = self.create_block();
            let check_float = self.builder.create_block();
            self.builder.set_cold_block(check_float);
            let float_block = self.builder.create_block();
            self.builder.set_cold_block(float_block);
            let slow = self.builder.create_block();
            self.builder.set_cold_block(slow);
            self.builder
                .ins()
                .brif(fast, fast_block, &[], check_float, &[]);

            self.builder.switch_to_block(fast_block);
            // Inside `fast_block`, `other` is Int32, Undefined (low32 == 0), or
            // Null (low32 == -1). Any other const i32 can compare low 32 bits
            // directly without loading a 64-bit NaN-boxed immediate.
            let same_word = if let Some(value) = known_ty.as_const_i32()
                && value != (JsValue::undefined().jit_bits() as i32)
                && value != (JsValue::JIT_NULL_BITS as i32)
            {
                let low = self.builder.ins().ireduce(types::I32, other.bits);
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, low, i64::from(value))
            } else {
                self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits)
            };
            self.builder
                .ins()
                .brif(same_word, eq_block, &[], neq_block, &[]);

            self.builder.switch_to_block(check_float);
            self.with_cold(|this| {
                let is_float = this.builder.ins().icmp_imm(
                    IntCC::SignedLessThan,
                    other_tag,
                    jit_tag(JsValue::JIT_INT32_TAG),
                );
                this.builder
                    .ins()
                    .brif(is_float, float_block, &[], slow, &[]);

                this.builder.switch_to_block(float_block);
                let known_f64 = this.read_f64(known_slot, known_ty, miss);
                let other_f64 = this
                    .builder
                    .ins()
                    .bitcast(types::F64, MemFlags::new(), other.bits);
                let eq = this
                    .builder
                    .ins()
                    .fcmp(FloatCC::Equal, known_f64, other_f64);
                this.builder.ins().brif(eq, eq_block, &[], neq_block, &[]);

                this.builder.switch_to_block(slow);
                let helper_res = this.equality_helper(left, right, mode, miss);
                this.builder
                    .ins()
                    .brif(helper_res, eq_block, &[], neq_block, &[]);
            });
            return const_key;
        }
        if !cfg!(feature = "annex-b")
            && matches!(mode, Equality::Loose)
            && !left_ty.is_nullish()
            && !right_ty.is_nullish()
            && (left_ty.is_object_or_null() ^ right_ty.is_object_or_null())
        {
            let left = left_slot.get_pair(self.builder);
            let right = right_slot.get_pair(self.builder);
            // If `left.bits == right.bits` and one operand is `ObjectOrNull`,
            // both are either the exact same Object or both `null` -> always `true`.
            let same_word = self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
            let check_other = self.create_block();
            self.builder
                .ins()
                .brif(same_word, eq_block, &[], check_other, &[]);
            self.builder.switch_to_block(check_other);
            let other = if left_ty.is_object_or_null() {
                right
            } else {
                left
            };
            let shifted = self
                .builder
                .ins()
                .iadd_imm(other.bits, -(JsValue::JIT_FIRST_POINTER_TAG as i64));
            let is_obj = self.builder.ins().icmp_imm(
                IntCC::UnsignedLessThanOrEqual,
                shifted,
                JsValue::JIT_POINTER_MASK as i64,
            );
            let slow = self.builder.create_block();
            self.builder.set_cold_block(slow);
            self.builder.ins().brif(is_obj, neq_block, &[], slow, &[]);
            self.builder.switch_to_block(slow);
            self.with_cold(|this| {
                let helper_res = this.equality_helper(left, right, mode, miss);
                this.builder
                    .ins()
                    .brif(helper_res, eq_block, &[], neq_block, &[]);
            });
            return const_key;
        }
        if matches!(mode, Equality::Strict | Equality::Value) {
            let left = left_slot.get_pair(self.builder);
            let right = right_slot.get_pair(self.builder);
            self.branch_non_coercing_equality(left, right, mode, eq_block, neq_block, miss);
            return const_key;
        }
        let equal = self.equality_typed(
            left_slot,
            left_ty,
            left_alias,
            right_slot,
            right_ty,
            right_alias,
            mode,
            false,
            miss,
        );
        self.builder
            .ins()
            .brif(equal, eq_block, &[], neq_block, &[]);
        const_key
    }

    #[allow(clippy::too_many_arguments)]
    fn equality_typed_slow(
        &mut self,
        left_slot: RegSlot,
        left_ty: KnownType,
        right_slot: RegSlot,
        right_ty: KnownType,
        mode: Equality,
        invert: bool,
        miss: Block,
    ) -> Value {
        let int_cc = if invert {
            IntCC::NotEqual
        } else {
            IntCC::Equal
        };
        let float_cc = if invert {
            FloatCC::NotEqual
        } else {
            FloatCC::Equal
        };
        if matches!(mode, Equality::Strict) && (left_ty.is_number() || right_ty.is_number()) {
            let (known_slot, known_ty, other_slot) = if left_ty.is_number() {
                (left_slot, left_ty, right_slot)
            } else {
                (right_slot, right_ty, left_slot)
            };
            let other = other_slot.get_pair(self.builder);
            let other_tag = self.tag(other.bits);
            if known_ty.is_int32() {
                // Non-float values have tag >= JIT_INT32_TAG; since `known` has
                // tag JIT_INT32_TAG, word equality returns true iff `other` is
                // the same Int32 and false for every non-number kind.
                let is_float = self.builder.ins().icmp_imm(
                    IntCC::SignedLessThan,
                    other_tag,
                    jit_tag(JsValue::JIT_INT32_TAG),
                );
                let int_block = self.create_block();
                let float_block = self.builder.create_block();
                self.builder.set_cold_block(float_block);
                let joined = self.builder.create_block();
                self.builder.append_block_param(joined, types::I8);
                self.builder
                    .ins()
                    .brif(is_float, float_block, &[], int_block, &[]);
                self.builder.switch_to_block(int_block);
                let known_bits = if let Some(value) = known_ty.as_const_i32() {
                    self.builder
                        .ins()
                        .iconst(WORD, JsValue::from(value).jit_bits() as i64)
                } else {
                    known_slot.get_pair(self.builder).bits
                };
                let same_word = self.builder.ins().icmp(int_cc, known_bits, other.bits);
                self.builder.ins().jump(joined, &[same_word.into()]);
                self.builder.switch_to_block(float_block);
                self.with_cold(|this| {
                    let known_f64 = this.read_f64(known_slot, known_ty, miss);
                    let other_f64 =
                        this.builder
                            .ins()
                            .bitcast(types::F64, MemFlags::new(), other.bits);
                    let eq = this.builder.ins().fcmp(float_cc, known_f64, other_f64);
                    this.builder.ins().jump(joined, &[eq.into()]);
                });
                self.builder.switch_to_block(joined);
                return self.builder.block_params(joined)[0];
            }
            let is_num = self.builder.ins().icmp_imm(
                IntCC::SignedLessThanOrEqual,
                other_tag,
                jit_tag(JsValue::JIT_INT32_TAG),
            );
            let num_block = self.builder.create_block();
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, types::I8);
            let non_num_res = self.builder.ins().iconst(types::I8, i64::from(invert));
            self.builder
                .ins()
                .brif(is_num, num_block, &[], joined, &[non_num_res.into()]);
            self.builder.switch_to_block(num_block);
            if known_ty.is_float() {
                let known_f64 = self.read_f64(known_slot, known_ty, miss);
                let other_f64 = self.number_unchecked(other);
                let eq = self.builder.ins().fcmp(float_cc, known_f64, other_f64);
                self.builder.ins().jump(joined, &[eq.into()]);
            } else {
                let float = self.builder.create_block();
                self.builder.set_cold_block(float);
                let lhs_int = self.read_i32(known_slot, known_ty, float);
                let other_is_float = self.builder.ins().icmp_imm(
                    IntCC::SignedLessThan,
                    other.bits,
                    JsValue::JIT_INT32_TAG as i64,
                );
                self.check(other_is_float, float);
                let rhs_int = self.builder.ins().ireduce(types::I32, other.bits);
                let eq = self.builder.ins().icmp(int_cc, lhs_int, rhs_int);
                self.builder.ins().jump(joined, &[eq.into()]);
                self.builder.switch_to_block(float);
                self.with_cold(|this| {
                    let lhs_float = this.read_f64(known_slot, known_ty, miss);
                    let rhs_float = this.number_unchecked(other);
                    let eq = this.builder.ins().fcmp(float_cc, lhs_float, rhs_float);
                    this.builder.ins().jump(joined, &[eq.into()]);
                });
            }
            self.builder.switch_to_block(joined);
            return self.builder.block_params(joined)[0];
        }
        if matches!(mode, Equality::Loose) {
            if left_ty.is_int32() || right_ty.is_int32() {
                // Int32 and nullish tags differ by one bit. Ignoring only
                // that bit admits exactly those two kinds. Word equality
                // handles both because null and undefined never equal an
                // integer. Booleans and other coercions still use the helper.
                const DIFF_TAG: i64 =
                    ((JsValue::JIT_INT32_TAG ^ JsValue::JIT_NULLISH_TAG) >> TAG_SHIFT) as i64;
                const TAG_MASK: i64 = {
                    assert!((DIFF_TAG as u64).is_power_of_two());
                    !DIFF_TAG
                };
                const MATCH_TAG: i64 = jit_tag(JsValue::JIT_INT32_TAG) & TAG_MASK;
                let int_pair =
                    |builder: &mut FunctionBuilder<'_>, slot: RegSlot, ty: KnownType| -> Pair {
                        if let Some(value) = ty.as_const_i32() {
                            Pair {
                                bits: builder
                                    .ins()
                                    .iconst(WORD, JsValue::from(value).jit_bits() as i64),
                            }
                        } else {
                            slot.get_pair(builder)
                        }
                    };
                let (left, right, known_slot, known_ty, other) = if left_ty.is_int32() {
                    let left = int_pair(self.builder, left_slot, left_ty);
                    let right = right_slot.get_pair(self.builder);
                    (left, right, left_slot, left_ty, right)
                } else {
                    let left = left_slot.get_pair(self.builder);
                    let right = int_pair(self.builder, right_slot, right_ty);
                    (left, right, right_slot, right_ty, left)
                };
                let other_tag = self.tag(other.bits);
                let masked_tag = self.builder.ins().band_imm(other_tag, TAG_MASK);
                let fast = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::Equal, masked_tag, MATCH_TAG);
                let fast_block = self.create_block();
                let check_float = self.builder.create_block();
                self.builder.set_cold_block(check_float);
                let float_block = self.builder.create_block();
                self.builder.set_cold_block(float_block);
                let slow = self.builder.create_block();
                self.builder.set_cold_block(slow);
                let joined = self.builder.create_block();
                self.builder.append_block_param(joined, types::I8);
                self.builder
                    .ins()
                    .brif(fast, fast_block, &[], check_float, &[]);
                self.builder.switch_to_block(fast_block);
                let result = if let Some(value) = known_ty.as_const_i32()
                    && value != (JsValue::undefined().jit_bits() as i32)
                    && value != (JsValue::JIT_NULL_BITS as i32)
                {
                    let low = self.builder.ins().ireduce(types::I32, other.bits);
                    self.builder.ins().icmp_imm(int_cc, low, i64::from(value))
                } else {
                    self.builder.ins().icmp(int_cc, left.bits, right.bits)
                };
                self.builder.ins().jump(joined, &[result.into()]);
                self.builder.switch_to_block(check_float);
                self.with_cold(|this| {
                    let is_float = this.builder.ins().icmp_imm(
                        IntCC::SignedLessThan,
                        other_tag,
                        jit_tag(JsValue::JIT_INT32_TAG),
                    );
                    this.builder
                        .ins()
                        .brif(is_float, float_block, &[], slow, &[]);
                    this.builder.switch_to_block(float_block);
                    let known_f64 = this.read_f64(known_slot, known_ty, miss);
                    let other_f64 =
                        this.builder
                            .ins()
                            .bitcast(types::F64, MemFlags::new(), other.bits);
                    let eq = this.builder.ins().fcmp(float_cc, known_f64, other_f64);
                    this.builder.ins().jump(joined, &[eq.into()]);
                    this.builder.switch_to_block(slow);
                    let helper_res = this.equality_helper(left, right, mode, miss);
                    let slow_res = if invert {
                        this.builder.ins().bxor_imm(helper_res, 1)
                    } else {
                        helper_res
                    };
                    this.builder.ins().jump(joined, &[slow_res.into()]);
                });
                self.builder.switch_to_block(joined);
                return self.builder.block_params(joined)[0];
            }
            if left_ty.is_object() || right_ty.is_object() {
                let left = left_slot.get_pair(self.builder);
                let right = right_slot.get_pair(self.builder);
                let (obj, other) = if left_ty.is_object() {
                    (left, right)
                } else {
                    (right, left)
                };
                let other_tag = self.tag(other.bits);
                let is_obj = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    other_tag,
                    jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                );
                let is_nullish = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    other_tag,
                    jit_tag(JsValue::JIT_NULLISH_TAG),
                );
                let same_word = self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
                if !cfg!(feature = "annex-b") {
                    let fast = self.builder.ins().bor(is_obj, is_nullish);
                    let res = self.guarded_equality(left, right, mode, miss, fast, same_word);
                    return if invert {
                        self.builder.ins().bxor_imm(res, 1)
                    } else {
                        res
                    };
                }
                let not_obj = self.builder.create_block();
                let null_block = self.builder.create_block();
                let slow = self.builder.create_block();
                self.builder.set_cold_block(slow);
                let joined = self.builder.create_block();
                self.builder.append_block_param(joined, types::I8);
                let obj_res = if invert {
                    self.builder
                        .ins()
                        .icmp(IntCC::NotEqual, left.bits, right.bits)
                } else {
                    same_word
                };
                self.builder
                    .ins()
                    .brif(is_obj, joined, &[obj_res.into()], not_obj, &[]);
                self.builder.switch_to_block(not_obj);
                self.builder
                    .ins()
                    .brif(is_nullish, null_block, &[], slow, &[]);
                self.builder.switch_to_block(null_block);
                let is_dda = self.object_is_html_dda(obj.bits);
                let dda_res = if invert {
                    self.builder.ins().bxor_imm(is_dda, 1)
                } else {
                    is_dda
                };
                self.builder.ins().jump(joined, &[dda_res.into()]);
                self.builder.switch_to_block(slow);
                self.with_cold(|this| {
                    let helper_res = this.equality_helper(left, right, mode, miss);
                    let slow_res = if invert {
                        this.builder.ins().bxor_imm(helper_res, 1)
                    } else {
                        helper_res
                    };
                    this.builder.ins().jump(joined, &[slow_res.into()]);
                });
                self.builder.switch_to_block(joined);
                return self.builder.block_params(joined)[0];
            }
            if !cfg!(feature = "annex-b")
                && (left_ty.is_object_or_null() || right_ty.is_object_or_null())
            {
                let left = left_slot.get_pair(self.builder);
                let right = right_slot.get_pair(self.builder);
                let other = if left_ty.is_object_or_null() {
                    right
                } else {
                    left
                };
                let shifted = self
                    .builder
                    .ins()
                    .iadd_imm(other.bits, -(JsValue::JIT_FIRST_POINTER_TAG as i64));
                let is_obj = self.builder.ins().icmp_imm(
                    IntCC::UnsignedLessThanOrEqual,
                    shifted,
                    JsValue::JIT_POINTER_MASK as i64,
                );
                let same_word = self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
                let res = self.guarded_equality(left, right, mode, miss, is_obj, same_word);
                return if invert {
                    self.builder.ins().bxor_imm(res, 1)
                } else {
                    res
                };
            }
        }
        let left = left_slot.get_pair(self.builder);
        let right = right_slot.get_pair(self.builder);
        let res = self.equality(left, right, mode, miss);
        if invert {
            self.builder.ins().bxor_imm(res, 1)
        } else {
            res
        }
    }

    pub(super) fn equality(
        &mut self,
        left: Pair,
        right: Pair,
        mode: Equality,
        miss: Block,
    ) -> Value {
        if !matches!(mode, Equality::Loose) {
            return self.non_coercing_equality(left, right, mode, miss);
        }
        let null_tag = jit_tag(JsValue::JIT_NULLISH_TAG);
        let diff = self.builder.ins().bxor(left.bits, right.bits);
        let tag_diff = self.builder.ins().ushr_imm(diff, i64::from(TAG_SHIFT));
        let same_tag_block = self.builder.create_block();
        let other_same = self.builder.create_block();
        self.builder.set_cold_block(other_same);
        let mixed = self.builder.create_block();
        let num_block = self.builder.create_block();
        self.builder.set_cold_block(num_block);
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);

        self.builder
            .ins()
            .brif(tag_diff, mixed, &[], same_tag_block, &[]);

        // Fast path: identical top-16-bit tag (e.g. Int32==Int32, Object==Object,
        // Bool==Bool, Nullish==Nullish). One tag shift + range test handles all
        // four word-comparable kinds in ~9 instructions.
        self.builder.switch_to_block(same_tag_block);
        let ltag = self.tag(left.bits);
        let word_kind =
            self.tag_range(ltag, JsValue::JIT_INT32_TAG, JsValue::JIT_FIRST_POINTER_TAG);
        let word_same = self.builder.create_block();
        self.builder
            .ins()
            .brif(word_kind, word_same, &[], other_same, &[]);

        self.builder.switch_to_block(word_same);
        let same_word = self.builder.ins().icmp_imm(IntCC::Equal, diff, 0);
        let both_nullish = self.builder.ins().icmp_imm(IntCC::Equal, ltag, null_tag);
        let result = self.builder.ins().bor(same_word, both_nullish);
        self.builder.ins().jump(joined, &[result.into()]);

        // Same top-16-bit tag outside Int32..=Object: either two floats with the
        // same sign+exponent or two String / Symbol / BigInt values.
        self.builder.switch_to_block(other_same);
        self.with_cold(|this| {
            let is_ref = this.builder.ins().icmp_imm(
                IntCC::SignedGreaterThanOrEqual,
                ltag,
                jit_tag(JsValue::JIT_STRING_TAG),
            );
            let same_ref = this.builder.create_block();
            this.builder.set_cold_block(same_ref);
            this.builder
                .ins()
                .brif(is_ref, same_ref, &[], num_block, &[]);

            this.builder.switch_to_block(same_ref);
            let true_val = this.builder.ins().iconst(types::I8, 1);
            let distinct_ref = this.builder.create_block();
            this.builder.set_cold_block(distinct_ref);
            this.builder
                .ins()
                .brif(diff, distinct_ref, &[], joined, &[true_val.into()]);

            this.builder.switch_to_block(distinct_ref);
            let is_string =
                this.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, ltag, jit_tag(JsValue::JIT_STRING_TAG));
            let str_block = this.builder.create_block();
            this.builder.set_cold_block(str_block);
            let non_str = this.builder.create_block();
            this.builder.set_cold_block(non_str);
            this.builder
                .ins()
                .brif(is_string, str_block, &[], non_str, &[]);

            this.builder.switch_to_block(str_block);
            this.emit_distinct_string_eq(left.bits, right.bits, joined, slow);

            this.builder.switch_to_block(non_str);
            let is_symbol =
                this.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, ltag, jit_tag(JsValue::JIT_SYMBOL_TAG));
            let false_val = this.builder.ins().iconst(types::I8, 0);
            this.builder
                .ins()
                .brif(is_symbol, joined, &[false_val.into()], slow, &[]);
        });

        // Different top-16-bit tags: fast-handle nullish vs non-nullish (such as
        // `obj != null`), then numeric float/int pairs, else the helper.
        self.builder.switch_to_block(mixed);
        let left_tag = self.tag(left.bits);
        let right_tag = self.tag(right.bits);
        let left_nullish = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, left_tag, null_tag);
        let right_nullish = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, right_tag, null_tag);
        let any_nullish = self.builder.ins().bor(left_nullish, right_nullish);
        let check_nums = self.builder.create_block();
        self.builder.set_cold_block(check_nums);
        let false_val = self.builder.ins().iconst(types::I8, 0);
        if cfg!(feature = "annex-b") {
            let obj_tag = jit_tag(JsValue::JIT_FIRST_POINTER_TAG);
            let left_obj = self.builder.ins().icmp_imm(IntCC::Equal, left_tag, obj_tag);
            let right_obj = self
                .builder
                .ins()
                .icmp_imm(IntCC::Equal, right_tag, obj_tag);
            let left_null_obj = self.builder.ins().band(left_nullish, right_obj);
            let right_null_obj = self.builder.ins().band(right_nullish, left_obj);
            let null_vs_obj = self.builder.ins().bor(left_null_obj, right_null_obj);
            let dda_block = self.builder.create_block();
            let check_other_nullish = self.builder.create_block();
            self.builder
                .ins()
                .brif(null_vs_obj, dda_block, &[], check_other_nullish, &[]);

            self.builder.switch_to_block(dda_block);
            let obj_bits = self
                .builder
                .ins()
                .select(left_null_obj, right.bits, left.bits);
            let is_dda = self.object_is_html_dda(obj_bits);
            self.builder.ins().jump(joined, &[is_dda.into()]);

            self.builder.switch_to_block(check_other_nullish);
            self.builder
                .ins()
                .brif(any_nullish, joined, &[false_val.into()], check_nums, &[]);
        } else {
            self.builder
                .ins()
                .brif(any_nullish, joined, &[false_val.into()], check_nums, &[]);
        }

        self.builder.switch_to_block(check_nums);
        self.with_cold(|this| {
            let both_num = this.both_numbers(left, right);
            this.builder.ins().brif(both_num, num_block, &[], slow, &[]);
        });

        self.builder.switch_to_block(num_block);
        self.with_cold(|this| {
            let num_eq = this.numbers_equal(left, right);
            this.builder.ins().jump(joined, &[num_eq.into()]);
        });

        self.builder.switch_to_block(slow);
        self.with_cold(|this| {
            let helper_res = this.equality_helper(left, right, mode, miss);
            this.builder.ins().jump(joined, &[helper_res.into()]);
        });

        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    fn both_numbers(&mut self, left: Pair, right: Pair) -> Value {
        let left = self.is_boxed_number(left);
        let right = self.is_boxed_number(right);
        self.builder.ins().band(left, right)
    }

    /// Both operands have passed the Number guard.
    fn numbers_equal(&mut self, left: Pair, right: Pair) -> Value {
        let left = self.number_unchecked(left);
        let right = self.number_unchecked(right);
        self.builder.ins().fcmp(FloatCC::Equal, left, right)
    }

    fn branch_non_coercing_equality(
        &mut self,
        left: Pair,
        right: Pair,
        mode: Equality,
        eq_block: Block,
        neq_block: Block,
        miss: Block,
    ) {
        let min_lr = self.builder.ins().smin(left.bits, right.bits);
        let any_float = self.builder.ins().icmp_imm(
            IntCC::SignedLessThan,
            min_lr,
            JsValue::JIT_INT32_TAG as i64,
        );
        let non_float = self.create_block();
        let float_block = self.builder.create_block();
        self.builder.set_cold_block(float_block);
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        self.builder
            .ins()
            .brif(any_float, float_block, &[], non_float, &[]);

        // Neither operand is a float: identical bits are always equal.
        self.builder.switch_to_block(non_float);
        let diff = self.builder.ins().bxor(left.bits, right.bits);
        let check_distinct = self.create_block();
        self.builder
            .ins()
            .brif(diff, check_distinct, &[], eq_block, &[]);

        // Distinct non-float bits can only be equal if both have the same tag
        // and that tag is String or BigInt (>= JIT_STRING_TAG).
        self.builder.switch_to_block(check_distinct);
        let tag_diff = self.builder.ins().ushr_imm(diff, i64::from(TAG_SHIFT));
        let check_ref = self.create_block();
        self.builder
            .ins()
            .brif(tag_diff, neq_block, &[], check_ref, &[]);

        self.builder.switch_to_block(check_ref);
        let is_ref = self.builder.ins().icmp_imm(
            IntCC::SignedGreaterThanOrEqual,
            left.bits,
            JsValue::JIT_STRING_TAG as i64,
        );
        let check_str = self.create_block();
        self.builder
            .ins()
            .brif(is_ref, check_str, &[], neq_block, &[]);

        self.builder.switch_to_block(check_str);
        let is_string = self.builder.ins().icmp_imm(
            IntCC::SignedLessThan,
            left.bits,
            JsValue::JIT_SYMBOL_TAG as i64,
        );
        let str_fast = self.create_block();
        let non_str = self.builder.create_block();
        self.builder.set_cold_block(non_str);
        self.builder
            .ins()
            .brif(is_string, str_fast, &[], non_str, &[]);

        // Hot inline path for distinct strings: two canonical interned strings
        // with distinct pointers are guaranteed unequal in 2 loads + 1 AND.
        self.builder.switch_to_block(str_fast);
        let lp = self
            .builder
            .ins()
            .band_imm(left.bits, JsValue::JIT_POINTER_MASK as i64);
        let rp = self
            .builder
            .ins()
            .band_imm(right.bits, JsValue::JIT_POINTER_MASK as i64);
        let lh = self.builder.ins().load(WORD, MemFlags::trusted(), lp, 0);
        let rh = self.builder.ins().load(WORD, MemFlags::trusted(), rp, 0);
        let both_interned = self.builder.ins().band(lh, rh);
        let interned_bit = self
            .builder
            .ins()
            .band_imm(both_interned, JsString::JIT_INTERNED_FLAG as i64);
        let str_non_interned = self.builder.create_block();
        self.builder.set_cold_block(str_non_interned);
        self.builder
            .ins()
            .brif(interned_bit, neq_block, &[], str_non_interned, &[]);

        self.builder.switch_to_block(str_non_interned);
        self.with_cold(|this| {
            let joined = this.builder.create_block();
            this.builder.append_block_param(joined, types::I8);
            this.emit_distinct_string_eq_after_headers(lp, rp, lh, rh, joined, slow);
            this.builder.switch_to_block(joined);
            let res = this.builder.block_params(joined)[0];
            this.builder.ins().brif(res, eq_block, &[], neq_block, &[]);
        });

        self.builder.switch_to_block(non_str);
        self.with_cold(|this| {
            let ltag = this.tag(left.bits);
            let is_symbol =
                this.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, ltag, jit_tag(JsValue::JIT_SYMBOL_TAG));
            this.builder
                .ins()
                .brif(is_symbol, neq_block, &[], slow, &[]);
        });

        self.builder.switch_to_block(float_block);
        self.with_cold(|this| {
            let max_lr = this.builder.ins().smax(left.bits, right.bits);
            let both_num = this.builder.ins().icmp_imm(
                IntCC::SignedLessThan,
                max_lr,
                JsValue::from(false).jit_bits() as i64,
            );
            if matches!(mode, Equality::Strict) {
                let numeric = this.builder.create_block();
                this.builder.set_cold_block(numeric);
                this.builder
                    .ins()
                    .brif(both_num, numeric, &[], neq_block, &[]);
                this.builder.switch_to_block(numeric);
                let equal = this.numbers_equal(left, right);
                this.builder
                    .ins()
                    .brif(equal, eq_block, &[], neq_block, &[]);
            } else {
                this.builder.ins().brif(both_num, slow, &[], neq_block, &[]);
            }
        });

        self.builder.switch_to_block(slow);
        self.with_cold(|this| {
            let equal = this.equality_helper(left, right, mode, miss);
            this.builder
                .ins()
                .brif(equal, eq_block, &[], neq_block, &[]);
        });
    }

    fn non_coercing_equality(
        &mut self,
        left: Pair,
        right: Pair,
        mode: Equality,
        miss: Block,
    ) -> Value {
        let min_lr = self.builder.ins().smin(left.bits, right.bits);
        let any_float = self.builder.ins().icmp_imm(
            IntCC::SignedLessThan,
            min_lr,
            JsValue::JIT_INT32_TAG as i64,
        );
        let non_float = self.builder.create_block();
        let float_block = self.builder.create_block();
        self.builder.set_cold_block(float_block);
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);
        self.builder
            .ins()
            .brif(any_float, float_block, &[], non_float, &[]);

        // Neither operand is a float (both are Int32, Bool, Nullish, Object,
        // String, Symbol, or BigInt). Identical bits are always equal; distinct
        // bits only need extra work for same-tag reference values (String /
        // Symbol / BigInt).
        self.builder.switch_to_block(non_float);
        let diff = self.builder.ins().bxor(left.bits, right.bits);
        let same_word = self.builder.ins().icmp_imm(IntCC::Equal, diff, 0);
        let tag_diff = self.builder.ins().ushr_imm(diff, i64::from(TAG_SHIFT));
        let same_tag = self.builder.ins().icmp_imm(IntCC::Equal, tag_diff, 0);
        let is_ref = self.builder.ins().icmp_imm(
            IntCC::SignedGreaterThanOrEqual,
            left.bits,
            JsValue::JIT_STRING_TAG as i64,
        );
        let distinct = self.builder.ins().icmp_imm(IntCC::NotEqual, diff, 0);
        let same_ref = self.builder.ins().band(same_tag, is_ref);
        let need_ref = self.builder.ins().band(same_ref, distinct);
        let distinct_ref = self.create_block();
        self.builder
            .ins()
            .brif(need_ref, distinct_ref, &[], joined, &[same_word.into()]);

        self.builder.switch_to_block(distinct_ref);
        let is_string = self.builder.ins().icmp_imm(
            IntCC::SignedLessThan,
            left.bits,
            JsValue::JIT_SYMBOL_TAG as i64,
        );
        let str_block = self.create_block();
        let non_str = self.builder.create_block();
        self.builder.set_cold_block(non_str);
        self.builder
            .ins()
            .brif(is_string, str_block, &[], non_str, &[]);

        self.builder.switch_to_block(str_block);
        let lp = self
            .builder
            .ins()
            .band_imm(left.bits, JsValue::JIT_POINTER_MASK as i64);
        let rp = self
            .builder
            .ins()
            .band_imm(right.bits, JsValue::JIT_POINTER_MASK as i64);
        let lh = self.builder.ins().load(WORD, MemFlags::trusted(), lp, 0);
        let rh = self.builder.ins().load(WORD, MemFlags::trusted(), rp, 0);
        let both_interned = self.builder.ins().band(lh, rh);
        let interned_bit = self
            .builder
            .ins()
            .band_imm(both_interned, JsString::JIT_INTERNED_FLAG as i64);
        let false_str = self.builder.ins().iconst(types::I8, 0);
        let str_slow = self.builder.create_block();
        self.builder.set_cold_block(str_slow);
        self.builder
            .ins()
            .brif(interned_bit, joined, &[false_str.into()], str_slow, &[]);

        self.builder.switch_to_block(str_slow);
        self.with_cold(|this| {
            this.emit_distinct_string_eq_after_headers(lp, rp, lh, rh, joined, slow);
        });

        self.builder.switch_to_block(non_str);
        self.with_cold(|this| {
            let ltag = this.tag(left.bits);
            let is_symbol =
                this.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, ltag, jit_tag(JsValue::JIT_SYMBOL_TAG));
            let false_val = this.builder.ins().iconst(types::I8, 0);
            this.builder
                .ins()
                .brif(is_symbol, joined, &[false_val.into()], slow, &[]);
        });

        // At least one operand is an f64. Only another Number (f64 or Int32)
        // can compare equal to it.
        self.builder.switch_to_block(float_block);
        self.with_cold(|this| {
            let max_lr = this.builder.ins().smax(left.bits, right.bits);
            let both_num = this.builder.ins().icmp_imm(
                IntCC::SignedLessThan,
                max_lr,
                JsValue::from(false).jit_bits() as i64,
            );
            let false_val = this.builder.ins().iconst(types::I8, 0);
            if matches!(mode, Equality::Strict) {
                let numeric = this.builder.create_block();
                this.builder.set_cold_block(numeric);
                this.builder
                    .ins()
                    .brif(both_num, numeric, &[], joined, &[false_val.into()]);
                this.builder.switch_to_block(numeric);
                let equal = this.numbers_equal(left, right);
                this.builder.ins().jump(joined, &[equal.into()]);
            } else {
                this.builder
                    .ins()
                    .brif(both_num, slow, &[], joined, &[false_val.into()]);
            }
        });

        self.builder.switch_to_block(slow);
        self.with_cold(|this| {
            let equal = this.equality_helper(left, right, mode, miss);
            this.builder.ins().jump(joined, &[equal.into()]);
        });
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    /// Inline fast path for comparing two distinct `JsString` values (`left_bits != right_bits`).
    /// Resolves length mismatches, empty strings, and short Latin1 or UTF-16 sequence/static
    /// strings without leaving JIT code; longer strings, mixed Latin1/UTF-16, or Slice/Growable
    /// fall through to `slow`.
    fn emit_distinct_string_eq(
        &mut self,
        left_bits: Value,
        right_bits: Value,
        joined: Block,
        slow: Block,
    ) {
        const {
            assert!(JsString::JIT_STATIC_DATA_OFFSET == JsString::JIT_REFCOUNT_OFFSET);
            assert!(
                JsString::JIT_STATIC_DATA_OFFSET + size_of::<usize>()
                    <= JsString::JIT_SEQUENCE_DATA_OFFSET
            );
        }
        let lp = self
            .builder
            .ins()
            .band_imm(left_bits, JsValue::JIT_POINTER_MASK as i64);
        let rp = self
            .builder
            .ins()
            .band_imm(right_bits, JsValue::JIT_POINTER_MASK as i64);
        let lh = self.builder.ins().load(WORD, MemFlags::trusted(), lp, 0);
        let rh = self.builder.ins().load(WORD, MemFlags::trusted(), rp, 0);
        let false_val = self.builder.ins().iconst(types::I8, 0);

        // Two distinct canonical interned strings are guaranteed unequal.
        let both_interned = self.builder.ins().band(lh, rh);
        let interned_bit = self
            .builder
            .ins()
            .band_imm(both_interned, JsString::JIT_INTERNED_FLAG as i64);
        let check_len = self.builder.create_block();
        self.builder
            .ins()
            .brif(interned_bit, joined, &[false_val.into()], check_len, &[]);

        self.builder.switch_to_block(check_len);
        self.emit_distinct_string_eq_after_headers(lp, rp, lh, rh, joined, slow);
    }

    #[allow(clippy::similar_names)]
    fn emit_distinct_string_eq_after_headers(
        &mut self,
        lp: Value,
        rp: Value,
        lh: Value,
        rh: Value,
        joined: Block,
        slow: Block,
    ) {
        let false_val = self.builder.ins().iconst(types::I8, 0);
        let true_val = self.builder.ins().iconst(types::I8, 1);
        let llen = self
            .builder
            .ins()
            .ushr_imm(lh, i64::from(JsString::JIT_TAG_BITS));
        let rlen = self
            .builder
            .ins()
            .ushr_imm(rh, i64::from(JsString::JIT_TAG_BITS));

        let same_len = self.builder.ins().icmp(IntCC::Equal, llen, rlen);
        let check_empty = self.builder.create_block();
        self.builder
            .ins()
            .brif(same_len, check_empty, &[], joined, &[false_val.into()]);

        self.builder.switch_to_block(check_empty);
        let is_empty = self.builder.ins().icmp_imm(IntCC::Equal, llen, 0);
        let check_simple = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_empty, joined, &[true_val.into()], check_simple, &[]);

        self.builder.switch_to_block(check_simple);
        let combined = self.builder.ins().bor(lh, rh);
        let non_simple = self
            .builder
            .ins()
            .band_imm(combined, JsString::JIT_NON_SIMPLE_MASK as i64);
        let xored = self.builder.ins().bxor(lh, rh);
        let mixed_encoding = self
            .builder
            .ins()
            .band_imm(xored, JsString::JIT_UTF16_FLAG as i64);
        let need_slow = self.builder.ins().bor(non_simple, mixed_encoding);
        let load_ptrs = self.builder.create_block();
        self.builder
            .ins()
            .brif(need_slow, slow, &[], load_ptrs, &[]);

        self.builder.switch_to_block(load_ptrs);
        // Both strings are either Sequence (code units at `ptr + 16`, `ptr + 8` is a
        // valid mapped `refcount` word) or StaticString (data pointer at `ptr + 8`),
        // with identical encoding (both Latin1 or both UTF-16).
        let lseq = self
            .builder
            .ins()
            .iadd_imm(lp, JsString::JIT_SEQUENCE_DATA_OFFSET as i64);
        let lstatic = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lp,
            JsString::JIT_STATIC_DATA_OFFSET as i32,
        );
        let l_is_static = self
            .builder
            .ins()
            .band_imm(lh, JsString::JIT_STATIC_FLAG as i64);
        let ldata = self.builder.ins().select(l_is_static, lstatic, lseq);

        let rseq = self
            .builder
            .ins()
            .iadd_imm(rp, JsString::JIT_SEQUENCE_DATA_OFFSET as i64);
        let rstatic = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            rp,
            JsString::JIT_STATIC_DATA_OFFSET as i32,
        );
        let r_is_static = self
            .builder
            .ins()
            .band_imm(rh, JsString::JIT_STATIC_FLAG as i64);
        let rdata = self.builder.ins().select(r_is_static, rstatic, rseq);

        let is_utf16 = self
            .builder
            .ins()
            .band_imm(lh, JsString::JIT_UTF16_FLAG as i64);
        let compare_utf16 = self.builder.create_block();
        let compare_latin1 = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_utf16, compare_utf16, &[], compare_latin1, &[]);

        // === Latin1 fast path ===
        self.builder.switch_to_block(compare_latin1);
        let lb0 = self
            .builder
            .ins()
            .load(types::I8, MemFlags::trusted(), ldata, 0);
        let rb0 = self
            .builder
            .ins()
            .load(types::I8, MemFlags::trusted(), rdata, 0);
        let eq0 = self.builder.ins().icmp(IntCC::Equal, lb0, rb0);
        let after_first = self.builder.create_block();
        self.builder
            .ins()
            .brif(eq0, after_first, &[], joined, &[false_val.into()]);

        self.builder.switch_to_block(after_first);
        let is_len1 = self.builder.ins().icmp_imm(IntCC::Equal, llen, 1);
        let check_last = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_len1, joined, &[true_val.into()], check_last, &[]);

        // Compare last byte (`llen >= 2`).
        self.builder.switch_to_block(check_last);
        let last_idx = self.builder.ins().iadd_imm(llen, -1);
        let llast_ptr = self.builder.ins().iadd(ldata, last_idx);
        let rlast_ptr = self.builder.ins().iadd(rdata, last_idx);
        let lblast = self
            .builder
            .ins()
            .load(types::I8, MemFlags::trusted(), llast_ptr, 0);
        let rblast = self
            .builder
            .ins()
            .load(types::I8, MemFlags::trusted(), rlast_ptr, 0);
        let eqlast = self.builder.ins().icmp(IntCC::Equal, lblast, rblast);
        let after_last = self.builder.create_block();
        self.builder
            .ins()
            .brif(eqlast, after_last, &[], joined, &[false_val.into()]);

        self.builder.switch_to_block(after_last);
        let is_len2 = self.builder.ins().icmp_imm(IntCC::Equal, llen, 2);
        let check_short = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_len2, joined, &[true_val.into()], check_short, &[]);

        // Inline byte loop for short Latin1 strings (`3 <= llen <= 32`); longer strings use `memcmp` in `slow`.
        self.builder.switch_to_block(check_short);
        let too_long = self
            .builder
            .ins()
            .icmp_imm(IntCC::UnsignedGreaterThan, llen, 32);
        let loop_hdr = self.builder.create_block();
        self.builder.append_block_param(loop_hdr, WORD);
        let one = self.word(1);
        self.builder
            .ins()
            .brif(too_long, slow, &[], loop_hdr, &[one.into()]);

        self.builder.switch_to_block(loop_hdr);
        let idx = self.builder.block_params(loop_hdr)[0];
        let done_loop = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, idx, last_idx);
        let loop_body = self.builder.create_block();
        self.builder
            .ins()
            .brif(done_loop, joined, &[true_val.into()], loop_body, &[]);

        self.builder.switch_to_block(loop_body);
        let lp_i = self.builder.ins().iadd(ldata, idx);
        let rp_i = self.builder.ins().iadd(rdata, idx);
        let lbi = self
            .builder
            .ins()
            .load(types::I8, MemFlags::trusted(), lp_i, 0);
        let rbi = self
            .builder
            .ins()
            .load(types::I8, MemFlags::trusted(), rp_i, 0);
        let eqi = self.builder.ins().icmp(IntCC::Equal, lbi, rbi);
        let next_idx = self.builder.ins().iadd_imm(idx, 1);
        self.builder.ins().brif(
            eqi,
            loop_hdr,
            &[next_idx.into()],
            joined,
            &[false_val.into()],
        );

        // === UTF-16 fast path ===
        // StaticString `&'static [u16]` only guarantees 2-byte alignment, so use
        // `notrap` (without `aligned`) for 32-bit word loads.
        self.builder.switch_to_block(compare_utf16);
        let u16_len1 = self.builder.ins().icmp_imm(IntCC::Equal, llen, 1);
        let u16_single = self.builder.create_block();
        let u16_multi = self.builder.create_block();
        self.builder
            .ins()
            .brif(u16_len1, u16_single, &[], u16_multi, &[]);

        self.builder.switch_to_block(u16_single);
        let lu0 = self
            .builder
            .ins()
            .load(types::I16, MemFlags::trusted(), ldata, 0);
        let ru0 = self
            .builder
            .ins()
            .load(types::I16, MemFlags::trusted(), rdata, 0);
        let equ0 = self.builder.ins().icmp(IntCC::Equal, lu0, ru0);
        self.builder.ins().jump(joined, &[equ0.into()]);

        // `llen >= 2`: compare the first two code units together as one `I32`,
        // immediately resolving shared-prefix 2-unit symbols (e.g. `"\u1E9Cx"` vs `"\u1E9Cy"`).
        self.builder.switch_to_block(u16_multi);
        let unaligned_notrap = MemFlags::new().with_notrap();
        let lw0 = self
            .builder
            .ins()
            .load(types::I32, unaligned_notrap, ldata, 0);
        let rw0 = self
            .builder
            .ins()
            .load(types::I32, unaligned_notrap, rdata, 0);
        let eqw0 = self.builder.ins().icmp(IntCC::Equal, lw0, rw0);
        let u16_after_first = self.builder.create_block();
        self.builder
            .ins()
            .brif(eqw0, u16_after_first, &[], joined, &[false_val.into()]);

        self.builder.switch_to_block(u16_after_first);
        let u16_len2 = self.builder.ins().icmp_imm(IntCC::Equal, llen, 2);
        let u16_check_last = self.builder.create_block();
        self.builder
            .ins()
            .brif(u16_len2, joined, &[true_val.into()], u16_check_last, &[]);

        // `llen >= 3`: compare the last two code units (`last_off = (llen << 1) - 4`).
        self.builder.switch_to_block(u16_check_last);
        let byte_len = self.builder.ins().ishl_imm(llen, 1);
        let last_off = self.builder.ins().iadd_imm(byte_len, -4);
        let llast_u16 = self.builder.ins().iadd(ldata, last_off);
        let rlast_u16 = self.builder.ins().iadd(rdata, last_off);
        let lwlast = self
            .builder
            .ins()
            .load(types::I32, unaligned_notrap, llast_u16, 0);
        let rwlast = self
            .builder
            .ins()
            .load(types::I32, unaligned_notrap, rlast_u16, 0);
        let eqwlast = self.builder.ins().icmp(IntCC::Equal, lwlast, rwlast);
        let u16_after_last = self.builder.create_block();
        self.builder
            .ins()
            .brif(eqwlast, u16_after_last, &[], joined, &[false_val.into()]);

        self.builder.switch_to_block(u16_after_last);
        let u16_le4 = self
            .builder
            .ins()
            .icmp_imm(IntCC::UnsignedLessThanOrEqual, llen, 4);
        let u16_check_short = self.builder.create_block();
        self.builder
            .ins()
            .brif(u16_le4, joined, &[true_val.into()], u16_check_short, &[]);

        // `5 <= llen <= 32`: compare 2 code units (`I32`) per iteration for `off in 4..last_off`.
        // Since `last_off = byte_len - 4` and `off < last_off` with even `off`, `off + 4 <= byte_len - 2 < byte_len`.
        self.builder.switch_to_block(u16_check_short);
        let u16_too_long = self
            .builder
            .ins()
            .icmp_imm(IntCC::UnsignedGreaterThan, llen, 32);
        let u16_loop_hdr = self.builder.create_block();
        self.builder.append_block_param(u16_loop_hdr, WORD);
        let four = self.word(4);
        self.builder
            .ins()
            .brif(u16_too_long, slow, &[], u16_loop_hdr, &[four.into()]);

        self.builder.switch_to_block(u16_loop_hdr);
        let u16_off = self.builder.block_params(u16_loop_hdr)[0];
        let u16_done =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, u16_off, last_off);
        let u16_loop_body = self.builder.create_block();
        self.builder
            .ins()
            .brif(u16_done, joined, &[true_val.into()], u16_loop_body, &[]);

        self.builder.switch_to_block(u16_loop_body);
        let lpu_i = self.builder.ins().iadd(ldata, u16_off);
        let rpu_i = self.builder.ins().iadd(rdata, u16_off);
        let lwi = self
            .builder
            .ins()
            .load(types::I32, unaligned_notrap, lpu_i, 0);
        let rwi = self
            .builder
            .ins()
            .load(types::I32, unaligned_notrap, rpu_i, 0);
        let eqwi = self.builder.ins().icmp(IntCC::Equal, lwi, rwi);
        let next_off = self.builder.ins().iadd_imm(u16_off, 4);
        self.builder.ins().brif(
            eqwi,
            u16_loop_hdr,
            &[next_off.into()],
            joined,
            &[false_val.into()],
        );
    }

    pub(super) fn guarded_equality(
        &mut self,
        left: Pair,
        right: Pair,
        mode: Equality,
        miss: Block,
        fast: Value,
        result: Value,
    ) -> Value {
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);
        self.builder
            .ins()
            .brif(fast, joined, &[result.into()], fallback, &[]);
        self.builder.switch_to_block(fallback);
        self.with_cold(|this| {
            let result = this.equality_helper(left, right, mode, miss);
            this.builder.ins().jump(joined, &[result.into()]);
        });
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    pub(super) fn equality_helper(
        &mut self,
        left: Pair,
        right: Pair,
        mode: Equality,
        miss: Block,
    ) -> Value {
        let mode = self.builder.ins().iconst(types::I8, mode as i64);
        let result = self.helper(
            self.signatures.equal,
            equal as *const () as usize,
            &[left.bits, right.bits, mode],
        );
        let coercion = self.builder.ins().icmp_imm(IntCC::Equal, result, 2);
        self.check(coercion, miss);
        result
    }

    pub(super) fn primitive(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        primitive: Primitive,
        miss: Block,
    ) -> Option<(Value, bool)> {
        let reg =
            |operand: crate::vm::opcode::RegisterOperand| frame.registers[usize::from(operand)];
        let reg_ty =
            |operand: crate::vm::opcode::RegisterOperand| frame.reg_type(op_index, operand);
        match primitive {
            Primitive::Constant(dst, bits) => {
                let op = &frame.function.plan.operations[op_index];
                if op.target.is_some()
                    || u32::from(dst) >= 64
                    || (frame.function.plan.live_registers(op.next) & (1_u64 << u32::from(dst)))
                        != 0
                {
                    reg(dst).set_const(self.builder, bits);
                }
            }
            Primitive::Move(dst, src) => {
                if let RegSlot::F64(var) = reg(dst)
                    && let Some(i) = reg_ty(src).as_const_i32()
                {
                    let f = self.builder.ins().f64const(f64::from(i));
                    self.builder.def_var(var, f);
                } else {
                    reg(dst).move_from(self.builder, reg(src));
                }
            }
            Primitive::Update(dst, src, delta) => {
                let op_pc = frame.function.plan.operations[op_index].pc;
                let src_class = frame.classes.register(op_index, src);
                let src = self.read_i32(reg(src), reg_ty(src), miss);
                self.mark_slot_cache_non_owning(frame, src_class);
                let result = if frame.no_overflow_updates.contains(&op_pc) {
                    self.builder.ins().iadd_imm(src, i64::from(delta))
                } else {
                    let delta = self.builder.ins().iconst(types::I32, i64::from(delta));
                    let (result, failed) = self.builder.ins().sadd_overflow(src, delta);
                    self.check(failed, miss);
                    result
                };
                reg(dst).set_i32(self.builder, result);
            }
            Primitive::Binary(dst, lhs, rhs, operation) => {
                let lhs_class = frame.classes.register(op_index, lhs);
                let rhs_class = frame.classes.register(op_index, rhs);
                let lhs_slot = reg(lhs);
                let rhs_slot = reg(rhs);
                let lhs_ty = reg_ty(lhs);
                let rhs_ty = reg_ty(rhs);
                match operation {
                    Binary::And
                    | Binary::Or
                    | Binary::Xor
                    | Binary::ShiftLeft
                    | Binary::ShiftRight
                    | Binary::UnsignedShiftRight => {
                        let lhs = self.read_numeric_int32(lhs_slot, lhs_ty, miss);
                        let rhs = self.read_numeric_int32(rhs_slot, rhs_ty, miss);
                        self.mark_slot_cache_non_owning(frame, lhs_class);
                        self.mark_slot_cache_non_owning(frame, rhs_class);
                        let result = self.bitwise_i32(operation, lhs, rhs, miss);
                        reg(dst).set_i32(self.builder, result);
                    }
                    Binary::Compare(condition) => {
                        let result = self.compare_numbers_typed(
                            lhs_slot, lhs_ty, rhs_slot, rhs_ty, condition, false, miss,
                        );
                        self.mark_slot_cache_non_owning(frame, lhs_class);
                        self.mark_slot_cache_non_owning(frame, rhs_class);
                        reg(dst).set_bool(self.builder, result);
                    }
                    Binary::Add => {
                        let force_f64 = frame.types.is_float_demanded(op_index);
                        if rhs_ty.is_string()
                            && let Some(result) = self.concat_in_loop(
                                frame,
                                op_index,
                                usize::from(dst),
                                lhs_slot,
                                rhs_slot,
                                miss,
                            )
                        {
                            reg(dst).set_pair(self.builder, result);
                            return None;
                        }
                        self.add_typed(
                            reg(dst),
                            lhs_slot,
                            lhs_ty,
                            rhs_slot,
                            rhs_ty,
                            force_f64,
                            miss,
                        );
                        if force_f64 || (lhs_ty.is_number() && rhs_ty.is_number()) {
                            self.mark_slot_cache_non_owning(frame, lhs_class);
                            self.mark_slot_cache_non_owning(frame, rhs_class);
                        }
                    }
                    _ => {
                        let force_f64 = frame.types.is_float_demanded(op_index);
                        self.arithmetic_typed(
                            operation,
                            reg(dst),
                            lhs_slot,
                            lhs_ty,
                            rhs_slot,
                            rhs_ty,
                            force_f64,
                            miss,
                        );
                        self.mark_slot_cache_non_owning(frame, lhs_class);
                        self.mark_slot_cache_non_owning(frame, rhs_class);
                    }
                }
            }
            Primitive::IntegerBranch(lhs, rhs, condition) => {
                if condition == IntCC::NotEqual {
                    let equal = self.equality_typed(
                        reg(lhs),
                        reg_ty(lhs),
                        0,
                        reg(rhs),
                        reg_ty(rhs),
                        0,
                        Equality::Value,
                        false,
                        miss,
                    );
                    return Some((equal, false));
                }
                let lhs_class = frame.classes.register(op_index, lhs);
                let rhs_class = frame.classes.register(op_index, rhs);
                let result = self.compare_numbers_typed(
                    reg(lhs),
                    reg_ty(lhs),
                    reg(rhs),
                    reg_ty(rhs),
                    condition,
                    true,
                    miss,
                );
                self.mark_slot_cache_non_owning(frame, lhs_class);
                self.mark_slot_cache_non_owning(frame, rhs_class);
                return Some((result, true));
            }
            Primitive::BooleanBranch(src, sense) => {
                let src_cls = frame.classes.register(op_index, src);
                if frame.virtual_of(src_cls).is_some() || frame.virtual_array_of(src_cls).is_some()
                {
                    return Some((self.builder.ins().iconst(types::I8, i64::from(sense)), true));
                }
                let truth = self.read_bool_truth(reg(src), reg_ty(src));
                return Some((truth, sense));
            }
            Primitive::NullishBranch(src, include_null) => {
                let src_cls = frame.classes.register(op_index, src);
                if frame.virtual_of(src_cls).is_some() || frame.virtual_array_of(src_cls).is_some()
                {
                    return Some((
                        self.builder
                            .ins()
                            .iconst(types::I8, i64::from(!include_null)),
                        true,
                    ));
                }
                let ty = reg_ty(src);
                if ty.is_nullish() {
                    if include_null {
                        return Some((self.builder.ins().iconst(types::I8, 1), true));
                    }
                    if let Some(bits) = ty.as_const_bits() {
                        return Some((
                            self.builder.ins().iconst(
                                types::I8,
                                i64::from(bits != JsValue::undefined().jit_bits()),
                            ),
                            true,
                        ));
                    }
                } else if ty.is_number() || ty.is_bool() || ty.is_object() || ty.is_string() {
                    return Some((
                        self.builder
                            .ins()
                            .iconst(types::I8, i64::from(!include_null)),
                        true,
                    ));
                } else if ty.is_object_or_null() {
                    if !include_null {
                        return Some((self.builder.ins().iconst(types::I8, 1), true));
                    }
                    let value = reg(src).get_pair(self.builder);
                    let is_null = self.builder.ins().band_imm(value.bits, 1);
                    return Some((
                        self.builder.ins().icmp_imm(IntCC::NotEqual, is_null, 0),
                        true,
                    ));
                }
                let value = reg(src).get_pair(self.builder);
                if include_null {
                    let tag = self.tag(value.bits);
                    return Some((
                        self.builder.ins().icmp_imm(
                            IntCC::Equal,
                            tag,
                            jit_tag(JsValue::JIT_NULLISH_TAG),
                        ),
                        true,
                    ));
                }
                return Some((
                    self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        value.bits,
                        JsValue::undefined().jit_bits() as i64,
                    ),
                    true,
                ));
            }
        }
        None
    }
}
