//! Loose and strict equality.

use super::*;

impl Emitter<'_, '_> {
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
                return (
                    Some(EqOperand::ConstBits(const_bits)),
                    KnownType::Const(const_bits),
                );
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
            let left = self.read_f64(left_slot, left_ty, miss);
            let right = self.read_f64(right_slot, right_ty, miss);
            let float_cc = if invert {
                FloatCC::NotEqual
            } else {
                FloatCC::Equal
            };
            return self.builder.ins().fcmp(float_cc, left, right);
        }
        if matches!(mode, Equality::Strict | Equality::Value)
            && (left_ty.is_word_eq() || right_ty.is_word_eq())
        {
            let left = left_slot.get_pair(self.builder);
            let right = right_slot.get_pair(self.builder);
            return self.builder.ins().icmp(int_cc, left.bits, right.bits);
        }
        if matches!(mode, Equality::Loose) {
            if left_ty.is_nullish() {
                return self.loose_eq_nullish(right_slot, right_ty, invert);
            }
            if right_ty.is_nullish() {
                return self.loose_eq_nullish(left_slot, left_ty, invert);
            }
            if left_ty.is_object() && right_ty.is_object() {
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
            // Inside `fast_block`, `other` is Int32, Null (low32 == 0), or
            // Undefined (low32 == 1). Any other const i32 can compare low 32
            // bits directly without loading a 64-bit NaN-boxed immediate.
            let same_word = if let Some(value) = known_ty.as_const_i32()
                && value != 0
                && value != 1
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
            let known_f64 = self.read_f64(known_slot, known_ty, miss);
            let other_f64 = self.number_unchecked(other);
            let eq = self.builder.ins().fcmp(float_cc, known_f64, other_f64);
            self.builder.ins().jump(joined, &[eq.into()]);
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
                    && value != 0
                    && value != 1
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
        let left_tag = self.tag(left.bits);
        let right_tag = self.tag(right.bits);
        let null_tag = jit_tag(JsValue::JIT_NULLISH_TAG);
        let obj_tag = jit_tag(JsValue::JIT_FIRST_POINTER_TAG);
        let left_nullish = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, left_tag, null_tag);
        let right_nullish = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, right_tag, null_tag);
        let both_nullish = self.builder.ins().band(left_nullish, right_nullish);
        let same_kind = self.builder.ins().icmp(IntCC::Equal, left_tag, right_tag);
        let word_kind = self.tag_range(
            left_tag,
            JsValue::JIT_INT32_TAG,
            JsValue::JIT_FIRST_POINTER_TAG,
        );
        let mut fast = self.builder.ins().band(same_kind, word_kind);
        let same_word = self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
        let non_float = self.builder.ins().icmp_imm(
            IntCC::SignedGreaterThanOrEqual,
            left_tag,
            jit_tag(JsValue::JIT_INT32_TAG),
        );
        let identical_non_float = self.builder.ins().band(same_word, non_float);
        fast = self.builder.ins().bor(fast, identical_non_float);
        let result = self.builder.ins().bor(same_word, both_nullish);
        if !cfg!(feature = "annex-b") {
            let nullish = self.builder.ins().bor(left_nullish, right_nullish);
            fast = self.builder.ins().bor(fast, nullish);
            return self.guarded_loose_equality(left, right, miss, fast, result);
        }
        let left_obj = self.builder.ins().icmp_imm(IntCC::Equal, left_tag, obj_tag);
        let right_obj = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, right_tag, obj_tag);
        let left_non_obj = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, left_tag, obj_tag);
        let right_non_obj = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, right_tag, obj_tag);
        let left_null_non_obj = self.builder.ins().band(left_nullish, right_non_obj);
        let right_null_non_obj = self.builder.ins().band(right_nullish, left_non_obj);
        let null_non_obj = self
            .builder
            .ins()
            .bor(left_null_non_obj, right_null_non_obj);
        fast = self.builder.ins().bor(fast, null_non_obj);

        let fallback = self.builder.create_block();
        let num_block = self.builder.create_block();
        let check_dda = self.builder.create_block();
        let dda_block = self.builder.create_block();
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);
        self.builder
            .ins()
            .brif(fast, joined, &[result.into()], fallback, &[]);
        self.builder.switch_to_block(fallback);
        let both_num = self.both_numbers(left, right);
        self.builder
            .ins()
            .brif(both_num, num_block, &[], check_dda, &[]);
        self.builder.switch_to_block(num_block);
        let num_eq = self.numbers_equal(left, right);
        self.builder.ins().jump(joined, &[num_eq.into()]);
        self.builder.switch_to_block(check_dda);
        let left_null_obj = self.builder.ins().band(left_nullish, right_obj);
        let right_null_obj = self.builder.ins().band(right_nullish, left_obj);
        let null_vs_obj = self.builder.ins().bor(left_null_obj, right_null_obj);
        self.builder
            .ins()
            .brif(null_vs_obj, dda_block, &[], slow, &[]);
        self.builder.switch_to_block(dda_block);
        let obj_bits = self
            .builder
            .ins()
            .select(left_null_obj, right.bits, left.bits);
        let is_dda = self.object_is_html_dda(obj_bits);
        self.builder.ins().jump(joined, &[is_dda.into()]);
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

    fn non_coercing_equality(
        &mut self,
        left: Pair,
        right: Pair,
        mode: Equality,
        miss: Block,
    ) -> Value {
        let same_word = self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
        let left_tag = self.tag(left.bits);
        let right_tag = self.tag(right.bits);
        let same_kind = self.builder.ins().icmp(IntCC::Equal, left_tag, right_tag);
        let numbers = self.both_numbers(left, right);
        let numeric = self.builder.create_block();
        let other = self.builder.create_block();
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);
        self.builder.ins().brif(numbers, numeric, &[], other, &[]);

        // With at least one non-number, different tags imply different
        // types. Only distinct words of the same string, symbol or bigint
        // kind need a helper to decide whether their values are equal.
        self.builder.switch_to_block(other);
        let reference = self.builder.ins().icmp_imm(
            IntCC::SignedGreaterThanOrEqual,
            left_tag,
            jit_tag(JsValue::JIT_STRING_TAG),
        );
        let same_reference_kind = self.builder.ins().band(reference, same_kind);
        let distinct = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, left.bits, right.bits);
        let compare = self.builder.ins().band(same_reference_kind, distinct);
        self.builder
            .ins()
            .brif(compare, slow, &[], joined, &[same_word.into()]);

        // Only two int32s can use word equality here. Strict comparison
        // handles NaN and signed zero with IEEE equality. Value comparison
        // has its own semantics for these cases.
        self.builder.switch_to_block(numeric);
        let integer =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, left_tag, jit_tag(JsValue::JIT_INT32_TAG));
        let both_int = self.builder.ins().band(integer, same_kind);
        if matches!(mode, Equality::Strict) {
            let floats = self.builder.create_block();
            self.builder
                .ins()
                .brif(both_int, joined, &[same_word.into()], floats, &[]);
            self.builder.switch_to_block(floats);
            let equal = self.numbers_equal(left, right);
            self.builder.ins().jump(joined, &[equal.into()]);
        } else {
            self.builder
                .ins()
                .brif(both_int, joined, &[same_word.into()], slow, &[]);
        }
        self.builder.switch_to_block(slow);
        self.with_cold(|this| {
            let equal = this.equality_helper(left, right, mode, miss);
            this.builder.ins().jump(joined, &[equal.into()]);
        });
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    fn guarded_loose_equality(
        &mut self,
        left: Pair,
        right: Pair,
        miss: Block,
        fast: Value,
        result: Value,
    ) -> Value {
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let num_block = self.builder.create_block();
        self.builder.set_cold_block(num_block);
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);
        self.builder
            .ins()
            .brif(fast, joined, &[result.into()], fallback, &[]);
        self.builder.switch_to_block(fallback);
        let both_num = self.both_numbers(left, right);
        self.builder.ins().brif(both_num, num_block, &[], slow, &[]);
        self.builder.switch_to_block(num_block);
        let num_eq = self.numbers_equal(left, right);
        self.builder.ins().jump(joined, &[num_eq.into()]);
        self.builder.switch_to_block(slow);
        self.with_cold(|this| {
            let helper_res = this.equality_helper(left, right, Equality::Loose, miss);
            this.builder.ins().jump(joined, &[helper_res.into()]);
        });
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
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
                reg(dst).set_const(self.builder, bits);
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
                let src_class = frame.classes.register(op_index, src);
                let src = self.read_i32(reg(src), reg_ty(src), miss);
                self.mark_slot_cache_non_owning(frame, src_class);
                let delta = self.builder.ins().iconst(types::I32, i64::from(delta));
                let (result, failed) = self.builder.ins().sadd_overflow(src, delta);
                self.check(failed, miss);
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
                if frame
                    .virtual_of(frame.classes.register(op_index, src))
                    .is_some()
                {
                    return Some((self.builder.ins().iconst(types::I8, i64::from(sense)), true));
                }
                let truth = self.read_bool_truth(reg(src), reg_ty(src));
                return Some((truth, sense));
            }
            Primitive::NullishBranch(src, include_null) => {
                if frame
                    .virtual_of(frame.classes.register(op_index, src))
                    .is_some()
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
                } else if ty.is_number()
                    || ty.is_bool()
                    || ty.is_object()
                    || matches!(ty.kind(), KnownType::String | KnownType::TypeName)
                {
                    return Some((
                        self.builder
                            .ins()
                            .iconst(types::I8, i64::from(!include_null)),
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
