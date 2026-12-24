//! Type checks and conversions on values.

use super::*;

pub(super) const TAG_SHIFT: u32 = {
    const SHIFT: u32 = JsValue::JIT_KIND_MASK.trailing_zeros();
    assert!(SHIFT == 48);
    assert!(JsValue::JIT_KIND_MASK == (0x7FFF_u64 << SHIFT));
    SHIFT
};

#[inline]
pub(super) const fn jit_tag(tag_mask: u64) -> i64 {
    (tag_mask >> TAG_SHIFT) as i64
}

impl Emitter<'_, '_> {
    pub(super) fn borrow_object(&mut self, bits: Value, miss: Block) {
        self.object_roots_emitted = self.object_roots_emitted.wrapping_add(1);
        let index = self.root_count::<true>();
        let full = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            index,
            runtime::MAX_ROOTS as i64,
        );
        self.check(full, miss);
        let slot = self.object_root_slot(index);
        self.builder.ins().store(MemFlags::trusted(), bits, slot, 0);
        let count = self.builder.ins().iadd_imm(index, 1);
        self.set_object_count(count);
    }

    pub(super) fn root_value(&mut self, owner: Value) -> Pair {
        Pair {
            bits: self.builder.ins().load(WORD, MemFlags::trusted(), owner, 0),
        }
    }

    /// Extracts the signed 16-bit NaN-boxing tag via arithmetic right shift by 48.
    ///
    /// Negative floats yield `-32768..-16`, positive floats and canonical `NaN`
    /// yield `0..=0x7FF8`, and tagged kinds yield `0x7FF9..=0x7FFF` (`Int32`, `Bool`,
    /// `Nullish`, `Object`, `String`, `Symbol`, `BigInt`). Every tag test then uses a
    /// compact immediate instead of 64-bit `movabs` masks and constants.
    pub(super) fn tag(&mut self, bits: Value) -> Value {
        self.builder.ins().sshr_imm(bits, i64::from(TAG_SHIFT))
    }

    pub(super) fn read_i32(&mut self, slot: RegSlot, ty: KnownType, miss: Block) -> Value {
        if let Some(value) = ty.as_const_i32() {
            return self.builder.ins().iconst(types::I32, i64::from(value));
        }
        if let RegSlot::I32(var) = slot {
            return self.builder.use_var(var);
        }
        let pair = slot.get_pair(self.builder);
        if ty.is_int32() {
            return self.builder.ins().ireduce(types::I32, pair.bits);
        }
        if let Some(&i32_val) = self.value_knowledge.int32.get(&pair.bits) {
            return i32_val;
        }
        if ty.is_number() && !ty.is_float() {
            let is_float = self.builder.ins().icmp_imm(
                IntCC::SignedLessThan,
                pair.bits,
                JsValue::JIT_INT32_TAG as i64,
            );
            self.check(is_float, miss);
            return self.builder.ins().ireduce(types::I32, pair.bits);
        }
        self.integer(pair, miss)
    }

    /// Reads an `i32` when `miss` is a non-returning deopt block, recording
    /// `(pair.bits -> i32_val)` in `value_knowledge` for dominated uses.
    pub(super) fn read_i32_deopt(&mut self, slot: RegSlot, ty: KnownType, miss: Block) -> Value {
        if let Some(value) = ty.as_const_i32() {
            return self.builder.ins().iconst(types::I32, i64::from(value));
        }
        if let RegSlot::I32(var) = slot {
            return self.builder.use_var(var);
        }
        let pair = slot.get_pair(self.builder);
        if ty.is_int32() {
            return self.builder.ins().ireduce(types::I32, pair.bits);
        }
        if let Some(&i32_val) = self.value_knowledge.int32.get(&pair.bits) {
            return i32_val;
        }
        let val = if ty.is_number() && !ty.is_float() {
            let is_float = self.builder.ins().icmp_imm(
                IntCC::SignedLessThan,
                pair.bits,
                JsValue::JIT_INT32_TAG as i64,
            );
            self.check(is_float, miss);
            self.builder.ins().ireduce(types::I32, pair.bits)
        } else {
            self.integer(pair, miss)
        };
        self.value_knowledge.int32.insert(pair.bits, val);
        val
    }

    /// Returns whether `slot` is guaranteed to hold an exact `i32` either
    /// statically (`ty.is_int32()` / `RegSlot::I32`) or dynamically via
    /// `self.value_knowledge.int32` along the current path.
    pub(super) fn is_known_i32(&mut self, slot: RegSlot, ty: KnownType) -> bool {
        if ty.is_int32() || matches!(slot, RegSlot::I32(_)) {
            return true;
        }
        if let RegSlot::Boxed(boxed) = slot {
            let pair = boxed.get(self.builder);
            return self.value_knowledge.int32.contains_key(&pair.bits);
        }
        false
    }

    pub(super) fn read_exact_index(&mut self, slot: RegSlot, ty: KnownType, miss: Block) -> Value {
        if let Some(value) = ty.as_const_i32() {
            return self.builder.ins().iconst(types::I32, i64::from(value));
        }
        if let RegSlot::I32(var) = slot {
            return self.builder.use_var(var);
        }
        let pair = slot.get_pair(self.builder);
        if ty.is_int32() {
            return self.builder.ins().ireduce(types::I32, pair.bits);
        }
        if let Some(&i32_val) = self.value_knowledge.int32.get(&pair.bits) {
            return i32_val;
        }
        let val = self.exact_index(pair, miss);
        self.value_knowledge.int32.insert(pair.bits, val);
        val
    }

    pub(super) fn read_numeric_int32(
        &mut self,
        slot: RegSlot,
        ty: KnownType,
        miss: Block,
    ) -> Value {
        if let Some(value) = ty.as_const_i32() {
            return self.builder.ins().iconst(types::I32, i64::from(value));
        }
        if let RegSlot::I32(var) = slot {
            return self.builder.use_var(var);
        }
        if ty.is_int32() {
            let pair = slot.get_pair(self.builder);
            return self.builder.ins().ireduce(types::I32, pair.bits);
        }
        if ty.is_float() {
            let number = self.read_f64(slot, ty, miss);
            let wide = self.builder.ins().fcvt_to_sint_sat(WORD, number);
            let low = self.builder.ins().icmp_imm(IntCC::Equal, wide, i64::MIN);
            let high = self.builder.ins().icmp_imm(IntCC::Equal, wide, i64::MAX);
            let saturated = self.builder.ins().bor(low, high);
            self.check(saturated, miss);
            return self.builder.ins().ireduce(types::I32, wide);
        }
        let pair = slot.get_pair(self.builder);
        if let Some(&i32_val) = self.value_knowledge.int32.get(&pair.bits) {
            return i32_val;
        }
        self.numeric_int32(pair, ty.is_number(), miss)
    }

    /// Converts a `KnownType::Number` operand to `f64` inside the cold float
    /// fallback block after `read_i32` branched out. When `other_is_i32` is
    /// true, only this operand could have triggered the branch, so it is
    /// already guaranteed to hold an unboxed IEEE-754 `f64`.
    pub(super) fn read_f64_after_int32_fail(
        &mut self,
        slot: RegSlot,
        ty: KnownType,
        other_is_i32: bool,
        miss: Block,
    ) -> Value {
        if other_is_i32 && ty.is_number() && !ty.is_int32() && !ty.is_float() {
            let pair = slot.get_pair(self.builder);
            return self
                .builder
                .ins()
                .bitcast(types::F64, MemFlags::new(), pair.bits);
        }
        self.read_f64(slot, ty, miss)
    }

    pub(super) fn read_f64(&mut self, slot: RegSlot, ty: KnownType, miss: Block) -> Value {
        if let Some(value) = ty.as_const_f64() {
            return self.builder.ins().f64const(value);
        }
        if let Some(value) = ty.as_const_i32() {
            return self.builder.ins().f64const(f64::from(value));
        }
        match slot {
            RegSlot::F64(var) => return self.builder.use_var(var),
            RegSlot::I32(var) => {
                let value = self.builder.use_var(var);
                return self.builder.ins().fcvt_from_sint(types::F64, value);
            }
            RegSlot::Boxed(_) | RegSlot::Bool(_) => {}
        }
        let pair = slot.get_pair(self.builder);
        self.number_typed(pair, ty, miss)
    }

    pub(super) fn number_typed(&mut self, value: Pair, ty: KnownType, miss: Block) -> Value {
        if let Some(v) = ty.as_const_f64() {
            return self.builder.ins().f64const(v);
        }
        if let Some(v) = ty.as_const_i32() {
            return self.builder.ins().f64const(f64::from(v));
        }
        if ty.is_float() {
            return self
                .builder
                .ins()
                .bitcast(types::F64, MemFlags::new(), value.bits);
        }
        if ty.is_int32() {
            let low = self.builder.ins().ireduce(types::I32, value.bits);
            return self.builder.ins().fcvt_from_sint(types::F64, low);
        }
        if let Some(&i32_val) = self.value_knowledge.int32.get(&value.bits) {
            return self.builder.ins().fcvt_from_sint(types::F64, i32_val);
        }
        if ty.is_number() {
            return self.number_unchecked(value);
        }
        self.number(value, miss)
    }

    pub(super) fn read_bool_truth(&mut self, slot: RegSlot, ty: KnownType) -> Value {
        if let Some(bits) = ty.as_const_bits() {
            if ty.is_bool() {
                return self.builder.ins().iconst(types::I8, (bits & 1) as i64);
            }
            if let Some(v) = ty.as_const_i32() {
                return self.builder.ins().iconst(types::I8, i64::from(v != 0));
            }
            if let Some(v) = ty.as_const_f64() {
                return self
                    .builder
                    .ins()
                    .iconst(types::I8, i64::from(v != 0.0 && !v.is_nan()));
            }
        }
        if ty.is_nullish() {
            return self.builder.ins().iconst(types::I8, 0);
        }
        if ty.is_object() {
            if !cfg!(feature = "annex-b") {
                return self.builder.ins().iconst(types::I8, 1);
            }
            let pair = slot.get_pair(self.builder);
            let is_dda = self.object_is_html_dda(pair.bits);
            return self.builder.ins().icmp_imm(IntCC::Equal, is_dda, 0);
        }
        if !cfg!(feature = "annex-b") && ty.is_object_or_null() {
            // `VALUE_NULL` has bit 0 = 1, while every aligned `JsObject` has bit 0 = 0.
            let pair = slot.get_pair(self.builder);
            let is_null = self.builder.ins().band_imm(pair.bits, 1);
            return self.builder.ins().icmp_imm(IntCC::Equal, is_null, 0);
        }
        match slot {
            RegSlot::Bool(var) => self.builder.use_var(var),
            RegSlot::I32(var) => {
                let value = self.builder.use_var(var);
                self.builder.ins().icmp_imm(IntCC::NotEqual, value, 0)
            }
            RegSlot::F64(var) => {
                let number = self.builder.use_var(var);
                self.number_truth(number)
            }
            RegSlot::Boxed(boxed) => {
                let pair = boxed.get(self.builder);
                if ty.is_bool() {
                    let low = self.builder.ins().ireduce(types::I8, pair.bits);
                    return self.builder.ins().band_imm(low, 1);
                }
                if ty.is_int32() {
                    let low = self.builder.ins().ireduce(types::I32, pair.bits);
                    return self.builder.ins().icmp_imm(IntCC::NotEqual, low, 0);
                }
                if let Some(&i32_val) = self.value_knowledge.int32.get(&pair.bits) {
                    return self.builder.ins().icmp_imm(IntCC::NotEqual, i32_val, 0);
                }
                if ty.is_float() {
                    let number = self
                        .builder
                        .ins()
                        .bitcast(types::F64, MemFlags::new(), pair.bits);
                    return self.number_truth(number);
                }
                self.truth(pair)
            }
        }
    }

    /// `ToBoolean` of a number: false for `NaN` and for both zeros. Cranelift
    /// cannot lower the one comparison that says this, `OrderedNotEqual`, on
    /// ARM. A magnitude above zero says the same.
    fn number_truth(&mut self, number: Value) -> Value {
        let magnitude = self.builder.ins().fabs(number);
        let zero = self.builder.ins().f64const(0.0);
        self.builder
            .ins()
            .fcmp(FloatCC::GreaterThan, magnitude, zero)
    }

    pub(super) fn integer(&mut self, value: Pair, miss: Block) -> Value {
        let tag = self.tag(value.bits);
        let failed =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, tag, jit_tag(JsValue::JIT_INT32_TAG));
        self.check(failed, miss);
        self.builder.ins().ireduce(types::I32, value.bits)
    }

    pub(super) fn exact_index(&mut self, value: Pair, miss: Block) -> Value {
        let tag = self.tag(value.bits);
        let integer = self.builder.ins().ireduce(types::I32, value.bits);
        let is_integer =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, tag, jit_tag(JsValue::JIT_INT32_TAG));
        let double = self.builder.create_block();
        self.builder.set_cold_block(double);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I32);
        self.builder
            .ins()
            .brif(is_integer, joined, &[integer.into()], double, &[]);

        self.builder.switch_to_block(double);
        let prev_cold = std::mem::replace(&mut self.cold, true);
        let non_number = self.builder.ins().icmp_imm(
            IntCC::SignedGreaterThan,
            tag,
            jit_tag(JsValue::JIT_INT32_TAG),
        );
        self.check(non_number, miss);
        // Reject `-0.0` so any value surviving `exact_index` is indistinguishable
        // from its exact `i32` representation for dominated `value_knowledge.int32` uses.
        let neg_zero =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, value.bits, (-0.0_f64).to_bits() as i64);
        self.check(neg_zero, miss);
        let number = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), value.bits);
        let converted = self.builder.ins().fcvt_to_sint_sat(types::I32, number);
        let negative = self
            .builder
            .ins()
            .icmp_imm(IntCC::SignedLessThan, converted, 0);
        self.check(negative, miss);
        let back = self.builder.ins().fcvt_from_sint(types::F64, converted);
        let exact = self.builder.ins().fcmp(FloatCC::Equal, back, number);
        self.builder
            .ins()
            .brif(exact, joined, &[converted.into()], miss, &[]);
        self.cold = prev_cold;

        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    pub(super) fn numeric_int32(&mut self, value: Pair, known_number: bool, miss: Block) -> Value {
        let integer = self.builder.ins().ireduce(types::I32, value.bits);
        let (is_integer, tag) = if known_number {
            let is_integer = self.builder.ins().icmp_imm(
                IntCC::SignedGreaterThanOrEqual,
                value.bits,
                JsValue::JIT_INT32_TAG as i64,
            );
            (is_integer, None)
        } else {
            let tag = self.tag(value.bits);
            let is_integer =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, tag, jit_tag(JsValue::JIT_INT32_TAG));
            (is_integer, Some(tag))
        };
        let double = self.builder.create_block();
        self.builder.set_cold_block(double);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I32);
        self.builder
            .ins()
            .brif(is_integer, joined, &[integer.into()], double, &[]);
        self.builder.switch_to_block(double);
        let prev_cold = std::mem::replace(&mut self.cold, true);
        if let Some(tag) = tag {
            let non_number = self.builder.ins().icmp_imm(
                IntCC::SignedGreaterThan,
                tag,
                jit_tag(JsValue::JIT_INT32_TAG),
            );
            self.check(non_number, miss);
        }
        let number = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), value.bits);
        // Truncate first, then keep the low 32 bits. Leave numbers outside
        // the signed 64-bit range to the interpreter's modulo conversion.
        let wide = self.builder.ins().fcvt_to_sint_sat(WORD, number);
        let low = self.builder.ins().icmp_imm(IntCC::Equal, wide, i64::MIN);
        let high = self.builder.ins().icmp_imm(IntCC::Equal, wide, i64::MAX);
        let saturated = self.builder.ins().bor(low, high);
        self.check(saturated, miss);
        let integer = self.builder.ins().ireduce(types::I32, wide);
        self.builder.ins().jump(joined, &[integer.into()]);
        self.cold = prev_cold;
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    // In signed word order, negative doubles precede positive doubles,
    // canonical NaN and the int32 range. False is the first non-number.
    pub(super) fn is_boxed_number(&mut self, value: Pair) -> Value {
        self.builder.ins().icmp_imm(
            IntCC::SignedLessThan,
            value.bits,
            JsValue::from(false).jit_bits() as i64,
        )
    }

    pub(super) fn number_unchecked(&mut self, value: Pair) -> Value {
        self.boxed_number(value, None)
    }

    pub(super) fn number(&mut self, value: Pair, miss: Block) -> Value {
        self.boxed_number(value, Some(miss))
    }

    fn boxed_number(&mut self, value: Pair, miss: Option<Block>) -> Value {
        let is_float = self.builder.ins().icmp_imm(
            IntCC::SignedLessThan,
            value.bits,
            JsValue::JIT_INT32_TAG as i64,
        );
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let ready = self.builder.create_block();
        self.builder.append_block_param(ready, types::F64);
        let original = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), value.bits);
        self.builder
            .ins()
            .brif(is_float, ready, &[original.into()], slow, &[]);

        self.builder.switch_to_block(slow);
        if let Some(miss) = miss {
            let number = self.is_boxed_number(value);
            let invalid = self.builder.ins().icmp_imm(IntCC::Equal, number, 0);
            self.check(invalid, miss);
        }
        let low = self.builder.ins().ireduce(types::I32, value.bits);
        let converted = self.builder.ins().fcvt_from_sint(types::F64, low);
        self.builder.ins().jump(ready, &[converted.into()]);

        self.builder.switch_to_block(ready);
        self.builder.block_params(ready)[0]
    }

    pub(super) fn float_bits(&mut self, value: Value) -> Value {
        let nan = self.builder.ins().fcmp(FloatCC::Unordered, value, value);
        let bits = self.builder.ins().bitcast(WORD, MemFlags::new(), value);
        let canonical = self.word(JsValue::nan().jit_bits() as usize);
        self.builder.ins().select(nan, canonical, bits)
    }

    pub(super) fn negate_typed(
        &mut self,
        dst: RegSlot,
        ty: KnownType,
        force_f64: bool,
        miss: Block,
    ) {
        if force_f64 || ty.is_float() {
            let input = self.read_f64(dst, ty, miss);
            let negated = self.builder.ins().fneg(input);
            dst.set_f64(self.builder, negated);
            return;
        }
        if ty.is_int32() {
            let float = self.builder.create_block();
            self.builder.set_cold_block(float);
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, WORD);
            let integer = self.read_i32_deopt(dst, ty, miss);
            let min = self
                .builder
                .ins()
                .icmp_imm(IntCC::Equal, integer, i64::from(i32::MIN));
            self.check(min, miss);
            let zero = self.builder.ins().icmp_imm(IntCC::Equal, integer, 0);
            self.check(zero, float);
            let negated = self.builder.ins().ineg(integer);
            let bits = self.integer_value(negated).bits;
            self.builder.ins().jump(joined, &[bits.into()]);
            self.builder.switch_to_block(float);
            let neg_zero = self.builder.ins().f64const(-0.0);
            let bits = self.builder.ins().bitcast(WORD, MemFlags::new(), neg_zero);
            self.builder.ins().jump(joined, &[bits.into()]);
            self.builder.switch_to_block(joined);
            let pair = Pair::block_params(self.builder, joined);
            dst.set_pair(self.builder, pair);
            return;
        }
        let value = dst.get_pair(self.builder);
        let negated = self.negate(value, miss);
        dst.set_pair(self.builder, negated);
    }

    pub(super) fn negate(&mut self, value: Pair, miss: Block) -> Pair {
        let float = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        let integer = self.integer(value, float);
        let min = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, integer, i64::from(i32::MIN));
        self.check(min, miss);
        let zero = self.builder.ins().icmp_imm(IntCC::Equal, integer, 0);
        self.check(zero, float);
        let negated = self.builder.ins().ineg(integer);
        let bits = self.integer_value(negated).bits;
        self.builder.ins().jump(joined, &[bits.into()]);
        self.builder.switch_to_block(float);
        let input = self.number(value, miss);
        let negated = self.builder.ins().fneg(input);
        let bits = self.float_bits(negated);
        self.builder.ins().jump(joined, &[bits.into()]);
        self.builder.switch_to_block(joined);
        Pair::block_params(self.builder, joined)
    }

    pub(super) fn integer_value(&mut self, value: Value) -> Pair {
        let payload = self.builder.ins().uextend(WORD, value);
        let bits = self
            .builder
            .ins()
            .bor_imm(payload, JsValue::JIT_INT32_TAG as i64);
        Pair { bits }
    }

    /// Loads `object.is_html_dda()` (`0` or `1` as `I8`) directly from the object's packed vtable tag.
    pub(super) fn object_is_html_dda(&mut self, bits: Value) -> Value {
        let ptr = self
            .builder
            .ins()
            .band_imm(bits, JsValue::JIT_POINTER_MASK as i64);
        let tag = self.builder.ins().load(
            types::I32,
            MemFlags::trusted(),
            ptr,
            JsObject::JIT_VTABLE_TAG_OFFSET as i32,
        );
        let dda_bit = self
            .builder
            .ins()
            .band_imm(tag, i64::from(VTABLE_FLAG_HTML_DDA));
        self.builder.ins().icmp_imm(IntCC::NotEqual, dda_bit, 0)
    }

    /// Evaluates `value == null` (or `value != null` when `invert` is true) inline,
    /// including Annex B `[[IsHTMLDDA]]` objects without invoking the C equality helper.
    pub(super) fn loose_eq_nullish(&mut self, slot: RegSlot, ty: KnownType, invert: bool) -> Value {
        if ty.is_nullish() {
            return self.builder.ins().iconst(types::I8, i64::from(!invert));
        }
        if ty.is_number()
            || ty.is_bool()
            || matches!(ty.kind(), KnownType::String | KnownType::TypeName)
        {
            return self.builder.ins().iconst(types::I8, i64::from(invert));
        }
        let pair = slot.get_pair(self.builder);
        if ty.is_object() {
            if !cfg!(feature = "annex-b") {
                return self.builder.ins().iconst(types::I8, i64::from(invert));
            }
            let dda = self.object_is_html_dda(pair.bits);
            return if invert {
                self.builder.ins().bxor_imm(dda, 1)
            } else {
                dda
            };
        }
        if !cfg!(feature = "annex-b") && ty.is_object_or_null() {
            let cc = if invert {
                IntCC::Equal
            } else {
                IntCC::NotEqual
            };
            let is_null = self.builder.ins().band_imm(pair.bits, 1);
            return self.builder.ins().icmp_imm(cc, is_null, 0);
        }
        let tag = self.tag(pair.bits);
        let nullish_cc = if invert {
            IntCC::NotEqual
        } else {
            IntCC::Equal
        };
        let is_nullish =
            self.builder
                .ins()
                .icmp_imm(nullish_cc, tag, jit_tag(JsValue::JIT_NULLISH_TAG));
        if !cfg!(feature = "annex-b") {
            return is_nullish;
        }
        let is_obj =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, tag, jit_tag(JsValue::JIT_FIRST_POINTER_TAG));
        let obj_block = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.append_block_param(done, types::I8);
        self.builder
            .ins()
            .brif(is_obj, obj_block, &[], done, &[is_nullish.into()]);
        self.builder.switch_to_block(obj_block);
        let is_dda = self.object_is_html_dda(pair.bits);
        let obj_res = if invert {
            self.builder.ins().bxor_imm(is_dda, 1)
        } else {
            is_dda
        };
        self.builder.ins().jump(done, &[obj_res.into()]);
        self.builder.switch_to_block(done);
        self.builder.block_params(done)[0]
    }

    pub(super) fn truth(&mut self, value: Pair) -> Value {
        let tag = self.tag(value.bits);
        let null = JsValue::JIT_NULLISH_TAG;
        let object = JsValue::JIT_FIRST_POINTER_TAG;
        let last = if cfg!(feature = "annex-b") {
            null
        } else {
            object
        };
        let fast = self.tag_range(tag, JsValue::JIT_INT32_TAG, last);
        let payload = self.builder.ins().ireduce(types::I32, value.bits);
        let nonzero = self.builder.ins().icmp_imm(IntCC::NotEqual, payload, 0);
        let nonnull = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, tag, jit_tag(null));
        let mut truth = self.builder.ins().band(nonzero, nonnull);
        if !cfg!(feature = "annex-b") {
            let is_object = self
                .builder
                .ins()
                .icmp_imm(IntCC::Equal, tag, jit_tag(object));
            truth = self.builder.ins().bor(truth, is_object);
        }
        let fallback = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);
        self.builder
            .ins()
            .brif(fast, joined, &[truth.into()], fallback, &[]);
        self.builder.switch_to_block(fallback);
        if cfg!(feature = "annex-b") {
            let is_object = self
                .builder
                .ins()
                .icmp_imm(IntCC::Equal, tag, jit_tag(object));
            let obj_block = self.builder.create_block();
            let non_obj = self.builder.create_block();
            self.builder
                .ins()
                .brif(is_object, obj_block, &[], non_obj, &[]);
            self.builder.switch_to_block(obj_block);
            let is_dda = self.object_is_html_dda(value.bits);
            let obj_truth = self.builder.ins().icmp_imm(IntCC::Equal, is_dda, 0);
            self.builder.ins().jump(joined, &[obj_truth.into()]);
            self.builder.switch_to_block(non_obj);
        }
        let is_float = self.builder.ins().icmp_imm(
            IntCC::SignedLessThan,
            tag,
            jit_tag(JsValue::JIT_INT32_TAG),
        );
        let float_block = self.builder.create_block();
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        self.builder
            .ins()
            .brif(is_float, float_block, &[], slow, &[]);
        self.builder.switch_to_block(float_block);
        let number = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), value.bits);
        let float_truth = self.number_truth(number);
        self.builder.ins().jump(joined, &[float_truth.into()]);
        self.builder.switch_to_block(slow);
        let value = self.helper(
            self.signatures.truth,
            truthy as *const () as usize,
            &[value.bits],
        );
        self.builder.ins().jump(joined, &[value.into()]);
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    pub(super) fn tag_range(&mut self, tag: Value, first: u64, last: u64) -> Value {
        let first_tag = jit_tag(first);
        let last_tag = jit_tag(last);
        let offset = self.builder.ins().iadd_imm(tag, -first_tag);
        self.builder
            .ins()
            .icmp_imm(IntCC::UnsignedLessThanOrEqual, offset, last_tag - first_tag)
    }
}
