//! Type checks and conversions on values.

use super::*;

impl Emitter<'_, '_> {
    pub(super) fn borrow_object(&mut self, bits: Value, miss: Block) -> Value {
        self.roots_emitted = self.roots_emitted.wrapping_add(1);
        let index = self.root_count::<true>();
        let full = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            index,
            runtime::MAX_ROOTS as i64,
        );
        self.check(full, miss);
        let owner = self.object_root_slot(index);
        self.builder
            .ins()
            .store(MemFlags::trusted(), bits, owner, 0);
        let count = self.builder.ins().iadd_imm(index, 1);
        self.set_object_count(count);
        owner
    }

    pub(super) fn root_value(&mut self, owner: Value) -> Pair {
        Pair {
            bits: self.builder.ins().load(WORD, MemFlags::trusted(), owner, 0),
            owner,
        }
    }

    pub(super) fn kind(&mut self, bits: Value) -> Value {
        self.builder
            .ins()
            .band_imm(bits, JsValue::JIT_KIND_MASK as i64)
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
        self.integer(pair, miss)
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
        self.exact_index(pair, miss)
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
        self.numeric_int32(pair, miss)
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
        match slot {
            RegSlot::Bool(var) => self.builder.use_var(var),
            RegSlot::I32(var) => {
                let value = self.builder.use_var(var);
                self.builder.ins().icmp_imm(IntCC::NotEqual, value, 0)
            }
            RegSlot::F64(var) => {
                let number = self.builder.use_var(var);
                let abs = self.builder.ins().fabs(number);
                let zero = self.builder.ins().f64const(0.0);
                self.builder.ins().fcmp(FloatCC::GreaterThan, abs, zero)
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
                if ty.is_float() {
                    let number = self
                        .builder
                        .ins()
                        .bitcast(types::F64, MemFlags::new(), pair.bits);
                    let abs = self.builder.ins().fabs(number);
                    let zero = self.builder.ins().f64const(0.0);
                    return self.builder.ins().fcmp(FloatCC::GreaterThan, abs, zero);
                }
                self.truth(pair)
            }
        }
    }

    pub(super) fn integer(&mut self, value: Pair, miss: Block) -> Value {
        // Integer tags have a clear sign bit. Compare the high word with an
        // immediate so neither the kind mask nor the full tag needs a load.
        const SHIFT: u32 = JsValue::JIT_KIND_MASK.trailing_zeros();
        const TAG: i64 = (JsValue::JIT_INT32_TAG >> SHIFT) as i64;
        let tag = self.builder.ins().ushr_imm(value.bits, i64::from(SHIFT));
        let failed = self.builder.ins().icmp_imm(IntCC::NotEqual, tag, TAG);
        self.check(failed, miss);
        self.builder.ins().ireduce(types::I32, value.bits)
    }

    pub(super) fn exact_index(&mut self, value: Pair, miss: Block) -> Value {
        let kind = self.kind(value.bits);
        let integer = self.builder.ins().ireduce(types::I32, value.bits);
        let is_integer =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, kind, JsValue::JIT_INT32_TAG as i64);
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
            IntCC::UnsignedGreaterThan,
            kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        self.check(non_number, miss);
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

    pub(super) fn numeric_int32(&mut self, value: Pair, miss: Block) -> Value {
        let kind = self.kind(value.bits);
        let integer = self.builder.ins().ireduce(types::I32, value.bits);
        let is_integer =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, kind, JsValue::JIT_INT32_TAG as i64);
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
            IntCC::UnsignedGreaterThan,
            kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        self.check(non_number, miss);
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
            let integer = self.read_i32(dst, ty, miss);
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
            let pair = Pair::block_params_with_primitive(self.builder, joined);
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
        Pair::block_params_with_primitive(self.builder, joined)
    }

    pub(super) fn integer_value(&mut self, value: Value) -> Pair {
        let payload = self.builder.ins().uextend(WORD, value);
        let bits = self
            .builder
            .ins()
            .bor_imm(payload, JsValue::JIT_INT32_TAG as i64);
        Pair {
            bits,
            owner: self.word(0),
        }
    }

    /// Loads `object.vtable().is_html_dda` (`0` or `1` as `I8`) from a known-object NaN-boxed word.
    pub(super) fn object_is_html_dda(&mut self, bits: Value) -> Value {
        let ptr = self
            .builder
            .ins()
            .band_imm(bits, JsValue::JIT_POINTER_MASK as i64);
        let vtable = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            ptr,
            JsObject::JIT_VTABLE_OFFSET as i32,
        );
        self.builder.ins().load(
            types::I8,
            MemFlags::trusted(),
            vtable,
            offset_of!(InternalObjectMethods, is_html_dda) as i32,
        )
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
        let kind = self.kind(pair.bits);
        let nullish_cc = if invert {
            IntCC::NotEqual
        } else {
            IntCC::Equal
        };
        let is_nullish =
            self.builder
                .ins()
                .icmp_imm(nullish_cc, kind, JsValue::JIT_NULLISH_TAG as i64);
        if !cfg!(feature = "annex-b") {
            return is_nullish;
        }
        let is_obj =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, kind, JsValue::JIT_FIRST_POINTER_TAG as i64);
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
        let kind = self.kind(value.bits);
        let null = JsValue::JIT_NULLISH_TAG;
        let object = JsValue::JIT_FIRST_POINTER_TAG;
        let last = if cfg!(feature = "annex-b") {
            null
        } else {
            object
        };
        let fast = self.kind_range(kind, JsValue::JIT_INT32_TAG, last);
        let payload = self.builder.ins().ireduce(types::I32, value.bits);
        let nonzero = self.builder.ins().icmp_imm(IntCC::NotEqual, payload, 0);
        let nonnull = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, kind, null as i64);
        let mut truth = self.builder.ins().band(nonzero, nonnull);
        if !cfg!(feature = "annex-b") {
            let is_object = self
                .builder
                .ins()
                .icmp_imm(IntCC::Equal, kind, object as i64);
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
                .icmp_imm(IntCC::Equal, kind, object as i64);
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
            IntCC::UnsignedLessThan,
            kind,
            JsValue::JIT_INT32_TAG as i64,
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
        let abs = self.builder.ins().fabs(number);
        let zero = self.builder.ins().f64const(0.0);
        let float_truth = self.builder.ins().fcmp(FloatCC::GreaterThan, abs, zero);
        self.builder.ins().jump(joined, &[float_truth.into()]);
        self.builder.switch_to_block(slow);
        let value = self.helper(
            self.signatures.truth,
            truthy as *const () as usize,
            &[value.bits, value.owner],
        );
        self.builder.ins().jump(joined, &[value.into()]);
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    pub(super) fn kind_range(&mut self, kind: Value, first: u64, last: u64) -> Value {
        let offset = self.builder.ins().iadd_imm(kind, -(first as i64));
        self.builder.ins().icmp_imm(
            IntCC::UnsignedLessThanOrEqual,
            offset,
            (last - first) as i64,
        )
    }
}
