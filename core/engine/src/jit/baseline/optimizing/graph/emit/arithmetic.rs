//! Arithmetic, bit operations and numeric comparison.

use super::*;

impl Emitter<'_, '_> {
    pub(super) fn bitwise_i32(
        &mut self,
        operation: Binary,
        lhs: Value,
        rhs: Value,
        miss: Block,
    ) -> Value {
        match operation {
            Binary::And => self.builder.ins().band(lhs, rhs),
            Binary::Or => self.builder.ins().bor(lhs, rhs),
            Binary::Xor => self.builder.ins().bxor(lhs, rhs),
            Binary::ShiftLeft => self.builder.ins().ishl(lhs, rhs),
            Binary::ShiftRight => self.builder.ins().sshr(lhs, rhs),
            Binary::UnsignedShiftRight => {
                let result = self.builder.ins().ushr(lhs, rhs);
                let wide = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::SignedLessThan, result, 0);
                self.check(wide, miss);
                result
            }
            _ => unreachable!("bitwise operation"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_boxed_f64_pair_fast(
        &mut self,
        lhs: Pair,
        lhs_kind: Value,
        lhs_ty: KnownType,
        rhs: Pair,
        rhs_kind: Value,
        rhs_ty: KnownType,
        non_number: Block,
    ) -> (Value, Value) {
        let lhs_is_float = self.builder.ins().icmp_imm(
            IntCC::UnsignedLessThan,
            lhs_kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        let rhs_is_float = self.builder.ins().icmp_imm(
            IntCC::UnsignedLessThan,
            rhs_kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        let both_float = self.builder.ins().band(lhs_is_float, rhs_is_float);
        let fast = self.builder.create_block();
        let mixed = self.builder.create_block();
        self.builder.set_cold_block(mixed);
        let ready = self.builder.create_block();
        self.builder.append_block_param(ready, types::F64);
        self.builder.append_block_param(ready, types::F64);
        self.builder.ins().brif(both_float, fast, &[], mixed, &[]);

        self.builder.switch_to_block(fast);
        let lf = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), lhs.bits);
        let rf = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), rhs.bits);
        self.builder.ins().jump(ready, &[lf.into(), rf.into()]);

        self.builder.switch_to_block(mixed);
        if !lhs_ty.is_number() {
            let lhs_bad = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThan,
                lhs_kind,
                JsValue::JIT_INT32_TAG as i64,
            );
            self.check(lhs_bad, non_number);
        }
        if !rhs_ty.is_number() {
            let rhs_bad = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThan,
                rhs_kind,
                JsValue::JIT_INT32_TAG as i64,
            );
            self.check(rhs_bad, non_number);
        }
        let l_low = self.builder.ins().ireduce(types::I32, lhs.bits);
        let l_conv = self.builder.ins().fcvt_from_sint(types::F64, l_low);
        let l_orig = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), lhs.bits);
        let l_val = self.builder.ins().select(lhs_is_float, l_orig, l_conv);
        let r_low = self.builder.ins().ireduce(types::I32, rhs.bits);
        let r_conv = self.builder.ins().fcvt_from_sint(types::F64, r_low);
        let r_orig = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), rhs.bits);
        let r_val = self.builder.ins().select(rhs_is_float, r_orig, r_conv);
        self.builder
            .ins()
            .jump(ready, &[l_val.into(), r_val.into()]);

        self.builder.switch_to_block(ready);
        let &[left, right] = self.builder.block_params(ready) else {
            unreachable!()
        };
        (left, right)
    }

    pub(super) fn read_non_int32_boxed_f64(
        &mut self,
        pair: Pair,
        kind: Value,
        ty: KnownType,
        non_number: Block,
    ) -> Value {
        // Caller proved `kind != JIT_INT32_TAG`, so any numeric value here is
        // already an unboxed IEEE-754 f64 with no int32 conversion needed.
        if !ty.is_number() {
            let bad = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThan,
                kind,
                JsValue::JIT_INT32_TAG as i64,
            );
            self.check(bad, non_number);
        }
        self.builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), pair.bits)
    }

    pub(super) fn is_boxed_unknown_or_number(slot: RegSlot, ty: KnownType) -> bool {
        matches!(slot, RegSlot::Boxed(_))
            && !ty.is_int32()
            && !ty.is_float()
            && ty.as_const_i32().is_none()
            && ty.as_const_f64().is_none()
    }

    pub(super) fn read_f64_pair(
        &mut self,
        lhs_slot: RegSlot,
        lhs_ty: KnownType,
        rhs_slot: RegSlot,
        rhs_ty: KnownType,
        miss: Block,
    ) -> (Value, Value) {
        if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
            && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
        {
            let lhs = lhs_slot.get_pair(self.builder);
            let rhs = rhs_slot.get_pair(self.builder);
            let lhs_kind = self.kind(lhs.bits);
            let rhs_kind = self.kind(rhs.bits);
            return self
                .read_boxed_f64_pair_fast(lhs, lhs_kind, lhs_ty, rhs, rhs_kind, rhs_ty, miss);
        }
        let left = self.read_f64(lhs_slot, lhs_ty, miss);
        let right = self.read_f64(rhs_slot, rhs_ty, miss);
        (left, right)
    }

    pub(super) fn is_known_int32_operand(slot: RegSlot, ty: KnownType) -> bool {
        matches!(slot, RegSlot::I32(_)) || ty.is_int32() || ty.as_const_i32().is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_typed(
        &mut self,
        dst: RegSlot,
        lhs_slot: RegSlot,
        lhs_ty: KnownType,
        rhs_slot: RegSlot,
        rhs_ty: KnownType,
        force_f64: bool,
        miss: Block,
    ) {
        if matches!(lhs_ty.kind(), KnownType::String | KnownType::TypeName)
            || matches!(rhs_ty.kind(), KnownType::String | KnownType::TypeName)
        {
            let lhs = lhs_slot.get_pair(self.builder);
            let rhs = rhs_slot.get_pair(self.builder);
            let owner = self.helper(
                self.signatures.global,
                concat_strings as *const () as usize,
                &[self.activation, lhs.bits, lhs.owner, rhs.bits, rhs.owner],
            );
            self.require_nonzero(owner, miss);
            self.invalidate_slot_cache_gc();
            let value = self.root_value(owner);
            dst.set_pair(self.builder, value);
            return;
        }
        if force_f64
            || (lhs_ty.is_number()
                && rhs_ty.is_number()
                && (lhs_ty.is_float() || rhs_ty.is_float()))
        {
            let (left, right) = self.read_f64_pair(lhs_slot, lhs_ty, rhs_slot, rhs_ty, miss);
            let result = self.builder.ins().fadd(left, right);
            dst.set_f64(self.builder, result);
            return;
        }
        if lhs_ty.is_float() || rhs_ty.is_float() {
            let string = self.builder.create_block();
            self.builder.set_cold_block(string);
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, WORD);
            self.builder.append_block_param(joined, WORD);
            let zero = self.word(0);

            let left = self.read_f64(lhs_slot, lhs_ty, string);
            let right = self.read_f64(rhs_slot, rhs_ty, string);
            let result = self.builder.ins().fadd(left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(string);
            let lhs = lhs_slot.get_pair(self.builder);
            let rhs = rhs_slot.get_pair(self.builder);
            let owner = self.helper(
                self.signatures.global,
                concat_strings as *const () as usize,
                &[self.activation, lhs.bits, lhs.owner, rhs.bits, rhs.owner],
            );
            self.require_nonzero(owner, miss);
            self.invalidate_slot_cache_gc();
            let value = self.root_value(owner);
            self.builder
                .ins()
                .jump(joined, &[value.bits.into(), value.owner.into()]);

            self.builder.switch_to_block(joined);
            let pair = Pair::block_params(self.builder, joined);
            dst.set_pair(self.builder, pair);
            return;
        }
        if lhs_ty.is_int32() && rhs_ty.is_int32() {
            let float = self.builder.create_block();
            self.builder.set_cold_block(float);
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, WORD);

            let left = self.read_i32(lhs_slot, lhs_ty, miss);
            let right = self.read_i32(rhs_slot, rhs_ty, miss);
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, Binary::Add, left, right);
            self.check(needs_float, float);
            let bits = self.integer_value(result).bits;
            self.builder.ins().jump(joined, &[bits.into()]);

            self.builder.switch_to_block(float);
            let left = self.builder.ins().fcvt_from_sint(types::F64, left);
            let right = self.builder.ins().fcvt_from_sint(types::F64, right);
            let sum = self.builder.ins().fadd(left, right);
            let bits = self.float_bits(sum);
            self.builder.ins().jump(joined, &[bits.into()]);

            self.builder.switch_to_block(joined);
            let pair = Pair::block_params_with_primitive(self.builder, joined);
            dst.set_pair(self.builder, pair);
            return;
        }
        if lhs_ty.is_number() && rhs_ty.is_number() {
            let float = self.builder.create_block();
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, WORD);

            if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
                && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
            {
                let int_block = self.builder.create_block();
                let int_ovf = self.builder.create_block();
                self.builder.set_cold_block(int_ovf);
                let lhs = lhs_slot.get_pair(self.builder);
                let rhs = rhs_slot.get_pair(self.builder);
                let lhs_kind = self.kind(lhs.bits);
                let rhs_kind = self.kind(rhs.bits);
                let lhs_int = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    lhs_kind,
                    JsValue::JIT_INT32_TAG as i64,
                );
                let rhs_int = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    rhs_kind,
                    JsValue::JIT_INT32_TAG as i64,
                );
                let both_int = self.builder.ins().band(lhs_int, rhs_int);
                self.builder
                    .ins()
                    .brif(both_int, int_block, &[], float, &[]);

                self.builder.switch_to_block(int_block);
                let left = self.builder.ins().ireduce(types::I32, lhs.bits);
                let right = self.builder.ins().ireduce(types::I32, rhs.bits);
                let (result, needs_float) =
                    checked_integer_arithmetic(self.builder, Binary::Add, left, right);
                self.check(needs_float, int_ovf);
                let bits = self.integer_value(result).bits;
                self.builder.ins().jump(joined, &[bits.into()]);

                self.builder.switch_to_block(int_ovf);
                let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
                let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
                let sum = self.builder.ins().fadd(lf, rf);
                let bits = self.float_bits(sum);
                self.builder.ins().jump(joined, &[bits.into()]);

                self.builder.switch_to_block(float);
                let (left, right) = self
                    .read_boxed_f64_pair_fast(lhs, lhs_kind, lhs_ty, rhs, rhs_kind, rhs_ty, miss);
                let sum = self.builder.ins().fadd(left, right);
                let bits = self.float_bits(sum);
                self.builder.ins().jump(joined, &[bits.into()]);
            } else {
                let left = self.read_i32(lhs_slot, lhs_ty, float);
                let right = self.read_i32(rhs_slot, rhs_ty, float);
                let (result, needs_float) =
                    checked_integer_arithmetic(self.builder, Binary::Add, left, right);
                self.check(needs_float, float);
                let bits = self.integer_value(result).bits;
                self.builder.ins().jump(joined, &[bits.into()]);

                self.builder.switch_to_block(float);
                let left = self.read_f64(lhs_slot, lhs_ty, miss);
                let right = self.read_f64(rhs_slot, rhs_ty, miss);
                let sum = self.builder.ins().fadd(left, right);
                let bits = self.float_bits(sum);
                self.builder.ins().jump(joined, &[bits.into()]);
            }

            self.builder.switch_to_block(joined);
            let pair = Pair::block_params_with_primitive(self.builder, joined);
            dst.set_pair(self.builder, pair);
            return;
        }
        let float = self.builder.create_block();
        let string = self.builder.create_block();
        self.builder.set_cold_block(string);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        self.builder.append_block_param(joined, WORD);
        let zero = self.word(0);

        if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
            && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let int_ovf = self.builder.create_block();
            self.builder.set_cold_block(int_ovf);
            let lhs = lhs_slot.get_pair(self.builder);
            let rhs = rhs_slot.get_pair(self.builder);
            let lhs_kind = self.kind(lhs.bits);
            let rhs_kind = self.kind(rhs.bits);
            let lhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_kind, JsValue::JIT_INT32_TAG as i64);
            let rhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, rhs_kind, JsValue::JIT_INT32_TAG as i64);
            let both_int = self.builder.ins().band(lhs_int, rhs_int);
            self.builder
                .ins()
                .brif(both_int, int_block, &[], float, &[]);

            self.builder.switch_to_block(int_block);
            let left = self.builder.ins().ireduce(types::I32, lhs.bits);
            let right = self.builder.ins().ireduce(types::I32, rhs.bits);
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, Binary::Add, left, right);
            self.check(needs_float, int_ovf);
            let bits = self.integer_value(result).bits;
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(int_ovf);
            let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
            let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
            let result = self.builder.ins().fadd(lf, rf);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(float);
            let (left, right) =
                self.read_boxed_f64_pair_fast(lhs, lhs_kind, lhs_ty, rhs, rhs_kind, rhs_ty, string);
            let result = self.builder.ins().fadd(left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);
        } else if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
            && Self::is_known_int32_operand(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let int_ovf = self.builder.create_block();
            self.builder.set_cold_block(int_ovf);
            let lhs = lhs_slot.get_pair(self.builder);
            let lhs_kind = self.kind(lhs.bits);
            let lhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_kind, JsValue::JIT_INT32_TAG as i64);
            self.builder.ins().brif(lhs_int, int_block, &[], float, &[]);

            self.builder.switch_to_block(int_block);
            let left = self.builder.ins().ireduce(types::I32, lhs.bits);
            let right = self.read_i32(rhs_slot, rhs_ty, miss);
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, Binary::Add, left, right);
            self.check(needs_float, int_ovf);
            let bits = self.integer_value(result).bits;
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(int_ovf);
            let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
            let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
            let result = self.builder.ins().fadd(lf, rf);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(float);
            let left = self.read_non_int32_boxed_f64(lhs, lhs_kind, lhs_ty, string);
            let right = self.read_f64(rhs_slot, rhs_ty, string);
            let result = self.builder.ins().fadd(left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);
        } else if Self::is_known_int32_operand(lhs_slot, lhs_ty)
            && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let int_ovf = self.builder.create_block();
            self.builder.set_cold_block(int_ovf);
            let rhs = rhs_slot.get_pair(self.builder);
            let rhs_kind = self.kind(rhs.bits);
            let rhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, rhs_kind, JsValue::JIT_INT32_TAG as i64);
            self.builder.ins().brif(rhs_int, int_block, &[], float, &[]);

            self.builder.switch_to_block(int_block);
            let left = self.read_i32(lhs_slot, lhs_ty, miss);
            let right = self.builder.ins().ireduce(types::I32, rhs.bits);
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, Binary::Add, left, right);
            self.check(needs_float, int_ovf);
            let bits = self.integer_value(result).bits;
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(int_ovf);
            let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
            let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
            let result = self.builder.ins().fadd(lf, rf);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(float);
            let left = self.read_f64(lhs_slot, lhs_ty, string);
            let right = self.read_non_int32_boxed_f64(rhs, rhs_kind, rhs_ty, string);
            let result = self.builder.ins().fadd(left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);
        } else {
            let left = self.read_i32(lhs_slot, lhs_ty, float);
            let right = self.read_i32(rhs_slot, rhs_ty, float);
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, Binary::Add, left, right);
            self.check(needs_float, float);
            let bits = self.integer_value(result).bits;
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(float);
            let left = self.read_f64(lhs_slot, lhs_ty, string);
            let right = self.read_f64(rhs_slot, rhs_ty, string);
            let result = self.builder.ins().fadd(left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);
        }

        self.builder.switch_to_block(string);
        let lhs = lhs_slot.get_pair(self.builder);
        let rhs = rhs_slot.get_pair(self.builder);
        let owner = self.helper(
            self.signatures.global,
            concat_strings as *const () as usize,
            &[self.activation, lhs.bits, lhs.owner, rhs.bits, rhs.owner],
        );
        self.require_nonzero(owner, miss);
        self.invalidate_slot_cache_gc();
        let value = self.root_value(owner);
        self.builder
            .ins()
            .jump(joined, &[value.bits.into(), value.owner.into()]);

        self.builder.switch_to_block(joined);
        let pair = Pair::block_params(self.builder, joined);
        dst.set_pair(self.builder, pair);
    }

    pub(super) fn emit_int32_arithmetic_body(
        &mut self,
        operation: Binary,
        left: Value,
        right: Value,
        joined: Block,
        overflow_float: Block,
    ) {
        if matches!(operation, Binary::Div) {
            // An exact int32 quotient stays an int32, as in the VM. A zero
            // dividend with a negative divisor gives `-0`, so it divides as
            // doubles with every other inexact pair. The hardware division
            // is skipped for the pairs that trap, a zero divisor and
            // `i32::MIN / -1`.
            let divisor_zero = self.builder.ins().icmp_imm(IntCC::Equal, right, 0);
            let minimum = self
                .builder
                .ins()
                .icmp_imm(IntCC::Equal, left, i64::from(i32::MIN));
            let negative_one = self.builder.ins().icmp_imm(IntCC::Equal, right, -1);
            let overflow = self.builder.ins().band(minimum, negative_one);
            let dividend_zero = self.builder.ins().icmp_imm(IntCC::Equal, left, 0);
            let divisor_negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, right, 0);
            let negative_zero = self.builder.ins().band(dividend_zero, divisor_negative);
            let traps = self.builder.ins().bor(divisor_zero, overflow);
            let traps = self.builder.ins().bor(traps, negative_zero);
            self.check(traps, overflow_float);
            let quotient = self.builder.ins().sdiv(left, right);
            let product = self.builder.ins().imul(quotient, right);
            let inexact = self.builder.ins().icmp(IntCC::NotEqual, product, left);
            self.check(inexact, overflow_float);
            let bits = self.integer_value(quotient).bits;
            self.builder.ins().jump(joined, &[bits.into()]);
        } else {
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, operation, left, right);
            self.check(needs_float, overflow_float);
            let bits = self.integer_value(result).bits;
            self.builder.ins().jump(joined, &[bits.into()]);
        }
    }

    pub(super) fn emit_f64_arithmetic_op(
        &mut self,
        operation: Binary,
        left: Value,
        right: Value,
    ) -> Value {
        match operation {
            Binary::Sub => self.builder.ins().fsub(left, right),
            Binary::Mul => self.builder.ins().fmul(left, right),
            Binary::Div => self.builder.ins().fdiv(left, right),
            _ => unreachable!("arithmetic operation"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn arithmetic_typed(
        &mut self,
        operation: Binary,
        dst: RegSlot,
        lhs_slot: RegSlot,
        lhs_ty: KnownType,
        rhs_slot: RegSlot,
        rhs_ty: KnownType,
        force_f64: bool,
        miss: Block,
    ) {
        if force_f64 || lhs_ty.is_float() || rhs_ty.is_float() {
            let (left, right) = self.read_f64_pair(lhs_slot, lhs_ty, rhs_slot, rhs_ty, miss);
            let result = self.emit_f64_arithmetic_op(operation, left, right);
            dst.set_f64(self.builder, result);
            return;
        }
        let float = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
            && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let int_ovf = self.builder.create_block();
            self.builder.set_cold_block(int_ovf);
            let lhs = lhs_slot.get_pair(self.builder);
            let rhs = rhs_slot.get_pair(self.builder);
            let lhs_kind = self.kind(lhs.bits);
            let rhs_kind = self.kind(rhs.bits);
            let lhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_kind, JsValue::JIT_INT32_TAG as i64);
            let rhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, rhs_kind, JsValue::JIT_INT32_TAG as i64);
            let both_int = self.builder.ins().band(lhs_int, rhs_int);
            self.builder
                .ins()
                .brif(both_int, int_block, &[], float, &[]);

            self.builder.switch_to_block(int_block);
            let left = self.builder.ins().ireduce(types::I32, lhs.bits);
            let right = self.builder.ins().ireduce(types::I32, rhs.bits);
            self.emit_int32_arithmetic_body(operation, left, right, joined, int_ovf);

            self.builder.switch_to_block(int_ovf);
            let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
            let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
            let result = self.emit_f64_arithmetic_op(operation, lf, rf);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);

            self.builder.switch_to_block(float);
            let (left, right) =
                self.read_boxed_f64_pair_fast(lhs, lhs_kind, lhs_ty, rhs, rhs_kind, rhs_ty, miss);
            let result = self.emit_f64_arithmetic_op(operation, left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);
        } else if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
            && Self::is_known_int32_operand(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let int_ovf = self.builder.create_block();
            self.builder.set_cold_block(int_ovf);
            let lhs = lhs_slot.get_pair(self.builder);
            let lhs_kind = self.kind(lhs.bits);
            let lhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_kind, JsValue::JIT_INT32_TAG as i64);
            self.builder.ins().brif(lhs_int, int_block, &[], float, &[]);

            self.builder.switch_to_block(int_block);
            let left = self.builder.ins().ireduce(types::I32, lhs.bits);
            let right = self.read_i32(rhs_slot, rhs_ty, miss);
            self.emit_int32_arithmetic_body(operation, left, right, joined, int_ovf);

            self.builder.switch_to_block(int_ovf);
            let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
            let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
            let result = self.emit_f64_arithmetic_op(operation, lf, rf);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);

            self.builder.switch_to_block(float);
            let left = self.read_non_int32_boxed_f64(lhs, lhs_kind, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            let result = self.emit_f64_arithmetic_op(operation, left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);
        } else if Self::is_known_int32_operand(lhs_slot, lhs_ty)
            && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let int_ovf = self.builder.create_block();
            self.builder.set_cold_block(int_ovf);
            let rhs = rhs_slot.get_pair(self.builder);
            let rhs_kind = self.kind(rhs.bits);
            let rhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, rhs_kind, JsValue::JIT_INT32_TAG as i64);
            self.builder.ins().brif(rhs_int, int_block, &[], float, &[]);

            self.builder.switch_to_block(int_block);
            let left = self.read_i32(lhs_slot, lhs_ty, miss);
            let right = self.builder.ins().ireduce(types::I32, rhs.bits);
            self.emit_int32_arithmetic_body(operation, left, right, joined, int_ovf);

            self.builder.switch_to_block(int_ovf);
            let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
            let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
            let result = self.emit_f64_arithmetic_op(operation, lf, rf);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);

            self.builder.switch_to_block(float);
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_non_int32_boxed_f64(rhs, rhs_kind, rhs_ty, miss);
            let result = self.emit_f64_arithmetic_op(operation, left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);
        } else {
            let left = self.read_i32(lhs_slot, lhs_ty, float);
            let right = self.read_i32(rhs_slot, rhs_ty, float);
            self.emit_int32_arithmetic_body(operation, left, right, joined, float);
            self.builder.switch_to_block(float);
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            let result = self.emit_f64_arithmetic_op(operation, left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);
        }
        self.builder.switch_to_block(joined);
        let pair = Pair::block_params_with_primitive(self.builder, joined);
        dst.set_pair(self.builder, pair);
    }

    pub(super) fn emit_float_rem_pow2(&mut self, left: Value, abs_divisor: f64) -> Value {
        let inv = self.builder.ins().f64const(1.0 / abs_divisor);
        let abs = self.builder.ins().f64const(abs_divisor);
        let scaled = self.builder.ins().fmul(left, inv);
        let quotient = self.builder.ins().trunc(scaled);
        let multiple = self.builder.ins().fmul(quotient, abs);
        let rem = self.builder.ins().fsub(left, multiple);
        self.builder.ins().fcopysign(rem, left)
    }

    pub(super) fn remainder_typed(
        &mut self,
        lhs_slot: RegSlot,
        lhs_ty: KnownType,
        rhs_slot: RegSlot,
        rhs_ty: KnownType,
        miss: Block,
    ) -> Pair {
        let const_pow2_divisor = match rhs_ty {
            KnownType::Const(bits) => {
                let kind = bits & JsValue::JIT_KIND_MASK;
                let value = match kind.cmp(&JsValue::JIT_INT32_TAG) {
                    std::cmp::Ordering::Equal => Some(f64::from(bits as i32)),
                    std::cmp::Ordering::Less => Some(f64::from_bits(bits)),
                    std::cmp::Ordering::Greater => None,
                };
                value.and_then(|v| {
                    let abs = v.abs();
                    // Exact IEEE-754 powers of two in [1, 2^1022] have an exact
                    // normal reciprocal `1.0 / abs`, making
                    // `fcopysign(x - trunc(x * (1 / abs)) * abs, x)` bit-exact
                    // to `fmod(x, v)` across all f64 inputs.
                    if abs.is_finite()
                        && abs >= 1.0
                        && abs <= f64::from_bits(0x7FD0_0000_0000_0000)
                        && abs.to_bits().trailing_zeros() >= 52
                    {
                        Some(abs)
                    } else {
                        None
                    }
                })
            }
            _ => None,
        };
        if lhs_ty.is_float() || rhs_ty.is_float() {
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let result = if let Some(abs_divisor) = const_pow2_divisor {
                self.emit_float_rem_pow2(left, abs_divisor)
            } else {
                let right = self.read_f64(rhs_slot, rhs_ty, miss);
                self.helper(
                    self.signatures.float_rem,
                    float_rem as *const () as usize,
                    &[left, right],
                )
            };
            return self.number_value(result);
        }
        let float = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        let left = self.read_i32(lhs_slot, lhs_ty, float);
        let right = self.read_i32(rhs_slot, rhs_ty, float);
        // A divisor of zero or below gives `NaN`, can trap on `i32::MIN % -1`,
        // or is handled uniformly by the `f64` fallback. A negative dividend
        // with a zero remainder produces `-0`.
        let divisor = self
            .builder
            .ins()
            .icmp_imm(IntCC::SignedLessThanOrEqual, right, 0);
        self.check(divisor, float);
        let result = self.builder.ins().srem(left, right);
        let zero = self.builder.ins().icmp_imm(IntCC::Equal, result, 0);
        let negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, left, 0);
        let negative_zero = self.builder.ins().band(zero, negative);
        self.check(negative_zero, float);
        let bits = self.integer_value(result).bits;
        self.builder.ins().jump(joined, &[bits.into()]);

        self.builder.switch_to_block(float);
        let left = self.read_f64(lhs_slot, lhs_ty, miss);
        let result = if let Some(abs_divisor) = const_pow2_divisor {
            self.emit_float_rem_pow2(left, abs_divisor)
        } else {
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            self.helper(
                self.signatures.float_rem,
                float_rem as *const () as usize,
                &[left, right],
            )
        };
        let bits = self.number_value(result).bits;
        self.builder.ins().jump(joined, &[bits.into()]);

        self.builder.switch_to_block(joined);
        Pair::block_params_with_primitive(self.builder, joined)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn compare_numbers_typed(
        &mut self,
        lhs_slot: RegSlot,
        lhs_ty: KnownType,
        rhs_slot: RegSlot,
        rhs_ty: KnownType,
        condition: IntCC,
        unordered: bool,
        miss: Block,
    ) -> Value {
        if lhs_ty.is_int32() && rhs_ty.is_int32() {
            let left = self.read_i32(lhs_slot, lhs_ty, miss);
            let right = self.read_i32(rhs_slot, rhs_ty, miss);
            return self.builder.ins().icmp(condition, left, right);
        }
        let float_cc = match (condition, unordered) {
            (IntCC::SignedLessThan, false) => FloatCC::LessThan,
            (IntCC::SignedLessThanOrEqual, false) => FloatCC::LessThanOrEqual,
            (IntCC::SignedGreaterThan, false) => FloatCC::GreaterThan,
            (IntCC::SignedGreaterThanOrEqual, false) => FloatCC::GreaterThanOrEqual,
            (IntCC::SignedLessThan, true) => FloatCC::UnorderedOrLessThan,
            (IntCC::SignedLessThanOrEqual, true) => FloatCC::UnorderedOrLessThanOrEqual,
            (IntCC::SignedGreaterThan, true) => FloatCC::UnorderedOrGreaterThan,
            (IntCC::SignedGreaterThanOrEqual, true) => FloatCC::UnorderedOrGreaterThanOrEqual,
            _ => unreachable!("relational comparison"),
        };
        if lhs_ty.is_float() || rhs_ty.is_float() {
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            return self.builder.ins().fcmp(float_cc, left, right);
        }
        let float = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);
        if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
            && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let lhs = lhs_slot.get_pair(self.builder);
            let rhs = rhs_slot.get_pair(self.builder);
            let lhs_kind = self.kind(lhs.bits);
            let rhs_kind = self.kind(rhs.bits);
            let lhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_kind, JsValue::JIT_INT32_TAG as i64);
            let rhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, rhs_kind, JsValue::JIT_INT32_TAG as i64);
            let both_int = self.builder.ins().band(lhs_int, rhs_int);
            self.builder
                .ins()
                .brif(both_int, int_block, &[], float, &[]);
            self.builder.switch_to_block(int_block);
            let left = self.builder.ins().ireduce(types::I32, lhs.bits);
            let right = self.builder.ins().ireduce(types::I32, rhs.bits);
            let result = self.builder.ins().icmp(condition, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
            self.builder.switch_to_block(float);
            let (left, right) =
                self.read_boxed_f64_pair_fast(lhs, lhs_kind, lhs_ty, rhs, rhs_kind, rhs_ty, miss);
            let result = self.builder.ins().fcmp(float_cc, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
        } else if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
            && Self::is_known_int32_operand(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let lhs = lhs_slot.get_pair(self.builder);
            let lhs_kind = self.kind(lhs.bits);
            let lhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_kind, JsValue::JIT_INT32_TAG as i64);
            self.builder.ins().brif(lhs_int, int_block, &[], float, &[]);
            self.builder.switch_to_block(int_block);
            let left = self.builder.ins().ireduce(types::I32, lhs.bits);
            let right = self.read_i32(rhs_slot, rhs_ty, miss);
            let result = self.builder.ins().icmp(condition, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
            self.builder.switch_to_block(float);
            let left = self.read_non_int32_boxed_f64(lhs, lhs_kind, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            let result = self.builder.ins().fcmp(float_cc, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
        } else if Self::is_known_int32_operand(lhs_slot, lhs_ty)
            && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let rhs = rhs_slot.get_pair(self.builder);
            let rhs_kind = self.kind(rhs.bits);
            let rhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, rhs_kind, JsValue::JIT_INT32_TAG as i64);
            self.builder.ins().brif(rhs_int, int_block, &[], float, &[]);
            self.builder.switch_to_block(int_block);
            let left = self.read_i32(lhs_slot, lhs_ty, miss);
            let right = self.builder.ins().ireduce(types::I32, rhs.bits);
            let result = self.builder.ins().icmp(condition, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
            self.builder.switch_to_block(float);
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_non_int32_boxed_f64(rhs, rhs_kind, rhs_ty, miss);
            let result = self.builder.ins().fcmp(float_cc, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
        } else {
            let left = self.read_i32(lhs_slot, lhs_ty, float);
            let right = self.read_i32(rhs_slot, rhs_ty, float);
            let result = self.builder.ins().icmp(condition, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
            self.builder.switch_to_block(float);
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            let result = self.builder.ins().fcmp(float_cc, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
        }
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }
}
