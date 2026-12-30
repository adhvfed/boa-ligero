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

    /// Shared by the guarded `Math.pow` intrinsic and numeric `**`. Repeated
    /// floating-point multiplication introduces extra rounding even for
    /// cubes. Only inline operations identical to `Number::exponentiate`.
    pub(super) fn power(
        &mut self,
        base: Value,
        base_ty: KnownType,
        exponent: Value,
        exp_ty: KnownType,
    ) -> Value {
        static POW10: [f64; 23] = [
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
            1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
        ];
        let constant = exp_ty
            .as_const_f64()
            .or_else(|| exp_ty.as_const_i32().map(f64::from));
        match constant {
            Some(0.0) => self.builder.ins().f64const(1.0),
            Some(1.0) => base,
            Some(2.0) => self.builder.ins().fmul(base, base),
            Some(3.0) => {
                // Match Number::cube. Only use the two fused operations
                // when even the low bits of the intermediate are in range.
                let range = crate::builtins::Number::CUBE_RANGE;
                let min = self.builder.ins().f64const(*range.start());
                let max = self.builder.ins().f64const(*range.end());
                let abs = self.builder.ins().fabs(base);
                let above = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::GreaterThanOrEqual, abs, min);
                let below = self.builder.ins().fcmp(FloatCC::LessThanOrEqual, abs, max);
                let normal = self.builder.ins().band(above, below);
                let fast = self.builder.create_block();
                let slow = self.builder.create_block();
                self.builder.set_cold_block(slow);
                let join = self.builder.create_block();
                self.builder.append_block_param(join, types::F64);
                self.builder.ins().brif(normal, fast, &[], slow, &[]);

                self.builder.switch_to_block(fast);
                let square = self.builder.ins().fmul(base, base);
                let neg_square = self.builder.ins().fneg(square);
                let residual = self.builder.ins().fma(base, base, neg_square);
                let low = self.builder.ins().fmul(residual, base);
                let cube = self.builder.ins().fma(square, base, low);
                self.builder.ins().jump(join, &[cube.into()]);

                self.builder.switch_to_block(slow);
                let result = self.call_math_pow(base, exponent);
                self.builder.ins().jump(join, &[result.into()]);
                self.builder.switch_to_block(join);
                self.builder.block_params(join)[0]
            }
            Some(0.5) => {
                // Both signed zeros map to +0, and -∞ maps to +∞.
                let zero = self.builder.ins().f64const(0.0);
                let neg_inf = self.builder.ins().f64const(f64::NEG_INFINITY);
                let pos_inf = self.builder.ins().f64const(f64::INFINITY);
                let is_neg_inf = self.builder.ins().fcmp(FloatCC::Equal, base, neg_inf);
                let unsigned_zero = self.builder.ins().fadd(base, zero);
                let root = self.builder.ins().sqrt(unsigned_zero);
                self.builder.ins().select(is_neg_inf, pos_inf, root)
            }
            _ => {
                let base_const = base_ty
                    .as_const_f64()
                    .or_else(|| base_ty.as_const_i32().map(f64::from));
                if base_const == Some(10.0) {
                    // Exact IEEE-754 integer powers `10^k` for `0 <= k <= 22` (`5^22 < 2^53`).
                    // `fcvt_to_sint_sat` + `fcmp Equal` rejects NaN, ±∞, and fractional exponents;
                    // `-0.0` maps to `k = 0` (`10^(-0.0) === 1.0 === POW10[0]`).
                    let k = self.builder.ins().fcvt_to_sint_sat(types::I32, exponent);
                    let k_f64 = self.builder.ins().fcvt_from_sint(types::F64, k);
                    let is_exact = self.builder.ins().fcmp(FloatCC::Equal, exponent, k_f64);
                    let in_range =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::UnsignedLessThanOrEqual, k, 22);
                    let use_table = self.builder.ins().band(is_exact, in_range);
                    let fast = self.builder.create_block();
                    let slow = self.builder.create_block();
                    self.builder.set_cold_block(slow);
                    let join = self.builder.create_block();
                    self.builder.append_block_param(join, types::F64);
                    self.builder.ins().brif(use_table, fast, &[], slow, &[]);

                    self.builder.switch_to_block(fast);
                    let table = self.word(POW10.as_ptr() as usize);
                    let idx64 = self.builder.ins().uextend(WORD, k);
                    let off = self.builder.ins().ishl_imm(idx64, 3);
                    let ptr = self.builder.ins().iadd(table, off);
                    let val = self
                        .builder
                        .ins()
                        .load(types::F64, MemFlags::trusted(), ptr, 0);
                    self.builder.ins().jump(join, &[val.into()]);

                    self.builder.switch_to_block(slow);
                    let result = self.call_math_pow(base, exponent);
                    self.builder.ins().jump(join, &[result.into()]);

                    self.builder.switch_to_block(join);
                    return self.builder.block_params(join)[0];
                }
                // ES262 `Number::exponentiate(+0𝔽, y)` is `+0𝔽` for all `y > +0𝔽`
                // (including `+∞`), while `-0𝔽`, `y <= 0`, and `NaN` take the helper.
                let base_bits = self
                    .builder
                    .ins()
                    .bitcast(types::I64, MemFlags::new(), base);
                let is_pos_zero = self.builder.ins().icmp_imm(IntCC::Equal, base_bits, 0);
                let zero = self.builder.ins().f64const(0.0);
                let exp_pos = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::GreaterThan, exponent, zero);
                let is_zero_pow_pos = self.builder.ins().band(is_pos_zero, exp_pos);
                let slow = self.builder.create_block();
                let join = self.builder.create_block();
                self.builder.append_block_param(join, types::F64);
                self.builder
                    .ins()
                    .brif(is_zero_pow_pos, join, &[zero.into()], slow, &[]);

                self.builder.switch_to_block(slow);
                let result = self.call_math_pow(base, exponent);
                self.builder.ins().jump(join, &[result.into()]);

                self.builder.switch_to_block(join);
                self.builder.block_params(join)[0]
            }
        }
    }

    fn call_math_pow(&mut self, base: Value, exponent: Value) -> Value {
        self.helper(
            self.signatures.math_pow,
            math_pow as *const () as usize,
            &[base, exponent],
        )
    }

    fn read_f64_pair(
        &mut self,
        lhs_slot: RegSlot,
        lhs_ty: KnownType,
        rhs_slot: RegSlot,
        rhs_ty: KnownType,
        miss: Block,
    ) -> (Value, Value) {
        let left = self.read_f64(lhs_slot, lhs_ty, miss);
        let right = self.read_f64(rhs_slot, rhs_ty, miss);
        (left, right)
    }

    /// Specialize short Latin-1 literals. The owning root and all possible
    /// borrowed aliases have already been checked. A unique header may still
    /// describe an older range of a shared backing buffer, so the initialized
    /// end of that buffer, not just the header length, guards the store.
    fn append_latin1_literal(&mut self, lhs: Value, rhs: Value, literal: &JsValue, joined: Block) {
        let Some(piece) = literal.as_string_borrowed() else {
            return;
        };
        let view = piece.as_str();
        let Some(bytes) = view.as_latin1() else {
            return;
        };
        let (ty, word) = match bytes {
            [a] => (types::I8, i64::from(*a)),
            [a, b] => (types::I16, i64::from(u16::from_ne_bytes([*a, *b]))),
            [a, b, c, d] => (types::I32, i64::from(u32::from_ne_bytes([*a, *b, *c, *d]))),
            _ => return,
        };
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let n = bytes.len();
        let other =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, rhs, literal.jit_bits().cast_signed());
        self.check(other, fallback);
        let tag = self.tag(lhs);
        let wrong =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, tag, jit_tag(JsValue::JIT_STRING_TAG));
        self.check(wrong, fallback);
        let ptr = self
            .builder
            .ins()
            .band_imm(lhs, JsValue::JIT_POINTER_MASK.cast_signed());
        let header = self.builder.ins().load(WORD, MemFlags::trusted(), ptr, 0);
        let kind = self
            .builder
            .ins()
            .band_imm(header, (1 << JsString::JIT_TAG_BITS) - 1);
        let wrong = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            kind,
            JsString::JIT_GROWABLE_LATIN1_TAG as i64,
        );
        self.check(wrong, fallback);
        let refs = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            ptr,
            JsString::JIT_REFCOUNT_OFFSET as i32,
        );
        let shared = self.builder.ins().icmp_imm(IntCC::NotEqual, refs, 1);
        self.check(shared, fallback);
        let len = self
            .builder
            .ins()
            .ushr_imm(header, i64::from(JsString::JIT_TAG_BITS));
        let too_long = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThan,
            len,
            (crate::builtins::string::String::MAX_STRING_LENGTH - n) as i64,
        );
        self.check(too_long, fallback);
        let start = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            ptr,
            JsString::JIT_GROWABLE_START_OFFSET as i32,
        );
        let end_cell = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            ptr,
            JsString::JIT_GROWABLE_END_OFFSET as i32,
        );
        let end = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), end_cell, 0);
        let expected = self.builder.ins().iadd(start, len);
        let stale = self.builder.ins().icmp(IntCC::NotEqual, end, expected);
        self.check(stale, fallback);
        let capacity = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            ptr,
            JsString::JIT_GROWABLE_CAPACITY_OFFSET as i32,
        );
        let next = self.builder.ins().iadd_imm(end, n as i64);
        let full = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, next, capacity);
        self.check(full, fallback);
        let data = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            ptr,
            JsString::JIT_GROWABLE_DATA_OFFSET as i32,
        );
        let dst = self.builder.ins().iadd(data, end);
        let value = self.builder.ins().iconst(ty, word);
        let updated = self
            .builder
            .ins()
            .iadd_imm(header, (n as i64) << JsString::JIT_TAG_BITS);
        self.builder.ins().store(MemFlags::new(), value, dst, 0);
        self.builder
            .ins()
            .store(MemFlags::trusted(), next, end_cell, 0);
        self.builder
            .ins()
            .store(MemFlags::trusted(), updated, ptr, 0);
        #[cfg(test)]
        {
            extern "C" fn record_append(_: *mut Activation) {
                super::super::INLINE_APPENDS.with(|n| n.set(n.get() + 1));
            }
            let target = self.word(record_append as *const () as usize);
            self.builder.ins().call_indirect(
                self.signatures.mark_construct,
                target,
                &[self.activation],
            );
        }
        self.builder.ins().jump(joined, &[lhs.into()]);
        self.builder.switch_to_block(fallback);
    }

    /// JIT registers borrow their bits. A refcount of one alone cannot
    /// exclude an alias in another register, a caller or a virtual object.
    /// Restrict destructive appends to local arithmetic loops, check all
    /// live boxed registers and require a root above the frame's entry base.
    pub(super) fn concat_in_loop(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        dst: usize,
        left: RegSlot,
        right: RegSlot,
        miss: Block,
    ) -> Option<Pair> {
        let plan = &frame.function.plan;
        let op = &plan.operations[op_index];
        if !frame.in_loop(op.pc)
            || op.depth != 0
            || frame.lazy_vm_env.is_some()
            || !plan.operations.iter().all(|op| {
                matches!(
                    op.step,
                    Step::Primitive(_)
                        | Step::Literal(..)
                        | Step::Argument(..)
                        | Step::This(_)
                        | Step::Global(..)
                        | Step::Captured(..)
                        | Step::Length(..)
                        | Step::LoopIteration
                        | Step::Jump
                        | Step::Accumulator(_)
                        | Step::FromAccumulator(_)
                        | Step::CheckReturn
                        | Step::Return
                )
            })
        {
            return None;
        }
        let (_, base) = frame.root_bases_values(self.builder)?;
        let lhs = left.get_pair(self.builder);
        let rhs = right.get_pair(self.builder);
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        let count = self.root_count::<false>();
        let empty = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, count, base);
        self.check(empty, fallback);
        let offset = self
            .builder
            .ins()
            .imul_imm(count, size_of::<JsValue>() as i64);
        let end = self.builder.ins().iadd(self.activation, offset);
        let slot = self.builder.ins().iadd_imm(
            end,
            (offset_of!(Activation, roots) + offset_of!(RootSlots, slots)) as i64
                - size_of::<JsValue>() as i64,
        );
        let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
        let different = self.builder.ins().icmp(IntCC::NotEqual, lhs.bits, bits);
        self.check(different, fallback);
        let live = plan.live_registers(op.next) & !(1 << dst);
        let mut aliases = self.builder.ins().icmp(IntCC::Equal, lhs.bits, rhs.bits);
        for (idx, &reg) in frame.registers.iter().enumerate() {
            if live & (1 << idx) != 0
                && let RegSlot::Boxed(reg) = reg
            {
                let other = reg.get(self.builder);
                let same = self.builder.ins().icmp(IntCC::Equal, lhs.bits, other.bits);
                aliases = self.builder.ins().bor(aliases, same);
            }
        }
        let acc = frame.accumulator.get(self.builder);
        let same = self.builder.ins().icmp(IntCC::Equal, lhs.bits, acc.bits);
        let aliases = self.builder.ins().bor(aliases, same);
        self.check(aliases, fallback);
        if !self.preemption_checks
            && let Some(previous) = op_index.checked_sub(1)
            && let Step::Literal(_, index) = plan.operations[previous].step
        {
            self.append_latin1_literal(
                lhs.bits,
                rhs.bits,
                &frame.function.literals[&index],
                joined,
            );
        }
        let ok = self.helper(
            self.signatures.construct_receiver,
            append_owned_string as *const () as usize,
            &[self.activation, slot, rhs.bits],
        );
        self.builder
            .ins()
            .brif(ok, joined, &[lhs.bits.into()], fallback, &[]);
        self.builder.switch_to_block(fallback);
        let normal = self.concat_string_operands(left, right, miss);
        self.builder.ins().jump(joined, &[normal.bits.into()]);
        self.builder.switch_to_block(joined);
        Some(Pair::block_params(self.builder, joined))
    }

    fn concat_string_operands(
        &mut self,
        lhs_slot: RegSlot,
        rhs_slot: RegSlot,
        miss: Block,
    ) -> Pair {
        let lhs = lhs_slot.get_pair(self.builder);
        let rhs = rhs_slot.get_pair(self.builder);
        let owner = self.helper(
            self.signatures.construct_receiver,
            concat_strings as *const () as usize,
            &[self.activation, lhs.bits, rhs.bits],
        );
        self.require_nonzero(owner, miss);
        self.invalidate_slot_cache_gc();
        self.root_value(owner)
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
        if lhs_ty.is_string() || rhs_ty.is_string() {
            let value = self.concat_string_operands(lhs_slot, rhs_slot, miss);
            dst.set_pair(self.builder, value);
            return;
        }
        if force_f64
            || ((lhs_ty.is_number() || self.is_known_i32(lhs_slot, lhs_ty))
                && (rhs_ty.is_number() || self.is_known_i32(rhs_slot, rhs_ty)))
        {
            let left_ty = if !lhs_ty.is_int32() && self.is_known_i32(lhs_slot, lhs_ty) {
                KnownType::Int32
            } else {
                lhs_ty
            };
            let right_ty = if !rhs_ty.is_int32() && self.is_known_i32(rhs_slot, rhs_ty) {
                KnownType::Int32
            } else {
                rhs_ty
            };
            self.arithmetic_typed(
                Binary::Add,
                dst,
                lhs_slot,
                left_ty,
                rhs_slot,
                right_ty,
                force_f64,
                miss,
            );
            return;
        }
        let string = self.builder.create_block();
        self.builder.set_cold_block(string);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        let sum = if lhs_ty.is_float() || rhs_ty.is_float() {
            let (left, right) = self.read_f64_pair(lhs_slot, lhs_ty, rhs_slot, rhs_ty, string);
            let result = self.builder.ins().fadd(left, right);
            self.float_bits(result)
        } else {
            self.boxed_arithmetic_bits(Binary::Add, lhs_slot, lhs_ty, rhs_slot, rhs_ty, string)
        };
        self.builder.ins().jump(joined, &[sum.into()]);

        self.builder.switch_to_block(string);
        let value = self.concat_string_operands(lhs_slot, rhs_slot, miss);
        self.builder.ins().jump(joined, &[value.bits.into()]);

        self.builder.switch_to_block(joined);
        let pair = Pair::block_params(self.builder, joined);
        dst.set_pair(self.builder, pair);
    }

    fn emit_int32_arithmetic_body(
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

    fn emit_f64_arithmetic_op(&mut self, operation: Binary, left: Value, right: Value) -> Value {
        match operation {
            Binary::Add => self.builder.ins().fadd(left, right),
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
        let bits = self.boxed_arithmetic_bits(operation, lhs_slot, lhs_ty, rhs_slot, rhs_ty, miss);
        dst.set_pair(self.builder, Pair { bits });
    }

    fn boxed_arithmetic_bits(
        &mut self,
        operation: Binary,
        lhs_slot: RegSlot,
        lhs_ty: KnownType,
        rhs_slot: RegSlot,
        rhs_ty: KnownType,
        miss: Block,
    ) -> Value {
        let float = (!lhs_ty.is_int32() || !rhs_ty.is_int32()).then(|| self.builder.create_block());
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        let overflow = self.builder.create_block();
        self.builder.set_cold_block(overflow);
        let left = self.read_i32(lhs_slot, lhs_ty, float.unwrap_or(miss));
        let right = self.read_i32(rhs_slot, rhs_ty, float.unwrap_or(miss));
        self.emit_int32_arithmetic_body(operation, left, right, joined, overflow);

        // Even when the result needs a double, both operands have already
        // passed their integer guards. Convert them without testing again.
        self.builder.switch_to_block(overflow);
        let left = self.builder.ins().fcvt_from_sint(types::F64, left);
        let right = self.builder.ins().fcvt_from_sint(types::F64, right);
        let result = self.emit_f64_arithmetic_op(operation, left, right);
        let bits = self.float_bits(result);
        self.builder.ins().jump(joined, &[bits.into()]);

        if let Some(float) = float {
            self.builder.switch_to_block(float);
            let (left, right) = self.read_f64_pair(lhs_slot, lhs_ty, rhs_slot, rhs_ty, miss);
            let result = self.emit_f64_arithmetic_op(operation, left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);
        }
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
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
        Pair::block_params(self.builder, joined)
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
        if self.is_known_i32(lhs_slot, lhs_ty) && self.is_known_i32(rhs_slot, rhs_ty) {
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
            let (left, right) = self.read_f64_pair(lhs_slot, lhs_ty, rhs_slot, rhs_ty, miss);
            return self.builder.ins().fcmp(float_cc, left, right);
        }
        let float = self.builder.create_block();
        self.builder.set_cold_block(float);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);
        let left = self.read_i32(lhs_slot, lhs_ty, float);
        let right = self.read_i32(rhs_slot, rhs_ty, float);
        let result = self.builder.ins().icmp(condition, left, right);
        self.builder.ins().jump(joined, &[result.into()]);
        self.builder.switch_to_block(float);
        let (left, right) = self.read_f64_pair(lhs_slot, lhs_ty, rhs_slot, rhs_ty, miss);
        let result = self.builder.ins().fcmp(float_cc, left, right);
        self.builder.ins().jump(joined, &[result.into()]);
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn branch_compare_numbers_typed(
        &mut self,
        lhs_slot: RegSlot,
        lhs_ty: KnownType,
        rhs_slot: RegSlot,
        rhs_ty: KnownType,
        condition: IntCC,
        unordered: bool,
        then_block: Block,
        else_block: Block,
        miss: Block,
    ) {
        if self.is_known_i32(lhs_slot, lhs_ty) && self.is_known_i32(rhs_slot, rhs_ty) {
            let left = self.read_i32(lhs_slot, lhs_ty, miss);
            let right = self.read_i32(rhs_slot, rhs_ty, miss);
            let cmp = self.builder.ins().icmp(condition, left, right);
            self.builder
                .ins()
                .brif(cmp, then_block, &[], else_block, &[]);
            return;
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
            let (left, right) = self.read_f64_pair(lhs_slot, lhs_ty, rhs_slot, rhs_ty, miss);
            let cmp = self.builder.ins().fcmp(float_cc, left, right);
            self.builder
                .ins()
                .brif(cmp, then_block, &[], else_block, &[]);
            return;
        }
        let float = self.builder.create_block();
        self.builder.set_cold_block(float);
        let left = self.read_i32(lhs_slot, lhs_ty, float);
        let right = self.read_i32(rhs_slot, rhs_ty, float);
        let cmp = self.builder.ins().icmp(condition, left, right);
        self.builder
            .ins()
            .brif(cmp, then_block, &[], else_block, &[]);
        self.builder.switch_to_block(float);
        let (left, right) = self.read_f64_pair(lhs_slot, lhs_ty, rhs_slot, rhs_ty, miss);
        let cmp = self.builder.ins().fcmp(float_cc, left, right);
        self.builder
            .ins()
            .brif(cmp, then_block, &[], else_block, &[]);
    }
}
