//! Recognize a widening product expressed as four half-word products.

use cranelift_codegen::ir::{
    DataFlowGraph, InstBuilder, InstructionData, Opcode, Value, ValueDef, types,
};

use super::Emitter;

fn binary(dfg: &DataFlowGraph, value: Value, opcode: Opcode) -> Option<[Value; 2]> {
    let ValueDef::Result(inst, 0) = dfg.value_def(value) else {
        return None;
    };
    (dfg.insts[inst].opcode() == opcode).then(|| {
        let [lhs, rhs] = dfg.inst_args(inst) else {
            unreachable!("binary instruction");
        };
        [dfg.resolve_aliases(*lhs), dfg.resolve_aliases(*rhs)]
    })
}

fn constant(dfg: &DataFlowGraph, value: Value) -> Option<i64> {
    let ValueDef::Result(inst, 0) = dfg.value_def(value) else {
        return None;
    };
    match dfg.insts[inst] {
        InstructionData::UnaryImm {
            opcode: Opcode::Iconst,
            imm,
        } => Some(imm.bits()),
        _ => None,
    }
}

fn with_constant(dfg: &DataFlowGraph, value: Value, opcode: Opcode, rhs: i64) -> Option<Value> {
    let [a, b] = binary(dfg, value, opcode)?;
    if constant(dfg, b) == Some(rhs) {
        Some(a)
    } else if opcode == Opcode::Band && constant(dfg, a) == Some(rhs) {
        Some(b)
    } else {
        None
    }
}

fn same_pair([a, b]: [Value; 2], other: [Value; 2]) -> bool {
    [a, b] == other || [b, a] == other
}

impl Emitter<'_, '_> {
    pub(super) fn join_word_product(&mut self, lhs: Value, rhs: Value, mask: i32) -> Option<Value> {
        let width = i32::BITS - mask.leading_zeros();
        if !width.is_multiple_of(2) {
            return None;
        }
        let half = i64::from(width / 2);
        let half_mask = (1_i64 << half) - 1;
        let dfg = &self.builder.func.dfg;
        // The high word is (low_sum >> width) + (cross >> half) + high_a * high_b.
        let [high_a, high_b] = binary(dfg, rhs, Opcode::Imul)?;
        let [low_shift, cross_shift] = binary(dfg, lhs, Opcode::Iadd)?;
        let low_sum = with_constant(dfg, low_shift, Opcode::Sshr, i64::from(width))?;
        let cross = with_constant(dfg, cross_shift, Opcode::Sshr, half)?;
        // The low sum starts with low_a * low_b + ((cross & half_mask) << half).
        let [partial, carry] = binary(dfg, low_sum, Opcode::Iadd)?;
        let [pair_sum, addend] = binary(dfg, partial, Opcode::Iadd)?;
        let [low_product, cross_bits] = binary(dfg, pair_sum, Opcode::Iadd)?;
        let [low_a, low_b] = binary(dfg, low_product, Opcode::Imul)?;
        let cross_low = with_constant(dfg, cross_bits, Opcode::Ishl, half)?;
        if with_constant(dfg, cross_low, Opcode::Band, half_mask)? != cross {
            return None;
        }
        let [product_a, product_b] = binary(dfg, cross, Opcode::Iadd)?;
        let a = binary(dfg, product_a, Opcode::Imul)?;
        let b = binary(dfg, product_b, Opcode::Imul)?;
        let [(high_a, low_a), (high_b, low_b)] = if same_pair(a, [high_a, low_b])
            && same_pair(b, [high_b, low_a])
            || same_pair(b, [high_a, low_b]) && same_pair(a, [high_b, low_a])
        {
            [(high_a, low_a), (high_b, low_b)]
        } else if same_pair(a, [high_a, low_a]) && same_pair(b, [high_b, low_b])
            || same_pair(b, [high_a, low_a]) && same_pair(a, [high_b, low_b])
        {
            [(high_a, low_b), (high_b, low_a)]
        } else {
            return None;
        };
        for part in [low_a, low_b, high_a, high_b] {
            let range = self.range_of(part);
            if range.min < 0 || range.max > 2 * half_mask + 1 {
                return None;
            }
        }

        // Reuse the original word when the halves came from a single value.
        // The remaining pairs fit in i32 by the ranges and the width cap.
        let whole = |high, low| {
            let top = with_constant(dfg, high, Opcode::Sshr, half)?;
            (with_constant(dfg, low, Opcode::Band, half_mask)? == top).then_some(top)
        };
        let whole_a = whole(high_a, low_a);
        let whole_b = whole(high_b, low_b);
        let word = |builder: &mut cranelift_frontend::FunctionBuilder<'_>,
                    source: Option<Value>,
                    high,
                    low| {
            let source = source.unwrap_or_else(|| {
                let upper = builder.ins().ishl_imm(high, half);
                builder.ins().iadd(upper, low)
            });
            builder.ins().uextend(types::I64, source)
        };
        let a = word(self.builder, whole_a, high_a, low_a);
        let b = word(self.builder, whole_b, high_b, low_b);
        // The expanded product and both addends fit in i64. The original
        // expression has already applied each split before the sum can
        // exceed the precision of a JavaScript Number.
        let addend = self.builder.ins().sextend(types::I64, addend);
        let carry = self.builder.ins().sextend(types::I64, carry);
        let addends = self.builder.ins().iadd(addend, carry);
        let product = self.builder.ins().imul(a, b);
        let total = self.builder.ins().iadd(product, addends);
        self.packed_products.insert(low_sum, (mask, total));
        let high = self.builder.ins().sshr_imm(total, i64::from(width));
        Some(self.builder.ins().ireduce(types::I32, high))
    }
}
