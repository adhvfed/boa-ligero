//! Folds branches in the finished IR when their condition is known.

use super::*;

/// Turns each conditional branch on a value that is known on every path into
/// a jump.
///
/// A call sets the fact variables to zero, and a guard sets them to a verified
/// shape or storage address. The variables reach later guards through block
/// parameters, and Cranelift keeps a branch on a block parameter. Without
/// this pass, a guard right after a call tests a fact that cannot hold, and a
/// second guard on the same object tests one that always holds.
///
/// `nonzero` lists values besides constants that are never zero.
pub(super) fn fold_known_branches(
    func: &mut cranelift_codegen::ir::Function,
    nonzero: &[Value],
) -> bool {
    use cranelift_codegen::ir::{BlockArg, InstructionData, Opcode};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Lattice {
        Top,
        Const(i64),
        NonZero,
        BoxedFloat,
        FloatTag,
        Bottom,
    }

    fn mask_u64(v: i64, bits: u32) -> u64 {
        match bits {
            8 => u64::from(v as u8),
            16 => u64::from(v as u16),
            32 => u64::from(v as u32),
            _ => v as u64,
        }
    }

    fn sext_i64(v: i64, bits: u32) -> i64 {
        match bits {
            8 => i64::from(v as i8),
            16 => i64::from(v as i16),
            32 => i64::from(v as i32),
            _ => v,
        }
    }

    fn eval_intcc(cond: IntCC, lhs: i64, rhs: i64, bits: u32) -> bool {
        match cond {
            IntCC::Equal => mask_u64(lhs, bits) == mask_u64(rhs, bits),
            IntCC::NotEqual => mask_u64(lhs, bits) != mask_u64(rhs, bits),
            IntCC::SignedLessThan => sext_i64(lhs, bits) < sext_i64(rhs, bits),
            IntCC::SignedGreaterThanOrEqual => sext_i64(lhs, bits) >= sext_i64(rhs, bits),
            IntCC::SignedGreaterThan => sext_i64(lhs, bits) > sext_i64(rhs, bits),
            IntCC::SignedLessThanOrEqual => sext_i64(lhs, bits) <= sext_i64(rhs, bits),
            IntCC::UnsignedLessThan => mask_u64(lhs, bits) < mask_u64(rhs, bits),
            IntCC::UnsignedGreaterThanOrEqual => mask_u64(lhs, bits) >= mask_u64(rhs, bits),
            IntCC::UnsignedGreaterThan => mask_u64(lhs, bits) > mask_u64(rhs, bits),
            IntCC::UnsignedLessThanOrEqual => mask_u64(lhs, bits) <= mask_u64(rhs, bits),
        }
    }

    fn join(a: Lattice, b: Lattice, bits: u32) -> Lattice {
        match (a, b) {
            (Lattice::Top, x) | (x, Lattice::Top) => x,
            (Lattice::Const(x), Lattice::Const(y)) => {
                let mx = mask_u64(x, bits);
                let my = mask_u64(y, bits);
                if mx == my {
                    Lattice::Const(x)
                } else if mx != 0 && my != 0 {
                    Lattice::NonZero
                } else {
                    Lattice::Bottom
                }
            }
            (Lattice::Const(x), Lattice::NonZero) | (Lattice::NonZero, Lattice::Const(x)) => {
                if mask_u64(x, bits) != 0 {
                    Lattice::NonZero
                } else {
                    Lattice::Bottom
                }
            }
            (Lattice::NonZero, Lattice::NonZero) => Lattice::NonZero,
            (Lattice::BoxedFloat, Lattice::BoxedFloat) => Lattice::BoxedFloat,
            (Lattice::BoxedFloat, Lattice::Const(c)) | (Lattice::Const(c), Lattice::BoxedFloat)
                if bits == 64 && c < JsValue::JIT_INT32_TAG as i64 =>
            {
                Lattice::BoxedFloat
            }
            (Lattice::FloatTag, Lattice::FloatTag) => Lattice::FloatTag,
            (Lattice::FloatTag, Lattice::Const(c)) | (Lattice::Const(c), Lattice::FloatTag)
                if bits == 64 && c < jit_tag(JsValue::JIT_INT32_TAG) =>
            {
                Lattice::FloatTag
            }
            (Lattice::Bottom | Lattice::BoxedFloat | Lattice::FloatTag, _)
            | (_, Lattice::Bottom | Lattice::BoxedFloat | Lattice::FloatTag) => Lattice::Bottom,
        }
    }

    fn truthy(lat: Lattice, bits: u32) -> [bool; 2] {
        match lat {
            Lattice::Top => [false, false],
            Lattice::Const(c) => {
                if mask_u64(c, bits) == 0 {
                    [true, false]
                } else {
                    [false, true]
                }
            }
            Lattice::NonZero => [false, true],
            Lattice::BoxedFloat | Lattice::FloatTag | Lattice::Bottom => [true, true],
        }
    }

    let Some(entry) = func.layout.entry_block() else {
        return false;
    };

    let num_values = func.dfg.num_values();
    let num_blocks = func.dfg.num_blocks();
    let mut found_boxed_float = false;

    let mut roots = vec![false; num_values];
    for &value in nonzero {
        let idx = func.dfg.resolve_aliases(value).as_u32() as usize;
        if idx < num_values {
            roots[idx] = true;
        }
    }

    // Build flat CSR use lists for instructions we can evaluate and all terminators.
    let mut raw_uses: Vec<(u32, Block, cranelift_codegen::ir::Inst)> = Vec::new();
    let mut use_counts = vec![0u32; num_values];
    for block in func.layout.blocks() {
        let last = func.layout.last_inst(block);
        for inst in func.layout.block_insts(block) {
            let is_term = Some(inst) == last;
            let track = is_term
                || matches!(
                    func.dfg.insts[inst],
                    InstructionData::BinaryImm64 {
                        opcode: Opcode::BandImm | Opcode::BorImm | Opcode::SshrImm,
                        ..
                    } | InstructionData::IntCompareImm {
                        opcode: Opcode::IcmpImm,
                        ..
                    } | InstructionData::IntCompare {
                        opcode: Opcode::Icmp,
                        ..
                    } | InstructionData::Ternary {
                        opcode: Opcode::Select,
                        ..
                    }
                );
            if !track {
                continue;
            }
            for &arg in func.dfg.inst_args(inst) {
                let idx = func.dfg.resolve_aliases(arg).as_u32();
                use_counts[idx as usize] += 1;
                raw_uses.push((idx, block, inst));
            }
            if is_term {
                for call in func.dfg.insts[inst]
                    .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
                {
                    for arg in call.args(&func.dfg.value_lists) {
                        if let BlockArg::Value(v) = arg {
                            let idx = func.dfg.resolve_aliases(v).as_u32();
                            use_counts[idx as usize] += 1;
                            raw_uses.push((idx, block, inst));
                        }
                    }
                }
            }
        }
    }
    let mut use_offsets = vec![0u32; num_values + 1];
    let mut total_uses = 0u32;
    for i in 0..num_values {
        use_offsets[i] = total_uses;
        total_uses += use_counts[i];
    }
    use_offsets[num_values] = total_uses;
    let mut use_cursor = use_offsets[..num_values].to_vec();
    let mut use_entries =
        vec![(entry, cranelift_codegen::ir::Inst::from_u32(0)); total_uses as usize];
    for (v_idx, block, inst) in raw_uses {
        let pos = use_cursor[v_idx as usize] as usize;
        use_cursor[v_idx as usize] += 1;
        use_entries[pos] = (block, inst);
    }

    let mut vals = vec![Lattice::Top; num_values];
    let mut reachable_blocks = vec![false; num_blocks];
    let mut block_worklist: Vec<Block> = Vec::new();
    let mut ssa_worklist: Vec<Value> = Vec::new();

    let get_val = |vals: &[Lattice], v: Value| -> Lattice { vals[v.as_u32() as usize] };

    let set_val = |vals: &mut [Lattice], ssa_worklist: &mut Vec<Value>, v: Value, lat: Lattice| {
        let slot = &mut vals[v.as_u32() as usize];
        if *slot != lat {
            *slot = lat;
            ssa_worklist.push(v);
        }
    };

    let mut eval_inst = |func: &cranelift_codegen::ir::Function,
                         inst: cranelift_codegen::ir::Inst,
                         vals: &mut [Lattice],
                         ssa_worklist: &mut Vec<Value>| {
        let results = func.dfg.inst_results(inst);
        if results.is_empty() {
            return;
        }
        if results.len() == 1 {
            let res = results[0];
            let res_ty = func.dfg.value_type(res);
            let mut lat = match func.dfg.insts[inst] {
                InstructionData::UnaryImm {
                    opcode: Opcode::Iconst,
                    imm,
                } if res_ty.is_int() => Lattice::Const(imm.bits()),
                InstructionData::BinaryImm64 {
                    opcode: Opcode::BandImm,
                    arg,
                    imm,
                } if res_ty.is_int() => {
                    let bits = res_ty.bits();
                    let imm_val = imm.bits();
                    if mask_u64(imm_val, bits) == 0 {
                        Lattice::Const(0)
                    } else {
                        match get_val(vals, func.dfg.resolve_aliases(arg)) {
                            Lattice::Top => Lattice::Top,
                            Lattice::Const(c) => {
                                Lattice::Const((mask_u64(c, bits) & mask_u64(imm_val, bits)) as i64)
                            }
                            Lattice::NonZero
                            | Lattice::BoxedFloat
                            | Lattice::FloatTag
                            | Lattice::Bottom => Lattice::Bottom,
                        }
                    }
                }
                InstructionData::BinaryImm64 {
                    opcode: Opcode::BorImm,
                    arg,
                    imm,
                } if res_ty.is_int() => {
                    let bits = res_ty.bits();
                    let imm_val = imm.bits();
                    match get_val(vals, func.dfg.resolve_aliases(arg)) {
                        Lattice::Top => Lattice::Top,
                        Lattice::Const(c) => {
                            Lattice::Const((mask_u64(c, bits) | mask_u64(imm_val, bits)) as i64)
                        }
                        other => {
                            if mask_u64(imm_val, bits) != 0 {
                                Lattice::NonZero
                            } else {
                                other
                            }
                        }
                    }
                }
                InstructionData::BinaryImm64 {
                    opcode: Opcode::SshrImm,
                    arg,
                    imm,
                } if res_ty.is_int() => {
                    let bits = res_ty.bits();
                    let shift = (imm.bits() as u32) & (bits - 1);
                    match get_val(vals, func.dfg.resolve_aliases(arg)) {
                        Lattice::Top => Lattice::Top,
                        Lattice::Const(c) => Lattice::Const(sext_i64(c, bits) >> shift),
                        Lattice::BoxedFloat if bits == 64 && shift == TAG_SHIFT => {
                            Lattice::FloatTag
                        }
                        Lattice::NonZero
                        | Lattice::BoxedFloat
                        | Lattice::FloatTag
                        | Lattice::Bottom => Lattice::Bottom,
                    }
                }
                InstructionData::IntCompareImm {
                    opcode: Opcode::IcmpImm,
                    cond,
                    arg,
                    imm,
                } => {
                    let arg_v = func.dfg.resolve_aliases(arg);
                    let arg_bits = func.dfg.value_type(arg_v).bits();
                    let imm_val = imm.bits();
                    match get_val(vals, arg_v) {
                        Lattice::Top => Lattice::Top,
                        Lattice::Const(c) => {
                            Lattice::Const(i64::from(eval_intcc(cond, c, imm_val, arg_bits)))
                        }
                        Lattice::BoxedFloat if arg_bits == 64 => match cond {
                            IntCC::SignedLessThan if imm_val >= JsValue::JIT_INT32_TAG as i64 => {
                                Lattice::Const(1)
                            }
                            IntCC::SignedGreaterThanOrEqual
                                if imm_val >= JsValue::JIT_INT32_TAG as i64 =>
                            {
                                Lattice::Const(0)
                            }
                            _ => Lattice::Bottom,
                        },
                        Lattice::FloatTag if arg_bits == 64 => {
                            let int_tag = jit_tag(JsValue::JIT_INT32_TAG);
                            match cond {
                                IntCC::SignedLessThan | IntCC::NotEqual if imm_val >= int_tag => {
                                    Lattice::Const(1)
                                }
                                IntCC::SignedGreaterThanOrEqual | IntCC::Equal
                                    if imm_val >= int_tag =>
                                {
                                    Lattice::Const(0)
                                }
                                IntCC::SignedLessThanOrEqual if imm_val >= int_tag - 1 => {
                                    Lattice::Const(1)
                                }
                                IntCC::SignedGreaterThan if imm_val >= int_tag - 1 => {
                                    Lattice::Const(0)
                                }
                                _ => Lattice::Bottom,
                            }
                        }
                        _ => Lattice::Bottom,
                    }
                }
                InstructionData::IntCompare {
                    opcode: Opcode::Icmp,
                    cond,
                    args: [a, b],
                } => {
                    let a_v = func.dfg.resolve_aliases(a);
                    let b_v = func.dfg.resolve_aliases(b);
                    let arg_bits = func.dfg.value_type(a_v).bits();
                    match (get_val(vals, a_v), get_val(vals, b_v)) {
                        (Lattice::Top, _) | (_, Lattice::Top) => Lattice::Top,
                        (Lattice::Const(ca), Lattice::Const(cb)) => {
                            Lattice::Const(i64::from(eval_intcc(cond, ca, cb, arg_bits)))
                        }
                        _ => Lattice::Bottom,
                    }
                }
                InstructionData::Ternary {
                    opcode: Opcode::Select,
                    args: [cond, t, f],
                } => {
                    if canonical_f64_source(func, inst).is_some() {
                        found_boxed_float = true;
                        Lattice::BoxedFloat
                    } else {
                        let cond_v = func.dfg.resolve_aliases(cond);
                        let cond_bits = func.dfg.value_type(cond_v).bits();
                        let tv = func.dfg.resolve_aliases(t);
                        let fv = func.dfg.resolve_aliases(f);
                        match truthy(get_val(vals, cond_v), cond_bits) {
                            [false, false] => Lattice::Top,
                            [true, false] => get_val(vals, fv),
                            [false, true] => get_val(vals, tv),
                            [true, true] => {
                                let bits = if res_ty.is_int() { res_ty.bits() } else { 64 };
                                join(get_val(vals, tv), get_val(vals, fv), bits)
                            }
                        }
                    }
                }
                _ => Lattice::Bottom,
            };
            if matches!(lat, Lattice::Bottom) && roots[res.as_u32() as usize] {
                lat = Lattice::NonZero;
            }
            set_val(vals, ssa_worklist, res, lat);
        } else {
            for &res in results {
                let lat = if roots[res.as_u32() as usize] {
                    Lattice::NonZero
                } else {
                    Lattice::Bottom
                };
                set_val(vals, ssa_worklist, res, lat);
            }
        }
    };

    let visit_edge = |func: &cranelift_codegen::ir::Function,
                      call: cranelift_codegen::ir::BlockCall,
                      reachable_blocks: &mut [bool],
                      block_worklist: &mut Vec<Block>,
                      vals: &mut [Lattice],
                      ssa_worklist: &mut Vec<Value>| {
        let target = call.block(&func.dfg.value_lists);
        let t_idx = target.as_u32() as usize;
        if !reachable_blocks[t_idx] {
            reachable_blocks[t_idx] = true;
            block_worklist.push(target);
        }
        let params = func.dfg.block_params(target);
        for (arg, &param) in call.args(&func.dfg.value_lists).zip(params) {
            let arg_lat = match arg {
                BlockArg::Value(v) => get_val(vals, func.dfg.resolve_aliases(v)),
                _ => Lattice::Bottom,
            };
            let param_ty = func.dfg.value_type(param);
            let bits = if param_ty.is_int() {
                param_ty.bits()
            } else {
                64
            };
            let mut merged = join(get_val(vals, param), arg_lat, bits);
            if matches!(merged, Lattice::Bottom) && roots[param.as_u32() as usize] {
                merged = Lattice::NonZero;
            }
            set_val(vals, ssa_worklist, param, merged);
        }
    };

    let visit_term = |func: &cranelift_codegen::ir::Function,
                      block: Block,
                      reachable_blocks: &mut [bool],
                      block_worklist: &mut Vec<Block>,
                      vals: &mut [Lattice],
                      ssa_worklist: &mut Vec<Value>| {
        let Some(inst) = func.layout.last_inst(block) else {
            return;
        };
        if let InstructionData::Brif {
            arg,
            blocks: [then, otherwise],
            ..
        } = func.dfg.insts[inst]
        {
            let arg_v = func.dfg.resolve_aliases(arg);
            let bits = func.dfg.value_type(arg_v).bits();
            let [can_zero, can_nonzero] = truthy(get_val(vals, arg_v), bits);
            if can_nonzero {
                visit_edge(
                    func,
                    then,
                    reachable_blocks,
                    block_worklist,
                    vals,
                    ssa_worklist,
                );
            }
            if can_zero {
                visit_edge(
                    func,
                    otherwise,
                    reachable_blocks,
                    block_worklist,
                    vals,
                    ssa_worklist,
                );
            }
        } else {
            for call in func.dfg.insts[inst]
                .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
            {
                visit_edge(
                    func,
                    *call,
                    reachable_blocks,
                    block_worklist,
                    vals,
                    ssa_worklist,
                );
            }
        }
    };

    reachable_blocks[entry.as_u32() as usize] = true;
    for &param in func.dfg.block_params(entry) {
        let lat = if roots[param.as_u32() as usize] {
            Lattice::NonZero
        } else {
            Lattice::Bottom
        };
        set_val(&mut vals, &mut ssa_worklist, param, lat);
    }
    block_worklist.push(entry);

    // A branch can forward dozens of values to the same successor. Each
    // changed operand used to trigger a complete rescan of both argument
    // lists. Coalesce changes while draining the SSA worklist, then visit
    // each affected terminator once with the latest facts.
    let mut pending = vec![false; num_blocks];
    let mut terms = Vec::new();
    while !block_worklist.is_empty() || !ssa_worklist.is_empty() {
        while let Some(block) = block_worklist.pop() {
            for inst in func.layout.block_insts(block) {
                eval_inst(func, inst, &mut vals, &mut ssa_worklist);
            }
            visit_term(
                func,
                block,
                &mut reachable_blocks,
                &mut block_worklist,
                &mut vals,
                &mut ssa_worklist,
            );
        }
        while let Some(value) = ssa_worklist.pop() {
            let v_idx = value.as_u32() as usize;
            let start = use_offsets[v_idx] as usize;
            let end = use_offsets[v_idx + 1] as usize;
            for &(use_block, use_inst) in &use_entries[start..end] {
                if !reachable_blocks[use_block.as_u32() as usize] {
                    continue;
                }
                if func.layout.last_inst(use_block) == Some(use_inst) {
                    if !std::mem::replace(&mut pending[use_block.as_u32() as usize], true) {
                        terms.push(use_block);
                    }
                } else {
                    eval_inst(func, use_inst, &mut vals, &mut ssa_worklist);
                }
            }
        }
        for block in terms.drain(..) {
            pending[block.as_u32() as usize] = false;
            visit_term(
                func,
                block,
                &mut reachable_blocks,
                &mut block_worklist,
                &mut vals,
                &mut ssa_worklist,
            );
        }
    }

    let blocks = func.layout.blocks().collect::<Vec<_>>();
    for &block in &blocks {
        if !reachable_blocks[block.as_u32() as usize] {
            continue;
        }
        let Some(inst) = func.layout.last_inst(block) else {
            continue;
        };
        let InstructionData::Brif {
            arg,
            blocks: [then, otherwise],
            ..
        } = func.dfg.insts[inst]
        else {
            continue;
        };
        let arg_v = func.dfg.resolve_aliases(arg);
        let bits = func.dfg.value_type(arg_v).bits();
        let destination = match truthy(get_val(&vals, arg_v), bits) {
            [true, false] => otherwise,
            [false, true] => then,
            _ => continue,
        };
        func.dfg.insts[inst] = InstructionData::Jump {
            opcode: Opcode::Jump,
            destination,
        };
    }

    // Prune blocks unreachable after folding so dead guards do not inflate
    // IR work budgets or compiled machine code size.
    let mut live_blocks = vec![false; num_blocks];
    let mut dfs = vec![entry];
    live_blocks[entry.as_u32() as usize] = true;
    while let Some(block) = dfs.pop() {
        let Some(inst) = func.layout.last_inst(block) else {
            continue;
        };
        for call in func.dfg.insts[inst]
            .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
        {
            let target = call.block(&func.dfg.value_lists);
            let t_idx = target.as_u32() as usize;
            if !live_blocks[t_idx] {
                live_blocks[t_idx] = true;
                dfs.push(target);
            }
        }
    }
    for block in blocks {
        if !live_blocks[block.as_u32() as usize] {
            while let Some(inst) = func.layout.first_inst(block) {
                func.layout.remove_inst(inst);
            }
            func.layout.remove_block(block);
        }
    }
    found_boxed_float
}

/// Returns the originating unboxed `F64` SSA value if `inst` is a canonical
/// NaN-boxing `select(fcmp uno x, x, CANONICAL_NAN, bitcast.i64(x))`.
fn canonical_f64_source(
    func: &cranelift_codegen::ir::Function,
    inst: cranelift_codegen::ir::Inst,
) -> Option<Value> {
    use cranelift_codegen::ir::{InstructionData, Opcode, ValueDef};

    let InstructionData::Ternary {
        opcode: Opcode::Select,
        args: [cond, when_true, when_false],
    } = func.dfg.insts[inst]
    else {
        return None;
    };
    let when_true = func.dfg.resolve_aliases(when_true);
    let ValueDef::Result(nan_inst, 0) = func.dfg.value_def(when_true) else {
        return None;
    };
    let InstructionData::UnaryImm {
        opcode: Opcode::Iconst,
        imm,
    } = func.dfg.insts[nan_inst]
    else {
        return None;
    };
    if imm.bits() != JsValue::nan().jit_bits() as i64 {
        return None;
    }
    let when_false = func.dfg.resolve_aliases(when_false);
    let ValueDef::Result(raw_inst, 0) = func.dfg.value_def(when_false) else {
        return None;
    };
    let InstructionData::LoadNoOffset {
        opcode: Opcode::Bitcast,
        arg: raw_f64,
        ..
    } = func.dfg.insts[raw_inst]
    else {
        return None;
    };
    let raw_f64 = func.dfg.resolve_aliases(raw_f64);
    if func.dfg.value_type(raw_f64) != types::F64 {
        return None;
    }
    let cond = func.dfg.resolve_aliases(cond);
    let ValueDef::Result(cmp_inst, 0) = func.dfg.value_def(cond) else {
        return None;
    };
    let InstructionData::FloatCompare {
        opcode: Opcode::Fcmp,
        cond: FloatCC::Unordered,
        args: [lhs, rhs],
    } = func.dfg.insts[cmp_inst]
    else {
        return None;
    };
    (func.dfg.resolve_aliases(lhs) == raw_f64 && func.dfg.resolve_aliases(rhs) == raw_f64)
        .then_some(raw_f64)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoxedSource {
    F64(Value),
    I32(Value),
    Bool(Value),
}

impl BoxedSource {
    const fn raw(self) -> Value {
        match self {
            Self::F64(v) | Self::I32(v) | Self::Bool(v) => v,
        }
    }
}

/// Returns the originating unboxed primitive SSA value if `inst` is a canonical
/// NaN-boxing operation (`f64`, `i32`, or `bool`).
fn canonical_boxed_source(
    func: &cranelift_codegen::ir::Function,
    inst: cranelift_codegen::ir::Inst,
) -> Option<BoxedSource> {
    use cranelift_codegen::ir::{InstructionData, Opcode, ValueDef};

    if let Some(raw_f64) = canonical_f64_source(func, inst) {
        return Some(BoxedSource::F64(raw_f64));
    }
    let (payload, tag_bits) = match func.dfg.insts[inst] {
        InstructionData::BinaryImm64 {
            opcode: Opcode::BorImm,
            arg,
            imm,
        } => (func.dfg.resolve_aliases(arg), imm.bits()),
        InstructionData::Binary {
            opcode: Opcode::Bor,
            args: [a, b],
        } => {
            let a = func.dfg.resolve_aliases(a);
            let b = func.dfg.resolve_aliases(b);
            let const_of = |v: Value| match func.dfg.value_def(v) {
                ValueDef::Result(i, 0) => match func.dfg.insts[i] {
                    InstructionData::UnaryImm {
                        opcode: Opcode::Iconst,
                        imm,
                    } => Some(imm.bits()),
                    _ => None,
                },
                _ => None,
            };
            if let Some(c) = const_of(b) {
                (a, c)
            } else {
                let c = const_of(a)?;
                (b, c)
            }
        }
        _ => return None,
    };
    let ValueDef::Result(uext_inst, 0) = func.dfg.value_def(payload) else {
        return None;
    };
    let InstructionData::Unary {
        opcode: Opcode::Uextend,
        arg: src,
    } = func.dfg.insts[uext_inst]
    else {
        return None;
    };
    let src = func.dfg.resolve_aliases(src);
    let src_ty = func.dfg.value_type(src);
    if tag_bits == JsValue::JIT_INT32_TAG as i64 && src_ty == types::I32 {
        Some(BoxedSource::I32(src))
    } else if tag_bits == JsValue::from(false).jit_bits() as i64 && src_ty == types::I8 {
        Some(BoxedSource::Bool(src))
    } else {
        None
    }
}

/// A checked arithmetic fast path can box an integer even when the JS
/// operation has the more general Number type. Only trust the actual box,
/// never a numeric conversion that could also accept an integral double.
pub(super) fn boxed_i32(func: &cranelift_codegen::ir::Function, bits: Value) -> bool {
    let cranelift_codegen::ir::ValueDef::Result(inst, 0) =
        func.dfg.value_def(func.dfg.resolve_aliases(bits))
    else {
        return false;
    };
    matches!(
        canonical_boxed_source(func, inst),
        Some(BoxedSource::I32(_))
    )
}

fn value_def_block(func: &cranelift_codegen::ir::Function, val: Value) -> Option<Block> {
    use cranelift_codegen::ir::ValueDef;
    match func.dfg.value_def(func.dfg.resolve_aliases(val)) {
        ValueDef::Result(inst, _) => func.layout.inst_block(inst),
        ValueDef::Param(block, _) => Some(block),
        ValueDef::Union(..) => None,
    }
}

/// Elides redundant primitive boxing round-trips (`f64`, `i32`, `bool`) in
/// finalized SSA IR.
pub(super) fn elide_boxing_roundtrips(func: &mut cranelift_codegen::ir::Function) {
    use cranelift_codegen::ir::{BlockArg, BlockCall, InstructionData, Opcode};

    let Some(entry) = func.layout.entry_block() else {
        return;
    };
    let num_values = func.dfg.num_values();
    let num_blocks = func.dfg.num_blocks();

    let mut boxed_source: Vec<Option<BoxedSource>> = vec![None; num_values];
    let mut incoming: Vec<Vec<BlockCall>> = vec![Vec::new(); num_blocks];
    let mut found_any = false;

    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            if let Some(src) = canonical_boxed_source(func, inst) {
                let res = func.dfg.first_result(inst);
                boxed_source[res.as_u32() as usize] = Some(src);
                found_any = true;
            }
        }
        if let Some(last) = func.layout.last_inst(block) {
            for call in func.dfg.insts[last]
                .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
            {
                let target = call.block(&func.dfg.value_lists);
                if target != entry {
                    incoming[target.as_u32() as usize].push(*call);
                }
            }
        }
    }
    if !found_any {
        return;
    }

    // Propagate through block parameters whose incoming edges all supply the
    // exact same originating unboxed SSA value (guaranteeing dominance).
    let mut changed = true;
    while changed {
        changed = false;
        for (b_idx, calls) in incoming.iter().enumerate() {
            if calls.is_empty() {
                continue;
            }
            let block = Block::from_u32(b_idx as u32);
            let params = func.dfg.block_params(block);
            for (p_idx, &param) in params.iter().enumerate() {
                let p_val = param.as_u32() as usize;
                if boxed_source[p_val].is_some() || func.dfg.value_type(param) != WORD {
                    continue;
                }
                let mut common: Option<BoxedSource> = None;
                let mut ok = true;
                for &call in calls {
                    let Some(BlockArg::Value(arg_v)) = call.args(&func.dfg.value_lists).nth(p_idx)
                    else {
                        ok = false;
                        break;
                    };
                    let arg_v = func.dfg.resolve_aliases(arg_v);
                    if arg_v == param {
                        continue;
                    }
                    let Some(src) = boxed_source[arg_v.as_u32() as usize] else {
                        ok = false;
                        break;
                    };
                    match common {
                        None => common = Some(src),
                        Some(prev) if prev == src => {}
                        Some(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && let Some(src) = common {
                    boxed_source[p_val] = Some(src);
                    changed = true;
                }
            }
        }
    }

    let mut to_rewrite: Vec<(cranelift_codegen::ir::Inst, Value, Value)> = Vec::new();
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            match func.dfg.insts[inst] {
                InstructionData::LoadNoOffset {
                    opcode: Opcode::Bitcast,
                    arg,
                    ..
                } => {
                    let res = func.dfg.first_result(inst);
                    let arg_v = func.dfg.resolve_aliases(arg);
                    if func.dfg.value_type(res) == types::F64
                        && func.dfg.value_type(arg_v) == WORD
                        && let Some(BoxedSource::F64(orig_f64)) =
                            boxed_source[arg_v.as_u32() as usize]
                    {
                        to_rewrite.push((inst, res, orig_f64));
                    }
                }
                InstructionData::Unary {
                    opcode: Opcode::Ireduce,
                    arg,
                } => {
                    let res = func.dfg.first_result(inst);
                    let res_ty = func.dfg.value_type(res);
                    let arg_v = func.dfg.resolve_aliases(arg);
                    if func.dfg.value_type(arg_v) == WORD {
                        match (res_ty, boxed_source[arg_v.as_u32() as usize]) {
                            (types::I32, Some(BoxedSource::I32(orig_i32))) => {
                                to_rewrite.push((inst, res, orig_i32));
                            }
                            (types::I8, Some(BoxedSource::Bool(orig_bool))) => {
                                to_rewrite.push((inst, res, orig_bool));
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }
    for (inst, res, orig) in to_rewrite {
        func.dfg.detach_inst_results(inst);
        func.dfg.change_to_alias(res, orig);
        func.layout.remove_inst(inst);
    }
}

/// Sinks hot-block primitive boxing operations whose remaining uses all reside
/// inside cold blocks (e.g. boxed `i32`/`f64`/`bool` values kept alive only by
/// cold deopt snapshots after round-trip unboxing and dead block parameters
/// were removed).
pub(super) fn sink_cold_only_boxing(func: &mut cranelift_codegen::ir::Function) {
    use cranelift_codegen::cursor::{Cursor, FuncCursor};

    let num_values = func.dfg.num_values();
    let mut hot_boxes: Vec<(Value, BoxedSource)> = Vec::new();
    for block in func.layout.blocks() {
        if func.layout.is_cold(block) {
            continue;
        }
        for inst in func.layout.block_insts(block) {
            if let Some(src) = canonical_boxed_source(func, inst) {
                let res = func.dfg.first_result(inst);
                hot_boxes.push((res, src));
            }
        }
    }
    if hot_boxes.is_empty() {
        return;
    }

    let mut box_idx_by_val = vec![u32::MAX; num_values];
    for (idx, &(res, _)) in hot_boxes.iter().enumerate() {
        box_idx_by_val[res.as_u32() as usize] = idx as u32;
    }
    let mut has_hot_use = vec![false; hot_boxes.len()];
    let mut cold_use_blocks: Vec<Vec<Block>> = vec![Vec::new(); hot_boxes.len()];

    for block in func.layout.blocks() {
        let is_cold = func.layout.is_cold(block);
        for inst in func.layout.block_insts(block) {
            for raw_v in func.dfg.inst_values(inst) {
                let v = func.dfg.resolve_aliases(raw_v);
                let idx = box_idx_by_val[v.as_u32() as usize];
                if idx == u32::MAX {
                    continue;
                }
                let idx = idx as usize;
                if !is_cold {
                    has_hot_use[idx] = true;
                } else if !cold_use_blocks[idx].contains(&block) {
                    cold_use_blocks[idx].push(block);
                }
            }
        }
    }

    let mut sink_map: FxHashMap<Block, Vec<(Value, BoxedSource)>> = FxHashMap::default();
    for (idx, &(res, src)) in hot_boxes.iter().enumerate() {
        if has_hot_use[idx] || cold_use_blocks[idx].is_empty() {
            continue;
        }
        let orig_def_block = value_def_block(func, src.raw());
        if cold_use_blocks[idx]
            .iter()
            .any(|&b| Some(b) == orig_def_block)
        {
            continue;
        }
        for &cold_block in &cold_use_blocks[idx] {
            sink_map.entry(cold_block).or_default().push((res, src));
        }
    }

    for (cold_block, entries) in sink_map {
        let mut replacements: FxHashMap<Value, Value> = FxHashMap::default();
        let first_existing = func.layout.first_inst(cold_block);
        {
            let mut cursor = FuncCursor::new(func);
            cursor.goto_first_inst(cold_block);
            for (old_res, src) in entries {
                let new_res = match src {
                    BoxedSource::I32(raw) => {
                        let ext = cursor.ins().uextend(WORD, raw);
                        cursor.ins().bor_imm(ext, JsValue::JIT_INT32_TAG as i64)
                    }
                    BoxedSource::Bool(raw) => {
                        let ext = cursor.ins().uextend(WORD, raw);
                        cursor
                            .ins()
                            .bor_imm(ext, JsValue::from(false).jit_bits() as i64)
                    }
                    BoxedSource::F64(raw) => {
                        let nan = cursor.ins().fcmp(FloatCC::Unordered, raw, raw);
                        let bits = cursor.ins().bitcast(WORD, MemFlags::new(), raw);
                        let canonical = cursor.ins().iconst(WORD, JsValue::nan().jit_bits() as i64);
                        cursor.ins().select(nan, canonical, bits)
                    }
                };
                replacements.insert(old_res, new_res);
            }
        }
        let mut cur = first_existing;
        while let Some(inst) = cur {
            let next = func.layout.next_inst(inst);
            let mut changed_inst = false;
            let mapped: Vec<Value> = func
                .dfg
                .inst_values(inst)
                .map(|v| {
                    let resolved = func.dfg.resolve_aliases(v);
                    if let Some(&rep) = replacements.get(&resolved) {
                        changed_inst = true;
                        rep
                    } else {
                        v
                    }
                })
                .collect();
            if changed_inst {
                func.dfg.overwrite_inst_values(inst, mapped.into_iter());
            }
            cur = next;
        }
    }
}

fn inst_has_side_effect(
    func: &cranelift_codegen::ir::Function,
    inst: cranelift_codegen::ir::Inst,
) -> bool {
    use cranelift_codegen::ir::InstructionData;
    let data = &func.dfg.insts[inst];
    let opcode = data.opcode();
    if opcode.is_call()
        || opcode.is_branch()
        || opcode.is_terminator()
        || opcode.is_return()
        || opcode.can_trap()
        || opcode.other_side_effects()
        || opcode.can_store()
    {
        return true;
    }
    if opcode.can_load() {
        return match *data {
            InstructionData::StackLoad { .. } => false,
            InstructionData::Load { flags, .. } => !flags.notrap(),
            _ => true,
        };
    }
    false
}

/// Removes dead block parameters, dead pure instructions, and trivial/uniform
/// block parameters (where every non-self incoming edge supplies the same SSA
/// value) from finalized SSA IR.
pub(super) fn prune_dead_and_trivial_block_params(func: &mut cranelift_codegen::ir::Function) {
    use cranelift_codegen::cursor::{Cursor, FuncCursor};
    use cranelift_codegen::ir::{BlockArg, InstructionData, Opcode, ValueDef};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum TrivialArg {
        Value(Value),
        Const(Type, i64),
    }

    let const_of = |func: &cranelift_codegen::ir::Function, v: Value| -> Option<(Type, i64)> {
        let ValueDef::Result(inst, 0) = func.dfg.value_def(v) else {
            return None;
        };
        let InstructionData::UnaryImm {
            opcode: Opcode::Iconst,
            imm,
        } = func.dfg.insts[inst]
        else {
            return None;
        };
        Some((func.dfg.value_type(v), imm.bits()))
    };

    let Some(entry) = func.layout.entry_block() else {
        return;
    };

    loop {
        let num_blocks = func.dfg.num_blocks();
        let num_values = func.dfg.num_values();
        let num_insts = func.dfg.num_insts();

        // Map each target block to its incoming terminator instructions.
        let mut incoming_terms: Vec<Vec<cranelift_codegen::ir::Inst>> =
            vec![Vec::new(); num_blocks];
        let mut all_blocks = Vec::new();
        for block in func.layout.blocks() {
            all_blocks.push(block);
            if let Some(last) = func.layout.last_inst(block) {
                for call in func.dfg.insts[last]
                    .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
                {
                    let target = call.block(&func.dfg.value_lists);
                    if target != entry {
                        let list = &mut incoming_terms[target.as_u32() as usize];
                        if list.last() != Some(&last) {
                            list.push(last);
                        }
                    }
                }
            }
        }

        // Step 1: Backward liveness (ADCE) over instructions and block parameters.
        let mut live_inst = vec![false; num_insts];
        let mut live_param = vec![false; num_values];
        let mut inst_worklist = Vec::new();
        let mut param_worklist: Vec<(Block, usize)> = Vec::new();

        let mark_value = |func: &cranelift_codegen::ir::Function,
                          raw_v: Value,
                          live_inst: &mut [bool],
                          live_param: &mut [bool],
                          inst_worklist: &mut Vec<cranelift_codegen::ir::Inst>,
                          param_worklist: &mut Vec<(Block, usize)>| {
            let v = func.dfg.resolve_aliases(raw_v);
            match func.dfg.value_def(v) {
                ValueDef::Result(def_inst, _) => {
                    let idx = def_inst.as_u32() as usize;
                    if !live_inst[idx] {
                        live_inst[idx] = true;
                        inst_worklist.push(def_inst);
                    }
                }
                ValueDef::Param(def_block, p_idx) => {
                    if def_block != entry {
                        let v_idx = v.as_u32() as usize;
                        if !live_param[v_idx] {
                            live_param[v_idx] = true;
                            param_worklist.push((def_block, p_idx));
                        }
                    }
                }
                ValueDef::Union(..) => {}
            }
        };

        for &block in &all_blocks {
            for inst in func.layout.block_insts(block) {
                if inst_has_side_effect(func, inst) {
                    let idx = inst.as_u32() as usize;
                    if !live_inst[idx] {
                        live_inst[idx] = true;
                        inst_worklist.push(inst);
                    }
                }
            }
        }

        while !inst_worklist.is_empty() || !param_worklist.is_empty() {
            while let Some(inst) = inst_worklist.pop() {
                for &arg in func.dfg.inst_args(inst) {
                    mark_value(
                        func,
                        arg,
                        &mut live_inst,
                        &mut live_param,
                        &mut inst_worklist,
                        &mut param_worklist,
                    );
                }
            }
            while let Some((block, p_idx)) = param_worklist.pop() {
                for &term in &incoming_terms[block.as_u32() as usize] {
                    for call in func.dfg.insts[term]
                        .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
                    {
                        if call.block(&func.dfg.value_lists) != block {
                            continue;
                        }
                        if let Some(BlockArg::Value(arg_v)) =
                            call.args(&func.dfg.value_lists).nth(p_idx)
                        {
                            mark_value(
                                func,
                                arg_v,
                                &mut live_inst,
                                &mut live_param,
                                &mut inst_worklist,
                                &mut param_worklist,
                            );
                        }
                    }
                }
            }
        }

        // Remove dead block parameters and their incoming BlockCall arguments.
        for &block in &all_blocks {
            if block == entry {
                continue;
            }
            let dead_params: Vec<(usize, Value)> = func
                .dfg
                .block_params(block)
                .iter()
                .enumerate()
                .filter_map(|(p_idx, &param)| {
                    (!live_param[param.as_u32() as usize]).then_some((p_idx, param))
                })
                .collect();
            if dead_params.is_empty() {
                continue;
            }
            for &(p_idx, param) in dead_params.iter().rev() {
                func.dfg.remove_block_param(param);
                for &term in &incoming_terms[block.as_u32() as usize] {
                    let dfg = &mut func.dfg;
                    for call in dfg.insts[term]
                        .branch_destination_mut(&mut dfg.jump_tables, &mut dfg.exception_tables)
                    {
                        if call.block(&dfg.value_lists) == block {
                            call.remove(p_idx, &mut dfg.value_lists);
                        }
                    }
                }
            }
        }

        // Remove dead pure instructions.
        for &block in &all_blocks {
            let mut cur = func.layout.first_inst(block);
            while let Some(inst) = cur {
                let next = func.layout.next_inst(inst);
                if !live_inst[inst.as_u32() as usize] {
                    func.layout.remove_inst(inst);
                }
                cur = next;
            }
        }

        // Step 2: Collapse trivial/uniform block parameters (all non-self
        // incoming edges supply either the exact same SSA value or identical
        // integer constants).
        let mut collapsed_any = false;
        for &block in &all_blocks {
            if block == entry {
                continue;
            }
            let terms = &incoming_terms[block.as_u32() as usize];
            if terms.is_empty() {
                continue;
            }
            let trivial: Vec<(usize, Value, TrivialArg)> = func
                .dfg
                .block_params(block)
                .iter()
                .enumerate()
                .filter_map(|(p_idx, &param)| {
                    let mut unique: Option<TrivialArg> = None;
                    for &term in terms {
                        for call in func.dfg.insts[term]
                            .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
                        {
                            if call.block(&func.dfg.value_lists) != block {
                                continue;
                            }
                            let Some(BlockArg::Value(arg_v)) =
                                call.args(&func.dfg.value_lists).nth(p_idx)
                            else {
                                return None;
                            };
                            let resolved = func.dfg.resolve_aliases(arg_v);
                            if resolved == param {
                                continue;
                            }
                            let cur_const = const_of(func, resolved);
                            match (unique, cur_const) {
                                (None, _) => unique = Some(TrivialArg::Value(resolved)),
                                (Some(TrivialArg::Value(prev)), _) if prev == resolved => {}
                                (Some(TrivialArg::Value(prev)), Some((ty, bits)))
                                    if const_of(func, prev) == Some((ty, bits)) =>
                                {
                                    unique = Some(TrivialArg::Const(ty, bits));
                                }
                                (Some(TrivialArg::Const(ty, bits)), Some((ty2, bits2)))
                                    if ty == ty2 && bits == bits2 => {}
                                _ => return None,
                            }
                        }
                    }
                    unique.map(|v| (p_idx, param, v))
                })
                .collect();
            if trivial.is_empty() {
                continue;
            }
            for &(p_idx, param, replacement) in trivial.iter().rev() {
                let target = match replacement {
                    TrivialArg::Value(v) => {
                        let resolved = func.dfg.resolve_aliases(v);
                        if resolved == param {
                            continue;
                        }
                        resolved
                    }
                    TrivialArg::Const(ty, bits) => {
                        let mut cursor = FuncCursor::new(func);
                        cursor.goto_first_inst(block);
                        cursor.ins().iconst(ty, bits)
                    }
                };
                func.dfg.remove_block_param(param);
                func.dfg.change_to_alias(param, target);
                for &term in terms {
                    let dfg = &mut func.dfg;
                    for call in dfg.insts[term]
                        .branch_destination_mut(&mut dfg.jump_tables, &mut dfg.exception_tables)
                    {
                        if call.block(&dfg.value_lists) == block {
                            call.remove(p_idx, &mut dfg.value_lists);
                        }
                    }
                }
                collapsed_any = true;
            }
        }

        if !collapsed_any {
            break;
        }
    }
}

/// Unboxes hot `WORD` block parameters whose non-self incoming edges all carry
/// canonically boxed `i32` or `bool` values (or matching constants) and whose
/// non-cold uses consume only the unboxed primitive, sinking NaN-boxing to cold
/// deopt blocks. Returns `true` if any block parameter was unboxed.
pub(super) fn unbox_boxed_block_params(func: &mut cranelift_codegen::ir::Function) -> bool {
    use cranelift_codegen::cursor::{Cursor, FuncCursor};
    use cranelift_codegen::ir::immediates::Imm64;
    use cranelift_codegen::ir::{BlockArg, InstructionData, Opcode, ValueDef};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum UnboxKind {
        I32,
        Bool,
    }

    #[derive(Clone, Copy)]
    struct ParamUse {
        block: Block,
        inst: cranelift_codegen::ir::Inst,
        block_arg: Option<(Block, usize)>,
    }

    struct UnboxCandidate {
        block: Block,
        p_idx: usize,
        param: Value,
        kind: UnboxKind,
        hot_insts: Vec<cranelift_codegen::ir::Inst>,
        cold_blocks: Vec<Block>,
    }

    let Some(entry) = func.layout.entry_block() else {
        return false;
    };
    let num_blocks = func.dfg.num_blocks();
    let num_values = func.dfg.num_values();
    let false_bits = JsValue::from(false).jit_bits();
    let true_bits = JsValue::from(true).jit_bits();

    let incoming_kind = |func: &cranelift_codegen::ir::Function,
                         v: Value|
     -> Option<(UnboxKind, Option<Value>, i64)> {
        let ValueDef::Result(inst, 0) = func.dfg.value_def(v) else {
            return None;
        };
        if let Some(src) = canonical_boxed_source(func, inst) {
            return match src {
                BoxedSource::I32(raw) => Some((UnboxKind::I32, Some(raw), 0)),
                BoxedSource::Bool(raw) => Some((UnboxKind::Bool, Some(raw), 0)),
                BoxedSource::F64(_) => None,
            };
        }
        let InstructionData::UnaryImm {
            opcode: Opcode::Iconst,
            imm,
        } = func.dfg.insts[inst]
        else {
            return None;
        };
        let bits = imm.bits() as u64;
        if (bits & JsValue::JIT_KIND_MASK) == JsValue::JIT_INT32_TAG {
            Some((UnboxKind::I32, None, i64::from(bits as i32)))
        } else if bits == false_bits {
            Some((UnboxKind::Bool, None, 0))
        } else if bits == true_bits {
            Some((UnboxKind::Bool, None, 1))
        } else {
            None
        }
    };

    let mut all_blocks = Vec::new();
    let mut incoming_terms: Vec<Vec<(Block, cranelift_codegen::ir::Inst)>> =
        vec![Vec::new(); num_blocks];
    let mut uses: Vec<Vec<ParamUse>> = vec![Vec::new(); num_values];

    for block in func.layout.blocks() {
        all_blocks.push(block);
        for inst in func.layout.block_insts(block) {
            for &raw_v in func.dfg.inst_args(inst) {
                let v = func.dfg.resolve_aliases(raw_v);
                uses[v.as_u32() as usize].push(ParamUse {
                    block,
                    inst,
                    block_arg: None,
                });
            }
            for call in func.dfg.insts[inst]
                .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
            {
                let target = call.block(&func.dfg.value_lists);
                if target != entry {
                    let list = &mut incoming_terms[target.as_u32() as usize];
                    if list.last() != Some(&(block, inst)) {
                        list.push((block, inst));
                    }
                }
                for (arg_idx, arg) in call.args(&func.dfg.value_lists).enumerate() {
                    if let BlockArg::Value(raw_v) = arg {
                        let v = func.dfg.resolve_aliases(raw_v);
                        uses[v.as_u32() as usize].push(ParamUse {
                            block,
                            inst,
                            block_arg: Some((target, arg_idx)),
                        });
                    }
                }
            }
        }
    }

    let mut candidates: Vec<UnboxCandidate> = Vec::new();

    for &block in &all_blocks {
        if block == entry || func.layout.is_cold(block) {
            continue;
        }
        let terms = &incoming_terms[block.as_u32() as usize];
        if terms.is_empty() {
            continue;
        }
        for (p_idx, &param) in func.dfg.block_params(block).iter().enumerate() {
            if func.dfg.value_type(param) != WORD {
                continue;
            }
            let param_uses = &uses[param.as_u32() as usize];
            if param_uses.is_empty() {
                continue;
            }
            let mut kind_opt: Option<UnboxKind> = None;
            let mut incoming_ok = true;
            'check_in: for &(_, term) in terms {
                for call in func.dfg.insts[term]
                    .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
                {
                    if call.block(&func.dfg.value_lists) != block {
                        continue;
                    }
                    let Some(BlockArg::Value(arg_v)) = call.args(&func.dfg.value_lists).nth(p_idx)
                    else {
                        incoming_ok = false;
                        break 'check_in;
                    };
                    let resolved = func.dfg.resolve_aliases(arg_v);
                    if resolved == param {
                        continue;
                    }
                    let Some((k, _, _)) = incoming_kind(func, resolved) else {
                        incoming_ok = false;
                        break 'check_in;
                    };
                    match kind_opt {
                        None => kind_opt = Some(k),
                        Some(prev) if prev == k => {}
                        Some(_) => {
                            incoming_ok = false;
                            break 'check_in;
                        }
                    }
                }
            }
            let Some(kind) = kind_opt.filter(|_| incoming_ok) else {
                continue;
            };

            let mut hot_insts = Vec::new();
            let mut cold_blocks = Vec::new();
            let mut uses_ok = true;
            for &ParamUse {
                block: use_block,
                inst: use_inst,
                block_arg,
            } in param_uses
            {
                if let Some((target, arg_idx)) = block_arg {
                    if target == block && arg_idx == p_idx {
                        continue;
                    }
                    if func.layout.is_cold(use_block) {
                        if !cold_blocks.contains(&use_block) {
                            cold_blocks.push(use_block);
                        }
                        continue;
                    }
                    uses_ok = false;
                    break;
                }
                if func.layout.is_cold(use_block) {
                    if !cold_blocks.contains(&use_block) {
                        cold_blocks.push(use_block);
                    }
                    continue;
                }
                let ok = match (kind, func.dfg.insts[use_inst]) {
                    (
                        UnboxKind::I32,
                        InstructionData::Unary {
                            opcode: Opcode::Ireduce,
                            ..
                        },
                    ) => {
                        let res = func.dfg.first_result(use_inst);
                        func.dfg.value_type(res) == types::I32
                    }
                    (
                        UnboxKind::Bool,
                        InstructionData::Unary {
                            opcode: Opcode::Ireduce,
                            ..
                        },
                    ) => {
                        let res = func.dfg.first_result(use_inst);
                        func.dfg.value_type(res) == types::I8
                    }
                    (
                        UnboxKind::Bool,
                        InstructionData::IntCompareImm {
                            opcode: Opcode::IcmpImm,
                            cond: IntCC::Equal | IntCC::NotEqual,
                            imm,
                            ..
                        },
                    ) => {
                        let bits = imm.bits() as u64;
                        bits == false_bits || bits == true_bits
                    }
                    _ => false,
                };
                if !ok {
                    uses_ok = false;
                    break;
                }
                if !hot_insts.contains(&use_inst) {
                    hot_insts.push(use_inst);
                }
            }
            if uses_ok && (!hot_insts.is_empty() || !cold_blocks.is_empty()) {
                candidates.push(UnboxCandidate {
                    block,
                    p_idx,
                    param,
                    kind,
                    hot_insts,
                    cold_blocks,
                });
            }
        }
    }

    if candidates.is_empty() {
        return false;
    }

    let mut cold_sinks: FxHashMap<Block, Vec<(Value, Value, UnboxKind)>> = FxHashMap::default();

    for UnboxCandidate {
        block,
        p_idx,
        param,
        kind,
        hot_insts,
        cold_blocks,
    } in candidates
    {
        let raw_ty = match kind {
            UnboxKind::I32 => types::I32,
            UnboxKind::Bool => types::I8,
        };
        let raw_param = func.dfg.append_block_param(block, raw_ty);

        for &(_pred_block, term) in &incoming_terms[block.as_u32() as usize] {
            let mut per_call: Vec<(usize, Value)> = Vec::new();
            let call_count = func.dfg.insts[term]
                .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
                .len();
            for call_idx in 0..call_count {
                let target_and_arg = {
                    let call = &func.dfg.insts[term]
                        .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
                        [call_idx];
                    if call.block(&func.dfg.value_lists) == block {
                        call.args(&func.dfg.value_lists)
                            .nth(p_idx)
                            .and_then(|a| a.as_value())
                    } else {
                        None
                    }
                };
                let Some(arg_v) = target_and_arg else {
                    continue;
                };
                let resolved = func.dfg.resolve_aliases(arg_v);
                let raw_arg = if resolved == param {
                    raw_param
                } else {
                    let (_, opt_raw, imm_val) =
                        incoming_kind(func, resolved).expect("verified boxed incoming arg");
                    if let Some(raw) = opt_raw {
                        raw
                    } else {
                        let mut cursor = FuncCursor::new(func);
                        cursor.goto_inst(term);
                        cursor.ins().iconst(raw_ty, imm_val)
                    }
                };
                per_call.push((call_idx, raw_arg));
            }
            for (call_idx, raw_arg) in per_call {
                let dfg = &mut func.dfg;
                let call = &mut dfg.insts[term]
                    .branch_destination_mut(&mut dfg.jump_tables, &mut dfg.exception_tables)
                    [call_idx];
                call.append_argument(BlockArg::Value(raw_arg), &mut dfg.value_lists);
            }
        }

        for use_inst in hot_insts {
            match func.dfg.insts[use_inst] {
                InstructionData::Unary {
                    opcode: Opcode::Ireduce,
                    ..
                } => {
                    let res = func.dfg.first_result(use_inst);
                    func.dfg.detach_inst_results(use_inst);
                    func.dfg.change_to_alias(res, raw_param);
                    func.layout.remove_inst(use_inst);
                }
                InstructionData::IntCompareImm {
                    opcode: Opcode::IcmpImm,
                    cond,
                    imm,
                    ..
                } => {
                    let imm_bool = i64::from(imm.bits() as u64 == true_bits);
                    func.dfg.insts[use_inst] = InstructionData::IntCompareImm {
                        opcode: Opcode::IcmpImm,
                        cond,
                        arg: raw_param,
                        imm: Imm64::new(imm_bool),
                    };
                }
                _ => unreachable!("verified hot use"),
            }
        }

        for cold_block in cold_blocks {
            cold_sinks
                .entry(cold_block)
                .or_default()
                .push((param, raw_param, kind));
        }
    }

    for (cold_block, entries) in cold_sinks {
        let mut replacements: FxHashMap<Value, Value> = FxHashMap::default();
        let first_existing = func.layout.first_inst(cold_block);
        {
            let mut cursor = FuncCursor::new(func);
            cursor.goto_first_inst(cold_block);
            for (old_param, raw_param, kind) in entries {
                let ext = cursor.ins().uextend(WORD, raw_param);
                let tag = match kind {
                    UnboxKind::I32 => JsValue::JIT_INT32_TAG as i64,
                    UnboxKind::Bool => false_bits as i64,
                };
                let boxed = cursor.ins().bor_imm(ext, tag);
                replacements.insert(old_param, boxed);
            }
        }
        let mut cur = first_existing;
        while let Some(inst) = cur {
            let next = func.layout.next_inst(inst);
            let mut changed_inst = false;
            let mapped: Vec<Value> = func
                .dfg
                .inst_values(inst)
                .map(|v| {
                    let resolved = func.dfg.resolve_aliases(v);
                    if let Some(&rep) = replacements.get(&resolved) {
                        changed_inst = true;
                        rep
                    } else {
                        v
                    }
                })
                .collect();
            if changed_inst {
                func.dfg.overwrite_inst_values(inst, mapped.into_iter());
            }
            cur = next;
        }
    }

    true
}
