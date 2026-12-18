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
                    visit_term(
                        func,
                        use_block,
                        &mut reachable_blocks,
                        &mut block_worklist,
                        &mut vals,
                        &mut ssa_worklist,
                    );
                } else {
                    eval_inst(func, use_inst, &mut vals, &mut ssa_worklist);
                }
            }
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

/// Elides redundant `f64 -> NaN-canonicalized WORD -> bitcast.f64` round-trips
/// in finalized SSA IR so Cranelift's DCE eliminates dead `vmovq + vucomisd +
/// cmovp + vmovq` sequences between back-to-back floating-point operations.
pub(super) fn elide_f64_boxing_roundtrips(func: &mut cranelift_codegen::ir::Function) {
    use cranelift_codegen::ir::{BlockArg, BlockCall, InstructionData, Opcode};

    let Some(entry) = func.layout.entry_block() else {
        return;
    };
    let num_values = func.dfg.num_values();
    let num_blocks = func.dfg.num_blocks();

    let mut boxed_to_f64: Vec<Option<Value>> = vec![None; num_values];
    let mut incoming: Vec<Vec<BlockCall>> = vec![Vec::new(); num_blocks];
    let mut found_any = false;

    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            if let Some(raw_f64) = canonical_f64_source(func, inst) {
                let res = func.dfg.first_result(inst);
                boxed_to_f64[res.as_u32() as usize] = Some(raw_f64);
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
    // exact same originating `F64` SSA value (guaranteeing dominance).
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
                if boxed_to_f64[p_val].is_some() || func.dfg.value_type(param) != WORD {
                    continue;
                }
                let mut common: Option<Value> = None;
                let mut ok = true;
                for &call in calls {
                    let Some(BlockArg::Value(arg_v)) = call.args(&func.dfg.value_lists).nth(p_idx)
                    else {
                        ok = false;
                        break;
                    };
                    let arg_v = func.dfg.resolve_aliases(arg_v);
                    let Some(src_f64) = boxed_to_f64[arg_v.as_u32() as usize] else {
                        ok = false;
                        break;
                    };
                    match common {
                        None => common = Some(src_f64),
                        Some(prev) if prev == src_f64 => {}
                        Some(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && let Some(src_f64) = common {
                    boxed_to_f64[p_val] = Some(src_f64);
                    changed = true;
                }
            }
        }
    }

    let mut to_rewrite: Vec<(cranelift_codegen::ir::Inst, Value, Value)> = Vec::new();
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            if let InstructionData::LoadNoOffset {
                opcode: Opcode::Bitcast,
                arg,
                ..
            } = func.dfg.insts[inst]
            {
                let res = func.dfg.first_result(inst);
                let arg_v = func.dfg.resolve_aliases(arg);
                if func.dfg.value_type(res) == types::F64
                    && func.dfg.value_type(arg_v) == WORD
                    && let Some(orig_f64) = boxed_to_f64[arg_v.as_u32() as usize]
                {
                    to_rewrite.push((inst, res, orig_f64));
                }
            }
        }
    }
    for (inst, res, orig_f64) in to_rewrite {
        func.dfg.detach_inst_results(inst);
        func.dfg.change_to_alias(res, orig_f64);
        func.layout.remove_inst(inst);
    }
}
