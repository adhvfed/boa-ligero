//! Machine code for a loop with inferred representations.

use std::{mem::offset_of, ptr};

use arrayvec::ArrayVec;
use boa_gc::Gc;
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlags, SigRef, StackSlot, StackSlotData, StackSlotKind, Type,
    Value,
    condcodes::{FloatCC, IntCC},
    types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{Linkage, Module};
use rustc_hash::FxHashMap;

use crate::{Context, JsValue};

use super::{
    super::{
        super::{
            primitive::checked_integer_arithmetic,
            property::{ReadReceiver, fixed_named_slot, inherited_slot},
        },
        Activation as OptActivation, Function as OptFunction, MAX_CODE_BYTES, MAX_ROOTS, RootSlots,
        Value as NativeValue, clone_root,
        graph::binding_env_poison_flag,
    },
    Activation, Binary, CalleeDeoptFrame, CalleePlan, CalleeStep, Entry, Exit, Failure, Kernel,
    KernelDeps, Kind, LoopOperation, MAX_ARRAYS, MAX_CALL_ARGS, MAX_LOOP_OPERANDS, MAX_REGISTERS,
    MAX_WORK, Site, Source, Step, Target, Tier, View,
    analysis::{Held, InlinedCall, Layout, OperandState, State, write as write_state},
    append_fast_dense, bit,
    bounds::{Affine, Base, Bounds, WordLoad, Words},
    extract_fast_view_1, extract_fast_view_2, extract_fast_view_n, fill_fast_dense,
    finish_fast_deopt_callee, finish_fast_deopt_outer, finish_fast_failure, read_fast_array_length,
    read_fast_binding, read_fast_global_fallback,
};

#[path = "product.rs"]
mod product;

const MAX_IR: usize = 16_384;

#[derive(Clone, Copy, Debug)]
struct IntRange {
    min: i64,
    max: i64,
}

impl IntRange {
    const ANY: Self = Self {
        min: i32::MIN as i64,
        max: i32::MAX as i64,
    };

    const fn exact(value: i32) -> Self {
        Self {
            min: value as i64,
            max: value as i64,
        }
    }

    const fn intersect(self, other: Self) -> Self {
        let min = if self.min > other.min {
            self.min
        } else {
            other.min
        };
        let max = if self.max < other.max {
            self.max
        } else {
            other.max
        };
        if min <= max { Self { min, max } } else { self }
    }

    const fn exact_value(self) -> Option<i64> {
        if self.min == self.max {
            Some(self.min)
        } else {
            None
        }
    }

    const fn clamp_i32(min: i128, max: i128) -> Self {
        let lo = i32::MIN as i128;
        let hi = i32::MAX as i128;
        let min = if min < lo { lo } else { min } as i64;
        let max = if max > hi { hi } else { max } as i64;
        Self { min, max }
    }
}

impl Kind {
    /// The machine type of this representation, if it needs a register.
    const fn lane(self) -> Option<(usize, Type)> {
        match self {
            Self::Int => Some((0, types::I32)),
            Self::Double => Some((1, types::F64)),
            Self::Bool => Some((2, types::I8)),
            Self::Undefined | Self::Object(_) => None,
        }
    }
}

extern "C" fn remainder(lhs: f64, rhs: f64) -> f64 {
    (lhs % rhs).copysign(lhs)
}

#[derive(Clone, Copy)]
struct Operand(Kind, Value);

struct FastSigs {
    view1: SigRef,
    view2: SigRef,
    view_n: SigRef,
    append_dense: SigRef,
    fill_dense: SigRef,
    array_len: SigRef,
    binding: SigRef,
    global_fallback: SigRef,
    poison_flag: SigRef,
    clone_root: SigRef,
    finish_fail: SigRef,
    deopt_outer: SigRef,
    deopt_callee: SigRef,
}

const EXIT_CTX_OPT_ACTIVATION: i32 = 0;
const EXIT_CTX_REGISTERS: i32 = 8;
const EXIT_CTX_LOOP_ITERS: i32 = 16;
const EXIT_CTX_LIMIT: i32 = 24;
const EXIT_CTX_SIZE: u32 = 32;

enum Mode<'a> {
    Standard {
        activation: Value,
    },
    Fast {
        opt_activation: Value,
        registers: Value,
        receiver_bits: Value,
        receiver_owner: Value,
        callee_owner: Value,
        exit_ctx_slot: StackSlot,
        object_pairs_slot: Option<StackSlot>,
        array_owners_slot: Option<StackSlot>,
        input_pair_meta: Vec<Option<(i32, bool)>>,
        outer_iters: Option<Variable>,
        function: &'a OptFunction,
        deps: &'a mut KernelDeps,
        sigs: FastSigs,
    },
}

struct CalleeEmitState<'a> {
    outer_index: usize,
    outer_state: State,
    outer_operands: OperandState,
    call: &'a InlinedCall,
    callee_blocks: Vec<Option<Block>>,
    callee_regs: [[Option<Variable>; 3]; MAX_REGISTERS],
    callee_acc: [Option<Variable>; 3],
    callee_start_slot: StackSlot,
    receiver_val: Option<Value>,
    arg_vals: ArrayVec<Option<Value>, MAX_CALL_ARGS>,
    current_acc: Kind,
    current_ci: usize,
    first_loop_header: usize,
    loop_written_mask: u64,
    pre_loop_ranges: [Option<IntRange>; MAX_REGISTERS],
    neg_zero_obs: Vec<u64>,
}

struct Emitter<'a, 'b> {
    builder: &'a mut FunctionBuilder<'b>,
    site: &'a Site,
    layout: &'a Layout,
    mode: Mode<'a>,
    remainder: SigRef,
    inputs: Vec<Option<Value>>,
    /// The data and the length of each borrowed array.
    views: ArrayVec<(Value, Value), MAX_ARRAYS>,
    /// Mutable `(data, len)` variables for arrays with cold `index == len` dense append.
    view_vars: ArrayVec<Option<(Variable, Variable)>, MAX_ARRAYS>,
    /// Bitmask of arrays eligible for cold `index == len` dense append in outer `Step::Store`.
    appendable_arrays: u64,
    blocks: Vec<Option<Block>>,
    registers: [[Option<Variable>; 3]; MAX_REGISTERS],
    operands: [[Option<Variable>; 3]; MAX_LOOP_OPERANDS],
    callee: Option<CalleeEmitState<'a>>,
    dirty: Variable,
    remaining: Variable,
    exits: Vec<Exit>,
    /// Flow-insensitive SSA value integer ranges.
    ssa_ranges: FxHashMap<Value, IntRange>,
    /// Per-block refined integer ranges (e.g. from array bounds checks).
    block_ranges: FxHashMap<Value, IntRange>,
    /// Per-block checked array element addresses `(array, key) -> addr`.
    checked_addr: FxHashMap<(usize, Value), Value>,
    /// Per-block loaded array elements `(array, key) -> val` (invalidated on stores).
    loaded_elems: FxHashMap<(usize, Value), Value>,
    /// Per-op bitmask of outer registers whose `-0.0` vs `+0.0` distinction can be observed.
    outer_neg_zero_obs: Vec<u64>,
    /// Array accesses and affine integer operations guarded at loop entry.
    proven: Vec<bool>,
    proven_start: usize,
    /// The guarded loop fits strictly within the current preemption countdown.
    preemption_guarded: bool,
    words: Option<Words>,
    packed_products: FxHashMap<Value, (i32, Value)>,
    checked_words: Option<Vec<Option<Block>>>,
    word_loads: Vec<WordLoad>,
    loaded_words: FxHashMap<usize, Value>,
}

impl Emitter<'_, '_> {
    fn outer_variable(&mut self, register: usize, kind: Kind) -> Option<Variable> {
        let (lane, ty) = kind.lane()?;
        if let Some(variable) = self.registers[register][lane] {
            return Some(variable);
        }
        let variable = self.builder.declare_var(ty);
        self.registers[register][lane] = Some(variable);
        Some(variable)
    }

    fn operand_variable(&mut self, slot: usize, kind: Kind) -> Option<Variable> {
        let (lane, ty) = kind.lane()?;
        if let Some(variable) = self.operands[slot][lane] {
            return Some(variable);
        }
        let variable = self.builder.declare_var(ty);
        self.operands[slot][lane] = Some(variable);
        Some(variable)
    }

    fn set_operand_slot(&mut self, slot: usize, kind: Kind, value: Option<Value>) {
        if let Some(variable) = self.operand_variable(slot, kind) {
            self.builder
                .def_var(variable, value.expect("unboxed operand"));
        }
    }

    fn get_operand_slot(&mut self, slot: usize, kind: Kind) -> Option<Value> {
        let variable = self.operand_variable(slot, kind)?;
        Some(self.builder.use_var(variable))
    }

    fn variable(&mut self, register: usize, kind: Kind) -> Option<Variable> {
        let (lane, ty) = kind.lane()?;
        if let Some(callee) = self.callee.as_mut() {
            if let Some(variable) = callee.callee_regs[register][lane] {
                return Some(variable);
            }
            let variable = self.builder.declare_var(ty);
            callee.callee_regs[register][lane] = Some(variable);
            return Some(variable);
        }
        self.outer_variable(register, kind)
    }

    fn clear_block_cache(&mut self) {
        self.packed_products.clear();
        self.block_ranges.clear();
        self.checked_addr.clear();
        self.loaded_elems.clear();
    }

    fn view(&mut self, array: usize) -> (Value, Value) {
        if let Some((data_var, len_var)) = self.view_vars[array] {
            (
                self.builder.use_var(data_var),
                self.builder.use_var(len_var),
            )
        } else {
            self.views[array]
        }
    }

    fn compute_appendable_arrays(site: &Site, layout: &Layout) -> u64 {
        // Appending can grow `array.length`, so skip if any loop-invariant `.length` was hoisted.
        if layout
            .inputs
            .iter()
            .any(|input| matches!(input.source, Source::Named { length: true, .. }))
        {
            return 0;
        }
        let mut mask = 0_u64;
        for (index, op) in site.operations.iter().enumerate() {
            if let Step::Store(object, _, _) = op.step
                && let Some(state) = layout.states[index]
            {
                let (array, _) = layout.element_of(&state, object);
                mask |= 1_u64 << array;
            }
        }
        mask
    }

    fn range_of(&self, value: Value) -> IntRange {
        let base = self
            .ssa_ranges
            .get(&value)
            .copied()
            .unwrap_or(IntRange::ANY);
        match self.block_ranges.get(&value) {
            Some(&refined) => base.intersect(refined),
            None => base,
        }
    }

    fn mul_bounds(a: IntRange, b: IntRange) -> (i128, i128, bool, bool) {
        let products = [
            i128::from(a.min) * i128::from(b.min),
            i128::from(a.min) * i128::from(b.max),
            i128::from(a.max) * i128::from(b.min),
            i128::from(a.max) * i128::from(b.max),
        ];
        let min = *products.iter().min().expect("four products");
        let max = *products.iter().max().expect("four products");
        let can_overflow = min < i128::from(i32::MIN) || max > i128::from(i32::MAX);
        let can_neg_zero =
            (a.min < 0 && b.min <= 0 && b.max >= 0) || (b.min < 0 && a.min <= 0 && a.max >= 0);
        (min, max, can_overflow, can_neg_zero)
    }

    /// Backward transfer function for `-0.0` vs `+0.0` observability across a single `Step`.
    /// Given `out` (registers whose `-0.0` distinction can be observed after `step`), returns
    /// the bitmask of registers whose `-0.0` distinction can be observed before `step`.
    fn neg_zero_transfer(step: Step, out: u64) -> u64 {
        let (reads, writes) = step.effects();
        let mut live_in = out & !writes;
        match step {
            Step::Constant(..)
            | Step::Hoisted(..)
            | Step::Pop(_)
            | Step::Iteration
            | Step::Jump
            | Step::Update(..)
            | Step::Not(_)
            | Step::Int32(..)
            | Step::Compare(..)
            | Step::Test(..)
            | Step::Load(..)
            | Step::Binary(
                _,
                _,
                _,
                Binary::And
                | Binary::Or
                | Binary::Xor
                | Binary::ShiftLeft
                | Binary::ShiftRight
                | Binary::UnsignedShiftRight
                | Binary::Compare(_),
            ) => {}
            Step::Move(dst, src) => {
                if out & bit(dst) != 0 {
                    live_in |= bit(src);
                }
            }
            Step::Negate(reg) => {
                if out & bit(reg) != 0 {
                    live_in |= bit(reg);
                }
            }
            Step::Binary(dst, lhs, rhs, Binary::Add | Binary::Sub | Binary::Mul) => {
                if out & bit(dst) != 0 {
                    live_in |= bit(lhs) | bit(rhs);
                }
            }
            Step::Store(_, _, value) => {
                live_in |= bit(value);
            }
            Step::Binary(_, _, _, Binary::Div)
            | Step::Remainder(..)
            | Step::Named(..)
            | Step::Push(_)
            | Step::Call(_) => {
                live_in |= reads;
            }
        }
        live_in
    }

    fn compute_outer_neg_zero_obs(site: &Site) -> Vec<u64> {
        let len = site.operations.len();
        let mut obs = vec![0_u64; len];
        let target_obs = |obs: &[u64], target: Target| match target {
            Target::Inside(next) => obs[next],
            Target::Outside(exit) => site.exits[exit].1,
        };
        loop {
            let mut changed = false;
            for i in (0..len).rev() {
                let op = &site.operations[i];
                let mut out = target_obs(&obs, op.next);
                if let Some(branch) = op.branch {
                    out |= target_obs(&obs, branch);
                }
                let next_in = Self::neg_zero_transfer(op.step, out);
                if next_in != obs[i] {
                    obs[i] = next_in;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        obs
    }

    fn compute_callee_reg_analysis(plan: &CalleePlan) -> (usize, u64, Vec<u64>) {
        let len = plan.operations.len();
        let mut first_loop_header = len;
        for (ci, op) in plan.operations.iter().enumerate() {
            for target in op.branch.into_iter().chain(op.next) {
                if target <= ci && target < first_loop_header {
                    first_loop_header = target;
                }
            }
        }
        let pre_loop_straight_line = first_loop_header > 0
            && first_loop_header < len
            && (0..first_loop_header).all(|ci| {
                let op = &plan.operations[ci];
                op.branch.is_none() && op.next == Some(ci + 1)
            });
        let first_loop_header = if pre_loop_straight_line {
            first_loop_header
        } else {
            0
        };
        let mut loop_written_mask = 0_u64;
        for op in plan.operations.iter().skip(first_loop_header) {
            loop_written_mask |= op.step.effects().1;
        }
        let mut obs = vec![0_u64; len];
        loop {
            let mut changed = false;
            for ci in (0..len).rev() {
                let op = &plan.operations[ci];
                let mut out = 0_u64;
                if let Some(next) = op.next {
                    out |= obs[next];
                }
                if let Some(branch) = op.branch {
                    out |= obs[branch];
                }
                let next_in = match op.step {
                    CalleeStep::Loop(step) => Self::neg_zero_transfer(step, out),
                    CalleeStep::SetAccumulator(src) => out | bit(src),
                    CalleeStep::GetArgument(dst, _) | CalleeStep::FromAccumulator(dst) => {
                        out & !bit(dst)
                    }
                    CalleeStep::CheckReturn | CalleeStep::Return => out,
                };
                if next_in != obs[ci] {
                    obs[ci] = next_in;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        (first_loop_header, loop_written_mask, obs)
    }

    /// True if skipping the `-0.0` check on `Step::Binary(dst, .., Binary::Mul)` at `index`
    /// is observationally equivalent to ECMAScript, including at every possible deopt point.
    fn mul_neg_zero_unobservable(&self, index: usize, dst: u8, state: &State) -> bool {
        let (next_obs, next_info) = if let Some(callee) = self.callee.as_ref() {
            let op = &callee.call.plan.operations[index];
            let mut out = 0_u64;
            if let Some(next) = op.next {
                out |= callee.neg_zero_obs[next];
            }
            if let Some(branch) = op.branch {
                out |= callee.neg_zero_obs[branch];
            }
            let next_info = op
                .next
                .filter(|&next| op.branch.is_none() && callee.callee_blocks[next].is_none())
                .and_then(|next| {
                    let next_op = &callee.call.plan.operations[next];
                    let CalleeStep::Loop(step) = next_op.step else {
                        return None;
                    };
                    let mut after = 0_u64;
                    if let Some(n) = next_op.next {
                        after |= callee.neg_zero_obs[n];
                    }
                    if let Some(b) = next_op.branch {
                        after |= callee.neg_zero_obs[b];
                    }
                    Some((step, after))
                });
            (out, next_info)
        } else {
            let op = &self.site.operations[index];
            let target_obs = |target: Target| match target {
                Target::Inside(next) => self.outer_neg_zero_obs[next],
                Target::Outside(exit) => self.site.exits[exit].1,
            };
            let mut out = target_obs(op.next);
            if let Some(branch) = op.branch {
                out |= target_obs(branch);
            }
            let next_info = match op.next {
                Target::Inside(next) if op.branch.is_none() && self.blocks[next].is_none() => {
                    let next_op = &self.site.operations[next];
                    let mut after = target_obs(next_op.next);
                    if let Some(b) = next_op.branch {
                        after |= target_obs(b);
                    }
                    Some((next_op.step, after))
                }
                _ => None,
            };
            (out, next_info)
        };
        if next_obs & bit(dst) == 0 {
            return true;
        }
        // If `dst` is immediately consumed by `add_dst = dst + other` in the same block,
        // `dst` is not `-0`-observed after the add, and `other` is a `Kind::Int` register
        // (which cannot hold `-0.0` when `add_dst` is `-0`-observed because backward dataflow
        // already propagated `bit(other)` to `other`'s definition), then `other + (-0.0) === other + (+0.0)`
        // and adding `0` to an `i32` cannot overflow/deopt.
        if let Some((Step::Binary(add_dst, a, b, Binary::Add), after_obs)) = next_info
            && ((a == dst) ^ (b == dst))
            && (add_dst == dst || after_obs & bit(dst) == 0)
        {
            let other = if a == dst { b } else { a };
            if matches!(
                state[usize::from(other)],
                Some(Held {
                    kind: Kind::Int,
                    ..
                })
            ) {
                return true;
            }
        }
        false
    }

    fn set(&mut self, register: usize, kind: Kind, value: Option<Value>) {
        if let Some(callee) = self.callee.as_mut()
            && callee.current_ci < callee.first_loop_header
        {
            callee.pre_loop_ranges[register] = if kind == Kind::Int {
                value.and_then(|val| self.ssa_ranges.get(&val).copied())
            } else {
                None
            };
        }
        if let Some(variable) = self.variable(register, kind) {
            self.builder
                .def_var(variable, value.expect("unboxed register"));
        }
    }

    fn get(&mut self, register: usize, kind: Kind) -> Option<Value> {
        let variable = self.variable(register, kind)?;
        let value = self.builder.use_var(variable);
        if kind == Kind::Int
            && !self.ssa_ranges.contains_key(&value)
            && let Some(callee) = self.callee.as_ref()
            && callee.current_ci >= callee.first_loop_header
            && callee.loop_written_mask & bit(register) == 0
            && let Some(range) = callee.pre_loop_ranges[register]
        {
            self.ssa_ranges.insert(value, range);
        }
        if kind == Kind::Int
            && let Some(words) = self.words
            && words.factors & bit(register) != 0
        {
            self.refine_unsigned(value, words.factor_max());
        }
        Some(value)
    }

    fn get_outer(&mut self, register: usize, kind: Kind) -> Option<Value> {
        let variable = self.outer_variable(register, kind)?;
        Some(self.builder.use_var(variable))
    }

    fn set_outer(&mut self, register: usize, kind: Kind, value: Option<Value>) {
        if let Some(variable) = self.outer_variable(register, kind) {
            self.builder
                .def_var(variable, value.expect("unboxed register"));
        }
    }

    fn callee_acc_var(&mut self, kind: Kind) -> Option<Variable> {
        let (lane, ty) = kind.lane()?;
        let callee = self.callee.as_mut().expect("active callee");
        if let Some(variable) = callee.callee_acc[lane] {
            return Some(variable);
        }
        let variable = self.builder.declare_var(ty);
        callee.callee_acc[lane] = Some(variable);
        Some(variable)
    }

    fn set_callee_acc(&mut self, kind: Kind, value: Option<Value>) {
        if let Some(variable) = self.callee_acc_var(kind) {
            self.builder
                .def_var(variable, value.expect("unboxed accumulator"));
        }
    }

    fn get_callee_acc(&mut self, kind: Kind) -> Option<Value> {
        let variable = self.callee_acc_var(kind)?;
        Some(self.builder.use_var(variable))
    }

    fn operand(&mut self, state: &State, register: u8) -> Operand {
        let register = usize::from(register);
        let kind = state[register].expect("analyzed operand").kind;
        let value = self
            .get(register, kind)
            .unwrap_or_else(|| self.builder.ins().iconst(types::I8, 0));
        Operand(kind, value)
    }

    fn double(&mut self, Operand(kind, value): Operand) -> Value {
        match kind {
            Kind::Int => self.builder.ins().fcvt_from_sint(types::F64, value),
            _ => value,
        }
    }

    /// Whether moving between two outer states needs any instructions.
    fn converts(&self, state: &State, operands: &OperandState, target: Target) -> bool {
        let Target::Inside(index) = target else {
            return true;
        };
        let next = self.layout.states[index].as_ref().expect("reached block");
        let reg_diff = state.iter().zip(next).any(|(held, next)| {
            matches!((held, next), (Some(held), Some(next))
                if held.kind != next.kind || held.partial != next.partial)
        });
        if reg_diff {
            return true;
        }
        let next_ops = self.layout.operand_states[index]
            .as_ref()
            .expect("reached operands");
        operands
            .iter()
            .zip(next_ops.iter())
            .any(|(left, right)| left != right)
    }

    /// End the current outer block with a move to `target`.
    fn flow(&mut self, state: &State, operands: &OperandState, target: Target) {
        let index = match target {
            Target::Inside(index) => index,
            Target::Outside(index) => {
                let live = self.site.exits[index].1;
                self.exit(state, operands, target, live, None);
                return;
            }
        };
        let next = *self.layout.states[index].as_ref().expect("reached block");
        let mut newly_dirty = 0;
        for (register, (held, next)) in state.iter().zip(&next).enumerate() {
            let (Some(held), Some(next)) = (held, next) else {
                continue;
            };
            if held.kind == Kind::Int && next.kind == Kind::Double {
                let value = self
                    .get_outer(register, Kind::Int)
                    .expect("integer register");
                let value = self.builder.ins().fcvt_from_sint(types::F64, value);
                self.set_outer(register, Kind::Double, Some(value));
            }
            if next.partial && !held.partial {
                newly_dirty |= bit(register);
            }
        }
        let next_ops = self.layout.operand_states[index]
            .as_ref()
            .expect("reached operands")
            .clone();
        for (slot, (&from_kind, &to_kind)) in operands.iter().zip(next_ops.iter()).enumerate() {
            if from_kind == Kind::Int && to_kind == Kind::Double {
                let value = self
                    .get_operand_slot(slot, Kind::Int)
                    .expect("integer operand");
                let value = self.builder.ins().fcvt_from_sint(types::F64, value);
                self.set_operand_slot(slot, Kind::Double, Some(value));
            }
        }
        if newly_dirty != 0 {
            let dirty = self.builder.use_var(self.dirty);
            let dirty = self.builder.ins().bor_imm(dirty, newly_dirty as i64);
            self.builder.def_var(self.dirty, dirty);
        }
        let block = self.blocks[index].expect("branch target block");
        self.builder.ins().jump(block, &[]);
    }

    /// Return to the boxed code at `target`.
    fn exit(
        &mut self,
        state: &State,
        operands: &OperandState,
        target: Target,
        live: u64,
        failed: Option<Failure>,
    ) {
        match self.mode {
            Mode::Standard { .. } => self.exit_standard(state, target, live, failed),
            Mode::Fast { .. } => self.exit_fast(state, operands, target, live, failed),
        }
    }

    fn exit_standard(&mut self, state: &State, target: Target, live: u64, failed: Option<Failure>) {
        let mut writes = Vec::new();
        for (register, held) in state.iter().enumerate() {
            let Some(Held {
                kind,
                partial,
                clean: false,
            }) = *held
            else {
                continue;
            };
            if live & bit(register) == 0 {
                continue;
            }
            if let Some(value) = self.get_outer(register, kind) {
                let value = match kind {
                    Kind::Double => self
                        .builder
                        .ins()
                        .bitcast(types::I64, MemFlags::new(), value),
                    _ => self.builder.ins().uextend(types::I64, value),
                };
                let offset = offset_of!(Activation, registers) + register * size_of::<u64>();
                self.store(value, offset);
            }
            writes.push((register as u8, kind, partial));
        }
        let dirty = self.builder.use_var(self.dirty);
        self.store(dirty, offset_of!(Activation, dirty));
        let limit = self.load(types::I64, offset_of!(Activation, limit));
        let remaining = self.builder.use_var(self.remaining);
        let iterations = self.builder.ins().isub(limit, remaining);
        self.store(iterations, offset_of!(Activation, iterations));
        let index = self
            .builder
            .ins()
            .iconst(types::I32, self.exits.len() as i64);
        self.builder.ins().return_(&[index]);
        self.exits.push(Exit {
            target,
            failed,
            writes: writes.into_boxed_slice(),
        });
    }

    fn box_fast_value(
        &mut self,
        kind: Kind,
        value: Option<Value>,
        root_objects: bool,
    ) -> (Value, Value) {
        let zero = self.builder.ins().iconst(types::I64, 0);
        match kind {
            Kind::Int => {
                let val = value.expect("int value");
                let payload = self.builder.ins().uextend(types::I64, val);
                let bits = self
                    .builder
                    .ins()
                    .bor_imm(payload, JsValue::JIT_INT32_TAG as i64);
                (bits, zero)
            }
            Kind::Double => {
                let val = value.expect("double value");
                let nan = self.builder.ins().fcmp(FloatCC::Unordered, val, val);
                let raw = self.builder.ins().bitcast(types::I64, MemFlags::new(), val);
                let canonical = self
                    .builder
                    .ins()
                    .iconst(types::I64, JsValue::nan().jit_bits() as i64);
                let bits = self.builder.ins().select(nan, canonical, raw);
                (bits, zero)
            }
            Kind::Bool => {
                let val = value.expect("bool value");
                let true_bits = self
                    .builder
                    .ins()
                    .iconst(types::I64, JsValue::from(true).jit_bits() as i64);
                let false_bits = self
                    .builder
                    .ins()
                    .iconst(types::I64, JsValue::from(false).jit_bits() as i64);
                let bits = self.builder.ins().select(val, true_bits, false_bits);
                (bits, zero)
            }
            Kind::Undefined => {
                let bits = self
                    .builder
                    .ins()
                    .iconst(types::I64, JsValue::undefined().jit_bits() as i64);
                (bits, zero)
            }
            Kind::Object(input) => {
                let Mode::Fast {
                    exit_ctx_slot,
                    object_pairs_slot,
                    ref input_pair_meta,
                    ref sigs,
                    ..
                } = self.mode
                else {
                    unreachable!("fast boxing in standard mode");
                };
                let sig_clone_root = sigs.clone_root;
                let (offset, needs_root) =
                    input_pair_meta[usize::from(input)].expect("spilled object input pair");
                let pairs_slot = object_pairs_slot.expect("object_pairs_slot allocated");
                let bits = self
                    .builder
                    .ins()
                    .stack_load(types::I64, pairs_slot, offset);
                let owner_or_slot =
                    self.builder
                        .ins()
                        .stack_load(types::I64, pairs_slot, offset + 8);
                let owner = if root_objects && needs_root {
                    let opt_activation = self.builder.ins().stack_load(
                        types::I64,
                        exit_ctx_slot,
                        EXIT_CTX_OPT_ACTIVATION,
                    );
                    let helper = self
                        .builder
                        .ins()
                        .iconst(types::I64, clone_root as *const () as usize as i64);
                    let call = self.builder.ins().call_indirect(
                        sig_clone_root,
                        helper,
                        &[opt_activation, owner_or_slot],
                    );
                    self.builder.inst_results(call)[0]
                } else {
                    owner_or_slot
                };
                (bits, owner)
            }
        }
    }

    fn store_native_value(&mut self, base_ptr: Value, index: usize, bits: Value, owner: Value) {
        let base = (index * size_of::<NativeValue>()) as i32;
        self.builder.ins().store(
            MemFlags::trusted(),
            bits,
            base_ptr,
            base + offset_of!(NativeValue, bits) as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            owner,
            base_ptr,
            base + offset_of!(NativeValue, owner) as i32,
        );
    }

    fn write_back_outer_registers(&mut self, state: &State, live: u64, root_objects: bool) {
        let Mode::Fast { exit_ctx_slot, .. } = self.mode else {
            unreachable!("fast writeback in standard mode");
        };
        let mut registers = None;
        for (register, held) in state.iter().enumerate() {
            let Some(Held {
                kind,
                partial,
                clean: false,
            }) = *held
            else {
                continue;
            };
            if live & bit(register) == 0 {
                continue;
            }
            let regs_ptr = *registers.get_or_insert_with(|| {
                self.builder
                    .ins()
                    .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_REGISTERS)
            });
            let skip = if partial {
                let write_block = self.builder.create_block();
                let skip = self.builder.create_block();
                let dirty = self.builder.use_var(self.dirty);
                let written = self.builder.ins().band_imm(dirty, bit(register) as i64);
                self.builder
                    .ins()
                    .brif(written, write_block, &[], skip, &[]);
                self.builder.switch_to_block(write_block);
                Some(skip)
            } else {
                None
            };
            let value = self.get_outer(register, kind);
            let (bits, owner) = self.box_fast_value(kind, value, root_objects);
            self.store_native_value(regs_ptr, register, bits, owner);
            if let Some(skip) = skip {
                self.builder.ins().jump(skip, &[]);
                self.builder.switch_to_block(skip);
            }
        }
    }

    fn materialize_outer_operands(&mut self, operands: &[Kind]) -> Value {
        if operands.is_empty() {
            return self.builder.ins().iconst(types::I64, 0);
        }
        let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (operands.len() * size_of::<NativeValue>()) as u32,
            3,
        ));
        let ptr = self.builder.ins().stack_addr(types::I64, slot, 0);
        for (index, &kind) in operands.iter().enumerate() {
            let value = self.get_operand_slot(index, kind);
            let (bits, owner) = self.box_fast_value(kind, value, false);
            self.store_native_value(ptr, index, bits, owner);
        }
        ptr
    }

    fn exit_fast(
        &mut self,
        state: &State,
        operands: &OperandState,
        target: Target,
        live: u64,
        failed: Option<Failure>,
    ) {
        let Mode::Fast {
            exit_ctx_slot,
            outer_iters,
            ref sigs,
            ..
        } = self.mode
        else {
            unreachable!("fast exit in standard mode");
        };
        let sig_finish_fail = sigs.finish_fail;
        let sig_deopt_outer = sigs.deopt_outer;

        let is_outer_deopt = failed.is_some()
            && matches!(target, Target::Inside(index) if self.site.operations[index].depth > 0);
        self.write_back_outer_registers(state, live, !is_outer_deopt);

        let opt_activation =
            self.builder
                .ins()
                .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_OPT_ACTIVATION);
        let loop_iters_ptr =
            self.builder
                .ins()
                .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_LOOP_ITERS);
        let remaining = self.builder.use_var(self.remaining);
        let limit_val = self
            .builder
            .ins()
            .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_LIMIT);
        let unaccounted_iters = self.builder.ins().isub(limit_val, remaining);
        let outer_iters_val =
            outer_iters.map_or(unaccounted_iters, |var| self.builder.use_var(var));

        if let Some(failure) = failed {
            let site_ptr = self
                .builder
                .ins()
                .iconst(types::I64, ptr::from_ref(self.site) as usize as i64);
            let failure_code = match failure {
                Failure::Overflow => 0,
                Failure::Preempt => 1,
                Failure::Other => 2,
            };
            let failure_code = self.builder.ins().iconst(types::I8, failure_code);

            if is_outer_deopt && let Target::Inside(op_index) = target {
                let depth = usize::from(self.site.operations[op_index].depth);
                let operands_ptr = self.materialize_outer_operands(&operands[..depth]);
                let op_index_val = self.builder.ins().iconst(types::I32, op_index as i64);
                let depth_val = self.builder.ins().iconst(types::I32, depth as i64);
                let helper = self.builder.ins().iconst(
                    types::I64,
                    finish_fast_deopt_outer as *const () as usize as i64,
                );
                let call = self.builder.ins().call_indirect(
                    sig_deopt_outer,
                    helper,
                    &[
                        opt_activation,
                        site_ptr,
                        loop_iters_ptr,
                        op_index_val,
                        failure_code,
                        outer_iters_val,
                        unaccounted_iters,
                        operands_ptr,
                        depth_val,
                    ],
                );
                let resume = self.builder.inst_results(call)[0];
                self.builder.ins().return_(&[resume]);
                return;
            }

            let encoded_target = match target {
                Target::Inside(index) => index as u32,
                Target::Outside(index) => 0x8000_0000 | (index as u32),
            };
            let encoded_target = self
                .builder
                .ins()
                .iconst(types::I32, i64::from(encoded_target));
            let helper = self
                .builder
                .ins()
                .iconst(types::I64, finish_fast_failure as *const () as usize as i64);
            let call = self.builder.ins().call_indirect(
                sig_finish_fail,
                helper,
                &[
                    opt_activation,
                    site_ptr,
                    loop_iters_ptr,
                    encoded_target,
                    failure_code,
                    outer_iters_val,
                    unaccounted_iters,
                ],
            );
            let resume = self.builder.inst_results(call)[0];
            self.builder.ins().return_(&[resume]);
            return;
        }

        // Normal exit: update preemption countdown and stats inline with zero C calls.
        let context = self.builder.ins().load(
            types::I64,
            MemFlags::trusted(),
            opt_activation,
            offset_of!(OptActivation, context) as i32,
        );
        let rem_i32 = self.builder.ins().ireduce(types::I32, remaining);
        self.builder.ins().store(
            MemFlags::trusted(),
            rem_i32,
            context,
            offset_of!(Context, preemption_countdown) as i32,
        );
        let entries_off = offset_of!(OptActivation, loop_entries) as i32;
        let entries =
            self.builder
                .ins()
                .load(types::I64, MemFlags::trusted(), opt_activation, entries_off);
        let entries = self.builder.ins().iadd_imm(entries, 1);
        self.builder
            .ins()
            .store(MemFlags::trusted(), entries, opt_activation, entries_off);
        let iters_off = offset_of!(OptActivation, loop_iterations) as i32;
        let total =
            self.builder
                .ins()
                .load(types::I64, MemFlags::trusted(), opt_activation, iters_off);
        let total = self.builder.ins().iadd(total, unaccounted_iters);
        self.builder
            .ins()
            .store(MemFlags::trusted(), total, opt_activation, iters_off);

        let update_iters = self.builder.create_block();
        let done_iters = self.builder.create_block();
        self.builder
            .ins()
            .brif(loop_iters_ptr, update_iters, &[], done_iters, &[]);
        self.builder.switch_to_block(update_iters);
        let current = self
            .builder
            .ins()
            .load(types::I64, MemFlags::trusted(), loop_iters_ptr, 0);
        let updated = self.builder.ins().iadd(current, outer_iters_val);
        self.builder
            .ins()
            .store(MemFlags::trusted(), updated, loop_iters_ptr, 0);
        self.builder.ins().jump(done_iters, &[]);
        self.builder.switch_to_block(done_iters);

        let balance_ptr = self
            .builder
            .ins()
            .iconst(types::I64, self.site.balance.as_ptr() as usize as i64);
        let zero_i32 = self.builder.ins().iconst(types::I32, 0);
        self.builder
            .ins()
            .store(MemFlags::trusted(), zero_i32, balance_ptr, 0);

        let resume = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(self.site.resume_point(target)));
        self.builder.ins().return_(&[resume]);
    }

    fn deopt_callee(&mut self, callee_index: usize, callee_state: &State, failure: Failure) {
        let Mode::Fast {
            exit_ctx_slot,
            outer_iters,
            ref sigs,
            ..
        } = self.mode
        else {
            unreachable!("callee deopt in standard mode");
        };
        let sig_deopt_callee = sigs.deopt_callee;

        let (
            outer_index,
            outer_state,
            outer_operands,
            call,
            callee_start_slot,
            receiver_val,
            arg_vals,
            acc_kind,
        ) = {
            let c = self.callee.as_ref().expect("active callee");
            (
                c.outer_index,
                c.outer_state,
                c.outer_operands.clone(),
                c.call,
                c.callee_start_slot,
                c.receiver_val,
                c.arg_vals.clone(),
                c.current_acc,
            )
        };

        let outer_live = self.site.operations[outer_index].live;
        self.write_back_outer_registers(&outer_state, outer_live, false);

        let opt_activation =
            self.builder
                .ins()
                .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_OPT_ACTIVATION);
        let loop_iters_ptr =
            self.builder
                .ins()
                .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_LOOP_ITERS);

        let input_count = usize::from(call.argc) + 2;
        let outer_depth = outer_operands.len() - input_count;
        let outer_operands_ptr = self.materialize_outer_operands(&outer_operands[..outer_depth]);

        let inputs_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (input_count * size_of::<NativeValue>()) as u32,
            3,
        ));
        let inputs_ptr = self.builder.ins().stack_addr(types::I64, inputs_slot, 0);
        let (recv_bits, recv_owner) = self.box_fast_value(call.receiver, receiver_val, false);
        self.store_native_value(inputs_ptr, 0, recv_bits, recv_owner);
        let (callee_bits, callee_owner) =
            self.box_fast_value(Kind::Object(call.callee_input), None, false);
        self.store_native_value(inputs_ptr, 1, callee_bits, callee_owner);
        for (index, (&arg_kind, &arg_val)) in call.args.iter().zip(arg_vals.iter()).enumerate() {
            let (bits, owner) = self.box_fast_value(arg_kind, arg_val, false);
            self.store_native_value(inputs_ptr, index + 2, bits, owner);
        }

        let reg_count = usize::from(call.plan.register_count);
        let callee_op = &call.plan.operations[callee_index];
        let callee_live = callee_op.live;
        let regs_ptr = if reg_count == 0 {
            self.builder.ins().iconst(types::I64, 0)
        } else {
            let regs_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                (reg_count * size_of::<NativeValue>()) as u32,
                3,
            ));
            let ptr = self.builder.ins().stack_addr(types::I64, regs_slot, 0);
            for register in 0..reg_count {
                if callee_live & bit(register) == 0 {
                    continue;
                }
                let kind = callee_state[register].map_or(Kind::Undefined, |held| held.kind);
                let val = self.get(register, kind);
                let (bits, owner) = self.box_fast_value(kind, val, false);
                self.store_native_value(ptr, register, bits, owner);
            }
            ptr
        };

        let acc_val = self.get_callee_acc(acc_kind);
        let (acc_bits, acc_owner) = self.box_fast_value(acc_kind, acc_val, false);

        let frame_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            size_of::<CalleeDeoptFrame>() as u32,
            3,
        ));
        let frame_ptr = self.builder.ins().stack_addr(types::I64, frame_slot, 0);

        let remaining = self.builder.use_var(self.remaining);
        let limit_val = self
            .builder
            .ins()
            .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_LIMIT);
        let unaccounted_iters = self.builder.ins().isub(limit_val, remaining);
        let outer_iters_val =
            outer_iters.map_or(unaccounted_iters, |var| self.builder.use_var(var));
        let start_remaining = self
            .builder
            .ins()
            .stack_load(types::I64, callee_start_slot, 0);
        let callee_iters_val = self.builder.ins().isub(start_remaining, remaining);

        let outer_op_val = self.builder.ins().iconst(types::I32, outer_index as i64);
        let callee_pc_val = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(callee_op.pc));
        let code_id_val = self
            .builder
            .ins()
            .iconst(types::I64, call.plan.code.debug_id as i64);
        let failure_code = match failure {
            Failure::Overflow => 0,
            Failure::Preempt => 1,
            Failure::Other => 2,
        };
        let failure_val = self.builder.ins().iconst(types::I8, failure_code);
        let input_count_val = self.builder.ins().iconst(types::I8, input_count as i64);
        let reg_count_val = self.builder.ins().iconst(types::I8, reg_count as i64);
        let outer_depth_val = self.builder.ins().iconst(types::I8, outer_depth as i64);
        let callee_live_val = self.builder.ins().iconst(types::I64, callee_live as i64);

        let flags = MemFlags::trusted();
        self.builder.ins().store(
            flags,
            outer_op_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, outer_op_index) as i32,
        );
        self.builder.ins().store(
            flags,
            callee_pc_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_pc) as i32,
        );
        self.builder.ins().store(
            flags,
            code_id_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_code_id) as i32,
        );
        self.builder.ins().store(
            flags,
            failure_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, failure_code) as i32,
        );
        self.builder.ins().store(
            flags,
            input_count_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_input_count) as i32,
        );
        self.builder.ins().store(
            flags,
            reg_count_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_reg_count) as i32,
        );
        self.builder.ins().store(
            flags,
            outer_depth_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, outer_depth) as i32,
        );
        self.builder.ins().store(
            flags,
            outer_iters_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, outer_iters) as i32,
        );
        self.builder.ins().store(
            flags,
            callee_iters_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_iters) as i32,
        );
        self.builder.ins().store(
            flags,
            unaccounted_iters,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, unaccounted_iters) as i32,
        );
        self.builder.ins().store(
            flags,
            callee_live_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_live_mask) as i32,
        );
        self.builder.ins().store(
            flags,
            outer_operands_ptr,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, outer_operands) as i32,
        );
        self.builder.ins().store(
            flags,
            inputs_ptr,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_inputs) as i32,
        );
        self.builder.ins().store(
            flags,
            regs_ptr,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_regs) as i32,
        );
        self.builder.ins().store(
            flags,
            acc_bits,
            frame_ptr,
            (offset_of!(CalleeDeoptFrame, callee_acc) + offset_of!(NativeValue, bits)) as i32,
        );
        self.builder.ins().store(
            flags,
            acc_owner,
            frame_ptr,
            (offset_of!(CalleeDeoptFrame, callee_acc) + offset_of!(NativeValue, owner)) as i32,
        );

        let site_ptr = self
            .builder
            .ins()
            .iconst(types::I64, ptr::from_ref(self.site) as usize as i64);
        let helper = self.builder.ins().iconst(
            types::I64,
            finish_fast_deopt_callee as *const () as usize as i64,
        );
        let call_inst = self.builder.ins().call_indirect(
            sig_deopt_callee,
            helper,
            &[opt_activation, site_ptr, loop_iters_ptr, frame_ptr],
        );
        let resume = self.builder.inst_results(call_inst)[0];
        self.builder.ins().return_(&[resume]);
    }

    fn activation(&self) -> Value {
        match self.mode {
            Mode::Standard { activation } => activation,
            Mode::Fast { .. } => unreachable!("standard activation access in fast mode"),
        }
    }

    fn store(&mut self, value: Value, offset: usize) {
        let activation = self.activation();
        self.builder
            .ins()
            .store(MemFlags::trusted(), value, activation, offset as i32);
    }

    fn load(&mut self, ty: Type, offset: usize) -> Value {
        let activation = self.activation();
        self.builder
            .ins()
            .load(ty, MemFlags::trusted(), activation, offset as i32)
    }

    /// Resume before this bytecode if a check fails. The caller must not
    /// have changed memory or any register yet.
    fn check(
        &mut self,
        failed: Value,
        index: usize,
        state: &State,
        operands: &OperandState,
        failure: Failure,
    ) {
        // The checked copy can replay this operation with the current locals.
        // Keep the frame materialization out of the versioned arithmetic body.
        if let Some(blocks) = &mut self.checked_words {
            let exit = *blocks[index].get_or_insert_with(|| self.builder.create_block());
            let passed = self.builder.create_block();
            self.builder.ins().brif(failed, exit, &[], passed, &[]);
            self.builder.seal_block(passed);
            self.builder.switch_to_block(passed);
            return;
        }
        let exit = self.builder.create_block();
        let passed = self.builder.create_block();
        self.builder.set_cold_block(exit);
        self.builder.ins().brif(failed, exit, &[], passed, &[]);
        self.builder.seal_block(exit);
        self.builder.seal_block(passed);
        self.builder.switch_to_block(exit);
        if self.callee.is_some() {
            self.deopt_callee(index, state, failure);
        } else {
            let live = self.site.operations[index].live;
            self.exit(state, operands, Target::Inside(index), live, Some(failure));
        }
        self.builder.switch_to_block(passed);
    }

    fn int32(
        &mut self,
        Operand(kind, value): Operand,
        index: usize,
        state: &State,
        operands: &OperandState,
    ) -> Value {
        if kind == Kind::Int {
            return value;
        }
        // Truncate first, then keep the low 32 bits. The boxed code converts
        // numbers that do not fit a signed 64-bit integer.
        let wide = self.builder.ins().fcvt_to_sint_sat(types::I64, value);
        let low = self.builder.ins().icmp_imm(IntCC::Equal, wide, i64::MIN);
        let high = self.builder.ins().icmp_imm(IntCC::Equal, wide, i64::MAX);
        let saturated = self.builder.ins().bor(low, high);
        self.check(saturated, index, state, operands, Failure::Other);
        self.builder.ins().ireduce(types::I32, wide)
    }

    /// The address of an existing element.
    fn proven(&self, index: usize) -> bool {
        index
            .checked_sub(self.proven_start)
            .is_some_and(|index| self.proven.get(index) == Some(&true))
    }

    fn refine_unsigned(&mut self, value: Value, max: i32) {
        let range = self.range_of(value).intersect(IntRange {
            min: 0,
            max: i64::from(max),
        });
        self.block_ranges.insert(value, range);
    }

    fn check_unsigned(
        &mut self,
        value: Value,
        max: i32,
        index: usize,
        state: &State,
        operands: &OperandState,
    ) {
        let range = self.range_of(value);
        if range.min < 0 || range.max > i64::from(max) {
            let outside =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThan, value, i64::from(max));
            self.check(outside, index, state, operands, Failure::Other);
            self.refine_unsigned(value, max);
        }
    }

    fn element(
        &mut self,
        index: usize,
        state: &State,
        operands: &OperandState,
        object: u8,
        key: u8,
    ) -> (Kind, Value) {
        let (array, element) = self.layout.element_of(state, object);
        let (data, len) = self.view(array);
        let Operand(kind, mut key) = self.operand(state, key);
        if kind == Kind::Double {
            let integer = self.builder.ins().fcvt_to_sint_sat(types::I32, key);
            let exact = self.builder.ins().fcvt_from_sint(types::F64, integer);
            // This comparison also fails for NaN. Negative zero is index 0.
            let inexact = self.builder.ins().fcmp(FloatCC::NotEqual, exact, key);
            self.check(inexact, index, state, operands, Failure::Other);
            key = integer;
        }
        if let Some(&address) = self.checked_addr.get(&(array, key)) {
            return (element, address);
        }
        // A negative index becomes larger than the length of any borrowed array.
        let offset = self.builder.ins().uextend(types::I64, key);
        if !self.proven(index) {
            let outside = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, offset, len);
            self.check(outside, index, state, operands, Failure::Other);
        }
        // `len <= i32::MAX`, so passing `offset < len` guarantees `0 <= key <= i32::MAX - 1`.
        let refined = self.range_of(key).intersect(IntRange {
            min: 0,
            max: i64::from(i32::MAX) - 1,
        });
        self.block_ranges.insert(key, refined);
        let size = element.lane().expect("numeric element").1.bytes();
        let offset = self
            .builder
            .ins()
            .ishl_imm(offset, i64::from(size.trailing_zeros()));
        let address = self.builder.ins().iadd(data, offset);
        self.checked_addr.insert((array, key), address);
        (element, address)
    }

    fn truth(&mut self, Operand(kind, value): Operand) -> Value {
        match kind {
            Kind::Int => self.builder.ins().icmp_imm(IntCC::NotEqual, value, 0),
            Kind::Double => {
                // NaN is not greater than zero either.
                let magnitude = self.builder.ins().fabs(value);
                let zero = self.builder.ins().f64const(0.0);
                self.builder
                    .ins()
                    .fcmp(FloatCC::GreaterThan, magnitude, zero)
            }
            Kind::Bool | Kind::Undefined => value,
            Kind::Object(_) => unreachable!("analyzed truth value"),
        }
    }

    /// Compare two values. A branch on an inverted relation must also be
    /// taken when a number is `NaN`.
    fn compare(&mut self, lhs: Operand, rhs: Operand, condition: IntCC, inverted: bool) -> Value {
        if lhs.0 == rhs.0 && lhs.0 != Kind::Double {
            return self.builder.ins().icmp(condition, lhs.1, rhs.1);
        }
        let condition = match (condition, inverted) {
            (IntCC::Equal, _) => FloatCC::Equal,
            (IntCC::NotEqual, _) => FloatCC::NotEqual,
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
        let (lhs, rhs) = (self.double(lhs), self.double(rhs));
        self.builder.ins().fcmp(condition, lhs, rhs)
    }

    fn binary(
        &mut self,
        index: usize,
        state: &State,
        operands: &OperandState,
        operation: Binary,
        lhs: Operand,
        rhs: Operand,
        result: Kind,
        dst: Option<u8>,
    ) -> Value {
        match operation {
            Binary::Compare(condition) => return self.compare(lhs, rhs, condition, false),
            Binary::Add if result == Kind::Int => {
                if let Some(words) = self.words
                    && let Some(high) = self.join_word_product(lhs.1, rhs.1, words.mask)
                {
                    return high;
                }
                if self.proven(index) {
                    return self.builder.ins().iadd(lhs.1, rhs.1);
                }
                let a = self.range_of(lhs.1);
                let b = self.range_of(rhs.1);
                let min = i128::from(a.min) + i128::from(b.min);
                let max = i128::from(a.max) + i128::from(b.max);
                let value = if min >= i128::from(i32::MIN) && max <= i128::from(i32::MAX) {
                    self.builder.ins().iadd(lhs.1, rhs.1)
                } else {
                    let (value, overflow) = self.builder.ins().sadd_overflow(lhs.1, rhs.1);
                    self.check(overflow, index, state, operands, Failure::Overflow);
                    value
                };
                self.ssa_ranges.insert(value, IntRange::clamp_i32(min, max));
                return value;
            }
            Binary::Sub if result == Kind::Int => {
                if self.proven(index) {
                    return self.builder.ins().isub(lhs.1, rhs.1);
                }
                let a = self.range_of(lhs.1);
                let b = self.range_of(rhs.1);
                let min = i128::from(a.min) - i128::from(b.max);
                let max = i128::from(a.max) - i128::from(b.min);
                let value = if min >= i128::from(i32::MIN) && max <= i128::from(i32::MAX) {
                    self.builder.ins().isub(lhs.1, rhs.1)
                } else {
                    let (value, overflow) = self.builder.ins().ssub_overflow(lhs.1, rhs.1);
                    self.check(overflow, index, state, operands, Failure::Overflow);
                    value
                };
                self.ssa_ranges.insert(value, IntRange::clamp_i32(min, max));
                return value;
            }
            Binary::Mul if result == Kind::Int => {
                let a = self.range_of(lhs.1);
                let b = self.range_of(rhs.1);
                let (min, max, can_overflow, can_neg_zero) = Self::mul_bounds(a, b);
                let skip_neg_zero = !can_neg_zero
                    || dst.is_some_and(|d| self.mul_neg_zero_unobservable(index, d, state));
                let value = match (can_overflow, skip_neg_zero) {
                    (false, true) => self.builder.ins().imul(lhs.1, rhs.1),
                    (true, true) => {
                        let (value, overflow) = self.builder.ins().smul_overflow(lhs.1, rhs.1);
                        self.check(overflow, index, state, operands, Failure::Overflow);
                        value
                    }
                    (false, false) => {
                        let value = self.builder.ins().imul(lhs.1, rhs.1);
                        let zero = self.builder.ins().icmp_imm(IntCC::Equal, value, 0);
                        let sign = self.builder.ins().bor(lhs.1, rhs.1);
                        let negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, sign, 0);
                        let neg_zero = self.builder.ins().band(zero, negative);
                        self.check(neg_zero, index, state, operands, Failure::Overflow);
                        value
                    }
                    (true, false) => {
                        let (value, failed) =
                            checked_integer_arithmetic(self.builder, Binary::Mul, lhs.1, rhs.1);
                        self.check(failed, index, state, operands, Failure::Overflow);
                        value
                    }
                };
                self.ssa_ranges.insert(value, IntRange::clamp_i32(min, max));
                return value;
            }
            Binary::Add | Binary::Sub | Binary::Mul | Binary::Div => {
                let (lhs, rhs) = (self.double(lhs), self.double(rhs));
                return match operation {
                    Binary::Add => self.builder.ins().fadd(lhs, rhs),
                    Binary::Sub => self.builder.ins().fsub(lhs, rhs),
                    Binary::Mul => self.builder.ins().fmul(lhs, rhs),
                    _ => self.builder.ins().fdiv(lhs, rhs),
                };
            }
            _ => {}
        }
        let lhs = self.int32(lhs, index, state, operands);
        let rhs = self.int32(rhs, index, state, operands);
        let a = self.range_of(lhs);
        let b = self.range_of(rhs);
        match operation {
            Binary::And => {
                for (low, mask) in [(lhs, b), (rhs, a)] {
                    if let Some(&(expected_mask, product)) = self.packed_products.get(&low)
                        && mask.exact_value() == Some(i64::from(expected_mask))
                    {
                        let low = self
                            .builder
                            .ins()
                            .band_imm(product, i64::from(expected_mask));
                        let value = self.builder.ins().ireduce(types::I32, low);
                        self.refine_unsigned(value, expected_mask);
                        return value;
                    }
                }
                let value = self.builder.ins().band(lhs, rhs);
                let range = if let Some(c) = b.exact_value()
                    && c >= 0
                {
                    let upper = if a.min >= 0 { c.min(a.max) } else { c };
                    Some(IntRange { min: 0, max: upper })
                } else if let Some(c) = a.exact_value()
                    && c >= 0
                {
                    let upper = if b.min >= 0 { c.min(b.max) } else { c };
                    Some(IntRange { min: 0, max: upper })
                } else if a.min >= 0 && b.min >= 0 {
                    Some(IntRange {
                        min: 0,
                        max: a.max.min(b.max),
                    })
                } else if a.min >= 0 {
                    Some(IntRange { min: 0, max: a.max })
                } else if b.min >= 0 {
                    Some(IntRange { min: 0, max: b.max })
                } else {
                    None
                };
                if let Some(range) = range {
                    self.ssa_ranges.insert(value, range);
                }
                value
            }
            Binary::Or => self.builder.ins().bor(lhs, rhs),
            Binary::Xor => self.builder.ins().bxor(lhs, rhs),
            Binary::ShiftLeft => {
                let value = self.builder.ins().ishl(lhs, rhs);
                if let Some(c) = b.exact_value() {
                    let s = (c as u32) & 31;
                    if a.min >= (i64::from(i32::MIN) >> s) && a.max <= (i64::from(i32::MAX) >> s) {
                        self.ssa_ranges.insert(
                            value,
                            IntRange {
                                min: a.min << s,
                                max: a.max << s,
                            },
                        );
                    }
                }
                value
            }
            Binary::ShiftRight => {
                let value = self.builder.ins().sshr(lhs, rhs);
                if let Some(c) = b.exact_value() {
                    let s = (c as u32) & 31;
                    self.ssa_ranges.insert(
                        value,
                        IntRange {
                            min: a.min >> s,
                            max: a.max >> s,
                        },
                    );
                }
                value
            }
            Binary::UnsignedShiftRight => {
                let value = self.builder.ins().ushr(lhs, rhs);
                if result == Kind::Double {
                    return self.builder.ins().fcvt_from_uint(types::F64, value);
                }
                if let Some(c) = b.exact_value() {
                    let s = (c as u32) & 31;
                    if s > 0 {
                        self.ssa_ranges.insert(
                            value,
                            IntRange {
                                min: 0,
                                max: i64::from(u32::MAX >> s),
                            },
                        );
                        return value;
                    } else if a.min >= 0 {
                        self.ssa_ranges.insert(value, a);
                        return value;
                    }
                }
                let outside = self.builder.ins().icmp_imm(IntCC::SignedLessThan, value, 0);
                self.check(outside, index, state, operands, Failure::Overflow);
                value
            }
            _ => unreachable!("bitwise operation"),
        }
    }

    fn load_words(&mut self, index: usize, state: &State, operands: &OperandState, words: Words) {
        // All loads in this list have an entry bounds proof. Since the region
        // has no earlier stores, reading them here also works for aliased views.
        let mut values = Vec::<(WordLoad, Value)>::new();
        let mut combined = None;
        for position in 0..self.word_loads.len() {
            let load = self.word_loads[position];
            let value = if let Some(&(_, value)) = values
                .iter()
                .find(|(existing, _)| existing.array == load.array && existing.key == load.key)
            {
                value
            } else {
                let (data, _) = self.view(load.array);
                let key = self.affine_value(load.key);
                let bytes = self.builder.ins().ishl_imm(key, 2);
                let address = self.builder.ins().iadd(data, bytes);
                let value = self
                    .builder
                    .ins()
                    .load(types::I32, MemFlags::trusted(), address, 0);
                combined = Some(combined.map_or(value, |prev| self.builder.ins().bor(prev, value)));
                values.push((load, value));
                value
            };
            self.loaded_words
                .insert(self.proven_start + load.index, value);
        }
        let mut carries = Vec::new();
        for (register, held) in state.iter().enumerate() {
            if words.carries & bit(register) != 0
                && held.is_some_and(|held| held.kind == Kind::Int && !held.partial)
            {
                let value = self.get(register, Kind::Int).expect("integer carry");
                let high = self.builder.ins().ushr_imm(value, 2);
                combined = Some(combined.map_or(high, |prev| self.builder.ins().bor(prev, high)));
                carries.push(value);
            }
        }
        if let Some(combined) = combined {
            self.check_unsigned(combined, words.mask, index, state, operands);
            for (_, value) in values {
                self.refine_unsigned(value, words.mask);
            }
            for value in carries {
                self.refine_unsigned(value, words.carry_max());
            }
        }
    }

    fn emit_iteration(&mut self, index: usize, state: &State, operands: &OperandState) {
        if let Some(words) = self.words {
            self.load_words(index, state, operands, words);
        }
        if self.callee.is_none()
            && let Mode::Fast {
                outer_iters: Some(outer_iters),
                ..
            } = self.mode
        {
            let iters = self.builder.use_var(outer_iters);
            let iters = self.builder.ins().iadd_imm(iters, 1);
            self.builder.def_var(outer_iters, iters);
        }

        let remaining = self.builder.use_var(self.remaining);
        let next = self.builder.ins().iadd_imm(remaining, -1);
        self.builder.def_var(self.remaining, next);
        if self.preemption_guarded {
            return;
        }
        let exit_block = self.builder.create_block();
        let passed = self.builder.create_block();
        self.builder.set_cold_block(exit_block);
        self.builder.ins().brif(next, passed, &[], exit_block, &[]);
        self.builder.seal_block(exit_block);
        self.builder.seal_block(passed);

        self.builder.switch_to_block(exit_block);
        if self.callee.is_some() {
            self.deopt_callee(index, state, Failure::Preempt);
        } else {
            let live = self.site.operations[index].live;
            self.exit(
                state,
                operands,
                Target::Inside(index),
                live,
                Some(Failure::Preempt),
            );
        }

        self.builder.switch_to_block(passed);
    }

    fn emit_step(
        &mut self,
        index: usize,
        step: Step,
        state: &State,
        operands: &OperandState,
        written: Option<(u8, Kind)>,
    ) -> Option<Value> {
        let result = written.map_or(Kind::Undefined, |(_, kind)| kind);
        let value = match step {
            Step::Constant(_, kind, bits) => match kind {
                Kind::Int => {
                    let val = self.builder.ins().iconst(types::I32, bits as i64);
                    self.ssa_ranges.insert(val, IntRange::exact(bits as i32));
                    Some(val)
                }
                Kind::Double => Some(self.builder.ins().f64const(f64::from_bits(bits))),
                Kind::Bool => Some(self.builder.ins().iconst(types::I8, bits as i64)),
                Kind::Undefined | Kind::Object(_) => None,
            },
            Step::Move(_, src) => self.get(usize::from(src), result),
            Step::Update(_, src, delta) => {
                let src_op = self.operand(state, src);
                let delta_val = self.builder.ins().iconst(types::I32, i64::from(delta));
                self.ssa_ranges.insert(delta_val, IntRange::exact(delta));
                let delta_op = Operand(Kind::Int, delta_val);
                let val = self.binary(
                    index,
                    state,
                    operands,
                    Binary::Add,
                    src_op,
                    delta_op,
                    result,
                    None,
                );
                Some(val)
            }
            Step::Binary(dst, lhs_reg, rhs_reg, operation) => {
                let (lhs, rhs) = (self.operand(state, lhs_reg), self.operand(state, rhs_reg));
                if let (Binary::Add, Some(words)) = (operation, self.words) {
                    for (register, operand) in [(lhs_reg, lhs), (rhs_reg, rhs)] {
                        if operand.0 == Kind::Int && words.carries & bit(usize::from(register)) != 0
                        {
                            self.check_unsigned(
                                operand.1,
                                words.carry_max(),
                                index,
                                state,
                                operands,
                            );
                        }
                    }
                }
                let val = self.binary(
                    index,
                    state,
                    operands,
                    operation,
                    lhs,
                    rhs,
                    result,
                    Some(dst),
                );
                Some(val)
            }
            Step::Remainder(_, lhs, rhs) => {
                let (lhs, rhs) = (self.operand(state, lhs), self.operand(state, rhs));
                Some(self.modulo(index, state, operands, lhs, rhs, result))
            }
            Step::Negate(value) => {
                let value = self.operand(state, value);
                Some(if result == Kind::Int {
                    // Zero becomes -0, and the minimum does not fit.
                    let magnitude = self.builder.ins().band_imm(value.1, i64::from(i32::MAX));
                    let failed = self.builder.ins().icmp_imm(IntCC::Equal, magnitude, 0);
                    self.check(failed, index, state, operands, Failure::Overflow);
                    self.builder.ins().ineg(value.1)
                } else {
                    let value = self.double(value);
                    self.builder.ins().fneg(value)
                })
            }
            Step::Not(value) => {
                let value = self.operand(state, value);
                let truth = self.truth(value);
                Some(self.builder.ins().bxor_imm(truth, 1))
            }
            Step::Int32(_, src) => {
                let src = self.operand(state, src);
                Some(self.int32(src, index, state, operands))
            }
            Step::Compare(lhs, rhs, condition) => {
                let (lhs, rhs) = (self.operand(state, lhs), self.operand(state, rhs));
                return Some(self.compare(lhs, rhs, condition, true));
            }
            Step::Test(value, sense) => {
                let value = self.operand(state, value);
                let truth = self.truth(value);
                return Some(if sense {
                    truth
                } else {
                    self.builder.ins().bxor_imm(truth, 1)
                });
            }
            Step::Load(_, object, key, _) => {
                if let Some(&value) = self.loaded_words.get(&index) {
                    self.set(
                        usize::from(written.expect("load output").0),
                        Kind::Int,
                        Some(value),
                    );
                    return None;
                }
                let (array, _) = self.layout.element_of(state, object);
                let key_op = self.operand(state, key);
                if key_op.0 == Kind::Int
                    && let Some(&cached) = self.loaded_elems.get(&(array, key_op.1))
                {
                    Some(cached)
                } else {
                    let (kind, address) = self.element(index, state, operands, object, key);
                    let ty = kind.lane().expect("numeric element").1;
                    let val = self.builder.ins().load(ty, MemFlags::trusted(), address, 0);
                    if kind == Kind::Int
                        && let Some(words) = self.words
                    {
                        self.check_unsigned(val, words.mask, index, state, operands);
                    }
                    if key_op.0 == Kind::Int {
                        self.loaded_elems.insert((array, key_op.1), val);
                    }
                    Some(val)
                }
            }
            Step::Store(object, key, value) => {
                let (array, kind) = self.layout.element_of(state, object);
                if self.callee.is_none()
                    && !self.proven(index)
                    && (self.appendable_arrays & (1_u64 << array)) != 0
                    && self.view_vars[array].is_some()
                {
                    let Operand(key_kind, mut key_val) = self.operand(state, key);
                    if key_kind == Kind::Double {
                        let integer = self.builder.ins().fcvt_to_sint_sat(types::I32, key_val);
                        let exact = self.builder.ins().fcvt_from_sint(types::F64, integer);
                        let inexact = self.builder.ins().fcmp(FloatCC::NotEqual, exact, key_val);
                        self.check(inexact, index, state, operands, Failure::Other);
                        key_val = integer;
                    }
                    let raw_value = self.operand(state, value);
                    let store_val = if kind == Kind::Double {
                        self.double(raw_value)
                    } else {
                        self.exact_int(index, state, operands, raw_value)
                    };
                    if let Some(&address) = self.checked_addr.get(&(array, key_val)) {
                        self.builder
                            .ins()
                            .store(MemFlags::trusted(), store_val, address, 0);
                        self.loaded_elems.clear();
                        return None;
                    }
                    let (data, len) = self.view(array);
                    let offset = self.builder.ins().uextend(types::I64, key_val);
                    let outside =
                        self.builder
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThanOrEqual, offset, len);
                    let fast_store = self.builder.create_block();
                    let cold_append = self.builder.create_block();
                    let done = self.builder.create_block();
                    self.builder.set_cold_block(cold_append);
                    self.builder
                        .ins()
                        .brif(outside, cold_append, &[], fast_store, &[]);
                    self.builder.seal_block(fast_store);
                    self.builder.seal_block(cold_append);

                    self.builder.switch_to_block(fast_store);
                    let size = kind.lane().expect("numeric element").1.bytes();
                    let byte_off = self
                        .builder
                        .ins()
                        .ishl_imm(offset, i64::from(size.trailing_zeros()));
                    let address = self.builder.ins().iadd(data, byte_off);
                    self.builder
                        .ins()
                        .store(MemFlags::trusted(), store_val, address, 0);
                    self.builder.ins().jump(done, &[]);

                    self.builder.switch_to_block(cold_append);
                    let not_append = self.builder.ins().icmp(IntCC::NotEqual, offset, len);
                    self.check(not_append, index, state, operands, Failure::Other);
                    let (owners_slot, sig_append) = match self.mode {
                        Mode::Fast {
                            array_owners_slot: Some(slot),
                            ref sigs,
                            ..
                        } => (slot, sigs.append_dense),
                        _ => unreachable!("appendable store requires fast array owners slot"),
                    };
                    let owners_ptr = self.builder.ins().stack_addr(types::I64, owners_slot, 0);
                    let out_view_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        size_of::<View>() as u32,
                        3,
                    ));
                    let out_view_ptr = self.builder.ins().stack_addr(types::I64, out_view_slot, 0);
                    let arr_idx = self.builder.ins().iconst(types::I64, array as i64);
                    let arr_count = self
                        .builder
                        .ins()
                        .iconst(types::I64, self.layout.arrays.len() as i64);
                    let val_bits = if kind == Kind::Double {
                        self.builder
                            .ins()
                            .bitcast(types::I64, MemFlags::new(), store_val)
                    } else {
                        self.builder.ins().uextend(types::I64, store_val)
                    };
                    let is_double = self
                        .builder
                        .ins()
                        .iconst(types::I8, i64::from(kind == Kind::Double));
                    let helper = self
                        .builder
                        .ins()
                        .iconst(types::I64, append_fast_dense as *const () as usize as i64);
                    let call = self.builder.ins().call_indirect(
                        sig_append,
                        helper,
                        &[
                            owners_ptr,
                            arr_idx,
                            arr_count,
                            key_val,
                            val_bits,
                            is_double,
                            out_view_ptr,
                        ],
                    );
                    let mask = self.builder.inst_results(call)[0];
                    let failed = self.builder.ins().icmp_imm(IntCC::Equal, mask, 0);
                    self.check(failed, index, state, operands, Failure::Other);
                    let new_data = self.builder.ins().stack_load(
                        types::I64,
                        out_view_slot,
                        offset_of!(View, data) as i32,
                    );
                    let new_len = self.builder.ins().stack_load(
                        types::I64,
                        out_view_slot,
                        offset_of!(View, len) as i32,
                    );
                    for k in 0..self.layout.arrays.len() {
                        let (k_data_var, k_len_var) =
                            self.view_vars[k].expect("mutable view for appendable loop");
                        if k == array {
                            self.builder.def_var(k_data_var, new_data);
                            self.builder.def_var(k_len_var, new_len);
                        } else {
                            let old_data = self.builder.use_var(k_data_var);
                            let old_len = self.builder.use_var(k_len_var);
                            let bit_k = self.builder.ins().band_imm(mask, 1_i64 << k);
                            let aliased = self.builder.ins().icmp_imm(IntCC::NotEqual, bit_k, 0);
                            let updated_data =
                                self.builder.ins().select(aliased, new_data, old_data);
                            let updated_len = self.builder.ins().select(aliased, new_len, old_len);
                            self.builder.def_var(k_data_var, updated_data);
                            self.builder.def_var(k_len_var, updated_len);
                        }
                    }
                    self.builder.ins().jump(done, &[]);

                    self.builder.seal_block(done);
                    self.builder.switch_to_block(done);
                    let refined = self.range_of(key_val).intersect(IntRange {
                        min: 0,
                        max: i64::from(i32::MAX) - 1,
                    });
                    self.block_ranges.insert(key_val, refined);
                    self.checked_addr.clear();
                    self.loaded_elems.clear();
                    return None;
                }
                let (kind, address) = self.element(index, state, operands, object, key);
                let value = self.operand(state, value);
                let value = if kind == Kind::Double {
                    self.double(value)
                } else {
                    self.exact_int(index, state, operands, value)
                };
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), value, address, 0);
                // Any store may alias another view, so drop cached element values.
                self.loaded_elems.clear();
                return None;
            }
            Step::Named(_, object, ic, length) => {
                let Kind::Object(object) = state[usize::from(object)].expect("object").kind else {
                    unreachable!("analyzed object");
                };
                let code = self.callee.as_ref().map_or(0, |c| c.call.code_index);
                self.inputs[self.layout.find(Source::Named {
                    object,
                    code,
                    ic,
                    length,
                })]
            }
            Step::Hoisted(_, source) => {
                if let Some(callee) = self.callee.as_ref() {
                    match source {
                        Source::This => callee.receiver_val,
                        Source::Global { binding, ic, .. } => {
                            let code = callee.call.code_index;
                            self.inputs[self.layout.find(Source::Global { code, binding, ic })]
                        }
                        _ => unreachable!("unsupported callee hoisted source"),
                    }
                } else {
                    self.inputs[self.layout.find(source)]
                }
            }
            Step::Iteration => {
                self.emit_iteration(index, state, operands);
                return None;
            }
            Step::Jump => return None,
            Step::Push(_) | Step::Pop(_) | Step::Call(_) => {
                unreachable!("stack/call step handled before emit_step");
            }
        };
        let (register, kind) = written.expect("written register");
        self.set(usize::from(register), kind, value);
        None
    }

    fn converts_callee(call: &InlinedCall, state: &State, acc: Kind, target: usize) -> bool {
        let next = call.states[target].as_ref().expect("reached callee block");
        let reg_diff = state.iter().zip(next).any(|(held, next)| {
            matches!((held, next), (Some(held), Some(next)) if held.kind != next.kind)
        });
        if reg_diff {
            return true;
        }
        let next_acc = call.acc_states[target].expect("reached callee acc");
        acc != next_acc
    }

    fn flow_callee(&mut self, blocks: &[Option<Block>], state: &State, acc: Kind, target: usize) {
        let (next, next_acc) = {
            let call = self.callee.as_ref().expect("active callee").call;
            (
                *call.states[target].as_ref().expect("reached callee block"),
                call.acc_states[target].expect("reached callee acc"),
            )
        };
        for (register, (held, next)) in state.iter().zip(&next).enumerate() {
            let (Some(held), Some(next)) = (held, next) else {
                continue;
            };
            if held.kind == Kind::Int && next.kind == Kind::Double {
                let value = self.get(register, Kind::Int).expect("callee int register");
                let value = self.builder.ins().fcvt_from_sint(types::F64, value);
                self.set(register, Kind::Double, Some(value));
            }
        }
        if acc == Kind::Int && next_acc == Kind::Double {
            let value = self.get_callee_acc(Kind::Int).expect("callee int acc");
            let value = self.builder.ins().fcvt_from_sint(types::F64, value);
            self.set_callee_acc(Kind::Double, Some(value));
        }
        let block = blocks[target].expect("callee branch target block");
        self.builder.ins().jump(block, &[]);
    }

    fn emit_inlined_call(
        &mut self,
        outer_index: usize,
        outer_state: &State,
        outer_operands: &mut OperandState,
    ) {
        let call = &self.layout.inlined_calls[&outer_index];
        let base = outer_operands.len() - (usize::from(call.argc) + 2);
        let before_operands = outer_operands.clone();
        let receiver_val = self.get_operand_slot(base, call.receiver);
        let mut arg_vals = ArrayVec::<Option<Value>, MAX_CALL_ARGS>::new();
        for (index, &arg_kind) in call.args.iter().enumerate() {
            arg_vals.push(self.get_operand_slot(base + 2 + index, arg_kind));
        }

        let callee_blocks = create_callee_blocks(self.builder, &call.plan);
        let (first_loop_header, loop_written_mask, neg_zero_obs) =
            Self::compute_callee_reg_analysis(&call.plan);
        let return_block = self.builder.create_block();
        if let Some((_, ty)) = call.return_kind.lane() {
            self.builder.append_block_param(return_block, ty);
        }
        let callee_start_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            size_of::<u64>() as u32,
            3,
        ));
        let start_remaining = self.builder.use_var(self.remaining);
        self.builder
            .ins()
            .stack_store(start_remaining, callee_start_slot, 0);

        let entry_block = callee_blocks[0].expect("callee entry block");
        self.builder.ins().jump(entry_block, &[]);
        if first_loop_header > 0 {
            self.builder.seal_block(entry_block);
        }

        self.callee = Some(CalleeEmitState {
            outer_index,
            outer_state: *outer_state,
            outer_operands: before_operands,
            call,
            callee_blocks: callee_blocks.clone(),
            callee_regs: [[None; 3]; MAX_REGISTERS],
            callee_acc: [None; 3],
            callee_start_slot,
            receiver_val,
            arg_vals,
            current_acc: Kind::Undefined,
            current_ci: 0,
            first_loop_header,
            loop_written_mask,
            pre_loop_ranges: [None; MAX_REGISTERS],
            neg_zero_obs,
        });

        let mut callee_blocks = callee_blocks;
        if let Some((bounds, last)) = Bounds::for_callee(call, first_loop_header, self.layout) {
            let header = first_loop_header;
            self.callee_body(call, &callee_blocks, 0..header, return_block);
            let preheader = callee_blocks[header].expect("callee loop header");
            self.builder.switch_to_block(preheader);
            self.builder.seal_block(preheader);
            self.clear_block_cache();

            let checked = self.builder.create_block();
            self.guard_loop_bounds(&bounds, checked, false);
            self.guard_word_factors(
                bounds.words,
                &call.states[header].expect("loop header"),
                checked,
            );
            let mut guarded = callee_blocks.clone();
            for block in guarded[header..=last].iter_mut().flatten() {
                *block = self.builder.create_block();
            }
            self.builder
                .ins()
                .jump(guarded[header].expect("guarded header"), &[]);
            self.proven = bounds.proven;
            self.proven_start = header;
            self.preemption_guarded = true;
            self.callee
                .as_mut()
                .expect("active callee")
                .callee_blocks
                .clone_from(&guarded);
            if self.words.is_some() {
                callee_blocks[header] = Some(checked);
                self.checked_words = Some(callee_blocks.clone());
                self.word_loads = bounds.word_loads;
            }
            self.callee_body(call, &guarded, header..last + 1, return_block);
            self.words = None;
            self.loaded_words.clear();
            if let Some(blocks) = self.checked_words.take() {
                callee_blocks = blocks;
            }
            self.proven.clear();
            self.proven_start = 0;
            self.preemption_guarded = false;
            callee_blocks[header] = Some(checked);
            self.callee
                .as_mut()
                .expect("active callee")
                .callee_blocks
                .clone_from(&callee_blocks);
            self.callee_body(
                call,
                &callee_blocks,
                header..call.plan.operations.len(),
                return_block,
            );
        } else {
            self.callee_body(
                call,
                &callee_blocks,
                0..call.plan.operations.len(),
                return_block,
            );
        }

        self.callee = None;
        self.builder.switch_to_block(return_block);
        self.clear_block_cache();
        let ret_val = call
            .return_kind
            .lane()
            .map(|_| self.builder.block_params(return_block)[0]);
        outer_operands.truncate(base);
        outer_operands.push(call.return_kind);
        self.set_operand_slot(base, call.return_kind, ret_val);
    }

    fn callee_body(
        &mut self,
        call: &InlinedCall,
        callee_blocks: &[Option<Block>],
        operations: std::ops::Range<usize>,
        return_block: Block,
    ) {
        let empty_ops = OperandState::new();
        for ci in operations {
            let Some(mut cstate) = call.states[ci] else {
                continue;
            };
            let mut cacc = call.acc_states[ci].expect("reached callee acc");
            if let Some(block) = callee_blocks[ci] {
                self.builder.switch_to_block(block);
                self.clear_block_cache();
            }
            {
                let callee = self.callee.as_mut().expect("active callee");
                callee.current_acc = cacc;
                callee.current_ci = ci;
            }

            let cop = &call.plan.operations[ci];
            let before = cstate;
            let written = self
                .layout
                .advance_callee(call, cop, &mut cstate, &mut cacc);

            let condition = match cop.step {
                CalleeStep::GetArgument(dst, arg_index) => {
                    let kind = written.expect("argument write").1;
                    let val = self
                        .callee
                        .as_ref()
                        .expect("active callee")
                        .arg_vals
                        .get(usize::from(arg_index))
                        .copied()
                        .flatten();
                    self.set(usize::from(dst), kind, val);
                    None
                }
                CalleeStep::SetAccumulator(src) => {
                    let src_kind = before[usize::from(src)].expect("analyzed src").kind;
                    let val = self.get(usize::from(src), src_kind);
                    self.set_callee_acc(cacc, val);
                    None
                }
                CalleeStep::FromAccumulator(dst) => {
                    let kind = written.expect("acc read").1;
                    let val = self.get_callee_acc(kind);
                    self.set(usize::from(dst), kind, val);
                    None
                }
                CalleeStep::CheckReturn => None,
                CalleeStep::Return => {
                    let ret_kind = call.return_kind;
                    if ret_kind.lane().is_some() {
                        let val = if cacc == Kind::Int && ret_kind == Kind::Double {
                            let int = self.get_callee_acc(Kind::Int).expect("int return");
                            self.builder.ins().fcvt_from_sint(types::F64, int)
                        } else {
                            self.get_callee_acc(ret_kind).expect("return value")
                        };
                        self.builder.ins().jump(return_block, &[val.into()]);
                    } else {
                        self.builder.ins().jump(return_block, &[]);
                    }
                    continue;
                }
                CalleeStep::Loop(step) => self.emit_step(ci, step, &before, &empty_ops, written),
            };

            let Some(condition) = condition else {
                let next = cop.next.expect("callee fallthrough");
                let joined = next != ci + 1 || callee_blocks[next].is_some();
                if joined {
                    self.flow_callee(callee_blocks, &cstate, cacc, next);
                }
                continue;
            };
            let branch = cop.branch.expect("callee branch target");
            let next = cop.next.expect("callee fallthrough target");
            let mut edges = ArrayVec::<_, 2>::new();
            let [taken, fallthrough] = [branch, next].map(|target| {
                if !Self::converts_callee(call, &cstate, cacc, target) {
                    return callee_blocks[target].expect("callee branch block");
                }
                let edge = self.builder.create_block();
                edges.push((edge, target));
                edge
            });
            self.builder
                .ins()
                .brif(condition, taken, &[], fallthrough, &[]);
            for (edge, target) in edges {
                self.builder.switch_to_block(edge);
                self.flow_callee(callee_blocks, &cstate, cacc, target);
            }
        }
    }

    /// Run one outer bytecode and return its branch condition. Register writes
    /// come last, after every check.
    fn operation(
        &mut self,
        index: usize,
        op: &LoopOperation,
        state: &mut State,
        operands: &mut OperandState,
    ) -> Option<Value> {
        match op.step {
            Step::Push(src) => {
                let kind = state[usize::from(src)].expect("analyzed push").kind;
                let value = self.get_outer(usize::from(src), kind);
                let slot = operands.len();
                operands.push(kind);
                self.set_operand_slot(slot, kind, value);
                return None;
            }
            Step::Pop(dst) => {
                let kind = operands.pop().expect("analyzed pop");
                let slot = operands.len();
                if let Some(register) = dst {
                    let value = self.get_operand_slot(slot, kind);
                    write_state(state, register, kind);
                    self.set_outer(usize::from(register), kind, value);
                }
                return None;
            }
            Step::Call(_) => {
                self.emit_inlined_call(index, state, operands);
                return None;
            }
            _ => {}
        }
        let before = *state;
        let written = self.layout.advance(op, state);
        self.emit_step(index, op.step, &before, operands, written)
    }

    fn modulo(
        &mut self,
        index: usize,
        state: &State,
        operands: &OperandState,
        lhs: Operand,
        rhs: Operand,
        result: Kind,
    ) -> Value {
        if result == Kind::Int {
            // A negative dividend can give -0, and a zero divisor gives NaN.
            let negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, lhs.1, 0);
            let invalid = self
                .builder
                .ins()
                .icmp_imm(IntCC::SignedLessThanOrEqual, rhs.1, 0);
            let failed = self.builder.ins().bor(negative, invalid);
            self.check(failed, index, state, operands, Failure::Overflow);
            return self.builder.ins().srem(lhs.1, rhs.1);
        }
        let (lhs, rhs) = (self.double(lhs), self.double(rhs));
        let helper = self
            .builder
            .ins()
            .iconst(types::I64, remainder as *const () as usize as i64);
        let call = self
            .builder
            .ins()
            .call_indirect(self.remainder, helper, &[lhs, rhs]);
        self.builder.inst_results(call)[0]
    }

    /// A value that integer storage can hold. Negative zero is not one.
    fn exact_int(
        &mut self,
        index: usize,
        state: &State,
        operands: &OperandState,
        Operand(kind, value): Operand,
    ) -> Value {
        if kind == Kind::Int {
            return value;
        }
        let integer = self.builder.ins().fcvt_to_sint_sat(types::I32, value);
        let exact = self.builder.ins().fcvt_from_sint(types::F64, integer);
        let exact = self
            .builder
            .ins()
            .bitcast(types::I64, MemFlags::new(), exact);
        let bits = self
            .builder
            .ins()
            .bitcast(types::I64, MemFlags::new(), value);
        let inexact = self.builder.ins().icmp(IntCC::NotEqual, exact, bits);
        self.check(inexact, index, state, operands, Failure::Other);
        integer
    }

    /// Load the inputs, then enter the loop at its header.
    fn prologue(&mut self) {
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(self.dirty, zero);
        let limit = self.load(types::I64, offset_of!(Activation, limit));
        self.builder.def_var(self.remaining, limit);
        for index in 0..self.layout.arrays.len() {
            let view = offset_of!(Activation, views) + index * size_of::<View>();
            let data = self.load(types::I64, view + offset_of!(View, data));
            let len = self.load(types::I64, view + offset_of!(View, len));
            self.views.push((data, len));
            self.view_vars.push(None);
        }
        let mut state: State = [None; MAX_REGISTERS];
        for (index, input) in self.layout.inputs.iter().enumerate() {
            let offset = offset_of!(Activation, inputs) + index * size_of::<u64>();
            let value = input.kind.lane().map(|(_, ty)| {
                if ty == types::F64 {
                    self.load(ty, offset)
                } else {
                    let bits = self.load(types::I64, offset);
                    self.builder.ins().ireduce(ty, bits)
                }
            });
            self.inputs.push(value);
            if let Source::Register(register) = input.source {
                let register = usize::from(register);
                self.set_outer(register, input.kind, value);
                state[register] = Some(Held {
                    kind: input.kind,
                    partial: false,
                    clean: true,
                });
            }
        }
        self.enter_loop(&state);
    }

    fn guard_fast(&mut self, failed: Value, miss: Block) {
        let passed = self.builder.create_block();
        self.builder.ins().brif(failed, miss, &[], passed, &[]);
        self.builder.seal_block(passed);
        self.builder.switch_to_block(passed);
    }

    fn emit_global_fallback(
        &mut self,
        code_ptr: usize,
        binding: u32,
        ic: u32,
        is_callee: bool,
        miss: Block,
    ) -> (Value, Value) {
        let Mode::Fast {
            opt_activation,
            callee_owner,
            function,
            ref sigs,
            ..
        } = self.mode
        else {
            unreachable!();
        };
        let sig_global_fallback = sigs.global_fallback;
        let bits_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            size_of::<u64>() as u32,
            3,
        ));
        let owner_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            size_of::<usize>() as u32,
            3,
        ));
        let bits_ptr = self.builder.ins().stack_addr(types::I64, bits_slot, 0);
        let owner_ptr = self.builder.ins().stack_addr(types::I64, owner_slot, 0);
        let func_ptr = self
            .builder
            .ins()
            .iconst(types::I64, ptr::from_ref(function) as usize as i64);
        let code_val = self.builder.ins().iconst(types::I64, code_ptr as i64);
        let binding_val = self.builder.ins().iconst(types::I32, i64::from(binding));
        let ic_val = self.builder.ins().iconst(types::I32, i64::from(ic));
        let is_callee_val = self.builder.ins().iconst(types::I8, i64::from(is_callee));
        let helper = self.builder.ins().iconst(
            types::I64,
            read_fast_global_fallback as *const () as usize as i64,
        );
        let call = self.builder.ins().call_indirect(
            sig_global_fallback,
            helper,
            &[
                opt_activation,
                func_ptr,
                callee_owner,
                code_val,
                binding_val,
                ic_val,
                is_callee_val,
                bits_ptr,
                owner_ptr,
            ],
        );
        let ok = self.builder.inst_results(call)[0];
        let failed = self.builder.ins().icmp_imm(IntCC::Equal, ok, 0);
        self.guard_fast(failed, miss);
        let bits = self
            .builder
            .ins()
            .load(types::I64, MemFlags::trusted(), bits_ptr, 0);
        let owner = self
            .builder
            .ins()
            .load(types::I64, MemFlags::trusted(), owner_ptr, 0);
        (bits, owner)
    }

    fn prologue_fast(&mut self, limit_init: Value, miss: Block) {
        let Mode::Fast {
            opt_activation,
            registers,
            receiver_bits,
            receiver_owner,
            callee_owner,
            exit_ctx_slot,
            outer_iters,
            function,
            ref sigs,
            ..
        } = self.mode
        else {
            unreachable!("fast prologue in standard mode");
        };
        let sig_view1 = sigs.view1;
        let sig_view2 = sigs.view2;
        let sig_view_n = sigs.view_n;
        let sig_array_len = sigs.array_len;
        let sig_binding = sigs.binding;
        let sig_poison_flag = sigs.poison_flag;

        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(self.dirty, zero);
        self.builder.def_var(self.remaining, limit_init);
        self.builder
            .ins()
            .stack_store(limit_init, exit_ctx_slot, EXIT_CTX_LIMIT);
        if let Some(outer_iters) = outer_iters {
            self.builder.def_var(outer_iters, zero);
        }

        let has_unrooted_object = self.layout.inputs.iter().any(|input| {
            matches!(input.source, Source::Named { .. } | Source::Global { .. })
                && matches!(input.kind, Kind::Object(_))
        });
        if has_unrooted_object {
            let roots_len = self.builder.ins().load(
                types::I64,
                MemFlags::trusted(),
                opt_activation,
                (offset_of!(OptActivation, roots) + offset_of!(RootSlots, len)) as i32,
            );
            let full = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThan,
                roots_len,
                (MAX_ROOTS - MAX_REGISTERS) as i64,
            );
            self.guard_fast(full, miss);
        }

        // Guard outer / callee binding environment poison flags once per entry.
        let needs_outer_global_guard = self
            .layout
            .inputs
            .iter()
            .any(|input| matches!(input.source, Source::Global { code: 0, .. }));
        if needs_outer_global_guard {
            let func_ptr = self
                .builder
                .ins()
                .iconst(types::I64, ptr::from_ref(function) as usize as i64);
            let helper = self.builder.ins().iconst(
                types::I64,
                binding_env_poison_flag as *const () as usize as i64,
            );
            let call = self.builder.ins().call_indirect(
                sig_poison_flag,
                helper,
                &[func_ptr, callee_owner],
            );
            let flag_ptr = self.builder.inst_results(call)[0];
            let poisoned = self
                .builder
                .ins()
                .load(types::I8, MemFlags::trusted(), flag_ptr, 0);
            self.guard_fast(poisoned, miss);
        }
        let needs_callee_global_guard = self
            .layout
            .inputs
            .iter()
            .any(|input| matches!(input.source, Source::Global { code, .. } if code > 0));
        if needs_callee_global_guard {
            let flag_ptr = self.builder.ins().iconst(
                types::I64,
                function.realm.environment().jit_poison_flag() as usize as i64,
            );
            let poisoned = self
                .builder
                .ins()
                .load(types::I8, MemFlags::trusted(), flag_ptr, 0);
            self.guard_fast(poisoned, miss);
        }

        if let Mode::Fast { ref mut deps, .. } = self.mode {
            for code in &self.layout.callee_codes {
                deps.callee_codes.push(Gc::clone(code));
            }
        }

        let mut state: State = [None; MAX_REGISTERS];
        let mut pairs: Vec<(Value, Value, bool)> = Vec::with_capacity(self.layout.inputs.len());
        for input in &self.layout.inputs {
            let (bits, owner_or_slot, needs_root) = match input.source {
                Source::Register(register) => {
                    let base = (usize::from(register) * size_of::<NativeValue>()) as i32;
                    let bits = self.builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        registers,
                        base + offset_of!(NativeValue, bits) as i32,
                    );
                    let owner = if matches!(input.kind, Kind::Object(_)) {
                        self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            registers,
                            base + offset_of!(NativeValue, owner) as i32,
                        )
                    } else {
                        zero
                    };
                    (bits, owner, false)
                }
                Source::This => {
                    if !function.code().strict() {
                        let tag = self
                            .builder
                            .ins()
                            .band_imm(receiver_bits, JsValue::JIT_KIND_MASK as i64);
                        let not_obj = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            tag,
                            JsValue::JIT_FIRST_POINTER_TAG as i64,
                        );
                        let null_owner =
                            self.builder.ins().icmp_imm(IntCC::Equal, receiver_owner, 0);
                        let invalid = self.builder.ins().bor(not_obj, null_owner);
                        self.guard_fast(invalid, miss);
                    }
                    (receiver_bits, receiver_owner, false)
                }
                Source::Named {
                    object: obj_input,
                    length: true,
                    ..
                } => {
                    let obj_owner = pairs[usize::from(obj_input)].1;
                    let len_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        size_of::<u64>() as u32,
                        3,
                    ));
                    let len_ptr = self.builder.ins().stack_addr(types::I64, len_slot, 0);
                    let helper = self.builder.ins().iconst(
                        types::I64,
                        read_fast_array_length as *const () as usize as i64,
                    );
                    let call = self.builder.ins().call_indirect(
                        sig_array_len,
                        helper,
                        &[obj_owner, len_ptr],
                    );
                    let ok = self.builder.inst_results(call)[0];
                    let failed = self.builder.ins().icmp_imm(IntCC::Equal, ok, 0);
                    self.guard_fast(failed, miss);
                    let bits = self
                        .builder
                        .ins()
                        .load(types::I64, MemFlags::trusted(), len_ptr, 0);
                    (bits, zero, false)
                }
                Source::Named {
                    object: obj_input,
                    code,
                    ic,
                    length: false,
                } => {
                    let obj_bits = pairs[usize::from(obj_input)].0;
                    let block = if code == 0 {
                        function.code()
                    } else {
                        &self.layout.callee_codes[usize::from(code - 1)]
                    };
                    let ic_ref = &block.ic[ic as usize];
                    let inherited = ic_ref.native_inherited_slots();
                    let own = ic_ref.native_own_snapshots();
                    let cache = ic_ref.native_own_slot();
                    let slots = self.builder.create_block();
                    self.builder.append_block_param(slots, types::I64);
                    let prepared = ReadReceiver::emit(self.builder, miss, obj_bits);
                    for entry in &inherited {
                        let hit = self.builder.create_block();
                        let other = self.builder.create_block();
                        let matches = self.builder.ins().icmp_imm(
                            IntCC::Equal,
                            prepared.shape,
                            entry.receiver_shape() as i64,
                        );
                        self.builder.ins().brif(matches, hit, &[], other, &[]);
                        self.builder.switch_to_block(hit);
                        let slot = inherited_slot(self.builder, miss, entry);
                        self.builder.ins().jump(slots, &[slot.into()]);
                        self.builder.switch_to_block(other);
                    }
                    for entry in &own {
                        let hit = self.builder.create_block();
                        let other = self.builder.create_block();
                        let matches = self.builder.ins().icmp_imm(
                            IntCC::Equal,
                            prepared.shape,
                            entry.shape() as i64,
                        );
                        self.builder.ins().brif(matches, hit, &[], other, &[]);
                        self.builder.switch_to_block(hit);
                        let slot = prepared.indexed_slot(self.builder, miss, entry.index);
                        self.builder.ins().jump(slots, &[slot.into()]);
                        self.builder.switch_to_block(other);
                    }
                    let slot = prepared.slot(self.builder, miss, &cache);
                    self.builder.ins().jump(slots, &[slot.into()]);
                    if let Mode::Fast { ref mut deps, .. } = self.mode {
                        deps.caches.push(cache);
                        deps.own_snapshots.extend(own);
                        deps.inherited_slots.extend(inherited);
                    }
                    self.builder.switch_to_block(slots);
                    let slot = self.builder.block_params(slots)[0];
                    let bits = self
                        .builder
                        .ins()
                        .load(types::I64, MemFlags::trusted(), slot, 0);
                    (bits, slot, true)
                }
                Source::Global { code, binding, ic } => {
                    let block = if code == 0 {
                        function.code()
                    } else {
                        &self.layout.callee_codes[usize::from(code - 1)]
                    };
                    let block_ptr = ptr::from_ref(block) as usize;
                    if let Some(access) = function.global_slot_in(block, ic as usize) {
                        let fallback = self.builder.create_block();
                        self.builder.set_cold_block(fallback);
                        let joined = self.builder.create_block();
                        self.builder.append_block_param(joined, types::I64);
                        self.builder.append_block_param(joined, types::I64);
                        let slot =
                            fixed_named_slot(self.builder, fallback, access.object, &access.field);
                        if let Mode::Fast { ref mut deps, .. } = self.mode {
                            deps.global_slots.push(access.field);
                        }
                        let bits =
                            self.builder
                                .ins()
                                .load(types::I64, MemFlags::trusted(), slot, 0);
                        self.builder.ins().jump(joined, &[bits.into(), slot.into()]);
                        self.builder.switch_to_block(fallback);
                        let (fb_bits, fb_owner) =
                            self.emit_global_fallback(block_ptr, binding, ic, code > 0, miss);
                        self.builder
                            .ins()
                            .jump(joined, &[fb_bits.into(), fb_owner.into()]);
                        self.builder.switch_to_block(joined);
                        let params = self.builder.block_params(joined);
                        (params[0], params[1], true)
                    } else {
                        let (bits, owner) =
                            self.emit_global_fallback(block_ptr, binding, ic, code > 0, miss);
                        (bits, owner, false)
                    }
                }
                Source::Binding(binding) => {
                    let bits_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        size_of::<u64>() as u32,
                        3,
                    ));
                    let owner_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        size_of::<usize>() as u32,
                        3,
                    ));
                    let bits_ptr = self.builder.ins().stack_addr(types::I64, bits_slot, 0);
                    let owner_ptr = self.builder.ins().stack_addr(types::I64, owner_slot, 0);
                    let func_ptr = self
                        .builder
                        .ins()
                        .iconst(types::I64, ptr::from_ref(function) as usize as i64);
                    let binding_val = self.builder.ins().iconst(types::I32, i64::from(binding));
                    let helper = self
                        .builder
                        .ins()
                        .iconst(types::I64, read_fast_binding as *const () as usize as i64);
                    let call = self.builder.ins().call_indirect(
                        sig_binding,
                        helper,
                        &[
                            opt_activation,
                            func_ptr,
                            callee_owner,
                            binding_val,
                            bits_ptr,
                            owner_ptr,
                        ],
                    );
                    let ok = self.builder.inst_results(call)[0];
                    let failed = self.builder.ins().icmp_imm(IntCC::Equal, ok, 0);
                    self.guard_fast(failed, miss);
                    let bits =
                        self.builder
                            .ins()
                            .load(types::I64, MemFlags::trusted(), bits_ptr, 0);
                    let owner =
                        self.builder
                            .ins()
                            .load(types::I64, MemFlags::trusted(), owner_ptr, 0);
                    (bits, owner, false)
                }
            };

            let value = match input.kind {
                Kind::Int => {
                    let tag = self
                        .builder
                        .ins()
                        .band_imm(bits, JsValue::JIT_KIND_MASK as i64);
                    let invalid = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        tag,
                        JsValue::JIT_INT32_TAG as i64,
                    );
                    self.guard_fast(invalid, miss);
                    Some(self.builder.ins().ireduce(types::I32, bits))
                }
                Kind::Double => {
                    let tag = self
                        .builder
                        .ins()
                        .band_imm(bits, JsValue::JIT_KIND_MASK as i64);
                    let invalid = self.builder.ins().icmp_imm(
                        IntCC::UnsignedGreaterThan,
                        tag,
                        JsValue::JIT_INT32_TAG as i64,
                    );
                    self.guard_fast(invalid, miss);
                    let is_int = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        tag,
                        JsValue::JIT_INT32_TAG as i64,
                    );
                    let low = self.builder.ins().ireduce(types::I32, bits);
                    let converted = self.builder.ins().fcvt_from_sint(types::F64, low);
                    let float = self
                        .builder
                        .ins()
                        .bitcast(types::F64, MemFlags::new(), bits);
                    Some(self.builder.ins().select(is_int, converted, float))
                }
                Kind::Bool => {
                    let is_true = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        bits,
                        JsValue::from(true).jit_bits() as i64,
                    );
                    let is_false = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        bits,
                        JsValue::from(false).jit_bits() as i64,
                    );
                    let valid = self.builder.ins().bor(is_true, is_false);
                    let invalid = self.builder.ins().bxor_imm(valid, 1);
                    self.guard_fast(invalid, miss);
                    Some(is_true)
                }
                Kind::Undefined => {
                    let invalid = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        bits,
                        JsValue::undefined().jit_bits() as i64,
                    );
                    self.guard_fast(invalid, miss);
                    None
                }
                Kind::Object(_) => {
                    let tag = self
                        .builder
                        .ins()
                        .band_imm(bits, JsValue::JIT_KIND_MASK as i64);
                    let not_obj = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        tag,
                        JsValue::JIT_FIRST_POINTER_TAG as i64,
                    );
                    let invalid = if needs_root {
                        not_obj
                    } else {
                        let null_owner =
                            self.builder.ins().icmp_imm(IntCC::Equal, owner_or_slot, 0);
                        self.builder.ins().bor(not_obj, null_owner)
                    };
                    self.guard_fast(invalid, miss);
                    None
                }
            };

            pairs.push((bits, owner_or_slot, needs_root));
            self.inputs.push(value);
            if let Source::Register(register) = input.source {
                let register = usize::from(register);
                self.set_outer(register, input.kind, value);
                state[register] = Some(Held {
                    kind: input.kind,
                    partial: false,
                    clean: true,
                });
            }
        }

        // Guard inlined callee identities once per loop entry.
        for &(callee_input, ref callee_object) in &self.layout.callee_checks {
            let expected_bits = JsValue::from(callee_object.clone()).jit_bits();
            let actual_bits = pairs[usize::from(callee_input)].0;
            let mismatch =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, actual_bits, expected_bits as i64);
            self.guard_fast(mismatch, miss);
            if let Mode::Fast { ref mut deps, .. } = self.mode {
                deps.callees.push(callee_object.clone());
            }
        }

        // Spill object `(bits, owner)` pairs to a stack slot so zero object
        // metadata registers stay live across the loop body.
        let object_count = self
            .layout
            .inputs
            .iter()
            .filter(|input| matches!(input.kind, Kind::Object(_)))
            .count();
        let mut meta = vec![None; self.layout.inputs.len()];
        let pairs_slot = if object_count > 0 {
            let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                (object_count * 2 * size_of::<u64>()) as u32,
                3,
            ));
            let mut offset = 0_i32;
            for (index, (input, &(bits, owner_or_slot, needs_root))) in
                self.layout.inputs.iter().zip(&pairs).enumerate()
            {
                if matches!(input.kind, Kind::Object(_)) {
                    self.builder.ins().stack_store(bits, slot, offset);
                    self.builder
                        .ins()
                        .stack_store(owner_or_slot, slot, offset + 8);
                    meta[index] = Some((offset, needs_root));
                    offset += 16;
                }
            }
            Some(slot)
        } else {
            None
        };
        if let Mode::Fast {
            ref mut object_pairs_slot,
            ref mut input_pair_meta,
            ..
        } = self.mode
        {
            *object_pairs_slot = pairs_slot;
            *input_pair_meta = meta;
        }

        let array_count = self.layout.arrays.len();
        if array_count > 0 {
            let views_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                (array_count * size_of::<View>()) as u32,
                3,
            ));
            let views_ptr = self.builder.ins().stack_addr(types::I64, views_slot, 0);
            let mut saved_owners_slot = None;
            let ok = match array_count {
                1 => {
                    let array = self.layout.arrays[0];
                    let owner0 = pairs[usize::from(array.input)].1;
                    let kind0 = self
                        .builder
                        .ins()
                        .iconst(types::I8, i64::from(array.element == Kind::Double));
                    let helper = self
                        .builder
                        .ins()
                        .iconst(types::I64, extract_fast_view_1 as *const () as usize as i64);
                    let call = self.builder.ins().call_indirect(
                        sig_view1,
                        helper,
                        &[owner0, kind0, views_ptr],
                    );
                    self.builder.inst_results(call)[0]
                }
                2 => {
                    let a0 = self.layout.arrays[0];
                    let a1 = self.layout.arrays[1];
                    let owner0 = pairs[usize::from(a0.input)].1;
                    let owner1 = pairs[usize::from(a1.input)].1;
                    let kind0 = self
                        .builder
                        .ins()
                        .iconst(types::I8, i64::from(a0.element == Kind::Double));
                    let kind1 = self
                        .builder
                        .ins()
                        .iconst(types::I8, i64::from(a1.element == Kind::Double));
                    let helper = self
                        .builder
                        .ins()
                        .iconst(types::I64, extract_fast_view_2 as *const () as usize as i64);
                    let call = self.builder.ins().call_indirect(
                        sig_view2,
                        helper,
                        &[owner0, kind0, owner1, kind1, views_ptr],
                    );
                    self.builder.inst_results(call)[0]
                }
                _ => {
                    let owners_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        (array_count * size_of::<usize>()) as u32,
                        3,
                    ));
                    let owners_ptr = self.builder.ins().stack_addr(types::I64, owners_slot, 0);
                    let mut kinds_mask = 0_u64;
                    for (index, array) in self.layout.arrays.iter().enumerate() {
                        let owner = pairs[usize::from(array.input)].1;
                        self.builder.ins().store(
                            MemFlags::trusted(),
                            owner,
                            owners_ptr,
                            (index * size_of::<usize>()) as i32,
                        );
                        if array.element == Kind::Double {
                            kinds_mask |= 1_u64 << index;
                        }
                    }
                    saved_owners_slot = Some(owners_slot);
                    let kinds_mask = self.builder.ins().iconst(types::I64, kinds_mask as i64);
                    let count = self.builder.ins().iconst(types::I64, array_count as i64);
                    let helper = self
                        .builder
                        .ins()
                        .iconst(types::I64, extract_fast_view_n as *const () as usize as i64);
                    let call = self.builder.ins().call_indirect(
                        sig_view_n,
                        helper,
                        &[owners_ptr, kinds_mask, count, views_ptr],
                    );
                    self.builder.inst_results(call)[0]
                }
            };
            let failed = self.builder.ins().icmp_imm(IntCC::Equal, ok, 0);
            self.guard_fast(failed, miss);
            if self.appendable_arrays != 0 {
                let owners_slot = match saved_owners_slot {
                    Some(slot) => slot,
                    None => {
                        let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                            StackSlotKind::ExplicitSlot,
                            (array_count * size_of::<usize>()) as u32,
                            3,
                        ));
                        let owners_ptr = self.builder.ins().stack_addr(types::I64, slot, 0);
                        for (index, array) in self.layout.arrays.iter().enumerate() {
                            let owner = pairs[usize::from(array.input)].1;
                            self.builder.ins().store(
                                MemFlags::trusted(),
                                owner,
                                owners_ptr,
                                (index * size_of::<usize>()) as i32,
                            );
                        }
                        slot
                    }
                };
                if let Mode::Fast {
                    ref mut array_owners_slot,
                    ..
                } = self.mode
                {
                    *array_owners_slot = Some(owners_slot);
                }
            }
            for index in 0..array_count {
                let offset = (index * size_of::<View>()) as i32;
                let data = self.builder.ins().load(
                    types::I64,
                    MemFlags::trusted(),
                    views_ptr,
                    offset + offset_of!(View, data) as i32,
                );
                let len = self.builder.ins().load(
                    types::I64,
                    MemFlags::trusted(),
                    views_ptr,
                    offset + offset_of!(View, len) as i32,
                );
                self.views.push((data, len));
                if self.appendable_arrays != 0 {
                    let data_var = self.builder.declare_var(types::I64);
                    let len_var = self.builder.declare_var(types::I64);
                    self.builder.def_var(data_var, data);
                    self.builder.def_var(len_var, len);
                    self.view_vars.push(Some((data_var, len_var)));
                } else {
                    self.view_vars.push(None);
                }
            }
        }

        self.enter_loop(&state);
    }

    fn affine_base(&mut self, base: Base) -> Value {
        let value = match base {
            Base::Zero => return self.builder.ins().iconst(types::I64, 0),
            Base::Register(register) => self.get(usize::from(register), Kind::Int),
            Base::Input(index) => self.inputs[usize::from(index)],
        }
        .expect("integer base");
        self.builder.ins().sextend(types::I64, value)
    }

    fn guard_word_factors(&mut self, words: Option<Words>, state: &State, checked: Block) {
        let Some(mut words) = words else { return };
        for (register, held) in state.iter().enumerate() {
            if words.factors & bit(register) == 0 {
                continue;
            }
            if !held.is_some_and(|held| held.kind == Kind::Int && !held.partial) {
                words.factors &= !bit(register);
                continue;
            }
            let value = self.get(register, Kind::Int).expect("integer factor");
            let max = words.factor_max();
            let range = self.range_of(value);
            if range.min < 0 || range.max > i64::from(max) {
                let outside =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::UnsignedGreaterThan, value, i64::from(max));
                self.guard_fast(outside, checked);
            }
        }
        self.words = Some(words);
    }

    fn affine_value(&mut self, affine: Affine) -> Value {
        let base = self.affine_base(affine.base);
        self.builder.ins().iadd_imm(base, affine.offset)
    }

    fn guard_loop_bounds(&mut self, bounds: &Bounds, checked: Block, bulk_fill: bool) -> Value {
        let upper = self.affine_value(bounds.upper);
        let lower = self.affine_value(bounds.lower);
        let trips = self.builder.ins().isub(upper, lower);
        let trips = self
            .builder
            .ins()
            .iadd_imm(trips, i64::from(bounds.inclusive));
        let empty = self
            .builder
            .ins()
            .icmp_imm(IntCC::SignedLessThanOrEqual, trips, 0);
        self.guard_fast(empty, checked);
        let remaining = self.builder.use_var(self.remaining);
        let preempts = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, trips, remaining);
        self.guard_fast(preempts, checked);

        for span in &bounds.spans {
            if bulk_fill && span.array.is_some() {
                continue;
            }
            let base = self.affine_base(span.base);
            let first = self.builder.ins().iadd_imm(base, span.min_offset);
            let last = self.builder.ins().iadd_imm(base, span.max_offset);
            let extent = self
                .builder
                .ins()
                .iadd_imm(trips, i64::from(span.before_test) - 1);
            let min = if span.stride < 0 {
                self.builder.ins().isub(first, extent)
            } else {
                first
            };
            let max = if span.stride > 0 {
                self.builder.ins().iadd(last, extent)
            } else {
                last
            };
            let (low, high) = if let Some(array) = span.array {
                let (_, len) = self.view(array);
                (
                    self.builder.ins().icmp_imm(IntCC::SignedLessThan, min, 0),
                    self.builder
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThanOrEqual, max, len),
                )
            } else {
                (
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::SignedLessThan, min, i64::from(i32::MIN)),
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::SignedGreaterThan, max, i64::from(i32::MAX)),
                )
            };
            let failed = self.builder.ins().bor(low, high);
            self.guard_fast(failed, checked);
        }
        trips
    }

    fn emit_bulk_fill(&mut self, bounds: &Bounds, state: &State) {
        let Mode::Fast {
            array_owners_slot: Some(owners),
            ref sigs,
            ..
        } = self.mode
        else {
            return;
        };
        let Some(fill) = &bounds.fill else {
            return;
        };
        let sig_fill = sigs.fill_dense;
        let checked = self.builder.create_block();
        let trips = self.guard_loop_bounds(bounds, checked, true);
        let first = self.affine_value(fill.key);
        let start = if fill.stride < 0 {
            let min = self.builder.ins().isub(first, trips);
            self.builder.ins().iadd_imm(min, 1)
        } else {
            first
        };
        let end = self.builder.ins().iadd(start, trips);
        let owner = self.builder.ins().stack_load(
            types::I64,
            owners,
            (fill.array * size_of::<usize>()) as i32,
        );
        let value = self.builder.ins().iconst(types::I32, i64::from(fill.value));
        let helper = self
            .builder
            .ins()
            .iconst(types::I64, fill_fast_dense as *const () as usize as i64);
        let call = self
            .builder
            .ins()
            .call_indirect(sig_fill, helper, &[owner, start, end, value]);
        let ok = self.builder.inst_results(call)[0];
        let failed = self.builder.ins().icmp_imm(IntCC::Equal, ok, 0);
        self.guard_fast(failed, checked);

        let remaining = self.builder.use_var(self.remaining);
        let remaining = self.builder.ins().isub(remaining, trips);
        self.builder.def_var(self.remaining, remaining);
        // No register written by the loop is live at its sole exit.
        self.exit(state, &OperandState::new(), Target::Outside(0), 0, None);
        self.builder.switch_to_block(checked);
    }

    fn enter_loop(&mut self, state: &State) {
        let count = self.site.operations.len();
        let version = self
            .site
            .operations
            .iter()
            .enumerate()
            .rev()
            .find_map(|(last, op)| {
                let Target::Inside(header) = op.next else {
                    return None;
                };
                if header >= last {
                    return None;
                }
                let entry = if header == 0 {
                    0
                } else {
                    self.site.operations[..header]
                        .iter()
                        .rev()
                        .flat_map(|op| std::iter::once(op.next).chain(op.branch))
                        .find_map(|target| match target {
                            Target::Inside(index) if (header..=last).contains(&index) => {
                                Some(index)
                            }
                            _ => None,
                        })?
                };
                Bounds::for_site(self.site, self.layout, header, entry, last)
                    .map(|bounds| (header, entry, last, bounds))
            });
        if let Some((_, _, _, bounds)) = &version
            && bounds.fill.is_some()
        {
            self.emit_bulk_fill(bounds, state);
        }
        self.flow(state, &OperandState::new(), Target::Inside(0));
        if let Some((header, entry, last, bounds)) = version
            && bounds.fill.is_none()
        {
            self.body(0..header);
            let preheader = self.blocks[entry].expect("loop entry");
            self.builder.switch_to_block(preheader);
            self.clear_block_cache();
            let checked = self.builder.create_block();
            self.guard_loop_bounds(&bounds, checked, false);
            self.guard_word_factors(
                bounds.words,
                &self.layout.states[entry].expect("loop entry"),
                checked,
            );

            let mut guarded = self.blocks.clone();
            for block in guarded[header..=last].iter_mut().flatten() {
                *block = self.builder.create_block();
            }
            self.builder
                .ins()
                .jump(guarded[entry].expect("guarded entry"), &[]);
            let mut original = std::mem::replace(&mut self.blocks, guarded);
            self.proven = bounds.proven;
            self.proven_start = header;
            self.preemption_guarded = true;
            if self.words.is_some() {
                original[entry] = Some(checked);
                self.checked_words = Some(original.clone());
                self.word_loads = bounds.word_loads;
            }
            self.body(header..last + 1);
            self.words = None;
            self.loaded_words.clear();
            if let Some(blocks) = self.checked_words.take() {
                original = blocks;
            }
            self.proven.clear();
            self.proven_start = 0;
            self.preemption_guarded = false;
            self.blocks = original;
            self.blocks[entry] = Some(checked);
            self.body(header..count);
        } else {
            self.body(0..count);
        }
    }

    fn body(&mut self, operations: std::ops::Range<usize>) {
        let site = self.site;
        for index in operations {
            let op = &site.operations[index];
            let Some(mut state) = self.layout.states[index] else {
                continue;
            };
            let mut operands = self.layout.operand_states[index]
                .clone()
                .expect("reached operands");
            if let Some(block) = self.blocks[index] {
                self.builder.switch_to_block(block);
                self.clear_block_cache();
            }
            let condition = self.operation(index, op, &mut state, &mut operands);
            let Some(condition) = condition else {
                // The next bytecode continues this block unless another
                // one can also reach it.
                let joined = match op.next {
                    Target::Inside(next) => next != index + 1 || self.blocks[next].is_some(),
                    Target::Outside(_) => true,
                };
                if joined {
                    self.flow(&state, &operands, op.next);
                }
                continue;
            };
            let branch = op.branch.expect("branch target");
            let mut edges = ArrayVec::<_, 2>::new();
            let [taken, fallthrough] = [branch, op.next].map(|target| {
                if let Target::Inside(next) = target
                    && !self.converts(&state, &operands, target)
                {
                    return self.blocks[next].expect("branch target block");
                }
                let edge = self.builder.create_block();
                edges.push((edge, target));
                edge
            });
            self.builder
                .ins()
                .brif(condition, taken, &[], fallthrough, &[]);
            for (edge, target) in edges {
                self.builder.switch_to_block(edge);
                self.flow(&state, &operands, target);
            }
        }
    }
}

fn create_loop_blocks(builder: &mut FunctionBuilder<'_>, site: &Site) -> Vec<Option<Block>> {
    // A block starts at the header, after a branch, and where a jump lands.
    let mut blocks = vec![None; site.operations.len()];
    let mut start = |index: usize| {
        if blocks[index].is_none() {
            blocks[index] = Some(builder.create_block());
        }
    };
    start(0);
    for (index, op) in site.operations.iter().enumerate() {
        for target in op.branch.iter().chain([&op.next]) {
            if let Target::Inside(target) = *target
                && (op.branch.is_some() || target != index + 1)
            {
                start(target);
            }
        }
    }
    blocks
}

fn create_callee_blocks(
    builder: &mut FunctionBuilder<'_>,
    plan: &CalleePlan,
) -> Vec<Option<Block>> {
    let mut blocks = vec![None; plan.operations.len()];
    let mut start = |index: usize| {
        if blocks[index].is_none() {
            blocks[index] = Some(builder.create_block());
        }
    };
    start(0);
    for (index, op) in plan.operations.iter().enumerate() {
        for target in op.branch.into_iter().chain(op.next) {
            if op.branch.is_some() || target != index + 1 {
                start(target);
            }
        }
    }
    blocks
}

fn compile_fast(
    tier: &mut Tier,
    site: &Site,
    layout: &Layout,
    function: &OptFunction,
) -> Option<(*const u8, KernelDeps)> {
    if tier.loops.work >= MAX_WORK || tier.code_bytes >= MAX_CODE_BYTES {
        return None;
    }
    let mut context = tier.module.make_context();
    let mut frontend = FunctionBuilderContext::new();
    context
        .func
        .signature
        .params
        .extend([AbiParam::new(types::I64); 6]);
    context
        .func
        .signature
        .returns
        .push(AbiParam::new(types::I32));
    let mut builder = FunctionBuilder::new(&mut context.func, &mut frontend);
    let mut make_sig = |params: &[Type], ret: Option<Type>| {
        let mut sig = tier.module.make_signature();
        sig.params.extend(params.iter().copied().map(AbiParam::new));
        sig.returns.extend(ret.map(AbiParam::new));
        builder.import_signature(sig)
    };
    let remainder = make_sig(&[types::F64, types::F64], Some(types::F64));
    let sigs = FastSigs {
        view1: make_sig(&[types::I64, types::I8, types::I64], Some(types::I8)),
        view2: make_sig(
            &[types::I64, types::I8, types::I64, types::I8, types::I64],
            Some(types::I8),
        ),
        view_n: make_sig(
            &[types::I64, types::I64, types::I64, types::I64],
            Some(types::I8),
        ),
        append_dense: make_sig(
            &[
                types::I64,
                types::I64,
                types::I64,
                types::I32,
                types::I64,
                types::I8,
                types::I64,
            ],
            Some(types::I64),
        ),
        fill_dense: make_sig(
            &[types::I64, types::I64, types::I64, types::I32],
            Some(types::I8),
        ),
        array_len: make_sig(&[types::I64, types::I64], Some(types::I8)),
        binding: make_sig(
            &[
                types::I64,
                types::I64,
                types::I64,
                types::I32,
                types::I64,
                types::I64,
            ],
            Some(types::I8),
        ),
        global_fallback: make_sig(
            &[
                types::I64,
                types::I64,
                types::I64,
                types::I64,
                types::I32,
                types::I32,
                types::I8,
                types::I64,
                types::I64,
            ],
            Some(types::I8),
        ),
        poison_flag: make_sig(&[types::I64, types::I64], Some(types::I64)),
        clone_root: make_sig(&[types::I64, types::I64], Some(types::I64)),
        finish_fail: make_sig(
            &[
                types::I64,
                types::I64,
                types::I64,
                types::I32,
                types::I8,
                types::I64,
                types::I64,
            ],
            Some(types::I32),
        ),
        deopt_outer: make_sig(
            &[
                types::I64,
                types::I64,
                types::I64,
                types::I32,
                types::I8,
                types::I64,
                types::I64,
                types::I64,
                types::I32,
            ],
            Some(types::I32),
        ),
        deopt_callee: make_sig(
            &[types::I64, types::I64, types::I64, types::I64],
            Some(types::I32),
        ),
    };

    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    let &[
        opt_activation,
        registers,
        receiver_bits,
        receiver_owner,
        callee_owner,
        loop_iters_ptr,
    ] = builder.block_params(entry)
    else {
        unreachable!();
    };

    let ctx_ptr = builder.ins().load(
        types::I64,
        MemFlags::trusted(),
        opt_activation,
        offset_of!(OptActivation, context) as i32,
    );

    let miss = builder.create_block();
    builder.set_cold_block(miss);
    let countdown = builder.ins().load(
        types::I32,
        MemFlags::trusted(),
        ctx_ptr,
        offset_of!(Context, preemption_countdown) as i32,
    );
    let expired = builder
        .ins()
        .icmp_imm(IntCC::SignedLessThanOrEqual, countdown, 0);
    let passed = builder.create_block();
    builder.ins().brif(expired, miss, &[], passed, &[]);
    builder.seal_block(passed);
    builder.switch_to_block(passed);
    let limit_init = builder.ins().uextend(types::I64, countdown);

    let blocks = create_loop_blocks(&mut builder, site);
    let dirty = builder.declare_var(types::I64);
    let remaining = builder.declare_var(types::I64);
    let exit_ctx_slot = builder.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        EXIT_CTX_SIZE,
        3,
    ));
    builder
        .ins()
        .stack_store(opt_activation, exit_ctx_slot, EXIT_CTX_OPT_ACTIVATION);
    builder
        .ins()
        .stack_store(registers, exit_ctx_slot, EXIT_CTX_REGISTERS);
    builder
        .ins()
        .stack_store(loop_iters_ptr, exit_ctx_slot, EXIT_CTX_LOOP_ITERS);
    let outer_iters = site.has_calls.then(|| builder.declare_var(types::I64));
    let mut deps = KernelDeps::default();
    let appendable_arrays = Emitter::compute_appendable_arrays(site, layout);
    let mut emitter = Emitter {
        builder: &mut builder,
        site,
        layout,
        mode: Mode::Fast {
            opt_activation,
            registers,
            receiver_bits,
            receiver_owner,
            callee_owner,
            exit_ctx_slot,
            object_pairs_slot: None,
            array_owners_slot: None,
            input_pair_meta: Vec::new(),
            outer_iters,
            function,
            deps: &mut deps,
            sigs,
        },
        remainder,
        inputs: Vec::new(),
        views: ArrayVec::new(),
        view_vars: ArrayVec::new(),
        appendable_arrays,
        blocks,
        registers: [[None; 3]; MAX_REGISTERS],
        operands: [[None; 3]; MAX_LOOP_OPERANDS],
        callee: None,
        dirty,
        remaining,
        exits: Vec::new(),
        ssa_ranges: FxHashMap::default(),
        block_ranges: FxHashMap::default(),
        checked_addr: FxHashMap::default(),
        loaded_elems: FxHashMap::default(),
        outer_neg_zero_obs: Emitter::compute_outer_neg_zero_obs(site),
        proven: Vec::new(),
        proven_start: 0,
        preemption_guarded: false,
        words: None,
        packed_products: FxHashMap::default(),
        checked_words: None,
        word_loads: Vec::new(),
        loaded_words: FxHashMap::default(),
    };
    emitter.prologue_fast(limit_init, miss);

    builder.switch_to_block(miss);
    let zero = builder.ins().iconst(types::I32, 0);
    builder.ins().return_(&[zero]);
    builder.seal_all_blocks();
    builder.finalize();

    let work = context
        .func
        .layout
        .blocks()
        .map(|block| context.func.layout.block_insts(block).count())
        .sum::<usize>();
    if work > MAX_IR || work > MAX_WORK - tier.loops.work {
        return None;
    }
    tier.loops.work += work;
    let name = format!("jit_loop_fast_{}", tier.serial);
    tier.serial += 1;
    let id = tier
        .module
        .declare_function(&name, Linkage::Local, &context.func.signature)
        .ok()?;
    tier.module.define_function(id, &mut context).ok()?;

    tier.code_bytes += context.compiled_code()?.code_buffer().len();
    tier.module.finalize_definitions().ok()?;
    let code = tier.module.get_finalized_function(id);
    Some((code, deps))
}

pub(super) fn compile(
    tier: &mut Tier,
    site: &Site,
    layout: Layout,
    function: Option<&OptFunction>,
) -> Option<Kernel> {
    if site.has_calls {
        let function = function?;
        let (fast_code, deps) = compile_fast(tier, site, &layout, function)?;
        return Some(Kernel {
            entry: None,
            fast_entry: Some(fast_code),
            deps,
            inputs: Box::default(),
            register_inputs: None,
            arrays: layout.arrays,
            exits: Box::default(),
        });
    }

    if tier.loops.work >= MAX_WORK || tier.code_bytes >= MAX_CODE_BYTES {
        return None;
    }
    let mut context = tier.module.make_context();
    let mut frontend = FunctionBuilderContext::new();
    context
        .func
        .signature
        .params
        .push(AbiParam::new(types::I64));
    context
        .func
        .signature
        .returns
        .push(AbiParam::new(types::I32));
    let mut builder = FunctionBuilder::new(&mut context.func, &mut frontend);
    let mut signature = tier.module.make_signature();
    signature.params.extend([AbiParam::new(types::F64); 2]);
    signature.returns.push(AbiParam::new(types::F64));
    let remainder = builder.import_signature(signature);

    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    let activation = builder.block_params(entry)[0];

    let blocks = create_loop_blocks(&mut builder, site);

    let dirty = builder.declare_var(types::I64);
    let remaining = builder.declare_var(types::I64);
    let mut emitter = Emitter {
        builder: &mut builder,
        site,
        layout: &layout,
        mode: Mode::Standard { activation },
        remainder,
        inputs: Vec::new(),
        views: ArrayVec::new(),
        view_vars: ArrayVec::new(),
        appendable_arrays: 0,
        blocks,
        registers: [[None; 3]; MAX_REGISTERS],
        operands: [[None; 3]; MAX_LOOP_OPERANDS],
        callee: None,
        dirty,
        remaining,
        exits: Vec::new(),
        ssa_ranges: FxHashMap::default(),
        block_ranges: FxHashMap::default(),
        checked_addr: FxHashMap::default(),
        loaded_elems: FxHashMap::default(),
        outer_neg_zero_obs: Emitter::compute_outer_neg_zero_obs(site),
        proven: Vec::new(),
        proven_start: 0,
        preemption_guarded: false,
        words: None,
        packed_products: FxHashMap::default(),
        checked_words: None,
        word_loads: Vec::new(),
        loaded_words: FxHashMap::default(),
    };
    emitter.prologue();
    let exits = emitter.exits.into_boxed_slice();
    builder.seal_all_blocks();
    builder.finalize();

    let work = context
        .func
        .layout
        .blocks()
        .map(|block| context.func.layout.block_insts(block).count())
        .sum::<usize>();
    if work > MAX_IR || work > MAX_WORK - tier.loops.work {
        return None;
    }
    // Count rejected machine code as work too.
    tier.loops.work += work;
    let name = format!("jit_loop_{}", tier.serial);
    tier.serial += 1;
    let id = tier
        .module
        .declare_function(&name, Linkage::Local, &context.func.signature)
        .ok()?;
    tier.module.define_function(id, &mut context).ok()?;
    tier.code_bytes += context.compiled_code()?.code_buffer().len();
    tier.module.finalize_definitions().ok()?;
    let code = tier.module.get_finalized_function(id);

    // SAFETY: the function above has this signature, and the tier owns its
    // code until every activation has returned.
    let entry = unsafe { std::mem::transmute::<*const u8, Entry>(code) };

    // Loops with captured `Source::Binding` inputs (e.g. closure numerical kernels)
    // already pay a C helper call per binding in `prologue_fast` and benefit from
    // keeping zero call instructions in the compiled loop function (`Mode::Standard`)
    // for optimal FP/GPR register allocation across long iteration counts.
    let has_binding_inputs = layout
        .inputs
        .iter()
        .any(|input| matches!(input.source, Source::Binding(_)));
    let (fast_entry, deps) = if !has_binding_inputs
        && let Some(function) = function
        && let Some((fast_code, deps)) = compile_fast(tier, site, &layout, function)
    {
        (Some(fast_code), deps)
    } else {
        (None, KernelDeps::default())
    };

    let register_inputs = layout
        .inputs
        .iter()
        .map(|input| match input.source {
            Source::Register(reg) => Some((reg, input.kind)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .map(Vec::into_boxed_slice);
    Some(Kernel {
        entry: Some(entry),
        fast_entry,
        deps,
        inputs: layout.inputs.into_iter().collect(),
        register_inputs,
        arrays: layout.arrays,
        exits,
    })
}
