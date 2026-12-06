//! Machine code for a loop with inferred representations.

use std::{mem::offset_of, ptr};

use arrayvec::ArrayVec;
use boa_gc::{Gc, GcRefCell};
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlags, SigRef, StackSlot, StackSlotData, StackSlotKind, Type,
    Value,
    condcodes::{FloatCC, IntCC},
    types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{Linkage, Module};
use rustc_hash::FxHashMap;

use crate::{
    Context, JsObject, JsValue,
    object::{
        ErasedObject, IndexedProperties, ObjectStorage, PropertyMap,
        internal_methods::InternalObjectMethods, shape::Shape,
    },
};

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
    bounds::{Affine, Base, Bounds, GuardedIv, WideMac},
    copy_fast_dense, fill_fast_dense, finish_fast_deopt_callee, finish_fast_deopt_outer,
    finish_fast_failure, read_fast_array_length, read_fast_binding, read_fast_global_fallback,
    refill_fast_preemption,
};

const MAX_IR: usize = 16_384;

#[derive(Clone, Copy)]
struct HoistedRemaining {
    iv: GuardedIv,
    iv_init: Value,
    trips: Value,
    header: usize,
    last: usize,
}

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
    append_dense: SigRef,
    fill_dense: SigRef,
    copy_dense: SigRef,
    array_len: SigRef,
    binding: SigRef,
    global_fallback: SigRef,
    poison_flag: SigRef,
    clone_root: SigRef,
    finish_fail: SigRef,
    deopt_outer: SigRef,
    deopt_callee: SigRef,
    refill_preemption: SigRef,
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
        deopt_operands_slot: Option<StackSlot>,
        deopt_callee_inputs_slot: Option<StackSlot>,
        deopt_callee_regs_slot: Option<StackSlot>,
        deopt_callee_frame_slot: Option<StackSlot>,
        out_view_slot: Option<StackSlot>,
        max_callee_regs: usize,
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
    callee_start_var: Variable,
    receiver_val: Option<Value>,
    arg_vals: ArrayVec<Option<Value>, MAX_CALL_ARGS>,
    arg_ranges: ArrayVec<Option<IntRange>, MAX_CALL_ARGS>,
    return_range: Option<IntRange>,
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
    /// Loop-wide proven integer ranges for outer registers (e.g. guarded `for` IV).
    outer_reg_ranges: [Option<IntRange>; MAX_REGISTERS],
    /// Outer operations whose array bounds checks were hoisted to `prologue_fast`.
    outer_proven_ops: Vec<bool>,
    /// Per-call-site bitmask of `Bounds::spans` indices hoisted to `prologue_fast`.
    callee_proven_spans: FxHashMap<usize, u64>,
    /// Inlined call sites whose `trips >= 1` is proven by the outer `for` guard.
    callee_proven_positive: FxHashMap<usize, bool>,
    /// Entire outer loop (plus its bounded inlined callees) fits in `remaining`.
    outer_preemption_budgeted: bool,
    /// Flow-insensitive tracking of `x & c` (`c >= 0`) for `WideMac` `xl`/`xh` fusion.
    ssa_low_mask: FxHashMap<Value, (Value, i64)>,
    /// Flow-insensitive tracking of `x >> s` for `WideMac` `xl`/`xh` fusion.
    ssa_rshift: FxHashMap<Value, (Value, u32)>,
    /// Per-block refined integer ranges (e.g. from array bounds checks).
    block_ranges: FxHashMap<Value, IntRange>,
    /// Per-block checked array element address keyed by `(array, key_i32)`.
    checked_addr: FxHashMap<(usize, Value), Value>,
    /// Per-block loaded array elements `(array, key_i32) -> val` (invalidated on stores).
    loaded_elems: FxHashMap<(usize, Value), Value>,
    /// Per-block integer `Add`/`Sub` CSE `(op_tag, lhs, rhs) -> result`.
    expr_cse: FxHashMap<(u8, Value, Value), Value>,
    /// Outer-loop dirty-limb tracker `(dirty_var, shift)` for unchecked `WideMac` loops:
    /// `-1` = all `WideMac` arrays have every element in `0..=(1<<(2*shift))-1`,
    /// `idx >= 0` = at most index `idx` of the single outer-written `i32` array is out of range,
    /// `-2` = conservatively dirty (take checked fallback).
    wide_mac_dirty: Option<(Variable, u8)>,
    /// True when no outer `Step::Store` can write a value outside `0..=(1<<(2*shift))-1`,
    /// so `wide_mac_dirty` never transitions away from its initial `-1`/`-2` value.
    wide_mac_dirty_readonly: bool,
    /// Inner `while (arr[key] >= bound)` loop headers peeled onto predecessor stores.
    peeled_headers: FxHashMap<usize, PeeledInnerHeader>,
    /// Most recent non-appendable `Step::Store` `(array, elem_val, elem_addr)` in the current block.
    last_store: Option<(usize, Value, Value)>,
    /// Per-op bitmask of outer registers whose `-0.0` vs `+0.0` distinction can be observed.
    outer_neg_zero_obs: Vec<u64>,
    /// Array accesses and affine integer operations guarded at loop entry.
    proven: Vec<bool>,
    proven_start: usize,
    /// The guarded loop fits strictly within the current preemption countdown.
    preemption_guarded: bool,
    /// Hoisted `remaining` decrement metadata for the active guarded loop.
    hoisted_remaining: Option<HoistedRemaining>,
    /// Per-block mask of `Add`/`Sub`/`Mul` ops safe to emit as wrapping `i32` (bitwise-sink).
    truncate_ops: Vec<bool>,
    truncate_start: usize,
}

#[derive(Clone, Copy)]
enum PeeledBound {
    Input(usize),
    Const(i32),
}

#[derive(Clone, Copy)]
struct PeeledInnerHeader {
    exit_target: Target,
    array: usize,
    key_reg: u8,
    bound: PeeledBound,
    exit_cc: IntCC,
    body_block: Block,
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
        self.block_ranges.clear();
        self.checked_addr.clear();
        self.loaded_elems.clear();
        self.expr_cse.clear();
        self.last_store = None;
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

    fn store_is_appendable(site: &Site, blocks: &[Option<Block>], index: usize) -> bool {
        let Step::Store(object, key, _) = site.operations[index].step else {
            return false;
        };
        // A read-modify-write store (`a[k] += ...`, `a[k] -= ...`, `a[k]++`) was already
        // bounds-checked by its preceding `Load` of the same `(object, key)` in this
        // straight-line block, and loop kernels never shrink arrays, so it cannot append.
        let mut cursor = index;
        while cursor > 0 && blocks[cursor].is_none() {
            cursor -= 1;
            let step = site.operations[cursor].step;
            if let Step::Load(_, load_obj, load_key, _) = step
                && load_obj == object
                && load_key == key
            {
                return false;
            }
            let (_, writes) = step.effects();
            if (writes & (bit(object) | bit(key))) != 0 {
                break;
            }
        }
        // Only enable cold sequential append for stores that execute on every
        // backedge path (avoiding view_var phi bloat for rare conditional carry stores).
        if index == 0 {
            return true;
        }
        let mut visited = vec![false; site.operations.len()];
        let mut work = vec![0_usize];
        visited[0] = true;
        while let Some(u) = work.pop() {
            let op = &site.operations[u];
            for target in std::iter::once(op.next).chain(op.branch) {
                let Target::Inside(next) = target else {
                    continue;
                };
                if next == 0 {
                    return false;
                }
                if next != index && !visited[next] {
                    visited[next] = true;
                    work.push(next);
                }
            }
        }
        true
    }

    fn compute_appendable_arrays(site: &Site, layout: &Layout, blocks: &[Option<Block>]) -> u64 {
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
                && Self::store_is_appendable(site, blocks, index)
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
        if kind == Kind::Int && !self.ssa_ranges.contains_key(&value) {
            if let Some(callee) = self.callee.as_ref() {
                if callee.current_ci >= callee.first_loop_header
                    && callee.loop_written_mask & bit(register) == 0
                    && let Some(range) = callee.pre_loop_ranges[register]
                {
                    self.ssa_ranges.insert(value, range);
                }
            } else if let Some(range) = self.outer_reg_ranges[register] {
                self.ssa_ranges.insert(value, range);
            }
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
        if let Some(&peeled) = self.peeled_headers.get(&index) {
            let (last_arr, elem_val, elem_addr) = self
                .last_store
                .expect("peeled header predecessor records last_store");
            debug_assert_eq!(last_arr, peeled.array);
            let bound_val = match peeled.bound {
                PeeledBound::Input(input) => self.inputs[input].expect("peeled bound input"),
                PeeledBound::Const(c) => self.builder.ins().iconst(types::I32, i64::from(c)),
            };
            let exit_cond = self.builder.ins().icmp(peeled.exit_cc, elem_val, bound_val);
            let leaving_hoisted = self.hoisted_remaining.is_some_and(|h| {
                !matches!(peeled.exit_target, Target::Inside(next) if (h.header..=h.last).contains(&next))
            });
            if !leaving_hoisted
                && let Target::Inside(exit_idx) = peeled.exit_target
                && !self.converts(&next, &next_ops, peeled.exit_target)
            {
                let exit_block = self.blocks[exit_idx].expect("peeled exit block");
                self.builder.ins().brif(
                    exit_cond,
                    exit_block,
                    &[],
                    peeled.body_block,
                    &[elem_val.into(), elem_addr.into()],
                );
            } else {
                let exit_edge = self.builder.create_block();
                self.builder.ins().brif(
                    exit_cond,
                    exit_edge,
                    &[],
                    peeled.body_block,
                    &[elem_val.into(), elem_addr.into()],
                );
                self.builder.seal_block(exit_edge);
                self.builder.switch_to_block(exit_edge);
                if leaving_hoisted && let Some(h) = self.hoisted_remaining {
                    let rem = self.builder.use_var(self.remaining);
                    let rem = self.builder.ins().isub(rem, h.trips);
                    self.builder.def_var(self.remaining, rem);
                }
                self.flow(&next, &next_ops, peeled.exit_target);
            }
            return;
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
        let slot = match self.mode {
            Mode::Fast {
                ref mut deopt_operands_slot,
                ..
            } => *deopt_operands_slot.get_or_insert_with(|| {
                self.builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    (MAX_LOOP_OPERANDS * size_of::<NativeValue>()) as u32,
                    3,
                ))
            }),
            Mode::Standard { .. } => unreachable!("fast operands in standard mode"),
        };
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
            && matches!(
                target,
                Target::Inside(index)
                    if self.site.use_deopt
                        || self.site.has_calls
                        || self.site.operations[index].depth > 0
            );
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
                let outer_registers =
                    self.builder
                        .ins()
                        .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_REGISTERS);
                let depth = usize::from(self.site.operations[op_index].depth);
                let operands_ptr = if depth == 0 {
                    self.builder.ins().iconst(types::I64, 0)
                } else {
                    self.materialize_outer_operands(&operands[..depth])
                };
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
                        outer_registers,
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
            callee_start_var,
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
                c.callee_start_var,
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

        let inputs_slot = match self.mode {
            Mode::Fast {
                ref mut deopt_callee_inputs_slot,
                ..
            } => *deopt_callee_inputs_slot.get_or_insert_with(|| {
                self.builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    ((MAX_CALL_ARGS + 2) * size_of::<NativeValue>()) as u32,
                    3,
                ))
            }),
            Mode::Standard { .. } => unreachable!("callee deopt in standard mode"),
        };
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
            let regs_slot = match self.mode {
                Mode::Fast {
                    ref mut deopt_callee_regs_slot,
                    max_callee_regs,
                    ..
                } => *deopt_callee_regs_slot.get_or_insert_with(|| {
                    self.builder.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        (max_callee_regs.max(reg_count) * size_of::<NativeValue>()) as u32,
                        3,
                    ))
                }),
                Mode::Standard { .. } => unreachable!("callee deopt in standard mode"),
            };
            let ptr = self.builder.ins().stack_addr(types::I64, regs_slot, 0);
            for (register, held) in callee_state.iter().enumerate().take(reg_count) {
                if callee_live & bit(register) == 0 {
                    continue;
                }
                let kind = held.map_or(Kind::Undefined, |held| held.kind);
                let val = self.get(register, kind);
                let (bits, owner) = self.box_fast_value(kind, val, false);
                self.store_native_value(ptr, register, bits, owner);
            }
            ptr
        };

        let acc_val = self.get_callee_acc(acc_kind);
        let (acc_bits, acc_owner) = self.box_fast_value(acc_kind, acc_val, false);

        let frame_slot = match self.mode {
            Mode::Fast {
                ref mut deopt_callee_frame_slot,
                ..
            } => *deopt_callee_frame_slot.get_or_insert_with(|| {
                self.builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    size_of::<CalleeDeoptFrame>() as u32,
                    3,
                ))
            }),
            Mode::Standard { .. } => unreachable!("callee deopt in standard mode"),
        };
        let frame_ptr = self.builder.ins().stack_addr(types::I64, frame_slot, 0);

        let remaining = self.builder.use_var(self.remaining);
        let limit_val = self
            .builder
            .ins()
            .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_LIMIT);
        let unaccounted_iters = self.builder.ins().isub(limit_val, remaining);
        let outer_iters_val =
            outer_iters.map_or(unaccounted_iters, |var| self.builder.use_var(var));
        let start_remaining = self.builder.use_var(callee_start_var);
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
        let outer_registers =
            self.builder
                .ins()
                .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_REGISTERS);
        self.builder.ins().store(
            flags,
            outer_registers,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, outer_registers) as i32,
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

    fn reconstruct_hoisted_remaining(&mut self, index: usize) {
        let Some(hoisted) = self.hoisted_remaining else {
            return;
        };
        let rel =
            (index - hoisted.header + hoisted.iv.count - hoisted.iv.rotation) % hoisted.iv.count;
        let current_iv = self
            .get(usize::from(hoisted.iv.reg), Kind::Int)
            .expect("guarded iv");
        let current_iv = self.builder.ins().sextend(types::I64, current_iv);
        let diff = if hoisted.iv.stride > 0 {
            self.builder.ins().isub(current_iv, hoisted.iv_init)
        } else {
            self.builder.ins().isub(hoisted.iv_init, current_iv)
        };
        let delta = i64::from(rel > hoisted.iv.iter_pos) - i64::from(rel > hoisted.iv.update_pos);
        let done = if delta == 0 {
            diff
        } else {
            self.builder.ins().iadd_imm(diff, delta)
        };
        let rem = self.builder.use_var(self.remaining);
        let rem = self.builder.ins().isub(rem, done);
        self.builder.def_var(self.remaining, rem);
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
        let exit = self.builder.create_block();
        let passed = self.builder.create_block();
        self.builder.set_cold_block(exit);
        self.builder.ins().brif(failed, exit, &[], passed, &[]);
        self.builder.seal_block(exit);
        self.builder.seal_block(passed);
        self.builder.switch_to_block(exit);
        self.reconstruct_hoisted_remaining(index);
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

    fn is_truncate_op(&self, index: usize) -> bool {
        index
            .checked_sub(self.truncate_start)
            .is_some_and(|index| self.truncate_ops.get(index) == Some(&true))
    }

    fn element(
        &mut self,
        index: usize,
        state: &State,
        operands: &OperandState,
        object: u8,
        key_reg: u8,
    ) -> (Kind, Value, Value) {
        let (array, element) = self.layout.element_of(state, object);
        let Operand(kind, mut key) = self.operand(state, key_reg);
        if kind == Kind::Int
            && let Some(&address) = self.checked_addr.get(&(array, key))
        {
            return (element, address, key);
        }
        let (data, len) = self.view(array);
        if kind == Kind::Double {
            let integer = self.builder.ins().fcvt_to_sint_sat(types::I32, key);
            let exact = self.builder.ins().fcvt_from_sint(types::F64, integer);
            // This comparison also fails for NaN. Negative zero is index 0.
            let inexact = self.builder.ins().fcmp(FloatCC::NotEqual, exact, key);
            self.check(inexact, index, state, operands, Failure::Other);
            key = integer;
        }
        // A negative index becomes larger than the length of any borrowed array.
        let offset = self.builder.ins().uextend(types::I64, key);
        let bounds_proven = self.proven(index)
            || (self.callee.is_none() && self.outer_proven_ops.get(index) == Some(&true));
        if !bounds_proven {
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
        (element, address, key)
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

    #[allow(
        clippy::too_many_arguments,
        reason = "binary op emission needs context, operands, result kind, and optional destination"
    )]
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
                if let Some(&cached) = self
                    .expr_cse
                    .get(&(0, lhs.1, rhs.1))
                    .or_else(|| self.expr_cse.get(&(0, rhs.1, lhs.1)))
                {
                    return cached;
                }
                if self.proven(index) || self.is_truncate_op(index) {
                    let value = self.builder.ins().iadd(lhs.1, rhs.1);
                    if !self.is_truncate_op(index) {
                        self.expr_cse.insert((0, lhs.1, rhs.1), value);
                    }
                    return value;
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
                self.expr_cse.insert((0, lhs.1, rhs.1), value);
                return value;
            }
            Binary::Sub if result == Kind::Int => {
                if let Some(&cached) = self.expr_cse.get(&(1, lhs.1, rhs.1)) {
                    return cached;
                }
                if self.proven(index) || self.is_truncate_op(index) {
                    let value = self.builder.ins().isub(lhs.1, rhs.1);
                    if !self.is_truncate_op(index) {
                        self.expr_cse.insert((1, lhs.1, rhs.1), value);
                    }
                    return value;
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
                self.expr_cse.insert((1, lhs.1, rhs.1), value);
                return value;
            }
            Binary::Mul if result == Kind::Int => {
                if self.is_truncate_op(index) {
                    return self.builder.ins().imul(lhs.1, rhs.1);
                }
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
                let value = self.builder.ins().band(lhs, rhs);
                let range = if let Some(c) = b.exact_value()
                    && c >= 0
                {
                    self.ssa_low_mask.insert(value, (lhs, c));
                    let upper = if a.min >= 0 { c.min(a.max) } else { c };
                    Some(IntRange { min: 0, max: upper })
                } else if let Some(c) = a.exact_value()
                    && c >= 0
                {
                    self.ssa_low_mask.insert(value, (rhs, c));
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
                    self.ssa_rshift.insert(value, (lhs, s));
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

    /// In `Mode::Fast`, call `refill_fast_preemption` in the current (cold) block,
    /// branching to `on_preempt` if preemption triggered (`0`), or updating
    /// `self.remaining`, `EXIT_CTX_LIMIT`, and `callee_start_slot` and returning
    /// `Some(new_limit)` when execution can continue without exiting the kernel.
    fn emit_fast_preemption_refill(
        &mut self,
        current_remaining: Value,
        on_preempt: Block,
    ) -> Option<Value> {
        let Mode::Fast {
            exit_ctx_slot,
            outer_iters,
            ref sigs,
            ..
        } = self.mode
        else {
            return None;
        };
        let sig_refill = sigs.refill_preemption;
        let add_to_loop = i64::from(outer_iters.is_none());
        let opt_activation =
            self.builder
                .ins()
                .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_OPT_ACTIVATION);
        let loop_iters_ptr =
            self.builder
                .ins()
                .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_LOOP_ITERS);
        let limit_val = self
            .builder
            .ins()
            .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_LIMIT);
        let unaccounted = self.builder.ins().isub(limit_val, current_remaining);
        let add_flag = self.builder.ins().iconst(types::I8, add_to_loop);
        let helper = self.builder.ins().iconst(
            types::I64,
            refill_fast_preemption as *const () as usize as i64,
        );
        let call = self.builder.ins().call_indirect(
            sig_refill,
            helper,
            &[opt_activation, loop_iters_ptr, unaccounted, add_flag],
        );
        let new_limit = self.builder.inst_results(call)[0];
        let preempted = self.builder.ins().icmp_imm(IntCC::Equal, new_limit, 0);
        let refilled = self.builder.create_block();
        self.builder.set_cold_block(refilled);
        self.builder
            .ins()
            .brif(preempted, on_preempt, &[], refilled, &[]);
        self.builder.seal_block(refilled);

        self.builder.switch_to_block(refilled);
        self.builder.def_var(self.remaining, new_limit);
        self.builder
            .ins()
            .stack_store(new_limit, exit_ctx_slot, EXIT_CTX_LIMIT);
        if let Some(callee) = &self.callee {
            let old_start = self.builder.use_var(callee.callee_start_var);
            let done_so_far = self.builder.ins().isub(old_start, current_remaining);
            let new_start = self.builder.ins().iadd(new_limit, done_so_far);
            self.builder.def_var(callee.callee_start_var, new_start);
        }
        Some(new_limit)
    }

    fn emit_iteration(&mut self, index: usize, state: &State, operands: &OperandState) {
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

        if self.hoisted_remaining.is_some() {
            return;
        }
        let remaining = self.builder.use_var(self.remaining);
        let next = self.builder.ins().iadd_imm(remaining, -1);
        self.builder.def_var(self.remaining, next);
        if self.preemption_guarded || (self.callee.is_none() && self.outer_preemption_budgeted) {
            return;
        }
        let check_block = self.builder.create_block();
        let passed = self.builder.create_block();
        self.builder.set_cold_block(check_block);
        self.builder.ins().brif(next, passed, &[], check_block, &[]);
        self.builder.seal_block(check_block);

        self.builder.switch_to_block(check_block);
        if matches!(self.mode, Mode::Fast { .. }) {
            let exit_block = self.builder.create_block();
            self.builder.set_cold_block(exit_block);
            self.emit_fast_preemption_refill(next, exit_block);
            self.builder.ins().jump(passed, &[]);
            self.builder.seal_block(exit_block);
            self.builder.switch_to_block(exit_block);
        }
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

        self.builder.seal_block(passed);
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
                let (array, _) = self.layout.element_of(state, object);
                let key_op = self.operand(state, key);
                if key_op.0 == Kind::Int
                    && let Some(&cached) = self.loaded_elems.get(&(array, key_op.1))
                {
                    Some(cached)
                } else {
                    let (kind, address, key_i32) =
                        self.element(index, state, operands, object, key);
                    let ty = kind.lane().expect("numeric element").1;
                    let val = self.builder.ins().load(ty, MemFlags::trusted(), address, 0);
                    self.loaded_elems.insert((array, key_i32), val);
                    Some(val)
                }
            }
            Step::Store(object, key, value) => {
                let (array, kind) = self.layout.element_of(state, object);
                if self.callee.is_none()
                    && !self.proven(index)
                    && (self.appendable_arrays & (1_u64 << array)) != 0
                    && self.view_vars[array].is_some()
                    && Self::store_is_appendable(self.site, &self.blocks, index)
                {
                    let key_op = self.operand(state, key);
                    if key_op.0 == Kind::Int
                        && let Some(&address) = self.checked_addr.get(&(array, key_op.1))
                    {
                        let raw_value = self.operand(state, value);
                        let store_val = if kind == Kind::Double {
                            self.double(raw_value)
                        } else {
                            self.exact_int(index, state, operands, raw_value)
                        };
                        self.builder
                            .ins()
                            .store(MemFlags::trusted(), store_val, address, 0);
                        if kind == Kind::Int {
                            self.update_wide_mac_dirty(key_op.1, store_val);
                        }
                        self.loaded_elems.clear();
                        self.loaded_elems.insert((array, key_op.1), store_val);
                        self.last_store = Some((array, store_val, address));
                        return None;
                    }
                    let Operand(key_kind, mut key_val) = key_op;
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
                    let (data, len) = self.view(array);
                    let offset = self.builder.ins().uextend(types::I64, key_val);
                    let outside =
                        self.builder
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThanOrEqual, offset, len);
                    let fast_store = self.builder.create_block();
                    let cold_append = self.builder.create_block();
                    let done = self.builder.create_block();
                    self.builder.append_block_param(done, types::I64);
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
                    self.builder.ins().jump(done, &[address.into()]);

                    self.builder.switch_to_block(cold_append);
                    let not_append = self.builder.ins().icmp(IntCC::NotEqual, offset, len);
                    self.check(not_append, index, state, operands, Failure::Other);
                    if let Some(cur) = self.builder.current_block() {
                        self.builder.set_cold_block(cur);
                    }
                    let array_count = self.layout.arrays.len();
                    let (owners_slot, out_view_slot, sig_append) = match self.mode {
                        Mode::Fast {
                            ref mut array_owners_slot,
                            ref mut out_view_slot,
                            ref sigs,
                            ..
                        } => {
                            let slot = *array_owners_slot.get_or_insert_with(|| {
                                self.builder.create_sized_stack_slot(StackSlotData::new(
                                    StackSlotKind::ExplicitSlot,
                                    (array_count * size_of::<usize>()) as u32,
                                    3,
                                ))
                            });
                            let view_slot = *out_view_slot.get_or_insert_with(|| {
                                self.builder.create_sized_stack_slot(StackSlotData::new(
                                    StackSlotKind::ExplicitSlot,
                                    size_of::<View>() as u32,
                                    3,
                                ))
                            });
                            (slot, view_slot, sigs.append_dense)
                        }
                        Mode::Standard { .. } => {
                            unreachable!("appendable store requires fast mode")
                        }
                    };
                    let owners_ptr = self.builder.ins().stack_addr(types::I64, owners_slot, 0);
                    for k in 0..array_count {
                        let owner = self
                            .load_array_owner(k)
                            .expect("spilled owner for appendable array");
                        self.builder.ins().store(
                            MemFlags::trusted(),
                            owner,
                            owners_ptr,
                            (k * size_of::<usize>()) as i32,
                        );
                    }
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
                    if let Some(cur) = self.builder.current_block() {
                        self.builder.set_cold_block(cur);
                    }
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
                    let appended_byte_off = self
                        .builder
                        .ins()
                        .ishl_imm(offset, i64::from(size.trailing_zeros()));
                    let appended_addr = self.builder.ins().iadd(new_data, appended_byte_off);
                    self.builder.ins().jump(done, &[appended_addr.into()]);

                    self.builder.seal_block(done);
                    self.builder.switch_to_block(done);
                    let done_addr = self.builder.block_params(done)[0];
                    let refined = self.range_of(key_val).intersect(IntRange {
                        min: 0,
                        max: i64::from(i32::MAX) - 1,
                    });
                    self.block_ranges.insert(key_val, refined);
                    if kind == Kind::Int {
                        self.update_wide_mac_dirty(key_val, store_val);
                    }
                    self.checked_addr.clear();
                    self.checked_addr.insert((array, key_val), done_addr);
                    self.loaded_elems.clear();
                    self.loaded_elems.insert((array, key_val), store_val);
                    self.last_store = Some((array, store_val, done_addr));
                    return None;
                }
                let (kind, address, key_i32) = self.element(index, state, operands, object, key);
                let value = self.operand(state, value);
                let value = if kind == Kind::Double {
                    self.double(value)
                } else {
                    self.exact_int(index, state, operands, value)
                };
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), value, address, 0);
                if kind == Kind::Int {
                    self.update_wide_mac_dirty(key_i32, value);
                }
                // Any store may alias another view, so drop cached element values
                // except the exact `(array, key_i32)` we just wrote.
                self.loaded_elems.clear();
                self.loaded_elems.insert((array, key_i32), value);
                self.last_store = Some((array, value, address));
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
        let mut arg_ranges = ArrayVec::<Option<IntRange>, MAX_CALL_ARGS>::new();
        for (index, &arg_kind) in call.args.iter().enumerate() {
            let val = self.get_operand_slot(base + 2 + index, arg_kind);
            let range = if arg_kind == Kind::Int {
                val.map(|v| self.range_of(v))
            } else {
                None
            };
            arg_vals.push(val);
            arg_ranges.push(range);
        }

        let callee_blocks = create_callee_blocks(self.builder, &call.plan);
        let (first_loop_header, loop_written_mask, neg_zero_obs) =
            Self::compute_callee_reg_analysis(&call.plan);
        let return_block = self.builder.create_block();
        if let Some((_, ty)) = call.return_kind.lane() {
            self.builder.append_block_param(return_block, ty);
        }
        let callee_start_var = self.builder.declare_var(types::I64);
        let start_remaining = self.builder.use_var(self.remaining);
        self.builder.def_var(callee_start_var, start_remaining);

        // Inlined callees never append to dense arrays or modify outer
        // registers, so snapshot mutable `view_vars` into SSA `views` and
        // preserve outer `checked_addr` / `block_ranges` across the call
        // (`loaded_elems` is NOT preserved because the callee may store).
        let saved_view_vars = self.view_vars.clone();
        let saved_views = self.views.clone();
        let saved_checked_addr = self.checked_addr.clone();
        let saved_block_ranges = self.block_ranges.clone();
        let saved_expr_cse = self.expr_cse.clone();
        for array in 0..self.views.len() {
            if let Some((data_var, len_var)) = self.view_vars[array] {
                let data = self.builder.use_var(data_var);
                let len = self.builder.use_var(len_var);
                self.views[array] = (data, len);
                self.view_vars[array] = None;
            }
        }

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
            callee_start_var,
            receiver_val,
            arg_vals,
            arg_ranges,
            return_range: None,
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
            let header_state = call.states[header].expect("callee header state");
            let header_acc = call.acc_states[header].expect("callee header acc");
            let zero_trip_exit = bounds.before_test_pure.then_some(()).and_then(|()| {
                let target = bounds.exit_target?;
                let exit_live = call.plan.operations[target].live;
                (bounds.before_test_writes & exit_live == 0).then_some(target)
            });

            // When `WideMac` is taken via `zero_trip_exit`, `xl = x & half_mask` and
            // `xh = x >> shift` in `0..header` are only needed on cold deopt paths;
            // sink them out of the hot preheader into `fail_block` / `preempt_block`.
            let sunk_split = zero_trip_exit.and_then(|exit_target| {
                let mac = bounds.wide_mac.as_ref()?;
                let exit_live = call.plan.operations[exit_target].live;
                Self::find_sinkable_wide_mac_split(call, header, mac, exit_live)
            });
            let skip_ops = sunk_split.map(|(_, xl_ci, xh_ci)| (xl_ci, xh_ci));
            self.callee_body_skip(call, &callee_blocks, 0..header, return_block, skip_ops);
            let preheader = callee_blocks[header].expect("callee loop header");
            self.builder.switch_to_block(preheader);
            self.builder.seal_block(preheader);

            if let Some(exit_target) = zero_trip_exit {
                let const_trips = self.const_trips(&bounds);
                let trips_positive = const_trips.is_some_and(|c| c > 0)
                    || self.callee_proven_positive.get(&outer_index) == Some(&true);
                let zero_trip = (!trips_positive).then(|| self.builder.create_block());
                let fail_block = self.builder.create_block();
                self.builder.set_cold_block(fail_block);
                let preempt_block = (!self.outer_preemption_budgeted).then(|| {
                    let b = self.builder.create_block();
                    self.builder.set_cold_block(b);
                    b
                });
                let trips =
                    self.guard_loop_bounds(&bounds, zero_trip, fail_block, preempt_block, false);

                if let Some(wide_mac) = &bounds.wide_mac {
                    let exit_live = call.plan.operations[exit_target].live;
                    let override_raw_x = sunk_split.map(|(raw_x_reg, _, _)| {
                        self.get(usize::from(raw_x_reg), Kind::Int)
                            .expect("sunk wide mac raw_x")
                    });
                    self.emit_wide_mac(
                        wide_mac,
                        trips,
                        const_trips,
                        exit_live,
                        fail_block,
                        override_raw_x,
                    );
                    self.flow_callee(&callee_blocks, &header_state, header_acc, exit_target);

                    if let Some(zero_trip) = zero_trip {
                        self.builder.seal_block(zero_trip);
                        self.builder.switch_to_block(zero_trip);
                        self.flow_callee(&callee_blocks, &header_state, header_acc, exit_target);
                    }

                    let materialize_sunk_split = |this: &mut Self, raw_x: Value| {
                        let shift = i64::from(wide_mac.shift);
                        let half_mask = (1_i64 << shift) - 1;
                        let low_half = this.builder.ins().band_imm(raw_x, half_mask);
                        let high_half = this.builder.ins().sshr_imm(raw_x, shift);
                        this.set(usize::from(wide_mac.xl), Kind::Int, Some(low_half));
                        this.set(usize::from(wide_mac.xh), Kind::Int, Some(high_half));
                    };

                    self.builder.seal_block(fail_block);
                    self.builder.switch_to_block(fail_block);
                    if let Some(raw_x) = override_raw_x {
                        materialize_sunk_split(self, raw_x);
                    }
                    {
                        let callee = self.callee.as_mut().expect("active callee");
                        callee.current_ci = header;
                        callee.current_acc = header_acc;
                    }
                    self.deopt_callee(header, &header_state, Failure::Other);

                    if let Some(preempt_block) = preempt_block {
                        self.builder.seal_block(preempt_block);
                        self.builder.switch_to_block(preempt_block);
                        if let Some(raw_x) = override_raw_x {
                            materialize_sunk_split(self, raw_x);
                        }
                        {
                            let callee = self.callee.as_mut().expect("active callee");
                            callee.current_ci = header;
                            callee.current_acc = header_acc;
                        }
                        self.deopt_callee(header, &header_state, Failure::Preempt);
                    }

                    // Seal `callee_blocks[exit_target]` early if no op in `last + 1..` jumps
                    // back to it so `use_var` in the epilogue resolves directly to `c_i32`.
                    if exit_target > last
                        && let Some(exit_blk) = callee_blocks[exit_target]
                        && !call.plan.operations[last + 1..].iter().any(|op| {
                            op.next == Some(exit_target) || op.branch == Some(exit_target)
                        })
                    {
                        self.builder.seal_block(exit_blk);
                    }

                    self.callee_body(
                        call,
                        &callee_blocks,
                        last + 1..call.plan.operations.len(),
                        return_block,
                    );
                } else {
                    let hoisted = bounds.iv.map(|iv| {
                        let iv_init = self
                            .get(usize::from(iv.reg), Kind::Int)
                            .expect("callee guarded iv");
                        let iv_init = self.builder.ins().sextend(types::I64, iv_init);
                        HoistedRemaining {
                            iv,
                            iv_init,
                            trips,
                            header,
                            last,
                        }
                    });

                    let mut guarded = callee_blocks.clone();
                    for block in guarded[header..=last].iter_mut().flatten() {
                        *block = self.builder.create_block();
                    }
                    self.builder
                        .ins()
                        .jump(guarded[header].expect("guarded header"), &[]);

                    if let Some(zero_trip) = zero_trip {
                        self.builder.seal_block(zero_trip);
                        self.builder.switch_to_block(zero_trip);
                        self.flow_callee(&callee_blocks, &header_state, header_acc, exit_target);
                    }

                    self.builder.seal_block(fail_block);
                    self.builder.switch_to_block(fail_block);
                    {
                        let callee = self.callee.as_mut().expect("active callee");
                        callee.current_ci = header;
                        callee.current_acc = header_acc;
                    }
                    self.deopt_callee(header, &header_state, Failure::Other);

                    if let Some(preempt_block) = preempt_block {
                        self.builder.seal_block(preempt_block);
                        self.builder.switch_to_block(preempt_block);
                        {
                            let callee = self.callee.as_mut().expect("active callee");
                            callee.current_ci = header;
                            callee.current_acc = header_acc;
                        }
                        self.deopt_callee(header, &header_state, Failure::Preempt);
                    }

                    self.proven = bounds.proven;
                    self.proven_start = header;
                    self.preemption_guarded = true;
                    self.hoisted_remaining = hoisted;
                    self.callee
                        .as_mut()
                        .expect("active callee")
                        .callee_blocks
                        .clone_from(&guarded);
                    self.callee_body(call, &guarded, header..last + 1, return_block);
                    self.proven.clear();
                    self.proven_start = 0;
                    self.preemption_guarded = false;
                    self.hoisted_remaining = None;
                    self.callee
                        .as_mut()
                        .expect("active callee")
                        .callee_blocks
                        .clone_from(&callee_blocks);
                    self.callee_body(
                        call,
                        &callee_blocks,
                        last + 1..call.plan.operations.len(),
                        return_block,
                    );
                }
            } else {
                let checked = self.builder.create_block();
                let trips = self.guard_loop_bounds(&bounds, Some(checked), checked, None, false);
                let hoisted = bounds.iv.map(|iv| {
                    let iv_init = self
                        .get(usize::from(iv.reg), Kind::Int)
                        .expect("callee guarded iv");
                    let iv_init = self.builder.ins().sextend(types::I64, iv_init);
                    HoistedRemaining {
                        iv,
                        iv_init,
                        trips,
                        header,
                        last,
                    }
                });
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
                self.hoisted_remaining = hoisted;
                self.callee
                    .as_mut()
                    .expect("active callee")
                    .callee_blocks
                    .clone_from(&guarded);
                self.callee_body(call, &guarded, header..last + 1, return_block);
                self.proven.clear();
                self.proven_start = 0;
                self.preemption_guarded = false;
                self.hoisted_remaining = None;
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
            }
        } else {
            self.callee_body(
                call,
                &callee_blocks,
                0..call.plan.operations.len(),
                return_block,
            );
        }

        let ret_range = self.callee.take().and_then(|c| c.return_range);
        self.view_vars = saved_view_vars;
        self.views = saved_views;
        self.builder.seal_block(return_block);
        self.builder.switch_to_block(return_block);
        self.checked_addr = saved_checked_addr;
        self.block_ranges = saved_block_ranges;
        self.expr_cse = saved_expr_cse;
        self.loaded_elems.clear();
        self.last_store = None;
        let ret_val = call
            .return_kind
            .lane()
            .map(|_| self.builder.block_params(return_block)[0]);
        if call.return_kind == Kind::Int
            && let (Some(v), Some(r)) = (ret_val, ret_range)
        {
            self.ssa_ranges.insert(v, r);
        }
        outer_operands.truncate(base);
        outer_operands.push(call.return_kind);
        self.set_operand_slot(base, call.return_kind, ret_val);
    }

    /// Detect straight-line `xl = raw_x & half_mask; xh = raw_x >> shift` in a
    /// callee's `0..header` preheader when `xl` and `xh` are unused before the
    /// loop and dead at `exit_live`, so they can be sunk into cold deopt blocks.
    fn find_sinkable_wide_mac_split(
        call: &InlinedCall,
        header: usize,
        mac: &WideMac,
        exit_live: u64,
    ) -> Option<(u8, usize, usize)> {
        if mac.xl == mac.xh || (exit_live & bit(mac.xl)) != 0 || (exit_live & bit(mac.xh)) != 0 {
            return None;
        }
        let header_state = call.states[header]?;
        if !matches!(header_state[usize::from(mac.xl)], Some(h) if h.kind == Kind::Int)
            || !matches!(header_state[usize::from(mac.xh)], Some(h) if h.kind == Kind::Int)
        {
            return None;
        }
        let shift = i64::from(mac.shift);
        let half_mask = (1_i64 << shift) - 1;
        let mut consts: [Option<i64>; MAX_REGISTERS] = [None; MAX_REGISTERS];
        let mut low_def: Option<(usize, u8)> = None;
        let mut high_def: Option<(usize, u8)> = None;

        let forbidden_mask = bit(mac.xl) | bit(mac.xh);
        for ci in 0..header {
            let cop = &call.plan.operations[ci];
            if cop.branch.is_some() || cop.next != Some(ci + 1) {
                return None;
            }
            // Reject if any op in `0..header` reads `mac.xl` or `mac.xh`, or has a nested call.
            let reads_forbidden = match cop.step {
                CalleeStep::GetArgument(_, _)
                | CalleeStep::FromAccumulator(_)
                | CalleeStep::CheckReturn
                | CalleeStep::Return => false,
                CalleeStep::SetAccumulator(src) => (bit(src) & forbidden_mask) != 0,
                CalleeStep::Loop(Step::Call(_)) => true,
                CalleeStep::Loop(step) => (step.effects().0 & forbidden_mask) != 0,
            };
            if reads_forbidden {
                return None;
            }

            let written_mask = match cop.step {
                CalleeStep::GetArgument(dst, _) | CalleeStep::FromAccumulator(dst) => bit(dst),
                CalleeStep::SetAccumulator(_) | CalleeStep::CheckReturn | CalleeStep::Return => 0,
                CalleeStep::Loop(step) => match step {
                    Step::Constant(dst, Kind::Int, bits) => {
                        consts[usize::from(dst)] = Some(i64::from(bits as i32));
                        if dst == mac.xl {
                            low_def = None;
                        }
                        if dst == mac.xh {
                            high_def = None;
                        }
                        if low_def.is_some_and(|(_, r)| r == dst) {
                            low_def = None;
                        }
                        if high_def.is_some_and(|(_, r)| r == dst) {
                            high_def = None;
                        }
                        continue;
                    }
                    Step::Binary(dst, lhs, rhs, Binary::And) if dst == mac.xl => {
                        let raw = if consts[usize::from(rhs)] == Some(half_mask) {
                            Some(lhs)
                        } else if consts[usize::from(lhs)] == Some(half_mask) {
                            Some(rhs)
                        } else {
                            None
                        };
                        consts[usize::from(dst)] = None;
                        low_def = raw.map(|r| (ci, r));
                        continue;
                    }
                    Step::Binary(dst, lhs, rhs, Binary::ShiftRight) if dst == mac.xh => {
                        consts[usize::from(dst)] = None;
                        high_def = (consts[usize::from(rhs)] == Some(shift)).then_some((ci, lhs));
                        continue;
                    }
                    other => other.effects().1,
                },
            };
            let mut w = written_mask;
            while w != 0 {
                let dst = w.trailing_zeros() as u8;
                consts[usize::from(dst)] = None;
                if dst == mac.xl {
                    low_def = None;
                }
                if dst == mac.xh {
                    high_def = None;
                }
                if low_def.is_some_and(|(_, r)| r == dst) {
                    low_def = None;
                }
                if high_def.is_some_and(|(_, r)| r == dst) {
                    high_def = None;
                }
                w &= w - 1;
            }
        }

        let (low_ci, low_raw) = low_def?;
        let (high_ci, high_raw) = high_def?;
        if low_raw != high_raw || low_raw == mac.xl || low_raw == mac.xh {
            return None;
        }
        if !matches!(call.states[low_ci]?[usize::from(low_raw)], Some(h) if h.kind == Kind::Int) {
            return None;
        }
        Some((low_raw, low_ci, high_ci))
    }

    fn callee_body(
        &mut self,
        call: &InlinedCall,
        callee_blocks: &[Option<Block>],
        operations: std::ops::Range<usize>,
        return_block: Block,
    ) {
        self.callee_body_skip(call, callee_blocks, operations, return_block, None);
    }

    fn callee_body_skip(
        &mut self,
        call: &InlinedCall,
        callee_blocks: &[Option<Block>],
        operations: std::ops::Range<usize>,
        return_block: Block,
        skip_ops: Option<(usize, usize)>,
    ) {
        let empty_ops = OperandState::new();
        let ops_end = operations.end;
        for ci in operations {
            let Some(mut cstate) = call.states[ci] else {
                continue;
            };
            let mut cacc = call.acc_states[ci].expect("reached callee acc");
            if let Some(block) = callee_blocks[ci] {
                self.builder.switch_to_block(block);
                self.clear_block_cache();
                self.analyze_callee_block_truncation(call, callee_blocks, ci, ops_end);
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

            if skip_ops.is_some_and(|(a, b)| ci == a || ci == b) {
                let next = cop.next.expect("callee fallthrough");
                let joined = next != ci + 1 || callee_blocks[next].is_some();
                if joined {
                    self.flow_callee(callee_blocks, &cstate, cacc, next);
                }
                continue;
            }

            let condition = match cop.step {
                CalleeStep::GetArgument(dst, arg_index) => {
                    let kind = written.expect("argument write").1;
                    let (val, arg_range) = {
                        let callee = self.callee.as_ref().expect("active callee");
                        (
                            callee
                                .arg_vals
                                .get(usize::from(arg_index))
                                .copied()
                                .flatten(),
                            callee
                                .arg_ranges
                                .get(usize::from(arg_index))
                                .copied()
                                .flatten(),
                        )
                    };
                    self.set(usize::from(dst), kind, val);
                    if kind == Kind::Int
                        && let Some(r) = arg_range
                    {
                        if let Some(callee) = self.callee.as_mut()
                            && callee.current_ci < callee.first_loop_header
                        {
                            callee.pre_loop_ranges[usize::from(dst)] =
                                Some(match callee.pre_loop_ranges[usize::from(dst)] {
                                    Some(prev) => prev.intersect(r),
                                    None => r,
                                });
                        }
                        if let Some(v) = val {
                            let merged = self.range_of(v).intersect(r);
                            self.block_ranges.insert(v, merged);
                        }
                    }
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
                        if ret_kind == Kind::Int {
                            let r = self.range_of(val);
                            if let Some(callee) = self.callee.as_mut() {
                                callee.return_range = Some(match callee.return_range {
                                    Some(prev) => IntRange {
                                        min: prev.min.min(r.min),
                                        max: prev.max.max(r.max),
                                    },
                                    None => r,
                                });
                            }
                        }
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
            let hoisted = self.hoisted_remaining;
            let mut edges = ArrayVec::<_, 2>::new();
            let [taken, fallthrough] = [branch, next].map(|target| {
                let leaving_hoisted =
                    hoisted.is_some_and(|h| !(h.header..=h.last).contains(&target));
                if !leaving_hoisted && !Self::converts_callee(call, &cstate, cacc, target) {
                    return callee_blocks[target].expect("callee branch block");
                }
                let edge = self.builder.create_block();
                edges.push((edge, target, leaving_hoisted));
                edge
            });
            self.builder
                .ins()
                .brif(condition, taken, &[], fallthrough, &[]);
            for (edge, target, leaving_hoisted) in edges {
                self.builder.switch_to_block(edge);
                if leaving_hoisted && let Some(h) = hoisted {
                    let rem = self.builder.use_var(self.remaining);
                    let rem = self.builder.ins().isub(rem, h.trips);
                    self.builder.def_var(self.remaining, rem);
                }
                self.flow_callee(callee_blocks, &cstate, cacc, target);
            }
        }
        self.truncate_ops.clear();
        self.truncate_start = 0;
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
        self.enter_loop(&state, None);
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
            let flag_ptr = if let Some(primary_bits) = function.primary_callee_bits {
                let global_flag = self.builder.ins().iconst(
                    types::I64,
                    function.realm.environment().jit_poison_flag() as usize as i64,
                );
                let check_bits = self.builder.create_block();
                let slow = self.builder.create_block();
                let done = self.builder.create_block();
                self.builder.set_cold_block(slow);
                self.builder.append_block_param(done, types::I64);
                let not_null = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, callee_owner, 0);
                self.builder
                    .ins()
                    .brif(not_null, check_bits, &[], slow, &[]);
                self.builder.seal_block(check_bits);
                self.builder.switch_to_block(check_bits);
                let callee_bits =
                    self.builder
                        .ins()
                        .load(types::I64, MemFlags::trusted(), callee_owner, 0);
                let is_primary =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::Equal, callee_bits, primary_bits as i64);
                self.builder
                    .ins()
                    .brif(is_primary, done, &[global_flag.into()], slow, &[]);
                self.builder.seal_block(slow);
                self.builder.switch_to_block(slow);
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
                let slow_flag = self.builder.inst_results(call)[0];
                self.builder.ins().jump(done, &[slow_flag.into()]);
                self.builder.seal_block(done);
                self.builder.switch_to_block(done);
                self.builder.block_params(done)[0]
            } else {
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
                self.builder.inst_results(call)[0]
            };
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
        let mut prepared_receivers: FxHashMap<u8, ReadReceiver> = FxHashMap::default();
        let mut seen_globals = FxHashMap::default();
        let mut seen_global_values = FxHashMap::default();
        for input in &self.layout.inputs {
            let mut global_key = None;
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
                    // `Kind::Object(_)` performs the exact same object-tag + non-null-owner
                    // guard below, so only emit it here when `this` has a non-object kind.
                    if !function.code().strict() && !matches!(input.kind, Kind::Object(_)) {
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
                    let prepared = *prepared_receivers.entry(obj_input).or_insert_with(|| {
                        let object = self
                            .builder
                            .ins()
                            .band_imm(obj_bits, JsValue::JIT_POINTER_MASK as i64);
                        let borrow = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            object,
                            JsObject::JIT_BORROW_OFFSET as i32,
                        );
                        let borrowed = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            borrow,
                            GcRefCell::<ErasedObject>::UNBORROWED as i64,
                        );
                        self.guard_fast(borrowed, miss);
                        let shape_offset =
                            JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape);
                        let shape_tag = self.builder.ins().load(
                            types::I8,
                            MemFlags::trusted(),
                            object,
                            shape_offset as i32,
                        );
                        let not_shared = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            shape_tag,
                            Shape::JIT_SHARED_TAG,
                        );
                        self.guard_fast(not_shared, miss);
                        let shape = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            object,
                            (shape_offset + Shape::JIT_SHARED_POINTER_OFFSET) as i32,
                        );
                        let vtable = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            object,
                            JsObject::JIT_VTABLE_OFFSET as i32,
                        );
                        let ordinary_reads = self.builder.ins().load(
                            types::I8,
                            MemFlags::trusted(),
                            vtable,
                            offset_of!(InternalObjectMethods, property_reads) as i32,
                        );
                        let not_ordinary =
                            self.builder.ins().icmp_imm(IntCC::Equal, ordinary_reads, 0);
                        self.guard_fast(not_ordinary, miss);
                        let storage =
                            JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage);
                        let length = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            object,
                            (storage + ObjectStorage::LENGTH_OFFSET) as i32,
                        );
                        let data = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            object,
                            (storage + ObjectStorage::DATA_OFFSET) as i32,
                        );
                        ReadReceiver::known(shape, length, data, vtable)
                    });
                    for entry in &inherited {
                        let hit = self.builder.create_block();
                        let other = self.builder.create_block();
                        self.builder.set_cold_block(other);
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
                        self.builder.set_cold_block(other);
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
                        let key = (
                            access.object,
                            access.field.shape.jit_identity(),
                            access.field.version,
                            access.field.index,
                        );
                        global_key = Some(key);
                        if let Some(&cached) = seen_globals.get(&key) {
                            cached
                        } else {
                            let fallback = self.builder.create_block();
                            self.builder.set_cold_block(fallback);
                            let joined = self.builder.create_block();
                            self.builder.append_block_param(joined, types::I64);
                            self.builder.append_block_param(joined, types::I64);
                            let slot = fixed_named_slot(
                                self.builder,
                                fallback,
                                access.object,
                                &access.field,
                            );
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
                            let res = (params[0], params[1], true);
                            seen_globals.insert(key, res);
                            res
                        }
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

            let norm_kind = match input.kind {
                Kind::Int => 0_u8,
                Kind::Double => 1_u8,
                Kind::Bool => 2_u8,
                Kind::Undefined => 3_u8,
                Kind::Object(_) => 4_u8,
            };
            let value = if let Some((obj, shape, ver, idx)) = global_key
                && let Some(&cached_val) =
                    seen_global_values.get(&(obj, shape, ver, idx, norm_kind))
            {
                cached_val
            } else {
                let decoded = match input.kind {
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
                if let Some((obj, shape, ver, idx)) = global_key {
                    seen_global_values.insert((obj, shape, ver, idx, norm_kind), decoded);
                }
                decoded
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
            const INDEXED_OFFSET: i32 = (JsObject::JIT_PROPERTIES_OFFSET
                + offset_of!(PropertyMap, indexed_properties))
                as i32;

            let mut extracted = ArrayVec::<(u8, Kind, Value, Value, Value), MAX_ARRAYS>::new();
            for array in &self.layout.arrays {
                let (data, len) = if let Some(&(_, _, _, data, len)) = extracted
                    .iter()
                    .find(|&&(inp, elem, _, _, _)| inp == array.input && elem == array.element)
                {
                    (data, len)
                } else {
                    let obj_bits = pairs[usize::from(array.input)].0;
                    let alias_candidates: ArrayVec<(Value, Value, Value), MAX_ARRAYS> =
                        if self.site.has_calls {
                            extracted
                                .iter()
                                .filter(|&&(_, elem, _, _, _)| elem == array.element)
                                .map(|&(_, _, prev_bits, prev_data, prev_len)| {
                                    (prev_bits, prev_data, prev_len)
                                })
                                .collect()
                        } else {
                            ArrayVec::new()
                        };
                    let arr_done = (!alias_candidates.is_empty()).then(|| {
                        let b = self.builder.create_block();
                        self.builder.append_block_param(b, types::I64);
                        self.builder.append_block_param(b, types::I64);
                        b
                    });
                    if let Some(done) = arr_done {
                        for &(prev_bits, prev_data, prev_len) in &alias_candidates {
                            let same = self.builder.ins().icmp(IntCC::Equal, obj_bits, prev_bits);
                            let next_check = self.builder.create_block();
                            self.builder.ins().brif(
                                same,
                                done,
                                &[prev_data.into(), prev_len.into()],
                                next_check,
                                &[],
                            );
                            self.builder.seal_block(next_check);
                            self.builder.switch_to_block(next_check);
                        }
                    }
                    let obj_ptr = self
                        .builder
                        .ins()
                        .band_imm(obj_bits, JsValue::JIT_POINTER_MASK as i64);
                    let borrow = self.builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        obj_ptr,
                        JsObject::JIT_BORROW_OFFSET as i32,
                    );
                    let borrowed = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        borrow,
                        GcRefCell::<ErasedObject>::UNBORROWED as i64,
                    );
                    self.guard_fast(borrowed, miss);
                    let vtable = self.builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        obj_ptr,
                        JsObject::JIT_VTABLE_OFFSET as i32,
                    );
                    let not_array = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        vtable,
                        JsObject::jit_array_vtable() as usize as i64,
                    );
                    self.guard_fast(not_array, miss);
                    let tag = self.builder.ins().load(
                        types::I8,
                        MemFlags::trusted(),
                        obj_ptr,
                        INDEXED_OFFSET,
                    );
                    let expected_tag = if array.element == Kind::Double {
                        IndexedProperties::JIT_DENSE_F64_TAG
                    } else {
                        IndexedProperties::JIT_DENSE_I32_TAG
                    };
                    let wrong_tag = self
                        .builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, tag, expected_tag);
                    self.guard_fast(wrong_tag, miss);
                    let hdr = self.builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        obj_ptr,
                        INDEXED_OFFSET + IndexedProperties::JIT_THIN_VEC_OFFSET as i32,
                    );
                    let len = self.builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        hdr,
                        IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
                    );
                    let too_long = self.builder.ins().icmp_imm(
                        IntCC::UnsignedGreaterThan,
                        len,
                        i64::from(i32::MAX),
                    );
                    self.guard_fast(too_long, miss);
                    let data = self
                        .builder
                        .ins()
                        .iadd_imm(hdr, IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i64);
                    let (data, len) = if let Some(done) = arr_done {
                        self.builder.ins().jump(done, &[data.into(), len.into()]);
                        self.builder.seal_block(done);
                        self.builder.switch_to_block(done);
                        let params = self.builder.block_params(done);
                        (params[0], params[1])
                    } else {
                        (data, len)
                    };
                    extracted.push((array.input, array.element, obj_bits, data, len));
                    (data, len)
                };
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

        self.guard_outer_for_bounds(&state, miss);
        self.init_wide_mac_dirty();
        self.enter_loop(&state, Some(miss));
    }

    /// Guard the induction variable and loop-invariant upper bound of a rotated
    /// call-containing `for` loop (`for (i = ...; i < bound [- c]; ++i)`) to
    /// `[0, 0x1fff_fffe]` once in `prologue_fast`. Also runs a linear-expression
    /// dataflow pass over the outer loop and inlined callees to:
    /// 1. Prove outer/callee index arithmetic non-negative and overflow-free,
    /// 2. Hoist non-appendable array bounds checks out of the outer loop and
    ///    inlined callees into `prologue_fast`,
    /// 3. Prove strictly positive trip counts for inlined callees (eliminating
    ///    dead `zero_trip` blocks), and
    /// 4. Hoist preemption checks when the outer loop has no uncounted inner
    ///    loops and every inlined callee has a bounded trip count.
    fn guard_outer_for_bounds(&mut self, entry_state: &State, miss: Block) {
        const MAX_SAFE: i64 = 0x1fff_fffe;
        #[derive(Clone, Copy)]
        enum BoundExpr {
            Input(usize),
            Reg(usize),
            Const(i64),
            SubInput(usize, i64),
            SubReg(usize, i64),
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum LatchSym {
            Iv,
            One,
            IvPlus1,
        }
        // Symbolic linear expression `iv * i + bound * B + aux * A + off` for
        // hoisting array bounds checks, positive callee trip proofs, and
        // preemption budgets.
        #[derive(Clone, Copy, PartialEq, Eq)]
        struct LinExpr {
            iv: i64,
            bound: i64,
            aux: i64,
            off: i64,
        }
        impl LinExpr {
            fn valid(self) -> bool {
                self.iv.abs() <= 4
                    && self.bound.abs() <= 4
                    && self.aux.abs() <= 4
                    && self.off.abs() <= 64
            }
            fn add(self, other: Self) -> Option<Self> {
                let res = Self {
                    iv: self.iv + other.iv,
                    bound: self.bound + other.bound,
                    aux: self.aux + other.aux,
                    off: self.off + other.off,
                };
                res.valid().then_some(res)
            }
            fn sub(self, other: Self) -> Option<Self> {
                let res = Self {
                    iv: self.iv - other.iv,
                    bound: self.bound - other.bound,
                    aux: self.aux - other.aux,
                    off: self.off - other.off,
                };
                res.valid().then_some(res)
            }
            fn add_const(self, c: i64) -> Option<Self> {
                let res = Self {
                    off: self.off.checked_add(c)?,
                    ..self
                };
                res.valid().then_some(res)
            }
            fn scale(self, c: i64) -> Option<Self> {
                if c.abs() > 4 {
                    return None;
                }
                let res = Self {
                    iv: self.iv * c,
                    bound: self.bound * c,
                    aux: self.aux * c,
                    off: self.off * c,
                };
                res.valid().then_some(res)
            }
            /// Minimum value over `0 <= i <= B - sub_eff`, `B >= sub_eff`, `A >= 0`.
            fn min_at(self, sub_eff: i64) -> Option<i64> {
                if self.aux < 0 {
                    return None;
                }
                if self.iv >= 0 {
                    (self.bound >= 0).then_some(self.bound * sub_eff + self.off)
                } else {
                    (self.iv + self.bound >= 0).then_some(self.bound * sub_eff + self.off)
                }
            }
            /// Upper bound `(b_mult, a_mult, adj)` such that
            /// `self <= b_mult * B + a_mult * A + adj` over
            /// `0 <= i <= B - sub_eff`, `B >= sub_eff`, `A >= 0`.
            fn max_bound(self, sub_eff: i64) -> Option<(i64, i64, i64)> {
                let (b_mult, a_mult, adj) = if self.iv >= 0 {
                    (self.iv + self.bound, self.aux, self.off - self.iv * sub_eff)
                } else {
                    (self.bound, self.aux, self.off)
                };
                (b_mult >= 0 && a_mult >= 0).then_some((b_mult, a_mult, adj))
            }
        }
        type LinRegs = [Option<LinExpr>; MAX_REGISTERS];
        type LinOps = ArrayVec<Option<LinExpr>, MAX_LOOP_OPERANDS>;

        if !matches!(self.mode, Mode::Fast { .. }) || !self.site.has_calls {
            return;
        }
        let ops = &self.site.operations;
        let len = ops.len();
        if len < 3 {
            return;
        }

        let mut all_writes = 0_u64;
        for op in ops {
            all_writes |= op.step.effects().1;
        }

        let mut sym: [Option<BoundExpr>; MAX_REGISTERS] = [None; MAX_REGISTERS];
        for (reg, held) in entry_state.iter().enumerate() {
            if matches!(held, Some(h) if h.kind == Kind::Int) && (all_writes & bit(reg)) == 0 {
                sym[reg] = Some(BoundExpr::Reg(reg));
            }
        }

        let mut cmp_match = None;
        for (idx, op) in ops.iter().enumerate() {
            let Some(st) = self.layout.states[idx] else {
                return;
            };
            if let Step::Compare(
                iv,
                bound_reg,
                cc @ (IntCC::SignedGreaterThanOrEqual | IntCC::SignedGreaterThan),
            ) = op.step
                && matches!(op.branch, Some(Target::Outside(_)))
                && op.next == Target::Inside(idx + 1)
            {
                cmp_match = Some((
                    idx,
                    usize::from(iv),
                    usize::from(bound_reg),
                    cc == IntCC::SignedGreaterThanOrEqual,
                ));
                break;
            }
            if op.branch.is_some() || op.next != Target::Inside(idx + 1) {
                return;
            }
            match op.step {
                Step::Constant(dst, Kind::Int, bits) => {
                    sym[usize::from(dst)] = Some(BoundExpr::Const(i64::from(bits as i32)));
                }
                Step::Move(dst, src) => {
                    sym[usize::from(dst)] = sym[usize::from(src)];
                }
                Step::Named(dst, obj, ic, length) => {
                    if let Some(Held {
                        kind: Kind::Object(object),
                        ..
                    }) = st[usize::from(obj)]
                    {
                        let input_idx = self.layout.find(Source::Named {
                            object,
                            code: 0,
                            ic,
                            length,
                        });
                        if self.layout.inputs[input_idx].kind == Kind::Int {
                            sym[usize::from(dst)] = Some(BoundExpr::Input(input_idx));
                        } else {
                            sym[usize::from(dst)] = None;
                        }
                    } else {
                        sym[usize::from(dst)] = None;
                    }
                }
                Step::Hoisted(dst, source) => {
                    let input_idx = self.layout.find(source);
                    if self.layout.inputs[input_idx].kind == Kind::Int {
                        sym[usize::from(dst)] = Some(BoundExpr::Input(input_idx));
                    } else {
                        sym[usize::from(dst)] = None;
                    }
                }
                Step::Binary(dst, lhs, rhs, Binary::Sub) => {
                    sym[usize::from(dst)] = match (sym[usize::from(lhs)], sym[usize::from(rhs)]) {
                        (Some(BoundExpr::Input(inp)), Some(BoundExpr::Const(c)))
                            if (0..=16).contains(&c) =>
                        {
                            Some(BoundExpr::SubInput(inp, c))
                        }
                        (Some(BoundExpr::Reg(reg)), Some(BoundExpr::Const(c)))
                            if (0..=16).contains(&c) =>
                        {
                            Some(BoundExpr::SubReg(reg, c))
                        }
                        _ => None,
                    };
                }
                step => {
                    let mut w = step.effects().1;
                    while w != 0 {
                        let r = w.trailing_zeros() as usize;
                        sym[r] = None;
                        w &= w - 1;
                    }
                }
            }
        }

        let Some((cmp_idx, iv, bound_reg, strict_lt)) = cmp_match else {
            return;
        };
        if !matches!(entry_state[iv], Some(h) if h.kind == Kind::Int) {
            return;
        }
        // `iv` must stay `Kind::Int` at every reachable state in the loop.
        if !self
            .layout
            .states
            .iter()
            .flatten()
            .all(|st| st[iv].is_none_or(|h| h.kind == Kind::Int))
        {
            return;
        }

        // `iv` must be written once in the loop, inside a straight-line latch
        // tail returning directly to header `0` that increments `iv` by +1
        // (handling `Update(iv, iv, 1)`, `Move(tmp, iv); Update(tmp, tmp, 1); Move(iv, tmp)`,
        // and `Constant(1); Add; Move`).
        let mut iv_write_idx = None;
        for (idx, op) in ops.iter().enumerate() {
            if op.step.effects().1 & bit(iv) != 0 {
                if idx <= cmp_idx || iv_write_idx.is_some() {
                    return;
                }
                iv_write_idx = Some(idx);
            }
        }
        let Some(iv_write_idx) = iv_write_idx else {
            return;
        };
        let suffix_to_header = (iv_write_idx..len).all(|k| {
            let o = &ops[k];
            o.branch.is_none()
                && if k + 1 == len {
                    o.next == Target::Inside(0)
                } else {
                    o.next == Target::Inside(k + 1)
                }
        });
        if !suffix_to_header {
            return;
        }
        let mut tail_start = iv_write_idx;
        while tail_start > cmp_idx + 1 && len - tail_start < 8 {
            let prev = &ops[tail_start - 1];
            if prev.branch.is_some() || prev.next != Target::Inside(tail_start) {
                break;
            }
            let has_other_pred = ops.iter().enumerate().any(|(j, other)| {
                j + 1 != tail_start
                    && std::iter::once(other.next)
                        .chain(other.branch)
                        .any(|t| t == Target::Inside(tail_start))
            });
            if has_other_pred {
                break;
            }
            tail_start -= 1;
        }

        let mut lsym: [Option<LatchSym>; MAX_REGISTERS] = [None; MAX_REGISTERS];
        lsym[iv] = Some(LatchSym::Iv);
        for op in &ops[tail_start..len] {
            match op.step {
                Step::Constant(dst, Kind::Int, 1) => {
                    lsym[usize::from(dst)] = Some(LatchSym::One);
                }
                Step::Move(dst, src) => {
                    lsym[usize::from(dst)] = lsym[usize::from(src)];
                }
                Step::Update(dst, src, 1) => {
                    lsym[usize::from(dst)] = match lsym[usize::from(src)] {
                        Some(LatchSym::Iv) => Some(LatchSym::IvPlus1),
                        _ => None,
                    };
                }
                Step::Binary(dst, lhs, rhs, Binary::Add) => {
                    lsym[usize::from(dst)] = match (lsym[usize::from(lhs)], lsym[usize::from(rhs)])
                    {
                        (Some(LatchSym::Iv), Some(LatchSym::One))
                        | (Some(LatchSym::One), Some(LatchSym::Iv)) => Some(LatchSym::IvPlus1),
                        _ => None,
                    };
                }
                step => {
                    let mut w = step.effects().1;
                    while w != 0 {
                        let r = w.trailing_zeros() as usize;
                        lsym[r] = None;
                        w &= w - 1;
                    }
                }
            }
        }
        if lsym[iv] != Some(LatchSym::IvPlus1) {
            return;
        }

        let (bound_src, sub_const) = match sym[bound_reg] {
            Some(BoundExpr::Input(inp)) => ((Some(inp), None), 0_i64),
            Some(BoundExpr::SubInput(inp, c)) => ((Some(inp), None), c),
            Some(BoundExpr::Reg(reg)) => ((None, Some(reg)), 0_i64),
            Some(BoundExpr::SubReg(reg, c)) => ((None, Some(reg)), c),
            _ => return,
        };
        let sub_eff = sub_const + i64::from(strict_lt);

        let iv_init = self.get_outer(iv, Kind::Int).expect("outer iv int");
        let bound_val = match bound_src {
            (Some(inp), None) => self.inputs[inp].expect("outer bound int input"),
            (None, Some(reg)) => self.get_outer(reg, Kind::Int).expect("outer bound int reg"),
            _ => unreachable!(),
        };

        // Guard both `iv_init` and `bound_val` to `[0, MAX_SAFE]` using
        // unsigned comparison (`(x as u32) > MAX_SAFE`).
        let iv_bad = self
            .builder
            .ins()
            .icmp_imm(IntCC::UnsignedGreaterThan, iv_init, MAX_SAFE);
        let bound_bad =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThan, bound_val, MAX_SAFE);
        let any_bad = self.builder.ins().bor(iv_bad, bound_bad);
        self.guard_fast(any_bad, miss);

        let safe_iv_range = IntRange {
            min: 0,
            max: MAX_SAFE + 1,
        };
        let safe_bound_range = IntRange {
            min: 0,
            max: MAX_SAFE,
        };
        self.outer_reg_ranges[iv] = Some(safe_iv_range);
        match bound_src {
            (Some(_), None) => {
                self.ssa_ranges.insert(bound_val, safe_bound_range);
            }
            (None, Some(reg)) => {
                self.outer_reg_ranges[reg] = Some(safe_bound_range);
            }
            _ => unreachable!(),
        }

        // Detect an optional second loop-invariant `Source::Named` integer input
        // used linearly (in `Add`/`Sub` or passed to an inlined call), e.g. `x.t`
        // alongside `y.t` in `bnpMultiplyTo`.
        let aux_inp = {
            let mut found = None;
            let mut named_src: [Option<usize>; MAX_REGISTERS] = [None; MAX_REGISTERS];
            for idx in (cmp_idx + 1)..len {
                let Some(st) = self.layout.states[idx] else {
                    continue;
                };
                match ops[idx].step {
                    Step::Named(dst, obj, ic, length) => {
                        named_src[usize::from(dst)] = if let Some(Held {
                            kind: Kind::Object(object),
                            ..
                        }) = st[usize::from(obj)]
                        {
                            let inp = self.layout.find(Source::Named {
                                object,
                                code: 0,
                                ic,
                                length,
                            });
                            (Some(inp) != bound_src.0
                                && self.layout.inputs[inp].kind == Kind::Int
                                && self.inputs[inp].is_some())
                            .then_some(inp)
                        } else {
                            None
                        };
                    }
                    Step::Move(dst, src) => {
                        named_src[usize::from(dst)] = named_src[usize::from(src)];
                    }
                    Step::Binary(dst, lhs, rhs, Binary::Add | Binary::Sub) => {
                        if let Some(inp) =
                            named_src[usize::from(lhs)].or(named_src[usize::from(rhs)])
                        {
                            found = Some(inp);
                            break;
                        }
                        named_src[usize::from(dst)] = None;
                    }
                    Step::Push(reg) => {
                        if let Some(inp) = named_src[usize::from(reg)] {
                            found = Some(inp);
                            break;
                        }
                    }
                    step => {
                        let mut w = step.effects().1;
                        while w != 0 {
                            let r = w.trailing_zeros() as usize;
                            named_src[r] = None;
                            w &= w - 1;
                        }
                    }
                }
            }
            found
        };

        // Forward dataflow over `(cmp_idx + 1)..len` to compute sound `LinExpr`s.
        let mut states: Vec<Option<(LinRegs, LinOps)>> = vec![None; len];
        let mut init_regs: LinRegs = [None; MAX_REGISTERS];
        init_regs[iv] = Some(LinExpr {
            iv: 1,
            bound: 0,
            aux: 0,
            off: 0,
        });
        if let (None, Some(reg)) = bound_src {
            init_regs[reg] = Some(LinExpr {
                iv: 0,
                bound: 1,
                aux: 0,
                off: 0,
            });
        }
        states[cmp_idx + 1] = Some((init_regs, LinOps::new()));

        let mut aux_used_in_arith = false;
        let mut changed = true;
        while changed {
            changed = false;
            for idx in (cmp_idx + 1)..len {
                let Some((mut lregs, mut lops)) = states[idx].clone() else {
                    continue;
                };
                let Some(st) = self.layout.states[idx] else {
                    continue;
                };
                let op = &ops[idx];
                match op.step {
                    Step::Constant(dst, Kind::Int, bits) => {
                        let c = i64::from(bits as i32);
                        lregs[usize::from(dst)] = (c.abs() <= 64).then_some(LinExpr {
                            iv: 0,
                            bound: 0,
                            aux: 0,
                            off: c,
                        });
                    }
                    Step::Move(dst, src) => {
                        lregs[usize::from(dst)] = lregs[usize::from(src)];
                    }
                    Step::Named(dst, obj, ic, length) => {
                        lregs[usize::from(dst)] = if let Some(Held {
                            kind: Kind::Object(object),
                            ..
                        }) = st[usize::from(obj)]
                        {
                            let inp = self.layout.find(Source::Named {
                                object,
                                code: 0,
                                ic,
                                length,
                            });
                            if bound_src == (Some(inp), None) {
                                Some(LinExpr {
                                    iv: 0,
                                    bound: 1,
                                    aux: 0,
                                    off: 0,
                                })
                            } else if aux_inp == Some(inp) {
                                Some(LinExpr {
                                    iv: 0,
                                    bound: 0,
                                    aux: 1,
                                    off: 0,
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    }
                    Step::Hoisted(dst, source) => {
                        let inp = self.layout.find(source);
                        lregs[usize::from(dst)] = if bound_src == (Some(inp), None) {
                            Some(LinExpr {
                                iv: 0,
                                bound: 1,
                                aux: 0,
                                off: 0,
                            })
                        } else if aux_inp == Some(inp) {
                            Some(LinExpr {
                                iv: 0,
                                bound: 0,
                                aux: 1,
                                off: 0,
                            })
                        } else {
                            None
                        };
                    }
                    Step::Binary(dst, lhs, rhs, Binary::Add) => {
                        lregs[usize::from(dst)] =
                            match (lregs[usize::from(lhs)], lregs[usize::from(rhs)]) {
                                (Some(a), Some(b)) => {
                                    if a.aux != 0 || b.aux != 0 {
                                        aux_used_in_arith = true;
                                    }
                                    a.add(b)
                                }
                                _ => None,
                            };
                    }
                    Step::Binary(dst, lhs, rhs, Binary::Sub) => {
                        lregs[usize::from(dst)] =
                            match (lregs[usize::from(lhs)], lregs[usize::from(rhs)]) {
                                (Some(a), Some(b)) => {
                                    if a.aux != 0 || b.aux != 0 {
                                        aux_used_in_arith = true;
                                    }
                                    a.sub(b)
                                }
                                _ => None,
                            };
                    }
                    Step::Binary(dst, lhs, rhs, Binary::Mul) => {
                        lregs[usize::from(dst)] =
                            match (lregs[usize::from(lhs)], lregs[usize::from(rhs)]) {
                                (Some(a), Some(b)) if a.iv == 0 && a.bound == 0 && a.aux == 0 => {
                                    b.scale(a.off)
                                }
                                (Some(a), Some(b)) if b.iv == 0 && b.bound == 0 && b.aux == 0 => {
                                    a.scale(b.off)
                                }
                                _ => None,
                            };
                    }
                    Step::Update(dst, src, delta) => {
                        lregs[usize::from(dst)] =
                            lregs[usize::from(src)].and_then(|e| e.add_const(i64::from(delta)));
                    }
                    Step::Push(reg) => {
                        if !lops.is_full() {
                            lops.push(lregs[usize::from(reg)]);
                        }
                    }
                    Step::Pop(dst) => {
                        let popped = lops.pop().flatten();
                        if let Some(d) = dst {
                            lregs[usize::from(d)] = popped;
                        }
                    }
                    Step::Call(argc) => {
                        let pop_n = usize::from(argc) + 2;
                        if lops.len() >= pop_n {
                            lops.truncate(lops.len() - pop_n);
                        } else {
                            lops.clear();
                        }
                        if !lops.is_full() {
                            lops.push(None);
                        }
                    }
                    step => {
                        let mut w = step.effects().1;
                        while w != 0 {
                            let r = w.trailing_zeros() as usize;
                            lregs[r] = None;
                            w &= w - 1;
                        }
                    }
                }

                for target in std::iter::once(op.next).chain(op.branch) {
                    let Target::Inside(t) = target else {
                        continue;
                    };
                    if t <= cmp_idx {
                        continue;
                    }
                    match &mut states[t] {
                        None => {
                            states[t] = Some((lregs, lops.clone()));
                            changed = true;
                        }
                        Some((dst_regs, dst_ops)) => {
                            for (dr, sr) in dst_regs.iter_mut().zip(lregs.iter()) {
                                if *dr != *sr && dr.is_some() {
                                    *dr = None;
                                    changed = true;
                                }
                            }
                            if dst_ops.len() == lops.len() {
                                for (do_, so) in dst_ops.iter_mut().zip(lops.iter()) {
                                    if *do_ != *so && do_.is_some() {
                                        *do_ = None;
                                        changed = true;
                                    }
                                }
                            } else {
                                for do_ in dst_ops.iter_mut() {
                                    if do_.is_some() {
                                        *do_ = None;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // When the loop appends to any dense array, another view written in the
        // outer loop or an inlined callee may alias that growing array (e.g.
        // `r` in `bnpMultiplyTo` passed as `c` into `am3`), so its prologue
        // length can be smaller than its final length. Only hoist bounds for
        // non-written (read-only) arrays when any appendable array exists.
        let mut no_hoist_arrays = self.appendable_arrays;
        if self.appendable_arrays != 0 {
            for (idx, op) in ops.iter().enumerate() {
                if let Step::Store(obj, _, _) = op.step
                    && let Some(st) = self.layout.states[idx]
                {
                    let (arr, _) = self.layout.element_of(&st, obj);
                    no_hoist_arrays |= 1_u64 << arr;
                }
            }
            for call in self.layout.inlined_calls.values() {
                for (ci, cop) in call.plan.operations.iter().enumerate() {
                    if let CalleeStep::Loop(Step::Store(obj, _, _)) = cop.step
                        && let Some(st) = call.states[ci]
                    {
                        let (arr, _) = self.layout.element_of(&st, obj);
                        no_hoist_arrays |= 1_u64 << arr;
                    }
                }
            }
        }

        // Collect required `(b_mult, a_mult, adj)` upper bounds per non-appendable array.
        let mut array_reqs: Vec<Vec<(i64, i64, i64)>> = vec![Vec::new(); self.layout.arrays.len()];
        let mut aux_used = aux_used_in_arith;
        let mut add_req = |arr: usize, b_mult: i64, a_mult: i64, adj: i64| {
            let list = &mut array_reqs[arr];
            if list.iter().any(|&(mb, ma, a)| {
                mb >= b_mult && ma >= a_mult && (mb - b_mult) * sub_eff + a >= adj
            }) {
                return;
            }
            list.retain(|&(mb, ma, a)| {
                !(b_mult >= mb && a_mult >= ma && (b_mult - mb) * sub_eff + adj >= a)
            });
            list.push((b_mult, a_mult, adj));
        };

        let mut outer_proven_ops = vec![false; len];
        for idx in (cmp_idx + 1)..len {
            let Some((ref lregs, _)) = states[idx] else {
                continue;
            };
            let Some(st) = self.layout.states[idx] else {
                continue;
            };
            let (Step::Load(_, obj, key, _) | Step::Store(obj, key, _)) = ops[idx].step else {
                continue;
            };
            if !matches!(st[usize::from(key)], Some(h) if h.kind == Kind::Int) {
                continue;
            }
            let (arr, _) = self.layout.element_of(&st, obj);
            if no_hoist_arrays & (1_u64 << arr) != 0 {
                continue;
            }
            let Some(expr) = lregs[usize::from(key)] else {
                continue;
            };
            if expr.min_at(sub_eff).is_some_and(|m| m >= 0)
                && let Some((b_mult, a_mult, adj)) = expr.max_bound(sub_eff)
                && (1..=2).contains(&(b_mult + a_mult))
                && adj.abs() <= 64
            {
                add_req(arr, b_mult, a_mult, adj);
                outer_proven_ops[idx] = true;
            }
        }

        // Analyze inlined callees' preheaders for hoisted spans, positive trips,
        // and bounded trip counts for preemption hoisting.
        let mut callee_proven_spans: FxHashMap<usize, u64> = FxHashMap::default();
        let mut callee_proven_positive: FxHashMap<usize, bool> = FxHashMap::default();
        let mut all_calls_bounded = true;
        let mut call_trips_bound_sum = 0_i64;
        let mut call_trips_aux_sum = 0_i64;
        let mut call_trips_const_sum = 0_i64;

        for (&outer_idx, call) in &self.layout.inlined_calls {
            let Some((_, ref lops)) = states[outer_idx] else {
                all_calls_bounded = false;
                continue;
            };
            let arg_count = usize::from(call.argc);
            if lops.len() < arg_count + 2 {
                all_calls_bounded = false;
                continue;
            }
            let base = lops.len() - (arg_count + 2);
            let (first_loop_header, _, _) = Self::compute_callee_reg_analysis(&call.plan);
            let Some((bounds, _)) = Bounds::for_callee(call, first_loop_header, self.layout) else {
                all_calls_bounded = false;
                continue;
            };
            let zero_trip_ok = bounds.before_test_pure
                && bounds.exit_target.is_some_and(|target| {
                    bounds.before_test_writes & call.plan.operations[target].live == 0
                });
            let straight_preheader = (0..first_loop_header).all(|ci| {
                let cop = &call.plan.operations[ci];
                cop.branch.is_none() && cop.next == Some(ci + 1)
            });
            if !straight_preheader {
                all_calls_bounded = false;
                continue;
            }
            let mut cregs: LinRegs = [None; MAX_REGISTERS];
            let mut cacc: Option<LinExpr> = None;
            for ci in 0..first_loop_header {
                let cop = &call.plan.operations[ci];
                match cop.step {
                    CalleeStep::GetArgument(dst, arg_idx) => {
                        cregs[usize::from(dst)] =
                            lops.get(base + 2 + usize::from(arg_idx)).copied().flatten();
                    }
                    CalleeStep::SetAccumulator(src) => {
                        cacc = cregs[usize::from(src)];
                    }
                    CalleeStep::FromAccumulator(dst) => {
                        cregs[usize::from(dst)] = cacc;
                    }
                    CalleeStep::CheckReturn | CalleeStep::Return => {}
                    CalleeStep::Loop(Step::Constant(dst, Kind::Int, bits)) => {
                        let c = i64::from(bits as i32);
                        cregs[usize::from(dst)] = (c.abs() <= 64).then_some(LinExpr {
                            iv: 0,
                            bound: 0,
                            aux: 0,
                            off: c,
                        });
                    }
                    CalleeStep::Loop(Step::Move(dst, src)) => {
                        cregs[usize::from(dst)] = cregs[usize::from(src)];
                    }
                    CalleeStep::Loop(Step::Binary(dst, lhs, rhs, Binary::Add)) => {
                        cregs[usize::from(dst)] =
                            match (cregs[usize::from(lhs)], cregs[usize::from(rhs)]) {
                                (Some(a), Some(b)) => a.add(b),
                                _ => None,
                            };
                    }
                    CalleeStep::Loop(Step::Binary(dst, lhs, rhs, Binary::Sub)) => {
                        cregs[usize::from(dst)] =
                            match (cregs[usize::from(lhs)], cregs[usize::from(rhs)]) {
                                (Some(a), Some(b)) => a.sub(b),
                                _ => None,
                            };
                    }
                    CalleeStep::Loop(Step::Binary(dst, lhs, rhs, Binary::Mul)) => {
                        cregs[usize::from(dst)] =
                            match (cregs[usize::from(lhs)], cregs[usize::from(rhs)]) {
                                (Some(a), Some(b)) if a.iv == 0 && a.bound == 0 && a.aux == 0 => {
                                    b.scale(a.off)
                                }
                                (Some(a), Some(b)) if b.iv == 0 && b.bound == 0 && b.aux == 0 => {
                                    a.scale(b.off)
                                }
                                _ => None,
                            };
                    }
                    CalleeStep::Loop(Step::Update(dst, src, delta)) => {
                        cregs[usize::from(dst)] =
                            cregs[usize::from(src)].and_then(|e| e.add_const(i64::from(delta)));
                    }
                    CalleeStep::Loop(step) => {
                        let mut w = step.effects().1;
                        while w != 0 {
                            let r = w.trailing_zeros() as usize;
                            cregs[r] = None;
                            w &= w - 1;
                        }
                    }
                }
            }

            let eval_base = |b: Base| -> Option<LinExpr> {
                match b {
                    Base::Zero => Some(LinExpr {
                        iv: 0,
                        bound: 0,
                        aux: 0,
                        off: 0,
                    }),
                    Base::Register(r) => cregs[usize::from(r)],
                    Base::Input(i) => {
                        let idx = usize::from(i);
                        if bound_src == (Some(idx), None) {
                            Some(LinExpr {
                                iv: 0,
                                bound: 1,
                                aux: 0,
                                off: 0,
                            })
                        } else if aux_inp == Some(idx) {
                            Some(LinExpr {
                                iv: 0,
                                bound: 0,
                                aux: 1,
                                off: 0,
                            })
                        } else {
                            None
                        }
                    }
                }
            };
            let eval_sum = |b: Base, s: Base, sign: i8| -> Option<LinExpr> {
                let bv = eval_base(b)?;
                if s == Base::Zero || sign == 0 {
                    return Some(bv);
                }
                let sv = eval_base(s)?;
                if sign > 0 { bv.add(sv) } else { bv.sub(sv) }
            };
            let eval_affine = |a: Affine| -> Option<LinExpr> {
                eval_sum(a.base, a.shift, a.shift_sign)?.add_const(a.offset)
            };

            let trips_expr = eval_affine(bounds.upper)
                .and_then(|u| u.sub(eval_affine(bounds.lower)?))
                .and_then(|d| d.add_const(i64::from(bounds.inclusive)));

            if zero_trip_ok
                && let Some(t) = trips_expr
                && t.min_at(sub_eff).is_some_and(|m| m >= 1)
            {
                if t.aux != 0 {
                    aux_used = true;
                }
                callee_proven_positive.insert(outer_idx, true);
            }

            if zero_trip_ok
                && let Some(t) = trips_expr
                && let Some((c_b, c_a, c_adj)) = t.max_bound(sub_eff)
                && c_b + c_a <= 2
            {
                if c_a != 0 {
                    aux_used = true;
                }
                call_trips_bound_sum += c_b;
                call_trips_aux_sum += c_a;
                call_trips_const_sum += c_adj.max(0);
            } else {
                all_calls_bounded = false;
            }

            let mut mask = 0_u64;
            for (span_idx, span) in bounds.spans.iter().enumerate() {
                if span_idx >= 64 {
                    break;
                }
                let Some(arr) = span.array else {
                    continue;
                };
                if no_hoist_arrays & (1_u64 << arr) != 0 {
                    continue;
                }
                let Some(base_expr) = eval_sum(span.base, span.shift, span.shift_sign) else {
                    continue;
                };
                let (lo_expr, hi_expr) = if span.stride == 0 {
                    (
                        base_expr.add_const(span.min_offset),
                        base_expr.add_const(span.max_offset),
                    )
                } else {
                    let Some(t) = trips_expr else {
                        continue;
                    };
                    let Some(ext) = t.add_const(i64::from(span.before_test) - 1) else {
                        continue;
                    };
                    if span.stride > 0 {
                        (
                            base_expr.add_const(span.min_offset),
                            base_expr
                                .add_const(span.max_offset)
                                .and_then(|e| e.add(ext)),
                        )
                    } else {
                        (
                            base_expr
                                .add_const(span.min_offset)
                                .and_then(|e| e.sub(ext)),
                            base_expr.add_const(span.max_offset),
                        )
                    }
                };
                let (Some(lo), Some(hi)) = (lo_expr, hi_expr) else {
                    continue;
                };
                if lo.min_at(sub_eff).is_some_and(|m| m >= 0)
                    && let Some((b_mult, a_mult, adj)) = hi.max_bound(sub_eff)
                    && (1..=2).contains(&(b_mult + a_mult))
                    && adj.abs() <= 64
                {
                    add_req(arr, b_mult, a_mult, adj);
                    mask |= 1_u64 << span_idx;
                }
            }
            if mask != 0 {
                callee_proven_spans.insert(outer_idx, mask);
            }
        }

        // Guard `aux_val` to `[0, MAX_SAFE]` only when `aux_inp` actually contributed
        // to proven bounds/arithmetic so unrelated named properties never cause bailouts.
        aux_used |= array_reqs.iter().flatten().any(|&(_, ma, _)| ma != 0);
        let aux_val_and_64 = if aux_used
            && let Some(inp) = aux_inp
            && let Some(aux_val) = self.inputs[inp]
        {
            let aux_bad =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThan, aux_val, MAX_SAFE);
            self.guard_fast(aux_bad, miss);
            self.ssa_ranges.insert(aux_val, safe_bound_range);
            let aux_64 = self.builder.ins().sextend(types::I64, aux_val);
            Some((aux_val, aux_64))
        } else {
            None
        };

        // Emit prologue array-bounds guards (only active when the loop runs >= 1 trip).
        let bound_64 = self.builder.ins().sextend(types::I64, bound_val);
        let iv_init_64 = self.builder.ins().sextend(types::I64, iv_init);
        let upper_64 = if sub_const == 0 {
            bound_64
        } else {
            self.builder.ins().iadd_imm(bound_64, -sub_const)
        };
        let runs_cc = if strict_lt {
            IntCC::SignedLessThan
        } else {
            IntCC::SignedLessThanOrEqual
        };
        let runs = self.builder.ins().icmp(runs_cc, iv_init_64, upper_64);

        let mut any_array_oob: Option<Value> = None;
        for (arr, reqs) in array_reqs.iter().enumerate() {
            if reqs.is_empty() {
                continue;
            }
            let (_, arr_len) = self.views[arr];
            for &(b_mult, a_mult, adj) in reqs {
                let mut max_idx = match b_mult {
                    0 => None,
                    1 => Some(bound_64),
                    2 => Some(self.builder.ins().ishl_imm(bound_64, 1)),
                    _ => unreachable!("b_mult checked in 0..=2"),
                };
                if a_mult > 0 {
                    let aux_64 = aux_val_and_64.expect("aux_64 when a_mult > 0").1;
                    let a_term = match a_mult {
                        1 => aux_64,
                        2 => self.builder.ins().ishl_imm(aux_64, 1),
                        _ => unreachable!("a_mult checked in 0..=2"),
                    };
                    max_idx = Some(match max_idx {
                        Some(prev) => self.builder.ins().iadd(prev, a_term),
                        None => a_term,
                    });
                }
                let mut max_idx = max_idx.expect("b_mult + a_mult >= 1");
                if adj != 0 {
                    max_idx = self.builder.ins().iadd_imm(max_idx, adj);
                }
                // Signed comparison handles empty 0-trip spans (e.g. `A == 0 => max_idx = -1`)
                // without spurious bailout while catching all `max_idx >= arr_len >= 0`.
                let oob =
                    self.builder
                        .ins()
                        .icmp(IntCC::SignedGreaterThanOrEqual, max_idx, arr_len);
                any_array_oob = Some(match any_array_oob {
                    Some(prev) => self.builder.ins().bor(prev, oob),
                    None => oob,
                });
            }
        }
        if let Some(oob) = any_array_oob {
            let bad = self.builder.ins().band(runs, oob);
            self.guard_fast(bad, miss);
        }

        self.outer_proven_ops = outer_proven_ops;
        self.callee_proven_spans = callee_proven_spans;
        self.callee_proven_positive = callee_proven_positive;

        // If every inner loop has a proven per-outer-iter bound and every inlined
        // callee has a bounded trip count, verify the total iteration budget once
        // in `prologue_fast` so per-iteration preemption checks can be elided.
        let iter_indices: ArrayVec<usize, 4> = ops
            .iter()
            .enumerate()
            .filter_map(|(i, op)| matches!(op.step, Step::Iteration).then_some(i))
            .take(4)
            .collect();
        let inner_bound_arr: Option<usize> = if iter_indices.len() == 2 && iter_indices[1] > cmp_idx
        {
            self.find_bounded_inner_while_array(cmp_idx, iter_indices[0], iter_indices[1])
        } else {
            None
        };
        let iter_budget_ok = iter_indices.len() == 1 || inner_bound_arr.is_some();
        if iter_budget_ok
            && all_calls_bounded
            && !self.layout.inlined_calls.is_empty()
            && call_trips_bound_sum + call_trips_aux_sum <= 4
        {
            if call_trips_bound_sum > 0 || call_trips_aux_sum > 0 || inner_bound_arr.is_some() {
                let huge_b =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::UnsignedGreaterThan, bound_val, 0x0010_0000);
                let bad_huge = self.builder.ins().band(runs, huge_b);
                self.guard_fast(bad_huge, miss);
            }
            if call_trips_aux_sum > 0 {
                let aux_val = aux_val_and_64
                    .expect("aux_val when call_trips_aux_sum > 0")
                    .0;
                let huge_a =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::UnsignedGreaterThan, aux_val, 0x0010_0000);
                let bad_huge = self.builder.ins().band(runs, huge_a);
                self.guard_fast(bad_huge, miss);
            }
            if let Some(inner_arr) = inner_bound_arr {
                let inner_len = self.views[inner_arr].1;
                let huge_inner =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::UnsignedGreaterThan, inner_len, 0x0010_0000);
                let bad_huge = self.builder.ins().band(runs, huge_inner);
                self.guard_fast(bad_huge, miss);
            }

            let raw_outer_trips = self.builder.ins().isub(upper_64, iv_init_64);
            let outer_trips = if strict_lt {
                raw_outer_trips
            } else {
                self.builder.ins().iadd_imm(raw_outer_trips, 1)
            };
            let const_per_iter =
                1 + call_trips_const_sum + if inner_bound_arr.is_some() { 2 } else { 0 };
            let mut per_iter = self.builder.ins().iconst(types::I64, const_per_iter);
            if call_trips_bound_sum > 0 {
                let scaled = match call_trips_bound_sum {
                    1 => bound_64,
                    2 => self.builder.ins().ishl_imm(bound_64, 1),
                    k => self.builder.ins().imul_imm(bound_64, k),
                };
                per_iter = self.builder.ins().iadd(per_iter, scaled);
            }
            if call_trips_aux_sum > 0 {
                let aux_64 = aux_val_and_64
                    .expect("aux_64 when call_trips_aux_sum > 0")
                    .1;
                let scaled = match call_trips_aux_sum {
                    1 => aux_64,
                    2 => self.builder.ins().ishl_imm(aux_64, 1),
                    k => self.builder.ins().imul_imm(aux_64, k),
                };
                per_iter = self.builder.ins().iadd(per_iter, scaled);
            }
            if let Some(inner_arr) = inner_bound_arr {
                let inner_len = self.views[inner_arr].1;
                per_iter = self.builder.ins().iadd(per_iter, inner_len);
            }
            let raw_needed = self.builder.ins().imul(outer_trips, per_iter);
            let zero64 = self.builder.ins().iconst(types::I64, 0);
            let needed = self.builder.ins().select(runs, raw_needed, zero64);

            let remaining = self.builder.use_var(self.remaining);
            let preempts =
                self.builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, needed, remaining);
            let refill_block = self.builder.create_block();
            let after_preempt = self.builder.create_block();
            self.builder.set_cold_block(refill_block);
            self.builder
                .ins()
                .brif(preempts, refill_block, &[], after_preempt, &[]);
            self.builder.seal_block(refill_block);

            self.builder.switch_to_block(refill_block);
            let new_limit = self
                .emit_fast_preemption_refill(remaining, miss)
                .expect("fast mode refill");
            let still_too_big =
                self.builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, needed, new_limit);
            self.builder
                .ins()
                .brif(still_too_big, miss, &[], after_preempt, &[]);

            self.builder.seal_block(after_preempt);
            self.builder.switch_to_block(after_preempt);
            self.outer_preemption_budgeted = true;
        }
    }

    /// Check whether a single inner `Step::Iteration` at `inner_iter_idx` is
    /// bounded per outer iteration by the length of a non-appendable dense
    /// array (e.g. carry propagation `while (x[j] >= DV) { x[j] -= DV; x[++j]++; }`).
    ///
    /// Returns `Some(arr)` when every cycle through `inner_iter_idx` (staying
    /// inside `(cmp_idx + 1)..ops.len()`) contains no calls, strictly increments
    /// an `Int` register `r` by `+1`, and accesses `arr[r + c]` (`c in 0..=1`).
    fn find_bounded_inner_while_array(
        &self,
        cmp_idx: usize,
        outer_iter_idx: usize,
        inner_iter_idx: usize,
    ) -> Option<usize> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum InnerVal {
            Base(i64),
            Const(i64),
        }
        type InnerState = ([Option<InnerVal>; MAX_REGISTERS], bool);

        let ops = &self.site.operations;
        let len = ops.len();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); len];
        for (i, op) in ops.iter().enumerate() {
            if i <= cmp_idx {
                continue;
            }
            for target in std::iter::once(op.next).chain(op.branch) {
                if let Target::Inside(t) = target
                    && t > cmp_idx
                {
                    preds[t].push(i);
                }
            }
        }

        // Compute the strongly connected component containing `inner_iter_idx`
        // restricted to `(cmp_idx + 1)..len`.
        let mut fwd = vec![false; len];
        let mut stack = vec![inner_iter_idx];
        fwd[inner_iter_idx] = true;
        while let Some(u) = stack.pop() {
            let op = &ops[u];
            for target in std::iter::once(op.next).chain(op.branch) {
                if let Target::Inside(t) = target
                    && t > cmp_idx
                    && !fwd[t]
                {
                    fwd[t] = true;
                    stack.push(t);
                }
            }
        }
        let mut bwd = vec![false; len];
        stack.push(inner_iter_idx);
        bwd[inner_iter_idx] = true;
        while let Some(u) = stack.pop() {
            for &p in &preds[u] {
                if p > cmp_idx && !bwd[p] {
                    bwd[p] = true;
                    stack.push(p);
                }
            }
        }
        let in_inner: Vec<bool> = (0..len).map(|i| fwd[i] && bwd[i]).collect();
        if in_inner[outer_iter_idx] {
            return None;
        }

        // Reject if any inner node contains a call or if there is any other
        // backedge inside `(cmp_idx + 1)..len` outside `in_inner`.
        for (i, op) in ops.iter().enumerate() {
            if i <= cmp_idx {
                continue;
            }
            if in_inner[i] && matches!(op.step, Step::Call(_)) {
                return None;
            }
            for target in std::iter::once(op.next).chain(op.branch) {
                if let Target::Inside(t) = target
                    && t > cmp_idx
                    && t <= i
                    && !(in_inner[i] && in_inner[t])
                {
                    return None;
                }
            }
        }

        // Collect candidate `(reg, arr)` pairs: every non-appendable array
        // accessed in `in_inner` paired with every register that is `Kind::Int`
        // at `inner_iter_idx` and written inside `in_inner` (handles temp-register
        // copies like `Move(tmp, j); Load(_, x, tmp)` in carry-propagation loops).
        let mut inner_arrays: ArrayVec<usize, MAX_ARRAYS> = ArrayVec::new();
        let mut inner_writes = 0_u64;
        for (i, op) in ops.iter().enumerate() {
            if !in_inner[i] {
                continue;
            }
            inner_writes |= op.step.effects().1;
            let Some(st) = self.layout.states[i] else {
                continue;
            };
            let (Step::Load(_, obj, _, _) | Step::Store(obj, _, _)) = op.step else {
                continue;
            };
            let (arr, _) = self.layout.element_of(&st, obj);
            if self.appendable_arrays & (1_u64 << arr) != 0 {
                continue;
            }
            if !inner_arrays.contains(&arr) {
                inner_arrays.push(arr);
            }
        }
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        if let Some(iter_st) = self.layout.states[inner_iter_idx] {
            for (r, held) in iter_st.iter().enumerate() {
                if inner_writes & bit(r) == 0 {
                    continue;
                }
                if !matches!(held, Some(h) if h.kind == Kind::Int) {
                    continue;
                }
                for &arr in &inner_arrays {
                    candidates.push((r, arr));
                }
            }
        }

        'cand: for (cand_reg, arr) in candidates {
            let mut node_states: Vec<Option<InnerState>> = vec![None; len];
            let mut init_vals: [Option<InnerVal>; MAX_REGISTERS] = [None; MAX_REGISTERS];
            init_vals[cand_reg] = Some(InnerVal::Base(0));
            node_states[inner_iter_idx] = Some((init_vals, false));

            let mut saw_backedge = false;
            let mut changed = true;
            while changed {
                changed = false;
                for i in (cmp_idx + 1)..len {
                    if !in_inner[i] {
                        continue;
                    }
                    let Some((mut vals, mut checked)) = node_states[i] else {
                        continue;
                    };
                    let Some(st) = self.layout.states[i] else {
                        continue;
                    };
                    let op = &ops[i];
                    if let Step::Load(_, obj, key, _) | Step::Store(obj, key, _) = op.step {
                        let (op_arr, _) = self.layout.element_of(&st, obj);
                        if op_arr == arr
                            && matches!(st[usize::from(key)], Some(h) if h.kind == Kind::Int)
                            && matches!(vals[usize::from(key)], Some(InnerVal::Base(d)) if (0..=1).contains(&d))
                        {
                            checked = true;
                        }
                    }
                    match op.step {
                        Step::Constant(dst, Kind::Int, bits) => {
                            let c = i64::from(bits as i32);
                            vals[usize::from(dst)] = (c.abs() <= 16).then_some(InnerVal::Const(c));
                        }
                        Step::Move(dst, src) => {
                            vals[usize::from(dst)] = vals[usize::from(src)];
                        }
                        Step::Update(dst, src, delta) => {
                            vals[usize::from(dst)] = if matches!(
                                st[usize::from(src)],
                                Some(h) if h.kind == Kind::Int
                            ) {
                                match vals[usize::from(src)] {
                                    Some(InnerVal::Base(d)) => {
                                        let nd = d + i64::from(delta);
                                        (nd.abs() <= 16).then_some(InnerVal::Base(nd))
                                    }
                                    Some(InnerVal::Const(c)) => {
                                        let nc = c + i64::from(delta);
                                        (nc.abs() <= 16).then_some(InnerVal::Const(nc))
                                    }
                                    None => None,
                                }
                            } else {
                                None
                            };
                        }
                        Step::Binary(dst, lhs, rhs, Binary::Add) => {
                            vals[usize::from(dst)] = if matches!(
                                (st[usize::from(lhs)], st[usize::from(rhs)]),
                                (Some(a), Some(b)) if a.kind == Kind::Int && b.kind == Kind::Int
                            ) {
                                match (vals[usize::from(lhs)], vals[usize::from(rhs)]) {
                                    (Some(InnerVal::Base(d)), Some(InnerVal::Const(c)))
                                    | (Some(InnerVal::Const(c)), Some(InnerVal::Base(d)))
                                        if (d + c).abs() <= 16 =>
                                    {
                                        Some(InnerVal::Base(d + c))
                                    }
                                    (Some(InnerVal::Const(a)), Some(InnerVal::Const(b)))
                                        if (a + b).abs() <= 16 =>
                                    {
                                        Some(InnerVal::Const(a + b))
                                    }
                                    _ => None,
                                }
                            } else {
                                None
                            };
                        }
                        Step::Binary(dst, lhs, rhs, Binary::Sub) => {
                            vals[usize::from(dst)] = if matches!(
                                (st[usize::from(lhs)], st[usize::from(rhs)]),
                                (Some(a), Some(b)) if a.kind == Kind::Int && b.kind == Kind::Int
                            ) {
                                match (vals[usize::from(lhs)], vals[usize::from(rhs)]) {
                                    (Some(InnerVal::Base(d)), Some(InnerVal::Const(c)))
                                        if (d - c).abs() <= 16 =>
                                    {
                                        Some(InnerVal::Base(d - c))
                                    }
                                    (Some(InnerVal::Const(a)), Some(InnerVal::Const(b)))
                                        if (a - b).abs() <= 16 =>
                                    {
                                        Some(InnerVal::Const(a - b))
                                    }
                                    _ => None,
                                }
                            } else {
                                None
                            };
                        }
                        step => {
                            let mut w = step.effects().1;
                            while w != 0 {
                                let r = w.trailing_zeros() as usize;
                                vals[r] = None;
                                w &= w - 1;
                            }
                        }
                    }

                    for target in std::iter::once(op.next).chain(op.branch) {
                        let Target::Inside(t) = target else {
                            continue;
                        };
                        if !in_inner[t] {
                            continue;
                        }
                        if t == inner_iter_idx {
                            saw_backedge = true;
                            if vals[cand_reg] != Some(InnerVal::Base(1)) || !checked {
                                continue 'cand;
                            }
                            continue;
                        }
                        match &mut node_states[t] {
                            None => {
                                node_states[t] = Some((vals, checked));
                                changed = true;
                            }
                            Some((dst_vals, dst_checked)) => {
                                for (dv, sv) in dst_vals.iter_mut().zip(vals.iter()) {
                                    if *dv != *sv && dv.is_some() {
                                        *dv = None;
                                        changed = true;
                                    }
                                }
                                if *dst_checked && !checked {
                                    *dst_checked = false;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
            if saw_backedge {
                return Some(arr);
            }
        }
        None
    }

    fn init_wide_mac_dirty(&mut self) {
        if !matches!(self.mode, Mode::Fast { .. }) || self.layout.inlined_calls.is_empty() {
            return;
        }
        let mut mac_shift: Option<u8> = None;
        let mut mac_arrays: Vec<usize> = Vec::new();
        for call in self.layout.inlined_calls.values() {
            let (first_loop_header, _, _) = Self::compute_callee_reg_analysis(&call.plan);
            let qualified =
                Bounds::for_callee(call, first_loop_header, self.layout).and_then(|(bounds, _)| {
                    let zero_trip_ok = bounds.before_test_pure
                        && bounds.exit_target.is_some_and(|target| {
                            bounds.before_test_writes & call.plan.operations[target].live == 0
                        });
                    if zero_trip_ok { bounds.wide_mac } else { None }
                });
            if let Some(mac) = qualified {
                if !(1..=15).contains(&mac.shift) {
                    return;
                }
                if let Some(prev) = mac_shift
                    && prev != mac.shift
                {
                    return;
                }
                mac_shift = Some(mac.shift);
                mac_arrays.push(mac.src_array);
                mac_arrays.push(mac.dst_array);
            } else if call
                .plan
                .operations
                .iter()
                .any(|op| matches!(op.step, CalleeStep::Loop(Step::Store(..))))
            {
                return;
            }
        }
        let Some(shift) = mac_shift else {
            return;
        };
        let mut outer_written_i32: Option<usize> = None;
        for (index, op) in self.site.operations.iter().enumerate() {
            if let Step::Store(object, _, _) = op.step
                && let Some(state) = self.layout.states[index]
            {
                let (array, kind) = self.layout.element_of(&state, object);
                if kind == Kind::Int {
                    if let Some(prev) = outer_written_i32
                        && prev != array
                    {
                        return;
                    }
                    outer_written_i32 = Some(array);
                }
            }
        }

        mac_arrays.sort_unstable();
        mac_arrays.dedup();
        if mac_arrays.is_empty() {
            return;
        }

        let dirty_var = self.builder.declare_var(types::I32);
        let neg1 = self.builder.ins().iconst(types::I32, -1);
        self.builder.def_var(dirty_var, neg1);

        let full_mask32 = (1_u64 << (2 * u32::from(shift))) - 1;
        let high_mask32 = u64::from(u32::MAX) ^ full_mask32;
        let high_mask64 = (high_mask32 | (high_mask32 << 32)) as i64;

        let mark_dirty = self.builder.create_block();
        self.builder.set_cold_block(mark_dirty);
        let scan_done = self.builder.create_block();
        let mut scanned_datas: Vec<Value> = Vec::with_capacity(mac_arrays.len());

        for arr_idx in mac_arrays {
            let (data, len) = self.views[arr_idx];
            let next_arr = self.builder.create_block();
            for &prev_data in &scanned_datas {
                let same = self.builder.ins().icmp(IntCC::Equal, data, prev_data);
                self.guard_fast(same, next_arr);
            }
            let too_big = self
                .builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThan, len, 512);
            self.guard_fast(too_big, mark_dirty);

            let zero64 = self.builder.ins().iconst(types::I64, 0);
            let unaligned = MemFlags::new().with_notrap();
            let octs = self.builder.ins().ushr_imm(len, 3);
            let oct_loop = self.builder.create_block();
            self.builder.append_block_param(oct_loop, types::I64);
            self.builder.append_block_param(oct_loop, types::I64);
            self.builder.append_block_param(oct_loop, types::I64);
            let tail4_check = self.builder.create_block();
            self.builder.append_block_param(tail4_check, types::I64);
            self.builder.append_block_param(tail4_check, types::I64);
            let tail4_block = self.builder.create_block();
            let tail2_check = self.builder.create_block();
            self.builder.append_block_param(tail2_check, types::I64);
            self.builder.append_block_param(tail2_check, types::I64);
            let tail2_block = self.builder.create_block();
            let tail1_check = self.builder.create_block();
            self.builder.append_block_param(tail1_check, types::I64);
            self.builder.append_block_param(tail1_check, types::I64);
            let tail1_block = self.builder.create_block();
            let check_block = self.builder.create_block();
            self.builder.append_block_param(check_block, types::I64);

            self.builder.ins().brif(
                octs,
                oct_loop,
                &[data.into(), octs.into(), zero64.into()],
                tail4_check,
                &[data.into(), zero64.into()],
            );

            self.builder.switch_to_block(oct_loop);
            let &[ptr, rem, acc] = self.builder.block_params(oct_loop) else {
                unreachable!();
            };
            let v0 = self.builder.ins().load(types::I64, unaligned, ptr, 0);
            let v1 = self.builder.ins().load(types::I64, unaligned, ptr, 8);
            let v2 = self.builder.ins().load(types::I64, unaligned, ptr, 16);
            let v3 = self.builder.ins().load(types::I64, unaligned, ptr, 24);
            let v01 = self.builder.ins().bor(v0, v1);
            let v23 = self.builder.ins().bor(v2, v3);
            let v0123 = self.builder.ins().bor(v01, v23);
            let acc_next = self.builder.ins().bor(acc, v0123);
            let ptr_next = self.builder.ins().iadd_imm(ptr, 32);
            let rem_next = self.builder.ins().iadd_imm(rem, -1);
            self.builder.ins().brif(
                rem_next,
                oct_loop,
                &[ptr_next.into(), rem_next.into(), acc_next.into()],
                tail4_check,
                &[ptr_next.into(), acc_next.into()],
            );
            self.builder.seal_block(oct_loop);

            self.builder.seal_block(tail4_check);
            self.builder.switch_to_block(tail4_check);
            let &[p4, a4] = self.builder.block_params(tail4_check) else {
                unreachable!();
            };
            let has4 = self.builder.ins().band_imm(len, 4);
            self.builder
                .ins()
                .brif(has4, tail4_block, &[], tail2_check, &[p4.into(), a4.into()]);

            self.builder.seal_block(tail4_block);
            self.builder.switch_to_block(tail4_block);
            let t4_0 = self.builder.ins().load(types::I64, unaligned, p4, 0);
            let t4_1 = self.builder.ins().load(types::I64, unaligned, p4, 8);
            let t4_or = self.builder.ins().bor(t4_0, t4_1);
            let a4_next = self.builder.ins().bor(a4, t4_or);
            let p4_next = self.builder.ins().iadd_imm(p4, 16);
            self.builder
                .ins()
                .jump(tail2_check, &[p4_next.into(), a4_next.into()]);

            self.builder.seal_block(tail2_check);
            self.builder.switch_to_block(tail2_check);
            let &[p2, a2] = self.builder.block_params(tail2_check) else {
                unreachable!();
            };
            let has2 = self.builder.ins().band_imm(len, 2);
            self.builder
                .ins()
                .brif(has2, tail2_block, &[], tail1_check, &[p2.into(), a2.into()]);

            self.builder.seal_block(tail2_block);
            self.builder.switch_to_block(tail2_block);
            let t2_0 = self.builder.ins().load(types::I64, unaligned, p2, 0);
            let a2_next = self.builder.ins().bor(a2, t2_0);
            let p2_next = self.builder.ins().iadd_imm(p2, 8);
            self.builder
                .ins()
                .jump(tail1_check, &[p2_next.into(), a2_next.into()]);

            self.builder.seal_block(tail1_check);
            self.builder.switch_to_block(tail1_check);
            let &[p1, a1] = self.builder.block_params(tail1_check) else {
                unreachable!();
            };
            let has1 = self.builder.ins().band_imm(len, 1);
            self.builder
                .ins()
                .brif(has1, tail1_block, &[], check_block, &[a1.into()]);

            self.builder.seal_block(tail1_block);
            self.builder.switch_to_block(tail1_block);
            let v32 = self.builder.ins().uload32(MemFlags::trusted(), p1, 0);
            let acc_end = self.builder.ins().bor(a1, v32);
            self.builder.ins().jump(check_block, &[acc_end.into()]);

            self.builder.seal_block(check_block);
            self.builder.switch_to_block(check_block);
            let all_or = self.builder.block_params(check_block)[0];
            let dirty_bits = self.builder.ins().band_imm(all_or, high_mask64);
            self.builder
                .ins()
                .brif(dirty_bits, mark_dirty, &[], next_arr, &[]);

            self.builder.seal_block(next_arr);
            self.builder.switch_to_block(next_arr);
            scanned_datas.push(data);
        }

        self.builder.ins().jump(scan_done, &[]);
        self.builder.seal_block(mark_dirty);
        self.builder.switch_to_block(mark_dirty);
        let neg2 = self.builder.ins().iconst(types::I32, -2);
        self.builder.def_var(dirty_var, neg2);
        self.builder.ins().jump(scan_done, &[]);

        self.builder.seal_block(scan_done);
        self.builder.switch_to_block(scan_done);
        self.wide_mac_dirty = Some((dirty_var, shift));
        self.wide_mac_dirty_readonly = outer_written_i32.is_none();
    }

    fn update_wide_mac_dirty(&mut self, key_i32: Value, store_val: Value) {
        if self.callee.is_some() || self.wide_mac_dirty_readonly {
            return;
        }
        let Some((dirty_var, shift)) = self.wide_mac_dirty else {
            return;
        };
        let full_mask = (1_i64 << (2 * i64::from(shift))) - 1;
        let val_range = self.range_of(store_val);
        let d = self.builder.use_var(dirty_var);
        let eq_idx = self.builder.ins().icmp(IntCC::Equal, d, key_i32);
        let neg1 = self.builder.ins().iconst(types::I32, -1);
        let if_clean = self.builder.ins().select(eq_idx, neg1, d);
        if val_range.min >= 0 && val_range.max <= full_mask {
            self.builder.def_var(dirty_var, if_clean);
            return;
        }
        let val_fits_limb =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedLessThanOrEqual, store_val, full_mask);
        let same_or_clean = self.builder.ins().icmp_imm(IntCC::Equal, if_clean, -1);
        let neg2 = self.builder.ins().iconst(types::I32, -2);
        let if_dirty = self.builder.ins().select(same_or_clean, key_i32, neg2);
        let next_d = self.builder.ins().select(val_fits_limb, if_clean, if_dirty);
        self.builder.def_var(dirty_var, next_d);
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

    fn affine_sum(&mut self, base: Base, shift: Base, shift_sign: i8) -> Value {
        let base_val = self.affine_base(base);
        if shift == Base::Zero || shift_sign == 0 {
            return base_val;
        }
        let shift_val = self.affine_base(shift);
        if shift_sign > 0 {
            self.builder.ins().iadd(base_val, shift_val)
        } else {
            self.builder.ins().isub(base_val, shift_val)
        }
    }

    fn affine_value(&mut self, affine: Affine) -> Value {
        let sum = self.affine_sum(affine.base, affine.shift, affine.shift_sign);
        if affine.offset == 0 {
            sum
        } else {
            self.builder.ins().iadd_imm(sum, affine.offset)
        }
    }

    fn base_range_i128(&self, base: Base) -> (i128, i128) {
        match base {
            Base::Zero => (0, 0),
            Base::Register(register) => {
                if let Some(callee) = self.callee.as_ref() {
                    if let Some(range) = callee.pre_loop_ranges[usize::from(register)] {
                        return (i128::from(range.min), i128::from(range.max));
                    }
                } else if let Some(range) = self.outer_reg_ranges[usize::from(register)] {
                    return (i128::from(range.min), i128::from(range.max));
                }
                (i128::from(i32::MIN), i128::from(i32::MAX))
            }
            Base::Input(index) => {
                if let Some(val) = self.inputs[usize::from(index)] {
                    let range = self.range_of(val);
                    (i128::from(range.min), i128::from(range.max))
                } else {
                    (i128::from(i32::MIN), i128::from(i32::MAX))
                }
            }
        }
    }

    fn affine_sum_range_i128(&self, base: Base, shift: Base, shift_sign: i8) -> (i128, i128) {
        let b = self.base_range_i128(base);
        if shift == Base::Zero || shift_sign == 0 {
            return b;
        }
        let s = self.base_range_i128(shift);
        if shift_sign > 0 {
            (b.0 + s.0, b.1 + s.1)
        } else {
            (b.0 - s.1, b.1 - s.0)
        }
    }

    fn guard_loop_bounds(
        &mut self,
        bounds: &Bounds,
        empty_target: Option<Block>,
        fail_target: Block,
        preempt_target: Option<Block>,
        bulk_fill: bool,
    ) -> Value {
        let const_trips = self.const_trips(bounds).filter(|&c| c > 0);
        let trips = if let Some(c) = const_trips {
            self.builder.ins().iconst(types::I64, c)
        } else {
            let upper_const = self.affine_const(bounds.upper);
            let lower_const = self.affine_const(bounds.lower);
            let trips = match (upper_const, lower_const) {
                (Some(u), Some(l)) => self.builder.ins().iconst(
                    types::I64,
                    u.wrapping_sub(l).wrapping_add(i64::from(bounds.inclusive)),
                ),
                (None, Some(l)) => {
                    let extra_offset = bounds
                        .upper
                        .offset
                        .wrapping_sub(l)
                        .wrapping_add(i64::from(bounds.inclusive));
                    let upper = self.affine_sum(
                        bounds.upper.base,
                        bounds.upper.shift,
                        bounds.upper.shift_sign,
                    );
                    if extra_offset == 0 {
                        upper
                    } else {
                        self.builder.ins().iadd_imm(upper, extra_offset)
                    }
                }
                (Some(u), None) => {
                    let extra_offset = u
                        .wrapping_sub(bounds.lower.offset)
                        .wrapping_add(i64::from(bounds.inclusive));
                    let lower = self.affine_sum(
                        bounds.lower.base,
                        bounds.lower.shift,
                        bounds.lower.shift_sign,
                    );
                    let neg = self.builder.ins().ineg(lower);
                    if extra_offset == 0 {
                        neg
                    } else {
                        self.builder.ins().iadd_imm(neg, extra_offset)
                    }
                }
                (None, None) => {
                    let extra_offset = bounds
                        .upper
                        .offset
                        .wrapping_sub(bounds.lower.offset)
                        .wrapping_add(i64::from(bounds.inclusive));
                    let upper = self.affine_sum(
                        bounds.upper.base,
                        bounds.upper.shift,
                        bounds.upper.shift_sign,
                    );
                    let lower = self.affine_sum(
                        bounds.lower.base,
                        bounds.lower.shift,
                        bounds.lower.shift_sign,
                    );
                    let diff = self.builder.ins().isub(upper, lower);
                    if extra_offset == 0 {
                        diff
                    } else {
                        self.builder.ins().iadd_imm(diff, extra_offset)
                    }
                }
            };
            if let Some(empty_target) = empty_target {
                let empty = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::SignedLessThanOrEqual, trips, 0);
                self.guard_fast(empty, empty_target);
            }
            trips
        };
        let skip_preempt = self.callee.is_some() && self.outer_preemption_budgeted;
        if !skip_preempt {
            let remaining = self.builder.use_var(self.remaining);
            let preempts =
                self.builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, trips, remaining);
            if matches!(self.mode, Mode::Fast { .. }) {
                let refill_block = self.builder.create_block();
                let after_preempt = self.builder.create_block();
                self.builder.set_cold_block(refill_block);
                self.builder
                    .ins()
                    .brif(preempts, refill_block, &[], after_preempt, &[]);
                self.builder.seal_block(refill_block);

                self.builder.switch_to_block(refill_block);
                let on_preempt = preempt_target.unwrap_or(fail_target);
                let new_limit = self
                    .emit_fast_preemption_refill(remaining, on_preempt)
                    .expect("fast mode refill");
                let still_too_big =
                    self.builder
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThanOrEqual, trips, new_limit);
                self.builder
                    .ins()
                    .brif(still_too_big, fail_target, &[], after_preempt, &[]);

                self.builder.seal_block(after_preempt);
                self.builder.switch_to_block(after_preempt);
            } else {
                self.guard_fast(preempts, fail_target);
            }
        }

        let proven_span_mask = self
            .callee
            .as_ref()
            .and_then(|c| self.callee_proven_spans.get(&c.outer_index).copied())
            .unwrap_or(0);
        for (span_idx, span) in bounds.spans.iter().enumerate() {
            if bulk_fill && span.array.is_some() {
                continue;
            }
            if span.array.is_some()
                && span_idx < 64
                && (proven_span_mask & (1_u64 << span_idx)) != 0
            {
                continue;
            }
            let span_range = self.affine_sum_range_i128(span.base, span.shift, span.shift_sign);
            let (min_lo, max_hi) = if let Some(c) = const_trips {
                let ext = i128::from(c + i64::from(span.before_test) - 1);
                let min_lo = span_range.0 + i128::from(span.min_offset)
                    - if span.stride < 0 { ext } else { 0 };
                let max_hi = span_range.1
                    + i128::from(span.max_offset)
                    + if span.stride > 0 { ext } else { 0 };
                (min_lo, max_hi)
            } else {
                let min_lo = if span.stride >= 0 {
                    span_range.0 + i128::from(span.min_offset)
                } else if (span.base, span.shift, span.shift_sign)
                    == (
                        bounds.upper.base,
                        bounds.upper.shift,
                        bounds.upper.shift_sign,
                    )
                {
                    let lower_range = self.affine_sum_range_i128(
                        bounds.lower.base,
                        bounds.lower.shift,
                        bounds.lower.shift_sign,
                    );
                    let adj = i128::from(span.min_offset) - i128::from(bounds.upper.offset)
                        + i128::from(bounds.lower.offset)
                        - i128::from(bounds.inclusive)
                        - i128::from(span.before_test)
                        + 1;
                    lower_range.0 + adj
                } else {
                    i128::MIN
                };
                let max_hi = if span.stride <= 0 {
                    span_range.1 + i128::from(span.max_offset)
                } else if (span.base, span.shift, span.shift_sign)
                    == (
                        bounds.lower.base,
                        bounds.lower.shift,
                        bounds.lower.shift_sign,
                    )
                {
                    let upper_range = self.affine_sum_range_i128(
                        bounds.upper.base,
                        bounds.upper.shift,
                        bounds.upper.shift_sign,
                    );
                    let adj = i128::from(span.max_offset) - i128::from(bounds.lower.offset)
                        + i128::from(bounds.upper.offset)
                        + i128::from(bounds.inclusive)
                        + i128::from(span.before_test)
                        - 1;
                    upper_range.1 + adj
                } else {
                    i128::MAX
                };
                (min_lo, max_hi)
            };

            if let Some(array) = span.array {
                let min_eq_max = span.min_offset == span.max_offset
                    && (span.stride == 0 || (const_trips == Some(1) && !span.before_test));
                let need_low = !min_eq_max && min_lo < 0;
                let (_, len) = self.view(array);
                let base = self.affine_sum(span.base, span.shift, span.shift_sign);
                let extent = if span.stride == 0 {
                    None
                } else if let Some(c) = const_trips {
                    Some((c + i64::from(span.before_test) - 1, None))
                } else {
                    let ext_adj = i64::from(span.before_test) - 1;
                    let ext_val = if ext_adj == 0 {
                        trips
                    } else {
                        self.builder.ins().iadd_imm(trips, ext_adj)
                    };
                    Some((0, Some(ext_val)))
                };
                let max = if span.stride > 0 {
                    match extent {
                        Some((c_ext, None)) => {
                            let off = span.max_offset + c_ext;
                            if off == 0 {
                                base
                            } else {
                                self.builder.ins().iadd_imm(base, off)
                            }
                        }
                        Some((_, Some(ext_val))) => {
                            let last = if span.max_offset == 0 {
                                base
                            } else {
                                self.builder.ins().iadd_imm(base, span.max_offset)
                            };
                            self.builder.ins().iadd(last, ext_val)
                        }
                        None => unreachable!(),
                    }
                } else if span.max_offset == 0 {
                    base
                } else {
                    self.builder.ins().iadd_imm(base, span.max_offset)
                };
                let high = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, max, len);
                let failed = if need_low {
                    let min = if span.stride < 0 {
                        match extent {
                            Some((c_ext, None)) => {
                                let off = span.min_offset - c_ext;
                                if off == 0 {
                                    base
                                } else {
                                    self.builder.ins().iadd_imm(base, off)
                                }
                            }
                            Some((_, Some(ext_val))) => {
                                let first = if span.min_offset == 0 {
                                    base
                                } else {
                                    self.builder.ins().iadd_imm(base, span.min_offset)
                                };
                                self.builder.ins().isub(first, ext_val)
                            }
                            None => unreachable!(),
                        }
                    } else if span.min_offset == 0 {
                        base
                    } else {
                        self.builder.ins().iadd_imm(base, span.min_offset)
                    };
                    let low = self.builder.ins().icmp_imm(IntCC::SignedLessThan, min, 0);
                    self.builder.ins().bor(low, high)
                } else {
                    high
                };
                self.guard_fast(failed, fail_target);
            } else {
                let need_low = min_lo < i128::from(i32::MIN);
                let need_high = max_hi > i128::from(i32::MAX);
                if !need_low && !need_high {
                    continue;
                }
                let base = self.affine_sum(span.base, span.shift, span.shift_sign);
                let ext_adj = i64::from(span.before_test) - 1;
                let extent = if span.stride != 0 {
                    if ext_adj == 0 {
                        trips
                    } else {
                        self.builder.ins().iadd_imm(trips, ext_adj)
                    }
                } else {
                    trips
                };
                let low = need_low.then(|| {
                    let first = if span.min_offset == 0 {
                        base
                    } else {
                        self.builder.ins().iadd_imm(base, span.min_offset)
                    };
                    let min = if span.stride < 0 {
                        self.builder.ins().isub(first, extent)
                    } else {
                        first
                    };
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::SignedLessThan, min, i64::from(i32::MIN))
                });
                let high = need_high.then(|| {
                    let last = if span.max_offset == 0 {
                        base
                    } else {
                        self.builder.ins().iadd_imm(base, span.max_offset)
                    };
                    let max = if span.stride > 0 {
                        self.builder.ins().iadd(last, extent)
                    } else {
                        last
                    };
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::SignedGreaterThan, max, i64::from(i32::MAX))
                });
                let failed = match (low, high) {
                    (Some(l), Some(h)) => self.builder.ins().bor(l, h),
                    (Some(l), None) => l,
                    (None, Some(h)) => h,
                    (None, None) => unreachable!(),
                };
                self.guard_fast(failed, fail_target);
            }
        }
        trips
    }

    fn base_const(&self, base: Base) -> Option<i64> {
        match base {
            Base::Zero => Some(0),
            Base::Register(register) => {
                let callee = self.callee.as_ref()?;
                let range = callee.pre_loop_ranges[usize::from(register)]?;
                (range.min == range.max).then_some(range.min)
            }
            Base::Input(_) => None,
        }
    }

    fn affine_const(&self, affine: Affine) -> Option<i64> {
        let base = self.base_const(affine.base)?;
        let sum = match affine.shift_sign.cmp(&0) {
            std::cmp::Ordering::Greater => base.checked_add(self.base_const(affine.shift)?)?,
            std::cmp::Ordering::Less => base.checked_sub(self.base_const(affine.shift)?)?,
            std::cmp::Ordering::Equal => base,
        };
        sum.checked_add(affine.offset)
    }

    fn const_trips(&self, bounds: &Bounds) -> Option<i64> {
        let upper = self.affine_const(bounds.upper)?;
        let lower = self.affine_const(bounds.lower)?;
        upper
            .checked_sub(lower)?
            .checked_add(i64::from(bounds.inclusive))
    }

    fn has_array_owner(&self, array: usize) -> bool {
        let Mode::Fast {
            object_pairs_slot: Some(_),
            ref input_pair_meta,
            ..
        } = self.mode
        else {
            return false;
        };
        let input = usize::from(self.layout.arrays[array].input);
        input_pair_meta[input].is_some()
    }

    fn load_array_owner(&mut self, array: usize) -> Option<Value> {
        let Mode::Fast {
            object_pairs_slot: Some(pairs_slot),
            ref input_pair_meta,
            ..
        } = self.mode
        else {
            return None;
        };
        let input = usize::from(self.layout.arrays[array].input);
        let (offset, _) = input_pair_meta[input]?;
        Some(
            self.builder
                .ins()
                .stack_load(types::I64, pairs_slot, offset + 8),
        )
    }

    fn emit_bulk_fill(&mut self, bounds: &Bounds, state: &State, miss: Option<Block>) -> bool {
        let Mode::Fast { ref sigs, .. } = self.mode else {
            return false;
        };
        let Some(fill) = &bounds.fill else {
            return false;
        };
        let sig_fill = sigs.fill_dense;
        if !self.has_array_owner(fill.array) {
            return false;
        }
        let skip_body = miss.is_some() && bounds.before_test_pure;
        let (empty_target, fail_target) = if let Some(miss) = miss
            && skip_body
        {
            (self.builder.create_block(), miss)
        } else {
            let checked = self.builder.create_block();
            (checked, checked)
        };
        let trips = self.guard_loop_bounds(bounds, Some(empty_target), fail_target, None, true);
        let first = self.affine_value(fill.key);
        let start = if fill.stride < 0 {
            let min = self.builder.ins().isub(first, trips);
            self.builder.ins().iadd_imm(min, 1)
        } else {
            first
        };
        let end = self.builder.ins().iadd(start, trips);

        let (dst_data, dst_len) = self.view(fill.array);
        let neg_start = self.builder.ins().icmp_imm(IntCC::SignedLessThan, start, 0);
        let grows = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, end, dst_len);
        let need_helper = self.builder.ins().bor(neg_start, grows);

        let fast_fill = self.builder.create_block();
        let cold_helper = self.builder.create_block();
        let fill_done = self.builder.create_block();
        self.builder.set_cold_block(cold_helper);
        self.builder
            .ins()
            .brif(need_helper, cold_helper, &[], fast_fill, &[]);

        self.builder.seal_block(fast_fill);
        self.builder.switch_to_block(fast_fill);
        let elem_kind = self.layout.arrays[fill.array].element;
        let (_, elem_ty) = elem_kind.lane().expect("numeric element");
        let elem_size = elem_ty.bytes();
        let start_off = self
            .builder
            .ins()
            .ishl_imm(start, i64::from(elem_size.trailing_zeros()));
        let ptr0 = self.builder.ins().iadd(dst_data, start_off);
        if elem_kind == Kind::Int {
            let val32 = self.builder.ins().iconst(types::I32, i64::from(fill.value));
            let u32_bits = u64::from(fill.value as u32);
            let val64 = self
                .builder
                .ins()
                .iconst(types::I64, ((u32_bits << 32) | u32_bits) as i64);
            let unaligned = MemFlags::new().with_notrap();
            let octs = self.builder.ins().ushr_imm(trips, 3);
            let oct_loop = self.builder.create_block();
            self.builder.append_block_param(oct_loop, types::I64);
            self.builder.append_block_param(oct_loop, types::I64);
            let tail4_check = self.builder.create_block();
            self.builder.append_block_param(tail4_check, types::I64);
            let tail4_block = self.builder.create_block();
            let tail2_check = self.builder.create_block();
            self.builder.append_block_param(tail2_check, types::I64);
            let tail2_block = self.builder.create_block();
            let tail1_check = self.builder.create_block();
            self.builder.append_block_param(tail1_check, types::I64);
            let tail1_block = self.builder.create_block();

            self.builder.ins().brif(
                octs,
                oct_loop,
                &[ptr0.into(), octs.into()],
                tail4_check,
                &[ptr0.into()],
            );

            self.builder.switch_to_block(oct_loop);
            let &[cur_ptr, rem_octs] = self.builder.block_params(oct_loop) else {
                unreachable!();
            };
            self.builder.ins().store(unaligned, val64, cur_ptr, 0);
            self.builder.ins().store(unaligned, val64, cur_ptr, 8);
            self.builder.ins().store(unaligned, val64, cur_ptr, 16);
            self.builder.ins().store(unaligned, val64, cur_ptr, 24);
            let next_ptr = self.builder.ins().iadd_imm(cur_ptr, 32);
            let next_rem = self.builder.ins().iadd_imm(rem_octs, -1);
            self.builder.ins().brif(
                next_rem,
                oct_loop,
                &[next_ptr.into(), next_rem.into()],
                tail4_check,
                &[next_ptr.into()],
            );
            self.builder.seal_block(oct_loop);

            self.builder.seal_block(tail4_check);
            self.builder.switch_to_block(tail4_check);
            let t4_ptr = self.builder.block_params(tail4_check)[0];
            let has_4 = self.builder.ins().band_imm(trips, 4);
            self.builder
                .ins()
                .brif(has_4, tail4_block, &[], tail2_check, &[t4_ptr.into()]);

            self.builder.seal_block(tail4_block);
            self.builder.switch_to_block(tail4_block);
            self.builder.ins().store(unaligned, val64, t4_ptr, 0);
            self.builder.ins().store(unaligned, val64, t4_ptr, 8);
            let t4_next = self.builder.ins().iadd_imm(t4_ptr, 16);
            self.builder.ins().jump(tail2_check, &[t4_next.into()]);

            self.builder.seal_block(tail2_check);
            self.builder.switch_to_block(tail2_check);
            let t2_ptr = self.builder.block_params(tail2_check)[0];
            let has_2 = self.builder.ins().band_imm(trips, 2);
            self.builder
                .ins()
                .brif(has_2, tail2_block, &[], tail1_check, &[t2_ptr.into()]);

            self.builder.seal_block(tail2_block);
            self.builder.switch_to_block(tail2_block);
            self.builder.ins().store(unaligned, val64, t2_ptr, 0);
            let t2_next = self.builder.ins().iadd_imm(t2_ptr, 8);
            self.builder.ins().jump(tail1_check, &[t2_next.into()]);

            self.builder.seal_block(tail1_check);
            self.builder.switch_to_block(tail1_check);
            let t1_ptr = self.builder.block_params(tail1_check)[0];
            let has_1 = self.builder.ins().band_imm(trips, 1);
            self.builder
                .ins()
                .brif(has_1, tail1_block, &[], fill_done, &[]);

            self.builder.seal_block(tail1_block);
            self.builder.switch_to_block(tail1_block);
            self.builder
                .ins()
                .store(MemFlags::trusted(), val32, t1_ptr, 0);
            self.builder.ins().jump(fill_done, &[]);
        } else {
            let fill_val = self.builder.ins().f64const(f64::from(fill.value));
            let fill_loop = self.builder.create_block();
            self.builder.append_block_param(fill_loop, types::I64);
            self.builder.append_block_param(fill_loop, types::I64);
            self.builder
                .ins()
                .jump(fill_loop, &[ptr0.into(), trips.into()]);
            self.builder.switch_to_block(fill_loop);
            let &[cur_ptr, rem] = self.builder.block_params(fill_loop) else {
                unreachable!();
            };
            self.builder
                .ins()
                .store(MemFlags::trusted(), fill_val, cur_ptr, 0);
            let next_ptr = self.builder.ins().iadd_imm(cur_ptr, i64::from(elem_size));
            let next_rem = self.builder.ins().iadd_imm(rem, -1);
            self.builder.ins().brif(
                next_rem,
                fill_loop,
                &[next_ptr.into(), next_rem.into()],
                fill_done,
                &[],
            );
            self.builder.seal_block(fill_loop);
        }

        self.builder.seal_block(cold_helper);
        self.builder.switch_to_block(cold_helper);
        let owner = self
            .load_array_owner(fill.array)
            .expect("fill array owner verified");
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
        self.builder
            .ins()
            .brif(failed, fail_target, &[], fill_done, &[]);

        self.builder.seal_block(fill_done);
        self.builder.switch_to_block(fill_done);
        let remaining = self.builder.use_var(self.remaining);
        let remaining = self.builder.ins().isub(remaining, trips);
        self.builder.def_var(self.remaining, remaining);
        // No register written by the loop is live at its sole exit.
        self.exit(state, &OperandState::new(), Target::Outside(0), 0, None);
        if skip_body {
            self.builder.seal_block(empty_target);
            self.builder.switch_to_block(empty_target);
            self.exit(state, &OperandState::new(), Target::Outside(0), 0, None);
            true
        } else {
            self.builder.switch_to_block(fail_target);
            false
        }
    }

    fn emit_bulk_copy(&mut self, bounds: &Bounds, state: &State, miss: Option<Block>) -> bool {
        let Mode::Fast { ref sigs, .. } = self.mode else {
            return false;
        };
        let Some(copy) = &bounds.copy else {
            return false;
        };
        let sig_copy = sigs.copy_dense;
        if !self.has_array_owner(copy.src_array) || !self.has_array_owner(copy.dst_array) {
            return false;
        }
        let skip_body = miss.is_some() && bounds.before_test_pure;
        let (empty_target, fail_target) = if let Some(miss) = miss
            && skip_body
        {
            (self.builder.create_block(), miss)
        } else {
            let checked = self.builder.create_block();
            (checked, checked)
        };
        let trips = self.guard_loop_bounds(bounds, Some(empty_target), fail_target, None, true);
        let src_first = self.affine_value(copy.src_key);
        let dst_first = self.affine_value(copy.dst_key);
        let (src_start, dst_start) = if copy.stride < 0 {
            let s_min = self.builder.ins().isub(src_first, trips);
            let d_min = self.builder.ins().isub(dst_first, trips);
            (
                self.builder.ins().iadd_imm(s_min, 1),
                self.builder.ins().iadd_imm(d_min, 1),
            )
        } else {
            (src_first, dst_first)
        };

        let src_kind = self.layout.arrays[copy.src_array].element;
        let dst_kind = self.layout.arrays[copy.dst_array].element;
        let copy_done = self.builder.create_block();
        if src_kind == dst_kind {
            let (src_data, src_len) = self.view(copy.src_array);
            let (dst_data, dst_len) = self.view(copy.dst_array);
            let src_end = self.builder.ins().iadd(src_start, trips);
            let dst_end = self.builder.ins().iadd(dst_start, trips);
            let bad_src_lo = self
                .builder
                .ins()
                .icmp_imm(IntCC::SignedLessThan, src_start, 0);
            let bad_src_hi = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, src_end, src_len);
            let bad_dst_lo = self
                .builder
                .ins()
                .icmp_imm(IntCC::SignedLessThan, dst_start, 0);
            let bad_dst_hi = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, dst_end, dst_len);
            let bad_src = self.builder.ins().bor(bad_src_lo, bad_src_hi);
            let bad_dst = self.builder.ins().bor(bad_dst_lo, bad_dst_hi);
            let need_helper = self.builder.ins().bor(bad_src, bad_dst);

            let fast_copy = self.builder.create_block();
            let cold_helper = self.builder.create_block();
            self.builder.set_cold_block(cold_helper);
            self.builder
                .ins()
                .brif(need_helper, cold_helper, &[], fast_copy, &[]);

            self.builder.seal_block(fast_copy);
            self.builder.switch_to_block(fast_copy);
            let (_, elem_ty) = src_kind.lane().expect("numeric element");
            let elem_size = elem_ty.bytes();
            let shift = i64::from(elem_size.trailing_zeros());
            let src_off = self.builder.ins().ishl_imm(src_first, shift);
            let dst_off = self.builder.ins().ishl_imm(dst_first, shift);
            let src_ptr0 = self.builder.ins().iadd(src_data, src_off);
            let dst_ptr0 = self.builder.ins().iadd(dst_data, dst_off);
            let step_bytes = if copy.stride > 0 {
                i64::from(elem_size)
            } else {
                -i64::from(elem_size)
            };

            if src_kind == Kind::Int {
                // Copying pairs sequentially (each 64-bit load immediately
                // followed by its 64-bit store) is semantically identical to
                // 1-by-1 except when element 0's store overwrites element 1's
                // load (`dst_ptr0 - src_ptr0 == +4` ascending or `-4` descending).
                let diff = self.builder.ins().isub(dst_ptr0, src_ptr0);
                let bad_overlap = self.builder.ins().icmp_imm(IntCC::Equal, diff, step_bytes);
                let scalar_entry = self.builder.create_block();
                let oct_entry = self.builder.create_block();
                self.builder.set_cold_block(scalar_entry);
                self.builder
                    .ins()
                    .brif(bad_overlap, scalar_entry, &[], oct_entry, &[]);

                self.builder.seal_block(oct_entry);
                self.builder.switch_to_block(oct_entry);
                let unaligned = MemFlags::new().with_notrap();
                let octs = self.builder.ins().ushr_imm(trips, 3);
                let oct_loop = self.builder.create_block();
                self.builder.append_block_param(oct_loop, types::I64);
                self.builder.append_block_param(oct_loop, types::I64);
                self.builder.append_block_param(oct_loop, types::I64);
                let tail4_check = self.builder.create_block();
                self.builder.append_block_param(tail4_check, types::I64);
                self.builder.append_block_param(tail4_check, types::I64);
                let tail4_block = self.builder.create_block();
                let tail2_check = self.builder.create_block();
                self.builder.append_block_param(tail2_check, types::I64);
                self.builder.append_block_param(tail2_check, types::I64);
                let tail2_block = self.builder.create_block();
                let tail1_check = self.builder.create_block();
                self.builder.append_block_param(tail1_check, types::I64);
                self.builder.append_block_param(tail1_check, types::I64);
                let tail1_block = self.builder.create_block();

                let pair_off0 = if copy.stride > 0 { 0_i32 } else { -4_i32 };
                let pair_step = if copy.stride > 0 { 8_i32 } else { -8_i32 };
                let oct_step = if copy.stride > 0 { 32_i64 } else { -32_i64 };
                let quad_step = if copy.stride > 0 { 16_i64 } else { -16_i64 };
                let duo_step = if copy.stride > 0 { 8_i64 } else { -8_i64 };

                self.builder.ins().brif(
                    octs,
                    oct_loop,
                    &[src_ptr0.into(), dst_ptr0.into(), octs.into()],
                    tail4_check,
                    &[src_ptr0.into(), dst_ptr0.into()],
                );

                self.builder.switch_to_block(oct_loop);
                let &[src_ptr, dst_ptr, rem_octs] = self.builder.block_params(oct_loop) else {
                    unreachable!();
                };
                for k in 0..4_i32 {
                    let off = pair_off0 + k * pair_step;
                    let val64 = self.builder.ins().load(types::I64, unaligned, src_ptr, off);
                    self.builder.ins().store(unaligned, val64, dst_ptr, off);
                }
                let next_src = self.builder.ins().iadd_imm(src_ptr, oct_step);
                let next_dst = self.builder.ins().iadd_imm(dst_ptr, oct_step);
                let next_rem = self.builder.ins().iadd_imm(rem_octs, -1);
                self.builder.ins().brif(
                    next_rem,
                    oct_loop,
                    &[next_src.into(), next_dst.into(), next_rem.into()],
                    tail4_check,
                    &[next_src.into(), next_dst.into()],
                );
                self.builder.seal_block(oct_loop);

                self.builder.seal_block(tail4_check);
                self.builder.switch_to_block(tail4_check);
                let &[t4_src, t4_dst] = self.builder.block_params(tail4_check) else {
                    unreachable!();
                };
                let has_4 = self.builder.ins().band_imm(trips, 4);
                self.builder.ins().brif(
                    has_4,
                    tail4_block,
                    &[],
                    tail2_check,
                    &[t4_src.into(), t4_dst.into()],
                );

                self.builder.seal_block(tail4_block);
                self.builder.switch_to_block(tail4_block);
                for k in 0..2_i32 {
                    let off = pair_off0 + k * pair_step;
                    let val64 = self.builder.ins().load(types::I64, unaligned, t4_src, off);
                    self.builder.ins().store(unaligned, val64, t4_dst, off);
                }
                let t4_next_src = self.builder.ins().iadd_imm(t4_src, quad_step);
                let t4_next_dst = self.builder.ins().iadd_imm(t4_dst, quad_step);
                self.builder
                    .ins()
                    .jump(tail2_check, &[t4_next_src.into(), t4_next_dst.into()]);

                self.builder.seal_block(tail2_check);
                self.builder.switch_to_block(tail2_check);
                let &[t2_src, t2_dst] = self.builder.block_params(tail2_check) else {
                    unreachable!();
                };
                let has_2 = self.builder.ins().band_imm(trips, 2);
                self.builder.ins().brif(
                    has_2,
                    tail2_block,
                    &[],
                    tail1_check,
                    &[t2_src.into(), t2_dst.into()],
                );

                self.builder.seal_block(tail2_block);
                self.builder.switch_to_block(tail2_block);
                let val64 = self
                    .builder
                    .ins()
                    .load(types::I64, unaligned, t2_src, pair_off0);
                self.builder
                    .ins()
                    .store(unaligned, val64, t2_dst, pair_off0);
                let t2_next_src = self.builder.ins().iadd_imm(t2_src, duo_step);
                let t2_next_dst = self.builder.ins().iadd_imm(t2_dst, duo_step);
                self.builder
                    .ins()
                    .jump(tail1_check, &[t2_next_src.into(), t2_next_dst.into()]);

                self.builder.seal_block(tail1_check);
                self.builder.switch_to_block(tail1_check);
                let &[t1_src, t1_dst] = self.builder.block_params(tail1_check) else {
                    unreachable!();
                };
                let has_1 = self.builder.ins().band_imm(trips, 1);
                self.builder
                    .ins()
                    .brif(has_1, tail1_block, &[], copy_done, &[]);

                self.builder.seal_block(tail1_block);
                self.builder.switch_to_block(tail1_block);
                let val = self
                    .builder
                    .ins()
                    .load(types::I32, MemFlags::trusted(), t1_src, 0);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), val, t1_dst, 0);
                self.builder.ins().jump(copy_done, &[]);

                self.builder.seal_block(scalar_entry);
                self.builder.switch_to_block(scalar_entry);
            }

            let copy_loop = self.builder.create_block();
            self.builder.append_block_param(copy_loop, types::I64);
            self.builder.append_block_param(copy_loop, types::I64);
            self.builder.append_block_param(copy_loop, types::I64);
            self.builder
                .ins()
                .jump(copy_loop, &[src_ptr0.into(), dst_ptr0.into(), trips.into()]);
            self.builder.switch_to_block(copy_loop);
            let &[src_ptr, dst_ptr, rem] = self.builder.block_params(copy_loop) else {
                unreachable!();
            };
            let val = self
                .builder
                .ins()
                .load(elem_ty, MemFlags::trusted(), src_ptr, 0);
            self.builder
                .ins()
                .store(MemFlags::trusted(), val, dst_ptr, 0);
            let next_src = self.builder.ins().iadd_imm(src_ptr, step_bytes);
            let next_dst = self.builder.ins().iadd_imm(dst_ptr, step_bytes);
            let next_rem = self.builder.ins().iadd_imm(rem, -1);
            self.builder.ins().brif(
                next_rem,
                copy_loop,
                &[next_src.into(), next_dst.into(), next_rem.into()],
                copy_done,
                &[],
            );
            self.builder.seal_block(copy_loop);

            self.builder.seal_block(cold_helper);
            self.builder.switch_to_block(cold_helper);
        }

        let src_owner = self
            .load_array_owner(copy.src_array)
            .expect("copy src owner verified");
        let dst_owner = self
            .load_array_owner(copy.dst_array)
            .expect("copy dst owner verified");
        let stride_sign = self
            .builder
            .ins()
            .iconst(types::I8, if copy.stride > 0 { 1 } else { -1 });
        let helper = self
            .builder
            .ins()
            .iconst(types::I64, copy_fast_dense as *const () as usize as i64);
        let call = self.builder.ins().call_indirect(
            sig_copy,
            helper,
            &[
                src_owner,
                dst_owner,
                src_start,
                dst_start,
                trips,
                stride_sign,
            ],
        );
        let ok = self.builder.inst_results(call)[0];
        let failed = self.builder.ins().icmp_imm(IntCC::Equal, ok, 0);
        self.builder
            .ins()
            .brif(failed, fail_target, &[], copy_done, &[]);

        self.builder.seal_block(copy_done);
        self.builder.switch_to_block(copy_done);
        let remaining = self.builder.use_var(self.remaining);
        let remaining = self.builder.ins().isub(remaining, trips);
        self.builder.def_var(self.remaining, remaining);
        // No register written by the loop is live at its sole exit.
        self.exit(state, &OperandState::new(), Target::Outside(0), 0, None);
        if skip_body {
            self.builder.seal_block(empty_target);
            self.builder.switch_to_block(empty_target);
            self.exit(state, &OperandState::new(), Target::Outside(0), 0, None);
            true
        } else {
            self.builder.switch_to_block(fail_target);
            false
        }
    }

    /// Emit a 64-bit fused multiply-accumulate loop for the split-limb `am3`/`am4`
    /// pattern. Leaves the builder at `mac_done` with `remaining`, `carry`, and
    /// live modified induction variables updated. Any preheader or per-iteration
    /// limb-range guard failure updates `(remaining, carry, ivs)` to the exact
    /// failing iteration and jumps to `fail_block`.
    fn emit_wide_mac(
        &mut self,
        mac: &WideMac,
        trips: Value,
        const_trips: Option<i64>,
        exit_live: u64,
        fail_block: Block,
        override_raw_x: Option<Value>,
    ) {
        let c_init = self
            .get(usize::from(mac.carry), Kind::Int)
            .expect("wide mac carry");

        let shift = i64::from(mac.shift);
        let half_mask = (1_i64 << shift) - 1;
        let xh_max = (1_i64 << (shift + 1)) - 1;
        let full_mask = (1_i64 << (2 * shift)) - 1;
        let c_max = (1_i64 << (2 * shift + 1)) - 1;

        let (xl_xh, fused_raw_x) = if let Some(raw_x) = override_raw_x {
            (None, Some(raw_x))
        } else {
            let xl = self
                .get(usize::from(mac.xl), Kind::Int)
                .expect("wide mac xl");
            let xh = self
                .get(usize::from(mac.xh), Kind::Int)
                .expect("wide mac xh");
            let fused = self.ssa_low_mask.get(&xl).and_then(|&(raw_l, mask)| {
                let &(raw_h, s) = self.ssa_rshift.get(&xh)?;
                (raw_l == raw_h && mask == half_mask && s == u32::from(mac.shift)).then_some(raw_l)
            });
            (Some((xl, xh)), fused)
        };

        let c_range = self.range_of(c_init);
        let mut bad: Option<Value> = None;
        let x_within_limb = if let Some(raw_x) = fused_raw_x {
            let mult_max = (xh_max << shift) | half_mask;
            let raw_range = self.range_of(raw_x);
            if raw_range.min < 0 || raw_range.max > mult_max {
                let cond = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThan, raw_x, mult_max);
                bad = Some(cond);
            }
            raw_range.min >= 0 && raw_range.max <= full_mask
        } else {
            let (xl, xh) = xl_xh.expect("xl/xh loaded when not fused");
            let low_range = self.range_of(xl);
            let high_range = self.range_of(xh);
            if low_range.min < 0 || low_range.max > half_mask {
                let cond = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThan, xl, half_mask);
                bad = Some(cond);
            }
            if high_range.min < 0 || high_range.max > xh_max {
                let cond = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThan, xh, xh_max);
                bad = Some(match bad {
                    Some(prev) => self.builder.ins().bor(prev, cond),
                    None => cond,
                });
            }
            low_range.min >= 0
                && low_range.max <= half_mask
                && high_range.min >= 0
                && high_range.max <= half_mask
        };
        let c_out_max = if x_within_limb && c_range.min >= 0 && c_range.max <= full_mask {
            full_mask
        } else {
            c_max
        };
        if c_range.min < 0 || c_range.max > c_max {
            let cond = self
                .builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThan, c_init, c_max);
            bad = Some(match bad {
                Some(prev) => self.builder.ins().bor(prev, cond),
                None => cond,
            });
        }
        if let Some(bad) = bad {
            self.guard_fast(bad, fail_block);
        }

        let iv_inits: Vec<(u8, i64, Value)> = mac
            .ivs
            .iter()
            .map(|&(reg, stride)| {
                let val = self.get(usize::from(reg), Kind::Int).expect("wide mac iv");
                (reg, stride, val)
            })
            .collect();

        let x64 = if let Some(raw_x) = fused_raw_x {
            self.builder.ins().uextend(types::I64, raw_x)
        } else {
            let (xl, xh) = xl_xh.expect("xl/xh loaded when not fused");
            let low64 = self.builder.ins().uextend(types::I64, xl);
            let high64 = self.builder.ins().uextend(types::I64, xh);
            let high_shifted = self.builder.ins().ishl_imm(high64, shift);
            self.builder.ins().bor(high_shifted, low64)
        };
        let src_idx0 = self.affine_value(mac.src_key);
        let dst_idx0 = self.affine_value(mac.dst_key);
        let (src_data, _) = self.view(mac.src_array);
        let (dst_data, _) = self.view(mac.dst_array);
        let src_off = self.builder.ins().ishl_imm(src_idx0, 2);
        let dst_off = self.builder.ins().ishl_imm(dst_idx0, 2);
        let src_ptr0 = self.builder.ins().iadd(src_data, src_off);
        let dst_ptr0 = self.builder.ins().iadd(dst_data, dst_off);
        let high_mask = (u64::from(u32::MAX) ^ (full_mask as u64)) as i64;

        // Straight-line specialization for single-trip calls (`x.am(i, x[i], r, 2*i, 0, 1)`).
        if const_trips == Some(1) {
            let a64 = self.builder.ins().uload32(MemFlags::trusted(), src_ptr0, 0);
            let w64 = self.builder.ins().uload32(MemFlags::trusted(), dst_ptr0, 0);
            if let Some((dirty_var, dirty_shift)) = self.wide_mac_dirty
                && dirty_shift == mac.shift
            {
                let dirty_val = self.builder.use_var(dirty_var);
                let is_clean = self.builder.ins().icmp_imm(IntCC::Equal, dirty_val, -1);
                let do_mac = self.builder.create_block();
                let check_dirty = self.builder.create_block();
                self.builder.set_cold_block(check_dirty);
                self.builder
                    .ins()
                    .brif(is_clean, do_mac, &[], check_dirty, &[]);

                self.builder.seal_block(check_dirty);
                self.builder.switch_to_block(check_dirty);
                let combined_limbs = self.builder.ins().bor(a64, w64);
                let bad_limbs = self.builder.ins().band_imm(combined_limbs, high_mask);
                self.guard_fast(bad_limbs, fail_block);
                self.builder.ins().jump(do_mac, &[]);

                self.builder.seal_block(do_mac);
                self.builder.switch_to_block(do_mac);
            } else {
                let combined_limbs = self.builder.ins().bor(a64, w64);
                let bad_limbs = self.builder.ins().band_imm(combined_limbs, high_mask);
                self.guard_fast(bad_limbs, fail_block);
            }

            let prod = self.builder.ins().imul(x64, a64);
            let sum0 = self.builder.ins().iadd(prod, w64);
            let total = if c_range.exact_value() == Some(0) {
                sum0
            } else {
                let c0 = self.builder.ins().uextend(types::I64, c_init);
                self.builder.ins().iadd(sum0, c0)
            };
            let masked = self.builder.ins().band_imm(total, full_mask);
            let out = self.builder.ins().ireduce(types::I32, masked);
            self.builder
                .ins()
                .store(MemFlags::trusted(), out, dst_ptr0, 0);
            let c_final = self.builder.ins().ushr_imm(total, 2 * shift);

            let rem_var = self.builder.use_var(self.remaining);
            let rem_updated = self.builder.ins().iadd_imm(rem_var, -1);
            self.builder.def_var(self.remaining, rem_updated);
            let c_i32 = self.builder.ins().ireduce(types::I32, c_final);
            self.ssa_ranges.insert(
                c_i32,
                IntRange {
                    min: 0,
                    max: c_out_max,
                },
            );
            self.set(usize::from(mac.carry), Kind::Int, Some(c_i32));
            for &(reg, stride, init) in &iv_inits {
                if (exit_live & bit(reg)) != 0 {
                    let delta = if stride > 0 { 1 } else { -1 };
                    let updated = self.builder.ins().iadd_imm(init, delta);
                    self.set(usize::from(reg), Kind::Int, Some(updated));
                }
            }
            return;
        }
        let c0 = self.builder.ins().uextend(types::I64, c_init);

        let src_step = mac.src_stride * 4;
        let dst_step = mac.dst_stride * 4;

        let mac_done = self.builder.create_block();
        self.builder.append_block_param(mac_done, types::I64);

        let dirty_entry = if let Some((dirty_var, dirty_shift)) = self.wide_mac_dirty
            && dirty_shift == mac.shift
        {
            let dirty_val = self.builder.use_var(dirty_var);
            let is_clean = self.builder.ins().icmp_imm(IntCC::Equal, dirty_val, -1);
            let clean_entry = self.builder.create_block();
            let dirty_block = self.builder.create_block();
            self.builder.set_cold_block(dirty_block);
            self.builder
                .ins()
                .brif(is_clean, clean_entry, &[], dirty_block, &[]);

            self.builder.seal_block(clean_entry);
            self.builder.switch_to_block(clean_entry);
            let octs = self.builder.ins().ushr_imm(trips, 3);
            let oct_loop = self.builder.create_block();
            self.builder.append_block_param(oct_loop, types::I64);
            self.builder.append_block_param(oct_loop, types::I64);
            self.builder.append_block_param(oct_loop, types::I64);
            self.builder.append_block_param(oct_loop, types::I64);
            let tail4_check = self.builder.create_block();
            self.builder.append_block_param(tail4_check, types::I64);
            self.builder.append_block_param(tail4_check, types::I64);
            self.builder.append_block_param(tail4_check, types::I64);
            let tail4_block = self.builder.create_block();
            let tail2_check = self.builder.create_block();
            self.builder.append_block_param(tail2_check, types::I64);
            self.builder.append_block_param(tail2_check, types::I64);
            self.builder.append_block_param(tail2_check, types::I64);
            let tail2_block = self.builder.create_block();
            let tail1_check = self.builder.create_block();
            self.builder.append_block_param(tail1_check, types::I64);
            self.builder.append_block_param(tail1_check, types::I64);
            self.builder.append_block_param(tail1_check, types::I64);
            let tail1_block = self.builder.create_block();

            // Emit `count` sequential MAC limbs, storing limb `k` before
            // loading limb `k + 1` so aliased `src === dst` stays exact.
            let emit_limbs = |builder: &mut FunctionBuilder<'_>,
                              count: i64,
                              mut c_cur: Value,
                              src_p: Value,
                              dst_p: Value|
             -> Value {
                for k in 0..count {
                    let s_off = (k * src_step) as i32;
                    let d_off = (k * dst_step) as i32;
                    let a = builder.ins().uload32(MemFlags::trusted(), src_p, s_off);
                    let w = builder.ins().uload32(MemFlags::trusted(), dst_p, d_off);
                    let prod = builder.ins().imul(x64, a);
                    let sum = builder.ins().iadd(prod, w);
                    let total = builder.ins().iadd(sum, c_cur);
                    let masked = builder.ins().band_imm(total, full_mask);
                    let out = builder.ins().ireduce(types::I32, masked);
                    builder.ins().store(MemFlags::trusted(), out, dst_p, d_off);
                    c_cur = builder.ins().ushr_imm(total, 2 * shift);
                }
                c_cur
            };

            self.builder.ins().brif(
                octs,
                oct_loop,
                &[octs.into(), c0.into(), src_ptr0.into(), dst_ptr0.into()],
                tail4_check,
                &[c0.into(), src_ptr0.into(), dst_ptr0.into()],
            );

            self.builder.switch_to_block(oct_loop);
            let &[rem_o, c_in, src_p, dst_p] = self.builder.block_params(oct_loop) else {
                unreachable!();
            };
            let c_cur = emit_limbs(self.builder, 8, c_in, src_p, dst_p);
            let src_next = if src_step == 0 {
                src_p
            } else {
                self.builder.ins().iadd_imm(src_p, 8 * src_step)
            };
            let dst_next = if dst_step == 0 {
                dst_p
            } else {
                self.builder.ins().iadd_imm(dst_p, 8 * dst_step)
            };
            let rem_next = self.builder.ins().iadd_imm(rem_o, -1);
            self.builder.ins().brif(
                rem_next,
                oct_loop,
                &[
                    rem_next.into(),
                    c_cur.into(),
                    src_next.into(),
                    dst_next.into(),
                ],
                tail4_check,
                &[c_cur.into(), src_next.into(), dst_next.into()],
            );
            self.builder.seal_block(oct_loop);

            self.builder.seal_block(tail4_check);
            self.builder.switch_to_block(tail4_check);
            let &[quad_c, quad_src, quad_dst] = self.builder.block_params(tail4_check) else {
                unreachable!();
            };
            let has_quad = self.builder.ins().band_imm(trips, 4);
            self.builder.ins().brif(
                has_quad,
                tail4_block,
                &[],
                tail2_check,
                &[quad_c.into(), quad_src.into(), quad_dst.into()],
            );

            self.builder.seal_block(tail4_block);
            self.builder.switch_to_block(tail4_block);
            let quad_c_out = emit_limbs(self.builder, 4, quad_c, quad_src, quad_dst);
            let quad_src_out = if src_step == 0 {
                quad_src
            } else {
                self.builder.ins().iadd_imm(quad_src, 4 * src_step)
            };
            let quad_dst_out = if dst_step == 0 {
                quad_dst
            } else {
                self.builder.ins().iadd_imm(quad_dst, 4 * dst_step)
            };
            self.builder.ins().jump(
                tail2_check,
                &[quad_c_out.into(), quad_src_out.into(), quad_dst_out.into()],
            );

            self.builder.seal_block(tail2_check);
            self.builder.switch_to_block(tail2_check);
            let &[pair_c, pair_src, pair_dst] = self.builder.block_params(tail2_check) else {
                unreachable!();
            };
            let has_pair = self.builder.ins().band_imm(trips, 2);
            self.builder.ins().brif(
                has_pair,
                tail2_block,
                &[],
                tail1_check,
                &[pair_c.into(), pair_src.into(), pair_dst.into()],
            );

            self.builder.seal_block(tail2_block);
            self.builder.switch_to_block(tail2_block);
            let pair_c_out = emit_limbs(self.builder, 2, pair_c, pair_src, pair_dst);
            let pair_src_out = if src_step == 0 {
                pair_src
            } else {
                self.builder.ins().iadd_imm(pair_src, 2 * src_step)
            };
            let pair_dst_out = if dst_step == 0 {
                pair_dst
            } else {
                self.builder.ins().iadd_imm(pair_dst, 2 * dst_step)
            };
            self.builder.ins().jump(
                tail1_check,
                &[pair_c_out.into(), pair_src_out.into(), pair_dst_out.into()],
            );

            self.builder.seal_block(tail1_check);
            self.builder.switch_to_block(tail1_check);
            let &[last_c, last_src, last_dst] = self.builder.block_params(tail1_check) else {
                unreachable!();
            };
            let has_last = self.builder.ins().band_imm(trips, 1);
            self.builder
                .ins()
                .brif(has_last, tail1_block, &[], mac_done, &[last_c.into()]);

            self.builder.seal_block(tail1_block);
            self.builder.switch_to_block(tail1_block);
            let last_c_out = emit_limbs(self.builder, 1, last_c, last_src, last_dst);
            self.builder.ins().jump(mac_done, &[last_c_out.into()]);

            Some(dirty_block)
        } else {
            None
        };

        let checked_cold = dirty_entry.is_some();
        if let Some(dirty_block) = dirty_entry {
            self.builder.seal_block(dirty_block);
            self.builder.switch_to_block(dirty_block);
        }

        // Checked 1x fallback loop (also used when `wide_mac_dirty` is unavailable or dirty).
        let mac_loop = self.builder.create_block();
        self.builder.append_block_param(mac_loop, types::I64);
        self.builder.append_block_param(mac_loop, types::I64);
        self.builder.append_block_param(mac_loop, types::I64);
        self.builder.append_block_param(mac_loop, types::I64);
        let mac_body = self.builder.create_block();
        if checked_cold {
            self.builder.set_cold_block(mac_loop);
            self.builder.set_cold_block(mac_body);
        }
        let mid_fail = self.builder.create_block();
        self.builder.set_cold_block(mid_fail);
        self.builder.append_block_param(mid_fail, types::I64);
        self.builder.append_block_param(mid_fail, types::I64);

        self.builder.ins().jump(
            mac_loop,
            &[trips.into(), c0.into(), src_ptr0.into(), dst_ptr0.into()],
        );

        self.builder.switch_to_block(mac_loop);
        let &[rem_trips, c64, src_ptr, dst_ptr] = self.builder.block_params(mac_loop) else {
            unreachable!();
        };
        let a = self.builder.ins().uload32(MemFlags::trusted(), src_ptr, 0);
        let w = self.builder.ins().uload32(MemFlags::trusted(), dst_ptr, 0);
        let aw = self.builder.ins().bor(a, w);
        let bad_aw = self.builder.ins().band_imm(aw, high_mask);
        self.builder.ins().brif(
            bad_aw,
            mid_fail,
            &[rem_trips.into(), c64.into()],
            mac_body,
            &[],
        );

        self.builder.seal_block(mac_body);
        self.builder.switch_to_block(mac_body);
        let prod = self.builder.ins().imul(x64, a);
        let sum = self.builder.ins().iadd(prod, w);
        let total = self.builder.ins().iadd(sum, c64);
        let masked = self.builder.ins().band_imm(total, full_mask);
        let out = self.builder.ins().ireduce(types::I32, masked);
        self.builder
            .ins()
            .store(MemFlags::trusted(), out, dst_ptr, 0);
        let c_next = self.builder.ins().ushr_imm(total, 2 * shift);
        let src_next = if src_step == 0 {
            src_ptr
        } else {
            self.builder.ins().iadd_imm(src_ptr, src_step)
        };
        let dst_next = if dst_step == 0 {
            dst_ptr
        } else {
            self.builder.ins().iadd_imm(dst_ptr, dst_step)
        };
        let rem_next = self.builder.ins().iadd_imm(rem_trips, -1);
        self.builder.ins().brif(
            rem_next,
            mac_loop,
            &[
                rem_next.into(),
                c_next.into(),
                src_next.into(),
                dst_next.into(),
            ],
            mac_done,
            &[c_next.into()],
        );
        self.builder.seal_block(mac_loop);

        self.builder.seal_block(mid_fail);
        self.builder.switch_to_block(mid_fail);
        let &[rem_at_fail, c_at_fail] = self.builder.block_params(mid_fail) else {
            unreachable!();
        };
        let done_iters = self.builder.ins().isub(trips, rem_at_fail);
        let rem_var = self.builder.use_var(self.remaining);
        let rem_updated = self.builder.ins().isub(rem_var, done_iters);
        self.builder.def_var(self.remaining, rem_updated);
        let c_i32 = self.builder.ins().ireduce(types::I32, c_at_fail);
        self.set(usize::from(mac.carry), Kind::Int, Some(c_i32));
        let done_i32 = self.builder.ins().ireduce(types::I32, done_iters);
        for &(reg, stride, init) in &iv_inits {
            let updated = if stride > 0 {
                self.builder.ins().iadd(init, done_i32)
            } else {
                self.builder.ins().isub(init, done_i32)
            };
            self.set(usize::from(reg), Kind::Int, Some(updated));
        }
        self.builder.ins().jump(fail_block, &[]);

        self.builder.seal_block(mac_done);
        self.builder.switch_to_block(mac_done);
        let c_final = self.builder.block_params(mac_done)[0];
        let rem_var = self.builder.use_var(self.remaining);
        let rem_updated = self.builder.ins().isub(rem_var, trips);
        self.builder.def_var(self.remaining, rem_updated);
        let c_i32 = self.builder.ins().ireduce(types::I32, c_final);
        self.ssa_ranges.insert(
            c_i32,
            IntRange {
                min: 0,
                max: c_out_max,
            },
        );
        self.set(usize::from(mac.carry), Kind::Int, Some(c_i32));
        let trips_i32 = self.builder.ins().ireduce(types::I32, trips);
        for &(reg, stride, init) in &iv_inits {
            if (exit_live & bit(reg)) != 0 {
                let updated = if stride > 0 {
                    self.builder.ins().iadd(init, trips_i32)
                } else {
                    self.builder.ins().isub(init, trips_i32)
                };
                self.set(usize::from(reg), Kind::Int, Some(updated));
            }
        }
    }

    fn enter_loop(&mut self, state: &State, miss: Option<Block>) {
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
        if let Some((_, _, _, bounds)) = &version {
            if bounds.fill.is_some() && self.emit_bulk_fill(bounds, state, miss) {
                return;
            }
            if bounds.copy.is_some() && self.emit_bulk_copy(bounds, state, miss) {
                return;
            }
        }
        self.flow(state, &OperandState::new(), Target::Inside(0));
        if let Some((header, entry, last, bounds)) = version
            && bounds.fill.is_none()
            && bounds.copy.is_none()
        {
            self.body(0..header);
            let preheader = self.blocks[entry].expect("loop entry");
            self.builder.switch_to_block(preheader);
            if let Some(wide_mac) = &bounds.wide_mac
                && let Some(target_idx) = bounds.exit_target
                && !self.site.has_calls
            {
                let exit_count = self.site.exits.len();
                let (exit_target, exit_live) = if target_idx < exit_count {
                    (Target::Outside(target_idx), self.site.exits[target_idx].1)
                } else {
                    let idx = target_idx - exit_count;
                    (Target::Inside(idx), self.site.operations[idx].live)
                };
                let skip_fallback = matches!(self.mode, Mode::Fast { .. })
                    && header == 0
                    && entry == 0
                    && bounds.before_test_pure
                    && target_idx < exit_count
                    && (bounds.before_test_writes & exit_live) == 0;
                if skip_fallback {
                    let empty_target = self.builder.create_block();
                    let fail_target = self.builder.create_block();
                    self.builder.set_cold_block(fail_target);
                    let trips = self.guard_loop_bounds(
                        &bounds,
                        Some(empty_target),
                        fail_target,
                        None,
                        false,
                    );
                    self.emit_wide_mac(wide_mac, trips, None, exit_live, fail_target, None);
                    let entry_state = self.layout.states[entry].expect("wide mac entry state");
                    let entry_ops = self.layout.operand_states[entry]
                        .clone()
                        .expect("wide mac entry operands");
                    let mut exit_state = entry_state;
                    exit_state[usize::from(wide_mac.carry)] = Some(Held {
                        kind: Kind::Int,
                        partial: false,
                        clean: false,
                    });
                    for &(reg, _) in &wide_mac.ivs {
                        if (exit_live & bit(reg)) != 0 {
                            exit_state[usize::from(reg)] = Some(Held {
                                kind: Kind::Int,
                                partial: false,
                                clean: false,
                            });
                        }
                    }
                    self.exit(&exit_state, &entry_ops, exit_target, exit_live, None);

                    self.builder.seal_block(empty_target);
                    self.builder.switch_to_block(empty_target);
                    self.exit(&entry_state, &entry_ops, exit_target, exit_live, None);

                    self.builder.seal_block(fail_target);
                    self.builder.switch_to_block(fail_target);
                    let mut fail_state = entry_state;
                    fail_state[usize::from(wide_mac.carry)] = Some(Held {
                        kind: Kind::Int,
                        partial: false,
                        clean: false,
                    });
                    for &(reg, _) in &wide_mac.ivs {
                        fail_state[usize::from(reg)] = Some(Held {
                            kind: Kind::Int,
                            partial: false,
                            clean: false,
                        });
                    }
                    self.exit(
                        &fail_state,
                        &entry_ops,
                        Target::Inside(entry),
                        self.site.operations[entry].live,
                        Some(Failure::Other),
                    );
                    return;
                }
                let checked = self.builder.create_block();
                let trips = self.guard_loop_bounds(&bounds, Some(checked), checked, None, false);
                self.builder.set_cold_block(checked);
                self.emit_wide_mac(wide_mac, trips, None, exit_live, checked, None);
                let mut exit_state = self.layout.states[entry].expect("wide mac entry state");
                exit_state[usize::from(wide_mac.carry)] = Some(Held {
                    kind: Kind::Int,
                    partial: false,
                    clean: false,
                });
                for &(reg, _) in &wide_mac.ivs {
                    if (exit_live & bit(reg)) != 0 {
                        exit_state[usize::from(reg)] = Some(Held {
                            kind: Kind::Int,
                            partial: false,
                            clean: false,
                        });
                    }
                }
                let exit_ops = self.layout.operand_states[entry]
                    .clone()
                    .expect("wide mac entry operands");
                self.flow(&exit_state, &exit_ops, exit_target);
                self.blocks[entry] = Some(checked);
                self.body(header..count);
                return;
            }
            let checked = self.builder.create_block();
            let trips = self.guard_loop_bounds(&bounds, Some(checked), checked, None, false);
            let hoisted = (!self.site.has_calls)
                .then_some(bounds.iv)
                .flatten()
                .map(|iv| {
                    let iv_init = self
                        .get(usize::from(iv.reg), Kind::Int)
                        .expect("site guarded iv");
                    let iv_init = self.builder.ins().sextend(types::I64, iv_init);
                    HoistedRemaining {
                        iv,
                        iv_init,
                        trips,
                        header,
                        last,
                    }
                });

            let mut guarded = self.blocks.clone();
            for block in guarded[header..=last].iter_mut().flatten() {
                *block = self.builder.create_block();
            }
            self.builder
                .ins()
                .jump(guarded[entry].expect("guarded entry"), &[]);
            let original = std::mem::replace(&mut self.blocks, guarded);
            self.proven = bounds.proven;
            self.proven_start = header;
            self.preemption_guarded = true;
            self.hoisted_remaining = hoisted;
            self.body(header..last + 1);
            self.proven.clear();
            self.proven_start = 0;
            self.preemption_guarded = false;
            self.hoisted_remaining = None;
            self.blocks = original;
            self.blocks[entry] = Some(checked);
            self.body(header..count);
        } else {
            self.body(0..count);
        }
    }

    fn compute_truncation_mask(&self, ops: &[TruncOp], live_after: u64) -> Vec<bool> {
        const I32_MIN: i128 = i32::MIN as i128;
        const I32_MAX: i128 = i32::MAX as i128;
        const MAX_SAFE: i128 = 1_i128 << 53;
        const ANY: (i128, i128) = (I32_MIN, I32_MAX);

        if ops.len() < 2 {
            return Vec::new();
        }
        let has_sink = ops.iter().any(|op| {
            matches!(
                op.step,
                Step::Binary(
                    _,
                    _,
                    _,
                    Binary::And | Binary::Or | Binary::Xor | Binary::ShiftLeft | Binary::ShiftRight
                ) | Step::Int32(..)
            )
        });
        let has_arith = ops.iter().any(|op| {
            matches!(
                op.step,
                Step::Binary(_, _, _, Binary::Add | Binary::Sub | Binary::Mul)
            )
        });
        if !has_sink || !has_arith {
            return Vec::new();
        }

        let mut ranges = [ANY; MAX_REGISTERS];
        let mut loaded = ArrayVec::<(usize, u8), 8>::new();
        let mut in_safe_range = vec![false; ops.len()];
        let mut non_deopt_load = vec![false; ops.len()];

        for (idx, op) in ops.iter().enumerate() {
            if let Step::Load(_, obj, key, _) = op.step {
                if op.proven {
                    non_deopt_load[idx] = true;
                } else if op.state[usize::from(key)].is_some_and(|h| h.kind == Kind::Int) {
                    let (arr, _) = self.layout.element_of(&op.state, obj);
                    if loaded.contains(&(arr, key)) {
                        non_deopt_load[idx] = true;
                    } else if !loaded.is_full() {
                        loaded.push((arr, key));
                    }
                }
            } else if matches!(op.step, Step::Store(..)) {
                loaded.clear();
            }

            let is_int = |r: u8| op.state[usize::from(r)].is_some_and(|h| h.kind == Kind::Int);
            let out_range = match (op.step, op.written) {
                (Step::Constant(_, Kind::Int, bits), Some((_, Kind::Int))) => {
                    let v = i128::from(bits as i32);
                    (v, v)
                }
                (Step::Move(_, src), Some((_, Kind::Int))) if is_int(src) => {
                    ranges[usize::from(src)]
                }
                (Step::Binary(_, lhs, rhs, Binary::And), Some((_, Kind::Int)))
                    if is_int(lhs) && is_int(rhs) =>
                {
                    let a = ranges[usize::from(lhs)];
                    let b = ranges[usize::from(rhs)];
                    let a = if a.0 >= I32_MIN && a.1 <= I32_MAX {
                        a
                    } else {
                        ANY
                    };
                    let b = if b.0 >= I32_MIN && b.1 <= I32_MAX {
                        b
                    } else {
                        ANY
                    };
                    if b.0 == b.1 && b.0 >= 0 {
                        (0, if a.0 >= 0 { b.0.min(a.1) } else { b.0 })
                    } else if a.0 == a.1 && a.0 >= 0 {
                        (0, if b.0 >= 0 { a.0.min(b.1) } else { a.0 })
                    } else if a.0 >= 0 && b.0 >= 0 {
                        (0, a.1.min(b.1))
                    } else {
                        ANY
                    }
                }
                (Step::Binary(_, lhs, rhs, Binary::ShiftRight), Some((_, Kind::Int)))
                    if is_int(lhs) && is_int(rhs) =>
                {
                    let a = ranges[usize::from(lhs)];
                    let b = ranges[usize::from(rhs)];
                    let a = if a.0 >= I32_MIN && a.1 <= I32_MAX {
                        a
                    } else {
                        ANY
                    };
                    if b.0 == b.1 {
                        let s = (b.0 as i32 as u32) & 31;
                        (a.0 >> s, a.1 >> s)
                    } else {
                        ANY
                    }
                }
                (
                    Step::Binary(_, lhs, rhs, bin @ (Binary::Add | Binary::Sub | Binary::Mul)),
                    Some((_, Kind::Int)),
                ) if is_int(lhs) && is_int(rhs) => {
                    let a = ranges[usize::from(lhs)];
                    let b = ranges[usize::from(rhs)];
                    let (min, max) = match bin {
                        Binary::Add => (a.0.saturating_add(b.0), a.1.saturating_add(b.1)),
                        Binary::Sub => (a.0.saturating_sub(b.1), a.1.saturating_sub(b.0)),
                        Binary::Mul => {
                            let p = [
                                a.0.saturating_mul(b.0),
                                a.0.saturating_mul(b.1),
                                a.1.saturating_mul(b.0),
                                a.1.saturating_mul(b.1),
                            ];
                            (
                                *p.iter().min().expect("four products"),
                                *p.iter().max().expect("four products"),
                            )
                        }
                        _ => unreachable!(),
                    };
                    if min >= -MAX_SAFE && max <= MAX_SAFE {
                        in_safe_range[idx] = true;
                    }
                    (min, max)
                }
                _ => ANY,
            };
            if let Some((dst, _)) = op.written {
                ranges[usize::from(dst)] = out_range;
                loaded.retain(|&mut (_, k)| k != dst);
            }
        }

        let mut must_be_exact = live_after;
        let mut truncate = vec![false; ops.len()];
        for (idx, op) in ops.iter().enumerate().rev() {
            let (reads, writes) = op.step.effects();
            let is_int = |r: u8| op.state[usize::from(r)].is_some_and(|h| h.kind == Kind::Int);
            match op.step {
                Step::Binary(_, lhs, rhs, Binary::Add | Binary::Sub | Binary::Mul)
                    if op.written.is_some_and(|(_, k)| k == Kind::Int)
                        && is_int(lhs)
                        && is_int(rhs) =>
                {
                    if in_safe_range[idx] && (must_be_exact & writes) == 0 {
                        truncate[idx] = true;
                        must_be_exact &= !writes;
                    } else {
                        must_be_exact = (must_be_exact & !writes) | reads | op.live;
                    }
                }
                Step::Binary(
                    _,
                    lhs,
                    rhs,
                    Binary::And | Binary::Or | Binary::Xor | Binary::ShiftLeft | Binary::ShiftRight,
                ) if is_int(lhs) && is_int(rhs) => {
                    must_be_exact &= !writes;
                }
                Step::Int32(_, src) if is_int(src) => {
                    must_be_exact &= !writes;
                }
                Step::Move(dst, src)
                    if op.written.is_some_and(|(_, k)| k == Kind::Int) && is_int(src) =>
                {
                    let exact = (must_be_exact & bit(dst)) != 0;
                    must_be_exact &= !bit(dst);
                    if exact {
                        must_be_exact |= bit(src);
                    }
                }
                Step::Constant(..) | Step::Hoisted(..) | Step::Named(..) | Step::Jump => {
                    must_be_exact = (must_be_exact & !writes) | reads;
                }
                Step::Load(..) if non_deopt_load[idx] => {
                    must_be_exact = (must_be_exact & !writes) | reads;
                }
                Step::Iteration if self.preemption_guarded => {}
                _ => {
                    must_be_exact = (must_be_exact & !writes) | reads | op.live;
                }
            }
        }
        truncate
    }

    fn analyze_outer_block_truncation(&mut self, start: usize, ops_end: usize) {
        self.truncate_ops.clear();
        self.truncate_start = start;
        let site = self.site;
        if matches!(
            site.operations[start].step,
            Step::Push(_) | Step::Pop(_) | Step::Call(_)
        ) {
            return;
        }
        let mut end = start + 1;
        while end < ops_end {
            if self.blocks[end].is_some()
                || matches!(
                    site.operations[end].step,
                    Step::Push(_) | Step::Pop(_) | Step::Call(_)
                )
            {
                break;
            }
            let prev = &site.operations[end - 1];
            if prev.branch.is_some() || prev.next != Target::Inside(end) {
                break;
            }
            end += 1;
        }
        if end - start < 2 {
            return;
        }
        let mut ops = Vec::with_capacity(end - start);
        for index in start..end {
            let op = &site.operations[index];
            let Some(state) = self.layout.states[index] else {
                return;
            };
            if matches!(op.step, Step::Push(_) | Step::Pop(_) | Step::Call(_)) {
                return;
            }
            let mut after = state;
            let written = self.layout.advance(op, &mut after);
            ops.push(TruncOp {
                step: op.step,
                state,
                written,
                live: op.live,
                proven: self.proven(index),
            });
        }
        let target_live = |target: Target| match target {
            Target::Inside(idx) => site.operations[idx].live,
            Target::Outside(exit) => site.exits[exit].1,
        };
        let last = &site.operations[end - 1];
        let mut live_after = target_live(last.next);
        if let Some(branch) = last.branch {
            live_after |= target_live(branch);
        }
        self.truncate_ops = self.compute_truncation_mask(&ops, live_after);
    }

    fn analyze_callee_block_truncation(
        &mut self,
        call: &InlinedCall,
        callee_blocks: &[Option<Block>],
        start: usize,
        ops_end: usize,
    ) {
        self.truncate_ops.clear();
        self.truncate_start = start;
        if !matches!(call.plan.operations[start].step, CalleeStep::Loop(_)) {
            return;
        }
        let mut end = start + 1;
        while end < ops_end {
            if callee_blocks[end].is_some()
                || !matches!(call.plan.operations[end].step, CalleeStep::Loop(_))
            {
                break;
            }
            let prev = &call.plan.operations[end - 1];
            if prev.branch.is_some() || prev.next != Some(end) {
                break;
            }
            end += 1;
        }
        if end - start < 2 {
            return;
        }
        let mut ops = Vec::with_capacity(end - start);
        for ci in start..end {
            let cop = &call.plan.operations[ci];
            let CalleeStep::Loop(step) = cop.step else {
                return;
            };
            let Some(state) = call.states[ci] else {
                return;
            };
            let Some(mut acc) = call.acc_states[ci] else {
                return;
            };
            let mut after = state;
            let written = self.layout.advance_callee(call, cop, &mut after, &mut acc);
            ops.push(TruncOp {
                step,
                state,
                written,
                live: cop.live,
                proven: self.proven(ci),
            });
        }
        let last = &call.plan.operations[end - 1];
        let mut live_after = 0_u64;
        if let Some(next) = last.next {
            live_after |= call.plan.operations[next].live;
        }
        if let Some(branch) = last.branch {
            live_after |= call.plan.operations[branch].live;
        }
        self.truncate_ops = self.compute_truncation_mask(&ops, live_after);
    }

    fn swap_int_cc(cc: IntCC) -> Option<IntCC> {
        Some(match cc {
            IntCC::Equal => IntCC::Equal,
            IntCC::NotEqual => IntCC::NotEqual,
            IntCC::SignedLessThan => IntCC::SignedGreaterThan,
            IntCC::SignedLessThanOrEqual => IntCC::SignedGreaterThanOrEqual,
            IntCC::SignedGreaterThan => IntCC::SignedLessThan,
            IntCC::SignedGreaterThanOrEqual => IntCC::SignedLessThanOrEqual,
            _ => return None,
        })
    }

    fn complement_int_cc(cc: IntCC) -> Option<IntCC> {
        Some(match cc {
            IntCC::Equal => IntCC::NotEqual,
            IntCC::NotEqual => IntCC::Equal,
            IntCC::SignedLessThan => IntCC::SignedGreaterThanOrEqual,
            IntCC::SignedLessThanOrEqual => IntCC::SignedGreaterThan,
            IntCC::SignedGreaterThan => IntCC::SignedLessThanOrEqual,
            IntCC::SignedGreaterThanOrEqual => IntCC::SignedLessThan,
            _ => return None,
        })
    }

    /// Detect inner `while (arr[key] <cmp> bound)` loops whose every predecessor
    /// just executed `Step::Store(arr, key, _)` in the same basic block (crossing
    /// only `Jump` or budgeted `Iteration`).
    ///
    /// Peeling the load+compare into each predecessor's `flow()` eliminates the
    /// header block, bounds check, address calculation, and reload on both entry
    /// and backedge, and passes `(elem_val, elem_addr)` straight into the loop body.
    fn find_peeled_inner_headers(
        &mut self,
        pred_count: &[u16],
        ops_end: usize,
    ) -> (Vec<bool>, FxHashMap<usize, PeeledInnerHeader>) {
        let mut skip_ops = vec![false; ops_end];
        let mut peeled_bodies = FxHashMap::default();
        if self.callee.is_some() {
            return (skip_ops, peeled_bodies);
        }
        let site = self.site;
        let budgeted_iter = self.preemption_guarded || self.outer_preemption_budgeted;

        for h in 1..ops_end {
            if skip_ops[h] || self.blocks[h].is_none() || pred_count[h] < 2 || h + 2 >= ops_end {
                continue;
            }
            let Some(state_h) = self.layout.states[h] else {
                continue;
            };
            let Some(operands_h) = self.layout.operand_states[h].as_ref() else {
                continue;
            };
            let op_h = &site.operations[h];
            let Step::Load(elem_reg, obj_reg, key_reg, _) = op_h.step else {
                continue;
            };
            if op_h.branch.is_some() || op_h.next != Target::Inside(h + 1) {
                continue;
            }
            let (array, elem_kind) = self.layout.element_of(&state_h, obj_reg);
            if elem_kind != Kind::Int || (self.appendable_arrays & (1_u64 << array)) != 0 {
                continue;
            }
            if !state_h[usize::from(key_reg)].is_some_and(|held| held.kind == Kind::Int) {
                continue;
            }

            if pred_count[h + 1] != 1 || self.blocks[h + 1].is_some() {
                continue;
            }
            let op_1 = &site.operations[h + 1];
            if op_1.branch.is_some() || op_1.next != Target::Inside(h + 2) {
                continue;
            }
            let Some(state_1) = self.layout.states[h + 1] else {
                continue;
            };
            let (b_reg, bound) = match op_1.step {
                Step::Constant(b_reg, Kind::Int, bits) => (b_reg, PeeledBound::Const(bits as i32)),
                Step::Hoisted(b_reg, source) => {
                    let idx = self.layout.find(source);
                    if self.inputs[idx].is_none() {
                        continue;
                    }
                    (b_reg, PeeledBound::Input(idx))
                }
                Step::Named(b_reg, b_obj, ic, length) => {
                    let Some(Held {
                        kind: Kind::Object(object),
                        ..
                    }) = state_1[usize::from(b_obj)]
                    else {
                        continue;
                    };
                    let idx = self.layout.find(Source::Named {
                        object,
                        code: 0,
                        ic,
                        length,
                    });
                    if self.inputs[idx].is_none() {
                        continue;
                    }
                    (b_reg, PeeledBound::Input(idx))
                }
                _ => continue,
            };
            if b_reg == elem_reg || b_reg == key_reg {
                continue;
            }

            let cmp_idx = h + 2;
            if pred_count[cmp_idx] != 1 || self.blocks[cmp_idx].is_some() {
                continue;
            }
            let op_cmp = &site.operations[cmp_idx];
            let Step::Compare(lhs, rhs, cc) = op_cmp.step else {
                continue;
            };
            let Some(branch_target) = op_cmp.branch else {
                continue;
            };
            let Some(state_cmp) = self.layout.states[cmp_idx] else {
                continue;
            };
            if !state_cmp[usize::from(lhs)].is_some_and(|held| held.kind == Kind::Int)
                || !state_cmp[usize::from(rhs)].is_some_and(|held| held.kind == Kind::Int)
            {
                continue;
            }
            let Some(branch_cc) = (if lhs == elem_reg && rhs == b_reg {
                Some(cc)
            } else if lhs == b_reg && rhs == elem_reg {
                Self::swap_int_cc(cc)
            } else {
                None
            }) else {
                continue;
            };
            let (body_idx, exit_target, exit_cc) = if op_cmp.next == Target::Inside(cmp_idx + 1)
                && cmp_idx + 1 < ops_end
                && pred_count[cmp_idx + 1] == 1
                && self.blocks[cmp_idx + 1].is_some()
            {
                (cmp_idx + 1, branch_target, branch_cc)
            } else if let Target::Inside(b) = branch_target
                && b > cmp_idx
                && b < ops_end
                && pred_count[b] == 1
                && self.blocks[b].is_some()
                && let Some(exit_cc) = Self::complement_int_cc(branch_cc)
            {
                (b, op_cmp.next, exit_cc)
            } else {
                continue;
            };
            if skip_ops[body_idx]
                || peeled_bodies.contains_key(&body_idx)
                || exit_target == Target::Inside(h)
                || exit_target == Target::Inside(body_idx)
            {
                continue;
            }
            let exit_live = match exit_target {
                Target::Inside(e) => site.operations[e].live,
                Target::Outside(e) => site.exits[e].1,
            };
            if ((site.operations[body_idx].live | exit_live) & (bit(elem_reg) | bit(b_reg))) != 0 {
                continue;
            }
            let Some(state_body) = self.layout.states[body_idx] else {
                continue;
            };
            let Some(ops_body) = self.layout.operand_states[body_idx].as_ref() else {
                continue;
            };
            if ops_body != operands_h {
                continue;
            }
            let body_live = site.operations[body_idx].live;
            let body_state_matches = (0..MAX_REGISTERS)
                .all(|r| (body_live & bit(r as u8)) == 0 || state_h[r] == state_body[r]);
            if !body_state_matches {
                continue;
            }

            // Every predecessor of `h` must be an unconditional edge preceded in
            // the same basic block by `Step::Store(arr, key_reg, _)`.
            let mut preds = 0_usize;
            let mut has_backedge = false;
            let mut all_preds_ok = true;
            for (p, pred_op) in site.operations[..ops_end].iter().enumerate() {
                if self.layout.states[p].is_none() {
                    continue;
                }
                let hits_next = pred_op.next == Target::Inside(h);
                let hits_branch = pred_op.branch == Some(Target::Inside(h));
                if !hits_next && !hits_branch {
                    continue;
                }
                if pred_op.branch.is_some() || !hits_next || (h..=cmp_idx).contains(&p) {
                    all_preds_ok = false;
                    break;
                }
                preds += 1;
                if p > cmp_idx {
                    has_backedge = true;
                }
                let mut cur = p;
                let mut matched = false;
                loop {
                    if (h..=cmp_idx).contains(&cur) {
                        break;
                    }
                    let cop = &site.operations[cur];
                    match cop.step {
                        Step::Store(s_obj, s_key, _) => {
                            let key_matches = if s_key == key_reg {
                                true
                            } else {
                                let mut a = s_key;
                                let mut b = key_reg;
                                let mut k = cur;
                                let mut same = false;
                                while k > 0
                                    && self.blocks[k].is_none()
                                    && pred_count[k] == 1
                                    && site.operations[k - 1].branch.is_none()
                                    && site.operations[k - 1].next == Target::Inside(k)
                                {
                                    k -= 1;
                                    match site.operations[k].step {
                                        Step::Move(dst, src) if dst == a => {
                                            a = src;
                                            if a == b {
                                                same = true;
                                                break;
                                            }
                                        }
                                        Step::Move(dst, src) if dst == b => {
                                            b = src;
                                            if a == b {
                                                same = true;
                                                break;
                                            }
                                        }
                                        step => {
                                            let (_, writes) = step.effects();
                                            let pair_mask =
                                                bit(usize::from(a)) | bit(usize::from(b));
                                            if (writes & pair_mask) != 0 {
                                                break;
                                            }
                                        }
                                    }
                                }
                                same
                            };
                            if key_matches
                                && let Some(st) = self.layout.states[cur]
                                && self.layout.element_of(&st, s_obj) == (array, Kind::Int)
                                && st[usize::from(s_key)].is_some_and(|held| held.kind == Kind::Int)
                            {
                                matched = true;
                            }
                            break;
                        }
                        Step::Jump => {}
                        Step::Iteration if budgeted_iter => {}
                        _ => break,
                    }
                    if cur == 0
                        || self.blocks[cur].is_some()
                        || pred_count[cur] != 1
                        || site.operations[cur - 1].branch.is_some()
                        || site.operations[cur - 1].next != Target::Inside(cur)
                    {
                        break;
                    }
                    cur -= 1;
                }
                if !matched {
                    all_preds_ok = false;
                    break;
                }
            }
            if !all_preds_ok || preds < 2 || !has_backedge {
                continue;
            }

            let body_block = self.blocks[body_idx].expect("peeled body block");
            self.builder.append_block_param(body_block, types::I32);
            self.builder.append_block_param(body_block, types::I64);
            self.blocks[h] = None;
            for flag in &mut skip_ops[h..=cmp_idx] {
                *flag = true;
            }
            let peeled = PeeledInnerHeader {
                exit_target,
                array,
                key_reg,
                bound,
                exit_cc,
                body_block,
            };
            self.peeled_headers.insert(h, peeled);
            peeled_bodies.insert(body_idx, peeled);
        }

        (skip_ops, peeled_bodies)
    }

    fn body(&mut self, operations: std::ops::Range<usize>) {
        type BlockCache = (
            FxHashMap<Value, IntRange>,
            FxHashMap<(usize, Value), Value>,
            FxHashMap<(usize, Value), Value>,
            FxHashMap<(u8, Value, Value), Value>,
        );
        let site = self.site;
        let ops_end = operations.end;
        let mut pred_count = vec![0_u16; site.operations.len()];
        if !pred_count.is_empty() {
            pred_count[0] = 1;
        }
        for (idx, op) in site.operations.iter().enumerate() {
            if self.layout.states[idx].is_none() {
                continue;
            }
            for succ in std::iter::once(op.next).chain(op.branch) {
                if let Target::Inside(target) = succ {
                    pred_count[target] = pred_count[target].saturating_add(1);
                }
            }
        }
        let (skip_ops, peeled_bodies) = if operations.start == 0 {
            self.find_peeled_inner_headers(&pred_count, ops_end)
        } else {
            (vec![false; ops_end], FxHashMap::default())
        };
        let mut saved_caches: FxHashMap<usize, BlockCache> = FxHashMap::default();
        for index in operations {
            if skip_ops[index] {
                continue;
            }
            let op = &site.operations[index];
            let Some(mut state) = self.layout.states[index] else {
                continue;
            };
            let mut operands = self.layout.operand_states[index]
                .clone()
                .expect("reached operands");
            if let Some(block) = self.blocks[index] {
                self.builder.switch_to_block(block);
                if let Some((ranges, addrs, elems, exprs)) = saved_caches.remove(&index) {
                    // Single-predecessor forward block whose unique predecessor was
                    // already emitted; sealing now lets `use_var` resolve straight to
                    // the dominating SSA `Value`s instead of creating deferred aliases.
                    self.builder.seal_block(block);
                    self.block_ranges = ranges;
                    self.checked_addr = addrs;
                    self.loaded_elems = elems;
                    self.expr_cse = exprs;
                    self.last_store = None;
                } else {
                    self.clear_block_cache();
                    if let Some(&peeled) = peeled_bodies.get(&index) {
                        let &[elem_val, elem_addr] = self.builder.block_params(block) else {
                            unreachable!("peeled body block params");
                        };
                        let key_val = self
                            .get_outer(usize::from(peeled.key_reg), Kind::Int)
                            .expect("peeled body key");
                        self.block_ranges.insert(
                            key_val,
                            IntRange {
                                min: 0,
                                max: i64::from(i32::MAX) - 1,
                            },
                        );
                        self.loaded_elems.insert((peeled.array, key_val), elem_val);
                        self.checked_addr.insert((peeled.array, key_val), elem_addr);
                    }
                }
                self.analyze_outer_block_truncation(index, ops_end);
            }
            let condition = self.operation(index, op, &mut state, &mut operands);
            let Some(condition) = condition else {
                // The next bytecode continues this block unless another
                // one can also reach it.
                let joined = match op.next {
                    Target::Inside(next) => {
                        next != index + 1
                            || self.blocks[next].is_some()
                            || self.peeled_headers.contains_key(&next)
                    }
                    Target::Outside(_) => true,
                };
                if joined {
                    if let Target::Inside(next) = op.next
                        && next > index
                        && next < ops_end
                        && pred_count[next] == 1
                        && self.blocks[next].is_some()
                        && !self.peeled_headers.contains_key(&next)
                        && !self.converts(&state, &operands, op.next)
                    {
                        saved_caches.insert(
                            next,
                            (
                                std::mem::take(&mut self.block_ranges),
                                std::mem::take(&mut self.checked_addr),
                                std::mem::take(&mut self.loaded_elems),
                                std::mem::take(&mut self.expr_cse),
                            ),
                        );
                    }
                    self.flow(&state, &operands, op.next);
                }
                continue;
            };
            let branch = op.branch.expect("branch target");
            let hoisted = self.hoisted_remaining;
            let mut edges = ArrayVec::<_, 2>::new();
            let [taken, fallthrough] = [branch, op.next].map(|target| {
                let leaving_hoisted = hoisted.is_some_and(|h| {
                    !matches!(target, Target::Inside(next) if (h.header..=h.last).contains(&next))
                });
                if !leaving_hoisted
                    && let Target::Inside(next) = target
                    && !self.peeled_headers.contains_key(&next)
                    && !self.converts(&state, &operands, target)
                {
                    if next > index
                        && next < ops_end
                        && pred_count[next] == 1
                        && self.blocks[next].is_some()
                    {
                        saved_caches.insert(
                            next,
                            (
                                self.block_ranges.clone(),
                                self.checked_addr.clone(),
                                self.loaded_elems.clone(),
                                self.expr_cse.clone(),
                            ),
                        );
                    }
                    return self.blocks[next].expect("branch target block");
                }
                let edge = self.builder.create_block();
                edges.push((edge, target, leaving_hoisted));
                edge
            });
            self.builder
                .ins()
                .brif(condition, taken, &[], fallthrough, &[]);
            for (edge, target, leaving_hoisted) in edges {
                self.builder.switch_to_block(edge);
                if leaving_hoisted && let Some(h) = hoisted {
                    let rem = self.builder.use_var(self.remaining);
                    let rem = self.builder.ins().isub(rem, h.trips);
                    self.builder.def_var(self.remaining, rem);
                }
                self.flow(&state, &operands, target);
            }
        }
        self.peeled_headers.clear();
        self.truncate_ops.clear();
        self.truncate_start = 0;
    }
}

struct TruncOp {
    step: Step,
    state: State,
    written: Option<(u8, Kind)>,
    live: u64,
    proven: bool,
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
        copy_dense: make_sig(
            &[
                types::I64,
                types::I64,
                types::I64,
                types::I64,
                types::I64,
                types::I8,
            ],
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
        refill_preemption: make_sig(
            &[types::I64, types::I64, types::I64, types::I8],
            Some(types::I64),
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
    let appendable_arrays = Emitter::compute_appendable_arrays(site, layout, &blocks);
    let max_callee_regs = layout
        .inlined_calls
        .values()
        .map(|call| usize::from(call.plan.register_count))
        .max()
        .unwrap_or(0);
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
            deopt_operands_slot: None,
            deopt_callee_inputs_slot: None,
            deopt_callee_regs_slot: None,
            deopt_callee_frame_slot: None,
            out_view_slot: None,
            max_callee_regs,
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
        outer_reg_ranges: [None; MAX_REGISTERS],
        outer_proven_ops: Vec::new(),
        callee_proven_spans: FxHashMap::default(),
        callee_proven_positive: FxHashMap::default(),
        outer_preemption_budgeted: false,
        ssa_low_mask: FxHashMap::default(),
        ssa_rshift: FxHashMap::default(),
        block_ranges: FxHashMap::default(),
        checked_addr: FxHashMap::default(),
        loaded_elems: FxHashMap::default(),
        last_store: None,
        expr_cse: FxHashMap::default(),
        wide_mac_dirty: None,
        wide_mac_dirty_readonly: false,
        peeled_headers: FxHashMap::default(),
        outer_neg_zero_obs: Emitter::compute_outer_neg_zero_obs(site),
        proven: Vec::new(),
        proven_start: 0,
        preemption_guarded: false,
        hoisted_remaining: None,
        truncate_ops: Vec::new(),
        truncate_start: 0,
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
    // Loops with captured `Source::Binding` inputs (e.g. closure numerical kernels)
    // already pay a C helper call per binding in `prologue_fast` and benefit from
    // keeping zero call instructions in the compiled loop function (`Mode::Standard`)
    // for optimal FP/GPR register allocation across long iteration counts.
    let has_binding_inputs = layout
        .inputs
        .iter()
        .any(|input| matches!(input.source, Source::Binding(_)));
    if site.has_calls || site.use_deopt || (!has_binding_inputs && function.is_some()) {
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
        outer_reg_ranges: [None; MAX_REGISTERS],
        outer_proven_ops: Vec::new(),
        callee_proven_spans: FxHashMap::default(),
        callee_proven_positive: FxHashMap::default(),
        outer_preemption_budgeted: false,
        ssa_low_mask: FxHashMap::default(),
        ssa_rshift: FxHashMap::default(),
        block_ranges: FxHashMap::default(),
        checked_addr: FxHashMap::default(),
        loaded_elems: FxHashMap::default(),
        last_store: None,
        expr_cse: FxHashMap::default(),
        wide_mac_dirty: None,
        wide_mac_dirty_readonly: false,
        peeled_headers: FxHashMap::default(),
        outer_neg_zero_obs: Emitter::compute_outer_neg_zero_obs(site),
        proven: Vec::new(),
        proven_start: 0,
        preemption_guarded: false,
        hoisted_remaining: None,
        truncate_ops: Vec::new(),
        truncate_start: 0,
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
        fast_entry: None,
        deps: KernelDeps::default(),
        inputs: layout.inputs.into_iter().collect(),
        register_inputs,
        arrays: layout.arrays,
        exits,
    })
}
