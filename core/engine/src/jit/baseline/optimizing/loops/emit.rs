//! Machine code for a loop with inferred representations.

use std::{mem::offset_of, ptr};

use arrayvec::ArrayVec;
use boa_gc::{Gc, WeakGc};
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlags, SigRef, StackSlot, StackSlotData, StackSlotKind, Type,
    Value,
    condcodes::{CondCode, FloatCC, IntCC},
    types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{Linkage, Module};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    Context, JsObject, JsValue,
    builtins::function::OrdinaryFunction,
    object::{
        IndexedProperties, ObjectStorage, PropertyMap,
        internal_methods::{
            VTABLE_MASK_BORROW_OR_NOT_READS_NAMED, VTABLE_TAG_ARRAY, VTABLE_TAG_ORDINARY,
        },
        shape::Shape,
    },
};

use super::{
    super::{
        super::{
            primitive::{checked_integer_arithmetic, product_is_negative_zero},
            property::{
                ReadReceiver, WriteReceiver, fixed_named_slot, inherited_slot,
                readable_dense_storage,
            },
        },
        Activation as OptActivation, MAX_CODE_BYTES, MAX_ROOTS, RootSlots, Value as NativeValue,
        clone_root,
    },
    Activation, ArrayStorage, Binary, CalleeDeoptFrame, CalleeGuard, CalleePlan, CalleeStep, Entry,
    Exit, Failure, FastFunction, Kernel, KernelDeps, Kind, LoopOperation, MAX_ARRAYS,
    MAX_CALL_ARGS, MAX_CALL_FRAMES, MAX_LOOP_OPERANDS, MAX_MUTABLE_SLOTS, MAX_REGISTERS, MAX_WORK,
    Site, Source, Step, Target, Tier, TypedArrayKind, View,
    analysis::{CalleeCall, Held, InlinedCall, Layout, OperandState, State, write as write_state},
    append_fast_dense, bit,
    bounds::{Affine, Base, Bounds, CopyLoop, Fill, GuardedIv, IntegerSum, SumMode, WideMac},
    copy_fast_dense, fast_binding_env_poison_flag, fill_fast_dense, fill_fast_dense_view,
    finish_fast_deopt_callee, finish_fast_deopt_outer, finish_fast_failure, read_fast_array_length,
    read_fast_binding, read_fast_global_fallback, read_fast_holey_i32, read_fast_string,
    read_fast_typed_view, refill_fast_preemption,
};

const MAX_IR: usize = 12_288;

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum CheckedCallee {
    Exact(u64),
    Ordinary { code_index: usize, empty_env: bool },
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
            Self::Undefined | Self::Null | Self::Object(_) | Self::String(_) => None,
        }
    }
}

extern "C" fn remainder(lhs: f64, rhs: f64) -> f64 {
    (lhs % rhs).copysign(lhs)
}

#[derive(Clone, Copy)]
struct Operand(Kind, Value);

#[derive(Clone, Copy)]
enum Comparison {
    /// A relational operator or strict equality.
    Direct,
    LooseEquality,
    /// Conditional jumps use the inverted relation, including unordered inputs.
    Branch,
}

/// Keep the original comparison available to both the branch and range
/// analysis, including for `JumpIfFalse` and short-circuit operators.
struct BranchCondition {
    value: Value,
    sense: bool,
}

impl BranchCondition {
    /// Pair each successor with the truth of the original condition on that
    /// edge. Cranelift takes the true successor first.
    fn successors<T>(&self, branch: T, next: T) -> [(T, bool); 2] {
        let (yes, no) = if self.sense {
            (branch, next)
        } else {
            (next, branch)
        };
        [(yes, true), (no, false)]
    }
}

struct FastSigs {
    append_dense: SigRef,
    fill_dense: SigRef,
    fill_dense_view: SigRef,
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
    read_string: SigRef,
    read_holey_i32: SigRef,
    read_typed_view: SigRef,
}

const EXIT_CTX_OPT_ACTIVATION: i32 = 0;
const EXIT_CTX_REGISTERS: i32 = 8;
const EXIT_CTX_LOOP_ITERS: i32 = 16;
const EXIT_CTX_LIMIT: i32 = 24;
const EXIT_CTX_SIZE: u32 = 32;

type FixedSlotCache = FxHashMap<(usize, (i64, usize), u64, u32), (Value, Value)>;

#[allow(clippy::large_enum_variant)]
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
        deopt_callee_inputs_slots: [Option<StackSlot>; MAX_CALL_FRAMES],
        deopt_callee_regs_slots: [Option<StackSlot>; MAX_CALL_FRAMES],
        deopt_callee_operands_slots: [Option<StackSlot>; MAX_CALL_FRAMES],
        deopt_callee_frame_slots: [Option<StackSlot>; MAX_CALL_FRAMES],
        out_view_slot: Option<StackSlot>,
        mutable_slot_ptrs: Option<StackSlot>,
        max_callee_regs: usize,
        input_pair_meta: Vec<Option<(i32, bool)>>,
        outer_iters: Option<Variable>,
        function: &'a FastFunction<'a>,
        realm_ptr: usize,
        deps: &'a mut KernelDeps,
        sigs: FastSigs,
    },
}

struct CalleeEmitState<'a> {
    caller_ci: usize,
    caller_state: State,
    caller_acc: Kind,
    caller_operands: OperandState,
    call: &'a InlinedCall,
    callee_blocks: Vec<Option<Block>>,
    callee_regs: [[Option<Variable>; 3]; MAX_REGISTERS],
    callee_operands: [[Option<Variable>; 3]; MAX_LOOP_OPERANDS],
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
    /// Shared cold continuation block that spills this frame's uniform registers
    /// and writes common `CalleeDeoptFrame` fields before jumping to `deopt_ancestors`.
    /// Parameterized by `(pc: I32, failure: I8, ops_len: I8, live: I64, acc_bits: I64, acc_owner: I64)`.
    deopt_body: Option<Block>,
    /// Register kinds that are identical at every reachable op in this callee where
    /// the register is live, allowing their spilling to be hoisted into `deopt_body`.
    uniform_reg_kinds: [Option<Kind>; MAX_REGISTERS],
    /// Shared cold continuation block that spills this frame's invariant header
    /// (`parent`, `callee_inputs`, `callee_code_id`) and unwinds ancestor frames
    /// up to `finish_fast_deopt_callee`, parameterized by `(leaf_frame_ptr: I64)`.
    deopt_ancestors: Option<Block>,
    /// Callee operation indices whose `Step::Load` is a carry-check header that may
    /// read a temporarily-overflowed element before reducing it; must not assume
    /// `[0, full_mask]` on `block_clean_ranges`.
    guarded_dirty_loads: Vec<bool>,
    /// Scoped proven integer ranges for registers during an active hoisted callee loop.
    loop_reg_ranges: [Option<IntRange>; MAX_REGISTERS],
    /// Scoped proven integer ranges for SSA values (inputs/mut-props) during a hoisted callee loop.
    loop_val_ranges: ArrayVec<(Value, IntRange), 4>,
    /// Scoped proven integer ranges for loop-invariant mutable properties during a hoisted callee loop.
    loop_mut_prop_ranges: [Option<IntRange>; MAX_MUTABLE_SLOTS],
    /// Per-nested-call-site bitmask of `Bounds::spans` indices hoisted to a callee loop preheader.
    nested_proven_spans: FxHashMap<usize, u64>,
    /// Nested inlined call sites whose `trips >= 1` is proven by a callee loop guard.
    nested_proven_positive: FxHashMap<usize, bool>,
    /// Deferred merged carry range `(exit_target, carry_reg, range)` applied when
    /// `callee_body_skip` switches to `callee_blocks[exit_target]`.
    pending_carry_range: Option<(usize, u8, IntRange)>,
}

#[allow(clippy::struct_excessive_bools)]
struct Emitter<'a, 'b> {
    builder: &'a mut FunctionBuilder<'b>,
    site: &'a Site,
    layout: &'a Layout,
    mode: Mode<'a>,
    remainder: SigRef,
    inputs: Vec<Option<Value>>,
    /// Guarded string inputs: `input_index -> (data_ptr: I64, len: I32, kind: I32)`.
    strings: FxHashMap<u8, (Value, Value, Value)>,
    /// The data and the length of each borrowed array.
    views: ArrayVec<(Value, Value), MAX_ARRAYS>,
    /// Mutable `(data, len)` variables for arrays with cold `index == len` dense append.
    view_vars: ArrayVec<Option<(Variable, Variable)>, MAX_ARRAYS>,
    /// Scalarized numeric properties followed by mutable captured bindings.
    mutable_vars: ArrayVec<(Variable, Kind), MAX_MUTABLE_SLOTS>,
    /// Bitmask of arrays eligible for cold `index == len` dense append in outer `Step::Store`.
    appendable_arrays: u64,
    blocks: Vec<Option<Block>>,
    registers: [[Option<Variable>; 3]; MAX_REGISTERS],
    operands: [[Option<Variable>; 3]; MAX_LOOP_OPERANDS],
    callee_stack: Vec<CalleeEmitState<'a>>,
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
    /// Hoisted outer/callee iteration accounting for `outer_preemption_budgeted` loops.
    outer_hoisted_iters: Option<OuterHoistedIters>,
    /// Hoisted iteration accounting for an active hoisted callee outer loop.
    callee_hoisted_iters: Option<CalleeHoistedIters>,
    /// Flow-insensitive tracking of `x & c` (`c >= 0`) for `WideMac` `xl`/`xh` fusion.
    ssa_low_mask: FxHashMap<Value, (Value, i64)>,
    /// Flow-insensitive tracking of `x >> s` for `WideMac` `xl`/`xh` fusion.
    ssa_rshift: FxHashMap<Value, (Value, u32)>,
    /// Flow-insensitive tracking of integer comparisons `(lhs, rhs, cc)` for branch range refinement.
    ssa_compares: FxHashMap<Value, (Value, Value, IntCC)>,
    /// Per-block refined integer ranges (e.g. from array bounds checks and branch conditions).
    block_ranges: FxHashMap<Value, IntRange>,
    /// Per-block integer ranges valid assuming `wide_mac_dirty` is clean (`(dirty & !full_mask) == 0`).
    block_clean_ranges: FxHashMap<Value, IntRange>,
    /// Per-block checked array element address keyed by `(array, key_i32)`.
    checked_addr: FxHashMap<(usize, Value), Value>,
    /// Per-block loaded array elements `(array, key_i32) -> val` (invalidated on stores).
    loaded_elems: FxHashMap<(usize, Value), Value>,
    /// Per-block integer `Add`/`Sub` CSE `(op_tag, lhs, rhs) -> result`.
    expr_cse: FxHashMap<(u8, Value, Value), Value>,
    /// Bitmask of read-only arrays guarded in `prologue_fast` to not alias any written array.
    non_aliased_ro: u64,
    /// Bitmask of read-only `WideMac` arrays guarded clean (`0..=full_mask`) in `prologue_fast`.
    clean_ro_arrays: u64,
    /// Outer-loop monotonic OR-accumulator dirty-limb tracker for unchecked `WideMac` loops.
    wide_mac_dirty: Option<WideMacDirty>,
    /// True if any emitted instruction OR'd a potentially dirty value into `wide_mac_dirty`.
    wide_mac_dirty_written: bool,
    /// `(brif_inst, clean_target)` pairs emitted for `wide_mac_dirty` checks.
    wide_mac_dirty_branches: Vec<(cranelift_codegen::ir::Inst, Block)>,
    /// Deferred store awaiting branch refinement or overwrite before OR'ing into `wide_mac_dirty`.
    pending_dirty: Option<PendingDirty>,
    /// Inner `while (arr[key] >= bound)` loop headers peeled onto predecessor stores.
    peeled_headers: FxHashMap<usize, PeeledInnerHeader>,
    /// Max clean upper bound of `elem_val` across forward predecessors of each peeled `body_idx`.
    peeled_forward_clean_max: FxHashMap<usize, Option<i64>>,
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
    /// Loop-invariant register proven equal to `1` / `1.0` inside the active
    /// unit-multiplier specialized inner loop (`x * 1.0 === x` in IEEE-754).
    unit_mul_reg: Option<u8>,
    /// Pointer-increment LSR variables `(ptr_var, step_bytes)` active in the current guarded loop.
    lsr_vars: Vec<(Variable, i64)>,
    /// Per-op LSR mapping `(var_idx, byte_offset)` indexed by `op_idx - proven_start`.
    lsr_accesses: Vec<Option<(usize, i32)>>,
    /// Backedge `(last_op, header_op)` where active `lsr_vars` are incremented.
    lsr_backedge: Option<(usize, usize)>,
    /// Per-block loaded elements via LSR pointers `(array, var_idx, byte_offset) -> val`.
    lsr_loaded_elems: FxHashMap<(usize, usize, i32), Value>,
    /// Per-block mask of `Add`/`Sub`/`Mul` ops safe to emit as wrapping `i32` (bitwise-sink).
    truncate_ops: Vec<bool>,
    truncate_start: usize,
    /// Bitmask of arrays that may have grown inside the active inlined callee.
    callee_grew_arrays: u64,
    /// Set when emitted IR exceeds `MAX_IR` so `compile_fast` can abort before finalizing.
    ir_budget_exceeded: bool,
}

#[derive(Clone)]
struct OuterHoistedIters {
    iv: usize,
    iv_init_64: Value,
    bound_64: Value,
    aux_64: Option<Value>,
    outer_trips: Value,
    cmp_idx: usize,
    iv_write_idx: usize,
    outer_iter_idx: usize,
    inner_iter_idx: Option<usize>,
    carry_iters: Option<Variable>,
    calls: Vec<(usize, i64, i64, i64, i64)>,
    sum_iv: i64,
    sum_bound: i64,
    sum_aux: i64,
    sum_off: i64,
}

#[derive(Clone, Copy, Debug)]
struct CalleeTopLoop {
    start: usize,
    entry: usize,
    last: usize,
}

#[derive(Clone)]
struct CalleeHoistedIters {
    depth: usize,
    iv: usize,
    iv_init_64: Value,
    bound_64: Value,
    aux_64: Option<Value>,
    outer_trips: Value,
    start: usize,
    entry: usize,
    cmp_idx: usize,
    iv_write_idx: usize,
    outer_iter_idx: usize,
    inner_iter_idx: Option<usize>,
    carry_iters: Option<Variable>,
    calls: Vec<(usize, i64, i64, i64, i64)>,
    sum_iv: i64,
    sum_bound: i64,
    sum_aux: i64,
    sum_off: i64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CalleeBoundSrc {
    Input(usize),
    Reg(usize),
    MutProp(usize),
}

struct CalleeOuterLoopPlan {
    start: usize,
    entry: usize,
    last: usize,
    cmp_idx: usize,
    exit_target: usize,
    iv: usize,
    iv_write_idx: usize,
    bound_src: CalleeBoundSrc,
    sub_const: i64,
    strict_lt: bool,
    aux_src: Option<CalleeBoundSrc>,
    aux_used: bool,
    array_reqs: Vec<Vec<(i64, i64, i64)>>,
    proven_ops: Vec<bool>,
    nested_proven_spans: FxHashMap<usize, u64>,
    nested_proven_positive: FxHashMap<usize, bool>,
    preempt: Option<CalleePreemptPlan>,
}

struct CalleePreemptPlan {
    call_trips_bound_sum: i64,
    call_trips_aux_sum: i64,
    call_trips_const_sum: i64,
    inner_bound_arr: Option<usize>,
    header_iter: bool,
    hoisted_iters: Option<CalleeHoistedItersPlan>,
}

struct CalleeHoistedItersPlan {
    outer_iter_idx: usize,
    inner_iter_idx: Option<usize>,
    calls: Vec<(usize, i64, i64, i64, i64)>,
    sum_iv: i64,
    sum_bound: i64,
    sum_aux: i64,
    sum_off: i64,
}

#[derive(Clone, Copy)]
struct WideMacDirty {
    var: Variable,
    shift: u8,
    arrays_mask: u64,
}

#[derive(Clone, Copy)]
struct PendingDirty {
    array: usize,
    key_reg: u8,
    key_val: Value,
    store_val: Value,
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
    body_idx: usize,
    backedge_clean_max: Option<i64>,
}

#[derive(Clone, Copy)]
enum PregrowValSrc {
    Const(i64),
    RoArray(usize),
    WideMacRet(u8),
    LowMaskRo(usize, i64),
    RShiftRo(usize, u32),
}

struct PregrowCandidate {
    array: usize,
    store_idx: usize,
    runs: Value,
    start: Value,
    end: Value,
    outer_loads: Vec<usize>,
    callee_spans: Vec<(usize, u64)>,
    required_clean_ro: u64,
    required_wide_mac_shift: Option<u8>,
    store_val_src: Option<PregrowValSrc>,
}

impl<'a> Emitter<'a, '_> {
    fn callee(&self) -> Option<&CalleeEmitState<'a>> {
        self.callee_stack.last()
    }

    fn callee_mut(&mut self) -> Option<&mut CalleeEmitState<'a>> {
        self.callee_stack.last_mut()
    }

    fn outer_variable(&mut self, register: usize, kind: Kind) -> Option<Variable> {
        let (lane, ty) = kind.lane()?;
        if let Some(variable) = self.registers[register][lane] {
            return Some(variable);
        }
        let variable = self.builder.declare_var(ty);
        self.registers[register][lane] = Some(variable);
        Some(variable)
    }

    fn outer_operand_variable(&mut self, slot: usize, kind: Kind) -> Option<Variable> {
        let (lane, ty) = kind.lane()?;
        if let Some(variable) = self.operands[slot][lane] {
            return Some(variable);
        }
        let variable = self.builder.declare_var(ty);
        self.operands[slot][lane] = Some(variable);
        Some(variable)
    }

    fn callee_reg_var_at(&mut self, depth: usize, register: usize, kind: Kind) -> Option<Variable> {
        let (lane, ty) = kind.lane()?;
        if let Some(variable) = self.callee_stack[depth].callee_regs[register][lane] {
            return Some(variable);
        }
        let variable = self.builder.declare_var(ty);
        self.callee_stack[depth].callee_regs[register][lane] = Some(variable);
        Some(variable)
    }

    fn callee_operand_var_at(&mut self, depth: usize, slot: usize, kind: Kind) -> Option<Variable> {
        let (lane, ty) = kind.lane()?;
        if let Some(variable) = self.callee_stack[depth].callee_operands[slot][lane] {
            return Some(variable);
        }
        let variable = self.builder.declare_var(ty);
        self.callee_stack[depth].callee_operands[slot][lane] = Some(variable);
        Some(variable)
    }

    fn callee_acc_var_at(&mut self, depth: usize, kind: Kind) -> Option<Variable> {
        let (lane, ty) = kind.lane()?;
        if let Some(variable) = self.callee_stack[depth].callee_acc[lane] {
            return Some(variable);
        }
        let variable = self.builder.declare_var(ty);
        self.callee_stack[depth].callee_acc[lane] = Some(variable);
        Some(variable)
    }

    fn get_callee_reg_at(&mut self, depth: usize, register: usize, kind: Kind) -> Option<Value> {
        let var = self.callee_reg_var_at(depth, register, kind)?;
        let raw = self.builder.use_var(var);
        Some(self.builder.func.dfg.resolve_aliases(raw))
    }

    fn get_callee_operand_at(&mut self, depth: usize, slot: usize, kind: Kind) -> Option<Value> {
        let var = self.callee_operand_var_at(depth, slot, kind)?;
        let raw = self.builder.use_var(var);
        Some(self.builder.func.dfg.resolve_aliases(raw))
    }

    fn get_callee_acc_at(&mut self, depth: usize, kind: Kind) -> Option<Value> {
        let var = self.callee_acc_var_at(depth, kind)?;
        let raw = self.builder.use_var(var);
        Some(self.builder.func.dfg.resolve_aliases(raw))
    }

    fn operand_variable(&mut self, slot: usize, kind: Kind) -> Option<Variable> {
        if let Some(depth) = self.callee_stack.len().checked_sub(1) {
            return self.callee_operand_var_at(depth, slot, kind);
        }
        self.outer_operand_variable(slot, kind)
    }

    fn set_operand_slot(&mut self, slot: usize, kind: Kind, value: Option<Value>) {
        if let Some(variable) = self.operand_variable(slot, kind) {
            self.builder
                .def_var(variable, value.expect("unboxed operand"));
        }
    }

    fn get_operand_slot(&mut self, slot: usize, kind: Kind) -> Option<Value> {
        let variable = self.operand_variable(slot, kind)?;
        let val = self.builder.use_var(variable);
        Some(self.builder.func.dfg.resolve_aliases(val))
    }

    fn get_outer_operand_slot(&mut self, slot: usize, kind: Kind) -> Option<Value> {
        let variable = self.outer_operand_variable(slot, kind)?;
        let val = self.builder.use_var(variable);
        Some(self.builder.func.dfg.resolve_aliases(val))
    }

    fn variable(&mut self, register: usize, kind: Kind) -> Option<Variable> {
        if let Some(depth) = self.callee_stack.len().checked_sub(1) {
            return self.callee_reg_var_at(depth, register, kind);
        }
        self.outer_variable(register, kind)
    }

    fn clear_block_cache(&mut self) {
        self.block_ranges.clear();
        self.block_clean_ranges.clear();
        self.checked_addr.clear();
        self.loaded_elems.clear();
        self.lsr_loaded_elems.clear();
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

    fn store_is_appendable(
        site: &Site,
        layout: &Layout,
        blocks: &[Option<Block>],
        index: usize,
    ) -> bool {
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
        // Conditional stores in a loop that tracks a mutable length/cursor property
        // (e.g. `this_array[this.t++] = x` in `if/else`) grow the array sequentially.
        if !layout.mutable_props.is_empty() {
            return true;
        }
        // Conditional stores to a write-only, non-aliased output array in a call-free
        // loop (e.g. `if (cond) out[k++] = x`) build an output array sequentially.
        if !site.has_calls
            && let Some(state) = layout.states[index]
        {
            let (target_array, _) = layout.element_of(&state, object);
            let aliased = layout
                .array_aliases
                .iter()
                .any(|&(a, b)| usize::from(a) == target_array || usize::from(b) == target_array);
            if !aliased {
                let array_is_read = site.operations.iter().enumerate().any(|(i, op)| {
                    matches!(op.step, Step::Load(_, load_obj, _, _)
                        if layout.states[i].is_some_and(|st| {
                            matches!(st[usize::from(load_obj)], Some(h) if matches!(h.kind, Kind::Object(_)))
                                && layout.element_of(&st, load_obj).0 == target_array
                        }))
                });
                if !array_is_read {
                    return true;
                }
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

    fn callee_store_is_appendable(layout: &Layout, call: &InlinedCall, index: usize) -> bool {
        let ops = &call.plan.operations;
        let CalleeStep::Loop(Step::Store(object, key, _)) = ops[index].step else {
            return false;
        };
        let mut tracked_key = key;
        let mut from_mutable_prop = false;
        let mut cursor = index;
        while cursor > 0 {
            let is_target = ops.iter().any(|op| {
                op.branch == Some(cursor) || (op.next == Some(cursor) && op.branch.is_some())
            });
            if is_target {
                break;
            }
            cursor -= 1;
            let CalleeStep::Loop(step) = ops[cursor].step else {
                break;
            };
            if let Step::Load(_, load_obj, load_key, _) = step
                && load_obj == object
                && load_key == key
            {
                return false;
            }
            match step {
                Step::Move(dst, src) if dst == tracked_key => {
                    tracked_key = src;
                    continue;
                }
                Step::Named(dst, prop_obj, ic, false) if dst == tracked_key => {
                    if let Some(st) = call.states[cursor]
                        && let Some(held) = st[usize::from(prop_obj)]
                        && let Kind::Object(obj_idx) = held.kind
                        && layout
                            .mutable_prop_of(obj_idx, call.code_index, ic)
                            .is_some()
                    {
                        from_mutable_prop = true;
                    }
                    break;
                }
                _ => {}
            }
            let (_, writes) = step.effects();
            if (writes & (bit(object) | bit(tracked_key))) != 0 {
                break;
            }
        }
        from_mutable_prop
    }

    fn compute_appendable_arrays(site: &Site, layout: &Layout, blocks: &[Option<Block>]) -> u64 {
        let can_append = |array: usize| {
            let arr_input = layout.arrays[array].input;
            !layout.arrays[array].is_typed()
                && !layout.inputs.iter().any(|input| {
                    matches!(
                        input.source,
                        Source::Named {
                            object: len_obj,
                            length: true,
                            ..
                        } if len_obj == arr_input
                    )
                })
        };
        let mut mask = 0_u64;
        if layout.phase_count == 1 {
            for (index, op) in site.operations.iter().enumerate() {
                if let Step::Store(object, _, _) = op.step
                    && let Some(state) = layout.states[index]
                    && Self::store_is_appendable(site, layout, blocks, index)
                {
                    let (array, _) = layout.element_of(&state, object);
                    if can_append(array) {
                        mask |= 1_u64 << array;
                    }
                }
            }
        }
        layout.for_each_inlined_call(|call| {
            let (first_loop_header, _, _) = Self::compute_callee_reg_analysis(call);
            if let Some((bounds, _)) = Bounds::for_callee(call, first_loop_header, layout)
                && let Some(fill) = &bounds.fill
                && can_append(fill.array)
            {
                mask |= 1_u64 << fill.array;
            }
            if !layout.mutable_props.is_empty() {
                for (ci, cop) in call.plan.operations.iter().enumerate() {
                    if let CalleeStep::Loop(Step::Store(object, _, _)) = cop.step
                        && let Some(state) = call.states[ci]
                        && Self::callee_store_is_appendable(layout, call, ci)
                    {
                        let (array, _) = layout.element_of(&state, object);
                        if can_append(array) {
                            mask |= 1_u64 << array;
                        }
                    }
                }
            }
        });
        mask
    }

    fn range_of(&self, value: Value) -> IntRange {
        let mut base = self
            .ssa_ranges
            .get(&value)
            .copied()
            .unwrap_or(IntRange::ANY);
        if let Some(&refined) = self.block_ranges.get(&value) {
            base = base.intersect(refined);
        }
        for callee in &self.callee_stack {
            for &(v, range) in &callee.loop_val_ranges {
                if v == value {
                    base = base.intersect(range);
                }
            }
        }
        base
    }

    fn clean_range_of(&self, value: Value) -> IntRange {
        let base = self.range_of(value);
        match self.block_clean_ranges.get(&value) {
            Some(&refined) => base.intersect(refined),
            None => base,
        }
    }

    fn invalidate_loaded_elems_for_store(&mut self, written_array: Option<usize>) {
        let keep_mask = self.non_aliased_ro;
        if keep_mask == 0 {
            self.loaded_elems.clear();
            self.lsr_loaded_elems.clear();
        } else {
            self.loaded_elems.retain(|&(arr, _), _| {
                written_array != Some(arr) && (keep_mask & (1_u64 << arr)) != 0
            });
            self.lsr_loaded_elems.retain(|&(arr, _, _), _| {
                written_array != Some(arr) && (keep_mask & (1_u64 << arr)) != 0
            });
        }
    }

    fn refine_compare_ranges(
        ranges: &mut FxHashMap<Value, IntRange>,
        base_range: impl Fn(Value) -> IntRange,
        lhs: Value,
        rhs: Value,
        cc: IntCC,
    ) {
        let lr = base_range(lhs);
        let rr = base_range(rhs);
        let (new_l, new_r) = match cc {
            IntCC::Equal => {
                let inter = lr.intersect(rr);
                (Some(inter), Some(inter))
            }
            IntCC::SignedLessThan => (
                Some(lr.intersect(IntRange {
                    min: i64::from(i32::MIN),
                    max: rr.max.saturating_sub(1).max(i64::from(i32::MIN)),
                })),
                Some(rr.intersect(IntRange {
                    min: lr.min.saturating_add(1).min(i64::from(i32::MAX)),
                    max: i64::from(i32::MAX),
                })),
            ),
            IntCC::SignedLessThanOrEqual => (
                Some(lr.intersect(IntRange {
                    min: i64::from(i32::MIN),
                    max: rr.max,
                })),
                Some(rr.intersect(IntRange {
                    min: lr.min,
                    max: i64::from(i32::MAX),
                })),
            ),
            IntCC::SignedGreaterThan => (
                Some(lr.intersect(IntRange {
                    min: rr.min.saturating_add(1).min(i64::from(i32::MAX)),
                    max: i64::from(i32::MAX),
                })),
                Some(rr.intersect(IntRange {
                    min: i64::from(i32::MIN),
                    max: lr.max.saturating_sub(1).max(i64::from(i32::MIN)),
                })),
            ),
            IntCC::SignedGreaterThanOrEqual => (
                Some(lr.intersect(IntRange {
                    min: rr.min,
                    max: i64::from(i32::MAX),
                })),
                Some(rr.intersect(IntRange {
                    min: i64::from(i32::MIN),
                    max: lr.max,
                })),
            ),
            _ => (None, None),
        };
        if let Some(r) = new_l
            && (r.min > lr.min || r.max < lr.max)
        {
            ranges.insert(lhs, r);
        }
        if let Some(r) = new_r
            && (r.min > rr.min || r.max < rr.max)
        {
            ranges.insert(rhs, r);
        }
    }

    /// True if straight-line execution starting at `start_idx` unconditionally
    /// overwrites `array[key_reg]` before any branch, call, normal exit, write
    /// to `key_reg`, or uncached load from `array`.
    fn target_unconditionally_overwrites(
        &self,
        start_idx: usize,
        array: usize,
        key_reg: u8,
        has_loaded_key: bool,
    ) -> bool {
        if self.layout.phase_count > 1 {
            return false;
        }
        let mut key_mask = bit(usize::from(key_reg));
        let mut idx = start_idx;
        for _ in 0..16 {
            let Some(op) = self.site.operations.get(idx) else {
                return false;
            };
            let Some(state) = self.layout.states[idx] else {
                return false;
            };
            match op.step {
                Step::Store(obj, k, _) => {
                    let (arr, kind) = self.layout.element_of(&state, obj);
                    if arr == array && kind == Kind::Int && (key_mask & bit(usize::from(k))) != 0 {
                        return true;
                    }
                }
                Step::Load(_, obj, k, _) => {
                    let (arr, _) = self.layout.element_of(&state, obj);
                    if arr == array && !(has_loaded_key && (key_mask & bit(usize::from(k))) != 0) {
                        return false;
                    }
                }
                Step::Move(dst, src) => {
                    let dst_bit = bit(usize::from(dst));
                    if (key_mask & bit(usize::from(src))) != 0 {
                        key_mask |= dst_bit;
                    } else {
                        key_mask &= !dst_bit;
                        if key_mask == 0 {
                            return false;
                        }
                    }
                }
                Step::Call(..) => return false,
                _ => {
                    let (_, writes) = op.step.effects();
                    key_mask &= !writes;
                    if key_mask == 0 {
                        return false;
                    }
                }
            }
            if op.branch.is_some() {
                return false;
            }
            let Target::Inside(next) = op.next else {
                return false;
            };
            if next != idx + 1 {
                return false;
            }
            idx = next;
        }
        false
    }

    fn callee_target_unconditionally_overwrites(
        &self,
        call: &InlinedCall,
        start_idx: usize,
        array: usize,
        key_reg: u8,
        has_loaded_key: bool,
    ) -> bool {
        let mut key_mask = bit(usize::from(key_reg));
        let mut idx = start_idx;
        for _ in 0..16 {
            let Some(op) = call.plan.operations.get(idx) else {
                return false;
            };
            let Some(state) = call.states[idx] else {
                return false;
            };
            match op.step {
                CalleeStep::Loop(Step::Store(obj, k, _)) => {
                    let (arr, kind) = self.layout.element_of(&state, obj);
                    if arr == array && kind == Kind::Int && (key_mask & bit(usize::from(k))) != 0 {
                        return true;
                    }
                }
                CalleeStep::Loop(Step::Load(_, obj, k, _)) => {
                    let (arr, _) = self.layout.element_of(&state, obj);
                    if arr == array && !(has_loaded_key && (key_mask & bit(usize::from(k))) != 0) {
                        return false;
                    }
                }
                CalleeStep::Loop(Step::Move(dst, src)) => {
                    let dst_bit = bit(usize::from(dst));
                    if (key_mask & bit(usize::from(src))) != 0 {
                        key_mask |= dst_bit;
                    } else {
                        key_mask &= !dst_bit;
                        if key_mask == 0 {
                            return false;
                        }
                    }
                }
                CalleeStep::Loop(Step::Call(..))
                | CalleeStep::Return
                | CalleeStep::GetArgument(..) => return false,
                CalleeStep::SetAccumulator(..) | CalleeStep::CheckReturn => {}
                CalleeStep::FromAccumulator(dst) => {
                    key_mask &= !bit(usize::from(dst));
                    if key_mask == 0 {
                        return false;
                    }
                }
                CalleeStep::Loop(step) => {
                    let (_, writes) = step.effects();
                    key_mask &= !writes;
                    if key_mask == 0 {
                        return false;
                    }
                }
            }
            if op.branch.is_some() {
                return false;
            }
            let Some(next) = op.next else {
                return false;
            };
            if next != idx + 1 {
                return false;
            }
            idx = next;
        }
        false
    }

    /// Check if `h` in `call` is a pure 3-op carry-check header:
    /// `elem = arr[key]; bound = ...; cmp(elem, bound)` where one arm guarantees
    /// `elem <= full_mask` and the other arm unconditionally overwrites `arr[key]`.
    /// Returns `Some((array, key_reg))` when matched.
    fn callee_guarded_dirty_header(
        &self,
        call: &InlinedCall,
        h: usize,
        full_mask: i64,
    ) -> Option<(usize, u8)> {
        if h + 2 >= call.plan.operations.len() {
            return None;
        }
        let op_h = &call.plan.operations[h];
        let op_1 = &call.plan.operations[h + 1];
        let op_cmp = &call.plan.operations[h + 2];
        if op_h.branch.is_some()
            || op_h.next != Some(h + 1)
            || op_1.branch.is_some()
            || op_1.next != Some(h + 2)
        {
            return None;
        }
        let CalleeStep::Loop(Step::Load(elem_reg, obj, key_reg, _)) = op_h.step else {
            return None;
        };
        let state_h = call.states[h]?;
        let (array, kind) = self.layout.element_of(&state_h, obj);
        if kind != Kind::Int || !state_h[usize::from(key_reg)].is_some_and(|h| h.kind == Kind::Int)
        {
            return None;
        }
        let state_1 = call.states[h + 1]?;
        let (b_reg, bound_max) = match op_1.step {
            CalleeStep::Loop(Step::Constant(b_reg, Kind::Int, bits)) => {
                (b_reg, i64::from(bits as i32))
            }
            CalleeStep::Loop(Step::Hoisted(b_reg, source)) => {
                let idx = self.layout.invariant_input(source)?;
                let v = self.inputs[idx]?;
                (b_reg, self.range_of(v).max)
            }
            CalleeStep::Loop(Step::Named(b_reg, b_obj, ic, length)) => {
                let Kind::Object(object) = state_1[usize::from(b_obj)]?.kind else {
                    return None;
                };
                if !length
                    && self
                        .layout
                        .mutable_prop_of(object, call.code_index, ic)
                        .is_some()
                {
                    return None;
                }
                let idx = self.layout.find(Source::Named {
                    object,
                    code: call.code_index,
                    ic,
                    length,
                });
                let v = self.inputs[idx]?;
                (b_reg, self.range_of(v).max)
            }
            _ => return None,
        };
        if b_reg == elem_reg || b_reg == key_reg {
            return None;
        }
        let CalleeStep::Loop(Step::Compare(lhs, rhs, cc)) = op_cmp.step else {
            return None;
        };
        let branch_target = op_cmp.branch?;
        let next_target = op_cmp.next?;
        let state_cmp = call.states[h + 2]?;
        if !state_cmp[usize::from(lhs)].is_some_and(|h| h.kind == Kind::Int)
            || !state_cmp[usize::from(rhs)].is_some_and(|h| h.kind == Kind::Int)
        {
            return None;
        }
        let branch_cc = if lhs == elem_reg && rhs == b_reg {
            cc
        } else if lhs == b_reg && rhs == elem_reg {
            Self::swap_int_cc(cc)?
        } else {
            return None;
        };
        let next_cc = Self::complement_int_cc(branch_cc)?;
        let arm_clean = |c: IntCC| match c {
            IntCC::SignedLessThan => bound_max <= full_mask + 1,
            IntCC::SignedLessThanOrEqual => bound_max <= full_mask,
            _ => false,
        };
        let overwrite_target = if arm_clean(branch_cc) {
            next_target
        } else if arm_clean(next_cc) {
            branch_target
        } else {
            return None;
        };
        if self.callee_target_unconditionally_overwrites(
            call,
            overwrite_target,
            array,
            key_reg,
            true,
        ) {
            Some((array, key_reg))
        } else {
            None
        }
    }

    fn compute_callee_guarded_dirty_loads(&self, call: &InlinedCall) -> Vec<bool> {
        let Some(wm) = self.wide_mac_dirty else {
            return Vec::new();
        };
        let full_mask = (1_i64 << (2 * i64::from(wm.shift))) - 1;
        let mut flags = vec![false; call.plan.operations.len()];
        for (h, flag) in flags.iter_mut().enumerate() {
            if let Some((array, _)) = self.callee_guarded_dirty_header(call, h, full_mask)
                && (wm.arrays_mask & (1_u64 << array)) != 0
            {
                *flag = true;
            }
        }
        flags
    }

    fn commit_pending_dirty(&mut self) {
        let Some(pending) = self.pending_dirty.take() else {
            return;
        };
        let Some(wm) = self.wide_mac_dirty else {
            return;
        };
        let d = self.builder.use_var(wm.var);
        let next_d = self.builder.ins().bor(d, pending.store_val);
        self.builder.def_var(wm.var, next_d);
        self.wide_mac_dirty_written = true;
    }

    fn record_wide_mac_store(
        &mut self,
        array: usize,
        key_reg: u8,
        key_val: Value,
        store_val: Value,
    ) {
        let Some(wm) = self.wide_mac_dirty else {
            return;
        };
        if (wm.arrays_mask & (1_u64 << array)) == 0 {
            return;
        }
        if let Some(prev) = self.pending_dirty {
            if prev.array == array && prev.key_val == key_val {
                self.pending_dirty = None;
            } else {
                self.commit_pending_dirty();
            }
        }
        let full_mask = (1_i64 << (2 * i64::from(wm.shift))) - 1;
        let cr = self.clean_range_of(store_val);
        if cr.min >= 0 && cr.max <= full_mask {
            return;
        }
        self.pending_dirty = Some(PendingDirty {
            array,
            key_reg,
            key_val,
            store_val,
        });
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
            | Step::LooseEqual(..)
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
            Step::Clamp(dst, lo, hi) => {
                if out & bit(dst) != 0 {
                    live_in |= bit(dst) | bit(lo) | bit(hi);
                }
            }
            Step::Store(_, _, value)
            | Step::StoreNamed(_, value, _)
            | Step::StoreBinding(value, _) => {
                live_in |= bit(value);
            }
            Step::Binary(_, _, _, Binary::Div)
            | Step::Remainder(..)
            | Step::Named(..)
            | Step::Push(_)
            | Step::Call(_) => {
                live_in |= reads;
            }
            Step::ColdDeopt => {
                live_in = !0_u64;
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

    fn compute_callee_reg_analysis(call: &InlinedCall) -> (usize, u64, Vec<u64>) {
        let plan = &call.plan;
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
                let mut next_in = match op.step {
                    CalleeStep::Loop(step) => Self::neg_zero_transfer(step, out),
                    CalleeStep::SetAccumulator(src) => out | bit(src),
                    CalleeStep::GetArgument(dst, _) | CalleeStep::FromAccumulator(dst) => {
                        out & !bit(dst)
                    }
                    CalleeStep::CheckReturn | CalleeStep::Return => out,
                };
                if call.cold_deopts[ci] || matches!(op.step, CalleeStep::Loop(Step::Call(_))) {
                    next_in |= op.live;
                }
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
        let (next_obs, next_info) = if let Some(callee) = self.callee() {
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
        let range = if kind == Kind::Int {
            value.and_then(|val| self.ssa_ranges.get(&val).copied())
        } else {
            None
        };
        if let Some(callee) = self.callee_mut()
            && callee.current_ci < callee.first_loop_header
        {
            callee.pre_loop_ranges[register] = range;
        }
        if let Some(variable) = self.variable(register, kind) {
            self.builder
                .def_var(variable, value.expect("unboxed register"));
        }
    }

    fn get(&mut self, register: usize, kind: Kind) -> Option<Value> {
        let variable = self.variable(register, kind)?;
        let raw = self.builder.use_var(variable);
        let value = self.builder.func.dfg.resolve_aliases(raw);
        if kind == Kind::Int {
            if let Some(callee) = self.callee() {
                if let Some(range) = callee.loop_reg_ranges[register] {
                    self.block_ranges
                        .entry(value)
                        .and_modify(|r| *r = r.intersect(range))
                        .or_insert(range);
                } else if !self.ssa_ranges.contains_key(&value)
                    && callee.current_ci >= callee.first_loop_header
                    && callee.loop_written_mask & bit(register) == 0
                    && let Some(range) = callee.pre_loop_ranges[register]
                {
                    self.ssa_ranges.insert(value, range);
                }
            } else if !self.ssa_ranges.contains_key(&value)
                && let Some(range) = self.outer_reg_ranges[register]
            {
                self.ssa_ranges.insert(value, range);
            }
        }
        Some(value)
    }

    fn get_outer(&mut self, register: usize, kind: Kind) -> Option<Value> {
        let variable = self.outer_variable(register, kind)?;
        let raw = self.builder.use_var(variable);
        Some(self.builder.func.dfg.resolve_aliases(raw))
    }

    fn set_outer(&mut self, register: usize, kind: Kind, value: Option<Value>) {
        if let Some(variable) = self.outer_variable(register, kind) {
            self.builder
                .def_var(variable, value.expect("unboxed register"));
        }
    }

    fn callee_acc_var(&mut self, kind: Kind) -> Option<Variable> {
        let depth = self
            .callee_stack
            .len()
            .checked_sub(1)
            .expect("active callee");
        self.callee_acc_var_at(depth, kind)
    }

    fn set_callee_acc(&mut self, kind: Kind, value: Option<Value>) {
        if let Some(variable) = self.callee_acc_var(kind) {
            self.builder
                .def_var(variable, value.expect("unboxed accumulator"));
        }
    }

    fn get_callee_acc(&mut self, kind: Kind) -> Option<Value> {
        let variable = self.callee_acc_var(kind)?;
        let raw = self.builder.use_var(variable);
        Some(self.builder.func.dfg.resolve_aliases(raw))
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
            if self.wide_mac_dirty.is_some() {
                let elem_cr = self.clean_range_of(elem_val);
                let entry = self
                    .peeled_forward_clean_max
                    .entry(peeled.body_idx)
                    .or_insert(Some(i64::from(i32::MIN)));
                if elem_cr.max >= i64::from(i32::MAX) {
                    *entry = None;
                } else if let Some(prev) = entry {
                    *prev = (*prev).max(elem_cr.max);
                }
            }
            let bound_val = match peeled.bound {
                PeeledBound::Input(input) => self.inputs[input].expect("peeled bound input"),
                PeeledBound::Const(c) => self.builder.ins().iconst(types::I32, i64::from(c)),
            };
            let mut commit_on_exit: Option<Value> = None;
            if let Some(pending) = self.pending_dirty {
                let matches_peeled = pending.array == peeled.array && pending.store_val == elem_val;
                if matches_peeled
                    && let Some(wm) = self.wide_mac_dirty
                    && self.target_unconditionally_overwrites(
                        peeled.body_idx,
                        peeled.array,
                        peeled.key_reg,
                        true,
                    )
                {
                    let full_mask = (1_i64 << (2 * i64::from(wm.shift))) - 1;
                    let bound_range = match peeled.bound {
                        PeeledBound::Input(input) => {
                            self.inputs[input].map_or(IntRange::ANY, |v| self.range_of(v))
                        }
                        PeeledBound::Const(c) => IntRange::exact(c),
                    };
                    let elem_cr = self.clean_range_of(elem_val);
                    let exit_clean = match peeled.exit_cc {
                        IntCC::SignedLessThan => {
                            elem_cr.min >= 0 && bound_range.max <= full_mask + 1
                        }
                        IntCC::SignedLessThanOrEqual => {
                            elem_cr.min >= 0 && bound_range.max <= full_mask
                        }
                        _ => false,
                    };
                    self.pending_dirty = None;
                    if !exit_clean {
                        commit_on_exit = Some(pending.store_val);
                    }
                } else {
                    self.commit_pending_dirty();
                }
            }
            let exit_cond = self.builder.ins().icmp(peeled.exit_cc, elem_val, bound_val);
            let leaving_hoisted = self.hoisted_remaining.is_some_and(|h| {
                !matches!(peeled.exit_target, Target::Inside(next) if (h.header..=h.last).contains(&next))
            });
            if commit_on_exit.is_none()
                && !leaving_hoisted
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
                if let Some(val) = commit_on_exit
                    && let Some(wm) = self.wide_mac_dirty
                {
                    let d = self.builder.use_var(wm.var);
                    let nd = self.builder.ins().bor(d, val);
                    self.builder.def_var(wm.var, nd);
                    self.wide_mac_dirty_written = true;
                }
                if leaving_hoisted && let Some(h) = self.hoisted_remaining {
                    let rem = self.builder.use_var(self.remaining);
                    let rem = self.builder.ins().isub(rem, h.trips);
                    self.builder.def_var(self.remaining, rem);
                    if self.callee_stack.is_empty()
                        && let Mode::Fast {
                            outer_iters: Some(outer_iters),
                            ..
                        } = self.mode
                    {
                        let iters = self.builder.use_var(outer_iters);
                        let iters = self.builder.ins().iadd(iters, h.trips);
                        self.builder.def_var(outer_iters, iters);
                    }
                }
                self.flow(&next, &next_ops, peeled.exit_target);
            }
            return;
        }
        if let Some(pending) = self.pending_dirty {
            if self.target_unconditionally_overwrites(index, pending.array, pending.key_reg, false)
            {
                self.pending_dirty = None;
            } else {
                self.commit_pending_dirty();
            }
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

    /// Typed buffers may contain arbitrary `NaN` payloads, including boxed value tags.
    /// Use the same numeric `NaN` for loaded data and values leaving the kernel.
    fn canonical_double_bits(&mut self, val: Value) -> Value {
        let nan = self.builder.ins().fcmp(FloatCC::Unordered, val, val);
        let raw = self.builder.ins().bitcast(types::I64, MemFlags::new(), val);
        let canonical = self
            .builder
            .ins()
            .iconst(types::I64, JsValue::nan().jit_bits() as i64);
        self.builder.ins().select(nan, canonical, raw)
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
                let bits = self.canonical_double_bits(val);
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
            Kind::Null => {
                let bits = self
                    .builder
                    .ins()
                    .iconst(types::I64, JsValue::null().jit_bits() as i64);
                (bits, zero)
            }
            Kind::Object(input) | Kind::String(input) => {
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
                        &[opt_activation, bits],
                    );
                    self.builder.inst_results(call)[0]
                } else {
                    owner_or_slot
                };
                (bits, owner)
            }
        }
    }

    fn store_native_value(&mut self, base_ptr: Value, index: usize, bits: Value, _owner: Value) {
        let base = (index * size_of::<NativeValue>()) as i32;
        self.builder.ins().store(
            MemFlags::trusted(),
            bits,
            base_ptr,
            base + offset_of!(NativeValue, bits) as i32,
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

    fn init_mutable_slot(&mut self, slots: StackSlot, address: Value, kind: Kind, value: Value) {
        let offset = self.mutable_vars.len() * size_of::<usize>();
        self.builder
            .ins()
            .stack_store(address, slots, offset as i32);
        let var = self
            .builder
            .declare_var(self.builder.func.dfg.value_type(value));
        self.builder.def_var(var, value);
        self.mutable_vars.push((var, kind));
    }

    fn set_mutable_slot(&mut self, slot: usize, value: Operand) {
        let (var, target_kind) = self.mutable_vars[slot];
        let stored = match target_kind {
            Kind::Int => {
                debug_assert_eq!(value.0, Kind::Int);
                value.1
            }
            Kind::Double => self.double(value),
            _ => unreachable!("non-numeric mutable slot"),
        };
        self.builder.def_var(var, stored);
    }

    fn write_back_mutable_slots(&mut self) {
        if self.mutable_vars.is_empty() {
            return;
        }
        let Mode::Fast {
            mutable_slot_ptrs: Some(slots),
            ..
        } = self.mode
        else {
            unreachable!("mutable_slot_ptrs missing");
        };
        let variables = self.mutable_vars.clone();
        for (idx, (var, kind)) in variables.into_iter().enumerate() {
            let val = self.builder.use_var(var);
            let (bits, _) = self.box_fast_value(kind, Some(val), false);
            let slot_ptr =
                self.builder
                    .ins()
                    .stack_load(types::I64, slots, (idx * size_of::<usize>()) as i32);
            self.builder
                .ins()
                .store(MemFlags::trusted(), bits, slot_ptr, 0);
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
            let value = self.get_outer_operand_slot(index, kind);
            let (bits, owner) = self.box_fast_value(kind, value, false);
            self.store_native_value(ptr, index, bits, owner);
        }
        ptr
    }

    fn compute_hoisted_outer_iters(
        &mut self,
        op_index: Option<usize>,
        callee_iters: Option<Value>,
    ) -> Option<(Value, Value)> {
        let hoisted = self.outer_hoisted_iters.clone()?;
        let (done_k, cur_iv_for_partial, extra_outer_iter) = if let Some(idx) = op_index {
            let cur_iv_i32 = self
                .get_outer(hoisted.iv, Kind::Int)
                .expect("hoisted outer iv");
            let cur_iv_64 = self.builder.ins().sextend(types::I64, cur_iv_i32);
            let diff = self.builder.ins().isub(cur_iv_64, hoisted.iv_init_64);
            let (done_k, iter_iv) = if idx > hoisted.iv_write_idx {
                (
                    self.builder.ins().iadd_imm(diff, -1),
                    self.builder.ins().iadd_imm(cur_iv_64, -1),
                )
            } else {
                (diff, cur_iv_64)
            };
            let extra = i64::from(idx > hoisted.outer_iter_idx);
            (done_k, Some((idx, iter_iv)), extra)
        } else {
            let extra = i64::from(hoisted.outer_iter_idx < hoisted.cmp_idx);
            (hoisted.outer_trips, None, extra)
        };

        let mut outer_iters_val = if extra_outer_iter != 0 {
            self.builder.ins().iadd_imm(done_k, extra_outer_iter)
        } else {
            done_k
        };
        if let Some(carry_var) = hoisted.carry_iters {
            let carry = self.builder.use_var(carry_var);
            outer_iters_val = self.builder.ins().iadd(outer_iters_val, carry);
        }

        let eval_scaled =
            |builder: &mut FunctionBuilder<'_>, val: Value, coeff: i64| -> Option<Value> {
                match coeff {
                    0 => None,
                    1 => Some(val),
                    -1 => Some(builder.ins().ineg(val)),
                    2 => Some(builder.ins().ishl_imm(val, 1)),
                    c => Some(builder.ins().imul_imm(val, c)),
                }
            };
        let mut base_per_iter: Option<Value> = None;
        let mut add_term = |builder: &mut FunctionBuilder<'_>, term: Value| {
            base_per_iter = Some(match base_per_iter {
                Some(prev) => builder.ins().iadd(prev, term),
                None => term,
            });
        };
        if let Some(t) = eval_scaled(self.builder, hoisted.iv_init_64, hoisted.sum_iv) {
            add_term(self.builder, t);
        }
        if let Some(t) = eval_scaled(self.builder, hoisted.bound_64, hoisted.sum_bound) {
            add_term(self.builder, t);
        }
        if let Some(aux_64) = hoisted.aux_64
            && let Some(t) = eval_scaled(self.builder, aux_64, hoisted.sum_aux)
        {
            add_term(self.builder, t);
        }
        if hoisted.sum_off != 0 {
            match base_per_iter {
                Some(prev) => {
                    base_per_iter = Some(self.builder.ins().iadd_imm(prev, hoisted.sum_off));
                }
                None => {
                    base_per_iter = Some(self.builder.ins().iconst(types::I64, hoisted.sum_off));
                }
            }
        }
        let mut total_call_iters = if let Some(b) = base_per_iter {
            self.builder.ins().imul(done_k, b)
        } else {
            self.builder.ins().iconst(types::I64, 0)
        };
        if hoisted.sum_iv != 0 {
            let dm1 = self.builder.ins().iadd_imm(done_k, -1);
            let prod = self.builder.ins().imul(done_k, dm1);
            let tri = self.builder.ins().ushr_imm(prod, 1);
            if let Some(t) = eval_scaled(self.builder, tri, hoisted.sum_iv) {
                total_call_iters = self.builder.ins().iadd(total_call_iters, t);
            }
        }
        if let Some((idx, iter_iv)) = cur_iv_for_partial {
            for &(call_idx, c_iv, c_b, c_a, c_off) in &hoisted.calls {
                if call_idx >= idx {
                    break;
                }
                if let Some(t) = eval_scaled(self.builder, iter_iv, c_iv) {
                    total_call_iters = self.builder.ins().iadd(total_call_iters, t);
                }
                if let Some(t) = eval_scaled(self.builder, hoisted.bound_64, c_b) {
                    total_call_iters = self.builder.ins().iadd(total_call_iters, t);
                }
                if let Some(aux_64) = hoisted.aux_64
                    && let Some(t) = eval_scaled(self.builder, aux_64, c_a)
                {
                    total_call_iters = self.builder.ins().iadd(total_call_iters, t);
                }
                if c_off != 0 {
                    total_call_iters = self.builder.ins().iadd_imm(total_call_iters, c_off);
                }
            }
        }
        if let Some(c_iters) = callee_iters {
            total_call_iters = self.builder.ins().iadd(total_call_iters, c_iters);
        }

        let unaccounted_iters = self.builder.ins().iadd(outer_iters_val, total_call_iters);
        Some((outer_iters_val, unaccounted_iters))
    }

    fn compute_callee_hoisted_iters(
        &mut self,
        hoisted: &CalleeHoistedIters,
        op_index: Option<usize>,
    ) -> Value {
        let (done_k, cur_iv_for_partial, extra_outer_iter) = if let Some(idx) = op_index {
            let (lane, _) = Kind::Int.lane().expect("int lane");
            let iv_var = self.callee_stack[hoisted.depth].callee_regs[hoisted.iv][lane]
                .expect("hoisted callee iv var");
            let raw = self.builder.use_var(iv_var);
            let cur_iv_i32 = self.builder.func.dfg.resolve_aliases(raw);
            let cur_iv_64 = self.builder.ins().sextend(types::I64, cur_iv_i32);
            let diff = self.builder.ins().isub(cur_iv_64, hoisted.iv_init_64);
            let in_for_latch = hoisted.start < hoisted.entry && idx < hoisted.entry;
            let after_iv_write = if hoisted.start < hoisted.entry {
                in_for_latch && idx > hoisted.iv_write_idx
            } else {
                idx > hoisted.iv_write_idx
            };
            let (done_k, iter_iv) = if after_iv_write {
                (
                    self.builder.ins().iadd_imm(diff, -1),
                    self.builder.ins().iadd_imm(cur_iv_64, -1),
                )
            } else {
                (diff, cur_iv_64)
            };
            let extra = i64::from(in_for_latch || idx > hoisted.outer_iter_idx);
            let partial_limit = if in_for_latch { usize::MAX } else { idx };
            (done_k, Some((partial_limit, iter_iv)), extra)
        } else {
            let extra = i64::from(hoisted.outer_iter_idx < hoisted.cmp_idx);
            (hoisted.outer_trips, None, extra)
        };

        let mut outer_iters_val = if extra_outer_iter != 0 {
            self.builder.ins().iadd_imm(done_k, extra_outer_iter)
        } else {
            done_k
        };
        if let Some(carry_var) = hoisted.carry_iters {
            let carry = self.builder.use_var(carry_var);
            outer_iters_val = self.builder.ins().iadd(outer_iters_val, carry);
        }

        let eval_scaled =
            |builder: &mut FunctionBuilder<'_>, val: Value, coeff: i64| -> Option<Value> {
                match coeff {
                    0 => None,
                    1 => Some(val),
                    -1 => Some(builder.ins().ineg(val)),
                    2 => Some(builder.ins().ishl_imm(val, 1)),
                    c => Some(builder.ins().imul_imm(val, c)),
                }
            };
        let mut base_per_iter: Option<Value> = None;
        let mut add_term = |builder: &mut FunctionBuilder<'_>, term: Value| {
            base_per_iter = Some(match base_per_iter {
                Some(prev) => builder.ins().iadd(prev, term),
                None => term,
            });
        };
        if let Some(t) = eval_scaled(self.builder, hoisted.iv_init_64, hoisted.sum_iv) {
            add_term(self.builder, t);
        }
        if let Some(t) = eval_scaled(self.builder, hoisted.bound_64, hoisted.sum_bound) {
            add_term(self.builder, t);
        }
        if let Some(aux_64) = hoisted.aux_64
            && let Some(t) = eval_scaled(self.builder, aux_64, hoisted.sum_aux)
        {
            add_term(self.builder, t);
        }
        if hoisted.sum_off != 0 {
            match base_per_iter {
                Some(prev) => {
                    base_per_iter = Some(self.builder.ins().iadd_imm(prev, hoisted.sum_off));
                }
                None => {
                    base_per_iter = Some(self.builder.ins().iconst(types::I64, hoisted.sum_off));
                }
            }
        }
        let mut total_call_iters = if let Some(b) = base_per_iter {
            self.builder.ins().imul(done_k, b)
        } else {
            self.builder.ins().iconst(types::I64, 0)
        };
        if hoisted.sum_iv != 0 {
            let dm1 = self.builder.ins().iadd_imm(done_k, -1);
            let prod = self.builder.ins().imul(done_k, dm1);
            let tri = self.builder.ins().ushr_imm(prod, 1);
            if let Some(t) = eval_scaled(self.builder, tri, hoisted.sum_iv) {
                total_call_iters = self.builder.ins().iadd(total_call_iters, t);
            }
        }
        if let Some((limit, iter_iv)) = cur_iv_for_partial {
            for &(call_idx, c_iv, c_b, c_a, c_off) in &hoisted.calls {
                if call_idx >= limit {
                    break;
                }
                if let Some(t) = eval_scaled(self.builder, iter_iv, c_iv) {
                    total_call_iters = self.builder.ins().iadd(total_call_iters, t);
                }
                if let Some(t) = eval_scaled(self.builder, hoisted.bound_64, c_b) {
                    total_call_iters = self.builder.ins().iadd(total_call_iters, t);
                }
                if let Some(aux_64) = hoisted.aux_64
                    && let Some(t) = eval_scaled(self.builder, aux_64, c_a)
                {
                    total_call_iters = self.builder.ins().iadd(total_call_iters, t);
                }
                if c_off != 0 {
                    total_call_iters = self.builder.ins().iadd_imm(total_call_iters, c_off);
                }
            }
        }
        self.builder.ins().iadd(outer_iters_val, total_call_iters)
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
        self.write_back_mutable_slots();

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
        let hoisted_op = if failed.is_some() {
            match target {
                Target::Inside(idx) => Some(idx),
                Target::Outside(_) => None,
            }
        } else {
            None
        };
        let (remaining, unaccounted_iters, outer_iters_val) =
            if let Some((outer_v, unacc_v)) = self.compute_hoisted_outer_iters(hoisted_op, None) {
                let rem = self.builder.ins().isub(limit_val, unacc_v);
                (rem, unacc_v, outer_v)
            } else {
                let remaining = self.builder.use_var(self.remaining);
                let unaccounted_iters = self.builder.ins().isub(limit_val, remaining);
                let outer_iters_val =
                    outer_iters.map_or(unaccounted_iters, |var| self.builder.use_var(var));
                (remaining, unaccounted_iters, outer_iters_val)
            };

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

        let resume = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(self.site.resume_point(target)));
        self.builder.ins().return_(&[resume]);
    }

    fn ensure_deopt_callee_frame_slot(&mut self, depth: usize) -> StackSlot {
        match self.mode {
            Mode::Fast {
                ref mut deopt_callee_frame_slots,
                ..
            } => *deopt_callee_frame_slots[depth].get_or_insert_with(|| {
                self.builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    size_of::<CalleeDeoptFrame>() as u32,
                    3,
                ))
            }),
            Mode::Standard { .. } => unreachable!("callee deopt in standard mode"),
        }
    }

    fn ensure_deopt_callee_regs_slot(&mut self, depth: usize, reg_count: usize) -> StackSlot {
        match self.mode {
            Mode::Fast {
                ref mut deopt_callee_regs_slots,
                max_callee_regs,
                ..
            } => *deopt_callee_regs_slots[depth].get_or_insert_with(|| {
                self.builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    (max_callee_regs.max(reg_count) * size_of::<NativeValue>()) as u32,
                    3,
                ))
            }),
            Mode::Standard { .. } => unreachable!("callee deopt in standard mode"),
        }
    }

    fn ensure_deopt_callee_operands_slot(&mut self, depth: usize) -> StackSlot {
        match self.mode {
            Mode::Fast {
                ref mut deopt_callee_operands_slots,
                ..
            } => *deopt_callee_operands_slots[depth].get_or_insert_with(|| {
                self.builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    (MAX_LOOP_OPERANDS * size_of::<NativeValue>()) as u32,
                    3,
                ))
            }),
            Mode::Standard { .. } => unreachable!("callee deopt in standard mode"),
        }
    }

    fn ensure_deopt_body_block(&mut self, depth: usize) -> Block {
        if let Some(blk) = self.callee_stack[depth].deopt_body {
            return blk;
        }
        let blk = self.builder.create_block();
        self.builder.set_cold_block(blk);
        // (pc: I32, failure: I8, ops_len: I8, live: I64, acc_bits: I64, acc_owner: I64, leaf_frame_ptr: I64)
        self.builder.append_block_param(blk, types::I32);
        self.builder.append_block_param(blk, types::I8);
        self.builder.append_block_param(blk, types::I8);
        self.builder.append_block_param(blk, types::I64);
        self.builder.append_block_param(blk, types::I64);
        self.builder.append_block_param(blk, types::I64);
        self.builder.append_block_param(blk, types::I64);
        self.callee_stack[depth].deopt_body = Some(blk);
        blk
    }

    fn ensure_deopt_ancestors_block(&mut self, depth: usize) -> Block {
        if let Some(blk) = self.callee_stack[depth].deopt_ancestors {
            return blk;
        }
        let blk = self.builder.create_block();
        self.builder.set_cold_block(blk);
        self.builder.append_block_param(blk, types::I64);
        self.callee_stack[depth].deopt_ancestors = Some(blk);
        blk
    }

    fn spill_callee_frame_header(&mut self, depth: usize) {
        let (call, receiver_val, arg_vals) = {
            let frame = &self.callee_stack[depth];
            (frame.call, frame.receiver_val, frame.arg_vals.clone())
        };
        let input_count = usize::from(call.argc) + 2;
        let inputs_slot = match self.mode {
            Mode::Fast {
                ref mut deopt_callee_inputs_slots,
                ..
            } => *deopt_callee_inputs_slots[depth].get_or_insert_with(|| {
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

        let frame_slot = self.ensure_deopt_callee_frame_slot(depth);
        let frame_ptr = self.builder.ins().stack_addr(types::I64, frame_slot, 0);
        let parent_ptr = if depth == 0 {
            self.builder.ins().iconst(types::I64, 0)
        } else {
            let parent_slot = self.ensure_deopt_callee_frame_slot(depth - 1);
            self.builder.ins().stack_addr(types::I64, parent_slot, 0)
        };
        let code_id_val = self
            .builder
            .ins()
            .iconst(types::I64, call.plan.code.debug_id as i64);
        let input_count_val = self.builder.ins().iconst(types::I8, input_count as i64);
        let flags = MemFlags::trusted();

        self.builder.ins().store(
            flags,
            parent_ptr,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, parent) as i32,
        );
        self.builder.ins().store(
            flags,
            code_id_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_code_id) as i32,
        );
        self.builder.ins().store(
            flags,
            input_count_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_input_count) as i32,
        );
        self.builder.ins().store(
            flags,
            inputs_ptr,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_inputs) as i32,
        );
    }

    fn emit_callee_deopt_ancestors(&mut self, depth: usize, blk: Block) {
        self.builder.seal_block(blk);
        self.builder.switch_to_block(blk);
        let leaf_frame_ptr = self.builder.block_params(blk)[0];
        self.spill_callee_frame_header(depth);

        if depth > 0 {
            let anc = depth - 1;
            let (
                callee_pc,
                callee_live,
                frame_state,
                ops_len,
                frame_ops,
                acc_kind,
                reg_count,
                uniform_reg_kinds,
            ) = {
                let child = &self.callee_stack[depth];
                let anc_frame = &self.callee_stack[anc];
                let op = &anc_frame.call.plan.operations[child.caller_ci];
                let keep = child.caller_operands.len() - (usize::from(child.call.argc) + 2);
                (
                    op.next_pc,
                    op.live,
                    child.caller_state,
                    keep,
                    child.caller_operands.clone(),
                    child.caller_acc,
                    usize::from(anc_frame.call.plan.register_count),
                    anc_frame.uniform_reg_kinds,
                )
            };
            let mut regs_ptr_opt = None;
            for (register, held) in frame_state.iter().enumerate().take(reg_count) {
                if callee_live & bit(register) == 0 {
                    continue;
                }
                let kind = held.map_or(Kind::Undefined, |held| held.kind);
                if uniform_reg_kinds[register] == Some(kind) {
                    continue;
                }
                debug_assert!(
                    uniform_reg_kinds[register].is_none(),
                    "non-uniform register kind at ancestor deopt site"
                );
                let ptr = *regs_ptr_opt.get_or_insert_with(|| {
                    let regs_slot = self.ensure_deopt_callee_regs_slot(anc, reg_count);
                    self.builder.ins().stack_addr(types::I64, regs_slot, 0)
                });
                let val = self.get_callee_reg_at(anc, register, kind);
                let (bits, owner) = self.box_fast_value(kind, val, false);
                self.store_native_value(ptr, register, bits, owner);
            }
            if ops_len > 0 {
                let ops_slot = self.ensure_deopt_callee_operands_slot(anc);
                let ptr = self.builder.ins().stack_addr(types::I64, ops_slot, 0);
                for (slot, &kind) in frame_ops.iter().enumerate().take(ops_len) {
                    let val = self.get_callee_operand_at(anc, slot, kind);
                    let (bits, owner) = self.box_fast_value(kind, val, false);
                    self.store_native_value(ptr, slot, bits, owner);
                }
            }
            let acc_val = self.get_callee_acc_at(anc, acc_kind);
            let (acc_bits, acc_owner) = self.box_fast_value(acc_kind, acc_val, false);
            self.kill_dead_callee_uniform_regs(anc, callee_live);
            let callee_pc_val = self.builder.ins().iconst(types::I32, i64::from(callee_pc));
            let failure_val = self.builder.ins().iconst(types::I8, 2);
            let ops_len_val = self.builder.ins().iconst(types::I8, ops_len as i64);
            let callee_live_val = self.builder.ins().iconst(types::I64, callee_live as i64);
            let body_blk = self.ensure_deopt_body_block(anc);
            self.builder.ins().jump(
                body_blk,
                &[
                    callee_pc_val.into(),
                    failure_val.into(),
                    ops_len_val.into(),
                    callee_live_val.into(),
                    acc_bits.into(),
                    acc_owner.into(),
                    leaf_frame_ptr.into(),
                ],
            );
            return;
        }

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
        let (outer_index, outer_state, outer_operands, outer_argc) = {
            let root = &self.callee_stack[0];
            (
                root.caller_ci,
                root.caller_state,
                root.caller_operands.clone(),
                root.call.argc,
            )
        };

        let outer_live = self.site.operations[outer_index].live;
        self.write_back_outer_registers(&outer_state, outer_live, false);
        self.write_back_mutable_slots();

        let opt_activation =
            self.builder
                .ins()
                .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_OPT_ACTIVATION);
        let loop_iters_ptr =
            self.builder
                .ins()
                .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_LOOP_ITERS);
        let outer_registers =
            self.builder
                .ins()
                .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_REGISTERS);

        let outer_input_count = usize::from(outer_argc) + 2;
        let outer_depth = outer_operands.len() - outer_input_count;
        let outer_operands_ptr = self.materialize_outer_operands(&outer_operands[..outer_depth]);

        let (unaccounted_iters, outer_iters_val) = if self.outer_hoisted_iters.is_some() {
            let callee_iters = self.builder.use_var(self.callee_stack[0].callee_start_var);
            let (outer_v, unacc_v) = self
                .compute_hoisted_outer_iters(Some(outer_index), Some(callee_iters))
                .expect("outer_hoisted_iters active");
            (unacc_v, outer_v)
        } else {
            let remaining = self.builder.use_var(self.remaining);
            let limit_val =
                self.builder
                    .ins()
                    .stack_load(types::I64, exit_ctx_slot, EXIT_CTX_LIMIT);
            let unaccounted_iters = self.builder.ins().isub(limit_val, remaining);
            let outer_iters_val =
                outer_iters.map_or(unaccounted_iters, |var| self.builder.use_var(var));
            (unaccounted_iters, outer_iters_val)
        };

        let outer_op_val = self.builder.ins().iconst(types::I32, outer_index as i64);
        let outer_depth_val = self.builder.ins().iconst(types::I8, outer_depth as i64);
        let flags = MemFlags::trusted();

        self.builder.ins().store(
            flags,
            outer_op_val,
            leaf_frame_ptr,
            offset_of!(CalleeDeoptFrame, outer_op_index) as i32,
        );
        self.builder.ins().store(
            flags,
            outer_depth_val,
            leaf_frame_ptr,
            offset_of!(CalleeDeoptFrame, outer_depth) as i32,
        );
        self.builder.ins().store(
            flags,
            outer_iters_val,
            leaf_frame_ptr,
            offset_of!(CalleeDeoptFrame, outer_iters) as i32,
        );
        self.builder.ins().store(
            flags,
            unaccounted_iters,
            leaf_frame_ptr,
            offset_of!(CalleeDeoptFrame, unaccounted_iters) as i32,
        );
        self.builder.ins().store(
            flags,
            outer_registers,
            leaf_frame_ptr,
            offset_of!(CalleeDeoptFrame, outer_registers) as i32,
        );
        self.builder.ins().store(
            flags,
            outer_operands_ptr,
            leaf_frame_ptr,
            offset_of!(CalleeDeoptFrame, outer_operands) as i32,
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
            &[opt_activation, site_ptr, loop_iters_ptr, leaf_frame_ptr],
        );
        let resume = self.builder.inst_results(call_inst)[0];
        self.builder.ins().return_(&[resume]);
    }

    fn emit_callee_deopt_body(&mut self, depth: usize, blk: Block) {
        self.builder.seal_block(blk);
        self.builder.switch_to_block(blk);
        let params = self.builder.block_params(blk);
        let callee_pc_val = params[0];
        let failure_val = params[1];
        let callee_op_count_val = params[2];
        let callee_live_val = params[3];
        let acc_bits = params[4];
        let acc_owner = params[5];
        let leaf_frame_ptr_param = params[6];

        if let Some(hoisted) = self.callee_hoisted_iters.clone()
            && depth > hoisted.depth
        {
            let emit_fixup = |this: &mut Self| {
                let op_idx = this.callee_stack[hoisted.depth + 1].caller_ci;
                let done_in_hoisted = this.compute_callee_hoisted_iters(&hoisted, Some(op_idx));
                let rem = this.builder.use_var(this.remaining);
                let updated_rem = this.builder.ins().isub(rem, done_in_hoisted);
                this.builder.def_var(this.remaining, updated_rem);
                for d in (hoisted.depth + 1)..=depth {
                    let start_var = this.callee_stack[d].callee_start_var;
                    let old_start = this.builder.use_var(start_var);
                    let new_start = this.builder.ins().isub(old_start, done_in_hoisted);
                    this.builder.def_var(start_var, new_start);
                }
            };
            if self.callee_stack[depth].call.nested_calls.is_empty() {
                emit_fixup(self);
            } else {
                let is_leaf = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::Equal, leaf_frame_ptr_param, 0);
                let fix_blk = self.builder.create_block();
                let after_blk = self.builder.create_block();
                self.builder.set_cold_block(fix_blk);
                self.builder.set_cold_block(after_blk);
                self.builder
                    .ins()
                    .brif(is_leaf, fix_blk, &[], after_blk, &[]);
                self.builder.seal_block(fix_blk);
                self.builder.switch_to_block(fix_blk);
                emit_fixup(self);
                self.builder.ins().jump(after_blk, &[]);
                self.builder.seal_block(after_blk);
                self.builder.switch_to_block(after_blk);
            }
        }

        let (reg_count, callee_start_var, uniform_reg_kinds) = {
            let frame = &self.callee_stack[depth];
            (
                usize::from(frame.call.plan.register_count),
                frame.callee_start_var,
                frame.uniform_reg_kinds,
            )
        };
        let regs_ptr = if reg_count == 0 {
            self.builder.ins().iconst(types::I64, 0)
        } else {
            let regs_slot = self.ensure_deopt_callee_regs_slot(depth, reg_count);
            let ptr = self.builder.ins().stack_addr(types::I64, regs_slot, 0);
            for (register, kind) in uniform_reg_kinds.into_iter().enumerate().take(reg_count) {
                let Some(kind) = kind else {
                    continue;
                };
                let val = self.get_callee_reg_at(depth, register, kind);
                let (bits, owner) = self.box_fast_value(kind, val, false);
                self.store_native_value(ptr, register, bits, owner);
            }
            ptr
        };

        let callee_operands_ptr = match self.mode {
            Mode::Fast {
                deopt_callee_operands_slots,
                ..
            } => match deopt_callee_operands_slots[depth] {
                Some(ops_slot) => self.builder.ins().stack_addr(types::I64, ops_slot, 0),
                None => self.builder.ins().iconst(types::I64, 0),
            },
            Mode::Standard { .. } => unreachable!("callee deopt in standard mode"),
        };

        let frame_slot = self.ensure_deopt_callee_frame_slot(depth);
        let frame_ptr = self.builder.ins().stack_addr(types::I64, frame_slot, 0);

        let callee_iters_val = if self.outer_hoisted_iters.is_some() {
            self.builder.use_var(callee_start_var)
        } else {
            let remaining = self.builder.use_var(self.remaining);
            let start_remaining = self.builder.use_var(callee_start_var);
            let diff = self.builder.ins().isub(start_remaining, remaining);
            let valid = self.builder.ins().icmp(
                IntCC::UnsignedGreaterThanOrEqual,
                start_remaining,
                remaining,
            );
            let zero = self.builder.ins().iconst(types::I64, 0);
            self.builder.ins().select(valid, diff, zero)
        };

        let reg_count_val = self.builder.ins().iconst(types::I8, reg_count as i64);
        let flags = MemFlags::trusted();

        self.builder.ins().store(
            flags,
            callee_pc_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_pc) as i32,
        );
        self.builder.ins().store(
            flags,
            failure_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, failure_code) as i32,
        );
        self.builder.ins().store(
            flags,
            reg_count_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_reg_count) as i32,
        );
        self.builder.ins().store(
            flags,
            callee_op_count_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_operand_count) as i32,
        );
        self.builder.ins().store(
            flags,
            callee_iters_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_iters) as i32,
        );
        self.builder.ins().store(
            flags,
            callee_live_val,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_live_mask) as i32,
        );
        self.builder.ins().store(
            flags,
            regs_ptr,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_regs) as i32,
        );
        self.builder.ins().store(
            flags,
            callee_operands_ptr,
            frame_ptr,
            offset_of!(CalleeDeoptFrame, callee_operands) as i32,
        );
        let _ = acc_owner;
        self.builder.ins().store(
            flags,
            acc_bits,
            frame_ptr,
            (offset_of!(CalleeDeoptFrame, callee_acc) + offset_of!(NativeValue, bits)) as i32,
        );

        let is_leaf = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, leaf_frame_ptr_param, 0);
        let out_leaf_ptr = self
            .builder
            .ins()
            .select(is_leaf, frame_ptr, leaf_frame_ptr_param);
        let anc_blk = self.ensure_deopt_ancestors_block(depth);
        self.builder.ins().jump(anc_blk, &[out_leaf_ptr.into()]);
    }

    fn deopt_callee(
        &mut self,
        callee_index: usize,
        callee_state: &State,
        callee_operands: &OperandState,
        failure: Failure,
    ) {
        let stack_len = self.callee_stack.len();
        debug_assert!(stack_len > 0 && stack_len <= MAX_CALL_FRAMES);
        let leaf_depth = stack_len - 1;
        // Nested callees (`leaf_depth > hoisted.depth`) all share the same
        // `caller_ci`, so their `compute_callee_hoisted_iters` fixup is emitted
        // once inside `emit_callee_deopt_body(leaf_depth)`.
        if let Some(hoisted) = self.callee_hoisted_iters.clone()
            && leaf_depth == hoisted.depth
        {
            let done_in_hoisted = self.compute_callee_hoisted_iters(&hoisted, Some(callee_index));
            let rem = self.builder.use_var(self.remaining);
            let updated_rem = self.builder.ins().isub(rem, done_in_hoisted);
            self.builder.def_var(self.remaining, updated_rem);
        }
        let (callee_pc, callee_live, ops_len, acc_kind, reg_count, uniform_reg_kinds) = {
            let leaf = &self.callee_stack[leaf_depth];
            let op = &leaf.call.plan.operations[callee_index];
            (
                op.pc,
                op.live,
                usize::from(op.depth),
                leaf.current_acc,
                usize::from(leaf.call.plan.register_count),
                leaf.uniform_reg_kinds,
            )
        };

        let mut regs_ptr_opt = None;
        for (register, held) in callee_state.iter().enumerate().take(reg_count) {
            if callee_live & bit(register) == 0 {
                continue;
            }
            let kind = held.map_or(Kind::Undefined, |held| held.kind);
            if uniform_reg_kinds[register] == Some(kind) {
                continue;
            }
            debug_assert!(
                uniform_reg_kinds[register].is_none(),
                "non-uniform register kind at callee deopt site"
            );
            let ptr = *regs_ptr_opt.get_or_insert_with(|| {
                let regs_slot = self.ensure_deopt_callee_regs_slot(leaf_depth, reg_count);
                self.builder.ins().stack_addr(types::I64, regs_slot, 0)
            });
            let val = self.get_callee_reg_at(leaf_depth, register, kind);
            let (bits, owner) = self.box_fast_value(kind, val, false);
            self.store_native_value(ptr, register, bits, owner);
        }

        if ops_len > 0 {
            let ops_slot = self.ensure_deopt_callee_operands_slot(leaf_depth);
            let ptr = self.builder.ins().stack_addr(types::I64, ops_slot, 0);
            for (slot, &kind) in callee_operands.iter().enumerate().take(ops_len) {
                let val = self.get_callee_operand_at(leaf_depth, slot, kind);
                let (bits, owner) = self.box_fast_value(kind, val, false);
                self.store_native_value(ptr, slot, bits, owner);
            }
        }

        let acc_val = self.get_callee_acc_at(leaf_depth, acc_kind);
        let (acc_bits, acc_owner) = self.box_fast_value(acc_kind, acc_val, false);
        self.kill_dead_callee_uniform_regs(leaf_depth, callee_live);
        let failure_code = match failure {
            Failure::Overflow => 0,
            Failure::Preempt => 1,
            Failure::Other => 2,
        };
        let callee_pc_val = self.builder.ins().iconst(types::I32, i64::from(callee_pc));
        let failure_val = self.builder.ins().iconst(types::I8, failure_code);
        let ops_len_val = self.builder.ins().iconst(types::I8, ops_len as i64);
        let callee_live_val = self.builder.ins().iconst(types::I64, callee_live as i64);
        let zero_leaf = self.builder.ins().iconst(types::I64, 0);
        let body_blk = self.ensure_deopt_body_block(leaf_depth);
        self.builder.ins().jump(
            body_blk,
            &[
                callee_pc_val.into(),
                failure_val.into(),
                ops_len_val.into(),
                callee_live_val.into(),
                acc_bits.into(),
                acc_owner.into(),
                zero_leaf.into(),
            ],
        );
    }

    /// Sever Cranelift SSA live ranges for uniform callee registers that are dead
    /// at a cold deopt site before jumping to the shared `emit_callee_deopt_body`
    /// block. The runtime ignores any slot cleared in `callee_live_mask`, so
    /// defining a zero constant in the cold predecessor prevents dead locals from
    /// becoming loop-carried phis or spilling hot values across inner loops.
    fn kill_dead_callee_uniform_regs(&mut self, depth: usize, callee_live: u64) {
        let (reg_count, uniform_reg_kinds) = {
            let frame = &self.callee_stack[depth];
            (
                usize::from(frame.call.plan.register_count),
                frame.uniform_reg_kinds,
            )
        };
        let mut zero_i32 = None;
        let mut zero_double = None;
        let mut zero_i8 = None;
        for (register, kind) in uniform_reg_kinds.into_iter().enumerate().take(reg_count) {
            if callee_live & bit(register) != 0 {
                continue;
            }
            let Some((lane, ty)) = kind.and_then(Kind::lane) else {
                continue;
            };
            let Some(var) = self.callee_stack[depth].callee_regs[register][lane] else {
                continue;
            };
            let zero = match ty {
                types::I32 => {
                    *zero_i32.get_or_insert_with(|| self.builder.ins().iconst(types::I32, 0))
                }
                types::F64 => *zero_double.get_or_insert_with(|| self.builder.ins().f64const(0.0)),
                types::I8 => {
                    *zero_i8.get_or_insert_with(|| self.builder.ins().iconst(types::I8, 0))
                }
                _ => unreachable!("unexpected callee register lane type"),
            };
            self.builder.def_var(var, zero);
        }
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
        if self.callee_stack.is_empty()
            && let Mode::Fast {
                outer_iters: Some(outer_iters),
                ..
            } = self.mode
        {
            let iters = self.builder.use_var(outer_iters);
            let iters = self.builder.ins().iadd(iters, done);
            self.builder.def_var(outer_iters, iters);
        }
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
        if self.callee_stack.is_empty() {
            let live = self.site.operations[index].live;
            self.exit(state, operands, Target::Inside(index), live, Some(failure));
        } else {
            self.deopt_callee(index, state, operands, failure);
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

    fn lsr_access(&self, index: usize) -> Option<(usize, i32)> {
        if !self.callee_stack.is_empty() {
            return None;
        }
        let rel = index.checked_sub(self.proven_start)?;
        self.lsr_accesses.get(rel).copied().flatten()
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
        skip_store: Option<Block>,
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
            || (self.callee_stack.is_empty() && self.outer_proven_ops.get(index) == Some(&true));
        if !bounds_proven {
            let outside = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, offset, len);
            if let Some(done) = skip_store {
                // An invalid typed index ignores a numeric write. Neither the
                // bounds proof nor the address dominates the skipped path.
                self.guard_fast(outside, done);
                return (element, self.element_address(array, data, offset), key);
            }
            self.check(outside, index, state, operands, Failure::Other);
        }
        // `len <= i32::MAX`, so passing `offset < len` guarantees `0 <= key <= i32::MAX - 1`.
        let refined = self.range_of(key).intersect(IntRange {
            min: 0,
            max: i64::from(i32::MAX) - 1,
        });
        self.block_ranges.insert(key, refined);
        let address = self.element_address(array, data, offset);
        self.checked_addr.insert((array, key), address);
        (element, address, key)
    }

    /// Scale a checked element offset by the physical width of the view.
    fn element_address(&mut self, array: usize, data: Value, offset: Value) -> Value {
        let array = self.layout.arrays[array];
        let size = match array.storage {
            ArrayStorage::Typed(kind) => kind.element_size() as u32,
            _ => array.element().lane().expect("numeric element").1.bytes(),
        };
        let offset = self
            .builder
            .ins()
            .ishl_imm(offset, i64::from(size.trailing_zeros()));
        self.builder.ins().iadd(data, offset)
    }

    /// Read a bounds-checked element and extend it to the kernel's numeric representation.
    fn load_element(&mut self, array: usize, address: Value) -> Value {
        let array = self.layout.arrays[array];
        let flags = MemFlags::trusted();
        match array.storage {
            ArrayStorage::Typed(kind) => {
                let value = super::super::typed_array::load(self.builder, kind, address);
                match kind {
                    TypedArrayKind::Uint32 => self.builder.ins().fcvt_from_uint(types::F64, value),
                    TypedArrayKind::Float32 | TypedArrayKind::Float64 => {
                        let bits = self.canonical_double_bits(value);
                        self.builder
                            .ins()
                            .bitcast(types::F64, MemFlags::new(), bits)
                    }
                    _ => value,
                }
            }
            _ if array.has_native_lanes() => {
                let ty = array.element().lane().expect("numeric element").1;
                self.builder.ins().load(ty, flags, address, 0)
            }
            _ => unreachable!("unsupported storage for a direct load"),
        }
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
            Kind::Bool | Kind::Undefined | Kind::Null => value,
            Kind::String(str_input) => {
                let len = self.strings[&str_input].1;
                self.builder.ins().icmp_imm(IntCC::NotEqual, len, 0)
            }
            Kind::Object(_) => unreachable!("analyzed truth value"),
        }
    }

    fn compare(&mut self, lhs: Operand, rhs: Operand, condition: IntCC, mode: Comparison) -> Value {
        let lhs_nullish = matches!(lhs.0, Kind::Null | Kind::Undefined);
        let rhs_nullish = matches!(rhs.0, Kind::Null | Kind::Undefined);
        if lhs_nullish || rhs_nullish {
            // Only equality is admitted here. Both kinds have the same
            // unboxed bits, so decide from their guarded types.
            let equal = match mode {
                Comparison::LooseEquality => lhs_nullish && rhs_nullish,
                Comparison::Direct | Comparison::Branch => lhs.0 == rhs.0,
            };
            let result = if condition == IntCC::Equal {
                equal
            } else {
                !equal
            };
            return self.builder.ins().iconst(types::I8, i64::from(result));
        }
        if lhs.0 == rhs.0 && lhs.0 != Kind::Double {
            let res = self.builder.ins().icmp(condition, lhs.1, rhs.1);
            if lhs.0 == Kind::Int {
                self.ssa_compares.insert(res, (lhs.1, rhs.1, condition));
            }
            return res;
        }
        let condition = match (condition, matches!(mode, Comparison::Branch)) {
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

    /// A straight-line integer sum consumed by a single immediate view load
    /// can validate both the JS sum and its index with one unsigned compare.
    fn following_load(&self, index: usize, state: &State, dst: u8) -> Option<usize> {
        if !self.callee_stack.is_empty() {
            return None;
        }
        let op = &self.site.operations[index];
        let next = index + 1;
        if op.next != Target::Inside(next)
            || op.branch.is_some()
            || self.blocks[next].is_some()
            || self.proven(next)
            || self.outer_proven_ops.get(next) == Some(&true)
        {
            return None;
        }
        let Step::Load(_, object, key, _) = self.site.operations[next].step else {
            return None;
        };
        if key != dst || object == dst {
            return None;
        }
        let (array, _) = self.layout.try_element_of(state, object)?;
        (!self.layout.arrays[array].is_boxed()).then_some(array)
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
            Binary::Compare(condition) => {
                return self.compare(lhs, rhs, condition, Comparison::Direct);
            }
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
                } else if let Some(array) = dst.and_then(|r| self.following_load(index, state, r)) {
                    // Widen *before* adding. Two negative operands can otherwise
                    // wrap to a plausible index. Borrowed lengths fit i32, so
                    // passing the check proves the sum is a nonnegative i32.
                    let (data, len) = self.view(array);
                    let left = self.builder.ins().sextend(types::I64, lhs.1);
                    let right = self.builder.ins().sextend(types::I64, rhs.1);
                    let offset = self.builder.ins().iadd(left, right);
                    let outside =
                        self.builder
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThanOrEqual, offset, len);
                    self.check(outside, index, state, operands, Failure::Other);
                    let key = self.builder.ins().ireduce(types::I32, offset);
                    let address = self.element_address(array, data, offset);
                    self.checked_addr.insert((array, key), address);
                    self.block_ranges.insert(
                        key,
                        IntRange {
                            min: 0,
                            max: i64::from(i32::MAX) - 1,
                        },
                    );
                    key
                } else {
                    let (value, overflow) = self.builder.ins().sadd_overflow(lhs.1, rhs.1);
                    self.check(overflow, index, state, operands, Failure::Overflow);
                    value
                };
                self.ssa_ranges.insert(value, IntRange::clamp_i32(min, max));
                if self.wide_mac_dirty.is_some()
                    && (self.block_clean_ranges.contains_key(&lhs.1)
                        || self.block_clean_ranges.contains_key(&rhs.1))
                {
                    let ca = self.clean_range_of(lhs.1);
                    let cb = self.clean_range_of(rhs.1);
                    let cmin = i128::from(ca.min) + i128::from(cb.min);
                    let cmax = i128::from(ca.max) + i128::from(cb.max);
                    self.block_clean_ranges
                        .insert(value, IntRange::clamp_i32(cmin, cmax));
                }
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
                if self.wide_mac_dirty.is_some()
                    && (self.block_clean_ranges.contains_key(&lhs.1)
                        || self.block_clean_ranges.contains_key(&rhs.1))
                {
                    let ca = self.clean_range_of(lhs.1);
                    let cb = self.clean_range_of(rhs.1);
                    let cmin = i128::from(ca.min) - i128::from(cb.max);
                    let cmax = i128::from(ca.max) - i128::from(cb.min);
                    self.block_clean_ranges
                        .insert(value, IntRange::clamp_i32(cmin, cmax));
                }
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
                        let neg_zero = product_is_negative_zero(self.builder, lhs.1, rhs.1, value);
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
        for callee in &self.callee_stack {
            let old_start = self.builder.use_var(callee.callee_start_var);
            let done_so_far = self.builder.ins().isub(old_start, current_remaining);
            let new_start = self.builder.ins().iadd(new_limit, done_so_far);
            self.builder.def_var(callee.callee_start_var, new_start);
        }
        Some(new_limit)
    }

    fn emit_iteration(&mut self, index: usize, state: &State, operands: &OperandState) {
        if let Some(hoisted) = &self.outer_hoisted_iters {
            if self.callee_stack.is_empty()
                && Some(index) == hoisted.inner_iter_idx
                && let Some(carry_var) = hoisted.carry_iters
            {
                let carry = self.builder.use_var(carry_var);
                let next_carry = self.builder.ins().iadd_imm(carry, 1);
                self.builder.def_var(carry_var, next_carry);
            }
            return;
        }
        if let Some(hoisted) = &self.callee_hoisted_iters {
            if self.callee_stack.len() == hoisted.depth + 1
                && Some(index) == hoisted.inner_iter_idx
                && let Some(carry_var) = hoisted.carry_iters
            {
                let carry = self.builder.use_var(carry_var);
                let next_carry = self.builder.ins().iadd_imm(carry, 1);
                self.builder.def_var(carry_var, next_carry);
            }
            return;
        }
        if self.hoisted_remaining.is_some() {
            return;
        }
        if self.callee_stack.is_empty()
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
        if self.preemption_guarded || self.outer_preemption_budgeted {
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
        if self.callee_stack.is_empty() {
            let live = self.site.operations[index].live;
            self.exit(
                state,
                operands,
                Target::Inside(index),
                live,
                Some(Failure::Preempt),
            );
        } else {
            self.deopt_callee(index, state, operands, Failure::Preempt);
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
    ) -> Option<BranchCondition> {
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
                Kind::Undefined | Kind::Null | Kind::Object(_) | Kind::String(_) => None,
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
            Step::LooseEqual(_, lhs, rhs, condition) => {
                let (lhs, rhs) = (self.operand(state, lhs), self.operand(state, rhs));
                Some(self.compare(lhs, rhs, condition, Comparison::LooseEquality))
            }
            Step::Binary(dst, lhs_reg, rhs_reg, operation) => {
                let val = if matches!(operation, Binary::Mul)
                    && result == Kind::Double
                    && self
                        .unit_mul_reg
                        .is_some_and(|m| m == lhs_reg || m == rhs_reg)
                {
                    let other_reg = if self.unit_mul_reg == Some(lhs_reg) {
                        rhs_reg
                    } else {
                        lhs_reg
                    };
                    let other = self.operand(state, other_reg);
                    self.double(other)
                } else {
                    let (lhs, rhs) = (self.operand(state, lhs_reg), self.operand(state, rhs_reg));
                    self.binary(
                        index,
                        state,
                        operands,
                        operation,
                        lhs,
                        rhs,
                        result,
                        Some(dst),
                    )
                };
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
                let res = self.builder.ins().bxor_imm(truth, 1);
                if value.0 == Kind::Bool
                    && let Some(&(lhs, rhs, cc)) = self.ssa_compares.get(&truth)
                {
                    self.ssa_compares.insert(res, (lhs, rhs, cc.complement()));
                }
                Some(res)
            }
            Step::Int32(_, src) => {
                let src = self.operand(state, src);
                Some(self.int32(src, index, state, operands))
            }
            Step::Clamp(dst, lo, hi) => {
                let val = self.operand(state, dst);
                let lo_op = self.operand(state, lo);
                let hi_op = self.operand(state, hi);
                if result == Kind::Int {
                    let gt_hi = self
                        .builder
                        .ins()
                        .icmp(IntCC::SignedGreaterThan, val.1, hi_op.1);
                    let mid = self.builder.ins().select(gt_hi, hi_op.1, val.1);
                    let lt_lo = self
                        .builder
                        .ins()
                        .icmp(IntCC::SignedLessThan, val.1, lo_op.1);
                    Some(self.builder.ins().select(lt_lo, lo_op.1, mid))
                } else {
                    let x = self.double(val);
                    let lo_d = self.double(lo_op);
                    let hi_d = self.double(hi_op);
                    let gt_hi = self.builder.ins().fcmp(FloatCC::GreaterThan, x, hi_d);
                    let mid = self.builder.ins().select(gt_hi, hi_d, x);
                    let lt_lo = self.builder.ins().fcmp(FloatCC::LessThan, x, lo_d);
                    Some(self.builder.ins().select(lt_lo, lo_d, mid))
                }
            }
            Step::Compare(lhs, rhs, condition) => {
                let (lhs, rhs) = (self.operand(state, lhs), self.operand(state, rhs));
                return Some(BranchCondition {
                    value: self.compare(lhs, rhs, condition, Comparison::Branch),
                    sense: true,
                });
            }
            Step::Test(value, sense) => {
                let value = self.operand(state, value);
                return Some(BranchCondition {
                    value: self.truth(value),
                    sense,
                });
            }
            Step::Load(_, object, key, _) => {
                let (array, _) = self.layout.element_of(state, object);
                if let Some((var_idx, byte_off)) = self.lsr_access(index) {
                    if let Some(&cached) = self.lsr_loaded_elems.get(&(array, var_idx, byte_off)) {
                        Some(cached)
                    } else {
                        let base = self.builder.use_var(self.lsr_vars[var_idx].0);
                        let address = if byte_off == 0 {
                            base
                        } else {
                            self.builder.ins().iadd_imm(base, i64::from(byte_off))
                        };
                        let val = self.load_element(array, address);
                        self.lsr_loaded_elems
                            .insert((array, var_idx, byte_off), val);
                        Some(val)
                    }
                } else {
                    let key_op = self.operand(state, key);
                    if key_op.0 == Kind::Int
                        && let Some(&cached) = self.loaded_elems.get(&(array, key_op.1))
                    {
                        Some(cached)
                    } else if self.layout.arrays[array].is_boxed() {
                        let Operand(key_kind, mut key_val) = key_op;
                        if key_kind == Kind::Double {
                            let integer = self.builder.ins().fcvt_to_sint_sat(types::I32, key_val);
                            let exact = self.builder.ins().fcvt_from_sint(types::F64, integer);
                            let inexact =
                                self.builder.ins().fcmp(FloatCC::NotEqual, exact, key_val);
                            self.check(inexact, index, state, operands, Failure::Other);
                            key_val = integer;
                        }
                        if self.range_of(key_val).min < 0 {
                            let negative =
                                self.builder
                                    .ins()
                                    .icmp_imm(IntCC::SignedLessThan, key_val, 0);
                            self.check(negative, index, state, operands, Failure::Other);
                        }
                        let owner = self
                            .load_array_owner(array)
                            .expect("spilled owner for boxed integer array");
                        let sig_read_holey = match self.mode {
                            Mode::Fast { ref sigs, .. } => sigs.read_holey_i32,
                            Mode::Standard { .. } => {
                                unreachable!("boxed integer requires fast mode")
                            }
                        };
                        let out_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                            StackSlotKind::ExplicitSlot,
                            size_of::<i32>() as u32,
                            2,
                        ));
                        let out_ptr = self.builder.ins().stack_addr(types::I64, out_slot, 0);
                        let helper = self
                            .builder
                            .ins()
                            .iconst(types::I64, read_fast_holey_i32 as *const () as usize as i64);
                        let call = self.builder.ins().call_indirect(
                            sig_read_holey,
                            helper,
                            &[owner, key_val, out_ptr],
                        );
                        let ok = self.builder.inst_results(call)[0];
                        let failed = self.builder.ins().icmp_imm(IntCC::Equal, ok, 0);
                        self.check(failed, index, state, operands, Failure::Other);
                        let val = self.builder.ins().stack_load(types::I32, out_slot, 0);
                        self.loaded_elems.insert((array, key_val), val);
                        Some(val)
                    } else {
                        let (kind, address, key_i32) =
                            self.element(index, state, operands, object, key, None);
                        let val = self.load_element(array, address);
                        if kind == Kind::Int
                            && let Some(wm) = self.wide_mac_dirty
                        {
                            let full_mask = (1_i64 << (2 * i64::from(wm.shift))) - 1;
                            let clean_range = IntRange {
                                min: 0,
                                max: full_mask,
                            };
                            if (self.clean_ro_arrays & (1_u64 << array)) != 0 {
                                self.ssa_ranges.insert(val, clean_range);
                            } else if (wm.arrays_mask & (1_u64 << array)) != 0 {
                                if self.pending_dirty.is_some_and(|p| p.array == array) {
                                    self.commit_pending_dirty();
                                }
                                let is_guarded_dirty = self.callee().is_some_and(|c| {
                                    c.guarded_dirty_loads.get(index).copied().unwrap_or(false)
                                });
                                if is_guarded_dirty {
                                    self.block_clean_ranges.insert(
                                        val,
                                        IntRange {
                                            min: 0,
                                            max: (2 * full_mask + 1).min(i64::from(i32::MAX)),
                                        },
                                    );
                                } else {
                                    self.block_clean_ranges.insert(val, clean_range);
                                }
                            }
                        }
                        self.loaded_elems.insert((array, key_i32), val);
                        Some(val)
                    }
                }
            }
            Step::Store(object, key, value) => {
                let (array, kind) = self.layout.element_of(state, object);
                if let ArrayStorage::Typed(element) = self.layout.arrays[array].storage {
                    let done = self.builder.create_block();
                    let Operand(_, value) = self.operand(state, value);
                    let (_, address, _) =
                        self.element(index, state, operands, object, key, Some(done));
                    super::super::typed_array::store(self.builder, element, address, value);
                    self.builder.ins().jump(done, &[]);
                    self.builder.seal_block(done);
                    self.builder.switch_to_block(done);
                    // A narrower lane or Float32 can change the value. Reload
                    // through the actual view, including overlapping aliases.
                    self.invalidate_loaded_elems_for_store(Some(array));
                    self.last_store = None;
                    return None;
                }
                let is_appendable = if let Some(callee) = self.callee() {
                    !self.layout.mutable_props.is_empty()
                        && Self::callee_store_is_appendable(self.layout, callee.call, index)
                } else {
                    self.layout.phase_count == 1
                        && Self::store_is_appendable(self.site, self.layout, &self.blocks, index)
                };
                if !self.proven(index)
                    && (self.appendable_arrays & (1_u64 << array)) != 0
                    && self.view_vars[array].is_some()
                    && is_appendable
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
                            self.record_wide_mac_store(array, key, key_op.1, store_val);
                        }
                        self.invalidate_loaded_elems_for_store(Some(array));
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
                    self.callee_grew_arrays |= 1_u64 << array;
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
                        let Some((k_data_var, k_len_var)) = self.view_vars[k] else {
                            continue;
                        };
                        if k == array {
                            self.builder.def_var(k_data_var, new_data);
                            self.builder.def_var(k_len_var, new_len);
                        } else if (self.non_aliased_ro & (1_u64 << k)) == 0 {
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
                        self.record_wide_mac_store(array, key, key_val, store_val);
                    }
                    self.checked_addr.clear();
                    self.checked_addr.insert((array, key_val), done_addr);
                    self.invalidate_loaded_elems_for_store(Some(array));
                    self.loaded_elems.insert((array, key_val), store_val);
                    self.last_store = Some((array, store_val, done_addr));
                    return None;
                }
                if let Some((var_idx, byte_off)) = self.lsr_access(index)
                    && self.wide_mac_dirty.is_none()
                {
                    let base = self.builder.use_var(self.lsr_vars[var_idx].0);
                    let address = if byte_off == 0 {
                        base
                    } else {
                        self.builder.ins().iadd_imm(base, i64::from(byte_off))
                    };
                    let value = self.operand(state, value);
                    let value = if kind == Kind::Double {
                        self.double(value)
                    } else {
                        self.exact_int(index, state, operands, value)
                    };
                    self.builder
                        .ins()
                        .store(MemFlags::trusted(), value, address, 0);
                    self.invalidate_loaded_elems_for_store(Some(array));
                    self.lsr_loaded_elems
                        .insert((array, var_idx, byte_off), value);
                    self.last_store = Some((array, value, address));
                    return None;
                }
                let (kind, address, key_i32) =
                    self.element(index, state, operands, object, key, None);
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
                    self.record_wide_mac_store(array, key, key_i32, value);
                }
                // Any store may alias another mutable view, so drop non-RO cached
                // element values except the exact `(array, key_i32)` we just wrote.
                self.invalidate_loaded_elems_for_store(Some(array));
                self.loaded_elems.insert((array, key_i32), value);
                self.last_store = Some((array, value, address));
                return None;
            }
            Step::Named(_, object, ic, length) => {
                let code = self.callee().map_or(0, |c| c.call.code_index);
                match state[usize::from(object)].expect("object").kind {
                    Kind::Object(object) => {
                        if !length && let Some(prop) = self.layout.mutable_prop_of(object, code, ic)
                        {
                            let (var, _) = self.mutable_vars[usize::from(prop)];
                            let raw = self.builder.use_var(var);
                            let val = self.builder.func.dfg.resolve_aliases(raw);
                            if let Some(range) = self
                                .callee_stack
                                .iter()
                                .rev()
                                .find_map(|c| c.loop_mut_prop_ranges[usize::from(prop)])
                            {
                                self.block_ranges
                                    .entry(val)
                                    .and_modify(|r| *r = r.intersect(range))
                                    .or_insert(range);
                            }
                            Some(val)
                        } else {
                            self.inputs[self.layout.find(Source::Named {
                                object,
                                code,
                                ic,
                                length,
                            })]
                        }
                    }
                    Kind::String(str_input) => {
                        if length {
                            Some(self.strings[&str_input].1)
                        } else {
                            self.inputs[self.layout.find(Source::StringProto { code, ic })]
                        }
                    }
                    _ => unreachable!("analyzed object or string"),
                }
            }
            Step::StoreNamed(object, value, ic) => {
                let Kind::Object(object) = state[usize::from(object)].expect("object").kind else {
                    unreachable!("analyzed object");
                };
                let code = self.callee().map_or(0, |c| c.call.code_index);
                let prop = self
                    .layout
                    .mutable_prop_of(object, code, ic)
                    .expect("analyzed mutable property");
                let val = self.operand(state, value);
                self.set_mutable_slot(usize::from(prop), val);
                return None;
            }
            Step::StoreBinding(value, source) => {
                let slot = self
                    .layout
                    .mutable_binding_slot(self.layout.find(source))
                    .expect("mutable capture");
                let val = self.operand(state, value);
                self.set_mutable_slot(slot, val);
                return None;
            }
            Step::Hoisted(_, source) => {
                if let Some(callee) = self.callee() {
                    match source {
                        Source::This => callee.receiver_val,
                        Source::Global { .. } | Source::CalleeBinding { .. } => {
                            let input = self.layout.find(source);
                            if let Some(slot) = self.layout.mutable_binding_slot(input) {
                                Some(self.builder.use_var(self.mutable_vars[slot].0))
                            } else {
                                self.inputs[input]
                            }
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
            Step::Push(_) | Step::Pop(_) | Step::Call(_) | Step::ColdDeopt => {
                unreachable!("stack/call/deopt step handled before emit_step");
            }
        };
        let (register, kind) = written.expect("written register");
        self.set(usize::from(register), kind, value);
        None
    }

    fn converts_callee(
        call: &InlinedCall,
        state: &State,
        acc: Kind,
        operands: &OperandState,
        target: usize,
    ) -> bool {
        let next = call.states[target].as_ref().expect("reached callee block");
        let reg_diff = state.iter().zip(next).any(|(held, next)| {
            matches!((held, next), (Some(held), Some(next)) if held.kind != next.kind)
        });
        if reg_diff {
            return true;
        }
        let next_acc = call.acc_states[target].expect("reached callee acc");
        if acc != next_acc {
            return true;
        }
        let next_ops = call.operand_states[target]
            .as_ref()
            .expect("reached callee operands");
        operands
            .iter()
            .zip(next_ops.iter())
            .any(|(&cur, &next)| cur != next)
    }

    fn flow_callee(
        &mut self,
        blocks: &[Option<Block>],
        state: &State,
        acc: Kind,
        operands: &OperandState,
        target: usize,
    ) {
        let (next, next_acc, next_ops) = {
            let call = self.callee().expect("active callee").call;
            (
                *call.states[target].as_ref().expect("reached callee block"),
                call.acc_states[target].expect("reached callee acc"),
                call.operand_states[target]
                    .clone()
                    .expect("reached callee operands"),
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
        for (slot, (&cur, &next)) in operands.iter().zip(next_ops.iter()).enumerate() {
            if cur == Kind::Int && next == Kind::Double {
                let value = self
                    .get_operand_slot(slot, Kind::Int)
                    .expect("callee int operand");
                let value = self.builder.ins().fcvt_from_sint(types::F64, value);
                self.set_operand_slot(slot, Kind::Double, Some(value));
            }
        }
        if let Some(pending) = self.pending_dirty {
            let call = self.callee().expect("active callee").call;
            let drop_pending = self.callee_target_unconditionally_overwrites(
                call,
                target,
                pending.array,
                pending.key_reg,
                false,
            ) || self.wide_mac_dirty.is_some_and(|wm| {
                let full_mask = (1_i64 << (2 * i64::from(wm.shift))) - 1;
                let cr = self.clean_range_of(pending.store_val);
                cr.min >= 0
                    && cr.max <= 2 * full_mask + 1
                    && self
                        .callee_guarded_dirty_header(call, target, full_mask)
                        .is_some_and(|(hdr_arr, hdr_key)| {
                            let pending_key =
                                self.builder.func.dfg.resolve_aliases(pending.key_val);
                            hdr_arr == pending.array
                                && self.get(usize::from(hdr_key), Kind::Int) == Some(pending_key)
                        })
            });
            if drop_pending {
                self.pending_dirty = None;
            } else {
                self.commit_pending_dirty();
            }
        }
        let block = blocks[target].expect("callee branch target block");
        self.builder.ins().jump(block, &[]);
    }

    fn emit_inlined_call(
        &mut self,
        caller_ci: usize,
        call: &'a InlinedCall,
        caller_state: &State,
        caller_acc: Kind,
        caller_operands: &mut OperandState,
    ) {
        if self.ir_budget_exceeded || self.builder.func.dfg.num_insts() > MAX_IR + 512 {
            self.ir_budget_exceeded = true;
            return;
        }
        self.commit_pending_dirty();
        let base = caller_operands.len() - (usize::from(call.argc) + 2);
        let before_operands = caller_operands.clone();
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
            Self::compute_callee_reg_analysis(call);
        let return_block = self.builder.create_block();
        if let Some((_, ty)) = call.return_kind.lane() {
            self.builder.append_block_param(return_block, ty);
        }
        let callee_start_var = self.builder.declare_var(types::I64);
        let start_val = if self.outer_hoisted_iters.is_some() {
            self.builder.ins().iconst(types::I64, 0)
        } else {
            self.builder.use_var(self.remaining)
        };
        self.builder.def_var(callee_start_var, start_val);

        // Inlined callees never append to dense arrays or modify caller
        // registers, so snapshot mutable `view_vars` into SSA `views` and
        // preserve caller `checked_addr`, `block_ranges`, `block_clean_ranges`,
        // `expr_cse`, per-loop proofs, and non-aliased read-only `loaded_elems`.
        let saved_view_vars = self.view_vars.clone();
        let saved_views = self.views.clone();
        let saved_checked_addr = self.checked_addr.clone();
        let saved_block_ranges = self.block_ranges.clone();
        let saved_block_clean_ranges = self.block_clean_ranges.clone();
        let saved_expr_cse = self.expr_cse.clone();
        let saved_proven = std::mem::take(&mut self.proven);
        let saved_proven_start = std::mem::replace(&mut self.proven_start, 0);
        let saved_preemption_guarded = std::mem::replace(&mut self.preemption_guarded, false);
        let saved_hoisted_remaining = self.hoisted_remaining.take();
        let saved_truncate_ops = std::mem::take(&mut self.truncate_ops);
        let saved_truncate_start = std::mem::replace(&mut self.truncate_start, 0);
        let saved_callee_grew_arrays = std::mem::replace(&mut self.callee_grew_arrays, 0);
        let keep_ro = self.non_aliased_ro;
        let saved_ro_elems: FxHashMap<(usize, Value), Value> = if keep_ro == 0 {
            FxHashMap::default()
        } else {
            self.loaded_elems
                .iter()
                .filter(|&(&(arr, _), _)| (keep_ro & (1_u64 << arr)) != 0)
                .map(|(&k, &v)| (k, v))
                .collect()
        };
        for array in 0..self.views.len() {
            if (self.non_aliased_ro & (1_u64 << array)) != 0
                && let Some((data_var, len_var)) = self.view_vars[array]
            {
                let data = self.builder.use_var(data_var);
                let len = self.builder.use_var(len_var);
                self.views[array] = (data, len);
                self.view_vars[array] = None;
            }
        }

        let reg_count = usize::from(call.plan.register_count);
        let mut uniform_reg_kinds = [None; MAX_REGISTERS];
        let mut reg_seen = [false; MAX_REGISTERS];
        let mut reg_mixed = [false; MAX_REGISTERS];
        for (ci, op) in call.plan.operations.iter().enumerate() {
            let Some(state) = call.states[ci] else {
                continue;
            };
            for (r, held) in state.iter().enumerate().take(reg_count) {
                if op.live & bit(r) == 0 || reg_mixed[r] {
                    continue;
                }
                let kind = held.map_or(Kind::Undefined, |h| h.kind);
                if !reg_seen[r] {
                    reg_seen[r] = true;
                    uniform_reg_kinds[r] = Some(kind);
                } else if uniform_reg_kinds[r] != Some(kind) {
                    reg_mixed[r] = true;
                    uniform_reg_kinds[r] = None;
                }
            }
        }
        let mut init_callee_regs = [[None; 3]; MAX_REGISTERS];
        let mut zero_i32 = None;
        let mut zero_double = None;
        let mut zero_i8 = None;
        for (r, kind) in uniform_reg_kinds.into_iter().enumerate().take(reg_count) {
            let Some(kind) = kind else {
                continue;
            };
            if let Some((lane, ty)) = kind.lane() {
                let var = self.builder.declare_var(ty);
                let zero = match ty {
                    types::I32 => {
                        *zero_i32.get_or_insert_with(|| self.builder.ins().iconst(types::I32, 0))
                    }
                    types::F64 => {
                        *zero_double.get_or_insert_with(|| self.builder.ins().f64const(0.0))
                    }
                    types::I8 => {
                        *zero_i8.get_or_insert_with(|| self.builder.ins().iconst(types::I8, 0))
                    }
                    _ => unreachable!("unexpected lane type"),
                };
                self.builder.def_var(var, zero);
                init_callee_regs[r][lane] = Some(var);
            }
        }

        let entry_block = callee_blocks[0].expect("callee entry block");
        let mut unsealed_callee: Vec<Block> = callee_blocks.iter().copied().flatten().collect();
        self.builder.ins().jump(entry_block, &[]);
        if first_loop_header > 0 {
            self.builder.seal_block(entry_block);
            unsealed_callee.retain(|&b| b != entry_block);
        }

        let guarded_dirty_loads = self.compute_callee_guarded_dirty_loads(call);
        self.callee_stack.push(CalleeEmitState {
            caller_ci,
            caller_state: *caller_state,
            caller_acc,
            caller_operands: before_operands,
            call,
            callee_blocks: callee_blocks.clone(),
            callee_regs: init_callee_regs,
            callee_operands: [[None; 3]; MAX_LOOP_OPERANDS],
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
            deopt_body: None,
            uniform_reg_kinds,
            deopt_ancestors: None,
            guarded_dirty_loads,
            loop_reg_ranges: [None; MAX_REGISTERS],
            loop_val_ranges: ArrayVec::new(),
            loop_mut_prop_ranges: [None; MAX_MUTABLE_SLOTS],
            nested_proven_spans: FxHashMap::default(),
            nested_proven_positive: FxHashMap::default(),
            pending_carry_range: None,
        });

        let mut callee_blocks = callee_blocks;
        let top_loops = Self::find_callee_top_level_loops(call, &callee_blocks);
        let mut pos = 0_usize;
        let mut extra_pred: Option<usize> = None;

        for lp in top_loops {
            if self.ir_budget_exceeded || self.builder.func.dfg.num_insts() > MAX_IR + 512 {
                self.ir_budget_exceeded = true;
                self.callee_stack.pop();
                return;
            }
            let CalleeTopLoop { start, entry, last } = lp;
            if start < pos {
                continue;
            }
            let bounds_res = Bounds::for_callee_rotated(call, start, entry, last, self.layout);
            if let Some(bounds) = bounds_res {
                let header = entry;
                let header_state = call.states[header].expect("callee header state");
                let header_acc = call.acc_states[header].expect("callee header acc");
                let header_ops = call.operand_states[header]
                    .clone()
                    .expect("callee header operands");
                let zero_trip_exit = bounds.before_test_pure.then_some(()).and_then(|()| {
                    let target = bounds.exit_target?;
                    let exit_live = call.plan.operations[target].live;
                    (bounds.before_test_writes & exit_live == 0).then_some(target)
                });

                // When `WideMac` is taken via `zero_trip_exit`, `xl = x & half_mask` and
                // `xh = x >> shift` in `pos..start` are only needed on cold deopt paths;
                // sink them out of the hot preheader into `fail_block` / `preempt_block`.
                let sunk_split = zero_trip_exit.and_then(|exit_target| {
                    if pos != 0 || start != entry {
                        return None;
                    }
                    let mac = bounds.wide_mac.as_ref()?;
                    let exit_live = call.plan.operations[exit_target].live;
                    Self::find_sinkable_wide_mac_split(call, header, mac, exit_live)
                });
                let skip_ops = sunk_split.map(|(_, xl_ci, xh_ci)| (xl_ci, xh_ci));
                if pos < start {
                    self.callee_body_skip(
                        call,
                        &callee_blocks,
                        pos..start,
                        return_block,
                        skip_ops,
                        extra_pred,
                        &mut unsealed_callee,
                    );
                }
                for blk in callee_blocks[..start].iter().copied().flatten() {
                    if let Some(p) = unsealed_callee.iter().position(|&b| b == blk) {
                        self.builder.seal_block(blk);
                        unsealed_callee.swap_remove(p);
                    }
                }
                let preheader = callee_blocks[header].expect("callee loop header");
                self.builder.switch_to_block(preheader);
                self.builder.seal_block(preheader);
                unsealed_callee.retain(|&b| b != preheader);
                self.clear_block_cache();
                self.pending_dirty = None;

                if let Some(exit_target) = zero_trip_exit {
                    let const_trips = self.const_trips(&bounds);
                    let parent_proven_pos = if header == first_loop_header {
                        if self.callee_stack.len() == 1 {
                            self.callee_proven_positive.get(&caller_ci) == Some(&true)
                        } else if self.callee_stack.len() >= 2 {
                            self.callee_stack[self.callee_stack.len() - 2]
                                .nested_proven_positive
                                .get(&caller_ci)
                                == Some(&true)
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    let trips_positive = const_trips.is_some_and(|c| c > 0) || parent_proven_pos;
                    let zero_trip = (!trips_positive).then(|| self.builder.create_block());
                    let fail_block = self.builder.create_block();
                    self.builder.set_cold_block(fail_block);
                    let preempt_block = (!self.outer_preemption_budgeted).then(|| {
                        let b = self.builder.create_block();
                        self.builder.set_cold_block(b);
                        b
                    });
                    let can_bulk_fill = bounds.wide_mac.is_none()
                        && bounds.fill.as_ref().is_some_and(|fill| {
                            self.has_array_owner(fill.array) && self.view_vars[fill.array].is_some()
                        });
                    let can_bulk_copy = bounds.wide_mac.is_none()
                        && !can_bulk_fill
                        && bounds.copy.as_ref().is_some_and(|copy| {
                            let src_kind = self.layout.arrays[copy.src_array].element();
                            let dst_kind = self.layout.arrays[copy.dst_array].element();
                            let dirty_ok = self.wide_mac_dirty.is_none_or(|wm| {
                                (wm.arrays_mask & (1_u64 << copy.dst_array)) == 0
                                    || (wm.arrays_mask & (1_u64 << copy.src_array)) != 0
                                    || (self.clean_ro_arrays & (1_u64 << copy.src_array)) != 0
                            });
                            src_kind == dst_kind && dirty_ok
                        });
                    let trips = self.guard_loop_bounds(
                        &bounds,
                        zero_trip,
                        fail_block,
                        preempt_block,
                        can_bulk_fill || can_bulk_copy,
                    );

                    if let Some(wide_mac) = &bounds.wide_mac {
                        let exit_live = call.plan.operations[exit_target].live;
                        let override_raw_x = sunk_split.map(|(raw_x_reg, _, _)| {
                            self.get(usize::from(raw_x_reg), Kind::Int)
                                .expect("sunk wide mac raw_x")
                        });
                        let c_init_range = self
                            .get(usize::from(wide_mac.carry), Kind::Int)
                            .map(|v| self.range_of(v));
                        self.emit_wide_mac(
                            wide_mac,
                            trips,
                            const_trips,
                            exit_live,
                            fail_block,
                            override_raw_x,
                            Some(&saved_ro_elems),
                        );
                        let c_mac_range = self
                            .get(usize::from(wide_mac.carry), Kind::Int)
                            .map(|v| self.range_of(v));
                        self.flow_callee(
                            &callee_blocks,
                            &header_state,
                            header_acc,
                            &header_ops,
                            exit_target,
                        );

                        if let Some(zero_trip) = zero_trip {
                            self.builder.seal_block(zero_trip);
                            self.builder.switch_to_block(zero_trip);
                            self.flow_callee(
                                &callee_blocks,
                                &header_state,
                                header_acc,
                                &header_ops,
                                exit_target,
                            );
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
                            let callee = self.callee_mut().expect("active callee");
                            callee.current_ci = header;
                            callee.current_acc = header_acc;
                        }
                        self.deopt_callee(header, &header_state, &header_ops, Failure::Other);

                        if let Some(preempt_block) = preempt_block {
                            self.builder.seal_block(preempt_block);
                            self.builder.switch_to_block(preempt_block);
                            if let Some(raw_x) = override_raw_x {
                                materialize_sunk_split(self, raw_x);
                            }
                            {
                                let callee = self.callee_mut().expect("active callee");
                                callee.current_ci = header;
                                callee.current_acc = header_acc;
                            }
                            self.deopt_callee(header, &header_state, &header_ops, Failure::Preempt);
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
                            unsealed_callee.retain(|&b| b != exit_blk);
                            if zero_trip.is_some()
                                && let (Some(a), Some(b)) = (c_init_range, c_mac_range)
                            {
                                self.callee_mut()
                                    .expect("active callee")
                                    .pending_carry_range = Some((
                                    exit_target,
                                    wide_mac.carry,
                                    IntRange {
                                        min: a.min.min(b.min),
                                        max: a.max.max(b.max),
                                    },
                                ));
                            }
                        }
                    } else if can_bulk_fill {
                        let fill = bounds.fill.as_ref().expect("bulk fill verified");
                        self.emit_callee_bulk_fill(fill, trips, fail_block);
                        self.flow_callee(
                            &callee_blocks,
                            &header_state,
                            header_acc,
                            &header_ops,
                            exit_target,
                        );

                        if let Some(zero_trip) = zero_trip {
                            self.builder.seal_block(zero_trip);
                            self.builder.switch_to_block(zero_trip);
                            self.flow_callee(
                                &callee_blocks,
                                &header_state,
                                header_acc,
                                &header_ops,
                                exit_target,
                            );
                        }

                        self.builder.seal_block(fail_block);
                        self.builder.switch_to_block(fail_block);
                        {
                            let callee = self.callee_mut().expect("active callee");
                            callee.current_ci = header;
                            callee.current_acc = header_acc;
                        }
                        self.deopt_callee(header, &header_state, &header_ops, Failure::Other);

                        if let Some(preempt_block) = preempt_block {
                            self.builder.seal_block(preempt_block);
                            self.builder.switch_to_block(preempt_block);
                            {
                                let callee = self.callee_mut().expect("active callee");
                                callee.current_ci = header;
                                callee.current_acc = header_acc;
                            }
                            self.deopt_callee(header, &header_state, &header_ops, Failure::Preempt);
                        }
                    } else if can_bulk_copy {
                        let copy = bounds.copy.as_ref().expect("bulk copy verified");
                        self.emit_callee_bulk_copy(copy, trips, fail_block);
                        self.flow_callee(
                            &callee_blocks,
                            &header_state,
                            header_acc,
                            &header_ops,
                            exit_target,
                        );

                        if let Some(zero_trip) = zero_trip {
                            self.builder.seal_block(zero_trip);
                            self.builder.switch_to_block(zero_trip);
                            self.flow_callee(
                                &callee_blocks,
                                &header_state,
                                header_acc,
                                &header_ops,
                                exit_target,
                            );
                        }

                        self.builder.seal_block(fail_block);
                        self.builder.switch_to_block(fail_block);
                        {
                            let callee = self.callee_mut().expect("active callee");
                            callee.current_ci = header;
                            callee.current_acc = header_acc;
                        }
                        self.deopt_callee(header, &header_state, &header_ops, Failure::Other);

                        if let Some(preempt_block) = preempt_block {
                            self.builder.seal_block(preempt_block);
                            self.builder.switch_to_block(preempt_block);
                            {
                                let callee = self.callee_mut().expect("active callee");
                                callee.current_ci = header;
                                callee.current_acc = header_acc;
                            }
                            self.deopt_callee(header, &header_state, &header_ops, Failure::Preempt);
                        }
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
                        for block in guarded[start..=last].iter_mut().flatten() {
                            *block = self.builder.create_block();
                            unsealed_callee.push(*block);
                        }
                        self.builder
                            .ins()
                            .jump(guarded[header].expect("guarded header"), &[]);

                        if let Some(zero_trip) = zero_trip {
                            self.builder.seal_block(zero_trip);
                            self.builder.switch_to_block(zero_trip);
                            self.flow_callee(
                                &callee_blocks,
                                &header_state,
                                header_acc,
                                &header_ops,
                                exit_target,
                            );
                        }

                        self.builder.seal_block(fail_block);
                        self.builder.switch_to_block(fail_block);
                        {
                            let callee = self.callee_mut().expect("active callee");
                            callee.current_ci = header;
                            callee.current_acc = header_acc;
                        }
                        self.deopt_callee(header, &header_state, &header_ops, Failure::Other);

                        if let Some(preempt_block) = preempt_block {
                            self.builder.seal_block(preempt_block);
                            self.builder.switch_to_block(preempt_block);
                            {
                                let callee = self.callee_mut().expect("active callee");
                                callee.current_ci = header;
                                callee.current_acc = header_acc;
                            }
                            self.deopt_callee(header, &header_state, &header_ops, Failure::Preempt);
                        }

                        self.proven = bounds.proven;
                        self.proven_start = start;
                        self.preemption_guarded = true;
                        self.hoisted_remaining = hoisted;
                        self.callee_mut()
                            .expect("active callee")
                            .callee_blocks
                            .clone_from(&guarded);
                        self.callee_body(
                            call,
                            &guarded,
                            start..last + 1,
                            return_block,
                            Some(exit_target),
                            &mut unsealed_callee,
                        );
                        self.proven.clear();
                        self.proven_start = 0;
                        self.preemption_guarded = false;
                        self.hoisted_remaining = None;
                        self.callee_mut()
                            .expect("active callee")
                            .callee_blocks
                            .clone_from(&callee_blocks);
                    }
                    extra_pred = Some(exit_target);
                    pos = last + 1;
                } else {
                    let checked = self.builder.create_block();
                    unsealed_callee.push(checked);
                    let trips =
                        self.guard_loop_bounds(&bounds, Some(checked), checked, None, false);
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
                    for block in guarded[start..=last].iter_mut().flatten() {
                        *block = self.builder.create_block();
                        unsealed_callee.push(*block);
                    }
                    self.builder
                        .ins()
                        .jump(guarded[header].expect("guarded header"), &[]);
                    self.proven = bounds.proven;
                    self.proven_start = start;
                    self.preemption_guarded = true;
                    self.hoisted_remaining = hoisted;
                    self.callee_mut()
                        .expect("active callee")
                        .callee_blocks
                        .clone_from(&guarded);
                    self.callee_body(
                        call,
                        &guarded,
                        start..last + 1,
                        return_block,
                        None,
                        &mut unsealed_callee,
                    );
                    self.proven.clear();
                    self.proven_start = 0;
                    self.preemption_guarded = false;
                    self.hoisted_remaining = None;
                    callee_blocks[header] = Some(checked);
                    self.callee_mut()
                        .expect("active callee")
                        .callee_blocks
                        .clone_from(&callee_blocks);
                    self.callee_body(
                        call,
                        &callee_blocks,
                        start..last + 1,
                        return_block,
                        None,
                        &mut unsealed_callee,
                    );
                    extra_pred = None;
                    pos = last + 1;
                }
            } else {
                let outer_plan = self.analyze_callee_outer_loop(call, start, entry, last);
                if let Some(plan) = outer_plan {
                    if pos < start {
                        self.callee_body_skip(
                            call,
                            &callee_blocks,
                            pos..start,
                            return_block,
                            None,
                            extra_pred,
                            &mut unsealed_callee,
                        );
                    }
                    let exit_target = plan.exit_target;
                    self.emit_hoisted_callee_outer_loop(
                        call,
                        plan,
                        &callee_blocks,
                        return_block,
                        &mut unsealed_callee,
                    );
                    extra_pred = Some(exit_target);
                    pos = last + 1;
                }
            }
        }

        if pos < call.plan.operations.len() {
            self.callee_body(
                call,
                &callee_blocks,
                pos..call.plan.operations.len(),
                return_block,
                extra_pred,
                &mut unsealed_callee,
            );
        }

        if self.ir_budget_exceeded || self.builder.func.dfg.num_insts() > MAX_IR + 512 {
            self.ir_budget_exceeded = true;
            self.callee_stack.pop();
            return;
        }
        for b in unsealed_callee {
            self.builder.seal_block(b);
        }
        let depth = self.callee_stack.len() - 1;
        if let Some(body_blk) = self.callee_stack[depth].deopt_body {
            self.emit_callee_deopt_body(depth, body_blk);
        }
        if let Some(deopt_blk) = self.callee_stack[depth].deopt_ancestors {
            self.emit_callee_deopt_ancestors(depth, deopt_blk);
        }

        let ret_range = self.callee_stack.pop().and_then(|c| c.return_range);
        self.view_vars = saved_view_vars;
        self.views = saved_views;
        self.proven = saved_proven;
        self.proven_start = saved_proven_start;
        self.preemption_guarded = saved_preemption_guarded;
        self.hoisted_remaining = saved_hoisted_remaining;
        self.truncate_ops = saved_truncate_ops;
        self.truncate_start = saved_truncate_start;
        let child_grew = self.callee_grew_arrays;
        self.callee_grew_arrays = saved_callee_grew_arrays | child_grew;
        self.builder.seal_block(return_block);
        self.builder.switch_to_block(return_block);
        self.checked_addr = if child_grew != 0 {
            saved_checked_addr
                .into_iter()
                .filter(|&((arr, _), _)| (keep_ro & (1_u64 << arr)) != 0)
                .collect()
        } else {
            saved_checked_addr
        };
        self.block_ranges = saved_block_ranges;
        self.block_clean_ranges = saved_block_clean_ranges;
        self.expr_cse = saved_expr_cse;
        self.loaded_elems = saved_ro_elems;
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
        caller_operands.truncate(base);
        caller_operands.push(call.return_kind);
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
        call: &'a InlinedCall,
        callee_blocks: &[Option<Block>],
        operations: std::ops::Range<usize>,
        return_block: Block,
        extra_pred: Option<usize>,
        unsealed_callee: &mut Vec<Block>,
    ) {
        self.callee_body_skip(
            call,
            callee_blocks,
            operations,
            return_block,
            None,
            extra_pred,
            unsealed_callee,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn callee_body_skip(
        &mut self,
        call: &'a InlinedCall,
        callee_blocks: &[Option<Block>],
        operations: std::ops::Range<usize>,
        return_block: Block,
        skip_ops: Option<(usize, usize)>,
        extra_pred: Option<usize>,
        unsealed_callee: &mut Vec<Block>,
    ) {
        type BlockCache = (
            FxHashMap<Value, IntRange>,
            FxHashMap<Value, IntRange>,
            FxHashMap<(usize, Value), Value>,
            FxHashMap<(usize, Value), Value>,
            FxHashMap<(u8, Value, Value), Value>,
            Option<PendingDirty>,
        );
        let ops_end = operations.end;
        let mut pred_count = vec![0_u16; call.plan.operations.len()];
        if !pred_count.is_empty() {
            pred_count[0] = 1;
        }
        if let Some(extra) = extra_pred
            && extra < pred_count.len()
        {
            pred_count[extra] = pred_count[extra].saturating_add(1);
        }
        for (idx, op) in call.plan.operations.iter().enumerate() {
            if call.states[idx].is_none() {
                continue;
            }
            for target in op.next.into_iter().chain(op.branch) {
                pred_count[target] = pred_count[target].saturating_add(1);
            }
        }
        let mut saved_caches: FxHashMap<usize, BlockCache> = FxHashMap::default();
        let mut truncation_end = operations.start;
        for ci in operations {
            if self.ir_budget_exceeded || self.builder.func.dfg.num_insts() > MAX_IR + 512 {
                self.ir_budget_exceeded = true;
                return;
            }
            let Some(mut cstate) = call.states[ci] else {
                continue;
            };
            let mut cacc = call.acc_states[ci].expect("reached callee acc");
            let mut cops = call.operand_states[ci]
                .clone()
                .expect("reached callee operands");
            if let Some(block) = callee_blocks[ci] {
                self.builder.switch_to_block(block);
                let pending_carry = self
                    .callee_mut()
                    .expect("active callee")
                    .pending_carry_range
                    .take_if(|(target, _, _)| *target == ci);
                if let Some((_, carry_reg, range)) = pending_carry
                    && let Some(merged_c) = self.get(usize::from(carry_reg), Kind::Int)
                {
                    self.ssa_ranges.insert(merged_c, range);
                }
                if let Some((ranges, clean_ranges, addrs, elems, exprs, pending)) =
                    saved_caches.remove(&ci)
                {
                    // Single-predecessor forward block whose unique predecessor was
                    // already emitted; sealing now lets `use_var` resolve straight to
                    // the dominating SSA `Value`s instead of creating deferred aliases.
                    if let Some(pos) = unsealed_callee.iter().position(|&b| b == block) {
                        self.builder.seal_block(block);
                        unsealed_callee.swap_remove(pos);
                    }
                    self.block_ranges = ranges;
                    self.block_clean_ranges = clean_ranges;
                    self.checked_addr = addrs;
                    self.loaded_elems = elems;
                    self.lsr_loaded_elems.clear();
                    self.expr_cse = exprs;
                    self.pending_dirty = pending;
                    self.last_store = None;
                } else {
                    self.clear_block_cache();
                    self.pending_dirty = None;
                }
            }
            if ci >= truncation_end {
                truncation_end =
                    self.analyze_callee_region_truncation(call, callee_blocks, ci, ops_end);
            }
            {
                let callee = self.callee_mut().expect("active callee");
                callee.current_acc = cacc;
                callee.current_ci = ci;
            }

            let cop = &call.plan.operations[ci];
            let before = cstate;
            if call.cold_deopts[ci] {
                self.deopt_callee(ci, &before, &cops, Failure::Other);
                continue;
            }

            let condition = match cop.step {
                CalleeStep::Loop(Step::Push(src)) => {
                    let kind = before[usize::from(src)].expect("analyzed push").kind;
                    let value = self.get(usize::from(src), kind);
                    let slot = cops.len();
                    cops.push(kind);
                    self.set_operand_slot(slot, kind, value);
                    None
                }
                CalleeStep::Loop(Step::Pop(dst)) => {
                    let kind = cops.pop().expect("analyzed pop");
                    let slot = cops.len();
                    if let Some(register) = dst {
                        let value = self.get_operand_slot(slot, kind);
                        write_state(&mut cstate, register, kind);
                        self.set(usize::from(register), kind, value);
                    }
                    None
                }
                CalleeStep::Loop(Step::Call(_)) => {
                    match call.nested_calls.get(&ci).expect("analyzed nested call") {
                        CalleeCall::Inlined(inner) => {
                            self.emit_inlined_call(ci, inner, &before, cacc, &mut cops);
                        }
                        builtin @ (CalleeCall::MathMax
                        | CalleeCall::MathMin
                        | CalleeCall::MathFloor
                        | CalleeCall::StringCharCodeAt(_)) => {
                            self.emit_math_builtin_call(ci, builtin, &before, &mut cops);
                        }
                        CalleeCall::Deopt => {
                            self.pending_dirty = None;
                            self.deopt_callee(ci, &before, &cops, Failure::Other);
                            continue;
                        }
                    }
                    None
                }
                _ => {
                    let written = self
                        .layout
                        .advance_callee(call, cop, &mut cstate, &mut cacc);

                    if skip_ops.is_some_and(|(a, b)| ci == a || ci == b) {
                        let next = cop.next.expect("callee fallthrough");
                        let joined = next != ci + 1 || callee_blocks[next].is_some();
                        if joined {
                            self.flow_callee(callee_blocks, &cstate, cacc, &cops, next);
                        }
                        continue;
                    }

                    match cop.step {
                        CalleeStep::GetArgument(dst, arg_index) => {
                            let kind = written.expect("argument write").1;
                            let (val, arg_range) = {
                                let callee = self.callee().expect("active callee");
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
                                if let Some(callee) = self.callee_mut()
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
                            self.commit_pending_dirty();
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
                                    if let Some(callee) = self.callee_mut() {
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
                        CalleeStep::Loop(step) => self.emit_step(ci, step, &before, &cops, written),
                    }
                }
            };

            let Some(condition) = condition else {
                let next = cop.next.expect("callee fallthrough");
                let joined = next != ci + 1 || callee_blocks[next].is_some();
                if joined {
                    if next > ci
                        && next < ops_end
                        && pred_count[next] == 1
                        && callee_blocks[next].is_some()
                        && !Self::converts_callee(call, &cstate, cacc, &cops, next)
                    {
                        saved_caches.insert(
                            next,
                            (
                                std::mem::take(&mut self.block_ranges),
                                std::mem::take(&mut self.block_clean_ranges),
                                std::mem::take(&mut self.checked_addr),
                                std::mem::take(&mut self.loaded_elems),
                                std::mem::take(&mut self.expr_cse),
                                self.pending_dirty.take(),
                            ),
                        );
                    }
                    self.flow_callee(callee_blocks, &cstate, cacc, &cops, next);
                }
                continue;
            };
            let branch = cop.branch.expect("callee branch target");
            let next = cop.next.expect("callee fallthrough target");
            let hoisted = self.hoisted_remaining;
            let cmp_info = self.ssa_compares.get(&condition.value).copied();
            let pending_at_branch = self.pending_dirty.take();
            let wm_full_mask = self
                .wide_mac_dirty
                .map(|wm| (1_i64 << (2 * i64::from(wm.shift))) - 1);
            let mut edges = ArrayVec::<_, 2>::new();
            let [if_true, if_false] = condition.successors(branch, next).map(|(target, truth)| {
                let mut edge_ranges = self.block_ranges.clone();
                let mut edge_clean_ranges = self.block_clean_ranges.clone();
                if let Some((lhs, rhs, cc)) = cmp_info {
                    let edge_cc = if truth { cc } else { cc.complement() };
                    Self::refine_compare_ranges(
                        &mut edge_ranges,
                        |v| self.range_of(v),
                        lhs,
                        rhs,
                        edge_cc,
                    );
                    Self::refine_compare_ranges(
                        &mut edge_clean_ranges,
                        |v| self.clean_range_of(v),
                        lhs,
                        rhs,
                        edge_cc,
                    );
                }
                let mut edge_pending = pending_at_branch;
                if let (Some(p), Some(full_mask)) = (edge_pending, wm_full_mask) {
                    let mut r = self.range_of(p.store_val);
                    if let Some(&er) = edge_ranges.get(&p.store_val) {
                        r = r.intersect(er);
                    }
                    if let Some(&cr) = edge_clean_ranges.get(&p.store_val) {
                        r = r.intersect(cr);
                    }
                    let guarded_hdr = r.min >= 0
                        && r.max <= 2 * full_mask + 1
                        && self
                            .callee_guarded_dirty_header(call, target, full_mask)
                            .is_some_and(|(hdr_arr, hdr_key)| {
                                let pending_key = self.builder.func.dfg.resolve_aliases(p.key_val);
                                hdr_arr == p.array
                                    && self.get(usize::from(hdr_key), Kind::Int)
                                        == Some(pending_key)
                            });
                    if (r.min >= 0 && r.max <= full_mask)
                        || self.callee_target_unconditionally_overwrites(
                            call, target, p.array, p.key_reg, false,
                        )
                        || guarded_hdr
                    {
                        edge_pending = None;
                    }
                }
                let leaving_hoisted =
                    hoisted.is_some_and(|h| !(h.header..=h.last).contains(&target));
                if !leaving_hoisted && !Self::converts_callee(call, &cstate, cacc, &cops, target) {
                    let single_pred_fwd = target > ci
                        && target < ops_end
                        && pred_count[target] == 1
                        && callee_blocks[target].is_some();
                    if single_pred_fwd {
                        saved_caches.insert(
                            target,
                            (
                                edge_ranges,
                                edge_clean_ranges,
                                self.checked_addr.clone(),
                                self.loaded_elems.clone(),
                                self.expr_cse.clone(),
                                edge_pending,
                            ),
                        );
                        return callee_blocks[target].expect("callee branch block");
                    }
                    if edge_pending.is_none() {
                        return callee_blocks[target].expect("callee branch block");
                    }
                }
                let edge = self.builder.create_block();
                edges.push((
                    edge,
                    target,
                    leaving_hoisted,
                    edge_pending,
                    edge_ranges,
                    edge_clean_ranges,
                ));
                edge
            });
            self.builder
                .ins()
                .brif(condition.value, if_true, &[], if_false, &[]);
            for (edge, target, leaving_hoisted, edge_pending, edge_ranges, edge_clean_ranges) in
                edges
            {
                self.builder.seal_block(edge);
                self.builder.switch_to_block(edge);
                self.block_ranges = edge_ranges;
                self.block_clean_ranges = edge_clean_ranges;
                self.pending_dirty = edge_pending;
                if leaving_hoisted && let Some(h) = hoisted {
                    let rem = self.builder.use_var(self.remaining);
                    let rem = self.builder.ins().isub(rem, h.trips);
                    self.builder.def_var(self.remaining, rem);
                }
                self.flow_callee(callee_blocks, &cstate, cacc, &cops, target);
            }
        }
        self.truncate_ops.clear();
        self.truncate_start = 0;
    }

    /// Run one outer bytecode and return its branch condition. Register writes
    /// come last, after every check.
    fn operation(
        &mut self,
        node: usize,
        op_idx: usize,
        op: &LoopOperation,
        state: &mut State,
        operands: &mut OperandState,
    ) -> Option<BranchCondition> {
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
                if let Some(call) = self.layout.inlined_calls.get(&node) {
                    self.emit_inlined_call(op_idx, call, state, Kind::Undefined, operands);
                } else if let Some(builtin) = self.layout.outer_builtins.get(&node) {
                    self.emit_math_builtin_call(op_idx, builtin, state, operands);
                } else {
                    unreachable!("analyzed outer call");
                }
                return None;
            }
            _ => {}
        }
        let before = *state;
        let written = self.layout.advance(op, state);
        self.emit_step(op_idx, op.step, &before, operands, written)
    }

    fn emit_math_builtin_call(
        &mut self,
        index: usize,
        builtin: &CalleeCall,
        state: &State,
        operands: &mut OperandState,
    ) {
        match builtin {
            CalleeCall::MathMax | CalleeCall::MathMin => {
                let is_max = matches!(builtin, CalleeCall::MathMax);
                let base = operands.len() - 4;
                let a = self
                    .get_operand_slot(base + 2, Kind::Int)
                    .expect("math arg0");
                let b = self
                    .get_operand_slot(base + 3, Kind::Int)
                    .expect("math arg1");
                let ra = self.range_of(a);
                let rb = self.range_of(b);
                let (res, range) = if is_max {
                    (
                        self.builder.ins().smax(a, b),
                        IntRange {
                            min: ra.min.max(rb.min),
                            max: ra.max.max(rb.max),
                        },
                    )
                } else {
                    (
                        self.builder.ins().smin(a, b),
                        IntRange {
                            min: ra.min.min(rb.min),
                            max: ra.max.min(rb.max),
                        },
                    )
                };
                self.ssa_ranges.insert(res, range);
                operands.truncate(base);
                operands.push(Kind::Int);
                self.set_operand_slot(base, Kind::Int, Some(res));
            }
            CalleeCall::MathFloor => {
                let base = operands.len() - 3;
                let arg_kind = operands[base + 2];
                let res = match arg_kind {
                    Kind::Int => self
                        .get_operand_slot(base + 2, Kind::Int)
                        .expect("math floor int arg"),
                    Kind::Double => {
                        let d = self
                            .get_operand_slot(base + 2, Kind::Double)
                            .expect("math floor double arg");
                        let fl = self.builder.ins().floor(d);
                        let bits = self.builder.ins().bitcast(types::I64, MemFlags::new(), fl);
                        let is_nz = self.builder.ins().icmp_imm(IntCC::Equal, bits, i64::MIN);
                        let lo = self.builder.ins().f64const(f64::from(i32::MIN));
                        let hi = self.builder.ins().f64const(f64::from(i32::MAX));
                        let ge_lo = self.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, fl, lo);
                        let le_hi = self.builder.ins().fcmp(FloatCC::LessThanOrEqual, fl, hi);
                        let in_range = self.builder.ins().band(ge_lo, le_hi);
                        let out_of_range = self.builder.ins().bxor_imm(in_range, 1);
                        let failed = self.builder.ins().bor(out_of_range, is_nz);
                        self.check(failed, index, state, operands, Failure::Other);
                        self.builder.ins().fcvt_to_sint_sat(types::I32, fl)
                    }
                    _ => unreachable!("MathFloor only accepts Int or Double"),
                };
                operands.truncate(base);
                operands.push(Kind::Int);
                self.set_operand_slot(base, Kind::Int, Some(res));
            }
            CalleeCall::StringCharCodeAt(str_input) => {
                let base = operands.len() - 3;
                let idx = self
                    .get_operand_slot(base + 2, Kind::Int)
                    .expect("charCodeAt int index");
                let (data, len, kind) = self.strings[str_input];
                let oob = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, idx, len);
                self.check(oob, index, state, operands, Failure::Other);
                let is_latin1 = self.builder.ins().icmp_imm(IntCC::Equal, kind, 1);
                let latin1_blk = self.builder.create_block();
                let utf16_blk = self.builder.create_block();
                let done_blk = self.builder.create_block();
                self.builder.set_cold_block(utf16_blk);
                self.builder.append_block_param(done_blk, types::I32);
                self.builder
                    .ins()
                    .brif(is_latin1, latin1_blk, &[], utf16_blk, &[]);
                self.builder.seal_block(latin1_blk);
                self.builder.seal_block(utf16_blk);

                self.builder.switch_to_block(latin1_blk);
                let idx64 = self.builder.ins().uextend(types::I64, idx);
                let addr1 = self.builder.ins().iadd(data, idx64);
                let ch1 = self
                    .builder
                    .ins()
                    .uload8(types::I32, MemFlags::trusted(), addr1, 0);
                self.builder.ins().jump(done_blk, &[ch1.into()]);

                self.builder.switch_to_block(utf16_blk);
                let idx64_2 = self.builder.ins().uextend(types::I64, idx);
                let off2 = self.builder.ins().ishl_imm(idx64_2, 1);
                let addr2 = self.builder.ins().iadd(data, off2);
                let ch2 = self
                    .builder
                    .ins()
                    .uload16(types::I32, MemFlags::trusted(), addr2, 0);
                self.builder.ins().jump(done_blk, &[ch2.into()]);

                self.builder.seal_block(done_blk);
                self.builder.switch_to_block(done_blk);
                let ch = self.builder.block_params(done_blk)[0];
                self.ssa_ranges.insert(
                    ch,
                    IntRange {
                        min: 0,
                        max: 0xffff,
                    },
                );
                operands.truncate(base);
                operands.push(Kind::Int);
                self.set_operand_slot(base, Kind::Int, Some(ch));
            }
            CalleeCall::Inlined(_) | CalleeCall::Deopt => unreachable!("non-builtin call"),
        }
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

    /// Check the sampled representation before using a numeric input or
    /// borrowing a slot whose contents will be overwritten without a drop.
    fn decode_number(&mut self, kind: Kind, bits: Value, miss: Block) -> Value {
        let invalid_if = match kind {
            Kind::Int => IntCC::NotEqual,
            Kind::Double => IntCC::UnsignedGreaterThan,
            _ => unreachable!("non-numeric slot"),
        };
        let tag = self
            .builder
            .ins()
            .band_imm(bits, JsValue::JIT_KIND_MASK as i64);
        let invalid = self
            .builder
            .ins()
            .icmp_imm(invalid_if, tag, JsValue::JIT_INT32_TAG as i64);
        self.guard_fast(invalid, miss);
        let low = self.builder.ins().ireduce(types::I32, bits);
        if kind == Kind::Int {
            return low;
        }
        let is_int = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, tag, JsValue::JIT_INT32_TAG as i64);
        let converted = self.builder.ins().fcvt_from_sint(types::F64, low);
        let float = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), bits);
        self.builder.ins().select(is_int, converted, float)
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
            realm_ptr,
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
        let realm_val = self.builder.ins().iconst(types::I64, realm_ptr as i64);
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
                realm_val,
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

    fn emit_verified_holder_data(
        &mut self,
        miss: Block,
        object: usize,
        field: &super::NativeNamedSlot,
        verified_holders: &mut FxHashMap<(usize, (i64, usize), u64), Value>,
        dominating: bool,
    ) -> Value {
        let shape_id = field.shape.jit_identity();
        let key = (object, shape_id, field.version);
        if let Some(&data) = verified_holders.get(&key) {
            return data;
        }
        let holder = self.builder.ins().iconst(types::I64, object as i64);
        let (_tag, identity) = shape_id;
        let shape_offset = JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape);
        let raw_shape = self.builder.ins().load(
            types::I64,
            MemFlags::trusted(),
            holder,
            (shape_offset + Shape::JIT_SHARED_POINTER_OFFSET) as i32,
        );
        let actual_shape = self
            .builder
            .ins()
            .band_imm(raw_shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64));
        let wrong_shape =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, actual_shape, identity as i64);
        self.guard_fast(wrong_shape, miss);
        if let Some(version_ptr) = field.shape.jit_layout_version_ptr() {
            let version_addr = self.builder.ins().iconst(types::I64, version_ptr as i64);
            let actual_version =
                self.builder
                    .ins()
                    .load(types::I64, MemFlags::trusted(), version_addr, 0);
            let wrong_version =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, actual_version, field.version as i64);
            self.guard_fast(wrong_version, miss);
        }
        let storage = JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage);
        let data = self.builder.ins().load(
            types::I64,
            MemFlags::trusted(),
            holder,
            (storage + ObjectStorage::DATA_OFFSET) as i32,
        );
        if dominating {
            verified_holders.insert(key, data);
        }
        data
    }

    fn emit_fixed_slot_cached(
        &mut self,
        miss: Block,
        object: usize,
        field: &super::NativeNamedSlot,
        verified_holders: &mut FxHashMap<(usize, (i64, usize), u64), Value>,
        seen_fixed_slots: &mut FixedSlotCache,
        dominating: bool,
    ) -> (Value, Value) {
        let shape_id = field.shape.jit_identity();
        let slot_key = (object, shape_id, field.version, field.index);
        if let Some(&cached) = seen_fixed_slots.get(&slot_key) {
            return cached;
        }
        let data =
            self.emit_verified_holder_data(miss, object, field, verified_holders, dominating);
        let slot = self
            .builder
            .ins()
            .iadd_imm(data, i64::from(field.index) * size_of::<JsValue>() as i64);
        let bits = self
            .builder
            .ins()
            .load(types::I64, MemFlags::trusted(), slot, 0);
        if dominating {
            seen_fixed_slots.insert(slot_key, (bits, slot));
        }
        (bits, slot)
    }

    fn emit_chain_guard_cached(
        &mut self,
        miss: Block,
        entry: &super::NativeInheritedSlot,
        verified_chains: &mut FxHashSet<usize>,
        dominating: bool,
    ) {
        if let Some(cell) = &entry.chain_cell {
            let ptr = cell.valid_ptr() as usize;
            if verified_chains.contains(&ptr) {
                return;
            }
            let valid_ptr = self.builder.ins().iconst(types::I64, ptr as i64);
            let valid = self
                .builder
                .ins()
                .load(types::I8, MemFlags::trusted(), valid_ptr, 0);
            let passed = self.builder.create_block();
            self.builder.ins().brif(valid, passed, &[], miss, &[]);
            self.builder.seal_block(passed);
            self.builder.switch_to_block(passed);
            if dominating {
                verified_chains.insert(ptr);
            }
        }
    }

    /// Validate a guarded callee input before any dependent input reads its
    /// captured environments or code-specific bindings.
    fn emit_fast_callee_guard(
        &mut self,
        index: usize,
        bits: Value,
        expected_realm: usize,
        miss: Block,
        checked_callees: &mut FxHashMap<Value, CheckedCallee>,
    ) {
        match self.layout.callee_guard(index) {
            CalleeGuard::None => {}
            CalleeGuard::Exact => {
                let callee = self.layout.input_value(index);
                let expected = callee.jit_bits();
                if checked_callees.insert(bits, CheckedCallee::Exact(expected))
                    != Some(CheckedCallee::Exact(expected))
                {
                    let mismatch =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::NotEqual, bits, expected as i64);
                    self.guard_fast(mismatch, miss);
                    if let Mode::Fast { ref mut deps, .. } = self.mode {
                        deps.callees
                            .push(callee.as_object().expect("guarded callee"));
                    }
                }
            }
            CalleeGuard::Ordinary {
                code_index,
                require_empty_env,
            } => {
                debug_assert!(matches!(self.layout.inputs[index].kind, Kind::Object(_)));
                let code_index = usize::from(code_index - 1);
                let (checked_code, checked_empty) = match checked_callees.get(&bits) {
                    Some(&CheckedCallee::Ordinary {
                        code_index: existing,
                        empty_env,
                    }) if existing == code_index => (true, empty_env),
                    _ => (false, false),
                };
                if checked_code && (!require_empty_env || checked_empty) {
                    return;
                }
                let object = self
                    .builder
                    .ins()
                    .band_imm(bits, JsValue::JIT_POINTER_MASK as i64);
                if !checked_code {
                    let code = &self.layout.callee_codes[code_index];
                    let vtable_tag =
                        OrdinaryFunction::jit_vtable_tag(code.has_prototype_property());
                    let expected_code = Gc::as_raw(code).as_ptr() as usize;
                    let expected_lazy_code = code
                        .lazy_source
                        .get()
                        .and_then(WeakGc::upgrade)
                        .map_or(0, |lazy| Gc::as_raw(&lazy).as_ptr() as usize);
                    // Packed little-endian `(vtable_tag: u32, borrow: u32)`:
                    // equality checks both the ordinary function vtable and `borrow == 0`.
                    let tag_borrow = self.builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        object,
                        JsObject::JIT_TAG_BORROW_OFFSET as i32,
                    );
                    let wrong_vtable = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        tag_borrow,
                        i64::from(vtable_tag),
                    );
                    self.guard_fast(wrong_vtable, miss);
                    let realm = self.builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        object,
                        JsObject::JIT_ORDINARY_REALM_OFFSET as i32,
                    );
                    let wrong_realm =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::NotEqual, realm, expected_realm as i64);
                    self.guard_fast(wrong_realm, miss);
                    let actual_code = self.builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        object,
                        JsObject::JIT_ORDINARY_CODE_OFFSET as i32,
                    );
                    let mut wrong_code = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        actual_code,
                        expected_code as i64,
                    );
                    if expected_lazy_code != 0 {
                        let wrong_lazy = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            actual_code,
                            expected_lazy_code as i64,
                        );
                        wrong_code = self.builder.ins().band(wrong_code, wrong_lazy);
                    }
                    self.guard_fast(wrong_code, miss);
                }
                if require_empty_env && !checked_empty {
                    let env_depth = self.builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        object,
                        JsObject::JIT_ORDINARY_ENV_DEPTH_OFFSET as i32,
                    );
                    let has_env = self.builder.ins().icmp_imm(IntCC::NotEqual, env_depth, 0);
                    self.guard_fast(has_env, miss);
                }
                checked_callees.insert(
                    bits,
                    CheckedCallee::Ordinary {
                        code_index,
                        empty_env: checked_empty || require_empty_env,
                    },
                );
            }
        }
    }

    fn prologue_fast(&mut self, limit_init: Value, miss: Block) {
        #[derive(Clone, Copy)]
        enum RoSlotOrigin {
            Own {
                obj_input: u8,
                shape: usize,
                index: u32,
            },
            FixedHolder((i64, usize)),
            Unknown,
        }

        let Mode::Fast {
            opt_activation,
            registers,
            receiver_bits,
            receiver_owner,
            callee_owner,
            exit_ctx_slot,
            outer_iters,
            function,
            realm_ptr,
            ref sigs,
            ..
        } = self.mode
        else {
            unreachable!("fast prologue in standard mode");
        };
        let sig_array_len = sigs.array_len;
        let sig_binding = sigs.binding;
        let sig_poison_flag = sigs.poison_flag;
        let sig_read_string = sigs.read_string;
        let sig_read_typed_view = sigs.read_typed_view;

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
            matches!(
                input.source,
                Source::Named { .. }
                    | Source::Global { .. }
                    | Source::StringProto { .. }
                    | Source::Binding(_)
            ) && matches!(input.kind, Kind::Object(_) | Kind::String(_))
        });
        if has_unrooted_object {
            if let Some(limit) = fast_entry_roots_limit(self.layout.inputs.len()) {
                let roots_len = self.builder.ins().load(
                    types::I64,
                    MemFlags::trusted(),
                    opt_activation,
                    (offset_of!(OptActivation, roots) + offset_of!(RootSlots, len)) as i32,
                );
                let full = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThan,
                    roots_len,
                    limit as i64,
                );
                self.guard_fast(full, miss);
            } else {
                let one = self.builder.ins().iconst(types::I8, 1);
                self.guard_fast(one, miss);
            }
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
                let realm_val = self.builder.ins().iconst(types::I64, realm_ptr as i64);
                let helper = self.builder.ins().iconst(
                    types::I64,
                    fast_binding_env_poison_flag as *const () as usize as i64,
                );
                let call = self.builder.ins().call_indirect(
                    sig_poison_flag,
                    helper,
                    &[realm_val, callee_owner],
                );
                let slow_flag = self.builder.inst_results(call)[0];
                self.builder.ins().jump(done, &[slow_flag.into()]);
                self.builder.seal_block(done);
                self.builder.switch_to_block(done);
                self.builder.block_params(done)[0]
            } else {
                let realm_val = self.builder.ins().iconst(types::I64, realm_ptr as i64);
                let helper = self.builder.ins().iconst(
                    types::I64,
                    fast_binding_env_poison_flag as *const () as usize as i64,
                );
                let call = self.builder.ins().call_indirect(
                    sig_poison_flag,
                    helper,
                    &[realm_val, callee_owner],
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
                if let Some(lazy) = code.lazy_source.get().and_then(WeakGc::upgrade) {
                    deps.callee_codes.push(lazy);
                }
            }
        }

        let mut multi_access_objs: FxHashMap<u8, usize> = FxHashMap::default();
        for input in &self.layout.inputs {
            if let Source::Named {
                object,
                length: false,
                ..
            } = input.source
            {
                *multi_access_objs.entry(object).or_default() += 1;
            }
        }
        for mp in &self.layout.mutable_props {
            *multi_access_objs.entry(mp.object).or_default() += 1;
        }

        let mut state: State = [None; MAX_REGISTERS];
        let mut pairs: Vec<(Value, Value, bool)> = Vec::with_capacity(self.layout.inputs.len());
        let mut pair_origins: Vec<RoSlotOrigin> = Vec::with_capacity(self.layout.inputs.len());
        let mut prepared_receivers: FxHashMap<u8, (Value, ReadReceiver)> = FxHashMap::default();
        let mut known_shapes: FxHashMap<u8, usize> = FxHashMap::default();
        let mut verified_chains: FxHashSet<usize> = FxHashSet::default();
        let mut verified_holders: FxHashMap<(usize, (i64, usize), u64), Value> =
            FxHashMap::default();
        let mut seen_fixed_slots: FixedSlotCache = FxHashMap::default();
        let mut seen_globals = FxHashMap::default();
        let mut seen_global_values = FxHashMap::default();
        let expected_realm = function.realm.jit_identity();
        let mut checked_callees = FxHashMap::default();
        for (index, input) in self.layout.inputs.iter().enumerate() {
            let mut global_key = None;
            let mut slot_origin = RoSlotOrigin::Unknown;
            let (bits, owner_or_slot, needs_root) = match input.source {
                Source::Register(register) => {
                    let base = (usize::from(register) * size_of::<NativeValue>()) as i32;
                    let bits = self.builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        registers,
                        base + offset_of!(NativeValue, bits) as i32,
                    );
                    let owner = if matches!(input.kind, Kind::Object(_) | Kind::String(_)) {
                        self.builder.ins().iadd_imm(registers, i64::from(base))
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
                        &[opt_activation, obj_owner, len_ptr],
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
                    let unique_field = if inherited.is_empty() && own.is_empty() {
                        ic_ref.entries.borrow().iter().find_map(|entry| {
                            if entry
                                .slot
                                .attributes
                                .contains(super::SlotAttributes::PROTOTYPE)
                                || entry.slot.attributes.is_accessor_descriptor()
                            {
                                return None;
                            }
                            let shape = entry.shape.upgrade()?;
                            shape.jit_layout_version_ptr()?;
                            Some(super::NativeNamedSlot::new(&shape, entry.slot.index))
                        })
                    } else {
                        None
                    };
                    if let Some(field) = unique_field {
                        let object = self
                            .builder
                            .ins()
                            .band_imm(obj_bits, JsValue::JIT_POINTER_MASK as i64);
                        let tag_borrow = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            object,
                            JsObject::JIT_TAG_BORROW_OFFSET as i32,
                        );
                        let forbidden = self
                            .builder
                            .ins()
                            .band_imm(tag_borrow, VTABLE_MASK_BORROW_OR_NOT_READS_NAMED);
                        self.guard_fast(forbidden, miss);
                        let (tag, identity) = field.shape.jit_identity();
                        let shape_offset =
                            JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape);
                        let raw_shape = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            object,
                            (shape_offset + Shape::JIT_SHARED_POINTER_OFFSET) as i32,
                        );
                        let actual_shape = self
                            .builder
                            .ins()
                            .band_imm(raw_shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64));
                        let wrong_shape = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            actual_shape,
                            identity as i64,
                        );
                        self.guard_fast(wrong_shape, miss);
                        let version_ptr = field
                            .shape
                            .jit_layout_version_ptr()
                            .expect("unique shape has layout version");
                        let version_addr =
                            self.builder.ins().iconst(types::I64, version_ptr as i64);
                        let actual_version = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            version_addr,
                            0,
                        );
                        let wrong_version = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            actual_version,
                            field.version as i64,
                        );
                        self.guard_fast(wrong_version, miss);
                        let storage =
                            JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage);
                        let length = self.builder.ins().load(
                            types::I32,
                            MemFlags::trusted(),
                            object,
                            (storage + ObjectStorage::LENGTH_OFFSET) as i32,
                        );
                        let oob = self.builder.ins().icmp_imm(
                            IntCC::UnsignedLessThanOrEqual,
                            length,
                            i64::from(field.index),
                        );
                        self.guard_fast(oob, miss);
                        let data = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            object,
                            (storage + ObjectStorage::DATA_OFFSET) as i32,
                        );
                        let slot = self
                            .builder
                            .ins()
                            .iadd_imm(data, i64::from(field.index) * size_of::<JsValue>() as i64);
                        let bits =
                            self.builder
                                .ins()
                                .load(types::I64, MemFlags::trusted(), slot, 0);
                        slot_origin = RoSlotOrigin::FixedHolder((tag, identity));
                        if let Mode::Fast { ref mut deps, .. } = self.mode {
                            deps.global_slots.push(field);
                        }
                        (bits, slot, true)
                    } else {
                        let (_, prepared) =
                            *prepared_receivers.entry(obj_input).or_insert_with(|| {
                                let object = self
                                    .builder
                                    .ins()
                                    .band_imm(obj_bits, JsValue::JIT_POINTER_MASK as i64);
                                let tag_borrow = self.builder.ins().load(
                                    types::I64,
                                    MemFlags::trusted(),
                                    object,
                                    JsObject::JIT_TAG_BORROW_OFFSET as i32,
                                );
                                let forbidden = self
                                    .builder
                                    .ins()
                                    .band_imm(tag_borrow, VTABLE_MASK_BORROW_OR_NOT_READS_NAMED);
                                self.guard_fast(forbidden, miss);
                                let shape_offset = JsObject::JIT_PROPERTIES_OFFSET
                                    + offset_of!(PropertyMap, shape);
                                let raw_shape = self.builder.ins().load(
                                    types::I64,
                                    MemFlags::trusted(),
                                    object,
                                    (shape_offset + Shape::JIT_SHARED_POINTER_OFFSET) as i32,
                                );
                                let shape = self
                                    .builder
                                    .ins()
                                    .band_imm(raw_shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64));
                                let shape_tag =
                                    self.builder.ins().band_imm(shape, Shape::JIT_TAG_MASK);
                                let not_shared = self.builder.ins().icmp_imm(
                                    IntCC::NotEqual,
                                    shape_tag,
                                    Shape::JIT_SHARED_TAG,
                                );
                                self.guard_fast(not_shared, miss);
                                let storage = JsObject::JIT_PROPERTIES_OFFSET
                                    + offset_of!(PropertyMap, storage);
                                let data = self.builder.ins().load(
                                    types::I64,
                                    MemFlags::trusted(),
                                    object,
                                    (storage + ObjectStorage::DATA_OFFSET) as i32,
                                );
                                (object, ReadReceiver::known(shape, data, tag_borrow))
                            });

                        // Determine whether this object's shape is already known or
                        // can be guarded straight-line without a merge/fallback CFG.
                        let straight_shape = if let Some(&s) = known_shapes.get(&obj_input) {
                            Some((s, false))
                        } else if own.is_empty() && inherited.len() == 1 {
                            Some((inherited[0].receiver_shape(), true))
                        } else if inherited.is_empty()
                            && own.len() == 1
                            && multi_access_objs.get(&obj_input).copied().unwrap_or(0) >= 2
                        {
                            Some((own[0].shape(), true))
                        } else {
                            None
                        };

                        if let Some((target_shape, needs_guard)) = straight_shape {
                            if needs_guard {
                                let wrong_shape = self.builder.ins().icmp_imm(
                                    IntCC::NotEqual,
                                    prepared.shape,
                                    target_shape as i64,
                                );
                                self.guard_fast(wrong_shape, miss);
                                known_shapes.insert(obj_input, target_shape);
                            }
                            if let Some(pos) = inherited
                                .iter()
                                .position(|e| e.receiver_shape() == target_shape)
                            {
                                let entry = inherited
                                    .into_iter()
                                    .nth(pos)
                                    .expect("verified inherited snapshot index");
                                self.emit_chain_guard_cached(
                                    miss,
                                    &entry,
                                    &mut verified_chains,
                                    true,
                                );
                                let holder_shape = entry.field.shape.jit_identity();
                                let (bits, slot) = self.emit_fixed_slot_cached(
                                    miss,
                                    entry.prototype,
                                    &entry.field,
                                    &mut verified_holders,
                                    &mut seen_fixed_slots,
                                    true,
                                );
                                global_key = Some((
                                    entry.prototype,
                                    holder_shape,
                                    entry.field.version,
                                    entry.field.index,
                                ));
                                slot_origin = RoSlotOrigin::FixedHolder(holder_shape);
                                if let Mode::Fast { ref mut deps, .. } = self.mode {
                                    deps.inherited_slots.push(entry);
                                }
                                (bits, slot, true)
                            } else if let Some(pos) =
                                own.iter().position(|e| e.shape() == target_shape)
                            {
                                let entry = own
                                    .into_iter()
                                    .nth(pos)
                                    .expect("verified own snapshot index");
                                let slot = self.builder.ins().iadd_imm(
                                    prepared.data,
                                    i64::from(entry.index) * size_of::<JsValue>() as i64,
                                );
                                let bits = self.builder.ins().load(
                                    types::I64,
                                    MemFlags::trusted(),
                                    slot,
                                    0,
                                );
                                slot_origin = RoSlotOrigin::Own {
                                    obj_input,
                                    shape: target_shape,
                                    index: entry.index,
                                };
                                if let Mode::Fast { ref mut deps, .. } = self.mode {
                                    deps.own_snapshots.push(entry);
                                }
                                (bits, slot, true)
                            } else {
                                let cache = ic_ref.native_own_slot();
                                let slot = prepared.slot(self.builder, miss, &cache);
                                if let Mode::Fast { ref mut deps, .. } = self.mode {
                                    deps.caches.push(cache);
                                }
                                let bits = self.builder.ins().load(
                                    types::I64,
                                    MemFlags::trusted(),
                                    slot,
                                    0,
                                );
                                (bits, slot, true)
                            }
                        } else if own.is_empty() && !inherited.is_empty() {
                            // Purely inherited polymorphic site: `native_own_slot` never
                            // resolves prototype properties, so branch directly to `miss`
                            // after the last snapshot.
                            let slots = self.builder.create_block();
                            self.builder.append_block_param(slots, types::I64);
                            let last_idx = inherited.len() - 1;
                            for (i, entry) in inherited.iter().enumerate() {
                                let hit = self.builder.create_block();
                                let other = if i == last_idx {
                                    miss
                                } else {
                                    let blk = self.builder.create_block();
                                    self.builder.set_cold_block(blk);
                                    blk
                                };
                                let matches = self.builder.ins().icmp_imm(
                                    IntCC::Equal,
                                    prepared.shape,
                                    entry.receiver_shape() as i64,
                                );
                                self.builder.ins().brif(matches, hit, &[], other, &[]);
                                self.builder.switch_to_block(hit);
                                self.emit_chain_guard_cached(
                                    miss,
                                    entry,
                                    &mut verified_chains,
                                    false,
                                );
                                let data = self.emit_verified_holder_data(
                                    miss,
                                    entry.prototype,
                                    &entry.field,
                                    &mut verified_holders,
                                    false,
                                );
                                let slot = self.builder.ins().iadd_imm(
                                    data,
                                    i64::from(entry.field.index) * size_of::<JsValue>() as i64,
                                );
                                self.builder.ins().jump(slots, &[slot.into()]);
                                if i != last_idx {
                                    self.builder.switch_to_block(other);
                                }
                            }
                            if let Mode::Fast { ref mut deps, .. } = self.mode {
                                deps.inherited_slots.extend(inherited);
                            }
                            self.builder.switch_to_block(slots);
                            let slot = self.builder.block_params(slots)[0];
                            let bits =
                                self.builder
                                    .ins()
                                    .load(types::I64, MemFlags::trusted(), slot, 0);
                            (bits, slot, true)
                        } else {
                            let cache = ic_ref.native_own_slot();
                            let slots = self.builder.create_block();
                            self.builder.append_block_param(slots, types::I64);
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
                                let holder_key = (
                                    entry.prototype,
                                    entry.field.shape.jit_identity(),
                                    entry.field.version,
                                );
                                let slot = if verified_holders.contains_key(&holder_key) {
                                    self.emit_chain_guard_cached(
                                        miss,
                                        entry,
                                        &mut verified_chains,
                                        false,
                                    );
                                    let data = self.emit_verified_holder_data(
                                        miss,
                                        entry.prototype,
                                        &entry.field,
                                        &mut verified_holders,
                                        false,
                                    );
                                    self.builder.ins().iadd_imm(
                                        data,
                                        i64::from(entry.field.index) * size_of::<JsValue>() as i64,
                                    )
                                } else {
                                    inherited_slot(self.builder, miss, entry)
                                };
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
                            let bits =
                                self.builder
                                    .ins()
                                    .load(types::I64, MemFlags::trusted(), slot, 0);
                            (bits, slot, true)
                        }
                    }
                }
                Source::Global { code, binding, ic } => {
                    let block = if code == 0 {
                        function.code()
                    } else {
                        &self.layout.callee_codes[usize::from(code - 1)]
                    };
                    let block_ptr = ptr::from_ref(block) as usize;
                    if let Some(access) = function.global_slot_in(block, ic as usize) {
                        let holder_shape = access.field.shape.jit_identity();
                        let key = (
                            access.object,
                            holder_shape,
                            access.field.version,
                            access.field.index,
                        );
                        global_key = Some(key);
                        if let Some(&cached) = seen_globals.get(&key) {
                            slot_origin = RoSlotOrigin::FixedHolder(holder_shape);
                            cached
                        } else if !self.layout.mutable_props.is_empty() {
                            let (bits, slot) = self.emit_fixed_slot_cached(
                                miss,
                                access.object,
                                &access.field,
                                &mut verified_holders,
                                &mut seen_fixed_slots,
                                true,
                            );
                            if let Mode::Fast { ref mut deps, .. } = self.mode {
                                deps.global_slots.push(access.field);
                            }
                            slot_origin = RoSlotOrigin::FixedHolder(holder_shape);
                            let res = (bits, slot, true);
                            seen_globals.insert(key, res);
                            res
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
                    } else if !self.layout.mutable_props.is_empty() {
                        let fail = self.builder.ins().iconst(types::I8, 1);
                        self.guard_fast(fail, miss);
                        (zero, zero, false)
                    } else {
                        let (bits, owner) =
                            self.emit_global_fallback(block_ptr, binding, ic, code > 0, miss);
                        (bits, owner, false)
                    }
                }
                Source::Binding(binding) | Source::CalleeBinding { binding, .. } => {
                    if let Source::Binding(binding_idx) = input.source
                        && !matches!(input.kind, Kind::Int | Kind::Double)
                        && let Some(locator) = function.code().bindings.get(binding_idx as usize)
                        && matches!(
                            locator.scope(),
                            boa_ast::scope::BindingLocatorScope::GlobalDeclarative
                        )
                        && crate::environments::env_layout_gen() == function.realm.clean_env_gen()
                        && let Some(slot_ptr) = function
                            .realm
                            .environment()
                            .jit_slot(locator.binding_index())
                    {
                        let env_gen_ptr = self.builder.ins().iconst(
                            types::I64,
                            crate::environments::env_layout_gen_ptr() as usize as i64,
                        );
                        let cur_env_gen = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            env_gen_ptr,
                            0,
                        );
                        let env_changed = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            cur_env_gen,
                            function.realm.clean_env_gen() as i64,
                        );
                        self.guard_fast(env_changed, miss);

                        let expected_resize = crate::realm::Realm::global_env_resize_gen();
                        let resize_gen_ptr = self.builder.ins().iconst(
                            types::I64,
                            crate::realm::Realm::global_env_resize_gen_ptr() as usize as i64,
                        );
                        let cur_resize_gen = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            resize_gen_ptr,
                            0,
                        );
                        let resized = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            cur_resize_gen,
                            expected_resize as i64,
                        );
                        self.guard_fast(resized, miss);

                        let slot = self
                            .builder
                            .ins()
                            .iconst(types::I64, slot_ptr as usize as i64);
                        let bits =
                            self.builder
                                .ins()
                                .load(types::I64, MemFlags::trusted(), slot, 0);
                        (bits, slot, true)
                    } else {
                        let (block, owner) = match input.source {
                            Source::CalleeBinding { code, callee, .. } => {
                                let block = &*self.layout.callee_codes[usize::from(code - 1)];
                                (block, pairs[usize::from(callee)].1)
                            }
                            _ => (function.code(), callee_owner),
                        };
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
                        let realm_val = self.builder.ins().iconst(types::I64, realm_ptr as i64);
                        let code_val = self
                            .builder
                            .ins()
                            .iconst(types::I64, ptr::from_ref(block) as usize as i64);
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
                                realm_val,
                                code_val,
                                owner,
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
                }
                Source::StringProto { code, ic } => {
                    let block = if code == 0 {
                        function.code()
                    } else {
                        &self.layout.callee_codes[usize::from(code - 1)]
                    };
                    if let Some(access) = function.string_prototype_slot_in(block, ic as usize) {
                        let holder_shape = access.field.shape.jit_identity();
                        let (bits, slot) = self.emit_fixed_slot_cached(
                            miss,
                            access.object,
                            &access.field,
                            &mut verified_holders,
                            &mut seen_fixed_slots,
                            true,
                        );
                        global_key = Some((
                            access.object,
                            holder_shape,
                            access.field.version,
                            access.field.index,
                        ));
                        slot_origin = RoSlotOrigin::FixedHolder(holder_shape);
                        if let Mode::Fast { ref mut deps, .. } = self.mode {
                            deps.global_slots.push(access.field);
                        }
                        (bits, slot, true)
                    } else {
                        let fail = self.builder.ins().iconst(types::I8, 1);
                        self.guard_fast(fail, miss);
                        (zero, zero, false)
                    }
                }
            };
            pair_origins.push(slot_origin);

            let norm_kind = match input.kind {
                Kind::Int => 0_u8,
                Kind::Double => 1_u8,
                Kind::Bool => 2_u8,
                Kind::Undefined => 3_u8,
                Kind::Object(_) => 4_u8,
                Kind::Null => 5_u8,
                Kind::String(_) => 6_u8,
            };
            let is_global_src = matches!(input.source, Source::Global { .. });
            let value = if !matches!(input.kind, Kind::String(_))
                && let Some((obj, shape, ver, idx)) = global_key
                && let Some(&cached_val) =
                    seen_global_values.get(&(obj, shape, ver, idx, norm_kind, is_global_src))
            {
                cached_val
            } else {
                let decoded = match input.kind {
                    Kind::Int => {
                        let input_idx = self.inputs.len();
                        let specialized = if matches!(input.source, Source::Global { .. })
                            && let Some(sample) = self.layout.sample_int(input_idx)
                            && sample >= 255
                            && {
                                let u = sample as u32;
                                u.is_power_of_two()
                                    || u.checked_add(1).is_some_and(u32::is_power_of_two)
                            } {
                            let expected_bits = JsValue::from(sample).jit_bits() as i64;
                            let mismatch =
                                self.builder
                                    .ins()
                                    .icmp_imm(IntCC::NotEqual, bits, expected_bits);
                            self.guard_fast(mismatch, miss);
                            let cst = self.builder.ins().iconst(types::I32, i64::from(sample));
                            self.ssa_ranges.insert(cst, IntRange::exact(sample));
                            Some(cst)
                        } else {
                            None
                        };
                        specialized.or_else(|| Some(self.decode_number(input.kind, bits, miss)))
                    }
                    Kind::Double => Some(self.decode_number(input.kind, bits, miss)),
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
                    Kind::Null => {
                        let invalid = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            bits,
                            JsValue::null().jit_bits() as i64,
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
                    Kind::String(_) => {
                        let tag = self
                            .builder
                            .ins()
                            .band_imm(bits, JsValue::JIT_KIND_MASK as i64);
                        let not_str = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            tag,
                            JsValue::JIT_STRING_TAG as i64,
                        );
                        let invalid = if needs_root {
                            not_str
                        } else {
                            let null_owner =
                                self.builder.ins().icmp_imm(IntCC::Equal, owner_or_slot, 0);
                            self.builder.ins().bor(not_str, null_owner)
                        };
                        self.guard_fast(invalid, miss);
                        let data_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                            StackSlotKind::ExplicitSlot,
                            size_of::<usize>() as u32,
                            3,
                        ));
                        let len_slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                            StackSlotKind::ExplicitSlot,
                            size_of::<u32>() as u32,
                            2,
                        ));
                        let data_ptr = self.builder.ins().stack_addr(types::I64, data_slot, 0);
                        let len_ptr = self.builder.ins().stack_addr(types::I64, len_slot, 0);
                        let helper = self
                            .builder
                            .ins()
                            .iconst(types::I64, read_fast_string as *const () as usize as i64);
                        let call = self.builder.ins().call_indirect(
                            sig_read_string,
                            helper,
                            &[owner_or_slot, data_ptr, len_ptr],
                        );
                        let str_kind = self.builder.inst_results(call)[0];
                        let failed = self.builder.ins().icmp_imm(IntCC::Equal, str_kind, 0);
                        self.guard_fast(failed, miss);
                        let data = self.builder.ins().stack_load(types::I64, data_slot, 0);
                        let len = self.builder.ins().stack_load(types::I32, len_slot, 0);
                        self.ssa_ranges.insert(
                            len,
                            IntRange {
                                min: 0,
                                max: i64::from(i32::MAX),
                            },
                        );
                        self.strings
                            .insert(self.inputs.len() as u8, (data, len, str_kind));
                        None
                    }
                };
                if !matches!(input.kind, Kind::String(_))
                    && let Some((obj, shape, ver, idx)) = global_key
                {
                    seen_global_values
                        .insert((obj, shape, ver, idx, norm_kind, is_global_src), decoded);
                }
                decoded
            };

            // Validate guarded callees before any dependent input can use
            // this closure's code-specific binding locators.
            self.emit_fast_callee_guard(index, bits, expected_realm, miss, &mut checked_callees);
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

        // Guard scalarized mutable own-data properties and verify their storage
        // slots do not alias any hoisted read-only slot or each other.
        if self.layout.mutable_slot_count() != 0 {
            let slots = self.builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                (self.layout.mutable_slot_count() * size_of::<usize>()) as u32,
                3,
            ));
            let mut ro_slots: Vec<(Value, RoSlotOrigin)> = Vec::new();
            for ((input, &(_, owner_or_slot, needs_root)), &origin) in
                self.layout.inputs.iter().zip(&pairs).zip(&pair_origins)
            {
                if needs_root
                    && matches!(
                        input.source,
                        Source::Named { length: false, .. }
                            | Source::Global { .. }
                            | Source::StringProto { .. }
                    )
                {
                    ro_slots.push((owner_or_slot, origin));
                }
            }
            let mut mut_slots: ArrayVec<_, MAX_MUTABLE_SLOTS> = ArrayVec::new();
            let mut write_receivers: FxHashMap<u8, WriteReceiver> = FxHashMap::default();
            for mp in &self.layout.mutable_props {
                let obj_bits = pairs[usize::from(mp.object)].0;
                let wr = *write_receivers.entry(mp.object).or_insert_with(|| {
                    if let Some(&(_, prepared)) = prepared_receivers.get(&mp.object) {
                        let not_ordinary = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            prepared.vtable,
                            i64::from(VTABLE_TAG_ORDINARY),
                        );
                        self.guard_fast(not_ordinary, miss);
                        WriteReceiver::known(prepared.shape, prepared.data)
                    } else {
                        WriteReceiver::emit(self.builder, miss, obj_bits, false, true)
                    }
                });
                let prop_code = if mp.code == 0 {
                    function.code()
                } else {
                    &self.layout.callee_codes[usize::from(mp.code - 1)]
                };
                let ic_ref = &prop_code.ic[mp.ic as usize];
                let own: Vec<_> = ic_ref
                    .native_own_snapshots()
                    .into_iter()
                    .filter(|entry| entry.writable)
                    .collect();
                if mp.kind == Kind::Double {
                    for entry in &own {
                        entry.shared_shape().observe_slot_non_int32(entry.index);
                    }
                } else {
                    for entry in &own {
                        entry.shared_shape().observe_slot_int32(entry.index);
                    }
                }
                let straight_mp = if let Some(&s) = known_shapes.get(&mp.object) {
                    own.iter()
                        .position(|e| e.shape() == s)
                        .map(|p| (s, p, false))
                } else if own.len() == 1
                    && multi_access_objs.get(&mp.object).copied().unwrap_or(0) >= 2
                {
                    Some((own[0].shape(), 0, true))
                } else {
                    None
                };
                let (slot_ptr, mp_origin) =
                    if let Some((target_shape, pos, needs_guard)) = straight_mp {
                        if needs_guard {
                            let wrong_shape = self.builder.ins().icmp_imm(
                                IntCC::NotEqual,
                                wr.shape,
                                target_shape as i64,
                            );
                            self.guard_fast(wrong_shape, miss);
                            known_shapes.insert(mp.object, target_shape);
                        }
                        let entry = own
                            .into_iter()
                            .nth(pos)
                            .expect("verified own snapshot index");
                        let slot = self.builder.ins().iadd_imm(
                            wr.data,
                            i64::from(entry.index) * size_of::<JsValue>() as i64,
                        );
                        let entry_index = entry.index;
                        if let Mode::Fast { ref mut deps, .. } = self.mode {
                            deps.own_snapshots.push(entry);
                        }
                        (slot, Some((mp.object, target_shape, entry_index)))
                    } else {
                        let cache = ic_ref.native_own_slot();
                        let slots_blk = self.builder.create_block();
                        self.builder.append_block_param(slots_blk, types::I64);
                        for entry in &own {
                            let hit = self.builder.create_block();
                            let other = self.builder.create_block();
                            self.builder.set_cold_block(other);
                            let matches = self.builder.ins().icmp_imm(
                                IntCC::Equal,
                                wr.shape,
                                entry.shape() as i64,
                            );
                            self.builder.ins().brif(matches, hit, &[], other, &[]);
                            self.builder.switch_to_block(hit);
                            let slot = wr.indexed_slot(self.builder, entry.index);
                            self.builder.ins().jump(slots_blk, &[slot.into()]);
                            self.builder.switch_to_block(other);
                        }
                        let rep_bits = self.builder.ins().iconst(
                            types::I64,
                            match mp.kind {
                                Kind::Int => JsValue::new(0).jit_bits() as i64,
                                Kind::Double => JsValue::new(0.5).jit_bits() as i64,
                                Kind::Bool => JsValue::new(false).jit_bits() as i64,
                                Kind::Undefined => JsValue::undefined().jit_bits() as i64,
                                Kind::Null => JsValue::null().jit_bits() as i64,
                                Kind::Object(_) | Kind::String(_) => {
                                    JsValue::JIT_FIRST_POINTER_TAG as i64
                                }
                            },
                        );
                        let slot = wr.slot(self.builder, miss, &cache, rep_bits);
                        self.builder.ins().jump(slots_blk, &[slot.into()]);
                        if let Mode::Fast { ref mut deps, .. } = self.mode {
                            deps.caches.push(cache);
                            deps.own_snapshots.extend(own);
                        }
                        self.builder.switch_to_block(slots_blk);
                        (self.builder.block_params(slots_blk)[0], None)
                    };
                for &(other_slot, origin) in &ro_slots {
                    let disjoint = if let Some((mp_obj, mp_shape, mp_idx)) = mp_origin {
                        match origin {
                            RoSlotOrigin::FixedHolder(holder_shape) => {
                                holder_shape != (Shape::JIT_SHARED_TAG, mp_shape)
                            }
                            RoSlotOrigin::Own {
                                obj_input,
                                shape,
                                index,
                            } => (obj_input == mp_obj && index != mp_idx) || shape != mp_shape,
                            RoSlotOrigin::Unknown => false,
                        }
                    } else {
                        false
                    };
                    if !disjoint {
                        let same = self.builder.ins().icmp(IntCC::Equal, slot_ptr, other_slot);
                        self.guard_fast(same, miss);
                    }
                }
                for &(other_slot, other_origin) in &mut_slots {
                    let disjoint = match (mp_origin, other_origin) {
                        (Some((o1, s1, i1)), Some((o2, s2, i2))) => {
                            (o1 == o2 && i1 != i2) || s1 != s2
                        }
                        _ => false,
                    };
                    if !disjoint {
                        let same = self.builder.ins().icmp(IntCC::Equal, slot_ptr, other_slot);
                        self.guard_fast(same, miss);
                    }
                }
                mut_slots.push((slot_ptr, mp_origin));
                let bits = self
                    .builder
                    .ins()
                    .load(types::I64, MemFlags::trusted(), slot_ptr, 0);
                let initial = self.decode_number(mp.kind, bits, miss);
                self.init_mutable_slot(slots, slot_ptr, mp.kind, initial);
            }
            // Distinct closures or the caller can refer to the same slot.
            // Stay boxed when a write could invalidate another input. A
            // declarative binding cannot alias a named property.
            for &binding in &self.layout.mutable_bindings {
                let input = usize::from(binding);
                let ptr = pairs[input].1;
                let missing = self.builder.ins().icmp_imm(IntCC::Equal, ptr, 0);
                self.guard_fast(missing, miss);
                for (other, entry) in self.layout.inputs.iter().enumerate() {
                    if other != input
                        && matches!(
                            entry.source,
                            Source::Binding(_) | Source::CalleeBinding { .. }
                        )
                        && matches!(entry.kind, Kind::Int | Kind::Double)
                    {
                        let alias = self.builder.ins().icmp(IntCC::Equal, ptr, pairs[other].1);
                        self.guard_fast(alias, miss);
                    }
                }
                let kind = self.layout.inputs[input].kind;
                let initial = self.inputs[input].take().expect("numeric capture");
                self.init_mutable_slot(slots, ptr, kind, initial);
            }
            if let Mode::Fast {
                ref mut mutable_slot_ptrs,
                ..
            } = self.mode
            {
                *mutable_slot_ptrs = Some(slots);
            }
        }

        // Spill object/string `(bits, owner)` pairs to a stack slot so zero object
        // metadata registers stay live across the loop body.
        let object_count = self
            .layout
            .inputs
            .iter()
            .filter(|input| matches!(input.kind, Kind::Object(_) | Kind::String(_)))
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
                if matches!(input.kind, Kind::Object(_) | Kind::String(_)) {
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

        // Guard speculative array aliases collapsed at specialization time.
        for &(alias_input, canon_arr) in &self.layout.array_aliases {
            let alias_bits = pairs[usize::from(alias_input)].0;
            let canon_input = self.layout.arrays[usize::from(canon_arr)].input;
            let canon_bits = pairs[usize::from(canon_input)].0;
            let mismatch = self
                .builder
                .ins()
                .icmp(IntCC::NotEqual, alias_bits, canon_bits);
            self.guard_fast(mismatch, miss);
        }

        let array_count = self.layout.arrays.len();
        if array_count > 0 {
            const INDEXED_OFFSET: i32 =
                (JsObject::JIT_PROPERTIES_OFFSET + PropertyMap::INDEXED_PROPERTIES_OFFSET) as i32;

            // Layout assigns a single view per input, including repeated loads.
            for array in &self.layout.arrays {
                if let ArrayStorage::Typed(kind) = array.storage {
                    let expected_jit_kind =
                        crate::builtins::typed_array::TypedArray::jit_kind_for(kind);
                    if expected_jit_kind
                        != crate::builtins::typed_array::TypedArray::JIT_KIND_UNSUPPORTED
                    {
                        let obj_bits = pairs[usize::from(array.input)].0;
                        let obj_ptr = self
                            .builder
                            .ins()
                            .band_imm(obj_bits, JsValue::JIT_POINTER_MASK as i64);
                        let tag_borrow = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            obj_ptr,
                            JsObject::JIT_TAG_BORROW_OFFSET as i32,
                        );
                        let not_ta = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            tag_borrow,
                            i64::from(crate::object::internal_methods::VTABLE_TAG_TYPED_ARRAY),
                        );
                        self.guard_fast(not_ta, miss);

                        let actual_kind = self.builder.ins().load(
                            types::I8,
                            MemFlags::trusted(),
                            obj_ptr,
                            JsObject::JIT_TYPED_ARRAY_KIND_OFFSET as i32,
                        );
                        let wrong_kind = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            actual_kind,
                            i64::from(expected_jit_kind),
                        );
                        self.guard_fast(wrong_kind, miss);

                        let data_slot = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            obj_ptr,
                            JsObject::JIT_TYPED_ARRAY_DATA_SLOT_OFFSET as i32,
                        );
                        let has_slot = self.builder.ins().icmp_imm(IntCC::NotEqual, data_slot, 0);
                        let inline_view = self.builder.create_block();
                        // The dynamic-length fallback is read-only. A store
                        // requires a fixed, mutable view on every entry.
                        let fallback_view = if array.read_only {
                            let block = self.builder.create_block();
                            self.builder.set_cold_block(block);
                            block
                        } else {
                            miss
                        };
                        self.builder
                            .ins()
                            .brif(has_slot, inline_view, &[], fallback_view, &[]);

                        self.builder.switch_to_block(inline_view);
                        if !array.read_only {
                            let borrowed =
                                super::super::typed_array::buffer_borrow(self.builder, data_slot);
                            self.guard_fast(borrowed, miss);
                        }
                        let buf_ptr =
                            self.builder
                                .ins()
                                .load(types::I64, MemFlags::trusted(), data_slot, 0);
                        let detached = self.builder.ins().icmp_imm(IntCC::Equal, buf_ptr, 0);
                        self.guard_fast(detached, miss);

                        let len = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            obj_ptr,
                            JsObject::JIT_TYPED_ARRAY_LENGTH_OFFSET as i32,
                        );
                        let too_big = self.builder.ins().icmp_imm(
                            IntCC::UnsignedGreaterThan,
                            len,
                            i64::from(i32::MAX),
                        );
                        self.guard_fast(too_big, miss);

                        let byte_off = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            obj_ptr,
                            JsObject::JIT_TYPED_ARRAY_BYTE_OFFSET_OFFSET as i32,
                        );
                        let data = self.builder.ins().iadd(buf_ptr, byte_off);
                        if !array.read_only {
                            self.views.push((data, len));
                            self.view_vars.push(None);
                            continue;
                        }
                        let ready_view = self.builder.create_block();
                        self.builder.append_block_param(ready_view, types::I64);
                        self.builder.append_block_param(ready_view, types::I64);
                        self.builder
                            .ins()
                            .jump(ready_view, &[data.into(), len.into()]);

                        self.builder.switch_to_block(fallback_view);
                        let owner = pairs[usize::from(array.input)].1;
                        let slot = self.builder.create_sized_stack_slot(StackSlotData::new(
                            StackSlotKind::ExplicitSlot,
                            size_of::<View>() as u32,
                            3,
                        ));
                        let out = self.builder.ins().stack_addr(types::I64, slot, 0);
                        let helper = self.builder.ins().iconst(
                            types::I64,
                            read_fast_typed_view as *const () as usize as i64,
                        );
                        let call = self.builder.ins().call_indirect(
                            sig_read_typed_view,
                            helper,
                            &[owner, out],
                        );
                        let actual = self.builder.inst_results(call)[0];
                        let failed =
                            self.builder
                                .ins()
                                .icmp_imm(IntCC::NotEqual, actual, kind as i64);
                        self.guard_fast(failed, miss);
                        let fb_data = self.builder.ins().stack_load(
                            types::I64,
                            slot,
                            offset_of!(View, data) as i32,
                        );
                        let fb_len = self.builder.ins().stack_load(
                            types::I64,
                            slot,
                            offset_of!(View, len) as i32,
                        );
                        self.builder
                            .ins()
                            .jump(ready_view, &[fb_data.into(), fb_len.into()]);

                        self.builder.switch_to_block(ready_view);
                        let params = self.builder.block_params(ready_view);
                        self.views.push((params[0], params[1]));
                        self.view_vars.push(None);
                        continue;
                    }
                    unreachable!("only supported numeric views have a kernel representation");
                }
                let (obj_ptr, tag_borrow) =
                    if let Some(&(obj_ptr, prepared)) = prepared_receivers.get(&array.input) {
                        (obj_ptr, prepared.vtable)
                    } else {
                        let obj_bits = pairs[usize::from(array.input)].0;
                        let obj_ptr = self
                            .builder
                            .ins()
                            .band_imm(obj_bits, JsValue::JIT_POINTER_MASK as i64);
                        let tag_borrow = self.builder.ins().load(
                            types::I64,
                            MemFlags::trusted(),
                            obj_ptr,
                            JsObject::JIT_TAG_BORROW_OFFSET as i32,
                        );
                        (obj_ptr, tag_borrow)
                    };
                let not_array = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    tag_borrow,
                    i64::from(VTABLE_TAG_ARRAY),
                );
                self.guard_fast(not_array, miss);
                if array.is_boxed() {
                    self.views.push((zero, zero));
                    self.view_vars.push(None);
                    continue;
                }
                let raw = self.builder.ins().load(
                    types::I64,
                    MemFlags::trusted(),
                    obj_ptr,
                    INDEXED_OFFSET,
                );
                let hdr = if array.read_only && array.storage == ArrayStorage::DenseI32 {
                    readable_dense_storage(
                        self.builder,
                        raw,
                        IndexedProperties::JIT_DENSE_I32_TAG,
                        miss,
                    )
                    .1
                } else {
                    let tag = self
                        .builder
                        .ins()
                        .band_imm(raw, IndexedProperties::JIT_TAG_MASK);
                    let expected_tag = if array.storage == ArrayStorage::DenseF64 {
                        IndexedProperties::JIT_DENSE_F64_TAG
                    } else {
                        IndexedProperties::JIT_DENSE_I32_TAG
                    };
                    let wrong_tag = self
                        .builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, tag, expected_tag);
                    self.guard_fast(wrong_tag, miss);
                    self.builder
                        .ins()
                        .band_imm(raw, IndexedProperties::JIT_PTR_MASK)
                };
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

        // Guard appendable arrays against aliasing any object whose `.length` was hoisted.
        if self.appendable_arrays != 0 {
            for input in &self.layout.inputs {
                let Source::Named {
                    object: len_obj,
                    length: true,
                    ..
                } = input.source
                else {
                    continue;
                };
                let len_bits = pairs[usize::from(len_obj)].0;
                for (arr_idx, array) in self.layout.arrays.iter().enumerate() {
                    if (self.appendable_arrays & (1_u64 << arr_idx)) == 0 {
                        continue;
                    }
                    let arr_bits = pairs[usize::from(array.input)].0;
                    let same = self.builder.ins().icmp(IntCC::Equal, len_bits, arr_bits);
                    self.guard_fast(same, miss);
                }
            }
        }

        let mut pregrow_candidate = None;
        self.guard_outer_for_bounds(&state, miss, &mut pregrow_candidate);
        if self.layout.arrays.len() > 1 {
            let mut written_arrays = 0_u64;
            let ops_len = self.layout.ops_len();
            for (node, state) in self.layout.states.iter().enumerate() {
                let op = &self.site.operations[node % ops_len];
                if let Step::Store(obj, _, _) = op.step
                    && let Some(st) = *state
                {
                    let (arr, _) = self.layout.element_of(&st, obj);
                    written_arrays |= 1_u64 << arr;
                }
            }
            self.layout.for_each_inlined_call(|call| {
                for (ci, cop) in call.plan.operations.iter().enumerate() {
                    if let CalleeStep::Loop(Step::Store(obj, _, _)) = cop.step
                        && let Some(st) = call.states[ci]
                    {
                        let (arr, _) = self.layout.element_of(&st, obj);
                        written_arrays |= 1_u64 << arr;
                    }
                }
            });
            if written_arrays != 0 {
                for ro in 0..self.layout.arrays.len() {
                    if (written_arrays & (1_u64 << ro)) != 0 {
                        continue;
                    }
                    // Distinct typed views can share bytes, even with different
                    // widths or offsets. Object inequality proves nothing here.
                    if self.layout.arrays[ro].is_typed() && self.layout.writes_typed_array() {
                        continue;
                    }
                    // Skip read-only arrays that were observed aliasing a written
                    // array on specialization so we never emit a failing guard.
                    let ro_input_bits = self
                        .layout
                        .input_value(usize::from(self.layout.arrays[ro].input))
                        .jit_bits();
                    let observed_alias = (0..self.layout.arrays.len()).any(|w| {
                        (written_arrays & (1_u64 << w)) != 0
                            && self
                                .layout
                                .input_value(usize::from(self.layout.arrays[w].input))
                                .jit_bits()
                                == ro_input_bits
                    });
                    if observed_alias {
                        continue;
                    }
                    let ro_bits = pairs[usize::from(self.layout.arrays[ro].input)].0;
                    for w in 0..self.layout.arrays.len() {
                        if (written_arrays & (1_u64 << w)) == 0 {
                            continue;
                        }
                        let w_bits = pairs[usize::from(self.layout.arrays[w].input)].0;
                        let same = self.builder.ins().icmp(IntCC::Equal, ro_bits, w_bits);
                        self.guard_fast(same, miss);
                    }
                    self.non_aliased_ro |= 1_u64 << ro;
                }
            }
        }
        self.init_wide_mac_dirty(miss);
        if let Some(candidate) = pregrow_candidate {
            self.emit_pregrow_appendable_array(candidate, miss);
        }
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
    fn guard_outer_for_bounds(
        &mut self,
        entry_state: &State,
        miss: Block,
        pregrow_out: &mut Option<PregrowCandidate>,
    ) {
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

        if !matches!(self.mode, Mode::Fast { .. })
            || !self.site.has_calls
            || self.layout.phase_count > 1
        {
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
            if self.layout.is_outer_deopt(idx)
                || op.branch.is_some()
                || op.next != Target::Inside(idx + 1)
            {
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
                        && (length || self.layout.mutable_prop_of(object, 0, ic).is_none())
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
                if self.layout.is_outer_deopt(idx) {
                    continue;
                }
                let Some(st) = self.layout.states[idx] else {
                    continue;
                };
                match ops[idx].step {
                    Step::Named(dst, obj, ic, length) => {
                        named_src[usize::from(dst)] = if let Some(Held {
                            kind: Kind::Object(object),
                            ..
                        }) = st[usize::from(obj)]
                            && (length || self.layout.mutable_prop_of(object, 0, ic).is_none())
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
                if self.layout.is_outer_deopt(idx) {
                    continue;
                }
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
                            && (length || self.layout.mutable_prop_of(object, 0, ic).is_none())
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
            self.layout.for_each_inlined_call(|call| {
                for (ci, cop) in call.plan.operations.iter().enumerate() {
                    if let CalleeStep::Loop(Step::Store(obj, _, _)) = cop.step
                        && let Some(st) = call.states[ci]
                    {
                        let (arr, _) = self.layout.element_of(&st, obj);
                        no_hoist_arrays |= 1_u64 << arr;
                    }
                }
            });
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
            if self.layout.arrays[arr].is_boxed() || no_hoist_arrays & (1_u64 << arr) != 0 {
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
        let mut hoisted_call_exprs: Vec<(usize, i64, i64, i64, i64)> = Vec::new();

        for (&outer_idx, call) in &self.layout.inlined_calls {
            if !call.nested_calls.is_empty() {
                all_calls_bounded = false;
                continue;
            }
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
            let (first_loop_header, _, _) = Self::compute_callee_reg_analysis(call);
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
                    Base::MutableProp(_) => None,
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
                if bounds.wide_mac.is_some()
                    && t.min_at(sub_eff).is_some_and(|m| m >= 0)
                    && call
                        .plan
                        .operations
                        .iter()
                        .filter(|op| matches!(op.step, CalleeStep::Loop(Step::Iteration)))
                        .count()
                        == 1
                {
                    if t.aux != 0 {
                        aux_used = true;
                    }
                    hoisted_call_exprs.push((outer_idx, t.iv, t.bound, t.aux, t.off));
                }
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
            let base_needed = self.builder.ins().select(runs, raw_needed, zero64);
            let header_iter = iter_indices[0] < cmp_idx;
            let needed = if header_iter {
                self.builder.ins().iadd_imm(base_needed, 1)
            } else {
                base_needed
            };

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

            if hoisted_call_exprs.len() == self.layout.inlined_calls.len() {
                let single_exit = ops.iter().enumerate().all(|(idx, op)| {
                    idx == cmp_idx
                        || (!matches!(op.next, Target::Outside(_))
                            && !matches!(op.branch, Some(Target::Outside(_))))
                });
                let single_backedge = ops.iter().enumerate().all(|(idx, op)| {
                    idx + 1 == len
                        || (op.next != Target::Inside(0) && op.branch != Some(Target::Inside(0)))
                });
                if single_exit && single_backedge {
                    let mut prefix_end = cmp_idx;
                    let mut prefix_calls = 0_usize;
                    let mut cur = cmp_idx + 1;
                    while cur < iv_write_idx {
                        let has_other_pred = ops.iter().enumerate().any(|(j, other)| {
                            j + 1 != cur
                                && std::iter::once(other.next)
                                    .chain(other.branch)
                                    .any(|t| t == Target::Inside(cur))
                        });
                        if has_other_pred {
                            break;
                        }
                        if self.layout.inlined_calls.contains_key(&cur) {
                            prefix_calls += 1;
                        }
                        prefix_end = cur;
                        let cop = &ops[cur];
                        if cop.branch.is_some() || cop.next != Target::Inside(cur + 1) {
                            break;
                        }
                        cur += 1;
                    }
                    let outer_iter_idx = iter_indices[0];
                    let outer_iter_uncond = outer_iter_idx < cmp_idx
                        || (cmp_idx + 1..=prefix_end).contains(&outer_iter_idx)
                        || (iv_write_idx..len).contains(&outer_iter_idx);
                    if prefix_calls == self.layout.inlined_calls.len() && outer_iter_uncond {
                        hoisted_call_exprs.sort_unstable_by_key(|&(idx, ..)| idx);
                        let (mut sum_iv, mut sum_bound, mut sum_aux, mut sum_off) = (0, 0, 0, 0);
                        for &(_, c_iv, c_b, c_a, c_off) in &hoisted_call_exprs {
                            sum_iv += c_iv;
                            sum_bound += c_b;
                            sum_aux += c_a;
                            sum_off += c_off;
                        }
                        let clamped_outer_trips =
                            self.builder.ins().select(runs, outer_trips, zero64);
                        let inner_iter_idx = inner_bound_arr.map(|_| iter_indices[1]);
                        let carry_iters = inner_iter_idx.map(|_| {
                            let var = self.builder.declare_var(types::I64);
                            self.builder.def_var(var, zero64);
                            var
                        });
                        self.outer_hoisted_iters = Some(OuterHoistedIters {
                            iv,
                            iv_init_64,
                            bound_64,
                            aux_64: aux_val_and_64.map(|(_, a64)| a64),
                            outer_trips: clamped_outer_trips,
                            cmp_idx,
                            iv_write_idx,
                            outer_iter_idx,
                            inner_iter_idx,
                            carry_iters,
                            calls: hoisted_call_exprs,
                            sum_iv,
                            sum_bound,
                            sum_aux,
                            sum_off,
                        });
                    }
                }
            }

            // Detect a single contiguous ascending appendable `DenseI32` array in a
            // straight-line, provably deopt-free counted loop so `prologue_fast` can
            // pre-grow it once via `fill_fast_dense_view` instead of calling
            // `append_fast_dense` on every iteration.
            if self.appendable_arrays.is_power_of_two()
                && self.layout.mutable_props.is_empty()
                && inner_bound_arr.is_none()
            {
                let arr = self.appendable_arrays.trailing_zeros() as usize;
                let arr_is_dense_int = self.layout.arrays[arr].storage == ArrayStorage::DenseI32;
                let header_safe = (0..cmp_idx).all(|idx| {
                    !self.layout.is_outer_deopt(idx)
                        && match ops[idx].step {
                            Step::Iteration
                            | Step::Jump
                            | Step::Move(..)
                            | Step::Constant(..)
                            | Step::Named(..)
                            | Step::Hoisted(..) => true,
                            Step::Binary(_, _, _, Binary::Sub) => {
                                matches!(
                                    sym[bound_reg],
                                    Some(BoundExpr::SubInput(..) | BoundExpr::SubReg(..))
                                )
                            }
                            _ => false,
                        }
                });
                let straight_body = (cmp_idx + 1..len).all(|idx| {
                    let expected_next = if idx + 1 < len {
                        Target::Inside(idx + 1)
                    } else {
                        Target::Inside(0)
                    };
                    !self.layout.is_outer_deopt(idx)
                        && ops[idx].branch.is_none()
                        && ops[idx].next == expected_next
                });
                if arr_is_dense_int && header_safe && straight_body {
                    let mut store_match: Option<(usize, LinExpr)> = None;
                    let mut store_count = 0_usize;
                    for idx in (cmp_idx + 1)..len {
                        let Step::Store(obj, key, val) = ops[idx].step else {
                            continue;
                        };
                        store_count += 1;
                        let Some(st) = self.layout.states[idx] else {
                            continue;
                        };
                        let (s_arr, s_kind) = self.layout.element_of(&st, obj);
                        if s_arr == arr
                            && s_kind == Kind::Int
                            && matches!(st[usize::from(key)], Some(h) if h.kind == Kind::Int)
                            && matches!(st[usize::from(val)], Some(h) if h.kind == Kind::Int)
                            && let Some((ref lregs, _)) = states[idx]
                            && let Some(expr) = lregs[usize::from(key)]
                            && expr.iv == 1
                            && expr.bound >= 0
                            && expr.aux >= 0
                            && expr.bound + expr.aux <= 2
                            && expr.off.abs() <= 64
                            && expr.min_at(sub_eff).is_some_and(|m| m >= 0)
                            && (expr.aux == 0 || aux_val_and_64.is_some())
                        {
                            store_match = Some((idx, expr));
                        }
                    }

                    if store_count == 1
                        && let Some((store_idx, store_expr)) = store_match
                    {
                        let lin_fits_i32 = |e: LinExpr| -> bool {
                            e.min_at(sub_eff).is_some_and(|m| m >= 0)
                                && e.max_bound(sub_eff).is_some_and(|(bm, am, adj)| {
                                    bm + am <= 3
                                        && adj.abs() <= 64
                                        && (am == 0 || aux_val_and_64.is_some())
                                })
                        };
                        let mut vregs: [Option<PregrowValSrc>; MAX_REGISTERS] =
                            [None; MAX_REGISTERS];
                        let mut vops: ArrayVec<Option<PregrowValSrc>, MAX_LOOP_OPERANDS> =
                            ArrayVec::new();
                        let mut outer_loads = Vec::new();
                        let mut callee_spans = Vec::new();
                        let mut required_clean_ro = 0_u64;
                        let mut required_wide_mac_shift: Option<u8> = None;
                        let mut store_val_src = None;
                        let mut pregrow_ok = true;

                        for idx in (cmp_idx + 1)..len {
                            let Some(st) = self.layout.states[idx] else {
                                pregrow_ok = false;
                                break;
                            };
                            let Some((ref lregs, ref lops)) = states[idx] else {
                                pregrow_ok = false;
                                break;
                            };
                            match ops[idx].step {
                                Step::Iteration | Step::Jump => {}
                                Step::Move(dst, src) => {
                                    vregs[usize::from(dst)] = vregs[usize::from(src)];
                                }
                                Step::Constant(dst, Kind::Int, bits) => {
                                    vregs[usize::from(dst)] =
                                        Some(PregrowValSrc::Const(i64::from(bits as i32)));
                                }
                                Step::Constant(dst, _, _)
                                | Step::Named(dst, ..)
                                | Step::Hoisted(dst, _) => {
                                    vregs[usize::from(dst)] = None;
                                }
                                Step::Push(reg) => {
                                    if vops.is_full() {
                                        pregrow_ok = false;
                                        break;
                                    }
                                    vops.push(vregs[usize::from(reg)]);
                                }
                                Step::Pop(dst) => {
                                    let popped = vops.pop().flatten();
                                    if let Some(d) = dst {
                                        vregs[usize::from(d)] = popped;
                                    }
                                }
                                Step::Int32(dst, src) => {
                                    if !matches!(st[usize::from(src)], Some(h) if h.kind == Kind::Int)
                                    {
                                        pregrow_ok = false;
                                        break;
                                    }
                                    vregs[usize::from(dst)] = vregs[usize::from(src)];
                                }
                                Step::Compare(lhs, rhs, _) => {
                                    let ok = matches!(
                                        (st[usize::from(lhs)], st[usize::from(rhs)]),
                                        (Some(a), Some(b))
                                            if matches!(a.kind, Kind::Int | Kind::Bool)
                                                && matches!(b.kind, Kind::Int | Kind::Bool)
                                    );
                                    if !ok {
                                        pregrow_ok = false;
                                        break;
                                    }
                                }
                                Step::Binary(dst, lhs, rhs, op) => {
                                    if !matches!(st[usize::from(lhs)], Some(h) if h.kind == Kind::Int)
                                        || !matches!(st[usize::from(rhs)], Some(h) if h.kind == Kind::Int)
                                    {
                                        pregrow_ok = false;
                                        break;
                                    }
                                    let arith_ok = match op {
                                        Binary::And
                                        | Binary::Or
                                        | Binary::Xor
                                        | Binary::ShiftLeft
                                        | Binary::ShiftRight
                                        | Binary::UnsignedShiftRight => true,
                                        Binary::Add => {
                                            matches!(
                                                (lregs[usize::from(lhs)], lregs[usize::from(rhs)]),
                                                (Some(a), Some(b))
                                                    if a.add(b).is_some_and(lin_fits_i32)
                                            )
                                        }
                                        Binary::Sub => {
                                            matches!(
                                                (lregs[usize::from(lhs)], lregs[usize::from(rhs)]),
                                                (Some(a), Some(b))
                                                    if lin_fits_i32(a) && lin_fits_i32(b)
                                            )
                                        }
                                        Binary::Mul => {
                                            match (lregs[usize::from(lhs)], lregs[usize::from(rhs)])
                                            {
                                                (Some(a), Some(b))
                                                    if a.iv == 0 && a.bound == 0 && a.aux == 0 =>
                                                {
                                                    b.scale(a.off).is_some_and(lin_fits_i32)
                                                }
                                                (Some(a), Some(b))
                                                    if b.iv == 0 && b.bound == 0 && b.aux == 0 =>
                                                {
                                                    a.scale(b.off).is_some_and(lin_fits_i32)
                                                }
                                                _ => false,
                                            }
                                        }
                                        _ => false,
                                    };
                                    if !arith_ok {
                                        pregrow_ok = false;
                                        break;
                                    }
                                    vregs[usize::from(dst)] = None;
                                }
                                Step::Update(dst, src, delta) => {
                                    let ok = matches!(st[usize::from(src)], Some(h) if h.kind == Kind::Int)
                                        && (idx == iv_write_idx
                                            || (delta.abs() <= 1
                                                && lregs[usize::from(src)]
                                                    .is_some_and(lin_fits_i32)));
                                    if !ok {
                                        pregrow_ok = false;
                                        break;
                                    }
                                    vregs[usize::from(dst)] = None;
                                }
                                Step::Load(dst, obj, key, _) => {
                                    if !matches!(st[usize::from(key)], Some(h) if h.kind == Kind::Int)
                                    {
                                        pregrow_ok = false;
                                        break;
                                    }
                                    let (load_arr, load_kind) = self.layout.element_of(&st, obj);
                                    if self.layout.arrays[load_arr].is_boxed() {
                                        pregrow_ok = false;
                                        break;
                                    }
                                    if load_arr == arr {
                                        let Some(read_expr) = lregs[usize::from(key)] else {
                                            pregrow_ok = false;
                                            break;
                                        };
                                        let min_gap = i64::from(idx < store_idx);
                                        if read_expr.min_at(sub_eff).is_none_or(|m| m < 0)
                                            || store_expr
                                                .sub(read_expr)
                                                .and_then(|d| d.min_at(sub_eff))
                                                .is_none_or(|m| m < min_gap)
                                        {
                                            pregrow_ok = false;
                                            break;
                                        }
                                        outer_loads.push(idx);
                                        vregs[usize::from(dst)] = None;
                                    } else {
                                        if !self.outer_proven_ops[idx] {
                                            pregrow_ok = false;
                                            break;
                                        }
                                        vregs[usize::from(dst)] = (load_kind == Kind::Int)
                                            .then_some(PregrowValSrc::RoArray(load_arr));
                                    }
                                }
                                Step::Store(_, _, val) => {
                                    if idx != store_idx {
                                        pregrow_ok = false;
                                        break;
                                    }
                                    store_val_src = vregs[usize::from(val)];
                                }
                                Step::Call(argc) => {
                                    let arg_count = usize::from(argc);
                                    let pop_n = arg_count + 2;
                                    let Some(call) = self.layout.inlined_calls.get(&idx) else {
                                        pregrow_ok = false;
                                        break;
                                    };
                                    if !call.nested_calls.is_empty()
                                        || lops.len() < pop_n
                                        || vops.len() < pop_n
                                    {
                                        pregrow_ok = false;
                                        break;
                                    }
                                    let lbase = lops.len() - pop_n;
                                    let vbase = vops.len() - pop_n;
                                    let (first_loop_header, _, _) =
                                        Self::compute_callee_reg_analysis(call);
                                    let Some((bounds, _)) =
                                        Bounds::for_callee(call, first_loop_header, self.layout)
                                    else {
                                        pregrow_ok = false;
                                        break;
                                    };
                                    let Some(mac) = &bounds.wide_mac else {
                                        pregrow_ok = false;
                                        break;
                                    };
                                    let Some(exit_target) = bounds.exit_target else {
                                        pregrow_ok = false;
                                        break;
                                    };
                                    let zero_trip_ok = bounds.before_test_pure
                                        && bounds.before_test_writes
                                            & call.plan.operations[exit_target].live
                                            == 0;
                                    let straight_preheader = (0..first_loop_header).all(|ci| {
                                        let cop = &call.plan.operations[ci];
                                        cop.branch.is_none() && cop.next == Some(ci + 1)
                                    });
                                    if !zero_trip_ok || !straight_preheader {
                                        pregrow_ok = false;
                                        break;
                                    }

                                    let mut cregs: LinRegs = [None; MAX_REGISTERS];
                                    let mut cacc: Option<LinExpr> = None;
                                    let mut csrc: [Option<PregrowValSrc>; MAX_REGISTERS] =
                                        [None; MAX_REGISTERS];
                                    let mut cacc_src: Option<PregrowValSrc> = None;
                                    let mut pre_ok = true;
                                    for ci in 0..first_loop_header {
                                        let cop = &call.plan.operations[ci];
                                        let Some(cst) = call.states[ci] else {
                                            pre_ok = false;
                                            break;
                                        };
                                        match cop.step {
                                            CalleeStep::GetArgument(dst, arg_idx) => {
                                                let a = usize::from(arg_idx);
                                                cregs[usize::from(dst)] =
                                                    lops.get(lbase + 2 + a).copied().flatten();
                                                csrc[usize::from(dst)] =
                                                    vops.get(vbase + 2 + a).copied().flatten();
                                            }
                                            CalleeStep::SetAccumulator(src) => {
                                                cacc = cregs[usize::from(src)];
                                                cacc_src = csrc[usize::from(src)];
                                            }
                                            CalleeStep::FromAccumulator(dst) => {
                                                cregs[usize::from(dst)] = cacc;
                                                csrc[usize::from(dst)] = cacc_src;
                                            }
                                            CalleeStep::CheckReturn => {}
                                            CalleeStep::Loop(Step::Constant(
                                                dst,
                                                Kind::Int,
                                                bits,
                                            )) => {
                                                let c = i64::from(bits as i32);
                                                cregs[usize::from(dst)] = (c.abs() <= 64)
                                                    .then_some(LinExpr {
                                                        iv: 0,
                                                        bound: 0,
                                                        aux: 0,
                                                        off: c,
                                                    });
                                                csrc[usize::from(dst)] =
                                                    Some(PregrowValSrc::Const(c));
                                            }
                                            CalleeStep::Loop(
                                                Step::Constant(dst, _, _)
                                                | Step::Named(dst, ..)
                                                | Step::Hoisted(dst, _),
                                            ) => {
                                                cregs[usize::from(dst)] = None;
                                                csrc[usize::from(dst)] = None;
                                            }
                                            CalleeStep::Loop(Step::Move(dst, src)) => {
                                                cregs[usize::from(dst)] = cregs[usize::from(src)];
                                                csrc[usize::from(dst)] = csrc[usize::from(src)];
                                            }
                                            CalleeStep::Loop(Step::Binary(
                                                dst,
                                                lhs,
                                                rhs,
                                                op @ (Binary::And
                                                | Binary::Or
                                                | Binary::Xor
                                                | Binary::ShiftLeft
                                                | Binary::ShiftRight
                                                | Binary::UnsignedShiftRight),
                                            )) => {
                                                if !matches!(cst[usize::from(lhs)], Some(h) if h.kind == Kind::Int)
                                                    || !matches!(cst[usize::from(rhs)], Some(h) if h.kind == Kind::Int)
                                                {
                                                    pre_ok = false;
                                                    break;
                                                }
                                                cregs[usize::from(dst)] = None;
                                                csrc[usize::from(dst)] = match (
                                                    op,
                                                    csrc[usize::from(lhs)],
                                                    csrc[usize::from(rhs)],
                                                ) {
                                                    (
                                                        Binary::And,
                                                        Some(PregrowValSrc::RoArray(a)),
                                                        Some(PregrowValSrc::Const(m)),
                                                    )
                                                    | (
                                                        Binary::And,
                                                        Some(PregrowValSrc::Const(m)),
                                                        Some(PregrowValSrc::RoArray(a)),
                                                    ) => Some(PregrowValSrc::LowMaskRo(a, m)),
                                                    (
                                                        Binary::And,
                                                        Some(PregrowValSrc::Const(a)),
                                                        Some(PregrowValSrc::Const(b)),
                                                    ) => Some(PregrowValSrc::Const(a & b)),
                                                    (
                                                        Binary::ShiftRight
                                                        | Binary::UnsignedShiftRight,
                                                        Some(PregrowValSrc::RoArray(a)),
                                                        Some(PregrowValSrc::Const(s)),
                                                    ) if (0..32).contains(&s) => {
                                                        Some(PregrowValSrc::RShiftRo(a, s as u32))
                                                    }
                                                    (
                                                        Binary::ShiftRight,
                                                        Some(PregrowValSrc::Const(a)),
                                                        Some(PregrowValSrc::Const(s)),
                                                    ) if (0..32).contains(&s) => {
                                                        Some(PregrowValSrc::Const(i64::from(
                                                            (a as i32) >> (s as u32),
                                                        )))
                                                    }
                                                    (
                                                        Binary::UnsignedShiftRight,
                                                        Some(PregrowValSrc::Const(a)),
                                                        Some(PregrowValSrc::Const(s)),
                                                    ) if (0..32).contains(&s) => {
                                                        Some(PregrowValSrc::Const(i64::from(
                                                            (a as u32) >> (s as u32),
                                                        )))
                                                    }
                                                    _ => None,
                                                };
                                            }
                                            _ => {
                                                pre_ok = false;
                                                break;
                                            }
                                        }
                                    }
                                    let post_ok =
                                        (exit_target..call.plan.operations.len()).all(|ci| {
                                            matches!(
                                                call.plan.operations[ci].step,
                                                CalleeStep::SetAccumulator(_)
                                                    | CalleeStep::FromAccumulator(_)
                                                    | CalleeStep::CheckReturn
                                                    | CalleeStep::Return
                                                    | CalleeStep::Loop(
                                                        Step::Move(..)
                                                            | Step::Constant(..)
                                                            | Step::Jump
                                                    )
                                            )
                                        });
                                    if !pre_ok || !post_ok {
                                        pregrow_ok = false;
                                        break;
                                    }

                                    let eval_cbase = |b: Base| -> Option<LinExpr> {
                                        match b {
                                            Base::Zero => Some(LinExpr {
                                                iv: 0,
                                                bound: 0,
                                                aux: 0,
                                                off: 0,
                                            }),
                                            Base::Register(r) => cregs[usize::from(r)],
                                            Base::Input(i) => {
                                                let ii = usize::from(i);
                                                if bound_src == (Some(ii), None) {
                                                    Some(LinExpr {
                                                        iv: 0,
                                                        bound: 1,
                                                        aux: 0,
                                                        off: 0,
                                                    })
                                                } else if aux_inp == Some(ii) {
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
                                            Base::MutableProp(_) => None,
                                        }
                                    };
                                    let eval_csum =
                                        |b: Base, s: Base, sign: i8| -> Option<LinExpr> {
                                            let bv = eval_cbase(b)?;
                                            if s == Base::Zero || sign == 0 {
                                                return Some(bv);
                                            }
                                            let sv = eval_cbase(s)?;
                                            if sign > 0 { bv.add(sv) } else { bv.sub(sv) }
                                        };
                                    let eval_caffine = |a: Affine| -> Option<LinExpr> {
                                        eval_csum(a.base, a.shift, a.shift_sign)?
                                            .add_const(a.offset)
                                    };
                                    let Some(trips_expr) = eval_caffine(bounds.upper)
                                        .and_then(|u| u.sub(eval_caffine(bounds.lower)?))
                                        .and_then(|d| d.add_const(i64::from(bounds.inclusive)))
                                    else {
                                        pregrow_ok = false;
                                        break;
                                    };
                                    if trips_expr.min_at(sub_eff).is_none_or(|m| m < 0) {
                                        pregrow_ok = false;
                                        break;
                                    }

                                    let proven_mask =
                                        self.callee_proven_spans.get(&idx).copied().unwrap_or(0);
                                    let mut arr_span_mask = 0_u64;
                                    let min_gap = i64::from(idx < store_idx);
                                    let mut spans_ok = true;
                                    for (span_idx, span) in bounds.spans.iter().enumerate() {
                                        if span_idx >= 64 {
                                            spans_ok = false;
                                            break;
                                        }
                                        if span.array.is_some()
                                            && (proven_mask & (1_u64 << span_idx)) != 0
                                        {
                                            continue;
                                        }
                                        if let Some(span_arr) = span.array
                                            && span_arr != arr
                                        {
                                            spans_ok = false;
                                            break;
                                        }
                                        let Some(base_expr) =
                                            eval_csum(span.base, span.shift, span.shift_sign)
                                        else {
                                            spans_ok = false;
                                            break;
                                        };
                                        let (lo_expr, hi_expr) = if span.stride == 0 {
                                            (
                                                base_expr.add_const(span.min_offset),
                                                base_expr.add_const(span.max_offset),
                                            )
                                        } else {
                                            let Some(ext) = trips_expr
                                                .add_const(i64::from(span.before_test) - 1)
                                            else {
                                                spans_ok = false;
                                                break;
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
                                            spans_ok = false;
                                            break;
                                        };
                                        if span.array.is_none() {
                                            // Arithmetic overflow span: just prove it stays in `i32`.
                                            if lo.min_at(sub_eff).is_none_or(|m| m < -64)
                                                || !hi.max_bound(sub_eff).is_some_and(
                                                    |(bm, am, adj)| {
                                                        bm + am <= 3
                                                            && adj.abs() <= 64
                                                            && (am == 0 || aux_val_and_64.is_some())
                                                    },
                                                )
                                            {
                                                spans_ok = false;
                                                break;
                                            }
                                            continue;
                                        }
                                        if lo.min_at(sub_eff).is_none_or(|m| m < 0)
                                            || store_expr
                                                .sub(hi)
                                                .and_then(|d| d.min_at(sub_eff))
                                                .is_none_or(|m| m < min_gap)
                                        {
                                            spans_ok = false;
                                            break;
                                        }
                                        arr_span_mask |= 1_u64 << span_idx;
                                    }
                                    if !spans_ok {
                                        pregrow_ok = false;
                                        break;
                                    }

                                    // Verify `wide_mac` multiplier and carry are guaranteed in range.
                                    let shift = mac.shift;
                                    let half_mask = (1_i64 << shift) - 1;
                                    let full_mask = (1_i64 << (2 * u32::from(shift))) - 1;
                                    let carry_ok = match csrc[usize::from(mac.carry)] {
                                        Some(PregrowValSrc::Const(c)) => {
                                            (0..=full_mask).contains(&c)
                                        }
                                        Some(PregrowValSrc::RoArray(a)) => {
                                            required_clean_ro |= 1_u64 << a;
                                            true
                                        }
                                        Some(PregrowValSrc::WideMacRet(s)) => s <= shift,
                                        _ => false,
                                    };
                                    let mult_ok = match (
                                        csrc[usize::from(mac.xl)],
                                        csrc[usize::from(mac.xh)],
                                    ) {
                                        (
                                            Some(PregrowValSrc::LowMaskRo(a1, m)),
                                            Some(PregrowValSrc::RShiftRo(a2, s)),
                                        ) if a1 == a2
                                            && m == half_mask
                                            && s == u32::from(shift) =>
                                        {
                                            required_clean_ro |= 1_u64 << a1;
                                            true
                                        }
                                        (
                                            Some(PregrowValSrc::Const(l)),
                                            Some(PregrowValSrc::Const(h)),
                                        ) if (0..=half_mask).contains(&l)
                                            && (0..=half_mask).contains(&h) =>
                                        {
                                            true
                                        }
                                        _ => false,
                                    };
                                    let shift_ok = match required_wide_mac_shift {
                                        None => {
                                            required_wide_mac_shift = Some(shift);
                                            true
                                        }
                                        Some(prev) => prev == shift,
                                    };
                                    if !carry_ok || !mult_ok || !shift_ok {
                                        pregrow_ok = false;
                                        break;
                                    }

                                    if arr_span_mask != 0 {
                                        callee_spans.push((idx, arr_span_mask));
                                    }
                                    vops.truncate(vbase);
                                    vops.push(Some(PregrowValSrc::WideMacRet(shift)));
                                }
                                _ => {
                                    pregrow_ok = false;
                                    break;
                                }
                            }
                        }

                        if pregrow_ok {
                            let mut base_off: Option<Value> = None;
                            if store_expr.bound > 0 {
                                let term = match store_expr.bound {
                                    1 => bound_64,
                                    2 => self.builder.ins().ishl_imm(bound_64, 1),
                                    _ => unreachable!("store_expr.bound checked in 0..=2"),
                                };
                                base_off = Some(term);
                            }
                            if store_expr.aux > 0 {
                                let aux_64 =
                                    aux_val_and_64.expect("aux_64 when store_expr.aux > 0").1;
                                let term = match store_expr.aux {
                                    1 => aux_64,
                                    2 => self.builder.ins().ishl_imm(aux_64, 1),
                                    _ => unreachable!("store_expr.aux checked in 0..=2"),
                                };
                                base_off = Some(match base_off {
                                    Some(prev) => self.builder.ins().iadd(prev, term),
                                    None => term,
                                });
                            }
                            let mut start = match base_off {
                                Some(b) => self.builder.ins().iadd(iv_init_64, b),
                                None => iv_init_64,
                            };
                            if store_expr.off != 0 {
                                start = self.builder.ins().iadd_imm(start, store_expr.off);
                            }
                            let end = self.builder.ins().iadd(start, outer_trips);
                            *pregrow_out = Some(PregrowCandidate {
                                array: arr,
                                store_idx,
                                runs,
                                start,
                                end,
                                outer_loads,
                                callee_spans,
                                required_clean_ro,
                                required_wide_mac_shift,
                                store_val_src,
                            });
                        }
                    }
                }
            }
        }
    }

    /// Pre-grow a contiguous ascending appendable `DenseI32` array once in
    /// `prologue_fast` when the loop is proven deopt-free and no read observes
    /// uninitialized elements. Eliminates per-iteration `append_fast_dense` C
    /// helper calls and turns all loop/callee accesses into unchecked stores.
    fn emit_pregrow_appendable_array(&mut self, candidate: PregrowCandidate, miss: Block) {
        let arr = candidate.array;
        if !self.has_array_owner(arr) {
            return;
        }
        // Every other array view must be guarded non-aliased with `arr`.
        if !(0..self.layout.arrays.len())
            .all(|k| k == arr || (self.non_aliased_ro & (1_u64 << k)) != 0)
        {
            return;
        }
        // If any inlined callee uses `wide_mac`, verify all limb arrays and inputs
        // are proven clean by `init_wide_mac_dirty` so the checked fallback is dead.
        if let Some(req_shift) = candidate.required_wide_mac_shift {
            let Some(wm) = self.wide_mac_dirty else {
                return;
            };
            if wm.shift != req_shift || (candidate.required_clean_ro & !self.clean_ro_arrays) != 0 {
                return;
            }
            let full_mask = (1_i64 << (2 * u32::from(wm.shift))) - 1;
            let store_clean = match candidate.store_val_src {
                Some(PregrowValSrc::WideMacRet(s)) => s <= wm.shift,
                Some(PregrowValSrc::RoArray(a)) => (self.clean_ro_arrays & (1_u64 << a)) != 0,
                Some(PregrowValSrc::Const(c)) => (0..=full_mask).contains(&c),
                _ => false,
            };
            if !store_clean {
                return;
            }
        }

        let (arr_data, arr_len) = self.views[arr];
        let too_short = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, arr_len, candidate.end);
        let need_grow = self.builder.ins().band(candidate.runs, too_short);
        let grow_block = self.builder.create_block();
        let done_block = self.builder.create_block();
        self.builder.append_block_param(done_block, types::I64);
        self.builder.append_block_param(done_block, types::I64);
        self.builder.set_cold_block(grow_block);
        self.builder.ins().brif(
            need_grow,
            grow_block,
            &[],
            done_block,
            &[arr_data.into(), arr_len.into()],
        );

        self.builder.seal_block(grow_block);
        self.builder.switch_to_block(grow_block);
        // Reject sparse holes (`arr_len < start`) and absurd growth before mutating.
        let makes_hole = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, arr_len, candidate.start);
        let too_huge =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThan, candidate.end, 0x0040_0000);
        let bad_grow = self.builder.ins().bor(makes_hole, too_huge);
        self.guard_fast(bad_grow, miss);

        let array_count = self.layout.arrays.len();
        let (owners_slot, out_view_slot, sig_fill_view) = match self.mode {
            Mode::Fast {
                ref mut array_owners_slot,
                ref mut out_view_slot,
                ref sigs,
                ..
            } => {
                let slot = *array_owners_slot.get_or_insert_with(|| {
                    self.builder.create_sized_stack_slot(StackSlotData::new(
                        StackSlotKind::ExplicitSlot,
                        (array_count.max(1) * size_of::<usize>()) as u32,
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
                (slot, view_slot, sigs.fill_dense_view)
            }
            Mode::Standard { .. } => unreachable!("pregrow requires fast mode"),
        };
        let owner = self
            .load_array_owner(arr)
            .expect("spilled owner for pregrow array");
        let owners_ptr = self.builder.ins().stack_addr(types::I64, owners_slot, 0);
        self.builder
            .ins()
            .store(MemFlags::trusted(), owner, owners_ptr, 0);
        let out_view_ptr = self.builder.ins().stack_addr(types::I64, out_view_slot, 0);
        let zero64 = self.builder.ins().iconst(types::I64, 0);
        let one64 = self.builder.ins().iconst(types::I64, 1);
        let zero32 = self.builder.ins().iconst(types::I32, 0);
        let helper = self.builder.ins().iconst(
            types::I64,
            fill_fast_dense_view as *const () as usize as i64,
        );
        let call = self.builder.ins().call_indirect(
            sig_fill_view,
            helper,
            &[
                owners_ptr,
                zero64,
                one64,
                arr_len,
                candidate.end,
                zero32,
                out_view_ptr,
            ],
        );
        let mask = self.builder.inst_results(call)[0];
        let failed = self.builder.ins().icmp_imm(IntCC::Equal, mask, 0);
        self.guard_fast(failed, miss);
        let new_data =
            self.builder
                .ins()
                .stack_load(types::I64, out_view_slot, offset_of!(View, data) as i32);
        let new_len =
            self.builder
                .ins()
                .stack_load(types::I64, out_view_slot, offset_of!(View, len) as i32);
        self.builder
            .ins()
            .jump(done_block, &[new_data.into(), new_len.into()]);

        self.builder.seal_block(done_block);
        self.builder.switch_to_block(done_block);
        let final_data = self.builder.block_params(done_block)[0];
        let final_len = self.builder.block_params(done_block)[1];
        self.views[arr] = (final_data, final_len);
        self.appendable_arrays &= !(1_u64 << arr);
        if self.appendable_arrays == 0 {
            for view_var in &mut self.view_vars {
                *view_var = None;
            }
        } else if let Some((data_var, len_var)) = self.view_vars[arr] {
            self.builder.def_var(data_var, final_data);
            self.builder.def_var(len_var, final_len);
        }
        self.outer_proven_ops[candidate.store_idx] = true;
        for load_idx in candidate.outer_loads {
            self.outer_proven_ops[load_idx] = true;
        }
        for (outer_idx, span_mask) in candidate.callee_spans {
            *self.callee_proven_spans.entry(outer_idx).or_insert(0) |= span_mask;
        }
    }

    /// Return `(array, key)` when `step` exits the loop kernel on an
    /// out-of-range index into a non-boxed, non-appendable array.
    ///
    /// Typed array stores skip out-of-bounds writes without exiting, so only
    /// typed loads and non-appendable ordinary array accesses provide this
    /// guarantee.
    fn exiting_bounded_array_access(
        &self,
        step: Step,
        state: &State,
        appendable_mask: u64,
    ) -> Option<(usize, u8)> {
        let (object, key, is_store) = match step {
            Step::Load(_, object, key, _) => (object, key, false),
            Step::Store(object, key, _) => (object, key, true),
            _ => return None,
        };
        let (array, _) = self.layout.element_of(state, object);
        if self.layout.arrays[array].is_boxed()
            || (appendable_mask & (1_u64 << array)) != 0
            || (is_store && self.layout.arrays[array].is_typed())
        {
            return None;
        }
        Some((array, key))
    }

    /// Check whether a single inner `Step::Iteration` at `inner_iter_idx` is
    /// bounded per outer iteration by the length of a non-appendable dense
    /// array (e.g. carry propagation `while (x[j] >= DV) { x[j] -= DV; x[++j]++; }`).
    ///
    /// Returns `Some(arr)` when every cycle through `inner_iter_idx` (staying
    /// inside `(cmp_idx + 1)..ops.len()`) contains no calls, strictly increments
    /// an `Int` register `r` by `+1`, and accesses `arr[r + c]` (`c in 0..=1`)
    /// through a step that exits the kernel on out-of-range indices.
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
            let Some((arr, _)) =
                self.exiting_bounded_array_access(op.step, &st, self.appendable_arrays)
            else {
                continue;
            };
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
                    if let Some((op_arr, key)) =
                        self.exiting_bounded_array_access(op.step, &st, self.appendable_arrays)
                        && op_arr == arr
                        && matches!(st[usize::from(key)], Some(h) if h.kind == Kind::Int)
                        && matches!(vals[usize::from(key)], Some(InnerVal::Base(d)) if (0..=1).contains(&d))
                    {
                        checked = true;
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

    fn find_callee_top_level_loops(
        call: &InlinedCall,
        callee_blocks: &[Option<Block>],
    ) -> Vec<CalleeTopLoop> {
        let ops = &call.plan.operations;
        let len = ops.len();
        let mut loops = Vec::new();
        let mut start = 1_usize;
        while start < len {
            let backedge =
                (start..len).rfind(|&i| ops[i].next == Some(start) || ops[i].branch == Some(start));
            let Some(last) = backedge else {
                start += 1;
                continue;
            };
            let basic_ok = call.states[start].is_some()
                && callee_blocks[start].is_some()
                && !ops[start..=last]
                    .iter()
                    .any(|op| op.next.into_iter().chain(op.branch).any(|t| t < start))
                && !ops[last + 1..]
                    .iter()
                    .any(|op| op.next.into_iter().chain(op.branch).any(|t| t <= last));
            if !basic_ok {
                start += 1;
                continue;
            }
            let mut unique_entry: Option<usize> = None;
            let mut multi_entry = false;
            for (idx, op) in ops[..start].iter().enumerate() {
                if call.states[idx].is_none() {
                    continue;
                }
                for t in op.next.into_iter().chain(op.branch) {
                    if (start..=last).contains(&t) {
                        match unique_entry {
                            None => unique_entry = Some(t),
                            Some(prev) if prev == t => {}
                            Some(_) => {
                                multi_entry = true;
                                break;
                            }
                        }
                    }
                }
                if multi_entry {
                    break;
                }
            }
            if multi_entry {
                start += 1;
                continue;
            }
            let Some(entry) = unique_entry else {
                start += 1;
                continue;
            };
            let valid = if entry == start {
                true
            } else {
                call.states[entry].is_some()
                    && callee_blocks[entry].is_some()
                    && (start..entry).all(|k| {
                        let o = &ops[k];
                        call.states[k].is_some()
                            && !call.cold_deopts[k]
                            && o.branch.is_none()
                            && o.next == Some(k + 1)
                            && !matches!(
                                o.step,
                                CalleeStep::Return
                                    | CalleeStep::CheckReturn
                                    | CalleeStep::Loop(Step::Call(_) | Step::Iteration)
                            )
                    })
                    && !ops[entry..=last].iter().any(|op| {
                        op.next
                            .into_iter()
                            .chain(op.branch)
                            .any(|t| t > start && t < entry)
                    })
            };
            if valid {
                loops.push(CalleeTopLoop { start, entry, last });
                start = last + 1;
            } else {
                start += 1;
            }
        }
        loops
    }

    fn callee_mutated_props_in_range(
        &self,
        call: &InlinedCall,
        range: std::ops::RangeInclusive<usize>,
    ) -> u64 {
        let mut mask = 0_u64;
        for idx in range {
            let op = &call.plan.operations[idx];
            match op.step {
                CalleeStep::Loop(Step::StoreNamed(obj, _, ic)) => {
                    if let Some(st) = call.states[idx]
                        && let Some(Held {
                            kind: Kind::Object(object),
                            ..
                        }) = st[usize::from(obj)]
                        && let Some(mp) = self.layout.mutable_prop_of(object, call.code_index, ic)
                    {
                        mask |= 1_u64 << mp;
                    } else {
                        return u64::MAX;
                    }
                }
                CalleeStep::Loop(Step::Call(_)) => {
                    if let Some(CalleeCall::Inlined(inner)) = call.nested_calls.get(&idx)
                        && !inner.plan.operations.is_empty()
                    {
                        mask |= self.callee_mutated_props_in_range(
                            inner,
                            0..=inner.plan.operations.len() - 1,
                        );
                    }
                }
                _ => {}
            }
        }
        mask
    }

    fn find_callee_bounded_inner_while_array(
        &self,
        call: &InlinedCall,
        header: usize,
        last: usize,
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

        let ops = &call.plan.operations;
        let len = last - header + 1;
        let body_lo = cmp_idx + 1;
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); len];
        for i in body_lo..=last {
            let op = &ops[i];
            for target in op.next.into_iter().chain(op.branch) {
                if (body_lo..=last).contains(&target) {
                    preds[target - header].push(i);
                }
            }
        }

        let mut fwd = vec![false; len];
        let mut stack = vec![inner_iter_idx];
        fwd[inner_iter_idx - header] = true;
        while let Some(u) = stack.pop() {
            let op = &ops[u];
            for target in op.next.into_iter().chain(op.branch) {
                if (body_lo..=last).contains(&target) && !fwd[target - header] {
                    fwd[target - header] = true;
                    stack.push(target);
                }
            }
        }
        let mut bwd = vec![false; len];
        stack.push(inner_iter_idx);
        bwd[inner_iter_idx - header] = true;
        while let Some(u) = stack.pop() {
            for &p in &preds[u - header] {
                if p >= body_lo && !bwd[p - header] {
                    bwd[p - header] = true;
                    stack.push(p);
                }
            }
        }
        let in_inner: Vec<bool> = (0..len).map(|k| fwd[k] && bwd[k]).collect();
        if in_inner[outer_iter_idx - header] {
            return None;
        }

        // Reject if any inner node contains a call, if there is another backedge
        // inside `body_lo..=last` outside `in_inner`, or track any arrays that
        // have an appendable store inside `header..=last`.
        let mut append_in_loop = 0_u64;
        for i in header..=last {
            if let CalleeStep::Loop(Step::Store(obj, _, _)) = ops[i].step
                && let Some(st) = call.states[i]
                && !self.layout.mutable_props.is_empty()
                && Self::callee_store_is_appendable(self.layout, call, i)
            {
                let (arr, _) = self.layout.element_of(&st, obj);
                append_in_loop |= 1_u64 << arr;
            }
        }
        for i in body_lo..=last {
            let op = &ops[i];
            if in_inner[i - header] && matches!(op.step, CalleeStep::Loop(Step::Call(_))) {
                return None;
            }
            for target in op.next.into_iter().chain(op.branch) {
                if (body_lo..=last).contains(&target)
                    && target <= i
                    && !(in_inner[i - header] && in_inner[target - header])
                {
                    return None;
                }
            }
        }

        let mut inner_arrays: ArrayVec<usize, MAX_ARRAYS> = ArrayVec::new();
        let mut inner_writes = 0_u64;
        for i in body_lo..=last {
            if !in_inner[i - header] {
                continue;
            }
            if let CalleeStep::Loop(step) = ops[i].step {
                inner_writes |= step.effects().1;
                if let Some(st) = call.states[i]
                    && let Some((arr, _)) =
                        self.exiting_bounded_array_access(step, &st, append_in_loop)
                    && !inner_arrays.contains(&arr)
                {
                    inner_arrays.push(arr);
                }
            }
        }
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        if let Some(iter_st) = call.states[inner_iter_idx] {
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
            node_states[inner_iter_idx - header] = Some((init_vals, false));

            let mut saw_backedge = false;
            let mut changed = true;
            while changed {
                changed = false;
                for i in body_lo..=last {
                    if !in_inner[i - header] {
                        continue;
                    }
                    let Some((mut vals, mut checked)) = node_states[i - header] else {
                        continue;
                    };
                    let Some(st) = call.states[i] else {
                        continue;
                    };
                    let op = &ops[i];
                    if let CalleeStep::Loop(step) = op.step
                        && let Some((op_arr, key)) =
                            self.exiting_bounded_array_access(step, &st, append_in_loop)
                        && op_arr == arr
                        && matches!(st[usize::from(key)], Some(h) if h.kind == Kind::Int)
                        && matches!(vals[usize::from(key)], Some(InnerVal::Base(d)) if (0..=1).contains(&d))
                    {
                        checked = true;
                    }
                    match op.step {
                        CalleeStep::Loop(Step::Constant(dst, Kind::Int, bits)) => {
                            let c = i64::from(bits as i32);
                            vals[usize::from(dst)] = (c.abs() <= 16).then_some(InnerVal::Const(c));
                        }
                        CalleeStep::Loop(Step::Move(dst, src)) => {
                            vals[usize::from(dst)] = vals[usize::from(src)];
                        }
                        CalleeStep::Loop(Step::Update(dst, src, delta)) => {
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
                        CalleeStep::Loop(Step::Binary(dst, lhs, rhs, Binary::Add)) => {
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
                        CalleeStep::Loop(Step::Binary(dst, lhs, rhs, Binary::Sub)) => {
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
                        CalleeStep::Loop(step) => {
                            let mut w = step.effects().1;
                            while w != 0 {
                                let r = w.trailing_zeros() as usize;
                                vals[r] = None;
                                w &= w - 1;
                            }
                        }
                        CalleeStep::GetArgument(dst, _) | CalleeStep::FromAccumulator(dst) => {
                            vals[usize::from(dst)] = None;
                        }
                        CalleeStep::SetAccumulator(_)
                        | CalleeStep::CheckReturn
                        | CalleeStep::Return => {}
                    }

                    for target in op.next.into_iter().chain(op.branch) {
                        if !(body_lo..=last).contains(&target) || !in_inner[target - header] {
                            continue;
                        }
                        if target == inner_iter_idx {
                            saw_backedge = true;
                            if vals[cand_reg] != Some(InnerVal::Base(1)) || !checked {
                                continue 'cand;
                            }
                            continue;
                        }
                        match &mut node_states[target - header] {
                            None => {
                                node_states[target - header] = Some((vals, checked));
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

    fn analyze_callee_outer_loop(
        &self,
        call: &InlinedCall,
        start: usize,
        entry: usize,
        last: usize,
    ) -> Option<CalleeOuterLoopPlan> {
        #[derive(Clone, Copy)]
        enum BoundExpr {
            Src(CalleeBoundSrc),
            Const(i64),
            SubSrc(CalleeBoundSrc, i64),
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum LatchSym {
            Iv,
            One,
            IvPlus1,
        }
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

        let header = start;
        if !matches!(self.mode, Mode::Fast { .. }) {
            return None;
        }
        let ops = &call.plan.operations;
        let len = last - start + 1;
        if len < 3 {
            return None;
        }
        let entry_state = call.states[entry]?;
        let mutated_mps = self.callee_mutated_props_in_range(call, start..=last);

        let mut all_writes = 0_u64;
        for op in &ops[start..=last] {
            match op.step {
                CalleeStep::Loop(step) => all_writes |= step.effects().1,
                CalleeStep::GetArgument(dst, _) | CalleeStep::FromAccumulator(dst) => {
                    all_writes |= bit(usize::from(dst));
                }
                CalleeStep::SetAccumulator(_) | CalleeStep::CheckReturn | CalleeStep::Return => {}
            }
        }

        let resolve_named_src =
            |st: &State, obj: u8, ic: u32, length: bool| -> Option<CalleeBoundSrc> {
                let Held {
                    kind: Kind::Object(object),
                    ..
                } = st[usize::from(obj)]?
                else {
                    return None;
                };
                if !length
                    && let Some(mp) = self.layout.mutable_prop_of(object, call.code_index, ic)
                {
                    let mp = usize::from(mp);
                    if (mutated_mps & (1_u64 << mp)) == 0 && self.mutable_vars[mp].1 == Kind::Int {
                        return Some(CalleeBoundSrc::MutProp(mp));
                    }
                    return None;
                }
                let inp = self.layout.find(Source::Named {
                    object,
                    code: call.code_index,
                    ic,
                    length,
                });
                (self.layout.inputs[inp].kind == Kind::Int && self.inputs[inp].is_some())
                    .then_some(CalleeBoundSrc::Input(inp))
            };

        let mut sym: [Option<BoundExpr>; MAX_REGISTERS] = [None; MAX_REGISTERS];
        let mut acc_sym: Option<BoundExpr> = None;
        for (reg, held) in entry_state.iter().enumerate() {
            if matches!(held, Some(h) if h.kind == Kind::Int) && (all_writes & bit(reg)) == 0 {
                sym[reg] = Some(BoundExpr::Src(CalleeBoundSrc::Reg(reg)));
            }
        }

        let mut cmp_match = None;
        for idx in entry..=last {
            let op = &ops[idx];
            let st = call.states[idx]?;
            if let CalleeStep::Loop(Step::Compare(
                iv,
                bound_reg,
                cc @ (IntCC::SignedGreaterThanOrEqual | IntCC::SignedGreaterThan),
            )) = op.step
                && let Some(exit_target) = op.branch
                && exit_target > last
                && op.next == Some(idx + 1)
            {
                cmp_match = Some((
                    idx,
                    exit_target,
                    usize::from(iv),
                    usize::from(bound_reg),
                    cc == IntCC::SignedGreaterThanOrEqual,
                ));
                break;
            }
            if call.cold_deopts[idx] || op.branch.is_some() || op.next != Some(idx + 1) {
                return None;
            }
            match op.step {
                CalleeStep::SetAccumulator(src) => {
                    acc_sym = sym[usize::from(src)];
                }
                CalleeStep::FromAccumulator(dst) => {
                    sym[usize::from(dst)] = acc_sym;
                }
                CalleeStep::GetArgument(dst, _) => {
                    sym[usize::from(dst)] = None;
                }
                CalleeStep::CheckReturn | CalleeStep::Return => return None,
                CalleeStep::Loop(Step::Constant(dst, Kind::Int, bits)) => {
                    sym[usize::from(dst)] = Some(BoundExpr::Const(i64::from(bits as i32)));
                }
                CalleeStep::Loop(Step::Move(dst, src)) => {
                    sym[usize::from(dst)] = sym[usize::from(src)];
                }
                CalleeStep::Loop(Step::Named(dst, obj, ic, length)) => {
                    sym[usize::from(dst)] =
                        resolve_named_src(&st, obj, ic, length).map(BoundExpr::Src);
                }
                CalleeStep::Loop(Step::Hoisted(dst, source)) => {
                    let inp = self.layout.invariant_input(source);
                    sym[usize::from(dst)] = inp.and_then(|input_idx| {
                        (self.layout.inputs[input_idx].kind == Kind::Int
                            && self.inputs[input_idx].is_some())
                        .then_some(BoundExpr::Src(CalleeBoundSrc::Input(input_idx)))
                    });
                }
                CalleeStep::Loop(Step::Binary(dst, lhs, rhs, Binary::Sub)) => {
                    sym[usize::from(dst)] = match (sym[usize::from(lhs)], sym[usize::from(rhs)]) {
                        (Some(BoundExpr::Src(src)), Some(BoundExpr::Const(c)))
                            if (0..=16).contains(&c) =>
                        {
                            Some(BoundExpr::SubSrc(src, c))
                        }
                        _ => None,
                    };
                }
                CalleeStep::Loop(step) => {
                    let mut w = step.effects().1;
                    while w != 0 {
                        let r = w.trailing_zeros() as usize;
                        sym[r] = None;
                        w &= w - 1;
                    }
                }
            }
        }

        let (cmp_idx, exit_target, iv, bound_reg, strict_lt) = cmp_match?;
        if !matches!(entry_state[iv], Some(h) if h.kind == Kind::Int) {
            return None;
        }
        if !call.states[start..=last]
            .iter()
            .flatten()
            .all(|st| st[iv].is_none_or(|h| h.kind == Kind::Int))
        {
            return None;
        }

        // Verify `iv` is written once in `start..=last`, in a straight-line latch
        // block returning to `entry` that increments `iv` by +1.
        let mut iv_write_idx = None;
        for idx in start..=last {
            let writes = match ops[idx].step {
                CalleeStep::Loop(step) => step.effects().1,
                CalleeStep::GetArgument(dst, _) | CalleeStep::FromAccumulator(dst) => {
                    bit(usize::from(dst))
                }
                CalleeStep::SetAccumulator(_) | CalleeStep::CheckReturn | CalleeStep::Return => 0,
            };
            if writes & bit(iv) != 0 {
                let in_valid_region = if start < entry {
                    idx < entry
                } else {
                    idx > cmp_idx
                };
                if !in_valid_region || iv_write_idx.is_some() {
                    return None;
                }
                iv_write_idx = Some(idx);
            }
        }
        let iv_write_idx = iv_write_idx?;
        let latch_range = if start < entry {
            start..entry
        } else {
            let suffix_to_header = (iv_write_idx..=last).all(|k| {
                let o = &ops[k];
                o.branch.is_none()
                    && if k == last {
                        o.next == Some(start)
                    } else {
                        o.next == Some(k + 1)
                    }
            });
            if !suffix_to_header {
                return None;
            }
            let mut tail_start = iv_write_idx;
            while tail_start > cmp_idx + 1 && (last + 1) - tail_start < 8 {
                let prev = &ops[tail_start - 1];
                if prev.branch.is_some() || prev.next != Some(tail_start) {
                    break;
                }
                let has_other_pred = (start..=last).any(|j| {
                    j + 1 != tail_start
                        && ops[j]
                            .next
                            .into_iter()
                            .chain(ops[j].branch)
                            .any(|t| t == tail_start)
                });
                if has_other_pred {
                    break;
                }
                tail_start -= 1;
            }
            tail_start..(last + 1)
        };

        let mut lsym: [Option<LatchSym>; MAX_REGISTERS] = [None; MAX_REGISTERS];
        let mut lacc_sym: Option<LatchSym> = None;
        lsym[iv] = Some(LatchSym::Iv);
        for op in &ops[latch_range] {
            match op.step {
                CalleeStep::SetAccumulator(src) => lacc_sym = lsym[usize::from(src)],
                CalleeStep::FromAccumulator(dst) => lsym[usize::from(dst)] = lacc_sym,
                CalleeStep::GetArgument(dst, _) => lsym[usize::from(dst)] = None,
                CalleeStep::CheckReturn | CalleeStep::Return => return None,
                CalleeStep::Loop(Step::Constant(dst, Kind::Int, 1)) => {
                    lsym[usize::from(dst)] = Some(LatchSym::One);
                }
                CalleeStep::Loop(Step::Move(dst, src)) => {
                    lsym[usize::from(dst)] = lsym[usize::from(src)];
                }
                CalleeStep::Loop(Step::Update(dst, src, 1)) => {
                    lsym[usize::from(dst)] = match lsym[usize::from(src)] {
                        Some(LatchSym::Iv) => Some(LatchSym::IvPlus1),
                        _ => None,
                    };
                }
                CalleeStep::Loop(Step::Binary(dst, lhs, rhs, Binary::Add)) => {
                    lsym[usize::from(dst)] = match (lsym[usize::from(lhs)], lsym[usize::from(rhs)])
                    {
                        (Some(LatchSym::Iv), Some(LatchSym::One))
                        | (Some(LatchSym::One), Some(LatchSym::Iv)) => Some(LatchSym::IvPlus1),
                        _ => None,
                    };
                }
                CalleeStep::Loop(step) => {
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
            return None;
        }

        let (bound_src, sub_const) = match sym[bound_reg] {
            Some(BoundExpr::Src(src)) => (src, 0_i64),
            Some(BoundExpr::SubSrc(src, c)) => (src, c),
            _ => return None,
        };
        let sub_eff = sub_const + i64::from(strict_lt);

        // Optional second loop-invariant `Step::Named` integer source (input or
        // non-mutated mutable property) used linearly in `Add`/`Sub` or `Push`.
        let aux_src = {
            let mut found = None;
            let mut named_src: [Option<CalleeBoundSrc>; MAX_REGISTERS] = [None; MAX_REGISTERS];
            for idx in (cmp_idx + 1)..=last {
                if call.cold_deopts[idx] {
                    continue;
                }
                let Some(st) = call.states[idx] else {
                    continue;
                };
                match ops[idx].step {
                    CalleeStep::Loop(Step::Named(dst, obj, ic, length)) => {
                        named_src[usize::from(dst)] =
                            resolve_named_src(&st, obj, ic, length).filter(|&src| src != bound_src);
                    }
                    CalleeStep::Loop(Step::Move(dst, src)) => {
                        named_src[usize::from(dst)] = named_src[usize::from(src)];
                    }
                    CalleeStep::Loop(Step::Binary(dst, lhs, rhs, Binary::Add | Binary::Sub)) => {
                        if let Some(src) =
                            named_src[usize::from(lhs)].or(named_src[usize::from(rhs)])
                        {
                            found = Some(src);
                            break;
                        }
                        named_src[usize::from(dst)] = None;
                    }
                    CalleeStep::Loop(Step::Push(reg)) => {
                        if let Some(src) = named_src[usize::from(reg)] {
                            found = Some(src);
                            break;
                        }
                    }
                    CalleeStep::Loop(step) => {
                        let mut w = step.effects().1;
                        while w != 0 {
                            let r = w.trailing_zeros() as usize;
                            named_src[r] = None;
                            w &= w - 1;
                        }
                    }
                    CalleeStep::GetArgument(dst, _) | CalleeStep::FromAccumulator(dst) => {
                        named_src[usize::from(dst)] = None;
                    }
                    CalleeStep::SetAccumulator(_)
                    | CalleeStep::CheckReturn
                    | CalleeStep::Return => {}
                }
            }
            found
        };

        // Forward dataflow over `(cmp_idx + 1)..=last`.
        let mut states: Vec<Option<(LinRegs, LinOps, Option<LinExpr>)>> = vec![None; len];
        let mut init_regs: LinRegs = [None; MAX_REGISTERS];
        init_regs[iv] = Some(LinExpr {
            iv: 1,
            bound: 0,
            aux: 0,
            off: 0,
        });
        if let CalleeBoundSrc::Reg(reg) = bound_src {
            init_regs[reg] = Some(LinExpr {
                iv: 0,
                bound: 1,
                aux: 0,
                off: 0,
            });
        }
        states[cmp_idx + 1 - header] = Some((init_regs, LinOps::new(), None));

        let mut aux_used_in_arith = false;
        let mut changed = true;
        while changed {
            changed = false;
            for idx in (cmp_idx + 1)..=last {
                let Some((mut lregs, mut lops, mut lacc)) = states[idx - header].clone() else {
                    continue;
                };
                if call.cold_deopts[idx] {
                    continue;
                }
                let Some(st) = call.states[idx] else {
                    continue;
                };
                let op = &ops[idx];
                match op.step {
                    CalleeStep::SetAccumulator(src) => {
                        lacc = lregs[usize::from(src)];
                    }
                    CalleeStep::FromAccumulator(dst) => {
                        lregs[usize::from(dst)] = lacc;
                    }
                    CalleeStep::GetArgument(dst, _) => {
                        lregs[usize::from(dst)] = None;
                    }
                    CalleeStep::CheckReturn | CalleeStep::Return => {}
                    CalleeStep::Loop(Step::Constant(dst, Kind::Int, bits)) => {
                        let c = i64::from(bits as i32);
                        lregs[usize::from(dst)] = (c.abs() <= 64).then_some(LinExpr {
                            iv: 0,
                            bound: 0,
                            aux: 0,
                            off: c,
                        });
                    }
                    CalleeStep::Loop(Step::Move(dst, src)) => {
                        lregs[usize::from(dst)] = lregs[usize::from(src)];
                    }
                    CalleeStep::Loop(Step::Named(dst, obj, ic, length)) => {
                        lregs[usize::from(dst)] =
                            resolve_named_src(&st, obj, ic, length).and_then(|src| {
                                if src == bound_src {
                                    Some(LinExpr {
                                        iv: 0,
                                        bound: 1,
                                        aux: 0,
                                        off: 0,
                                    })
                                } else if aux_src == Some(src) {
                                    Some(LinExpr {
                                        iv: 0,
                                        bound: 0,
                                        aux: 1,
                                        off: 0,
                                    })
                                } else {
                                    None
                                }
                            });
                    }
                    CalleeStep::Loop(Step::Hoisted(dst, source)) => {
                        let inp = self.layout.invariant_input(source);
                        lregs[usize::from(dst)] = inp.and_then(|i| {
                            let src = CalleeBoundSrc::Input(i);
                            if src == bound_src {
                                Some(LinExpr {
                                    iv: 0,
                                    bound: 1,
                                    aux: 0,
                                    off: 0,
                                })
                            } else if aux_src == Some(src) {
                                Some(LinExpr {
                                    iv: 0,
                                    bound: 0,
                                    aux: 1,
                                    off: 0,
                                })
                            } else {
                                None
                            }
                        });
                    }
                    CalleeStep::Loop(Step::Binary(dst, lhs, rhs, Binary::Add)) => {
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
                    CalleeStep::Loop(Step::Binary(dst, lhs, rhs, Binary::Sub)) => {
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
                    CalleeStep::Loop(Step::Binary(dst, lhs, rhs, Binary::Mul)) => {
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
                    CalleeStep::Loop(Step::Update(dst, src, delta)) => {
                        lregs[usize::from(dst)] =
                            lregs[usize::from(src)].and_then(|e| e.add_const(i64::from(delta)));
                    }
                    CalleeStep::Loop(Step::Push(reg)) => {
                        if !lops.is_full() {
                            lops.push(lregs[usize::from(reg)]);
                        }
                    }
                    CalleeStep::Loop(Step::Pop(dst)) => {
                        let popped = lops.pop().flatten();
                        if let Some(d) = dst {
                            lregs[usize::from(d)] = popped;
                        }
                    }
                    CalleeStep::Loop(Step::Call(argc)) => {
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
                    CalleeStep::Loop(step) => {
                        let mut w = step.effects().1;
                        while w != 0 {
                            let r = w.trailing_zeros() as usize;
                            lregs[r] = None;
                            w &= w - 1;
                        }
                    }
                }

                for target in op.next.into_iter().chain(op.branch) {
                    if target <= cmp_idx || target > last {
                        continue;
                    }
                    match &mut states[target - header] {
                        None => {
                            states[target - header] = Some((lregs, lops.clone(), lacc));
                            changed = true;
                        }
                        Some((dst_regs, dst_ops, dst_acc)) => {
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
                            if *dst_acc != lacc && dst_acc.is_some() {
                                *dst_acc = None;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }

        let mut array_reqs: Vec<Vec<(i64, i64, i64)>> = vec![Vec::new(); self.layout.arrays.len()];
        let mut aux_used = aux_used_in_arith;
        let mut add_req = |arr: usize, b_mult: i64, a_mult: i64, adj: i64| {
            let reqs = &mut array_reqs[arr];
            if reqs.iter().any(|&(mb, ma, a)| {
                mb >= b_mult && ma >= a_mult && (mb - b_mult) * sub_eff + a >= adj
            }) {
                return;
            }
            reqs.retain(|&(mb, ma, a)| {
                !(b_mult >= mb && a_mult >= ma && (b_mult - mb) * sub_eff + adj >= a)
            });
            reqs.push((b_mult, a_mult, adj));
        };

        let mut proven_ops = vec![false; len];
        for idx in (cmp_idx + 1)..=last {
            let Some((ref lregs, _, _)) = states[idx - header] else {
                continue;
            };
            let Some(st) = call.states[idx] else {
                continue;
            };
            let CalleeStep::Loop(Step::Load(_, obj, key, _) | Step::Store(obj, key, _)) =
                ops[idx].step
            else {
                continue;
            };
            if !matches!(st[usize::from(key)], Some(h) if h.kind == Kind::Int) {
                continue;
            }
            let (arr, _) = self.layout.element_of(&st, obj);
            if self.layout.arrays[arr].is_boxed() {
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
                proven_ops[idx - header] = true;
            }
        }

        // Analyze nested inlined calls inside `header..=last`.
        let mut nested_proven_spans: FxHashMap<usize, u64> = FxHashMap::default();
        let mut nested_proven_positive: FxHashMap<usize, bool> = FxHashMap::default();
        let mut all_calls_bounded = true;
        let mut inlined_calls_in_loop = 0_usize;
        let mut call_trips_bound_sum = 0_i64;
        let mut call_trips_aux_sum = 0_i64;
        let mut call_trips_const_sum = 0_i64;
        let mut hoisted_call_exprs: Vec<(usize, i64, i64, i64, i64)> = Vec::new();

        for idx in header..=last {
            if !matches!(ops[idx].step, CalleeStep::Loop(Step::Call(_))) {
                continue;
            }
            let Some(nested) = call.nested_calls.get(&idx) else {
                all_calls_bounded = false;
                continue;
            };
            let inner = match nested {
                CalleeCall::Inlined(inner) => inner,
                CalleeCall::MathMax
                | CalleeCall::MathMin
                | CalleeCall::MathFloor
                | CalleeCall::StringCharCodeAt(_) => continue,
                CalleeCall::Deopt => {
                    all_calls_bounded = false;
                    continue;
                }
            };
            inlined_calls_in_loop += 1;
            if idx <= cmp_idx || !inner.nested_calls.is_empty() {
                all_calls_bounded = false;
                continue;
            }
            let Some((_, ref lops, _)) = states[idx - header] else {
                all_calls_bounded = false;
                continue;
            };
            let arg_count = usize::from(inner.argc);
            if lops.len() < arg_count + 2 {
                all_calls_bounded = false;
                continue;
            }
            let base = lops.len() - (arg_count + 2);
            let (inner_first_loop, _, _) = Self::compute_callee_reg_analysis(inner);
            let Some((bounds, _)) = Bounds::for_callee(inner, inner_first_loop, self.layout) else {
                all_calls_bounded = false;
                continue;
            };
            let zero_trip_ok = bounds.before_test_pure
                && bounds.exit_target.is_some_and(|target| {
                    bounds.before_test_writes & inner.plan.operations[target].live == 0
                });
            let straight_preheader = (0..inner_first_loop).all(|ci| {
                let cop = &inner.plan.operations[ci];
                cop.branch.is_none() && cop.next == Some(ci + 1)
            });
            if !straight_preheader {
                all_calls_bounded = false;
                continue;
            }
            let mut cregs: LinRegs = [None; MAX_REGISTERS];
            let mut cacc: Option<LinExpr> = None;
            for ci in 0..inner_first_loop {
                let cop = &inner.plan.operations[ci];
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
                        let src = CalleeBoundSrc::Input(usize::from(i));
                        if src == bound_src {
                            Some(LinExpr {
                                iv: 0,
                                bound: 1,
                                aux: 0,
                                off: 0,
                            })
                        } else if aux_src == Some(src) {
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
                    Base::MutableProp(mp) => {
                        let src = CalleeBoundSrc::MutProp(usize::from(mp));
                        if src == bound_src {
                            Some(LinExpr {
                                iv: 0,
                                bound: 1,
                                aux: 0,
                                off: 0,
                            })
                        } else if aux_src == Some(src) {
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
                nested_proven_positive.insert(idx, true);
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
                if bounds.wide_mac.is_some()
                    && t.min_at(sub_eff).is_some_and(|m| m >= 0)
                    && inner
                        .plan
                        .operations
                        .iter()
                        .filter(|op| matches!(op.step, CalleeStep::Loop(Step::Iteration)))
                        .count()
                        == 1
                {
                    if t.aux != 0 {
                        aux_used = true;
                    }
                    hoisted_call_exprs.push((idx, t.iv, t.bound, t.aux, t.off));
                }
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
                if self.layout.arrays[arr].is_boxed() {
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
                nested_proven_spans.insert(idx, mask);
            }
        }

        aux_used |= array_reqs.iter().flatten().any(|&(_, ma, _)| ma != 0);

        let iter_indices: ArrayVec<usize, 4> = (entry..=last)
            .filter(|&i| matches!(ops[i].step, CalleeStep::Loop(Step::Iteration)))
            .take(4)
            .collect();
        let inner_bound_arr = if iter_indices.len() == 2 && iter_indices[1] > cmp_idx {
            self.find_callee_bounded_inner_while_array(
                call,
                entry,
                last,
                cmp_idx,
                iter_indices[0],
                iter_indices[1],
            )
        } else {
            None
        };
        let iter_budget_ok = iter_indices.len() == 1 || inner_bound_arr.is_some();
        let preempt = if iter_budget_ok
            && all_calls_bounded
            && inlined_calls_in_loop > 0
            && call_trips_bound_sum + call_trips_aux_sum <= 4
        {
            let header_iter = iter_indices[0] < cmp_idx;
            let hoisted_iters = if hoisted_call_exprs.len() == inlined_calls_in_loop {
                let single_exit = (start..=last).all(|idx| {
                    idx == cmp_idx
                        || ops[idx]
                            .next
                            .into_iter()
                            .chain(ops[idx].branch)
                            .all(|t| (start..=last).contains(&t))
                });
                let single_backedge = (entry..=last).all(|idx| {
                    idx == last || (ops[idx].next != Some(start) && ops[idx].branch != Some(start))
                });
                if single_exit && single_backedge {
                    let body_end = if start < entry {
                        last + 1
                    } else {
                        iv_write_idx
                    };
                    let mut prefix_end = cmp_idx;
                    let mut prefix_calls = 0_usize;
                    let mut cur = cmp_idx + 1;
                    while cur < body_end {
                        let has_other_pred = (start..=last).any(|j| {
                            j + 1 != cur
                                && ops[j]
                                    .next
                                    .into_iter()
                                    .chain(ops[j].branch)
                                    .any(|t| t == cur)
                        });
                        if has_other_pred {
                            break;
                        }
                        if matches!(call.nested_calls.get(&cur), Some(CalleeCall::Inlined(_))) {
                            prefix_calls += 1;
                        }
                        prefix_end = cur;
                        let cop = &ops[cur];
                        if cop.branch.is_some() || cop.next != Some(cur + 1) {
                            break;
                        }
                        cur += 1;
                    }
                    let outer_iter_idx = iter_indices[0];
                    let outer_iter_uncond = outer_iter_idx < cmp_idx
                        || (cmp_idx + 1..=prefix_end).contains(&outer_iter_idx)
                        || (start == entry && (iv_write_idx..=last).contains(&outer_iter_idx));
                    if prefix_calls == inlined_calls_in_loop && outer_iter_uncond {
                        hoisted_call_exprs.sort_unstable_by_key(|&(idx, ..)| idx);
                        let (mut sum_iv, mut sum_bound, mut sum_aux, mut sum_off) = (0, 0, 0, 0);
                        for &(_, c_iv, c_b, c_a, c_off) in &hoisted_call_exprs {
                            sum_iv += c_iv;
                            sum_bound += c_b;
                            sum_aux += c_a;
                            sum_off += c_off;
                        }
                        Some(CalleeHoistedItersPlan {
                            outer_iter_idx,
                            inner_iter_idx: inner_bound_arr.map(|_| iter_indices[1]),
                            calls: hoisted_call_exprs,
                            sum_iv,
                            sum_bound,
                            sum_aux,
                            sum_off,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            Some(CalleePreemptPlan {
                call_trips_bound_sum,
                call_trips_aux_sum,
                call_trips_const_sum,
                inner_bound_arr,
                header_iter,
                hoisted_iters,
            })
        } else {
            None
        };

        let useful = proven_ops.iter().any(|&p| p)
            || !nested_proven_spans.is_empty()
            || !nested_proven_positive.is_empty()
            || preempt.is_some();
        useful.then_some(CalleeOuterLoopPlan {
            start,
            entry,
            last,
            cmp_idx,
            exit_target,
            iv,
            iv_write_idx,
            bound_src,
            sub_const,
            strict_lt,
            aux_src,
            aux_used,
            array_reqs,
            proven_ops,
            nested_proven_spans,
            nested_proven_positive,
            preempt,
        })
    }

    fn emit_hoisted_callee_outer_loop(
        &mut self,
        call: &'a InlinedCall,
        plan: CalleeOuterLoopPlan,
        callee_blocks: &[Option<Block>],
        return_block: Block,
        unsealed_callee: &mut Vec<Block>,
    ) {
        const MAX_SAFE: i64 = 0x1fff_fffe;
        let start = plan.start;
        let header = plan.entry;
        let last = plan.last;
        let exit_target = plan.exit_target;

        // Every block in `0..start` has received all its predecessors because no op in
        // `start..` jumps to `< start`; seal them now so `use_var` at `preheader`
        // resolves directly to dominating SSA values.
        for blk in callee_blocks[..start].iter().copied().flatten() {
            if let Some(pos) = unsealed_callee.iter().position(|&b| b == blk) {
                self.builder.seal_block(blk);
                unsealed_callee.swap_remove(pos);
            }
        }

        let preheader = callee_blocks[header].expect("callee outer loop header");
        self.builder.switch_to_block(preheader);
        self.builder.seal_block(preheader);
        unsealed_callee.retain(|&b| b != preheader);
        self.clear_block_cache();
        self.pending_dirty = None;

        let header_state = call.states[header].expect("callee outer header state");
        let header_acc = call.acc_states[header].expect("callee outer header acc");
        let header_ops = call.operand_states[header]
            .clone()
            .expect("callee outer header operands");

        let fail_block = self.builder.create_block();
        self.builder.set_cold_block(fail_block);
        let preempt_block =
            (!self.outer_preemption_budgeted && plan.preempt.is_some()).then(|| {
                let b = self.builder.create_block();
                self.builder.set_cold_block(b);
                b
            });

        let load_src = |this: &mut Self, src: CalleeBoundSrc| -> Value {
            match src {
                CalleeBoundSrc::Input(inp) => this.inputs[inp].expect("callee bound int input"),
                CalleeBoundSrc::Reg(reg) => this.get(reg, Kind::Int).expect("callee bound int reg"),
                CalleeBoundSrc::MutProp(mp) => {
                    let (var, _) = this.mutable_vars[mp];
                    let raw = this.builder.use_var(var);
                    this.builder.func.dfg.resolve_aliases(raw)
                }
            }
        };

        let iv_init = self.get(plan.iv, Kind::Int).expect("callee outer iv int");
        let bound_val = load_src(self, plan.bound_src);

        let iv_bad = self
            .builder
            .ins()
            .icmp_imm(IntCC::UnsignedGreaterThan, iv_init, MAX_SAFE);
        let bound_bad =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThan, bound_val, MAX_SAFE);
        let any_bad = self.builder.ins().bor(iv_bad, bound_bad);
        self.guard_fast(any_bad, fail_block);

        let safe_iv_range = IntRange {
            min: 0,
            max: MAX_SAFE + 1,
        };
        let safe_bound_range = IntRange {
            min: 0,
            max: MAX_SAFE,
        };

        let aux_val_and_64 = if plan.aux_used
            && let Some(aux_src) = plan.aux_src
        {
            let aux_val = load_src(self, aux_src);
            let aux_bad =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThan, aux_val, MAX_SAFE);
            self.guard_fast(aux_bad, fail_block);
            let aux_64 = self.builder.ins().sextend(types::I64, aux_val);
            Some((aux_src, aux_val, aux_64))
        } else {
            None
        };

        let bound_64 = self.builder.ins().sextend(types::I64, bound_val);
        let iv_init_64 = self.builder.ins().sextend(types::I64, iv_init);
        let upper_64 = if plan.sub_const == 0 {
            bound_64
        } else {
            self.builder.ins().iadd_imm(bound_64, -plan.sub_const)
        };
        let runs_cc = if plan.strict_lt {
            IntCC::SignedLessThan
        } else {
            IntCC::SignedLessThanOrEqual
        };
        let runs = self.builder.ins().icmp(runs_cc, iv_init_64, upper_64);

        let mut any_array_oob: Option<Value> = None;
        for (arr, reqs) in plan.array_reqs.iter().enumerate() {
            if reqs.is_empty() {
                continue;
            }
            let (_, arr_len) = self.view(arr);
            for &(b_mult, a_mult, adj) in reqs {
                let mut max_idx = match b_mult {
                    0 => None,
                    1 => Some(bound_64),
                    2 => Some(self.builder.ins().ishl_imm(bound_64, 1)),
                    _ => unreachable!("b_mult checked in 0..=2"),
                };
                if a_mult > 0 {
                    let aux_64 = aux_val_and_64.expect("aux_64 when a_mult > 0").2;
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
            self.guard_fast(bad, fail_block);
        }

        let saved_budgeted = self.outer_preemption_budgeted;
        let mut active_hoisted_iters: Option<CalleeHoistedIters> = None;
        if let Some(ref preempt_plan) = plan.preempt
            && !self.outer_preemption_budgeted
        {
            if preempt_plan.call_trips_bound_sum > 0
                || preempt_plan.call_trips_aux_sum > 0
                || preempt_plan.inner_bound_arr.is_some()
            {
                let huge_b =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::UnsignedGreaterThan, bound_val, 0x0010_0000);
                let bad_huge = self.builder.ins().band(runs, huge_b);
                self.guard_fast(bad_huge, fail_block);
            }
            if preempt_plan.call_trips_aux_sum > 0 {
                let aux_val = aux_val_and_64
                    .expect("aux_val when call_trips_aux_sum > 0")
                    .1;
                let huge_a =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::UnsignedGreaterThan, aux_val, 0x0010_0000);
                let bad_huge = self.builder.ins().band(runs, huge_a);
                self.guard_fast(bad_huge, fail_block);
            }
            if let Some(inner_arr) = preempt_plan.inner_bound_arr {
                let inner_len = self.view(inner_arr).1;
                let huge_inner =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::UnsignedGreaterThan, inner_len, 0x0010_0000);
                let bad_huge = self.builder.ins().band(runs, huge_inner);
                self.guard_fast(bad_huge, fail_block);
            }

            let raw_outer_trips = self.builder.ins().isub(upper_64, iv_init_64);
            let outer_trips = if plan.strict_lt {
                raw_outer_trips
            } else {
                self.builder.ins().iadd_imm(raw_outer_trips, 1)
            };
            let const_per_iter = 1
                + preempt_plan.call_trips_const_sum
                + if preempt_plan.inner_bound_arr.is_some() {
                    2
                } else {
                    0
                };
            let mut per_iter = self.builder.ins().iconst(types::I64, const_per_iter);
            if preempt_plan.call_trips_bound_sum > 0 {
                let scaled = match preempt_plan.call_trips_bound_sum {
                    1 => bound_64,
                    2 => self.builder.ins().ishl_imm(bound_64, 1),
                    k => self.builder.ins().imul_imm(bound_64, k),
                };
                per_iter = self.builder.ins().iadd(per_iter, scaled);
            }
            if preempt_plan.call_trips_aux_sum > 0 {
                let aux_64 = aux_val_and_64
                    .expect("aux_64 when call_trips_aux_sum > 0")
                    .2;
                let scaled = match preempt_plan.call_trips_aux_sum {
                    1 => aux_64,
                    2 => self.builder.ins().ishl_imm(aux_64, 1),
                    k => self.builder.ins().imul_imm(aux_64, k),
                };
                per_iter = self.builder.ins().iadd(per_iter, scaled);
            }
            if let Some(inner_arr) = preempt_plan.inner_bound_arr {
                let inner_len = self.view(inner_arr).1;
                per_iter = self.builder.ins().iadd(per_iter, inner_len);
            }
            let raw_needed = self.builder.ins().imul(outer_trips, per_iter);
            let zero64 = self.builder.ins().iconst(types::I64, 0);
            let base_needed = self.builder.ins().select(runs, raw_needed, zero64);
            let needed = if preempt_plan.header_iter {
                self.builder.ins().iadd_imm(base_needed, 1)
            } else {
                base_needed
            };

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
            let on_preempt = preempt_block.expect("callee preempt block");
            let new_limit = self
                .emit_fast_preemption_refill(remaining, on_preempt)
                .expect("fast mode refill");
            let still_too_big =
                self.builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, needed, new_limit);
            self.builder
                .ins()
                .brif(still_too_big, fail_block, &[], after_preempt, &[]);

            self.builder.seal_block(after_preempt);
            self.builder.switch_to_block(after_preempt);
            self.outer_preemption_budgeted = true;

            if let Some(hp) = &preempt_plan.hoisted_iters
                && self.outer_hoisted_iters.is_none()
                && self.callee_hoisted_iters.is_none()
            {
                let clamped_outer_trips = self.builder.ins().select(runs, outer_trips, zero64);
                let carry_iters = hp.inner_iter_idx.map(|_| {
                    let var = self.builder.declare_var(types::I64);
                    self.builder.def_var(var, zero64);
                    var
                });
                active_hoisted_iters = Some(CalleeHoistedIters {
                    depth: self.callee_stack.len() - 1,
                    iv: plan.iv,
                    iv_init_64,
                    bound_64,
                    aux_64: aux_val_and_64.map(|(_, _, a64)| a64),
                    outer_trips: clamped_outer_trips,
                    start,
                    entry: header,
                    cmp_idx: plan.cmp_idx,
                    iv_write_idx: plan.iv_write_idx,
                    outer_iter_idx: hp.outer_iter_idx,
                    inner_iter_idx: hp.inner_iter_idx,
                    carry_iters,
                    calls: hp.calls.clone(),
                    sum_iv: hp.sum_iv,
                    sum_bound: hp.sum_bound,
                    sum_aux: hp.sum_aux,
                    sum_off: hp.sum_off,
                });
            }
        }

        let mut guarded = callee_blocks.to_vec();
        for block in guarded[start..=last].iter_mut().flatten() {
            *block = self.builder.create_block();
            unsealed_callee.push(*block);
        }
        let exit_acct_block = active_hoisted_iters.as_ref().map(|_| {
            let blk = self.builder.create_block();
            unsealed_callee.push(blk);
            guarded[exit_target] = Some(blk);
            blk
        });
        self.builder
            .ins()
            .jump(guarded[header].expect("guarded callee outer header"), &[]);

        // Emit cold deopt blocks BEFORE activating `callee_hoisted_iters` so preheader
        // bailouts do not subtract any loop iterations.
        self.builder.seal_block(fail_block);
        self.builder.switch_to_block(fail_block);
        {
            let callee = self.callee_mut().expect("active callee");
            callee.current_ci = header;
            callee.current_acc = header_acc;
        }
        self.deopt_callee(header, &header_state, &header_ops, Failure::Other);

        if let Some(preempt_block) = preempt_block {
            self.builder.seal_block(preempt_block);
            self.builder.switch_to_block(preempt_block);
            {
                let callee = self.callee_mut().expect("active callee");
                callee.current_ci = header;
                callee.current_acc = header_acc;
            }
            self.deopt_callee(header, &header_state, &header_ops, Failure::Preempt);
        }

        // Install scoped loop proofs, ranges, and hoisted iteration accounting.
        let saved_proven = std::mem::replace(&mut self.proven, plan.proven_ops);
        let saved_proven_start = std::mem::replace(&mut self.proven_start, start);
        {
            let callee = self.callee_mut().expect("active callee");
            callee.loop_reg_ranges[plan.iv] = Some(safe_iv_range);
            let mut record_src = |src: CalleeBoundSrc, val: Value, range: IntRange| {
                match src {
                    CalleeBoundSrc::Input(_) => {}
                    CalleeBoundSrc::Reg(reg) => {
                        callee.loop_reg_ranges[reg] = Some(range);
                    }
                    CalleeBoundSrc::MutProp(mp) => {
                        callee.loop_mut_prop_ranges[mp] = Some(range);
                    }
                }
                if !callee.loop_val_ranges.is_full() {
                    callee.loop_val_ranges.push((val, range));
                }
            };
            record_src(plan.bound_src, bound_val, safe_bound_range);
            if let Some((aux_src, aux_val, _)) = aux_val_and_64 {
                record_src(aux_src, aux_val, safe_bound_range);
            }
            callee.nested_proven_spans = plan.nested_proven_spans;
            callee.nested_proven_positive = plan.nested_proven_positive;
            callee.callee_blocks.clone_from(&guarded);
        }
        self.callee_hoisted_iters.clone_from(&active_hoisted_iters);

        self.callee_body(
            call,
            &guarded,
            start..last + 1,
            return_block,
            Some(exit_target),
            unsealed_callee,
        );

        // Seal all guarded loop blocks now that the entire loop body has been emitted.
        for blk in guarded[start..=last].iter().copied().flatten() {
            if let Some(pos) = unsealed_callee.iter().position(|&b| b == blk) {
                self.builder.seal_block(blk);
                unsealed_callee.swap_remove(pos);
            }
        }

        // Restore scoped state before emitting the exit accounting block.
        self.proven = saved_proven;
        self.proven_start = saved_proven_start;
        self.outer_preemption_budgeted = saved_budgeted;
        self.callee_hoisted_iters = None;
        {
            let callee = self.callee_mut().expect("active callee");
            callee.loop_reg_ranges = [None; MAX_REGISTERS];
            callee.loop_val_ranges.clear();
            callee.loop_mut_prop_ranges = [None; MAX_MUTABLE_SLOTS];
            callee.nested_proven_spans.clear();
            callee.nested_proven_positive.clear();
            callee.callee_blocks.clone_from_slice(callee_blocks);
        }

        if let (Some(hoisted), Some(acct_blk)) = (active_hoisted_iters, exit_acct_block) {
            if let Some(pos) = unsealed_callee.iter().position(|&b| b == acct_blk) {
                self.builder.seal_block(acct_blk);
                unsealed_callee.swap_remove(pos);
            }
            self.builder.switch_to_block(acct_blk);
            let total_iters = self.compute_callee_hoisted_iters(&hoisted, None);
            let rem = self.builder.use_var(self.remaining);
            let updated = self.builder.ins().isub(rem, total_iters);
            self.builder.def_var(self.remaining, updated);
            let target_blk = callee_blocks[exit_target].expect("callee outer loop exit block");
            self.builder.ins().jump(target_blk, &[]);
        }
    }

    fn emit_limb_clean_scan(
        &mut self,
        data: Value,
        len: Value,
        max_len: i64,
        high_mask64: i64,
        fail_target: Block,
        next_arr: Block,
    ) {
        let too_big = self
            .builder
            .ins()
            .icmp_imm(IntCC::UnsignedGreaterThan, len, max_len);
        self.guard_fast(too_big, fail_target);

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
            .brif(dirty_bits, fail_target, &[], next_arr, &[]);
    }

    fn collect_wide_mac_inlined(
        layout: &Layout,
        call: &InlinedCall,
        mac_shift: &mut Option<u8>,
        mac_arrays: &mut Vec<usize>,
        stored_int_arrays: &mut Vec<usize>,
    ) -> bool {
        let (first_loop_header, _, _) = Self::compute_callee_reg_analysis(call);
        let qualified =
            Bounds::for_callee(call, first_loop_header, layout).and_then(|(bounds, _)| {
                let zero_trip_ok = bounds.before_test_pure
                    && bounds.exit_target.is_some_and(|target| {
                        bounds.before_test_writes & call.plan.operations[target].live == 0
                    });
                if zero_trip_ok { bounds.wide_mac } else { None }
            });
        if let Some(mac) = qualified {
            if !(1..=15).contains(&mac.shift) {
                return false;
            }
            if let Some(prev) = *mac_shift
                && prev != mac.shift
            {
                return false;
            }
            *mac_shift = Some(mac.shift);
            mac_arrays.push(mac.src_array);
            mac_arrays.push(mac.dst_array);
        } else {
            for (ci, op) in call.plan.operations.iter().enumerate() {
                if let CalleeStep::Loop(Step::Store(object, _, _)) = op.step
                    && let Some(state) = call.states[ci]
                {
                    let (array, kind) = layout.element_of(&state, object);
                    if kind == Kind::Int {
                        stored_int_arrays.push(array);
                    }
                }
            }
        }
        for nested in call.nested_calls.values() {
            if let CalleeCall::Inlined(nested_call) = nested
                && !Self::collect_wide_mac_inlined(
                    layout,
                    nested_call,
                    mac_shift,
                    mac_arrays,
                    stored_int_arrays,
                )
            {
                return false;
            }
        }
        true
    }

    fn init_wide_mac_dirty(&mut self, miss: Block) {
        if !matches!(self.mode, Mode::Fast { .. }) || self.layout.inlined_calls.is_empty() {
            return;
        }
        let mut mac_shift: Option<u8> = None;
        let mut mac_arrays: Vec<usize> = Vec::new();
        let mut stored_int_arrays: Vec<usize> = Vec::new();
        for call in self.layout.inlined_calls.values() {
            if !Self::collect_wide_mac_inlined(
                self.layout,
                call,
                &mut mac_shift,
                &mut mac_arrays,
                &mut stored_int_arrays,
            ) {
                return;
            }
        }
        let Some(shift) = mac_shift else {
            return;
        };

        mac_arrays.sort_unstable();
        mac_arrays.dedup();
        if mac_arrays.is_empty() {
            return;
        }
        for array in stored_int_arrays {
            if !mac_arrays.contains(&array) {
                return;
            }
        }
        let ops_len = self.layout.ops_len();
        for (node, state) in self.layout.states.iter().enumerate() {
            let op = &self.site.operations[node % ops_len];
            if let Step::Store(object, _, _) = op.step
                && let Some(state) = *state
            {
                let (array, kind) = self.layout.element_of(&state, object);
                if kind == Kind::Int && !mac_arrays.contains(&array) {
                    return;
                }
            }
        }

        let full_mask32 = (1_u64 << (2 * u32::from(shift))) - 1;
        let high_mask32 = u64::from(u32::MAX) ^ full_mask32;
        let high_mask64 = (high_mask32 | (high_mask32 << 32)) as i64;

        let mut ro_mac_arrays: Vec<usize> = Vec::new();
        let mut mutable_mac_arrays: Vec<usize> = Vec::new();
        for arr_idx in mac_arrays {
            if (self.non_aliased_ro & (1_u64 << arr_idx)) != 0 {
                ro_mac_arrays.push(arr_idx);
            } else {
                mutable_mac_arrays.push(arr_idx);
            }
        }
        // Also guard non-aliased read-only `Kind::Int` arrays loaded in the outer
        // loop (e.g. multiplier limb arrays like `b[i]` in `bnpMultiplyTo`) clean
        // at entry so their loads carry `[0, full_mask]` ranges.
        for (node, state) in self.layout.states.iter().enumerate() {
            let op = &self.site.operations[node % ops_len];
            if let Step::Load(_, object, _, _) = op.step
                && let Some(state) = *state
            {
                let (arr_idx, kind) = self.layout.element_of(&state, object);
                if kind == Kind::Int
                    && self.layout.arrays[arr_idx].has_native_lanes()
                    && (self.non_aliased_ro & (1_u64 << arr_idx)) != 0
                    && !ro_mac_arrays.contains(&arr_idx)
                {
                    ro_mac_arrays.push(arr_idx);
                }
            }
        }

        let mut scanned_datas: Vec<Value> =
            Vec::with_capacity(ro_mac_arrays.len() + mutable_mac_arrays.len());

        // Read-only non-aliased limb arrays are guarded clean -> `miss` once at
        // entry, giving unconditional `[0, full_mask]` ranges throughout the loop.
        for arr_idx in ro_mac_arrays {
            let (data, len) = self.views[arr_idx];
            let next_arr = self.builder.create_block();
            for &prev_data in &scanned_datas {
                let same = self.builder.ins().icmp(IntCC::Equal, data, prev_data);
                self.guard_fast(same, next_arr);
            }
            self.emit_limb_clean_scan(data, len, 4096, high_mask64, miss, next_arr);
            self.builder.seal_block(next_arr);
            self.builder.switch_to_block(next_arr);
            scanned_datas.push(data);
            self.clean_ro_arrays |= 1_u64 << arr_idx;
        }

        // Mutable MAC arrays are also guarded clean -> `miss` once at entry so
        // `dirty_var` starts at constant `0`, allowing Cranelift to constant-fold
        // and dead-code-eliminate the slow checked `WideMac` path whenever every
        // outer-loop store is proven clean.
        let dirty_var = self.builder.declare_var(types::I32);
        let zero32 = self.builder.ins().iconst(types::I32, 0);
        self.builder.def_var(dirty_var, zero32);

        let mut rw_mask = 0_u64;
        for arr_idx in mutable_mac_arrays {
            rw_mask |= 1_u64 << arr_idx;
            let (data, len) = self.views[arr_idx];
            let next_arr = self.builder.create_block();
            for &prev_data in &scanned_datas {
                let same = self.builder.ins().icmp(IntCC::Equal, data, prev_data);
                self.guard_fast(same, next_arr);
            }
            self.emit_limb_clean_scan(data, len, 4096, high_mask64, miss, next_arr);
            self.builder.seal_block(next_arr);
            self.builder.switch_to_block(next_arr);
            scanned_datas.push(data);
        }

        self.wide_mac_dirty = Some(WideMacDirty {
            var: dirty_var,
            shift,
            arrays_mask: rw_mask,
        });
    }

    fn affine_base(&mut self, base: Base) -> Value {
        let value = match base {
            Base::Zero => return self.builder.ins().iconst(types::I64, 0),
            Base::Register(register) => self.get(usize::from(register), Kind::Int),
            Base::Input(index) => self.inputs[usize::from(index)],
            Base::MutableProp(prop) => {
                let (var, _) = self.mutable_vars[usize::from(prop)];
                let raw = self.builder.use_var(var);
                Some(self.builder.func.dfg.resolve_aliases(raw))
            }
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
                if let Some(callee) = self.callee() {
                    if let Some(range) = callee.loop_reg_ranges[usize::from(register)]
                        .or(callee.pre_loop_ranges[usize::from(register)])
                    {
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
            Base::MutableProp(prop) => {
                if let Some(range) = self
                    .callee_stack
                    .iter()
                    .rev()
                    .find_map(|c| c.loop_mut_prop_ranges[usize::from(prop)])
                {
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
        let skip_preempt = !self.callee_stack.is_empty() && self.outer_preemption_budgeted;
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
                if bounds.integer_sum.is_some() {
                    // Sums check the complete span here but poll between chunks.
                    self.builder.ins().jump(after_preempt, &[]);
                } else {
                    let still_too_big = self.builder.ins().icmp(
                        IntCC::UnsignedGreaterThanOrEqual,
                        trips,
                        new_limit,
                    );
                    self.builder
                        .ins()
                        .brif(still_too_big, fail_target, &[], after_preempt, &[]);
                }

                self.builder.seal_block(after_preempt);
                self.builder.switch_to_block(after_preempt);
            } else {
                self.guard_fast(preempts, fail_target);
            }
        }

        let proven_span_mask = if self.callee_stack.len() == 1 {
            self.callee()
                .and_then(|c| self.callee_proven_spans.get(&c.caller_ci).copied())
                .unwrap_or(0)
        } else if self.callee_stack.len() >= 2 {
            let caller_ci = self.callee_stack[self.callee_stack.len() - 1].caller_ci;
            self.callee_stack[self.callee_stack.len() - 2]
                .nested_proven_spans
                .get(&caller_ci)
                .copied()
                .unwrap_or(0)
        } else {
            0
        };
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
                let callee = self.callee()?;
                let range = callee.pre_loop_ranges[usize::from(register)]?;
                (range.min == range.max).then_some(range.min)
            }
            Base::Input(_) | Base::MutableProp(_) => None,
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
        let elem_kind = self.layout.arrays[fill.array].element();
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
            let quads = self.builder.ins().ushr_imm(trips, 2);
            let quad_loop = self.builder.create_block();
            self.builder.append_block_param(quad_loop, types::I64);
            self.builder.append_block_param(quad_loop, types::I64);
            let tail2_check = self.builder.create_block();
            self.builder.append_block_param(tail2_check, types::I64);
            let tail2_block = self.builder.create_block();
            let tail1_check = self.builder.create_block();
            self.builder.append_block_param(tail1_check, types::I64);
            let tail1_block = self.builder.create_block();

            self.builder.ins().brif(
                quads,
                quad_loop,
                &[ptr0.into(), quads.into()],
                tail2_check,
                &[ptr0.into()],
            );

            self.builder.switch_to_block(quad_loop);
            let &[cur_ptr, rem_quads] = self.builder.block_params(quad_loop) else {
                unreachable!();
            };
            self.builder
                .ins()
                .store(MemFlags::trusted(), fill_val, cur_ptr, 0);
            self.builder
                .ins()
                .store(MemFlags::trusted(), fill_val, cur_ptr, 8);
            self.builder
                .ins()
                .store(MemFlags::trusted(), fill_val, cur_ptr, 16);
            self.builder
                .ins()
                .store(MemFlags::trusted(), fill_val, cur_ptr, 24);
            let next_ptr = self.builder.ins().iadd_imm(cur_ptr, 32);
            let next_rem = self.builder.ins().iadd_imm(rem_quads, -1);
            self.builder.ins().brif(
                next_rem,
                quad_loop,
                &[next_ptr.into(), next_rem.into()],
                tail2_check,
                &[next_ptr.into()],
            );
            self.builder.seal_block(quad_loop);

            self.builder.seal_block(tail2_check);
            self.builder.switch_to_block(tail2_check);
            let t2_ptr = self.builder.block_params(tail2_check)[0];
            let has_2 = self.builder.ins().band_imm(trips, 2);
            self.builder
                .ins()
                .brif(has_2, tail2_block, &[], tail1_check, &[t2_ptr.into()]);

            self.builder.seal_block(tail2_block);
            self.builder.switch_to_block(tail2_block);
            self.builder
                .ins()
                .store(MemFlags::trusted(), fill_val, t2_ptr, 0);
            self.builder
                .ins()
                .store(MemFlags::trusted(), fill_val, t2_ptr, 8);
            let t2_next = self.builder.ins().iadd_imm(t2_ptr, 16);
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
                .store(MemFlags::trusted(), fill_val, t1_ptr, 0);
            self.builder.ins().jump(fill_done, &[]);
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

    fn emit_callee_bulk_fill(&mut self, fill: &Fill, trips: Value, fail_block: Block) {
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
        let elem_kind = self.layout.arrays[fill.array].element();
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
            let quads = self.builder.ins().ushr_imm(trips, 2);
            let quad_loop = self.builder.create_block();
            self.builder.append_block_param(quad_loop, types::I64);
            self.builder.append_block_param(quad_loop, types::I64);
            let tail2_check = self.builder.create_block();
            self.builder.append_block_param(tail2_check, types::I64);
            let tail2_block = self.builder.create_block();
            let tail1_check = self.builder.create_block();
            self.builder.append_block_param(tail1_check, types::I64);
            let tail1_block = self.builder.create_block();

            self.builder.ins().brif(
                quads,
                quad_loop,
                &[ptr0.into(), quads.into()],
                tail2_check,
                &[ptr0.into()],
            );

            self.builder.switch_to_block(quad_loop);
            let &[cur_ptr, rem_quads] = self.builder.block_params(quad_loop) else {
                unreachable!();
            };
            self.builder.ins().store(unaligned, val64, cur_ptr, 0);
            self.builder.ins().store(unaligned, val64, cur_ptr, 8);
            let next_ptr = self.builder.ins().iadd_imm(cur_ptr, 16);
            let next_rem = self.builder.ins().iadd_imm(rem_quads, -1);
            self.builder.ins().brif(
                next_rem,
                quad_loop,
                &[next_ptr.into(), next_rem.into()],
                tail2_check,
                &[next_ptr.into()],
            );
            self.builder.seal_block(quad_loop);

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
            let quads = self.builder.ins().ushr_imm(trips, 2);
            let quad_loop = self.builder.create_block();
            self.builder.append_block_param(quad_loop, types::I64);
            self.builder.append_block_param(quad_loop, types::I64);
            let tail2_check = self.builder.create_block();
            self.builder.append_block_param(tail2_check, types::I64);
            let tail2_block = self.builder.create_block();
            let tail1_check = self.builder.create_block();
            self.builder.append_block_param(tail1_check, types::I64);
            let tail1_block = self.builder.create_block();

            self.builder.ins().brif(
                quads,
                quad_loop,
                &[ptr0.into(), quads.into()],
                tail2_check,
                &[ptr0.into()],
            );

            self.builder.switch_to_block(quad_loop);
            let &[cur_ptr, rem_quads] = self.builder.block_params(quad_loop) else {
                unreachable!();
            };
            self.builder
                .ins()
                .store(MemFlags::trusted(), fill_val, cur_ptr, 0);
            self.builder
                .ins()
                .store(MemFlags::trusted(), fill_val, cur_ptr, 8);
            self.builder
                .ins()
                .store(MemFlags::trusted(), fill_val, cur_ptr, 16);
            self.builder
                .ins()
                .store(MemFlags::trusted(), fill_val, cur_ptr, 24);
            let next_ptr = self.builder.ins().iadd_imm(cur_ptr, 32);
            let next_rem = self.builder.ins().iadd_imm(rem_quads, -1);
            self.builder.ins().brif(
                next_rem,
                quad_loop,
                &[next_ptr.into(), next_rem.into()],
                tail2_check,
                &[next_ptr.into()],
            );
            self.builder.seal_block(quad_loop);

            self.builder.seal_block(tail2_check);
            self.builder.switch_to_block(tail2_check);
            let t2_ptr = self.builder.block_params(tail2_check)[0];
            let has_2 = self.builder.ins().band_imm(trips, 2);
            self.builder
                .ins()
                .brif(has_2, tail2_block, &[], tail1_check, &[t2_ptr.into()]);

            self.builder.seal_block(tail2_block);
            self.builder.switch_to_block(tail2_block);
            self.builder
                .ins()
                .store(MemFlags::trusted(), fill_val, t2_ptr, 0);
            self.builder
                .ins()
                .store(MemFlags::trusted(), fill_val, t2_ptr, 8);
            let t2_next = self.builder.ins().iadd_imm(t2_ptr, 16);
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
                .store(MemFlags::trusted(), fill_val, t1_ptr, 0);
            self.builder.ins().jump(fill_done, &[]);
        }

        self.builder.seal_block(cold_helper);
        self.builder.switch_to_block(cold_helper);
        let array_count = self.layout.arrays.len();
        let (owners_slot, out_view_slot, sig_fill_view) = match self.mode {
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
                (slot, view_slot, sigs.fill_dense_view)
            }
            Mode::Standard { .. } => unreachable!("callee bulk fill requires fast mode"),
        };
        let owners_ptr = self.builder.ins().stack_addr(types::I64, owners_slot, 0);
        for k in 0..array_count {
            let owner = self
                .load_array_owner(k)
                .expect("spilled owner for callee bulk fill array");
            self.builder.ins().store(
                MemFlags::trusted(),
                owner,
                owners_ptr,
                (k * size_of::<usize>()) as i32,
            );
        }
        let out_view_ptr = self.builder.ins().stack_addr(types::I64, out_view_slot, 0);
        let arr_idx = self.builder.ins().iconst(types::I64, fill.array as i64);
        let arr_count = self.builder.ins().iconst(types::I64, array_count as i64);
        let value = self.builder.ins().iconst(types::I32, i64::from(fill.value));
        let helper = self.builder.ins().iconst(
            types::I64,
            fill_fast_dense_view as *const () as usize as i64,
        );
        let call = self.builder.ins().call_indirect(
            sig_fill_view,
            helper,
            &[
                owners_ptr,
                arr_idx,
                arr_count,
                start,
                end,
                value,
                out_view_ptr,
            ],
        );
        let mask = self.builder.inst_results(call)[0];
        let failed = self.builder.ins().icmp_imm(IntCC::Equal, mask, 0);
        let reload_block = self.builder.create_block();
        self.builder.set_cold_block(reload_block);
        self.builder
            .ins()
            .brif(failed, fail_block, &[], reload_block, &[]);

        self.builder.seal_block(reload_block);
        self.builder.switch_to_block(reload_block);
        let new_data =
            self.builder
                .ins()
                .stack_load(types::I64, out_view_slot, offset_of!(View, data) as i32);
        let new_len =
            self.builder
                .ins()
                .stack_load(types::I64, out_view_slot, offset_of!(View, len) as i32);
        for k in 0..array_count {
            let Some((k_data_var, k_len_var)) = self.view_vars[k] else {
                continue;
            };
            if k == fill.array {
                self.builder.def_var(k_data_var, new_data);
                self.builder.def_var(k_len_var, new_len);
            } else if (self.non_aliased_ro & (1_u64 << k)) == 0 {
                let old_data = self.builder.use_var(k_data_var);
                let old_len = self.builder.use_var(k_len_var);
                let bit_k = self.builder.ins().band_imm(mask, 1_i64 << k);
                let aliased = self.builder.ins().icmp_imm(IntCC::NotEqual, bit_k, 0);
                let updated_data = self.builder.ins().select(aliased, new_data, old_data);
                let updated_len = self.builder.ins().select(aliased, new_len, old_len);
                self.builder.def_var(k_data_var, updated_data);
                self.builder.def_var(k_len_var, updated_len);
            }
        }
        self.builder.ins().jump(fill_done, &[]);

        self.builder.seal_block(fill_done);
        self.builder.switch_to_block(fill_done);
        if self.outer_hoisted_iters.is_none() && self.callee_hoisted_iters.is_none() {
            let remaining = self.builder.use_var(self.remaining);
            let remaining = self.builder.ins().isub(remaining, trips);
            self.builder.def_var(self.remaining, remaining);
        }
        if let Some(wm) = self.wide_mac_dirty
            && (wm.arrays_mask & (1_u64 << fill.array)) != 0
        {
            let full_mask = (1_u32 << (2 * wm.shift)) - 1;
            if ((fill.value as u32) & !full_mask) != 0 {
                let cur = self.builder.use_var(wm.var);
                let val = self.builder.ins().iconst(types::I32, i64::from(fill.value));
                let next = self.builder.ins().bor(cur, val);
                self.builder.def_var(wm.var, next);
                self.wide_mac_dirty_written = true;
            }
        }
        self.callee_grew_arrays |= 1_u64 << fill.array;
        self.checked_addr.clear();
        self.invalidate_loaded_elems_for_store(Some(fill.array));
        self.last_store = None;
    }

    fn emit_callee_bulk_copy(&mut self, copy: &CopyLoop, trips: Value, fail_block: Block) {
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
        let oob = self.builder.ins().bor(bad_src, bad_dst);
        self.guard_fast(oob, fail_block);

        let elem_kind = self.layout.arrays[copy.src_array].element();
        let (_, elem_ty) = elem_kind.lane().expect("numeric element");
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
        let copy_done = self.builder.create_block();

        if elem_kind == Kind::Int {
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

        self.builder.seal_block(copy_done);
        self.builder.switch_to_block(copy_done);
        if self.outer_hoisted_iters.is_none() && self.callee_hoisted_iters.is_none() {
            let remaining = self.builder.use_var(self.remaining);
            let remaining = self.builder.ins().isub(remaining, trips);
            self.builder.def_var(self.remaining, remaining);
        }
        self.checked_addr.clear();
        self.invalidate_loaded_elems_for_store(Some(copy.dst_array));
        self.last_store = None;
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

        let src_kind = self.layout.arrays[copy.src_array].element();
        let dst_kind = self.layout.arrays[copy.dst_array].element();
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
            } else if src_kind == Kind::Double {
                // Loading 4 doubles before storing them is identical to 1-by-1
                // except when an earlier store would overwrite a later load in
                // the same 4-element chunk: `0 < dst - src < 32` ascending or
                // `0 < src - dst < 32` descending.
                let diff = if copy.stride > 0 {
                    self.builder.ins().isub(dst_ptr0, src_ptr0)
                } else {
                    self.builder.ins().isub(src_ptr0, dst_ptr0)
                };
                let diff_minus_1 = self.builder.ins().iadd_imm(diff, -1);
                let bad_overlap =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::UnsignedLessThan, diff_minus_1, 31);
                let scalar_entry = self.builder.create_block();
                let quad_entry = self.builder.create_block();
                self.builder.set_cold_block(scalar_entry);
                self.builder
                    .ins()
                    .brif(bad_overlap, scalar_entry, &[], quad_entry, &[]);

                self.builder.seal_block(quad_entry);
                self.builder.switch_to_block(quad_entry);
                let quads = self.builder.ins().ushr_imm(trips, 2);
                let quad_loop = self.builder.create_block();
                self.builder.append_block_param(quad_loop, types::I64);
                self.builder.append_block_param(quad_loop, types::I64);
                self.builder.append_block_param(quad_loop, types::I64);
                let tail2_check = self.builder.create_block();
                self.builder.append_block_param(tail2_check, types::I64);
                self.builder.append_block_param(tail2_check, types::I64);
                let tail2_block = self.builder.create_block();
                let tail1_check = self.builder.create_block();
                self.builder.append_block_param(tail1_check, types::I64);
                self.builder.append_block_param(tail1_check, types::I64);
                let tail1_block = self.builder.create_block();

                let elem_step = if copy.stride > 0 { 8_i32 } else { -8_i32 };
                let quad_step = if copy.stride > 0 { 32_i64 } else { -32_i64 };
                let duo_step = if copy.stride > 0 { 16_i64 } else { -16_i64 };

                self.builder.ins().brif(
                    quads,
                    quad_loop,
                    &[src_ptr0.into(), dst_ptr0.into(), quads.into()],
                    tail2_check,
                    &[src_ptr0.into(), dst_ptr0.into()],
                );

                self.builder.switch_to_block(quad_loop);
                let &[src_ptr, dst_ptr, rem_quads] = self.builder.block_params(quad_loop) else {
                    unreachable!();
                };
                let v0 = self
                    .builder
                    .ins()
                    .load(types::F64, MemFlags::trusted(), src_ptr, 0);
                let v1 =
                    self.builder
                        .ins()
                        .load(types::F64, MemFlags::trusted(), src_ptr, elem_step);
                let v2 = self.builder.ins().load(
                    types::F64,
                    MemFlags::trusted(),
                    src_ptr,
                    elem_step * 2,
                );
                let v3 = self.builder.ins().load(
                    types::F64,
                    MemFlags::trusted(),
                    src_ptr,
                    elem_step * 3,
                );
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), v0, dst_ptr, 0);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), v1, dst_ptr, elem_step);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), v2, dst_ptr, elem_step * 2);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), v3, dst_ptr, elem_step * 3);
                let next_src = self.builder.ins().iadd_imm(src_ptr, quad_step);
                let next_dst = self.builder.ins().iadd_imm(dst_ptr, quad_step);
                let next_rem = self.builder.ins().iadd_imm(rem_quads, -1);
                self.builder.ins().brif(
                    next_rem,
                    quad_loop,
                    &[next_src.into(), next_dst.into(), next_rem.into()],
                    tail2_check,
                    &[next_src.into(), next_dst.into()],
                );
                self.builder.seal_block(quad_loop);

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
                let tv0 = self
                    .builder
                    .ins()
                    .load(types::F64, MemFlags::trusted(), t2_src, 0);
                let tv1 =
                    self.builder
                        .ins()
                        .load(types::F64, MemFlags::trusted(), t2_src, elem_step);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), tv0, t2_dst, 0);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), tv1, t2_dst, elem_step);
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
                let tv = self
                    .builder
                    .ins()
                    .load(types::F64, MemFlags::trusted(), t1_src, 0);
                self.builder.ins().store(MemFlags::trusted(), tv, t1_dst, 0);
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
    #[allow(clippy::too_many_arguments)]
    fn emit_wide_mac(
        &mut self,
        mac: &WideMac,
        trips: Value,
        const_trips: Option<i64>,
        exit_live: u64,
        fail_block: Block,
        override_raw_x: Option<Value>,
        caller_ro_elems: Option<&FxHashMap<(usize, Value), Value>>,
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
        let dst_idx0 = self.affine_value(mac.dst_key);
        let (dst_data, _) = self.view(mac.dst_array);
        let dst_off = self.builder.ins().ishl_imm(dst_idx0, 2);
        let dst_ptr0 = self.builder.ins().iadd(dst_data, dst_off);
        let high_mask = (u64::from(u32::MAX) ^ (full_mask as u64)) as i64;
        let high_mask32 = i64::from((u32::MAX ^ (full_mask as u32)) as i32);

        // Straight-line specialization for single-trip calls (`x.am(i, x[i], r, 2*i, 0, 1)`).
        if const_trips == Some(1) {
            let cached_a32 = caller_ro_elems.and_then(|ro_elems| {
                if mac.src_key.shift == Base::Zero
                    && mac.src_key.shift_sign == 0
                    && mac.src_key.offset == 0
                    && let Base::Register(src_reg) = mac.src_key.base
                {
                    let key_i32 = self.get(usize::from(src_reg), Kind::Int)?;
                    ro_elems.get(&(mac.src_array, key_i32)).copied()
                } else {
                    None
                }
            });
            let a64 = if let Some(a32) = cached_a32 {
                if fused_raw_x == Some(a32) {
                    x64
                } else {
                    self.builder.ins().uextend(types::I64, a32)
                }
            } else {
                let src_idx0 = self.affine_value(mac.src_key);
                let (src_data, _) = self.view(mac.src_array);
                let src_off = self.builder.ins().ishl_imm(src_idx0, 2);
                let src_ptr0 = self.builder.ins().iadd(src_data, src_off);
                self.builder.ins().uload32(MemFlags::trusted(), src_ptr0, 0)
            };
            let w64 = self.builder.ins().uload32(MemFlags::trusted(), dst_ptr0, 0);
            if let Some(wm) = self.wide_mac_dirty
                && wm.shift == mac.shift
            {
                let dirty_val = self.builder.use_var(wm.var);
                let dirty_high = self.builder.ins().band_imm(dirty_val, high_mask32);
                let do_mac = self.builder.create_block();
                let check_dirty = self.builder.create_block();
                self.builder.set_cold_block(check_dirty);
                let brif_inst = self
                    .builder
                    .ins()
                    .brif(dirty_high, check_dirty, &[], do_mac, &[]);
                self.wide_mac_dirty_branches.push((brif_inst, do_mac));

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
            self.builder
                .ins()
                .istore32(MemFlags::trusted(), masked, dst_ptr0, 0);
            let c_final = self.builder.ins().ushr_imm(total, 2 * shift);

            if self.outer_hoisted_iters.is_none() && self.callee_hoisted_iters.is_none() {
                let rem_var = self.builder.use_var(self.remaining);
                let rem_updated = self.builder.ins().iadd_imm(rem_var, -1);
                self.builder.def_var(self.remaining, rem_updated);
            }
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
        let src_idx0 = self.affine_value(mac.src_key);
        let (src_data, _) = self.view(mac.src_array);
        let src_off = self.builder.ins().ishl_imm(src_idx0, 2);
        let src_ptr0 = self.builder.ins().iadd(src_data, src_off);
        let c0 = self.builder.ins().uextend(types::I64, c_init);

        let src_step = mac.src_stride * 4;
        let dst_step = mac.dst_stride * 4;

        let mac_done = self.builder.create_block();
        self.builder.append_block_param(mac_done, types::I64);

        let dirty_entry = if let Some(wm) = self.wide_mac_dirty
            && wm.shift == mac.shift
        {
            let dirty_val = self.builder.use_var(wm.var);
            let dirty_high = self.builder.ins().band_imm(dirty_val, high_mask32);
            let clean_entry = self.builder.create_block();
            let dirty_block = self.builder.create_block();
            self.builder.set_cold_block(dirty_block);
            let brif_inst = self
                .builder
                .ins()
                .brif(dirty_high, dirty_block, &[], clean_entry, &[]);
            self.wide_mac_dirty_branches.push((brif_inst, clean_entry));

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
                    builder
                        .ins()
                        .istore32(MemFlags::trusted(), masked, dst_p, d_off);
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
        self.builder
            .ins()
            .istore32(MemFlags::trusted(), masked, dst_ptr, 0);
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
        if self.outer_hoisted_iters.is_some() {
            let start_var = self.callee().expect("wide mac callee").callee_start_var;
            self.builder.def_var(start_var, done_iters);
        } else {
            let rem_var = self.builder.use_var(self.remaining);
            let rem_updated = self.builder.ins().isub(rem_var, done_iters);
            self.builder.def_var(self.remaining, rem_updated);
        }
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
        if self.outer_hoisted_iters.is_none() && self.callee_hoisted_iters.is_none() {
            let rem_var = self.builder.use_var(self.remaining);
            let rem_updated = self.builder.ins().isub(rem_var, trips);
            self.builder.def_var(self.remaining, rem_updated);
        }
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

    /// Reduce a guarded prefix. Leave at least one scalar iteration to
    /// materialize all bytecode temporaries and take the ordinary exit.
    fn emit_integer_sum(&mut self, sum: &IntegerSum, trips: Value, checked: Block) {
        // Keep one iteration for the ordinary exit or the next preemption
        // check. Only fast entries can refill without leaving the kernel.
        let chunks = matches!(self.mode, Mode::Fast { .. }).then(|| {
            let block = self.builder.create_block();
            let left = self.builder.append_block_param(block, types::I64);
            self.builder.ins().jump(block, &[trips.into()]);
            self.builder.switch_to_block(block);
            (block, left)
        });
        let trips = if let Some((_, left)) = chunks {
            let remaining = self.builder.use_var(self.remaining);
            self.builder.ins().umin(left, remaining)
        } else {
            trips
        };
        let short = self
            .builder
            .ins()
            .icmp_imm(IntCC::UnsignedLessThan, trips, 16);
        self.guard_fast(short, checked);
        let count = self.builder.ins().iadd_imm(trips, -1);
        let kind = sum.mode.accumulator_kind();
        let initial = self
            .get(usize::from(sum.accumulator), kind)
            .expect("numeric accumulator");
        let initial = if kind == Kind::Double {
            // The accumulator can exceed int32 after a previous chunk, but
            // reassociation still requires an integral, finite seed.
            let seed = self.builder.ins().fcvt_to_sint_sat(types::I64, initial);
            let exact = self.builder.ins().fcvt_from_sint(types::F64, seed);
            let inexact = self.builder.ins().fcmp(FloatCC::NotEqual, initial, exact);
            self.guard_fast(inexact, checked);
            seed
        } else {
            self.builder.ins().sextend(types::I64, initial)
        };
        if sum.mode != SumMode::Wrapping {
            // Every prefix must stay in [-2^53, 2^53], even if later lanes
            // cancel. The guarded index is nonnegative and the exclusive
            // limit is an int32, so count < 2^31. Adding at most 2^63 for
            // the seed (including i64::MIN) cannot overflow an unsigned word.
            let shift = match self.layout.arrays[sum.array].storage {
                ArrayStorage::Typed(TypedArrayKind::Uint32) => 32,
                _ => 31,
            };
            let lanes = self.builder.ins().ishl_imm(count, shift);
            let magnitude = self.builder.ins().iabs(initial);
            let bound = self.builder.ins().iadd(magnitude, lanes);
            let unsafe_sum =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThan, bound, 1_i64 << 53);
            self.guard_fast(unsafe_sum, checked);
        }
        let index = self
            .get(usize::from(sum.index), Kind::Int)
            .expect("integer induction variable");
        let (data, _) = self.view(sum.array);
        let offset = self.builder.ins().uextend(types::I64, index);
        let start = self.element_address(sum.array, data, offset);
        let mut sig = cranelift_codegen::ir::Signature::new(self.builder.func.signature.call_conv);
        sig.params.extend([types::I64; 3].map(AbiParam::new));
        sig.returns.push(AbiParam::new(types::I64));
        let sig = self.builder.import_signature(sig);
        let helper = self
            .builder
            .ins()
            .iconst(types::I64, sum.helper as *const () as usize as i64);
        let call = self
            .builder
            .ins()
            .call_indirect(sig, helper, &[start, count, initial]);
        let total = self.builder.inst_results(call)[0];
        let result = match sum.mode {
            SumMode::ExactDouble => self.builder.ins().fcvt_from_sint(types::F64, total),
            SumMode::Wrapping => self.builder.ins().ireduce(types::I32, total),
            SumMode::ExactInt => {
                let result = self.builder.ins().ireduce(types::I32, total);
                // The scalar tail expects a signed accumulator. Restart with
                // the untouched inputs if the prefix needs a wider value.
                let extended = self.builder.ins().sextend(types::I64, result);
                let overflow = self.builder.ins().icmp(IntCC::NotEqual, total, extended);
                self.guard_fast(overflow, checked);
                result
            }
        };
        self.set(usize::from(sum.accumulator), kind, Some(result));
        let processed = self.builder.ins().ireduce(types::I32, count);
        let next = self.builder.ins().iadd(index, processed);
        self.set(usize::from(sum.index), Kind::Int, Some(next));
        if let Mode::Fast {
            outer_iters: Some(iters),
            ..
        } = self.mode
        {
            // Sites containing calls track outer iterations separately.
            let previous = self.builder.use_var(iters);
            let updated = self.builder.ins().iadd(previous, count);
            self.builder.def_var(iters, updated);
        }
        let remaining = self.builder.use_var(self.remaining);
        let remaining = self.builder.ins().isub(remaining, count);
        self.builder.def_var(self.remaining, remaining);
        if let Some((block, left)) = chunks {
            let done = self.builder.ins().icmp(IntCC::Equal, trips, left);
            self.guard_fast(done, checked);
            // Publish index and accumulator before polling. A failed refill
            // resumes at the scalar header with one iteration of budget left.
            self.emit_fast_preemption_refill(remaining, checked)
                .expect("fast sum refill");
            let next = self.builder.ins().isub(left, count);
            self.builder.ins().jump(block, &[next.into()]);
            self.builder.seal_block(block);
        } else {
            self.builder.ins().jump(checked, &[]);
        }
    }

    fn enter_loop(&mut self, state: &State, miss: Option<Block>) {
        let count = self.layout.states.len();
        let version = (self.layout.phase_count == 1)
            .then(|| {
                self.site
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
                    })
            })
            .flatten();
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
                    self.emit_wide_mac(wide_mac, trips, None, exit_live, fail_target, None, None);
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
                self.emit_wide_mac(wide_mac, trips, None, exit_live, checked, None, None);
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
            if let Some(sum) = &bounds.integer_sum {
                self.emit_integer_sum(sum, trips, checked);
                self.blocks[entry] = Some(checked);
                self.body(header..count);
                return;
            }
            let inner_has_calls = self.site.operations[header..=last]
                .iter()
                .any(|op| matches!(op.step, Step::Call(_)));
            let hoisted = (!inner_has_calls && self.outer_hoisted_iters.is_none())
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

            let mut lsr_vars = Vec::new();
            let mut lsr_accesses = Vec::new();
            let mut lsr_backedge = None;
            // For rotated `for` loops (`header < entry <= last`), `header..entry` is the
            // update block executed at the end of each iteration; stepping LSR pointers on
            // `(entry - 1, entry)` ensures accesses in `header..entry` still see the current
            // iteration's base pointer (matching `Bounds::for_site`'s rotated analysis).
            let lsr_edge = if header < entry {
                (entry - 1, entry)
            } else {
                (last, header)
            };
            let has_lsr_backedge = (self.site.operations[lsr_edge.0].next
                == Target::Inside(lsr_edge.1)
                || self.site.operations[lsr_edge.0].branch == Some(Target::Inside(lsr_edge.1)))
                && self.blocks[lsr_edge.1].is_some();
            if !inner_has_calls
                && self.wide_mac_dirty.is_none()
                && !bounds.lsr_pointers.is_empty()
                && has_lsr_backedge
            {
                let mut ptr_map: Vec<Option<(usize, i32)>> =
                    Vec::with_capacity(bounds.lsr_pointers.len());
                for ptr in &bounds.lsr_pointers {
                    if (self.appendable_arrays & (1_u64 << ptr.array)) != 0
                        || self.layout.arrays[ptr.array].is_typed()
                        || self.layout.arrays[ptr.array].is_boxed()
                    {
                        ptr_map.push(None);
                        continue;
                    }
                    let elem_size = i64::from(
                        self.layout.arrays[ptr.array]
                            .element()
                            .lane()
                            .expect("numeric element")
                            .1
                            .bytes(),
                    );
                    let init_idx = self.affine_value(ptr.init);
                    let data = self.view(ptr.array).0;
                    let ptr0 = self.element_address(ptr.array, data, init_idx);
                    let var = self.builder.declare_var(types::I64);
                    self.builder.def_var(var, ptr0);
                    let var_idx = lsr_vars.len();
                    lsr_vars.push((var, ptr.stride * elem_size));
                    ptr_map.push(Some((var_idx, elem_size as i32)));
                }
                if !lsr_vars.is_empty() {
                    lsr_accesses = bounds
                        .lsr_accesses
                        .iter()
                        .map(|opt| {
                            let acc = (*opt)?;
                            let (var_idx, elem_size) = ptr_map[acc.pointer]?;
                            Some((var_idx, acc.offset_elems * elem_size))
                        })
                        .collect();
                    lsr_backedge = Some(lsr_edge);
                }
            }

            let unit_mul_cand = self.find_unit_mul_candidate(header, last);
            if let Some((m_reg, m_kind)) = unit_mul_cand
                && let Some(m_val) = self.get(usize::from(m_reg), m_kind)
            {
                let is_unit = match m_kind {
                    Kind::Int => self.builder.ins().icmp_imm(IntCC::Equal, m_val, 1),
                    Kind::Double => {
                        let one = self.builder.ins().f64const(1.0);
                        self.builder.ins().fcmp(FloatCC::Equal, m_val, one)
                    }
                    _ => unreachable!(),
                };
                let mut unit_guarded = self.blocks.clone();
                for block in unit_guarded[header..=last].iter_mut().flatten() {
                    *block = self.builder.create_block();
                }
                let mut regular_guarded = self.blocks.clone();
                for block in regular_guarded[header..=last].iter_mut().flatten() {
                    *block = self.builder.create_block();
                }
                self.builder.ins().brif(
                    is_unit,
                    unit_guarded[entry].expect("unit guarded entry"),
                    &[],
                    regular_guarded[entry].expect("regular guarded entry"),
                    &[],
                );
                let original = std::mem::replace(&mut self.blocks, unit_guarded);
                self.proven = bounds.proven;
                self.proven_start = header;
                self.lsr_vars = lsr_vars;
                self.lsr_accesses = lsr_accesses;
                self.lsr_backedge = lsr_backedge;
                self.preemption_guarded = true;
                self.hoisted_remaining = hoisted;
                self.unit_mul_reg = Some(m_reg);
                self.body(header..last + 1);
                self.unit_mul_reg = None;
                self.blocks = regular_guarded;
                self.body(header..last + 1);
                self.proven.clear();
                self.proven_start = 0;
                self.lsr_vars.clear();
                self.lsr_accesses.clear();
                self.lsr_backedge = None;
                self.lsr_loaded_elems.clear();
                self.preemption_guarded = false;
                self.hoisted_remaining = None;
                self.blocks = original;
            } else {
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
                self.lsr_vars = lsr_vars;
                self.lsr_accesses = lsr_accesses;
                self.lsr_backedge = lsr_backedge;
                self.preemption_guarded = true;
                self.hoisted_remaining = hoisted;
                self.body(header..last + 1);
                self.proven.clear();
                self.proven_start = 0;
                self.lsr_vars.clear();
                self.lsr_accesses.clear();
                self.lsr_backedge = None;
                self.lsr_loaded_elems.clear();
                self.preemption_guarded = false;
                self.hoisted_remaining = None;
                self.blocks = original;
            }
            self.blocks[entry] = Some(checked);
            self.body(header..count);
        } else {
            self.body(0..count);
        }
    }

    fn find_unit_mul_candidate(&self, header: usize, last: usize) -> Option<(u8, Kind)> {
        if last.saturating_sub(header) > 64 {
            return None;
        }
        let ops = &self.site.operations;
        if ops[header..=last]
            .iter()
            .any(|op| matches!(op.step, Step::Call(_)))
        {
            return None;
        }
        let written: u64 = ops[header..=last]
            .iter()
            .fold(0, |mask, op| mask | op.step.effects().1);
        let entry_state = self.layout.states[header]?;
        let mut float_cand = None;
        for idx in header..=last {
            if let Step::Binary(dst, lhs, rhs, Binary::Mul) = ops[idx].step {
                let Some(op_state) = self.layout.states[idx] else {
                    continue;
                };
                let (Some(lh), Some(rh)) = (op_state[usize::from(lhs)], op_state[usize::from(rhs)])
                else {
                    continue;
                };
                if lh.kind != Kind::Double && rh.kind != Kind::Double {
                    continue;
                }
                for (cand, other) in [(lhs, rhs), (rhs, lhs)] {
                    if (written & bit(cand)) != 0 || cand == dst || cand == other {
                        continue;
                    }
                    let Some(held) = entry_state[usize::from(cand)] else {
                        continue;
                    };
                    if held.kind == Kind::Int {
                        return Some((cand, Kind::Int));
                    }
                    if held.kind == Kind::Double && float_cand.is_none() {
                        float_cand = Some((cand, Kind::Double));
                    }
                }
            }
        }
        float_cand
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
                    if !self.layout.arrays[arr].is_boxed() {
                        if loaded.contains(&(arr, key)) {
                            non_deopt_load[idx] = true;
                        } else if !loaded.is_full() {
                            loaded.push((arr, key));
                        }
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

    // Return the end of this straight-line region even when no operations can
    // wrap. A single block may contain several regions separated by calls.
    fn analyze_outer_region_truncation(&mut self, start: usize, ops_end: usize) -> usize {
        self.truncate_ops.clear();
        // Each phase has its own block boundaries, types and exits. Work
        // in layout nodes here. Emission indexes the mask by bytecode op.
        let operations = &self.site.operations;
        let phase_start = start - start % operations.len();
        let phase_end = ops_end.min(phase_start + operations.len());
        let op_at = |node: usize| &operations[node - phase_start];
        self.truncate_start = start - phase_start;
        let is_truncatable =
            |node| !self.layout.is_outer_deopt(node) && TruncOp::supports(op_at(node).step);
        if !is_truncatable(start) {
            return start + 1;
        }
        let mut end = start + 1;
        while end < phase_end {
            if self.blocks[end].is_some() || !is_truncatable(end) {
                break;
            }
            let prev = op_at(end - 1);
            let Target::Inside(next) = prev.next else {
                break;
            };
            if prev.branch.is_some() || self.layout.target_node(end - 1, false, next) != end {
                break;
            }
            end += 1;
        }
        if end - start < 2 {
            return end;
        }
        let mut ops = Vec::with_capacity(end - start);
        for index in start..end {
            let op = op_at(index);
            let Some(state) = self.layout.states[index] else {
                return end;
            };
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
            Target::Inside(idx) => self.site.operations[idx].live,
            Target::Outside(exit) => self.site.exits[exit].1,
        };
        let last = op_at(end - 1);
        let mut live_after = target_live(last.next);
        if let Some(branch) = last.branch {
            live_after |= target_live(branch);
        }
        self.truncate_ops = self.compute_truncation_mask(&ops, live_after);
        end
    }

    fn analyze_callee_region_truncation(
        &mut self,
        call: &InlinedCall,
        callee_blocks: &[Option<Block>],
        start: usize,
        ops_end: usize,
    ) -> usize {
        self.truncate_ops.clear();
        self.truncate_start = start;
        let is_truncatable = |ci: usize| {
            !call.cold_deopts[ci]
                && matches!(
                    call.plan.operations[ci].step,
                    CalleeStep::Loop(step) if TruncOp::supports(step)
                )
        };
        if !is_truncatable(start) {
            return start + 1;
        }
        let mut end = start + 1;
        while end < ops_end {
            if callee_blocks[end].is_some() || !is_truncatable(end) {
                break;
            }
            let prev = &call.plan.operations[end - 1];
            if prev.branch.is_some() || prev.next != Some(end) {
                break;
            }
            end += 1;
        }
        if end - start < 2 {
            return end;
        }
        let mut ops = Vec::with_capacity(end - start);
        for ci in start..end {
            let cop = &call.plan.operations[ci];
            let CalleeStep::Loop(step) = cop.step else {
                return end;
            };
            let Some(state) = call.states[ci] else {
                return end;
            };
            let Some(mut acc) = call.acc_states[ci] else {
                return end;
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
        end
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
        if !self.callee_stack.is_empty() {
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
            if elem_kind != Kind::Int
                || self.layout.arrays[array].is_typed()
                || (self.appendable_arrays & (1_u64 << array)) != 0
            {
                continue;
            }
            if !state_h[usize::from(key_reg)].is_some_and(|held| held.kind == Kind::Int) {
                continue;
            }

            if pred_count[h + 1] != 1
                || self.blocks[h + 1].is_some()
                || self.layout.is_outer_deopt(h + 1)
            {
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
                    if !length && self.layout.mutable_prop_of(object, 0, ic).is_some() {
                        continue;
                    }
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
            let mut backedge_clean_max: Option<i64> = self
                .wide_mac_dirty
                .filter(|wm| {
                    ((wm.arrays_mask | self.clean_ro_arrays) & (1_u64 << array)) != 0
                        && self.target_unconditionally_overwrites(body_idx, array, key_reg, true)
                })
                .map(|_| i64::from(i32::MIN));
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
                        Step::Store(s_obj, s_key, s_val) => {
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
                                if p > cmp_idx
                                    && let Some(wm) = self.wide_mac_dirty
                                    && let Some(cur_max) = backedge_clean_max
                                {
                                    let full_mask = (1_i64 << (2 * i64::from(wm.shift))) - 1;
                                    let tracked = wm.arrays_mask | self.clean_ro_arrays;
                                    let mut val_reg = s_val;
                                    let mut delta_sum = 0_i64;
                                    let mut k = cur;
                                    let mut proved = None;
                                    while k > 0
                                        && self.blocks[k].is_none()
                                        && pred_count[k] == 1
                                        && site.operations[k - 1].branch.is_none()
                                        && site.operations[k - 1].next == Target::Inside(k)
                                    {
                                        k -= 1;
                                        match site.operations[k].step {
                                            Step::Move(dst, src) if dst == val_reg => {
                                                val_reg = src;
                                            }
                                            Step::Update(dst, src, delta) if dst == val_reg => {
                                                delta_sum =
                                                    delta_sum.saturating_add(i64::from(delta));
                                                val_reg = src;
                                            }
                                            Step::Load(dst, l_obj, _, _) if dst == val_reg => {
                                                if let Some(lst) = self.layout.states[k] {
                                                    let (l_arr, l_kind) =
                                                        self.layout.element_of(&lst, l_obj);
                                                    if l_kind == Kind::Int
                                                        && (tracked & (1_u64 << l_arr)) != 0
                                                        && delta_sum >= 0
                                                    {
                                                        let max_v = full_mask
                                                            .saturating_add(delta_sum)
                                                            .min(i64::from(i32::MAX));
                                                        proved = Some(max_v);
                                                    }
                                                }
                                                break;
                                            }
                                            step => {
                                                let (_, writes) = step.effects();
                                                if (writes & bit(usize::from(val_reg))) != 0 {
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    backedge_clean_max = proved.map(|m| cur_max.max(m));
                                }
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
                body_idx,
                backedge_clean_max,
            };
            self.peeled_headers.insert(h, peeled);
            peeled_bodies.insert(body_idx, peeled);
        }

        (skip_ops, peeled_bodies)
    }

    fn body(&mut self, operations: std::ops::Range<usize>) {
        type BlockCache = (
            FxHashMap<Value, IntRange>,
            FxHashMap<Value, IntRange>,
            FxHashMap<(usize, Value), Value>,
            FxHashMap<(usize, Value), Value>,
            FxHashMap<(u8, Value, Value), Value>,
            Option<PendingDirty>,
        );
        let site = self.site;
        let ops_len = self.layout.ops_len();
        let ops_end = operations.end;
        let mut pred_count = vec![0_u16; self.layout.states.len()];
        if !pred_count.is_empty() {
            pred_count[0] = 1;
        }
        for node in 0..self.layout.states.len() {
            if self.layout.states[node].is_none() || self.layout.is_outer_deopt(node) {
                continue;
            }
            let op = &site.operations[node % ops_len];
            let successors = [
                (op.next, false),
                (op.branch.unwrap_or(Target::Outside(0)), true),
            ];
            let succ_count = if op.branch.is_some() { 2 } else { 1 };
            for &(succ, is_branch) in &successors[..succ_count] {
                if let Target::Inside(target_op) = succ {
                    let target_node = self.layout.target_node(node, is_branch, target_op);
                    pred_count[target_node] = pred_count[target_node].saturating_add(1);
                }
            }
        }
        let (skip_ops, peeled_bodies) = if operations.start == 0 && self.layout.phase_count == 1 {
            self.find_peeled_inner_headers(&pred_count, ops_end)
        } else {
            (vec![false; ops_end], FxHashMap::default())
        };
        let mut saved_caches: FxHashMap<usize, BlockCache> = FxHashMap::default();
        let mut truncation_end = operations.start;
        for node in operations {
            if self.builder.func.dfg.num_insts() > MAX_IR + 512 {
                self.ir_budget_exceeded = true;
                return;
            }
            if skip_ops[node] {
                continue;
            }
            let op_idx = node % ops_len;
            let op = &site.operations[op_idx];
            let Some(mut state) = self.layout.states[node] else {
                continue;
            };
            let mut operands = self.layout.operand_states[node]
                .clone()
                .expect("reached operands");
            if let Some(block) = self.blocks[node] {
                self.builder.switch_to_block(block);
                if let Some((ranges, clean_ranges, addrs, elems, exprs, pending)) =
                    saved_caches.remove(&node)
                {
                    // Single-predecessor forward block whose unique predecessor was
                    // already emitted; sealing now lets `use_var` resolve straight to
                    // the dominating SSA `Value`s instead of creating deferred aliases.
                    self.builder.seal_block(block);
                    self.block_ranges = ranges;
                    self.block_clean_ranges = clean_ranges;
                    self.checked_addr = addrs;
                    self.loaded_elems = elems;
                    self.lsr_loaded_elems.clear();
                    self.expr_cse = exprs;
                    self.pending_dirty = pending;
                    self.last_store = None;
                } else {
                    self.clear_block_cache();
                    self.pending_dirty = None;
                    if let Some(&peeled) = peeled_bodies.get(&node) {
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
                        let bound_range = match peeled.bound {
                            PeeledBound::Input(input) => {
                                self.inputs[input].map_or(IntRange::ANY, |v| self.range_of(v))
                            }
                            PeeledBound::Const(c) => IntRange::exact(c),
                        };
                        let entered_min = match peeled.exit_cc {
                            IntCC::SignedLessThan => Some(bound_range.min),
                            IntCC::SignedLessThanOrEqual => {
                                Some(bound_range.min.saturating_add(1).min(i64::from(i32::MAX)))
                            }
                            _ => None,
                        };
                        if let Some(min) = entered_min
                            && min > i64::from(i32::MIN)
                        {
                            self.block_ranges.insert(
                                elem_val,
                                IntRange {
                                    min,
                                    max: i64::from(i32::MAX),
                                },
                            );
                            if self.wide_mac_dirty.is_some()
                                && let Some(back_max) = peeled.backedge_clean_max
                                && let Some(Some(fwd_max)) =
                                    self.peeled_forward_clean_max.get(&node).copied()
                            {
                                let clean_max = fwd_max.max(back_max);
                                if clean_max >= min && clean_max < i64::from(i32::MAX) {
                                    self.block_clean_ranges.insert(
                                        elem_val,
                                        IntRange {
                                            min,
                                            max: clean_max,
                                        },
                                    );
                                }
                            }
                        }
                        self.loaded_elems.insert((peeled.array, key_val), elem_val);
                        self.checked_addr.insert((peeled.array, key_val), elem_addr);
                    }
                }
            }
            if node >= truncation_end {
                truncation_end = self.analyze_outer_region_truncation(node, ops_end);
            }
            if self.layout.is_outer_deopt(node) {
                self.pending_dirty = None;
                self.reconstruct_hoisted_remaining(op_idx);
                self.exit(
                    &state,
                    &operands,
                    Target::Inside(op_idx),
                    op.live,
                    Some(Failure::Other),
                );
                continue;
            }
            let condition = self.operation(node, op_idx, op, &mut state, &mut operands);
            let resolve = |target: Target, is_branch: bool| match target {
                Target::Inside(target_op) => {
                    Target::Inside(self.layout.target_node(node, is_branch, target_op))
                }
                Target::Outside(exit) => Target::Outside(exit),
            };
            let next_target = resolve(op.next, false);
            let Some(condition) = condition else {
                // The next bytecode continues this block unless another
                // one can also reach it.
                let joined = match next_target {
                    Target::Inside(next) => {
                        next != node + 1
                            || (next / ops_len) != (node / ops_len)
                            || self.blocks[next].is_some()
                            || self.peeled_headers.contains_key(&next)
                    }
                    Target::Outside(_) => true,
                };
                if joined {
                    if let Target::Inside(next) = next_target
                        && next > node
                        && next < ops_end
                        && (next / ops_len) == (node / ops_len)
                        && pred_count[next] == 1
                        && self.blocks[next].is_some()
                        && !self.peeled_headers.contains_key(&next)
                        && self.lsr_backedge != Some((node, next))
                        && !self.converts(&state, &operands, next_target)
                    {
                        saved_caches.insert(
                            next,
                            (
                                std::mem::take(&mut self.block_ranges),
                                std::mem::take(&mut self.block_clean_ranges),
                                std::mem::take(&mut self.checked_addr),
                                std::mem::take(&mut self.loaded_elems),
                                std::mem::take(&mut self.expr_cse),
                                self.pending_dirty.take(),
                            ),
                        );
                    }
                    if let Target::Inside(next) = next_target
                        && self.lsr_backedge == Some((node, next))
                    {
                        for &(var, step_bytes) in &self.lsr_vars {
                            let cur = self.builder.use_var(var);
                            let updated = self.builder.ins().iadd_imm(cur, step_bytes);
                            self.builder.def_var(var, updated);
                        }
                    }
                    self.flow(&state, &operands, next_target);
                }
                continue;
            };
            let branch_target = resolve(op.branch.expect("branch target"), true);
            let hoisted = self.hoisted_remaining;
            let cmp_info = self.ssa_compares.get(&condition.value).copied();
            let pending_at_branch = self.pending_dirty.take();
            let saved_last_store = self.last_store;
            let wm_full_mask = self
                .wide_mac_dirty
                .map(|wm| (1_i64 << (2 * i64::from(wm.shift))) - 1);
            let mut edges = ArrayVec::<_, 2>::new();
            let [if_true, if_false] =
                condition.successors(branch_target, next_target).map(|(target, truth)| {
                    let mut edge_ranges = self.block_ranges.clone();
                    let mut edge_clean_ranges = self.block_clean_ranges.clone();
                    if let Some((lhs, rhs, cc)) = cmp_info {
                        let edge_cc = if truth { cc } else { cc.complement() };
                        Self::refine_compare_ranges(
                            &mut edge_ranges,
                            |v| self.range_of(v),
                            lhs,
                            rhs,
                            edge_cc,
                        );
                        Self::refine_compare_ranges(
                            &mut edge_clean_ranges,
                            |v| self.clean_range_of(v),
                            lhs,
                            rhs,
                            edge_cc,
                        );
                    }
                    let mut edge_pending = pending_at_branch;
                    if let (Some(p), Some(full_mask)) = (edge_pending, wm_full_mask) {
                        let mut r = self.range_of(p.store_val);
                        if let Some(&er) = edge_ranges.get(&p.store_val) {
                            r = r.intersect(er);
                        }
                        if let Some(&cr) = edge_clean_ranges.get(&p.store_val) {
                            r = r.intersect(cr);
                        }
                        if r.min >= 0 && r.max <= full_mask {
                            edge_pending = None;
                        }
                    }
                    let leaving_hoisted = hoisted.is_some_and(|h| {
                        !matches!(target, Target::Inside(next) if (h.header..=h.last).contains(&next))
                    });
                    let is_lsr_backedge = matches!(
                        target,
                        Target::Inside(next) if self.lsr_backedge == Some((node, next))
                    );
                    if !leaving_hoisted
                        && !is_lsr_backedge
                        && let Target::Inside(next) = target
                        && !self.peeled_headers.contains_key(&next)
                        && !self.converts(&state, &operands, target)
                    {
                        let single_pred_fwd = next > node
                            && next < ops_end
                            && (next / ops_len) == (node / ops_len)
                            && pred_count[next] == 1
                            && self.blocks[next].is_some();
                        if single_pred_fwd {
                            saved_caches.insert(
                                next,
                                (
                                    edge_ranges,
                                    edge_clean_ranges,
                                    self.checked_addr.clone(),
                                    self.loaded_elems.clone(),
                                    self.expr_cse.clone(),
                                    edge_pending,
                                ),
                            );
                            return self.blocks[next].expect("branch target block");
                        }
                        if let Some(p) = edge_pending
                            && self.target_unconditionally_overwrites(
                                next, p.array, p.key_reg, false,
                            )
                        {
                            edge_pending = None;
                        }
                        if edge_pending.is_none() {
                            return self.blocks[next].expect("branch target block");
                        }
                    }
                    let edge = self.builder.create_block();
                    edges.push((
                        edge,
                        target,
                        leaving_hoisted,
                        is_lsr_backedge,
                        edge_pending,
                        edge_ranges,
                        edge_clean_ranges,
                    ));
                    edge
                });
            self.builder
                .ins()
                .brif(condition.value, if_true, &[], if_false, &[]);
            for (
                edge,
                target,
                leaving_hoisted,
                is_lsr_backedge,
                edge_pending,
                edge_ranges,
                edge_clean_ranges,
            ) in edges
            {
                self.builder.seal_block(edge);
                self.builder.switch_to_block(edge);
                self.block_ranges = edge_ranges;
                self.block_clean_ranges = edge_clean_ranges;
                self.pending_dirty = edge_pending;
                self.last_store = saved_last_store;
                if leaving_hoisted && let Some(h) = hoisted {
                    let rem = self.builder.use_var(self.remaining);
                    let rem = self.builder.ins().isub(rem, h.trips);
                    self.builder.def_var(self.remaining, rem);
                    if self.callee_stack.is_empty()
                        && let Mode::Fast {
                            outer_iters: Some(outer_iters),
                            ..
                        } = self.mode
                    {
                        let iters = self.builder.use_var(outer_iters);
                        let iters = self.builder.ins().iadd(iters, h.trips);
                        self.builder.def_var(outer_iters, iters);
                    }
                }
                if is_lsr_backedge {
                    for &(var, step_bytes) in &self.lsr_vars {
                        let cur = self.builder.use_var(var);
                        let updated = self.builder.ins().iadd_imm(cur, step_bytes);
                        self.builder.def_var(var, updated);
                    }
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

impl TruncOp {
    // The analysis tracks registers only. Keep operand stack values exact
    // across calls and start a fresh region after the result is popped.
    fn supports(step: Step) -> bool {
        !matches!(step, Step::Push(_) | Step::Pop(_) | Step::Call(_))
    }
}

fn create_loop_blocks(
    builder: &mut FunctionBuilder<'_>,
    site: &Site,
    layout: &Layout,
) -> Vec<Option<Block>> {
    // A block starts at the header, after a branch, at phase transitions, and where a jump lands.
    let total_nodes = layout.states.len();
    let ops_len = layout.ops_len();
    let mut blocks = vec![None; total_nodes];
    let mut start = |node: usize| {
        if blocks[node].is_none() {
            blocks[node] = Some(builder.create_block());
        }
    };
    start(0);
    for node in 0..total_nodes {
        if layout.states[node].is_none() || layout.is_outer_deopt(node) {
            continue;
        }
        let op = &site.operations[node % ops_len];
        let successors = [
            (op.next, false),
            (op.branch.unwrap_or(Target::Outside(0)), true),
        ];
        let succ_count = if op.branch.is_some() { 2 } else { 1 };
        for &(target, is_branch) in &successors[..succ_count] {
            if let Target::Inside(target_op) = target {
                let target_node = layout.target_node(node, is_branch, target_op);
                if op.branch.is_some()
                    || target_node != node + 1
                    || (target_node / ops_len) != (node / ops_len)
                {
                    start(target_node);
                }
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
    function: &FastFunction<'_>,
) -> Option<(*const u8, KernelDeps)> {
    if tier.loops.work >= MAX_WORK
        || tier.code_bytes >= MAX_CODE_BYTES
        || layout.total_inlined_ops(site) > super::analysis::MAX_TOTAL_INLINED_OPS
    {
        return None;
    }
    // Baseline loop entry can compile a kernel without creating graph plans
    // for the caller or its inlined callees.
    function.realm.watch_jit_globals(function.code())?;
    for code in &layout.callee_codes {
        function.realm.watch_jit_globals(code)?;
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
        fill_dense_view: make_sig(
            &[
                types::I64,
                types::I64,
                types::I64,
                types::I64,
                types::I64,
                types::I32,
                types::I64,
            ],
            Some(types::I64),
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
        array_len: make_sig(&[types::I64, types::I64, types::I64], Some(types::I8)),
        binding: make_sig(
            &[
                types::I64,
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
        read_string: make_sig(&[types::I64, types::I64, types::I64], Some(types::I32)),
        read_typed_view: make_sig(&[types::I64, types::I64], Some(types::I32)),
        read_holey_i32: make_sig(&[types::I64, types::I32, types::I64], Some(types::I32)),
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

    let blocks = create_loop_blocks(&mut builder, site, layout);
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
    let realm_box = Box::new(function.realm.clone());
    let realm_ptr = ptr::from_ref(realm_box.as_ref()) as usize;
    deps.realm = Some(realm_box);
    deps.outer_code = Some(Gc::clone(function.code));
    if let Some(primary) = &function.primary_object {
        deps.callees.push(primary.clone());
    }
    let appendable_arrays = Emitter::compute_appendable_arrays(site, layout, &blocks);
    let mut max_callee_regs = 0;
    layout.for_each_inlined_call(|call| {
        max_callee_regs = max_callee_regs.max(usize::from(call.plan.register_count));
    });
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
            deopt_callee_inputs_slots: [None; MAX_CALL_FRAMES],
            deopt_callee_regs_slots: [None; MAX_CALL_FRAMES],
            deopt_callee_operands_slots: [None; MAX_CALL_FRAMES],
            deopt_callee_frame_slots: [None; MAX_CALL_FRAMES],
            out_view_slot: None,
            mutable_slot_ptrs: None,
            max_callee_regs,
            input_pair_meta: Vec::new(),
            outer_iters,
            function,
            realm_ptr,
            deps: &mut deps,
            sigs,
        },
        remainder,
        inputs: Vec::new(),
        strings: FxHashMap::default(),
        views: ArrayVec::new(),
        view_vars: ArrayVec::new(),
        mutable_vars: ArrayVec::new(),
        appendable_arrays,
        blocks,
        registers: [[None; 3]; MAX_REGISTERS],
        operands: [[None; 3]; MAX_LOOP_OPERANDS],
        callee_stack: Vec::new(),
        dirty,
        remaining,
        exits: Vec::new(),
        ssa_ranges: FxHashMap::default(),
        outer_reg_ranges: [None; MAX_REGISTERS],
        outer_proven_ops: Vec::new(),
        callee_proven_spans: FxHashMap::default(),
        callee_proven_positive: FxHashMap::default(),
        outer_preemption_budgeted: false,
        outer_hoisted_iters: None,
        callee_hoisted_iters: None,
        ssa_low_mask: FxHashMap::default(),
        ssa_rshift: FxHashMap::default(),
        ssa_compares: FxHashMap::default(),
        block_ranges: FxHashMap::default(),
        block_clean_ranges: FxHashMap::default(),
        checked_addr: FxHashMap::default(),
        loaded_elems: FxHashMap::default(),
        callee_grew_arrays: 0,
        non_aliased_ro: 0,
        clean_ro_arrays: 0,
        last_store: None,
        expr_cse: FxHashMap::default(),
        wide_mac_dirty: None,
        wide_mac_dirty_written: false,
        wide_mac_dirty_branches: Vec::new(),
        pending_dirty: None,
        peeled_headers: FxHashMap::default(),
        peeled_forward_clean_max: FxHashMap::default(),
        outer_neg_zero_obs: Emitter::compute_outer_neg_zero_obs(site),
        proven: Vec::new(),
        proven_start: 0,
        preemption_guarded: false,
        hoisted_remaining: None,
        unit_mul_reg: None,
        lsr_vars: Vec::new(),
        lsr_accesses: Vec::new(),
        lsr_backedge: None,
        lsr_loaded_elems: FxHashMap::default(),
        truncate_ops: Vec::new(),
        truncate_start: 0,
        ir_budget_exceeded: false,
    };
    emitter.prologue_fast(limit_init, miss);
    if emitter.ir_budget_exceeded {
        return None;
    }
    let prune_dirty_branches = (!emitter.wide_mac_dirty_written)
        .then(|| std::mem::take(&mut emitter.wide_mac_dirty_branches));

    builder.switch_to_block(miss);
    let zero = builder.ins().iconst(types::I32, 0);
    builder.ins().return_(&[zero]);
    builder.seal_all_blocks();
    builder.finalize();

    if let Some(branches) = prune_dirty_branches
        && !branches.is_empty()
    {
        prune_dead_wide_mac_dirty_blocks(&mut context.func, &branches);
    }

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
    function: Option<&FastFunction<'_>>,
) -> Option<Kernel> {
    // Loops with captured `Source::Binding` inputs (e.g. closure numerical kernels)
    // already pay a C helper call per binding in `prologue_fast` and benefit from
    // keeping zero call instructions in the compiled loop function (`Mode::Standard`)
    // for optimal FP/GPR register allocation across long iteration counts.
    let has_binding_inputs = layout
        .inputs
        .iter()
        .any(|input| matches!(input.source, Source::Binding(_)));
    let has_fp_inputs = layout
        .inputs
        .iter()
        .any(|input| matches!(input.kind, Kind::Double));
    let prefer_standard_fp_bindings = has_binding_inputs && has_fp_inputs;
    if site.has_calls
        || site.use_deopt
        || layout.phase_count > 1
        || !layout.mutable_props.is_empty()
        || !layout.array_aliases.is_empty()
        || layout.arrays.iter().any(|array| array.is_boxed())
        || (!prefer_standard_fp_bindings && function.is_some())
    {
        let function = function?;
        let realm_id = function.realm.jit_identity();
        let (fast_code, deps) = compile_fast(tier, site, &layout, function)?;
        return Some(Kernel {
            entry: None,
            fast_entry: Some(fast_code),
            realm_id,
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

    let blocks = create_loop_blocks(&mut builder, site, &layout);

    let dirty = builder.declare_var(types::I64);
    let remaining = builder.declare_var(types::I64);
    let mut emitter = Emitter {
        builder: &mut builder,
        site,
        layout: &layout,
        mode: Mode::Standard { activation },
        remainder,
        inputs: Vec::new(),
        strings: FxHashMap::default(),
        views: ArrayVec::new(),
        view_vars: ArrayVec::new(),
        mutable_vars: ArrayVec::new(),
        appendable_arrays: 0,
        blocks,
        registers: [[None; 3]; MAX_REGISTERS],
        operands: [[None; 3]; MAX_LOOP_OPERANDS],
        callee_stack: Vec::new(),
        dirty,
        remaining,
        exits: Vec::new(),
        ssa_ranges: FxHashMap::default(),
        outer_reg_ranges: [None; MAX_REGISTERS],
        outer_proven_ops: Vec::new(),
        callee_proven_spans: FxHashMap::default(),
        callee_proven_positive: FxHashMap::default(),
        outer_preemption_budgeted: false,
        outer_hoisted_iters: None,
        callee_hoisted_iters: None,
        ssa_low_mask: FxHashMap::default(),
        ssa_rshift: FxHashMap::default(),
        ssa_compares: FxHashMap::default(),
        block_ranges: FxHashMap::default(),
        block_clean_ranges: FxHashMap::default(),
        checked_addr: FxHashMap::default(),
        loaded_elems: FxHashMap::default(),
        callee_grew_arrays: 0,
        non_aliased_ro: 0,
        clean_ro_arrays: 0,
        last_store: None,
        expr_cse: FxHashMap::default(),
        wide_mac_dirty: None,
        wide_mac_dirty_written: false,
        wide_mac_dirty_branches: Vec::new(),
        pending_dirty: None,
        peeled_headers: FxHashMap::default(),
        peeled_forward_clean_max: FxHashMap::default(),
        outer_neg_zero_obs: Emitter::compute_outer_neg_zero_obs(site),
        proven: Vec::new(),
        proven_start: 0,
        preemption_guarded: false,
        hoisted_remaining: None,
        unit_mul_reg: None,
        lsr_vars: Vec::new(),
        lsr_accesses: Vec::new(),
        lsr_backedge: None,
        lsr_loaded_elems: FxHashMap::default(),
        truncate_ops: Vec::new(),
        truncate_start: 0,
        ir_budget_exceeded: false,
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
        realm_id: 0,
        deps: KernelDeps::default(),
        inputs: layout.inputs.into_iter().collect(),
        register_inputs,
        arrays: layout.arrays,
        exits,
    })
}

/// When `wide_mac_dirty` is never written after its `0` initialization, replace
/// every dirty-limb `brif` with a direct jump to the clean path and remove all
/// unreachable fallback blocks so Cranelift skips compiling them and does not
/// keep outer values live across dead cold edges.
fn prune_dead_wide_mac_dirty_blocks(
    func: &mut cranelift_codegen::ir::Function,
    branches: &[(cranelift_codegen::ir::Inst, Block)],
) {
    for &(brif_inst, clean_block) in branches {
        func.dfg.replace(brif_inst).jump(clean_block, &[]);
    }
    let Some(entry) = func.layout.entry_block() else {
        return;
    };
    let cfg = cranelift_codegen::flowgraph::ControlFlowGraph::with_function(func);
    let mut reachable = FxHashSet::default();
    let mut worklist = vec![entry];
    reachable.insert(entry);
    while let Some(block) = worklist.pop() {
        for succ in cfg.succ_iter(block) {
            if reachable.insert(succ) {
                worklist.push(succ);
            }
        }
    }
    let dead_blocks: Vec<Block> = func
        .layout
        .blocks()
        .filter(|block| !reachable.contains(block))
        .collect();
    for block in dead_blocks {
        let insts: Vec<_> = func.layout.block_insts(block).collect();
        for inst in insts {
            func.layout.remove_inst(inst);
        }
        func.layout.remove_block(block);
    }
}

/// Maximum existing `roots.len` allowed on fast loop entry when unrooted
/// inputs may push up to `input_count` prologue roots and exit writebacks may
/// root up to `MAX_REGISTERS` outputs.
const fn fast_entry_roots_limit(input_count: usize) -> Option<usize> {
    MAX_ROOTS.checked_sub(MAX_REGISTERS.saturating_add(input_count))
}

#[cfg(test)]
mod tests {
    use std::{
        cell::{Cell, UnsafeCell},
        mem::MaybeUninit,
    };

    use super::*;

    fn fast_entry_allows(roots_len: usize, input_count: usize) -> bool {
        fast_entry_roots_limit(input_count).is_some_and(|limit| roots_len <= limit)
    }

    #[test]
    fn fast_entry_roots_limit_reserves_input_and_output_headroom() {
        let zero_inputs = fast_entry_roots_limit(0).expect("zero inputs fit");
        assert_eq!(zero_inputs, MAX_ROOTS - MAX_REGISTERS);

        let inputs = 4;
        let nonzero_inputs = fast_entry_roots_limit(inputs).expect("nonzero inputs fit");
        assert_eq!(nonzero_inputs, zero_inputs - inputs);
        assert!(nonzero_inputs < zero_inputs);

        // Both edges around the computed limit.
        assert!(fast_entry_allows(nonzero_inputs, inputs));
        assert!(!fast_entry_allows(nonzero_inputs + 1, inputs));

        // Exact max-input boundary vs. impossible budgets (including overflow).
        let max_inputs = MAX_ROOTS - MAX_REGISTERS;
        assert_eq!(fast_entry_roots_limit(max_inputs), Some(0));
        assert!(fast_entry_allows(0, max_inputs));
        assert!(!fast_entry_allows(1, max_inputs));
        assert_eq!(fast_entry_roots_limit(max_inputs + 1), None);
        assert!(!fast_entry_allows(0, max_inputs + 1));
        assert_eq!(fast_entry_roots_limit(MAX_ROOTS), None);
        assert_eq!(fast_entry_roots_limit(usize::MAX), None);

        // Entering at the limit preserves full `MAX_REGISTERS` output headroom
        // after all prologue inputs push roots; one past the limit exhausts
        // `RootSlots` before every output is rooted.
        {
            let roots = RootSlots {
                len: Cell::new(0),
                slots: std::array::from_fn(|_| UnsafeCell::new(MaybeUninit::uninit())),
            };
            for _ in 0..nonzero_inputs {
                assert!(!roots.push(JsValue::undefined()).is_null());
            }
            for _ in 0..inputs {
                assert!(!roots.push(JsValue::undefined()).is_null());
            }
            assert_eq!(MAX_ROOTS - roots.len.get(), MAX_REGISTERS);
            for _ in 0..MAX_REGISTERS {
                assert!(!roots.push(JsValue::undefined()).is_null());
            }
            assert!(roots.is_full());
            assert!(roots.push(JsValue::undefined()).is_null());
        }
        {
            let roots = RootSlots {
                len: Cell::new(0),
                slots: std::array::from_fn(|_| UnsafeCell::new(MaybeUninit::uninit())),
            };
            for _ in 0..=nonzero_inputs {
                assert!(!roots.push(JsValue::undefined()).is_null());
            }
            for _ in 0..inputs {
                assert!(!roots.push(JsValue::undefined()).is_null());
            }
            assert_eq!(MAX_ROOTS - roots.len.get(), MAX_REGISTERS - 1);
            for _ in 0..(MAX_REGISTERS - 1) {
                assert!(!roots.push(JsValue::undefined()).is_null());
            }
            assert!(roots.push(JsValue::undefined()).is_null());
        }
    }
}
