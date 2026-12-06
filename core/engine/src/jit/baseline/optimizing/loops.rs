//! On-stack entry into loops over numbers and numeric arrays.
//!
//! A kernel runs a whole loop, including its inner loops, on unboxed values.
//! It cannot call, allocate, collect, or write anything but existing numeric
//! array elements. Its entry can therefore read bindings, named properties
//! and array lengths once, and borrow each array until the kernel returns.
//! Inside the loop, only bounds and arithmetic representations need checks.
//!
//! A check that fails comes before any effect of its bytecode. The kernel
//! then returns that bytecode, and the boxed code resumes there.

use std::{
    cell::{Cell, RefCell},
    mem::MaybeUninit,
    ptr,
};

use arrayvec::ArrayVec;
use boa_ast::scope::BindingLocatorScope;
use boa_gc::{Finalize, Gc, Trace};
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, JumpTableData, MemFlags, SigRef, Value, condcodes::IntCC, types,
};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;
use rustc_hash::FxHashMap;

use crate::{
    Context, JsObject, JsValue,
    builtins::function::{OrdinaryFunction, ThisMode},
    environments::Environment,
    jit::{compile_clock::CompileClock, with_native_backend},
    object::{
        IndexedProperties,
        shape::{Shape, slot::SlotAttributes},
    },
    property::PropertyKey,
    string::StaticJsStrings,
    vm::{
        CodeBlock, NativeInheritedSlot, NativeNamedSlot, NativeOwnCache, NativeOwnSnapshot,
        opcode::{
            GetName, GetNameGlobal, Instruction, RegisterOperand, This, try_read_by_name_or_chain,
        },
        read_data_through_chain,
    },
};

use super::{
    super::{
        Operation,
        primitive::{Binary, Primitive},
    },
    HOT_LOOP_ITERATIONS, LoopDeopt, Snapshot as OptSnapshot, Tier, Value as NativeValue,
};

mod analysis;
mod bounds;
mod emit;
#[cfg(all(test, not(feature = "trace")))]
mod tests;

use analysis::Layout;

const MAX_REGISTERS: usize = 64;
const MAX_OPERATIONS: usize = 256;
/// Maximum loop bytecodes for an optimizing-tier plan site. Each site emits a
/// per-operation jump table in `graph::emit`, so huge loops rarely pay back
/// their compile-time CFG cost.
const MAX_PLAN_OPERATIONS: usize = 80;
const MAX_EXITS: usize = 8;
const MAX_INPUTS: usize = 32;
const MAX_ARRAYS: usize = 8;
const MAX_SITES: usize = 128;
const MAX_CALL_ARGS: usize = 8;
const MAX_LOOP_OPERANDS: usize = 12;
const MAX_CALLEE_OPERATIONS: usize = 128;
/// Each distinct set of input types needs its own kernel.
const MAX_KERNELS: usize = 4;
/// Rejected layouts and replaced kernels also count as attempts.
const MAX_ATTEMPTS: u8 = 8;
/// Cranelift instructions generated for all kernels.
const MAX_WORK: usize = 100_000;
/// Sentinel resume code signaling a full optimizing-tier deoptimization with
/// outer/callee snapshot(s) already populated on `optimizing::Activation`.
pub(super) const DEOPT_RESUME_CODE: u32 = u32::MAX;

/// Iterations that repay one kernel entry.
const ENTRY_COST: i32 = 2;
/// Iterations that repay leaving a kernel at a failed check.
const FAILURE_COST: i32 = 6;
const MAX_BALANCE: i32 = 64;
const RETRY_ITERATIONS: u32 = 512;

type Entry = extern "C" fn(*mut Activation) -> u32;
type FastEntry = extern "C" fn(
    *mut super::Activation,
    *mut NativeValue,
    u64,
    *const JsValue,
    *const JsValue,
    *mut u64,
) -> u32;

pub(in crate::jit::baseline) struct Loops {
    sites: Vec<Box<[Site]>>,
    pub(super) threshold: u32,
    work: usize,
}

impl Finalize for Loops {}

// SAFETY: `Loops` traces every `Site` retained in `self.sites`.
unsafe impl Trace for Loops {
    boa_gc::custom_trace!(this, mark, {
        for sites in &this.sites {
            for site in sites {
                mark(site);
            }
        }
    });
}

impl Loops {
    pub(super) fn new(threshold: u32) -> Self {
        Self {
            sites: Vec::new(),
            // Forced optimization also enters loops after a few iterations.
            threshold: if threshold < 8 {
                threshold
            } else {
                (HOT_LOOP_ITERATIONS as u32).saturating_mul(4)
            },
            work: 0,
        }
    }

    /// Find the loops in a function that a kernel could run.
    pub(in crate::jit::baseline) fn collect(
        &self,
        code: &CodeBlock,
        operations: &[Operation],
    ) -> Box<[Site]> {
        if code.register_count as usize > MAX_REGISTERS {
            return Box::default();
        }
        let mut ranges = FxHashMap::<u32, usize>::default();
        for (index, operation) in operations.iter().enumerate() {
            for &target in operation.targets.iter().filter(|pc| **pc <= operation.pc) {
                ranges.insert(target, index);
            }
        }
        if ranges.is_empty() {
            return Box::default();
        }
        let live = Liveness::new(code, operations);
        let capacity = MAX_SITES.saturating_sub(self.sites.iter().map(|sites| sites.len()).sum());
        let mut sites: Vec<_> = ranges
            .into_iter()
            .filter_map(|(header, last)| {
                Site::new(operations, &live, header, last, self.threshold, false)
            })
            .collect();
        sites.sort_unstable_by_key(|site| site.header);
        sites.truncate(capacity);
        sites.into_boxed_slice()
    }

    /// Collect kernel-eligible loop sites for an optimizing-tier [`super::graph::Plan`].
    pub(super) fn collect_for_plan(code: &CodeBlock, operations: &[Operation]) -> Box<[Site]> {
        if code.register_count as usize > MAX_REGISTERS {
            return Box::default();
        }
        let mut ranges = FxHashMap::<u32, usize>::default();
        for (index, operation) in operations.iter().enumerate() {
            for &target in operation.targets.iter().filter(|pc| **pc <= operation.pc) {
                ranges.insert(target, index);
            }
        }
        if ranges.is_empty() {
            return Box::default();
        }
        let live = Liveness::new(code, operations);
        let range_count = ranges.len();
        let mut sites: Vec<_> = ranges
            .into_iter()
            .filter_map(|(header, last)| {
                let site = Site::new(operations, &live, header, last, 1, true)?;
                site.validate_plan_site(code, operations).then_some(site)
            })
            .collect();
        if sites.len() < range_count {
            // Functions with outer non-kernel loops (e.g. inner carry loops) wait a
            // few arrivals so 0-iteration loops do not trigger kernel compilation.
            for site in &sites {
                site.countdown.set(8);
            }
        }
        // Drop strictly-nested inner loop sites whose entire body is already
        // covered by an enclosing call-containing site (`Mode::Fast`, which
        // refills preemption in place and never preemption-exits into the inner
        // loop). Non-call 2D loops (`Mode::Standard`) keep their inner sites so
        // preemption exits can resume inside the inner loop kernel.
        if sites.len() > 1 {
            let ranges: Vec<(u32, u32)> = sites
                .iter()
                .map(|s| {
                    let min_pc = s.operations.iter().map(|o| o.pc).min().unwrap_or(s.header);
                    let max_pc = s.operations.iter().map(|o| o.pc).max().unwrap_or(s.header);
                    (min_pc, max_pc)
                })
                .collect();
            let mut keep = vec![true; sites.len()];
            for i in 0..sites.len() {
                let (i_min, i_max) = ranges[i];
                for j in 0..sites.len() {
                    if i == j || !sites[j].has_calls {
                        continue;
                    }
                    let (j_min, j_max) = ranges[j];
                    if j_min <= i_min
                        && i_max <= j_max
                        && sites[j].header != sites[i].header
                        && sites[i]
                            .operations
                            .iter()
                            .all(|op| sites[j].operations.iter().any(|outer| outer.pc == op.pc))
                    {
                        keep[i] = false;
                        break;
                    }
                }
            }
            let mut idx = 0;
            sites.retain(|_| {
                let k = keep[idx];
                idx += 1;
                k
            });
        }
        sites.sort_unstable_by_key(|site| site.header);
        let has_f64_ic = code
            .element_ic
            .iter()
            .any(|ic| ic.indexed_kind() == Some(crate::vm::IndexedKind::DenseF64));
        if !has_f64_ic {
            let site_is_primary = |site: &Site| {
                let has_inner_backedge = site.operations.iter().enumerate().any(|(idx, op)| {
                    idx + 1 < site.operations.len()
                        && std::iter::once(op.next)
                            .chain(op.branch)
                            .any(|target| matches!(target, Target::Inside(t) if t <= idx))
                });
                let has_bindings = site
                    .operations
                    .iter()
                    .any(|op| matches!(op.step, Step::Hoisted(_, Source::Binding(_))));
                site.has_calls || has_inner_backedge || has_bindings
            };
            let any_primary = sites.iter().any(site_is_primary);
            if !any_primary && (sites.len() < range_count || sites.len() >= 2) {
                sites.clear();
            }
        }
        sites.into_boxed_slice()
    }

    /// Keep sites at the addresses embedded in their function's code.
    pub(in crate::jit::baseline) fn retain(&mut self, sites: Box<[Site]>) {
        self.sites.push(sites);
    }
}

/// The registers each bytecode can still read.
struct Liveness(FxHashMap<u32, u64>);

impl Liveness {
    fn new(code: &CodeBlock, operations: &[Operation]) -> Self {
        if !code.handlers.is_empty() {
            // A handler can read any register after an exception.
            return Self(operations.iter().map(|op| (op.pc, u64::MAX)).collect());
        }
        let effects: Vec<_> = operations
            .iter()
            .map(|op| effects(&op.instruction))
            .collect();
        let mut live = FxHashMap::<u32, u64>::default();
        loop {
            let mut changed = false;
            for (op, (reads, writes)) in operations.iter().zip(&effects).rev() {
                let at = |pc: &u32| live.get(pc).copied().unwrap_or(0);
                let mut after = op.targets.iter().map(at).fold(0, |all, set| all | set);
                if !matches!(op.instruction, Instruction::Jump { .. }) {
                    after |= at(&op.next);
                }
                let before = reads | (after & !writes);
                changed |= live.insert(op.pc, before) != Some(before);
            }
            if !changed {
                return Self(live);
            }
        }
    }

    fn at(&self, pc: u32) -> u64 {
        self.0.get(&pc).copied().unwrap_or(u64::MAX)
    }
}

fn bit(register: impl Into<usize>) -> u64 {
    1 << register.into()
}

/// The registers an instruction can read and always writes. An instruction
/// that this function does not recognize can read all of them.
fn effects(instruction: &Instruction) -> (u64, u64) {
    use Instruction as I;
    if let Some(step) = Step::decode(instruction, true) {
        return step.effects();
    }
    match *instruction {
        I::GetArgument { dst, .. }
        | I::PopIntoRegister { dst }
        | I::SetRegisterFromAccumulator { dst } => (0, bit(dst)),
        I::PushFromRegister { src } | I::SetAccumulator { src } => (bit(src), 0),
        I::SetPropertyByName { object, value, .. } => (bit(object) | bit(value), 0),
        I::Call { .. } | I::New { .. } | I::Pop | I::CheckReturn | I::Return => (0, 0),
        _ => (u64::MAX, 0),
    }
}

fn successors(op: &Operation) -> impl Iterator<Item = u32> + '_ {
    let next = (!matches!(
        op.instruction,
        Instruction::Jump { .. } | Instruction::Return
    ))
    .then_some(op.next);
    next.into_iter().chain(op.targets.iter().copied())
}

/// A bytecode that a kernel can run. Register operands are below 64.
#[derive(Clone, Copy)]
enum Step {
    Constant(u8, Kind, u64),
    Move(u8, u8),
    Binary(u8, u8, u8, Binary),
    Remainder(u8, u8, u8),
    Update(u8, u8, i32),
    Negate(u8),
    Not(u8),
    Int32(u8, u8),
    /// Branch when the numbers satisfy the inverted condition.
    Compare(u8, u8, IntCC),
    /// Branch when the value's truth equals the flag.
    Test(u8, bool),
    /// The flag marks an access that also converts its key.
    Load(u8, u8, u8, bool),
    Store(u8, u8, u8),
    /// The flag marks a read of `length`.
    Named(u8, u8, u32, bool),
    Hoisted(u8, Source),
    Push(u8),
    Pop(Option<u8>),
    Call(u8),
    Iteration,
    Jump,
}

impl Step {
    fn decode(instruction: &Instruction, allow_calls: bool) -> Option<Self> {
        use Instruction as I;
        let reg = |register: RegisterOperand| {
            u8::try_from(u32::from(register))
                .ok()
                .filter(|register| usize::from(*register) < MAX_REGISTERS)
        };
        let compare = |dst, lhs, rhs, condition| {
            Some(Self::Binary(
                reg(dst)?,
                reg(lhs)?,
                reg(rhs)?,
                Binary::Compare(condition),
            ))
        };
        match *instruction {
            I::Mod { dst, lhs, rhs } => Some(Self::Remainder(reg(dst)?, reg(lhs)?, reg(rhs)?)),
            I::Neg { value } => Some(Self::Negate(reg(value)?)),
            I::LogicalNot { value } => Some(Self::Not(reg(value)?)),
            I::ToInt32 { dst, src } => Some(Self::Int32(reg(dst)?, reg(src)?)),
            I::Eq { dst, lhs, rhs } => compare(dst, lhs, rhs, IntCC::Equal),
            I::NotEq { dst, lhs, rhs } => compare(dst, lhs, rhs, IntCC::NotEqual),
            I::This { dst } => Some(Self::Hoisted(reg(dst)?, Source::This)),
            I::GetName { dst, binding_index } => Some(Self::Hoisted(
                reg(dst)?,
                Source::Binding(binding_index.into()),
            )),
            I::GetNameGlobal {
                dst,
                binding_index,
                ic_index,
            } => Some(Self::Hoisted(
                reg(dst)?,
                Source::Global {
                    code: 0,
                    binding: binding_index.into(),
                    ic: ic_index.into(),
                },
            )),
            I::GetPropertyByName {
                dst,
                value,
                ic_index,
            } => Some(Self::Named(reg(dst)?, reg(value)?, ic_index.into(), false)),
            I::GetPropertyByNameWithThis {
                dst,
                receiver,
                value,
                ic_index,
            } if u32::from(receiver) == u32::from(value) => {
                Some(Self::Named(reg(dst)?, reg(value)?, ic_index.into(), false))
            }
            I::GetLengthProperty {
                dst,
                value,
                ic_index,
            } => Some(Self::Named(reg(dst)?, reg(value)?, ic_index.into(), true)),
            I::GetPropertyByValue {
                dst,
                key,
                receiver,
                object,
                ..
            } if u32::from(receiver) == u32::from(object) => {
                Some(Self::Load(reg(dst)?, reg(object)?, reg(key)?, false))
            }
            I::GetPropertyByValuePush {
                dst,
                key,
                receiver,
                object,
                ..
            } if u32::from(receiver) == u32::from(object) => {
                Some(Self::Load(reg(dst)?, reg(object)?, reg(key)?, true))
            }
            I::SetPropertyByValue {
                value,
                key,
                receiver,
                object,
                ..
            } if u32::from(receiver) == u32::from(object) => {
                Some(Self::Store(reg(object)?, reg(key)?, reg(value)?))
            }
            I::PushFromRegister { src } if allow_calls => Some(Self::Push(reg(src)?)),
            I::PopIntoRegister { dst } if allow_calls => Some(Self::Pop(Some(reg(dst)?))),
            I::Pop if allow_calls => Some(Self::Pop(None)),
            I::Call { argument_count }
                if allow_calls && usize::from(argument_count) <= MAX_CALL_ARGS =>
            {
                Some(Self::Call(u32::from(argument_count) as u8))
            }
            I::IncrementLoopIteration => Some(Self::Iteration),
            I::Jump { .. } => Some(Self::Jump),
            // These bytecodes also leave their operand in place.
            _ => match Primitive::from_instruction(instruction)? {
                Primitive::Constant(dst, bits) => {
                    // SAFETY: the decoder only builds non-owning constants.
                    let value = unsafe { JsValue::from_jit_primitive(bits) };
                    let kind = Kind::of_primitive(&value)?;
                    Some(Self::Constant(reg(dst)?, kind, kind.encode(&value)?))
                }
                Primitive::Move(dst, src) => Some(Self::Move(reg(dst)?, reg(src)?)),
                Primitive::Update(dst, src, delta) => {
                    Some(Self::Update(reg(dst)?, reg(src)?, delta))
                }
                Primitive::Binary(dst, lhs, rhs, operation) => {
                    Some(Self::Binary(reg(dst)?, reg(lhs)?, reg(rhs)?, operation))
                }
                Primitive::IntegerBranch(lhs, rhs, condition) => {
                    Some(Self::Compare(reg(lhs)?, reg(rhs)?, condition))
                }
                Primitive::BooleanBranch(src, sense) => Some(Self::Test(reg(src)?, sense)),
                Primitive::NullishBranch(..) => None,
            },
        }
    }

    fn effects(self) -> (u64, u64) {
        match self {
            Self::Constant(dst, ..) | Self::Hoisted(dst, _) | Self::Pop(Some(dst)) => (0, bit(dst)),
            Self::Move(dst, src)
            | Self::Update(dst, src, _)
            | Self::Int32(dst, src)
            | Self::Named(dst, src, ..) => (bit(src), bit(dst)),
            Self::Binary(dst, lhs, rhs, _)
            | Self::Remainder(dst, lhs, rhs)
            | Self::Load(dst, lhs, rhs, _) => (bit(lhs) | bit(rhs), bit(dst)),
            Self::Negate(value) | Self::Not(value) => (bit(value), bit(value)),
            Self::Compare(lhs, rhs, _) => (bit(lhs) | bit(rhs), 0),
            Self::Test(src, _) | Self::Push(src) => (bit(src), 0),
            Self::Store(object, key, value) => (bit(object) | bit(key) | bit(value), 0),
            Self::Pop(None) | Self::Call(_) | Self::Iteration | Self::Jump => (0, 0),
        }
    }

    fn stack_effect(self, depth: usize) -> Option<usize> {
        match self {
            Self::Push(_) => Some(depth + 1),
            Self::Pop(_) => depth.checked_sub(1),
            Self::Call(argc) => depth.checked_sub(usize::from(argc) + 2).map(|d| d + 1),
            _ => Some(depth),
        }
    }
}

/// A bytecode inside an inlined leaf callee of a loop kernel.
#[derive(Clone, Copy)]
enum CalleeStep {
    Loop(Step),
    GetArgument(u8, u8),
    SetAccumulator(u8),
    FromAccumulator(u8),
    CheckReturn,
    Return,
}

impl CalleeStep {
    fn decode(instruction: &Instruction) -> Option<Self> {
        use Instruction as I;
        let reg = |register: RegisterOperand| {
            u8::try_from(u32::from(register))
                .ok()
                .filter(|register| usize::from(*register) < MAX_REGISTERS)
        };
        match *instruction {
            I::GetArgument { dst, index } => Some(Self::GetArgument(
                reg(dst)?,
                u8::try_from(u32::from(index)).ok()?,
            )),
            I::SetAccumulator { src } => Some(Self::SetAccumulator(reg(src)?)),
            I::SetRegisterFromAccumulator { dst } => Some(Self::FromAccumulator(reg(dst)?)),
            I::CheckReturn => Some(Self::CheckReturn),
            I::Return => Some(Self::Return),
            _ => {
                let step = Step::decode(instruction, false)?;
                if matches!(step, Step::Hoisted(_, Source::Binding(_))) {
                    return None;
                }
                Some(Self::Loop(step))
            }
        }
    }

    fn effects(self) -> (u64, u64) {
        match self {
            Self::Loop(step) => step.effects(),
            Self::GetArgument(dst, _) | Self::FromAccumulator(dst) => (0, bit(dst)),
            Self::SetAccumulator(src) => (bit(src), 0),
            Self::CheckReturn | Self::Return => (0, 0),
        }
    }
}

struct CalleeOperation {
    pc: u32,
    next: Option<usize>,
    branch: Option<usize>,
    step: CalleeStep,
    live: u64,
    wide: bool,
}

struct CalleePlan {
    code: Gc<CodeBlock>,
    register_count: u8,
    operations: Box<[CalleeOperation]>,
}

impl CalleePlan {
    fn new(code: &Gc<CodeBlock>, callee_wide: &FxHashMap<(u64, u32), bool>) -> Option<Self> {
        if !code.is_ordinary()
            || code.is_class_constructor()
            || !code.handlers.is_empty()
            || code.has_function_scope()
            || code.has_binding_identifier()
            || code.this_mode == ThisMode::Lexical
            || code.register_count as usize > MAX_REGISTERS
        {
            return None;
        }
        let baseline = super::super::Plan::new(code).ok()?;
        if baseline.operations.is_empty() || baseline.operations.len() > MAX_CALLEE_OPERATIONS {
            return None;
        }
        let find = |pc: u32| {
            baseline
                .operations
                .binary_search_by_key(&pc, |op| op.pc)
                .ok()
        };
        let mut operations = Vec::with_capacity(baseline.operations.len());
        let mut has_return = false;
        for op in &baseline.operations {
            let step = CalleeStep::decode(&op.instruction)?;
            has_return |= matches!(step, CalleeStep::Return);
            let branch = match op.targets.as_slice() {
                [] => None,
                [pc] => Some(find(*pc)?),
                _ => return None,
            };
            let (next, branch) = match step {
                CalleeStep::Loop(Step::Jump) => (Some(branch?), None),
                CalleeStep::Return => (None, None),
                _ => (find(op.next), branch),
            };
            let wide = callee_wide
                .get(&(code.debug_id, op.pc))
                .copied()
                .unwrap_or(false);
            operations.push(CalleeOperation {
                pc: op.pc,
                next,
                branch,
                step,
                live: 0,
                wide,
            });
        }
        if !has_return {
            return None;
        }
        loop {
            let mut changed = false;
            for index in (0..operations.len()).rev() {
                let op = &operations[index];
                let (reads, writes) = op.step.effects();
                let mut after = 0_u64;
                if let Some(next) = op.next {
                    after |= operations[next].live;
                }
                if let Some(branch) = op.branch {
                    after |= operations[branch].live;
                }
                let before = reads | (after & !writes);
                if before != op.live {
                    operations[index].live = before;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        Some(Self {
            code: Gc::clone(code),
            register_count: code.register_count as u8,
            operations: operations.into_boxed_slice(),
        })
    }

    fn is_inlinable(code: &CodeBlock) -> bool {
        if !code.is_ordinary()
            || code.is_class_constructor()
            || !code.handlers.is_empty()
            || code.has_function_scope()
            || code.has_binding_identifier()
            || code.this_mode == ThisMode::Lexical
            || code.register_count as usize > MAX_REGISTERS
        {
            return false;
        }
        let Ok(baseline) = super::super::Plan::new(code) else {
            return false;
        };
        if baseline.operations.is_empty() || baseline.operations.len() > MAX_CALLEE_OPERATIONS {
            return false;
        }
        let mut has_return = false;
        for op in &baseline.operations {
            let Some(step) = CalleeStep::decode(&op.instruction) else {
                return false;
            };
            has_return |= matches!(step, CalleeStep::Return);
            if op.targets.len() > 1 {
                return false;
            }
        }
        has_return
    }
}

/// The unboxed representation of a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Int,
    Double,
    Bool,
    Undefined,
    /// An object that an input holds.
    Object(u8),
}

impl Kind {
    fn of_primitive(value: &JsValue) -> Option<Self> {
        if value.as_integer32().is_some() {
            Some(Self::Int)
        } else if value.is_number() {
            Some(Self::Double)
        } else if value.is_boolean() {
            Some(Self::Bool)
        } else {
            value.is_undefined().then_some(Self::Undefined)
        }
    }

    /// Unbox a value of this kind without changing the number it denotes.
    fn encode(self, value: &JsValue) -> Option<u64> {
        match self {
            Self::Int => value.as_i32().map(|value| u64::from(value as u32)),
            Self::Double => value.as_number().map(f64::to_bits),
            Self::Bool => value.as_boolean().map(u64::from),
            Self::Undefined => value.is_undefined().then_some(0),
            Self::Object(_) => value.is_object().then_some(0),
        }
    }

    /// Unbox a [`NativeValue`] directly without touching or cloning `JsValue`s.
    #[inline]
    fn encode_native(self, value: NativeValue) -> Option<u64> {
        use std::cmp::Ordering;

        let kind = value.bits & JsValue::JIT_KIND_MASK;
        match self {
            Self::Int => match kind.cmp(&JsValue::JIT_INT32_TAG) {
                Ordering::Equal => Some(u64::from(value.bits as u32)),
                Ordering::Less => {
                    let float = f64::from_bits(value.bits);
                    let int = float as i32;
                    // Bit equality also rejects `-0.0`, whose sign bit differs from `+0.0`.
                    (f64::from(int).to_bits() == value.bits).then_some(u64::from(int as u32))
                }
                Ordering::Greater => None,
            },
            Self::Double => match kind.cmp(&JsValue::JIT_INT32_TAG) {
                Ordering::Less => Some(value.bits),
                Ordering::Equal => Some(f64::from(value.bits as i32).to_bits()),
                Ordering::Greater => None,
            },
            Self::Bool => {
                if value.bits == JsValue::from(false).jit_bits() {
                    Some(0)
                } else if value.bits == JsValue::from(true).jit_bits() {
                    Some(1)
                } else {
                    None
                }
            }
            Self::Undefined => (value.bits == JsValue::undefined().jit_bits()).then_some(0),
            Self::Object(_) => {
                (kind == JsValue::JIT_FIRST_POINTER_TAG && !value.owner.is_null()).then_some(0)
            }
        }
    }

    /// Re-box a kernel output register directly into a [`NativeValue`].
    #[inline]
    fn decode_native(self, raw: u64, inputs: &[NativeValue]) -> NativeValue {
        match self {
            Self::Int => NativeValue {
                bits: JsValue::JIT_INT32_TAG | u64::from(raw as u32),
                owner: ptr::null(),
            },
            Self::Double => NativeValue {
                bits: JsValue::new(f64::from_bits(raw)).jit_bits(),
                owner: ptr::null(),
            },
            Self::Bool => NativeValue {
                bits: JsValue::from(raw != 0).jit_bits(),
                owner: ptr::null(),
            },
            Self::Undefined => NativeValue {
                bits: JsValue::undefined().jit_bits(),
                owner: ptr::null(),
            },
            Self::Object(input) => inputs[usize::from(input)],
        }
    }
}

pub(super) struct OptimizedLoopEnv<'a> {
    activation: &'a super::Activation,
    function: &'a super::Function,
    registers: &'a mut [NativeValue],
    receiver: NativeValue,
    callee: *const JsValue,
}

impl OptimizedLoopEnv<'_> {
    #[inline]
    fn root_value(&self, value: JsValue) -> Option<NativeValue> {
        let bits = value.jit_bits();
        if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
            let owner = self.activation.roots.push(value);
            if owner.is_null() {
                return None;
            }
            Some(NativeValue { bits, owner })
        } else {
            Some(NativeValue {
                bits,
                owner: ptr::null(),
            })
        }
    }
}

fn read_named_in_code(
    code: &CodeBlock,
    object: &JsObject,
    ic: u32,
    length: bool,
) -> Option<JsValue> {
    if length && object.is_array() {
        return Some(object.try_borrow().ok()?.properties().storage[0].clone());
    }
    if !object.uses_ordinary_named_reads() {
        return None;
    }
    let cache = &code.ic[ic as usize];
    let own = {
        let borrowed = object.try_borrow().ok()?;
        cache.read_data(&borrowed)
    };
    own.or_else(|| cache.read_chain_value(object))
        .or_else(|| read_data_through_chain(object, cache))
}

fn read_binding_optimized(
    function: &super::Function,
    callee: *const JsValue,
    index: u32,
) -> Option<JsValue> {
    if !super::graph::binding_env_unpoisoned_ref(callee, function.realm.environment()) {
        return None;
    }
    let locator = &function.code().bindings[index as usize];
    match locator.scope() {
        BindingLocatorScope::GlobalDeclarative => {
            function.realm.environment().get(locator.binding_index())
        }
        BindingLocatorScope::Stack(env_index) => {
            // SAFETY: callee owner remains live for the activation.
            let object = (unsafe { callee.as_ref() })?.as_object_borrowed()?;
            if !OrdinaryFunction::is_function_object(&object) || object.try_borrow().is_err() {
                return None;
            }
            let ordinary = object.downcast_ref::<OrdinaryFunction>()?;
            let Environment::Declarative(environment) =
                ordinary.environments.get(env_index as usize)?
            else {
                return None;
            };
            if environment.is_function() && environment.poisoned() {
                return None;
            }
            environment.get(locator.binding_index())
        }
        BindingLocatorScope::GlobalObject => None,
    }
}

fn read_global_in_code(
    function: &super::Function,
    callee: *const JsValue,
    code: &CodeBlock,
    index: u32,
    ic: u32,
    is_callee_code: bool,
) -> Option<JsValue> {
    if !code.bindings[index as usize].is_global() {
        return None;
    }
    if is_callee_code {
        if function.realm.environment().poisoned() {
            return None;
        }
    } else if !super::graph::binding_env_unpoisoned_ref(callee, function.realm.environment()) {
        return None;
    }
    let global = function.realm.global_object();
    if !global.uses_ordinary_property_reads() {
        return None;
    }
    let cache = &code.ic[ic as usize];
    let cached = {
        let borrowed = global.try_borrow().ok()?;
        cache.read_data(&borrowed)
    };
    cached.or_else(|| read_data_through_chain(global, cache))
}

/// A value that stays the same for as long as a kernel runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Register(u8),
    This,
    Binding(u32),
    Global {
        /// `0` for the outer function's `CodeBlock`; `1 + k` for `callee_codes[k]`.
        code: u16,
        binding: u32,
        ic: u32,
    },
    /// A named data property, or the `length`, of an earlier input.
    Named {
        object: u8,
        /// `0` for the outer function's `CodeBlock`; `1 + k` for `callee_codes[k]`.
        code: u16,
        ic: u32,
        length: bool,
    },
}

impl Source {
    /// Read the value without any effect that JavaScript can observe.
    fn read(self, context: &Context, inputs: &[JsValue]) -> Option<JsValue> {
        match self {
            Self::Register(register) => Some(context.vm.get_register(register.into()).clone()),
            Self::This => This::try_read(context),
            Self::Binding(index) => GetName::try_read(index.into(), context),
            Self::Global {
                code: 0,
                binding,
                ic,
            } => GetNameGlobal::try_read(binding.into(), ic.into(), context),
            Self::Named {
                object,
                code: 0,
                ic,
                length,
            } => {
                let object = &inputs[usize::from(object)];
                if length {
                    try_read_by_name_or_chain::<true>(object, context, ic.into())
                } else {
                    try_read_by_name_or_chain::<false>(object, context, ic.into())
                }
            }
            Self::Global { .. } | Self::Named { .. } => None,
        }
    }

    /// Cold-path read for layout inference from an optimizing-tier frame.
    fn read_optimized_value(
        self,
        env: &OptimizedLoopEnv<'_>,
        inputs: &[JsValue],
        callee_codes: &[Gc<CodeBlock>],
    ) -> Option<JsValue> {
        let resolve_code = |code: u16| -> (&CodeBlock, bool) {
            if code == 0 {
                (env.function.code(), false)
            } else {
                (&callee_codes[usize::from(code - 1)], true)
            }
        };
        match self {
            Self::Register(register) => {
                // SAFETY: spilled register owners remain live for the activation.
                Some(unsafe { env.registers[usize::from(register)].clone_value() })
            }
            Self::This => {
                if !env.function.code().strict()
                    && !unsafe { env.receiver.owner.as_ref() }.is_some_and(JsValue::is_object)
                {
                    return None;
                }
                // SAFETY: receiver owner remains live for the activation.
                Some(unsafe { env.receiver.clone_value() })
            }
            Self::Binding(index) => read_binding_optimized(env.function, env.callee, index),
            Self::Global { code, binding, ic } => {
                let (block, is_callee) = resolve_code(code);
                read_global_in_code(env.function, env.callee, block, binding, ic, is_callee)
            }
            Self::Named {
                object,
                code,
                ic,
                length,
            } => {
                let object = inputs[usize::from(object)].as_object_borrowed()?;
                let (block, _) = resolve_code(code);
                read_named_in_code(block, &object, ic, length)
            }
        }
    }

    /// Hot-path read for executing a compiled kernel directly from an optimizing-tier frame.
    #[inline]
    fn read_optimized_native(
        self,
        env: &OptimizedLoopEnv<'_>,
        inputs: &[NativeValue],
    ) -> Option<NativeValue> {
        match self {
            Self::Register(register) => Some(env.registers[usize::from(register)]),
            Self::This => {
                if !env.function.code().strict()
                    && !unsafe { env.receiver.owner.as_ref() }.is_some_and(JsValue::is_object)
                {
                    return None;
                }
                Some(env.receiver)
            }
            Self::Binding(index) => {
                env.root_value(read_binding_optimized(env.function, env.callee, index)?)
            }
            Self::Global {
                code: 0,
                binding,
                ic,
            } => env.root_value(read_global_in_code(
                env.function,
                env.callee,
                env.function.code(),
                binding,
                ic,
                false,
            )?),
            Self::Named {
                object,
                code: 0,
                ic,
                length,
            } => {
                // SAFETY: earlier input owners stay live for the entire activation.
                let object = (unsafe { inputs[usize::from(object)].owner.as_ref() })?
                    .as_object_borrowed()?;
                env.root_value(read_named_in_code(
                    env.function.code(),
                    &object,
                    ic,
                    length,
                )?)
            }
            Self::Global { .. } | Self::Named { .. } => None,
        }
    }
}

struct Input {
    source: Source,
    kind: Kind,
}

/// The element representation of a borrowed array.
#[derive(Clone, Copy)]
struct Array {
    input: u8,
    element: Kind,
}

impl Array {
    fn element(object: &JsObject) -> Option<Kind> {
        if !object.is_array() {
            return None;
        }
        match object.try_borrow().ok()?.properties().indexed_properties {
            IndexedProperties::DenseI32(_) => Some(Kind::Int),
            IndexedProperties::DenseF64(_) => Some(Kind::Double),
            _ => None,
        }
    }
}

struct LoopOperation {
    pc: u32,
    next_pc: u32,
    /// The index of the next bytecode, or a resume point outside the loop.
    next: Target,
    branch: Option<Target>,
    step: Step,
    live: u64,
    depth: u8,
    /// An integer result left its range, so this bytecode uses doubles.
    wide: Cell<bool>,
    overflowed: Cell<bool>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    Inside(usize),
    Outside(usize),
}

/// A loop header that generated code can enter a kernel at.
pub(in crate::jit::baseline) struct Site {
    /// Header arrivals until the next attempt to enter a kernel.
    countdown: Cell<u32>,
    /// Direct Cranelift fast-entry for the active kernel, or null.
    fast_entry: Cell<*const u8>,
    pub(in crate::jit::baseline) header: u32,
    has_calls: bool,
    use_deopt: bool,
    operations: Box<[LoopOperation]>,
    /// Indices into `operations` that can be resumed via the caller's switch
    /// table (`index == 0` is always slot 0).
    resumable_ops: Box<[usize]>,
    /// Compact resume slot for each operation index (`u16::MAX` if non-resumable).
    op_to_resume_slot: Box<[u16]>,
    /// Bytecodes outside the loop that its branches reach.
    exits: ArrayVec<(u32, u64), MAX_EXITS>,
    kernels: RefCell<ArrayVec<Kernel, MAX_KERNELS>>,
    /// Overflow/widening state for inlined callee bytecodes `(code.debug_id, pc)`.
    /// `false` = overflowed once; `true` = widened to `f64`.
    callee_wide: RefCell<FxHashMap<(u64, u32), bool>>,
    attempts: Cell<u8>,
    balance: Cell<i32>,
    retry: Cell<u32>,
}

impl Site {
    fn new(
        operations: &[Operation],
        live: &Liveness,
        mut header: u32,
        last: usize,
        threshold: u32,
        allow_calls: bool,
    ) -> Option<Self> {
        let find = |pc: u32| operations.binary_search_by_key(&pc, |op| op.pc).ok();
        let first = find(header)?;
        if last - first >= MAX_OPERATIONS {
            return None;
        }
        let range = &operations[first..=last];
        // Only the bytecodes that can return to the header belong to the loop.
        let mut member = vec![false; range.len()];
        loop {
            let mut changed = false;
            for (index, op) in range.iter().enumerate().rev() {
                let returns = successors(op).any(|pc| {
                    pc == header
                        || find(pc).is_some_and(|target| {
                            target > first && target <= last && member[target - first]
                        })
                });
                changed |= returns && !member[index];
                member[index] |= returns;
            }
            if !changed {
                break;
            }
        }
        if !member[0] {
            return None;
        }

        let mut indices = vec![None; range.len()];
        let mut count = 0;
        for (index, _) in member.iter().enumerate().filter(|(_, member)| **member) {
            indices[index] = Some(count);
            count += 1;
        }
        let mut exits = ArrayVec::<(u32, u64), MAX_EXITS>::new();
        let mut target = |pc: u32| {
            let index = find(pc)?;
            if let Some(Some(inside)) = index
                .checked_sub(first)
                .and_then(|index| indices.get(index))
            {
                return Some(Target::Inside(*inside));
            }
            let position = exits.iter().position(|(exit, _)| *exit == pc);
            if let Some(position) = position {
                return Some(Target::Outside(position));
            }
            exits.try_push((pc, live.at(pc))).ok()?;
            Some(Target::Outside(exits.len() - 1))
        };

        let mut iterates = false;
        let mut has_calls = false;
        let mut loop_operations = Vec::with_capacity(count);
        for (op, _) in range.iter().zip(&member).filter(|(_, member)| **member) {
            let step = Step::decode(&op.instruction, allow_calls)?;
            iterates |= matches!(step, Step::Iteration);
            has_calls |= matches!(step, Step::Call(_));
            let branch = match op.targets.as_slice() {
                [] => None,
                [pc] => Some(target(*pc)?),
                _ => return None,
            };
            let next = if matches!(step, Step::Jump) {
                branch?
            } else {
                target(op.next)?
            };
            loop_operations.push(LoopOperation {
                pc: op.pc,
                next_pc: op.next,
                next,
                branch: if matches!(step, Step::Jump) {
                    None
                } else {
                    branch
                },
                step,
                live: live.at(op.pc),
                depth: 0,
                wide: Cell::new(false),
                overflowed: Cell::new(false),
            });
        }
        if !iterates {
            return None;
        }
        // Boa compiles `for (init; cond; update) body` as:
        //   Jump -> cond; [update]; cond -> exit; IncrementLoopIteration; body; Jump -> update
        // When `first - 1` is an unconditional jump to `cond` inside the loop,
        // `0..k` (`update`) is straight-line without calls/iterations/branches,
        // and no edge from outside the loop targets any loop op other than `cond`,
        // rotate the loop so `header = cond` (index 0). Iteration 0 then enters
        // the loop kernel directly instead of executing boxed outside it.
        // Skip rotation for nested 2D non-call loops where keeping the inner
        // loop's preheader layout untouched avoids register-pressure overhead.
        let has_inner_backedge = loop_operations.iter().enumerate().any(|(idx, op)| {
            idx + 1 < loop_operations.len()
                && std::iter::once(op.next)
                    .chain(op.branch)
                    .any(|target| matches!(target, Target::Inside(t) if t <= idx))
        });
        if first > 0
            && (has_calls || !has_inner_backedge)
            && let Instruction::Jump { address } = operations[first - 1].instruction
            && let Some(entry_abs) = find(u32::from(address))
            && entry_abs > first
            && entry_abs <= last
            && let Some(k) = indices[entry_abs - first]
            && k > 0
        {
            let update_straight_line = (0..k).all(|idx| {
                let op = &loop_operations[idx];
                op.branch.is_none()
                    && op.next == Target::Inside(idx + 1)
                    && !matches!(op.step, Step::Iteration | Step::Call(_))
            });
            let entry_pc = operations[entry_abs].pc;
            let single_entry = update_straight_line
                && operations.iter().enumerate().all(|(op_idx, op)| {
                    if op_idx >= first && op_idx <= last && member[op_idx - first] {
                        return true;
                    }
                    successors(op).all(|succ| {
                        succ == entry_pc
                            || find(succ)
                                .is_none_or(|t| !(t >= first && t <= last && member[t - first]))
                    })
                });
            if single_entry {
                let len = loop_operations.len();
                let remap = |target: Target| match target {
                    Target::Inside(idx) => Target::Inside((idx + len - k) % len),
                    Target::Outside(exit) => Target::Outside(exit),
                };
                loop_operations.rotate_left(k);
                for op in &mut loop_operations {
                    op.next = remap(op.next);
                    op.branch = op.branch.map(remap);
                }
                header = entry_pc;
            }
        }
        if allow_calls {
            let mut depths: Vec<Option<u8>> = vec![None; loop_operations.len()];
            depths[0] = Some(0);
            let mut work = vec![0_usize];
            while let Some(index) = work.pop() {
                let depth = usize::from(depths[index].expect("visited op"));
                let op = &loop_operations[index];
                let after = op.step.stack_effect(depth)?;
                if after > MAX_LOOP_OPERANDS {
                    return None;
                }
                let after_u8 = after as u8;
                for succ in std::iter::once(op.next).chain(op.branch) {
                    match succ {
                        Target::Outside(_) => {
                            if after_u8 != 0 {
                                return None;
                            }
                        }
                        Target::Inside(target_idx) => {
                            if let Some(existing) = depths[target_idx] {
                                if existing != after_u8 {
                                    return None;
                                }
                            } else {
                                depths[target_idx] = Some(after_u8);
                                work.push(target_idx);
                            }
                        }
                    }
                }
            }
            for (op, depth) in loop_operations.iter_mut().zip(depths) {
                op.depth = depth?;
            }
        }
        let has_bindings = loop_operations
            .iter()
            .any(|op| matches!(op.step, Step::Hoisted(_, Source::Binding(_))));
        let use_deopt = allow_calls && !has_bindings;
        let mut resumable_ops = Vec::new();
        let mut op_to_resume_slot = vec![u16::MAX; loop_operations.len()];
        op_to_resume_slot[0] = 0;
        resumable_ops.push(0);
        if !has_calls && !use_deopt {
            for (index, op) in loop_operations.iter().enumerate().skip(1) {
                let can_fail = match op.step {
                    Step::Binary(_, _, _, Binary::Compare(_))
                    | Step::Constant(..)
                    | Step::Move(..)
                    | Step::Not(..)
                    | Step::Compare(..)
                    | Step::Test(..)
                    | Step::Named(..)
                    | Step::Hoisted(..)
                    | Step::Push(..)
                    | Step::Pop(..)
                    | Step::Jump => false,
                    Step::Binary(..)
                    | Step::Remainder(..)
                    | Step::Update(..)
                    | Step::Negate(..)
                    | Step::Int32(..)
                    | Step::Load(..)
                    | Step::Store(..)
                    | Step::Call(..)
                    | Step::Iteration => true,
                };
                if can_fail {
                    op_to_resume_slot[index] = resumable_ops.len() as u16;
                    resumable_ops.push(index);
                }
            }
        }
        Some(Self {
            countdown: Cell::new(threshold),
            fast_entry: Cell::new(ptr::null()),
            header,
            has_calls,
            use_deopt,
            operations: loop_operations.into_boxed_slice(),
            resumable_ops: resumable_ops.into_boxed_slice(),
            op_to_resume_slot: op_to_resume_slot.into_boxed_slice(),
            exits,
            kernels: RefCell::default(),
            callee_wide: RefCell::default(),
            attempts: Cell::new(0),
            balance: Cell::new(0),
            retry: Cell::new(RETRY_ITERATIONS),
        })
    }

    /// Filter out loop sites that cannot pay back their `graph::emit` jump-table
    /// and CFG compile cost: oversized loops, loops whose element ICs already
    /// observed non-dense storage, and call-containing loops whose call sites
    /// statically or via seeded ICs cannot be inlined.
    fn validate_plan_site(&self, code: &CodeBlock, operations: &[Operation]) -> bool {
        use crate::vm::IndexedKind;

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Producer {
            Unknown,
            Undefined,
            Binding,
            Global,
            Named(u32),
            CallResult,
            Other,
        }

        if self.operations.len() > MAX_PLAN_OPERATIONS {
            return false;
        }

        let has_load = self
            .operations
            .iter()
            .any(|op| matches!(op.step, Step::Load(..)));
        let has_store = self
            .operations
            .iter()
            .any(|op| matches!(op.step, Step::Store(..)));
        if !self.has_calls && !has_load && !has_store && operations.len() > 150 {
            return false;
        }
        for op in &self.operations {
            let Ok(idx) = operations.binary_search_by_key(&op.pc, |o| o.pc) else {
                continue;
            };
            match operations[idx].instruction {
                Instruction::GetPropertyByValue { ic_index, .. }
                | Instruction::GetPropertyByValuePush { ic_index, .. } => {
                    if let Some(IndexedKind::DenseElement | IndexedKind::SparseData) = code
                        .element_ic
                        .get(usize::from(ic_index))
                        .and_then(crate::vm::ElementIC::indexed_kind)
                    {
                        return false;
                    }
                }
                Instruction::SetPropertyByValue { ic_index, .. } => {
                    match code
                        .element_ic
                        .get(usize::from(ic_index))
                        .and_then(crate::vm::ElementIC::indexed_kind)
                    {
                        Some(IndexedKind::DenseElement) => return false,
                        Some(IndexedKind::SparseData)
                            if has_load || self.has_calls || self.operations.len() > 10 =>
                        {
                            return false;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }

        if !self.has_calls {
            if has_load && has_store && self.operations.len() > 12 {
                let mut load_objs = 0_u64;
                let mut store_objs = 0_u64;
                let mut has_dec = false;
                let mut has_inc = false;
                for op in &self.operations {
                    match op.step {
                        Step::Load(_, obj, _, _) => load_objs |= bit(usize::from(obj)),
                        Step::Store(obj, _, _) => store_objs |= bit(usize::from(obj)),
                        Step::Update(_, _, -1) => has_dec = true,
                        Step::Update(_, _, 1) => has_inc = true,
                        _ => {}
                    }
                }
                if has_dec && !has_inc && (load_objs & store_objs) == 0 {
                    return false;
                }
            }
            return true;
        }

        let merge = |a: Producer, b: Producer| {
            if a == b {
                a
            } else if a == Producer::CallResult || b == Producer::CallResult {
                Producer::CallResult
            } else {
                Producer::Other
            }
        };

        let count = self.operations.len();
        let mut reg_in: Vec<Option<[Producer; MAX_REGISTERS]>> = vec![None; count];
        let mut stack_in: Vec<Option<ArrayVec<Producer, MAX_LOOP_OPERANDS>>> = vec![None; count];
        reg_in[0] = Some([Producer::Unknown; MAX_REGISTERS]);
        stack_in[0] = Some(ArrayVec::new());
        let mut work = vec![0_usize];

        while let Some(index) = work.pop() {
            let mut regs = reg_in[index].expect("visited regs");
            let mut stack = stack_in[index].clone().expect("visited stack");
            let op = &self.operations[index];
            match op.step {
                Step::Constant(dst, Kind::Undefined, _) => {
                    regs[usize::from(dst)] = Producer::Undefined;
                }
                Step::Hoisted(dst, Source::Binding(_)) => {
                    regs[usize::from(dst)] = Producer::Binding;
                }
                Step::Hoisted(dst, Source::Global { .. }) => {
                    regs[usize::from(dst)] = Producer::Global;
                }
                Step::Named(dst, obj, ic, length) => {
                    if regs[usize::from(obj)] == Producer::CallResult {
                        return false;
                    }
                    regs[usize::from(dst)] = if length {
                        Producer::Other
                    } else {
                        Producer::Named(ic)
                    };
                }
                Step::Load(dst, obj, _, _) => {
                    if regs[usize::from(obj)] == Producer::CallResult {
                        return false;
                    }
                    regs[usize::from(dst)] = Producer::Other;
                }
                Step::Store(obj, _, _) => {
                    if regs[usize::from(obj)] == Producer::CallResult {
                        return false;
                    }
                }
                Step::Move(dst, src) => {
                    regs[usize::from(dst)] = regs[usize::from(src)];
                }
                Step::Push(src) => {
                    let _ = stack.try_push(regs[usize::from(src)]);
                }
                Step::Pop(dst) => {
                    let popped = stack.pop().unwrap_or(Producer::Other);
                    if let Some(dst) = dst {
                        regs[usize::from(dst)] = if popped == Producer::CallResult {
                            Producer::CallResult
                        } else {
                            Producer::Other
                        };
                    }
                }
                Step::Call(argc) => {
                    let needed = usize::from(argc) + 2;
                    if stack.len() < needed {
                        return false;
                    }
                    let base = stack.len() - needed;
                    let recv = stack[base];
                    let callee = stack[base + 1];
                    if callee == Producer::Binding || recv == Producer::CallResult {
                        return false;
                    }
                    if !code.strict()
                        && (recv == Producer::Undefined
                            || (callee == Producer::Global && recv == Producer::Unknown))
                    {
                        return false;
                    }
                    let is_void = match op.next {
                        Target::Inside(next_idx) => match self.operations[next_idx].step {
                            Step::Pop(None) => true,
                            Step::Pop(Some(dst)) => {
                                let next_live = match self.operations[next_idx].next {
                                    Target::Inside(after) => self.operations[after].live,
                                    Target::Outside(exit) => self.exits[exit].1,
                                };
                                (next_live & bit(usize::from(dst))) == 0
                            }
                            _ => false,
                        },
                        Target::Outside(_) => false,
                    };
                    let has_dec = self
                        .operations
                        .iter()
                        .any(|op| matches!(op.step, Step::Update(_, _, -1)));
                    let has_inc = self
                        .operations
                        .iter()
                        .any(|op| matches!(op.step, Step::Update(_, _, 1)));
                    let reject_unseeded = is_void
                        || (recv == Producer::Global && !has_store)
                        || (!has_load && has_store && has_dec && !has_inc);
                    if let Producer::Named(ic) = callee {
                        if let Some(ic_ref) = code.ic.get(ic as usize) {
                            let inherited = ic_ref.native_inherited_slots();
                            let own = ic_ref.native_own_snapshots();
                            if !inherited.is_empty() && own.is_empty() {
                                let any_inlinable = inherited.iter().any(|slot| {
                                    let Some(obj) = slot.value.as_object_borrowed() else {
                                        return false;
                                    };
                                    if !OrdinaryFunction::is_function_object(&obj)
                                        || obj.try_borrow().is_err()
                                    {
                                        return false;
                                    }
                                    let Some(ord) = obj.downcast_ref::<OrdinaryFunction>() else {
                                        return false;
                                    };
                                    if ord.environments.len() != 0 {
                                        return false;
                                    }
                                    ord.compiled_code_gc()
                                        .is_some_and(|c| CalleePlan::is_inlinable(&c))
                                });
                                if !any_inlinable {
                                    return false;
                                }
                            } else if reject_unseeded {
                                return false;
                            }
                        } else if reject_unseeded {
                            return false;
                        }
                    } else if reject_unseeded {
                        return false;
                    }
                    stack.truncate(base);
                    let _ = stack.try_push(Producer::CallResult);
                }
                step => {
                    let (_, writes) = step.effects();
                    let mut mask = writes;
                    while mask != 0 {
                        let reg = mask.trailing_zeros() as usize;
                        regs[reg] = Producer::Other;
                        mask &= mask - 1;
                    }
                }
            }
            for succ in std::iter::once(op.next).chain(op.branch) {
                let Target::Inside(target_idx) = succ else {
                    continue;
                };
                match (&mut reg_in[target_idx], &mut stack_in[target_idx]) {
                    (None, None) => {
                        reg_in[target_idx] = Some(regs);
                        stack_in[target_idx] = Some(stack.clone());
                        work.push(target_idx);
                    }
                    (Some(existing_regs), Some(existing_stack)) => {
                        let mut changed = false;
                        for (slot, &incoming) in existing_regs.iter_mut().zip(&regs) {
                            let merged = merge(*slot, incoming);
                            if merged != *slot {
                                *slot = merged;
                                changed = true;
                            }
                        }
                        for (slot, &incoming) in existing_stack.iter_mut().zip(&stack) {
                            let merged = merge(*slot, incoming);
                            if merged != *slot {
                                *slot = merged;
                                changed = true;
                            }
                        }
                        if changed {
                            work.push(target_idx);
                        }
                    }
                    _ => unreachable!("reg_in and stack_in stay in sync"),
                }
            }
        }
        true
    }

    pub(super) const fn has_calls(&self) -> bool {
        self.has_calls || self.use_deopt
    }

    pub(in crate::jit::baseline) fn signature(
        builder: &mut FunctionBuilder<'_>,
        module: &impl Module,
    ) -> SigRef {
        let ptr = module.target_config().pointer_type();
        let mut signature = module.make_signature();
        signature.params.extend([AbiParam::new(ptr); 2]);
        signature.returns.push(AbiParam::new(types::I32));
        builder.import_signature(signature)
    }

    /// Count an arrival at the header, and enter a kernel when it is due.
    /// Every register is in the VM frame here and at each resume point.
    pub(in crate::jit::baseline) fn emit(
        &self,
        builder: &mut FunctionBuilder<'_>,
        signature: SigRef,
        context: Value,
        blocks: &FxHashMap<u32, Block>,
        exit: Block,
    ) {
        let interpret = builder.create_block();
        let attempt = builder.create_block();
        builder.set_cold_block(attempt);
        let ptr = builder.func.dfg.value_type(context);
        let counter = builder
            .ins()
            .iconst(ptr, self.countdown.as_ptr() as usize as i64);
        let remaining = builder
            .ins()
            .load(types::I32, MemFlags::trusted(), counter, 0);
        let remaining = builder.ins().iadd_imm(remaining, -1);
        builder
            .ins()
            .store(MemFlags::trusted(), remaining, counter, 0);
        builder.ins().brif(remaining, interpret, &[], attempt, &[]);

        builder.switch_to_block(attempt);
        let site = builder
            .ins()
            .iconst(ptr, ptr::from_ref(self) as usize as i64);
        let entry = builder
            .ins()
            .iconst(ptr, enter as *const () as usize as i64);
        let call = builder
            .ins()
            .call_indirect(signature, entry, &[context, site]);
        let resume = builder.inst_results(call)[0];
        let preempt = builder.create_block();
        builder.set_cold_block(preempt);
        let resume_points: Vec<_> = std::iter::once(interpret)
            .chain(
                self.operation_pcs()
                    .chain(self.exits.iter().map(|(pc, _)| *pc))
                    .map(|pc| blocks[&pc]),
            )
            .chain(std::iter::once(preempt))
            .map(|block| builder.func.dfg.block_call(block, &[]))
            .collect();
        let table = builder.create_jump_table(JumpTableData::new(resume_points[0], &resume_points));
        builder.ins().br_table(resume, table);

        builder.switch_to_block(preempt);
        let status = builder
            .ins()
            .iconst(types::I64, crate::jit::JIT_BREAK_BIT as i64);
        builder.ins().jump(exit, &[status.into()]);

        builder.switch_to_block(interpret);
    }

    pub(super) fn countdown_ptr(&self) -> *const u32 {
        self.countdown.as_ptr()
    }

    pub(super) fn fast_entry_ptr(&self) -> *const *const u8 {
        self.fast_entry.as_ptr()
    }

    pub(super) fn read_registers(&self) -> u64 {
        self.operations
            .iter()
            .fold(0, |mask, op| mask | op.step.effects().0)
    }

    pub(super) fn written_registers(&self) -> u64 {
        self.operations
            .iter()
            .fold(0, |mask, op| mask | op.step.effects().1)
    }

    pub(super) fn spill_registers(&self) -> u64 {
        self.operations[0].live & (self.read_registers() | self.written_registers())
    }

    pub(super) fn normal_exit_written_registers(&self) -> Option<u64> {
        self.exits
            .first()
            .map(|(_, live)| *live & self.written_registers())
    }

    pub(super) fn operation_pcs(&self) -> impl Iterator<Item = u32> + '_ {
        self.resumable_ops
            .iter()
            .map(|&index| self.operations[index].pc)
    }

    pub(super) fn exit_pcs(&self) -> impl Iterator<Item = u32> + '_ {
        self.exits.iter().map(|(pc, _)| *pc)
    }

    pub(super) fn all_pcs_in(&self, blocks: &FxHashMap<u32, Block>) -> bool {
        self.operations
            .iter()
            .map(|op| op.pc)
            .chain(self.exit_pcs())
            .all(|pc| blocks.contains_key(&pc))
    }

    /// The operand of the jump table for a resume point. Zero means that no
    /// kernel ran.
    fn resume_point(&self, target: Target) -> u32 {
        let index = match target {
            Target::Inside(index) => {
                let slot = self.op_to_resume_slot[index];
                debug_assert_ne!(slot, u16::MAX, "resuming at non-resumable loop op");
                usize::from(slot)
            }
            Target::Outside(index) => self.resumable_ops.len() + index,
        };
        index as u32 + 1
    }

    fn preempt_resume_point(&self) -> u32 {
        (self.resumable_ops.len() + self.exits.len() + 1) as u32
    }

    fn preempt_resume_point_for(&self, target: Target) -> u32 {
        let offset = match target {
            Target::Inside(index) => {
                let slot = self.op_to_resume_slot[index];
                debug_assert_ne!(slot, u16::MAX, "preempting at non-resumable loop op");
                usize::from(slot)
            }
            Target::Outside(index) => self.resumable_ops.len() + index,
        };
        (self.resumable_ops.len() + self.exits.len() + 1 + offset) as u32
    }

    fn target_pc(&self, target: Target) -> u32 {
        match target {
            Target::Inside(index) => self.operations[index].pc,
            Target::Outside(index) => self.exits[index].0,
        }
    }

    fn enter(&self, context: &mut Context, tier: &mut Tier) -> Option<LoopEnterOutcome> {
        let exit = {
            let kernels = self.kernels.borrow();
            kernels.iter().find_map(|kernel| kernel.run(context))
        };
        let exit = if let Some(exit) = exit {
            exit
        } else {
            if self.kernels.borrow().is_full() || self.attempts.get() >= MAX_ATTEMPTS {
                self.delay();
                return None;
            }
            self.attempts.set(self.attempts.get() + 1);
            let clock = CompileClock::start();
            let kernel = Layout::new(self, context)
                .and_then(|layout| emit::compile(tier, self, layout, None));
            Tier::record_compile_time(&mut tier.stats, clock);
            let Some(exit) = kernel.and_then(|kernel| {
                tier.stats.loop_compiled += 1;
                let exit = kernel.run(context);
                self.kernels.borrow_mut().push(kernel);
                exit
            }) else {
                self.delay();
                return None;
            };
            exit
        };

        tier.stats.loop_entries += 1;
        tier.stats.loop_iterations = tier.stats.loop_iterations.saturating_add(exit.iterations);
        if exit.failed == Some(Failure::Preempt) {
            self.countdown.set(1);
            return Some(LoopEnterOutcome::Preempt(exit.target));
        }
        tier.stats.loop_exits += u64::from(exit.failed.is_some());
        if let Some(Failure::Overflow) = exit.failed
            && let Target::Inside(index) = exit.target
        {
            let op = &self.operations[index];
            if op.overflowed.replace(true) {
                // Another kernel can keep this result as a double.
                op.wide.set(true);
                self.kernels.borrow_mut().clear();
                self.fast_entry.set(ptr::null());
            }
        }

        self.update_balance(&exit);
        Some(LoopEnterOutcome::Resume(self.resume_point(exit.target)))
    }

    fn update_balance(&self, exit: &Completed) {
        let iterations = i32::try_from(exit.iterations).unwrap_or(i32::MAX);
        let cost = ENTRY_COST
            + if exit.failed.is_some() {
                FAILURE_COST
            } else {
                0
            };
        let balance = self
            .balance
            .get()
            .saturating_add(iterations)
            .saturating_sub(cost)
            .min(MAX_BALANCE);
        self.balance.set(balance);
        // A resume at the header without an iteration made no progress, and a
        // zero-iteration non-overflow guard failure in `use_deopt` mode forces
        // a full function deopt without making loop progress.
        if balance <= -MAX_BALANCE
            || (exit.iterations == 0
                && (exit.target == Target::Inside(0)
                    || (self.use_deopt && exit.failed == Some(Failure::Other))))
        {
            self.balance.set(0);
            self.delay();
        } else {
            self.countdown.set(1);
        }
    }

    #[cold]
    #[inline(never)]
    fn compile_optimized(
        &self,
        context: &mut Context,
        tier_ptr: *mut Tier,
        env: &mut OptimizedLoopEnv<'_>,
        loop_iterations: *mut u64,
    ) -> Option<CompiledOptimized> {
        if self.kernels.borrow().is_full() || self.attempts.get() >= MAX_ATTEMPTS {
            self.delay();
            return None;
        }
        let mut compile_with_tier = |tier: &mut Tier, context: &mut Context| {
            self.attempts.set(self.attempts.get() + 1);
            let clock = CompileClock::start();
            let kernel = Layout::new_optimized(self, env)
                .and_then(|layout| emit::compile(tier, self, layout, Some(env.function)));
            Tier::record_compile_time(&mut tier.stats, clock);
            let kernel = kernel?;
            tier.stats.loop_compiled += 1;
            if let Some(fast) = kernel.fast_entry {
                self.kernels.borrow_mut().push(kernel);
                return Some(CompiledOptimized::Fast(fast));
            }
            let exit = kernel.run_optimized(context, env, loop_iterations);
            self.kernels.borrow_mut().push(kernel);
            exit.map(CompiledOptimized::Standard)
        };
        if tier_ptr.is_null() {
            with_native_backend(context, |context, backend| {
                let tier = backend.optimizing.as_deref_mut()?;
                compile_with_tier(tier, context)
            })
            .flatten()
        } else {
            // SAFETY: non-materializing optimized entries run while `Tier::invoke` /
            // `Tier::invoke_prepared` holds exclusive access to `Tier` and never
            // re-enters `Tier` except through this cold non-reentrant helper.
            let tier = unsafe { &mut *tier_ptr };
            compile_with_tier(tier, context)
        }
    }

    /// Run the boxed loop for a while. Each delay is longer than the last.
    fn delay(&self) {
        let retry = self.retry.get();
        self.countdown.set(retry);
        self.retry.set(retry.saturating_mul(2));
        self.fast_entry.set(ptr::null());
    }
}

impl Finalize for Site {}

// SAFETY: `Site` traces every GC-managed dependency held by its compiled kernels.
unsafe impl Trace for Site {
    boa_gc::custom_trace!(this, mark, {
        for kernel in this.kernels.borrow().iter() {
            mark(&kernel.deps);
        }
    });
}

enum LoopEnterOutcome {
    Resume(u32),
    Preempt(Target),
}

enum CompiledOptimized {
    Fast(*const u8),
    Standard(Completed),
}

/// Fill a contiguous interval in one operation. The kernel proves that the
/// original stores visit every index exactly once and cannot be interrupted.
extern "C" fn fill_fast_dense(owner: *const JsValue, start: i64, end: i64, value: i32) -> u8 {
    if start < 0 || end <= start || end > i64::from(i32::MAX) {
        return 0;
    }
    // SAFETY: the guarded fast-entry inputs keep the array owner live.
    let Some(object) = (unsafe { owner.as_ref() }).and_then(JsValue::as_object_borrowed) else {
        return 0;
    };
    if !object.is_array() {
        return 0;
    }
    let Ok(mut array) = object.try_borrow_mut() else {
        return 0;
    };
    let (start, end) = (start as usize, end as usize);
    let properties = array.properties();
    let len = match &properties.indexed_properties {
        IndexedProperties::DenseI32(values) => values.len(),
        IndexedProperties::DenseF64(values) => values.len(),
        _ => return 0,
    };
    if start > len {
        return 0;
    }
    let mut new_length = None;
    if end > len {
        if !array.extensible
            || !ordinary_prototypes_without(&properties.shape, 4, &|map| {
                map.index_property_keys().len() != 0
            })
        {
            return 0;
        }
        let Some(slot) = properties.shape.lookup(&StaticJsStrings::LENGTH.into()) else {
            return 0;
        };
        if slot.attributes.is_accessor_descriptor() {
            return 0;
        }
        let Some(old_len) = properties.storage[slot.index as usize].as_number() else {
            return 0;
        };
        if end as f64 > old_len {
            if !slot.attributes.contains(SlotAttributes::WRITABLE) {
                return 0;
            }
            new_length = Some(slot.index as usize);
        }
    }
    let properties = array.properties_mut();
    if !properties
        .indexed_properties
        .fill_dense_range(start, end, &JsValue::new(value))
    {
        return 0;
    }
    if let Some(slot) = new_length {
        properties.storage[slot] = JsValue::new(end as i32);
    }
    1
}

enum DenseGrow {
    Denied,
    SameLength,
    GrowSlot(usize),
}

fn check_dense_grow<T: ?Sized>(
    array: &crate::object::Object<T>,
    start: usize,
    end: usize,
) -> DenseGrow {
    let properties = array.properties();
    let len = match &properties.indexed_properties {
        IndexedProperties::DenseI32(values) => values.len(),
        IndexedProperties::DenseF64(values) => values.len(),
        _ => return DenseGrow::Denied,
    };
    if start > len {
        return DenseGrow::Denied;
    }
    if end <= len {
        return DenseGrow::SameLength;
    }
    if !array.extensible
        || !ordinary_prototypes_without(&properties.shape, 4, &|map| {
            map.index_property_keys().len() != 0
        })
    {
        return DenseGrow::Denied;
    }
    let Some(slot) = properties.shape.lookup(&StaticJsStrings::LENGTH.into()) else {
        return DenseGrow::Denied;
    };
    if slot.attributes.is_accessor_descriptor() {
        return DenseGrow::Denied;
    }
    let Some(old_len) = properties.storage[slot.index as usize].as_number() else {
        return DenseGrow::Denied;
    };
    if end as f64 > old_len {
        if !slot.attributes.contains(SlotAttributes::WRITABLE) {
            return DenseGrow::Denied;
        }
        DenseGrow::GrowSlot(slot.index as usize)
    } else {
        DenseGrow::SameLength
    }
}

/// Copy a contiguous interval between dense arrays in one operation. Handles
/// growing the destination and aliased `src === dst` copies when the loop
/// direction matches non-propagating `memmove` (`copy_within`) semantics.
extern "C" fn copy_fast_dense(
    src_owner: *const JsValue,
    dst_owner: *const JsValue,
    src_start: i64,
    dst_start: i64,
    len: i64,
    stride_sign: i8,
) -> u8 {
    if src_start < 0 || dst_start < 0 || len <= 0 || (stride_sign != 1 && stride_sign != -1) {
        return 0;
    }
    let (Some(src_end), Some(dst_end)) = (src_start.checked_add(len), dst_start.checked_add(len))
    else {
        return 0;
    };
    if src_end > i64::from(i32::MAX) || dst_end > i64::from(i32::MAX) {
        return 0;
    }
    // SAFETY: the guarded fast-entry inputs keep both array owners live.
    let Some(src_obj) = (unsafe { src_owner.as_ref() }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    let Some(dst_obj) = (unsafe { dst_owner.as_ref() }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    if !src_obj.is_array() || !dst_obj.is_array() {
        return 0;
    }
    let (src_start, src_end, dst_start, dst_end) = (
        src_start as usize,
        src_end as usize,
        dst_start as usize,
        dst_end as usize,
    );

    if JsObject::equals(&src_obj, &dst_obj) {
        let overlaps = dst_start < src_end && src_start < dst_end;
        if overlaps && dst_start != src_start {
            if stride_sign > 0 && dst_start > src_start {
                return 0;
            }
            if stride_sign < 0 && dst_start < src_start {
                return 0;
            }
        }
        let Ok(mut array) = dst_obj.try_borrow_mut() else {
            return 0;
        };
        let cur_len = match &array.properties().indexed_properties {
            IndexedProperties::DenseI32(values) => values.len(),
            IndexedProperties::DenseF64(values) => values.len(),
            _ => return 0,
        };
        if src_end > cur_len {
            return 0;
        }
        let grow = check_dense_grow(&array, dst_start, dst_end);
        if matches!(grow, DenseGrow::Denied) {
            return 0;
        }
        let properties = array.properties_mut();
        match &mut properties.indexed_properties {
            IndexedProperties::DenseI32(values) => {
                if dst_end > values.len() {
                    values.resize(dst_end, 0);
                }
                if dst_start != src_start {
                    values.copy_within(src_start..src_end, dst_start);
                }
            }
            IndexedProperties::DenseF64(values) => {
                if dst_end > values.len() {
                    values.resize(dst_end, 0.0);
                }
                if dst_start != src_start {
                    values.copy_within(src_start..src_end, dst_start);
                }
            }
            _ => return 0,
        }
        if let DenseGrow::GrowSlot(slot) = grow {
            properties.storage[slot] = JsValue::new(dst_end as i32);
        }
        return 1;
    }

    let Ok(src_arr) = src_obj.try_borrow() else {
        return 0;
    };
    let Ok(mut dst_arr) = dst_obj.try_borrow_mut() else {
        return 0;
    };
    let src_len = match &src_arr.properties().indexed_properties {
        IndexedProperties::DenseI32(values) => values.len(),
        IndexedProperties::DenseF64(values) => values.len(),
        _ => return 0,
    };
    if src_end > src_len {
        return 0;
    }
    let grow = check_dense_grow(&dst_arr, dst_start, dst_end);
    if matches!(grow, DenseGrow::Denied) {
        return 0;
    }
    let dst_props = dst_arr.properties_mut();
    match (
        &src_arr.properties().indexed_properties,
        &mut dst_props.indexed_properties,
    ) {
        (IndexedProperties::DenseI32(src), IndexedProperties::DenseI32(dst)) => {
            if dst_end > dst.len() {
                if dst_start < dst.len() {
                    let mid = dst.len() - dst_start;
                    dst[dst_start..].copy_from_slice(&src[src_start..src_start + mid]);
                    dst.extend_from_slice(&src[src_start + mid..src_end]);
                } else {
                    dst.extend_from_slice(&src[src_start..src_end]);
                }
            } else {
                dst[dst_start..dst_end].copy_from_slice(&src[src_start..src_end]);
            }
        }
        (IndexedProperties::DenseF64(src), IndexedProperties::DenseF64(dst)) => {
            if dst_end > dst.len() {
                if dst_start < dst.len() {
                    let mid = dst.len() - dst_start;
                    dst[dst_start..].copy_from_slice(&src[src_start..src_start + mid]);
                    dst.extend_from_slice(&src[src_start + mid..src_end]);
                } else {
                    dst.extend_from_slice(&src[src_start..src_end]);
                }
            } else {
                dst[dst_start..dst_end].copy_from_slice(&src[src_start..src_end]);
            }
        }
        (IndexedProperties::DenseI32(src), IndexedProperties::DenseF64(dst)) => {
            if dst_end > dst.len() {
                dst.resize(dst_end, 0.0);
            }
            for (d, &s) in dst[dst_start..dst_end]
                .iter_mut()
                .zip(&src[src_start..src_end])
            {
                *d = f64::from(s);
            }
        }
        _ => return 0,
    }
    if let DenseGrow::GrowSlot(slot) = grow {
        dst_props.storage[slot] = JsValue::new(dst_end as i32);
    }
    1
}

fn unshadowed_index(shape: &Shape, key: &PropertyKey, remaining: u8) -> bool {
    ordinary_prototypes_without(shape, remaining, &|map| map.contains_key(key))
}

fn ordinary_prototypes_without(
    shape: &Shape,
    remaining: u8,
    contains: &impl Fn(&crate::object::PropertyMap) -> bool,
) -> bool {
    shape.with_prototype(|prototype| {
        let Some(prototype) = prototype else {
            return true;
        };
        remaining != 0
            && prototype.uses_ordinary_set_lookup()
            && prototype.try_borrow().is_ok_and(|object| {
                !contains(object.properties())
                    && ordinary_prototypes_without(object.shape(), remaining - 1, contains)
            })
    })
}

#[cold]
#[inline(never)]
#[allow(
    clippy::too_many_arguments,
    reason = "cold dense-append helper for fast loop kernels"
)]
extern "C" fn append_fast_dense(
    owners: *const *const JsValue,
    array_idx: usize,
    array_count: usize,
    index: i32,
    value_bits: u64,
    is_double: u8,
    out_view: *mut View,
) -> u64 {
    if index < 0 || array_idx >= array_count || array_count > MAX_ARRAYS {
        return 0;
    }
    // SAFETY: fast-entry prologue stores `array_count` live `*const JsValue` owners.
    let owners = unsafe { core::slice::from_raw_parts(owners, array_count) };
    let Some(object) =
        (unsafe { owners[array_idx].as_ref() }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    if !object.is_array() {
        return 0;
    }
    // Record every active view pointing to the same `JsObject` so the caller
    // refreshes all aliased `(data, len)` views after a potential reallocation.
    let mut aliased_mask = 1_u64 << array_idx;
    for (other_idx, &other_owner) in owners.iter().enumerate() {
        if other_idx != array_idx {
            let Some(other_obj) =
                (unsafe { other_owner.as_ref() }).and_then(JsValue::as_object_borrowed)
            else {
                return 0;
            };
            if JsObject::equals(&object, &other_obj) {
                aliased_mask |= 1_u64 << other_idx;
            }
        }
    }
    let Ok(mut array) = object.try_borrow_mut() else {
        return 0;
    };
    if !array.extensible {
        return 0;
    }
    let key = PropertyKey::from(index as u32);
    let (length_slot_index, grows) = {
        let properties = array.properties();
        if properties.contains_key(&key) {
            return 0;
        }
        let Some(length_slot) = properties.shape.lookup(&StaticJsStrings::LENGTH.into()) else {
            return 0;
        };
        if length_slot.attributes.is_accessor_descriptor() {
            return 0;
        }
        let Some(old_len) = properties.storage[length_slot.index as usize].as_number() else {
            return 0;
        };
        let grows = f64::from(index as u32) >= old_len;
        if grows && !length_slot.attributes.contains(SlotAttributes::WRITABLE) {
            return 0;
        }
        if !unshadowed_index(&properties.shape, &key, 4) {
            return 0;
        }
        (length_slot.index as usize, grows)
    };
    let properties = array.properties_mut();
    let view = match (&mut properties.indexed_properties, is_double) {
        (IndexedProperties::DenseI32(values), 0)
            if values.len() == index as usize && values.len() < i32::MAX as usize =>
        {
            values.push(value_bits as i32);
            View {
                data: values.as_mut_ptr().cast(),
                len: values.len() as u64,
            }
        }
        (IndexedProperties::DenseF64(values), 1)
            if values.len() == index as usize && values.len() < i32::MAX as usize =>
        {
            values.push(f64::from_bits(value_bits));
            View {
                data: values.as_mut_ptr().cast(),
                len: values.len() as u64,
            }
        }
        _ => return 0,
    };
    if grows {
        properties.storage[length_slot_index] = JsValue::new(index + 1);
    }
    // SAFETY: caller provides a writable `View` stack slot.
    unsafe { out_view.write(view) };
    aliased_mask
}

extern "C" fn read_fast_array_length(owner: *const JsValue, out_bits: *mut u64) -> u8 {
    // SAFETY: caller passes a live `JsValue` pointer and writable `u64` slot.
    let Some(object) = (unsafe { owner.as_ref() }).and_then(JsValue::as_object_borrowed) else {
        return 0;
    };
    if !object.is_array() {
        return 0;
    }
    let Ok(borrowed) = object.try_borrow() else {
        return 0;
    };
    let bits = borrowed.properties().storage[0].jit_bits();
    unsafe { out_bits.write(bits) };
    1
}

extern "C" fn read_fast_binding(
    activation_ptr: *mut super::Activation,
    function: *const super::Function,
    callee_owner: *const JsValue,
    binding: u32,
    out_bits: *mut u64,
    out_owner: *mut *const JsValue,
) -> u8 {
    // SAFETY: activation, function, and callee_owner remain live for this call.
    let (activation, function) = unsafe { (&*activation_ptr, &*function) };
    let Some(value) = read_binding_optimized(function, callee_owner, binding) else {
        return 0;
    };
    let bits = value.jit_bits();
    let owner = if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
        let slot = activation.roots.push(value);
        if slot.is_null() {
            return 0;
        }
        slot
    } else {
        ptr::null()
    };
    unsafe {
        out_bits.write(bits);
        out_owner.write(owner);
    }
    1
}

#[allow(
    clippy::too_many_arguments,
    reason = "cold global-read fallback for fast loop prologue"
)]
extern "C" fn read_fast_global_fallback(
    activation_ptr: *mut super::Activation,
    function: *const super::Function,
    callee_owner: *const JsValue,
    code: *const CodeBlock,
    binding: u32,
    ic: u32,
    is_callee: u8,
    out_bits: *mut u64,
    out_owner: *mut *const JsValue,
) -> u8 {
    // SAFETY: activation, function, code, and callee_owner remain live for this call.
    let (activation, function, code) = unsafe { (&*activation_ptr, &*function, &*code) };
    let Some(value) =
        read_global_in_code(function, callee_owner, code, binding, ic, is_callee != 0)
    else {
        return 0;
    };
    let bits = value.jit_bits();
    let owner = if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
        let slot = activation.roots.push(value);
        if slot.is_null() {
            return 0;
        }
        slot
    } else {
        ptr::null()
    };
    unsafe {
        out_bits.write(bits);
        out_owner.write(owner);
    }
    1
}

#[cold]
#[inline(never)]
extern "C" fn refill_fast_preemption(
    activation_ptr: *mut super::Activation,
    loop_iterations: *mut u64,
    unaccounted_iters: u64,
    add_to_loop_iters: u8,
) -> u64 {
    // SAFETY: the optimizing caller has exclusive access to activation and context.
    let context = unsafe { &mut *(*activation_ptr).context };
    let activation = unsafe { &*activation_ptr };
    if context.check_jit_preemption().is_err() {
        return 0;
    }
    activation.loop_iterations.set(
        activation
            .loop_iterations
            .get()
            .saturating_add(unaccounted_iters),
    );
    if add_to_loop_iters != 0 && !loop_iterations.is_null() {
        // SAFETY: emitter passes a live stack slot when loop iterations are tracked.
        unsafe {
            *loop_iterations = (*loop_iterations).wrapping_add(unaccounted_iters);
        }
    }
    u64::from(context.preemption_countdown.max(1).cast_unsigned())
}

#[cold]
#[inline(never)]
#[allow(
    clippy::too_many_arguments,
    reason = "cold failure epilogue for fast-entry loop kernels"
)]
extern "C" fn finish_fast_failure(
    activation_ptr: *mut super::Activation,
    site: *const Site,
    loop_iterations: *mut u64,
    encoded_target: u32,
    failure_code: u8,
    outer_iters: u64,
    unaccounted_iters: u64,
) -> u32 {
    // SAFETY: the optimizing caller has exclusive access to activation and context.
    let site = unsafe { &*site };
    let context = unsafe { &mut *(*activation_ptr).context };
    let activation = unsafe { &*activation_ptr };
    context.preemption_countdown = context
        .preemption_countdown
        .saturating_sub(i32::try_from(unaccounted_iters).unwrap_or(i32::MAX));
    if !loop_iterations.is_null() {
        // SAFETY: emitter passes a live stack slot when loop iterations are tracked.
        unsafe {
            *loop_iterations = (*loop_iterations).wrapping_add(outer_iters);
        }
    }
    activation
        .loop_entries
        .set(activation.loop_entries.get() + 1);
    activation.loop_iterations.set(
        activation
            .loop_iterations
            .get()
            .saturating_add(unaccounted_iters),
    );
    let target = if encoded_target & 0x8000_0000 != 0 {
        Target::Outside((encoded_target & 0x7fff_ffff) as usize)
    } else {
        Target::Inside(encoded_target as usize)
    };
    let failure = match failure_code {
        0 => Failure::Overflow,
        1 => Failure::Preempt,
        _ => Failure::Other,
    };
    if failure == Failure::Preempt {
        site.countdown.set(1);
        // SAFETY: shared `activation` reference is no longer used below.
        unsafe { (*activation_ptr).preempted = true };
        return site.preempt_resume_point_for(target);
    }
    activation.loop_exits.set(activation.loop_exits.get() + 1);
    if failure == Failure::Overflow
        && let Target::Inside(index) = target
    {
        let op = &site.operations[index];
        if op.overflowed.replace(true) {
            op.wide.set(true);
            site.kernels.borrow_mut().clear();
            site.fast_entry.set(ptr::null());
        }
    }
    site.update_balance(&Completed {
        target,
        failed: Some(failure),
        iterations: outer_iters,
    });
    site.resume_point(target)
}

fn clear_dead_unspilled_registers(site: &Site, live: u64, registers: *mut NativeValue) {
    let mut dead = site.written_registers() & !live & !site.spill_registers();
    if dead == 0 {
        return;
    }
    let undef = NativeValue {
        bits: JsValue::undefined().jit_bits(),
        owner: ptr::null(),
    };
    while dead != 0 {
        let reg = dead.trailing_zeros() as usize;
        // SAFETY: `registers` points to the caller's register buffer of length
        // `code.register_count`, and every register bit in `written_registers()`
        // is strictly below `code.register_count`.
        unsafe {
            registers.add(reg).write(undef);
        }
        dead &= dead - 1;
    }
}

#[cold]
#[inline(never)]
#[allow(
    clippy::too_many_arguments,
    reason = "cold deopt epilogue for outer loop failure with active operand stack"
)]
extern "C" fn finish_fast_deopt_outer(
    activation_ptr: *mut super::Activation,
    site: *const Site,
    outer_registers: *mut NativeValue,
    loop_iterations: *mut u64,
    op_index: u32,
    failure_code: u8,
    outer_iters: u64,
    unaccounted_iters: u64,
    operands_ptr: *const NativeValue,
    depth: u32,
) -> u32 {
    // SAFETY: the optimizing caller has exclusive access to activation and context.
    let site = unsafe { &*site };
    let context = unsafe { &mut *(*activation_ptr).context };
    let activation = unsafe { &mut *activation_ptr };
    context.preemption_countdown = context
        .preemption_countdown
        .saturating_sub(i32::try_from(unaccounted_iters).unwrap_or(i32::MAX));
    if !loop_iterations.is_null() {
        unsafe {
            *loop_iterations = (*loop_iterations).wrapping_add(outer_iters);
        }
    }
    activation
        .loop_entries
        .set(activation.loop_entries.get() + 1);
    activation.loop_iterations.set(
        activation
            .loop_iterations
            .get()
            .saturating_add(unaccounted_iters),
    );
    let operands = if depth == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(operands_ptr, depth as usize) }
            .iter()
            .map(|value| unsafe { value.clone_value() })
            .collect()
    };
    let op = &site.operations[op_index as usize];
    clear_dead_unspilled_registers(site, op.live, outer_registers);
    activation.loop_deopt = Some(LoopDeopt {
        pc: op.pc,
        operands,
    });
    let failure = match failure_code {
        0 => Failure::Overflow,
        1 => Failure::Preempt,
        _ => Failure::Other,
    };
    if failure == Failure::Preempt {
        site.countdown.set(1);
        activation.preempted = true;
        return DEOPT_RESUME_CODE;
    }
    activation.loop_exits.set(activation.loop_exits.get() + 1);
    if failure == Failure::Overflow && op.overflowed.replace(true) {
        op.wide.set(true);
        site.kernels.borrow_mut().clear();
        site.fast_entry.set(ptr::null());
    }
    site.update_balance(&Completed {
        target: Target::Inside(op_index as usize),
        failed: Some(failure),
        iterations: outer_iters,
    });
    DEOPT_RESUME_CODE
}

#[repr(C)]
struct CalleeDeoptFrame {
    outer_op_index: u32,
    callee_pc: u32,
    callee_code_id: u64,
    failure_code: u8,
    callee_input_count: u8,
    callee_reg_count: u8,
    outer_depth: u8,
    outer_iters: u64,
    callee_iters: u64,
    unaccounted_iters: u64,
    callee_live_mask: u64,
    outer_registers: *mut NativeValue,
    outer_operands: *const NativeValue,
    callee_inputs: *const NativeValue,
    callee_regs: *const NativeValue,
    callee_acc: NativeValue,
}

#[cold]
#[inline(never)]
extern "C" fn finish_fast_deopt_callee(
    activation_ptr: *mut super::Activation,
    site: *const Site,
    loop_iterations: *mut u64,
    frame_ptr: *const CalleeDeoptFrame,
) -> u32 {
    // SAFETY: the optimizing caller has exclusive access to activation and context,
    // and the caller initialized all pointers and slices referenced by `frame`.
    let site = unsafe { &*site };
    let frame = unsafe { &*frame_ptr };
    let context = unsafe { &mut *(*activation_ptr).context };
    let activation = unsafe { &mut *activation_ptr };
    let outer_live = site.operations[frame.outer_op_index as usize].live;
    clear_dead_unspilled_registers(site, outer_live, frame.outer_registers);
    context.preemption_countdown = context
        .preemption_countdown
        .saturating_sub(i32::try_from(frame.unaccounted_iters).unwrap_or(i32::MAX));
    if !loop_iterations.is_null() {
        unsafe {
            *loop_iterations = (*loop_iterations).wrapping_add(frame.outer_iters);
        }
    }
    activation
        .loop_entries
        .set(activation.loop_entries.get() + 1);
    activation.loop_iterations.set(
        activation
            .loop_iterations
            .get()
            .saturating_add(frame.unaccounted_iters),
    );
    let callee_inputs = unsafe {
        std::slice::from_raw_parts(frame.callee_inputs, usize::from(frame.callee_input_count))
    }
    .iter()
    .map(|value| unsafe { value.clone_value() })
    .collect();
    let callee_regs_slice = unsafe {
        std::slice::from_raw_parts(frame.callee_regs, usize::from(frame.callee_reg_count))
    };
    let callee_registers = callee_regs_slice
        .iter()
        .enumerate()
        .map(|(index, value)| {
            if frame.callee_live_mask & bit(index) == 0 {
                JsValue::undefined()
            } else {
                unsafe { value.clone_value() }
            }
        })
        .collect();
    let callee_accumulator = unsafe { frame.callee_acc.clone_value() };
    activation.exit_frames.push(OptSnapshot {
        inputs: callee_inputs,
        registers: callee_registers,
        operands: Vec::new(),
        bindings: ArrayVec::new(),
        accumulator: callee_accumulator,
        loop_iterations: frame.callee_iters,
        pc: frame.callee_pc,
    });

    let outer_operands = if frame.outer_depth == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(frame.outer_operands, usize::from(frame.outer_depth)) }
            .iter()
            .map(|value| unsafe { value.clone_value() })
            .collect()
    };
    let outer_op = &site.operations[frame.outer_op_index as usize];
    activation.loop_deopt = Some(LoopDeopt {
        pc: outer_op.next_pc,
        operands: outer_operands,
    });

    let failure = match frame.failure_code {
        0 => Failure::Overflow,
        1 => Failure::Preempt,
        _ => Failure::Other,
    };
    if failure == Failure::Preempt {
        site.countdown.set(1);
        activation.preempted = true;
        return DEOPT_RESUME_CODE;
    }
    activation.loop_exits.set(activation.loop_exits.get() + 1);
    if failure == Failure::Overflow {
        let mut wide = site.callee_wide.borrow_mut();
        if let Some(is_wide) = wide.get_mut(&(frame.callee_code_id, frame.callee_pc)) {
            if !*is_wide {
                *is_wide = true;
                site.kernels.borrow_mut().clear();
                site.fast_entry.set(ptr::null());
            }
        } else {
            wide.insert((frame.callee_code_id, frame.callee_pc), false);
        }
    }
    site.update_balance(&Completed {
        target: Target::Inside(frame.outer_op_index as usize),
        failed: Some(failure),
        iterations: frame.outer_iters.max(frame.callee_iters),
    });
    DEOPT_RESUME_CODE
}

#[allow(
    clippy::too_many_arguments,
    reason = "direct optimizing-to-loop-kernel ABI passes register buffer and frame metadata in registers"
)]
pub(super) extern "C" fn enter_optimized_loop(
    activation_ptr: *mut super::Activation,
    site: *const Site,
    function: *const super::Function,
    registers: *mut NativeValue,
    receiver_bits: u64,
    receiver_owner: *const JsValue,
    callee_owner: *const JsValue,
    loop_iterations: *mut u64,
) -> u32 {
    // SAFETY: the optimizing caller has exclusive access to the context and activation,
    // and keeps `site`, `function`, and `registers` alive across this call.
    let (site, function) = unsafe { (&*site, &*function) };
    let (context, tier_ptr) = unsafe { (&mut *(*activation_ptr).context, (*activation_ptr).tier) };
    if context.requires_exact_instruction_budget()
        || context.runtime_limits().loop_iteration_limit() != u64::MAX
    {
        if site.countdown.get() == 0 {
            site.delay();
        }
        return 0;
    }
    if context.preemption_countdown <= 0 && context.check_jit_preemption().is_err() {
        // SAFETY: no shared reference to `activation_ptr` exists yet.
        unsafe { (*activation_ptr).preempted = true };
        return site.preempt_resume_point_for(Target::Inside(0));
    }

    // Copy active fast-entry pointers and release `site.kernels` borrow before invoking
    // any kernel, since a cold overflow exit may clear `site.kernels`.
    let fast_entries: ArrayVec<*const u8, MAX_KERNELS> = site
        .kernels
        .borrow()
        .iter()
        .filter_map(|kernel| kernel.fast_entry)
        .collect();
    for fast in fast_entries {
        site.fast_entry.set(fast);
        // SAFETY: `fast` has the `FastEntry` ABI compiled into `Tier`'s module.
        let entry: FastEntry = unsafe { std::mem::transmute(fast) };
        let resume = entry(
            activation_ptr,
            registers,
            receiver_bits,
            receiver_owner,
            callee_owner,
            loop_iterations,
        );
        if resume != 0 {
            return resume;
        }
    }

    let result = {
        // SAFETY: emitter sized `registers` to `function.code().register_count`.
        let registers_slice = unsafe {
            std::slice::from_raw_parts_mut(registers, function.code().register_count as usize)
        };
        let mut env = OptimizedLoopEnv {
            // SAFETY: shared reference ends before any mutable write to `activation_ptr`.
            activation: unsafe { &*activation_ptr },
            function,
            registers: registers_slice,
            receiver: NativeValue {
                bits: receiver_bits,
                owner: receiver_owner,
            },
            callee: callee_owner,
        };
        let matched = if site.has_calls || site.use_deopt {
            None
        } else {
            let kernels = site.kernels.borrow();
            kernels
                .iter()
                .find_map(|kernel| kernel.run_optimized(context, &mut env, loop_iterations))
                .map(CompiledOptimized::Standard)
        };
        matched.or_else(|| site.compile_optimized(context, tier_ptr, &mut env, loop_iterations))
    };

    let exit = match result {
        Some(CompiledOptimized::Fast(fast)) => {
            if site.countdown.get() == 0 {
                site.countdown.set(1);
            }
            site.fast_entry.set(fast);
            // SAFETY: `fast` has the `FastEntry` ABI compiled into `Tier`'s module,
            // and `env` / `registers_slice` have been dropped above.
            let entry: FastEntry = unsafe { std::mem::transmute(fast) };
            let resume = entry(
                activation_ptr,
                registers,
                receiver_bits,
                receiver_owner,
                callee_owner,
                loop_iterations,
            );
            if resume != 0 {
                return resume;
            }
            site.delay();
            return 0;
        }
        Some(CompiledOptimized::Standard(exit)) => exit,
        None => {
            if site.countdown.get() == 0 {
                site.delay();
            }
            return 0;
        }
    };

    // SAFETY: `env` was dropped above; shared reference ends before any mutable write.
    let activation = unsafe { &*activation_ptr };
    activation
        .loop_entries
        .set(activation.loop_entries.get() + 1);
    activation.loop_iterations.set(
        activation
            .loop_iterations
            .get()
            .saturating_add(exit.iterations),
    );
    if exit.failed == Some(Failure::Preempt) {
        site.countdown.set(1);
        site.fast_entry.set(ptr::null());
        if context.check_jit_preemption().is_ok() {
            return site.resume_point(exit.target);
        }
        // SAFETY: shared reference to `activation_ptr` is no longer used below.
        unsafe { (*activation_ptr).preempted = true };
        return site.preempt_resume_point_for(exit.target);
    }
    if exit.failed.is_some() {
        activation.loop_exits.set(activation.loop_exits.get() + 1);
        if let Some(Failure::Overflow) = exit.failed
            && let Target::Inside(index) = exit.target
        {
            let op = &site.operations[index];
            if op.overflowed.replace(true) {
                op.wide.set(true);
                site.kernels.borrow_mut().clear();
            }
        }
    }
    site.update_balance(&exit);
    site.fast_entry.set(ptr::null());
    site.resume_point(exit.target)
}

extern "C" fn enter(context: *mut Context, site: *const Site) -> u32 {
    // SAFETY: the boxed caller has exclusive access to the context, and the
    // backend keeps the site at this address while its code exists.
    let (context, site) = unsafe { (&mut *context, &*site) };
    if context.requires_exact_instruction_budget()
        || context.runtime_limits().loop_iteration_limit() != u64::MAX
    {
        if site.countdown.get() == 0 {
            site.delay();
        }
        return 0;
    }
    if context.preemption_countdown <= 0
        && let Err(error) = context.check_jit_preemption()
    {
        let _ = context.jit_handle_preemption(error, site.header);
        return site.preempt_resume_point();
    }
    let entered = with_native_backend(context, |context, backend| {
        site.enter(context, backend.optimizing.as_deref_mut()?)
    })
    .flatten();
    match entered {
        Some(LoopEnterOutcome::Resume(point)) => point,
        Some(LoopEnterOutcome::Preempt(target)) => match context.check_jit_preemption() {
            Ok(()) => site.resume_point(target),
            Err(error) => {
                let _ = context.jit_handle_preemption(error, site.target_pc(target));
                site.preempt_resume_point()
            }
        },
        None => {
            if site.countdown.get() == 0 {
                site.delay();
            }
            0
        }
    }
}

/// Why a kernel returned before the loop ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    Overflow,
    Preempt,
    Other,
}

struct Exit {
    target: Target,
    failed: Option<Failure>,
    /// Registers to write to the frame, with the kind each one holds. A
    /// dirty bit marks a write that depends on the path to this exit.
    writes: Box<[(u8, Kind, bool)]>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct View {
    data: *mut u8,
    len: u64,
}

/// The state that a kernel shares with its caller. The caller initializes
/// the inputs and views that the kernel reads. The kernel initializes the
/// registers that its exit writes.
#[repr(C)]
struct Activation {
    limit: u64,
    inputs: [MaybeUninit<u64>; MAX_INPUTS],
    views: [MaybeUninit<View>; MAX_ARRAYS],
    registers: [MaybeUninit<u64>; MAX_REGISTERS],
    dirty: MaybeUninit<u64>,
    iterations: MaybeUninit<u64>,
}

#[derive(Default, Trace, Finalize)]
struct KernelDeps {
    caches: Vec<Gc<NativeOwnCache>>,
    own_snapshots: Vec<NativeOwnSnapshot>,
    inherited_slots: Vec<NativeInheritedSlot>,
    global_slots: Vec<NativeNamedSlot>,
    callees: Vec<JsObject>,
    callee_codes: Vec<Gc<CodeBlock>>,
}

struct Kernel {
    entry: Option<Entry>,
    fast_entry: Option<*const u8>,
    deps: KernelDeps,
    inputs: Box<[Input]>,
    register_inputs: Option<Box<[(u8, Kind)]>>,
    arrays: ArrayVec<Array, MAX_ARRAYS>,
    exits: Box<[Exit]>,
}

struct Completed {
    target: Target,
    failed: Option<Failure>,
    iterations: u64,
}

impl Kernel {
    /// Run the kernel if the frame matches its input types.
    fn run(&self, context: &mut Context) -> Option<Completed> {
        let entry = self.entry?;
        let limit = u64::from(context.preemption_countdown.max(1).cast_unsigned());
        let mut activation = Activation {
            limit,
            inputs: [MaybeUninit::uninit(); MAX_INPUTS],
            views: [MaybeUninit::uninit(); MAX_ARRAYS],
            registers: [MaybeUninit::uninit(); MAX_REGISTERS],
            dirty: MaybeUninit::uninit(),
            iterations: MaybeUninit::uninit(),
        };
        let mut inputs = ArrayVec::<JsValue, MAX_INPUTS>::new();
        for (input, slot) in self.inputs.iter().zip(&mut activation.inputs) {
            let value = input.source.read(context, &inputs)?;
            slot.write(input.kind.encode(&value)?);
            inputs.push(value);
        }

        let exit = {
            let mut objects = ArrayVec::<_, MAX_ARRAYS>::new();
            for array in &self.arrays {
                let object = inputs[usize::from(array.input)].as_object_borrowed()?;
                if !object.is_array() {
                    return None;
                }
                objects.push(object);
            }
            let mut borrows = ArrayVec::<_, MAX_ARRAYS>::new();
            for (index, array) in self.arrays.iter().enumerate() {
                // Two inputs can hold the same array. They share its borrow,
                // and generated code keeps their accesses in program order.
                if let Some(same) = objects[..index]
                    .iter()
                    .position(|object| JsObject::equals(object, &objects[index]))
                {
                    if self.arrays[same].element != array.element {
                        return None;
                    }
                    activation.views[index] = activation.views[same];
                    continue;
                }
                let mut object = objects[index].try_borrow_mut().ok()?;
                let view = match (
                    &mut object.properties_mut().indexed_properties,
                    array.element,
                ) {
                    (IndexedProperties::DenseI32(values), Kind::Int) => View {
                        data: values.as_mut_ptr().cast(),
                        len: values.len() as u64,
                    },
                    (IndexedProperties::DenseF64(values), Kind::Double) => View {
                        data: values.as_mut_ptr().cast(),
                        len: values.len() as u64,
                    },
                    _ => return None,
                };
                // Generated code relies on this to reject negative indices.
                if view.len > i32::MAX as u64 {
                    return None;
                }
                activation.views[index].write(view);
                borrows.push(object);
            }
            entry(&raw mut activation)
        };

        // SAFETY: every exit initializes the dirty bits, the iteration count,
        // and the primitive registers that it writes.
        let (dirty, iterations) = unsafe {
            (
                activation.dirty.assume_init(),
                activation.iterations.assume_init(),
            )
        };
        context.preemption_countdown = context
            .preemption_countdown
            .saturating_sub(i32::try_from(iterations).unwrap_or(i32::MAX));
        let exit = &self.exits[exit as usize];
        for &(register, kind, conditional) in &exit.writes {
            if conditional && dirty & bit(register) == 0 {
                continue;
            }
            // SAFETY: as above.
            let raw = || unsafe { activation.registers[usize::from(register)].assume_init() };
            let value = match kind {
                Kind::Int => JsValue::new(raw() as i32),
                Kind::Double => JsValue::new(f64::from_bits(raw())),
                Kind::Bool => JsValue::new(raw() != 0),
                Kind::Undefined => JsValue::undefined(),
                Kind::Object(input) => inputs[usize::from(input)].clone(),
            };
            context.vm.set_register(register.into(), value);
        }
        let frame = context.vm.frame_mut();
        frame.loop_iteration_count = frame.loop_iteration_count.wrapping_add(iterations);
        Some(Completed {
            target: exit.target,
            failed: exit.failed,
            iterations,
        })
    }

    /// Run the kernel directly against an optimizing-tier frame's spilled register buffer.
    #[inline]
    fn run_optimized(
        &self,
        context: &mut Context,
        env: &mut OptimizedLoopEnv<'_>,
        loop_iterations: *mut u64,
    ) -> Option<Completed> {
        let entry = self.entry?;
        let limit = u64::from(context.preemption_countdown.max(1).cast_unsigned());
        let mut activation = Activation {
            limit,
            inputs: [MaybeUninit::uninit(); MAX_INPUTS],
            views: [MaybeUninit::uninit(); MAX_ARRAYS],
            registers: [MaybeUninit::uninit(); MAX_REGISTERS],
            dirty: MaybeUninit::uninit(),
            iterations: MaybeUninit::uninit(),
        };
        let mut inputs = [MaybeUninit::<NativeValue>::uninit(); MAX_INPUTS];
        if let Some(register_inputs) = &self.register_inputs {
            for (index, &(reg, kind)) in register_inputs.iter().enumerate() {
                let value = env.registers[usize::from(reg)];
                activation.inputs[index].write(kind.encode_native(value)?);
                inputs[index].write(value);
            }
        } else {
            for (index, (input, slot)) in self.inputs.iter().zip(&mut activation.inputs).enumerate()
            {
                // SAFETY: `inputs[..index]` were initialized in previous iterations.
                let prefix = unsafe {
                    std::slice::from_raw_parts(inputs.as_ptr().cast::<NativeValue>(), index)
                };
                let value = input.source.read_optimized_native(env, prefix)?;
                slot.write(input.kind.encode_native(value)?);
                inputs[index].write(value);
            }
        }
        // SAFETY: `inputs[..self.inputs.len()]` are initialized.
        let inputs = unsafe {
            std::slice::from_raw_parts(inputs.as_ptr().cast::<NativeValue>(), self.inputs.len())
        };

        let exit = {
            let mut objects = ArrayVec::<_, MAX_ARRAYS>::new();
            for array in &self.arrays {
                let owner = inputs[usize::from(array.input)].owner;
                // SAFETY: input owners stay live for the entire optimizing activation.
                let object = (unsafe { owner.as_ref() })?.as_object_borrowed()?;
                if !object.is_array() {
                    return None;
                }
                objects.push(object);
            }
            let mut borrows = ArrayVec::<_, MAX_ARRAYS>::new();
            for (index, array) in self.arrays.iter().enumerate() {
                if let Some(same) = objects[..index]
                    .iter()
                    .position(|existing| JsObject::equals(existing, &objects[index]))
                {
                    if self.arrays[same].element != array.element {
                        return None;
                    }
                    activation.views[index] = activation.views[same];
                    continue;
                }
                let mut borrowed = objects[index].try_borrow_mut().ok()?;
                let view = match (
                    &mut borrowed.properties_mut().indexed_properties,
                    array.element,
                ) {
                    (IndexedProperties::DenseI32(values), Kind::Int) => View {
                        data: values.as_mut_ptr().cast(),
                        len: values.len() as u64,
                    },
                    (IndexedProperties::DenseF64(values), Kind::Double) => View {
                        data: values.as_mut_ptr().cast(),
                        len: values.len() as u64,
                    },
                    _ => return None,
                };
                if view.len > i32::MAX as u64 {
                    return None;
                }
                activation.views[index].write(view);
                borrows.push(borrowed);
            }
            entry(&raw mut activation)
        };

        // SAFETY: every exit initializes the dirty bits, the iteration count,
        // and the primitive registers that it writes.
        let (dirty, iterations) = unsafe {
            (
                activation.dirty.assume_init(),
                activation.iterations.assume_init(),
            )
        };
        context.preemption_countdown = context
            .preemption_countdown
            .saturating_sub(i32::try_from(iterations).unwrap_or(i32::MAX));
        let exit = &self.exits[exit as usize];
        for &(register, kind, conditional) in &exit.writes {
            if conditional && dirty & bit(register) == 0 {
                continue;
            }
            let raw = if matches!(kind, Kind::Undefined | Kind::Object(_)) {
                0
            } else {
                // SAFETY: as above.
                unsafe { activation.registers[usize::from(register)].assume_init() }
            };
            env.registers[usize::from(register)] = kind.decode_native(raw, inputs);
        }
        if !loop_iterations.is_null() {
            // SAFETY: emitter passes a live stack slot when loop iterations are tracked.
            unsafe {
                *loop_iterations = (*loop_iterations).wrapping_add(iterations);
            }
        }
        Some(Completed {
            target: exit.target,
            failed: exit.failed,
            iterations,
        })
    }
}
