//! On-stack entry into loops over numbers and numeric arrays.
//!
//! A kernel runs a whole loop, including its inner loops, on unboxed values.
//! It can inline guarded calls but cannot re-enter JavaScript or trigger GC.
//! Its entry can therefore read bindings, named properties and array lengths
//! once, and borrow each array until the kernel returns. Writes to tracked
//! numeric properties and captured bindings are visible to subsequent reads
//! within the kernel and written back on every exit.
//!
//! A check that fails comes before any effect of its bytecode. The kernel
//! then returns that bytecode, and the boxed code resumes there.

use std::{
    cell::{Cell, RefCell},
    mem::{ManuallyDrop, MaybeUninit},
    ptr,
    rc::{Rc, Weak},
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
    Context, JsObject, JsString, JsValue,
    builtins::{
        Math,
        array_buffer::BufferObject,
        function::OrdinaryFunction,
        string::String as JsStringBuiltin,
        typed_array::{BuiltinTypedArray, TypedArray, TypedArrayKind},
    },
    environments::{DeclarativeEnvironment, Environment},
    jit::{compile_clock::CompileClock, with_native_backend},
    native_function::NativeFunctionObject,
    object::shape::{Shape, slot::SlotAttributes},
    property::PropertyKey,
    realm::Realm,
    string::{JsStrVariant, StaticJsStrings},
    value::JsObjectBorrow,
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
    HOT_LOOP_ITERATIONS, LoopDeopt, ObjectRoots, Snapshot as OptSnapshot, Tier,
    Value as NativeValue,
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
/// Maximum loop bytecodes for a non-call numeric array loop site (e.g. stencil
/// / advection kernels whose straight-line body pays back its compile cost).
const MAX_NUMERIC_PLAN_OPERATIONS: usize = 160;
/// Maximum loop bytecodes for a deopt-capable plan site (which uses a single
/// resume slot at the header rather than a per-op jump table).
const MAX_DEOPT_PLAN_OPERATIONS: usize = 104;
const MAX_EXITS: usize = 8;
const MAX_INPUTS: usize = 64;
const MAX_ARRAYS: usize = 8;
const MAX_MUTABLE_SLOTS: usize = 8;
const MAX_SITES: usize = 128;
const MAX_CALL_ARGS: usize = 8;
const MAX_LOOP_OPERANDS: usize = 12;
const MAX_CALLEE_OPERATIONS: usize = 256;
/// Maximum recursive inlining depth inside a fast-entry loop kernel.
const MAX_INLINE_DEPTH: usize = 4;
/// A kernel can enter one callee and inline another frame at each nesting level.
pub(super) const MAX_CALL_FRAMES: usize = MAX_INLINE_DEPTH + 1;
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
/// Consecutive guard misses across existing compiled kernels before backing off.
const MAX_GUARD_MISS_STREAK: u32 = 8;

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
    /// Baseline `Site`s that already hold compiled `FastEntry` kernels, keyed by
    /// `(code.debug_id, header, use_deopt)` so optimizing-tier `Site`s reuse them
    /// instead of recompiling the same loop kernel a second time.
    fast_cache: FxHashMap<(u64, u32, bool), *const Site>,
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
            fast_cache: FxHashMap::default(),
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
        let call_threshold = self.threshold.min(4);
        let fast_threshold = self.threshold.min(1024);
        let mut sites: Vec<_> = ranges
            .into_iter()
            .filter_map(|(header, last)| {
                if let Some(site) =
                    Site::new(code, operations, &live, header, last, fast_threshold, true)
                {
                    // A call kernel can load global lexical slots via its fast
                    // prologue. Keep stack bindings on the boxed frame path.
                    let needs_frame = site.operations.iter().any(|op| {
                        matches!(op.step, Step::Hoisted(_, source @ Source::Binding(_))
                            if !site.has_calls || !source.is_global_lexical(code))
                    });
                    if !needs_frame && site.validate_plan_site(code, operations) {
                        if site.has_calls {
                            site.countdown.set(call_threshold);
                        }
                        return Some(site);
                    }
                }
                Site::new(code, operations, &live, header, last, self.threshold, false)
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
                let site = Site::new(code, operations, &live, header, last, 1, true)?;
                if !site.validate_plan_site(code, operations) {
                    return None;
                }
                Some(site)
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
                let is_multi_array_store = |site: &Site| {
                    site.operations
                        .iter()
                        .filter(|op| matches!(op.step, Step::Load(..)))
                        .count()
                        >= 2
                        && site
                            .operations
                            .iter()
                            .any(|op| matches!(op.step, Step::Store(..)))
                };
                if sites.len() == range_count && sites.iter().any(is_multi_array_store) {
                    sites.retain(is_multi_array_store);
                } else {
                    sites.clear();
                }
            } else if sites.iter().any(|site| site.has_calls) {
                sites.retain(|site| {
                    site.has_calls
                        || site
                            .operations
                            .iter()
                            .any(|op| matches!(op.step, Step::Load(..)))
                        || !site
                            .operations
                            .iter()
                            .any(|op| matches!(op.step, Step::StoreNamed(..)))
                });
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
        I::Call { .. }
        | I::CallTail { .. }
        | I::New { .. }
        | I::Pop
        | I::CheckReturn
        | I::Return => (0, 0),
        _ => (u64::MAX, 0),
    }
}

/// Normal control flow only. Throws leave the kernel, even if the
/// compiler emitted a jump after the throw to close a conditional.
fn successors(op: &Operation) -> impl Iterator<Item = u32> + '_ {
    let next = (!matches!(
        op.instruction,
        Instruction::Jump { .. }
            | Instruction::Return
            | Instruction::Throw { .. }
            | Instruction::ReThrow
            | Instruction::ThrowNewTypeError { .. }
            | Instruction::ThrowNewReferenceError { .. }
            | Instruction::ThrowMutateImmutable { .. }
            | Instruction::DeleteSuperThrow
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
    /// Unlike the strict comparisons decoded by Primitive, == and !=
    /// treat null and undefined as equal.
    LooseEqual(u8, u8, u8, IntCC),
    Remainder(u8, u8, u8),
    Update(u8, u8, i32),
    Negate(u8),
    Not(u8),
    Int32(u8, u8),
    /// Straight-line numeric clamp lowered from
    /// `if (x < lo) x = lo; else if (x > hi) x = hi;`, preserving `NaN`, -0.0,
    /// and `if`/`else if` precedence when `lo > hi`.
    Clamp(u8, u8, u8),
    /// Branch when the numbers satisfy the inverted condition.
    Compare(u8, u8, IntCC),
    /// Branch when the value's truth equals the flag.
    Test(u8, bool),
    /// The flag marks an access that also converts its key.
    Load(u8, u8, u8, bool),
    Store(u8, u8, u8),
    /// The flag marks a read of `length`.
    Named(u8, u8, u32, bool),
    /// Write an own writable primitive property (`object.prop = value`).
    StoreNamed(u8, u8, u32),
    /// A lexical assignment inside an inlined closure. `SetName` is emitted
    /// only for a mutable binding, unlike a dynamic assignment by locator.
    StoreBinding(u8, Source),
    Hoisted(u8, Source),
    Push(u8),
    Pop(Option<u8>),
    Call(u8),
    Iteration,
    Jump,
    /// An unsupported bytecode inside a cold branch that unconditionally deopts.
    ColdDeopt,
}

impl Step {
    fn decode(instruction: &Instruction, allow_calls: bool) -> Option<Self> {
        use Instruction as I;
        let reg = |register: RegisterOperand| {
            u8::try_from(u32::from(register))
                .ok()
                .filter(|register| usize::from(*register) < MAX_REGISTERS)
        };
        match *instruction {
            I::Mod { dst, lhs, rhs } => Some(Self::Remainder(reg(dst)?, reg(lhs)?, reg(rhs)?)),
            I::Neg { value } => Some(Self::Negate(reg(value)?)),
            I::LogicalNot { value } => Some(Self::Not(reg(value)?)),
            I::ToInt32 { dst, src } => Some(Self::Int32(reg(dst)?, reg(src)?)),
            I::Eq { dst, lhs, rhs } => Some(Self::LooseEqual(
                reg(dst)?,
                reg(lhs)?,
                reg(rhs)?,
                IntCC::Equal,
            )),
            I::NotEq { dst, lhs, rhs } => Some(Self::LooseEqual(
                reg(dst)?,
                reg(lhs)?,
                reg(rhs)?,
                IntCC::NotEqual,
            )),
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
            I::SetPropertyByName {
                value,
                object,
                ic_index,
            } if allow_calls => Some(Self::StoreNamed(reg(object)?, reg(value)?, ic_index.into())),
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
            I::Call { argument_count } | I::CallTail { argument_count }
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
            | Self::LooseEqual(dst, lhs, rhs, _)
            | Self::Remainder(dst, lhs, rhs)
            | Self::Load(dst, lhs, rhs, _) => (bit(lhs) | bit(rhs), bit(dst)),
            Self::Clamp(dst, lo, hi) => (bit(dst) | bit(lo) | bit(hi), bit(dst)),
            Self::Negate(value) | Self::Not(value) => (bit(value), bit(value)),
            Self::Compare(lhs, rhs, _) => (bit(lhs) | bit(rhs), 0),
            Self::Test(src, _) | Self::Push(src) | Self::StoreBinding(src, _) => (bit(src), 0),
            Self::Store(object, key, value) => (bit(object) | bit(key) | bit(value), 0),
            Self::StoreNamed(object, value, _) => (bit(object) | bit(value), 0),
            Self::Pop(None) | Self::Call(_) | Self::Iteration | Self::Jump | Self::ColdDeopt => {
                (0, 0)
            }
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
    fn decode(code: &CodeBlock, instruction: &Instruction) -> Option<Self> {
        use Instruction as I;
        let reg = |register: RegisterOperand| {
            u8::try_from(u32::from(register))
                .ok()
                .filter(|register| usize::from(*register) < MAX_REGISTERS)
        };
        if super::needs_lexical_receiver(code, instruction) {
            return None;
        }
        match *instruction {
            I::GetArgument { dst, index } => Some(Self::GetArgument(
                reg(dst)?,
                u8::try_from(u32::from(index)).ok()?,
            )),
            I::SetName { src, binding_index }
                if matches!(
                    code.bindings[usize::from(binding_index)].scope(),
                    BindingLocatorScope::Stack(_) | BindingLocatorScope::GlobalDeclarative
                ) =>
            {
                Some(Self::Loop(Step::StoreBinding(
                    reg(src)?,
                    Source::Binding(binding_index.into()),
                )))
            }
            I::SetAccumulator { src } => Some(Self::SetAccumulator(reg(src)?)),
            I::SetRegisterFromAccumulator { dst } => Some(Self::FromAccumulator(reg(dst)?)),
            I::CheckReturn => Some(Self::CheckReturn),
            I::Return => Some(Self::Return),
            _ => Step::decode(instruction, true).map(Self::Loop),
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

    fn stack_effect(self, depth: usize) -> Option<usize> {
        match self {
            Self::Loop(step) => step.stack_effect(depth),
            Self::Return => (depth == 0).then_some(0),
            Self::GetArgument(..)
            | Self::SetAccumulator(_)
            | Self::FromAccumulator(_)
            | Self::CheckReturn => Some(depth),
        }
    }
}

struct CalleeOperation {
    pc: u32,
    next_pc: u32,
    next: Option<usize>,
    branch: Option<usize>,
    step: CalleeStep,
    live: u64,
    depth: u8,
    wide: bool,
}

pub(super) fn is_inlinable_callee(code: &CodeBlock) -> bool {
    CalleePlan::is_inlinable(code, MAX_INLINE_DEPTH)
}

struct CalleePlan {
    code: Gc<CodeBlock>,
    register_count: u8,
    operations: Box<[CalleeOperation]>,
}

impl CalleePlan {
    fn new(
        code: &Gc<CodeBlock>,
        code_index: u16,
        callee_input: u8,
        callee_wide: &FxHashMap<(u64, u32), bool>,
    ) -> Option<Self> {
        if !code.is_ordinary()
            || code.is_class_constructor()
            || !code.handlers.is_empty()
            || code.has_function_scope()
            || code.has_binding_identifier()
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
            let mut step = CalleeStep::decode(code, &op.instruction)?;
            // Qualify hoisted inputs once. Closures sharing bytecode can still
            // refer to different environments within the same kernel.
            if let CalleeStep::Loop(Step::Hoisted(_, source) | Step::StoreBinding(_, source)) =
                &mut step
            {
                match source {
                    Source::Binding(binding) => {
                        *source = Source::CalleeBinding {
                            code: code_index,
                            callee: callee_input,
                            binding: *binding,
                        };
                    }
                    Source::Global { code, .. } => *code = code_index,
                    _ => {}
                }
            }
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
                next_pc: op.next,
                next,
                branch,
                step,
                live: 0,
                depth: 0,
                wide,
            });
        }
        if !has_return {
            return None;
        }
        let mut depths: Vec<Option<u8>> = vec![None; operations.len()];
        depths[0] = Some(0);
        let mut depth_work = vec![0_usize];
        while let Some(index) = depth_work.pop() {
            let depth = usize::from(depths[index].expect("visited callee op"));
            let op = &operations[index];
            let after = op.step.stack_effect(depth)?;
            if after > MAX_LOOP_OPERANDS {
                return None;
            }
            let after_u8 = after as u8;
            for succ in op.next.into_iter().chain(op.branch) {
                if let Some(existing) = depths[succ] {
                    if existing != after_u8 {
                        return None;
                    }
                } else {
                    depths[succ] = Some(after_u8);
                    depth_work.push(succ);
                }
            }
        }
        for (op, depth) in operations.iter_mut().zip(depths) {
            op.depth = depth.unwrap_or(0);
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

    pub(super) fn is_inlinable(code: &CodeBlock, depth: usize) -> bool {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Producer {
            Unknown,
            Undefined,
            Global,
            Named(u32),
            CallResult,
            Other,
        }

        if !code.is_ordinary()
            || code.is_class_constructor()
            || !code.handlers.is_empty()
            || code.has_function_scope()
            || code.has_binding_identifier()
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
        let find = |pc: u32| {
            baseline
                .operations
                .binary_search_by_key(&pc, |op| op.pc)
                .ok()
        };
        let mut ops: Vec<(Option<usize>, Option<usize>, CalleeStep)> =
            Vec::with_capacity(baseline.operations.len());
        let mut has_return = false;
        let mut has_calls = false;
        for op in &baseline.operations {
            let Some(step) = CalleeStep::decode(code, &op.instruction) else {
                return false;
            };
            has_return |= matches!(step, CalleeStep::Return);
            has_calls |= matches!(step, CalleeStep::Loop(Step::Call(_)));
            let branch = match op.targets.as_slice() {
                [] => None,
                [pc] => match find(*pc) {
                    Some(target) => Some(target),
                    None => return false,
                },
                _ => return false,
            };
            let (next, branch) = match step {
                CalleeStep::Loop(Step::Jump) => {
                    let Some(target) = branch else {
                        return false;
                    };
                    (Some(target), None)
                }
                CalleeStep::Return => (None, None),
                _ => (find(op.next), branch),
            };
            ops.push((next, branch, step));
        }
        if !has_return {
            return false;
        }
        if !has_calls {
            return true;
        }

        let mut depths: Vec<Option<u8>> = vec![None; ops.len()];
        depths[0] = Some(0);
        let mut depth_work = vec![0_usize];
        while let Some(index) = depth_work.pop() {
            let cur_depth = usize::from(depths[index].expect("visited op"));
            let (next, branch, step) = ops[index];
            let Some(after) = step.stack_effect(cur_depth) else {
                return false;
            };
            if after > MAX_LOOP_OPERANDS {
                return false;
            }
            let after_u8 = after as u8;
            for succ in next.into_iter().chain(branch) {
                if let Some(existing) = depths[succ] {
                    if existing != after_u8 {
                        return false;
                    }
                } else {
                    depths[succ] = Some(after_u8);
                    depth_work.push(succ);
                }
            }
        }

        let can_return_without = |skip: usize| -> bool {
            if skip == 0 {
                return false;
            }
            let mut visited = vec![false; ops.len()];
            visited[0] = true;
            let mut work = vec![0_usize];
            while let Some(idx) = work.pop() {
                if matches!(ops[idx].2, CalleeStep::Return) {
                    return true;
                }
                for succ in ops[idx].0.into_iter().chain(ops[idx].1) {
                    if succ != skip && !visited[succ] {
                        visited[succ] = true;
                        work.push(succ);
                    }
                }
            }
            false
        };

        let merge = |a: Producer, b: Producer| {
            if a == b {
                a
            } else if a == Producer::CallResult || b == Producer::CallResult {
                Producer::CallResult
            } else {
                Producer::Other
            }
        };

        let mut reg_in: Vec<Option<[Producer; MAX_REGISTERS]>> = vec![None; ops.len()];
        let mut acc_in: Vec<Option<Producer>> = vec![None; ops.len()];
        let mut stack_in: Vec<Option<ArrayVec<Producer, MAX_LOOP_OPERANDS>>> =
            vec![None; ops.len()];
        reg_in[0] = Some([Producer::Unknown; MAX_REGISTERS]);
        acc_in[0] = Some(Producer::Undefined);
        stack_in[0] = Some(ArrayVec::new());
        let mut work = vec![0_usize];

        while let Some(index) = work.pop() {
            let mut regs = reg_in[index].expect("visited regs");
            let mut acc = acc_in[index].expect("visited acc");
            let mut stack = stack_in[index].clone().expect("visited stack");
            let (next, branch, step) = ops[index];
            let mut stop_branch = false;
            match step {
                CalleeStep::GetArgument(dst, _) => {
                    regs[usize::from(dst)] = Producer::Other;
                }
                CalleeStep::SetAccumulator(src) => {
                    acc = regs[usize::from(src)];
                }
                CalleeStep::FromAccumulator(dst) => {
                    regs[usize::from(dst)] = acc;
                }
                CalleeStep::CheckReturn | CalleeStep::Return => {}
                CalleeStep::Loop(step) => match step {
                    Step::Constant(dst, Kind::Undefined, _) => {
                        regs[usize::from(dst)] = Producer::Undefined;
                    }
                    Step::Hoisted(dst, Source::Global { .. }) => {
                        regs[usize::from(dst)] = Producer::Global;
                    }
                    Step::Named(dst, _, ic, length) => {
                        regs[usize::from(dst)] = if length {
                            Producer::Other
                        } else {
                            Producer::Named(ic)
                        };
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
                        let mut call_ok = false;
                        if (code.strict()
                            || recv != Producer::Undefined
                            || callee == Producer::Global)
                            && let Producer::Named(ic) = callee
                            && let Some(ic_ref) = code.ic.get(ic as usize)
                        {
                            let inherited = ic_ref.native_inherited_slots();
                            let own = ic_ref.native_own_snapshots();
                            if !inherited.is_empty() && own.is_empty() {
                                call_ok = inherited.iter().any(|slot| {
                                    let Some(obj) = slot.value.as_object_borrowed() else {
                                        return false;
                                    };
                                    if obj.try_borrow().is_err() {
                                        return false;
                                    }
                                    if let Some(native) = obj.downcast_ref::<NativeFunctionObject>()
                                    {
                                        return (argc == 2
                                            && (native.f.is_pointer(Math::max)
                                                || native.f.is_pointer(Math::min)))
                                            || (argc == 1
                                                && (native.f.is_pointer(Math::floor)
                                                    || native.f.is_pointer(
                                                        JsStringBuiltin::char_code_at,
                                                    )));
                                    }
                                    if depth == 0 || !OrdinaryFunction::is_function_object(&obj) {
                                        return false;
                                    }
                                    let Some(ord) = obj.downcast_ref::<OrdinaryFunction>() else {
                                        return false;
                                    };
                                    if ord.environments.len() != 0 {
                                        return false;
                                    }
                                    ord.compiled_code_gc()
                                        .is_some_and(|c| Self::is_inlinable(&c, depth - 1))
                                });
                            } else if !own.is_empty()
                                || (argc == 1 && ic_ref.name == crate::js_str!("charCodeAt"))
                                || (recv == Producer::Global
                                    && ((argc == 2
                                        && (ic_ref.name == crate::js_str!("max")
                                            || ic_ref.name == crate::js_str!("min")))
                                        || (argc == 1 && ic_ref.name == crate::js_str!("floor"))))
                            {
                                call_ok = true;
                            }
                        }
                        if call_ok {
                            stack.truncate(base);
                            let _ = stack.try_push(Producer::CallResult);
                        } else {
                            if !can_return_without(index) {
                                return false;
                            }
                            stop_branch = true;
                        }
                    }
                    other => {
                        let (_, writes) = other.effects();
                        let mut mask = writes;
                        while mask != 0 {
                            let reg = mask.trailing_zeros() as usize;
                            regs[reg] = Producer::Other;
                            mask &= mask - 1;
                        }
                    }
                },
            }
            if stop_branch {
                continue;
            }
            for succ in next.into_iter().chain(branch) {
                match (&mut reg_in[succ], &mut acc_in[succ], &mut stack_in[succ]) {
                    (None, None, None) => {
                        reg_in[succ] = Some(regs);
                        acc_in[succ] = Some(acc);
                        stack_in[succ] = Some(stack.clone());
                        work.push(succ);
                    }
                    (Some(existing_regs), Some(existing_acc), Some(existing_stack)) => {
                        let mut changed = false;
                        for (slot, &incoming) in existing_regs.iter_mut().zip(&regs) {
                            let merged = merge(*slot, incoming);
                            if merged != *slot {
                                *slot = merged;
                                changed = true;
                            }
                        }
                        let merged_acc = merge(*existing_acc, acc);
                        if merged_acc != *existing_acc {
                            *existing_acc = merged_acc;
                            changed = true;
                        }
                        for (slot, &incoming) in existing_stack.iter_mut().zip(&stack) {
                            let merged = merge(*slot, incoming);
                            if merged != *slot {
                                *slot = merged;
                                changed = true;
                            }
                        }
                        if changed {
                            work.push(succ);
                        }
                    }
                    _ => unreachable!("callee producer state stays in sync"),
                }
            }
        }
        true
    }
}

/// The unboxed representation of a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Int,
    Double,
    Bool,
    Undefined,
    Null,
    /// An object that an input holds.
    Object(u8),
    /// A string that an input holds.
    String(u8),
}

impl Kind {
    fn of_primitive(value: &JsValue) -> Option<Self> {
        if value.as_integer32().is_some() {
            Some(Self::Int)
        } else if value.is_number() {
            Some(Self::Double)
        } else if value.is_boolean() {
            Some(Self::Bool)
        } else if value.is_undefined() {
            Some(Self::Undefined)
        } else {
            value.is_null().then_some(Self::Null)
        }
    }

    /// Unbox a value of this kind without changing the number it denotes.
    fn encode(self, value: &JsValue) -> Option<u64> {
        match self {
            Self::Int => value.as_i32().map(|value| u64::from(value as u32)),
            Self::Double => value.as_number().map(f64::to_bits),
            Self::Bool => value.as_boolean().map(u64::from),
            Self::Undefined => value.is_undefined().then_some(0),
            Self::Null => value.is_null().then_some(0),
            Self::Object(_) => value.is_object().then_some(0),
            Self::String(_) => value.is_string().then_some(0),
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
            Self::Null => (value.bits == JsValue::null().jit_bits()).then_some(0),
            Self::Object(_) => (kind == JsValue::JIT_FIRST_POINTER_TAG).then_some(0),
            Self::String(_) => (kind == JsValue::JIT_STRING_TAG).then_some(0),
        }
    }

    /// Re-box a kernel output register directly into a [`NativeValue`].
    #[inline]
    fn decode_native(self, raw: u64, inputs: &[NativeValue]) -> NativeValue {
        match self {
            Self::Int => NativeValue::from_bits(JsValue::JIT_INT32_TAG | u64::from(raw as u32)),
            Self::Double => NativeValue::from_bits(JsValue::new(f64::from_bits(raw)).jit_bits()),
            Self::Bool => NativeValue::from_bits(JsValue::from(raw != 0).jit_bits()),
            Self::Undefined => NativeValue::from_bits(JsValue::undefined().jit_bits()),
            Self::Null => NativeValue::from_bits(JsValue::null().jit_bits()),
            Self::Object(input) | Self::String(input) => inputs[usize::from(input)],
        }
    }
}

pub(super) struct FastFunction<'a> {
    pub(super) code: &'a Gc<CodeBlock>,
    pub(super) realm: &'a Realm,
    pub(super) primary_callee_bits: Option<u64>,
    pub(super) primary_object: Option<JsObject>,
}

impl<'a> FastFunction<'a> {
    pub(super) fn from_opt(function: &'a super::Function) -> Self {
        Self {
            code: &function.code,
            realm: &function.realm,
            primary_callee_bits: function.primary_callee_bits,
            primary_object: None,
        }
    }

    pub(super) fn code(&self) -> &CodeBlock {
        self.code
    }

    pub(super) fn global_slot_in(
        &self,
        code: &CodeBlock,
        cache: usize,
    ) -> Option<super::GlobalSlot> {
        let object = self.realm.global_object();
        if !object.uses_ordinary_property_reads() {
            return None;
        }
        let object_bits = JsValue::from(object.clone()).jit_bits();
        let object = object.try_borrow().ok()?;
        let key = code.ic[cache].name.clone().into();
        let slot = object.shape().lookup(&key)?;
        if slot.attributes.is_accessor_descriptor() {
            return None;
        }
        object.properties().storage.get(slot.index as usize)?;
        Some(super::GlobalSlot {
            object: (object_bits & JsValue::JIT_POINTER_MASK) as usize,
            field: NativeNamedSlot::new(object.shape(), slot.index),
        })
    }

    pub(super) fn string_prototype_slot_in(
        &self,
        code: &CodeBlock,
        cache: usize,
    ) -> Option<super::GlobalSlot> {
        let name = &code.ic[cache].name;
        if *name == StaticJsStrings::LENGTH {
            return None;
        }
        let key = PropertyKey::from(name.clone());
        if !matches!(key, PropertyKey::String(_)) {
            return None;
        }
        let object = self.realm.intrinsics().constructors().string().prototype();
        if !object.is::<JsString>() && !object.uses_ordinary_named_reads() {
            return None;
        }
        let object_bits = JsValue::from(object.clone()).jit_bits();
        let object = object.try_borrow().ok()?;
        let slot = object.shape().lookup(&key)?;
        if slot
            .attributes
            .intersects(SlotAttributes::PROTOTYPE | SlotAttributes::GET | SlotAttributes::SET)
        {
            return None;
        }
        object.properties().storage.get(slot.index as usize)?;
        Some(super::GlobalSlot {
            object: (object_bits & JsValue::JIT_POINTER_MASK) as usize,
            field: NativeNamedSlot::new(object.shape(), slot.index),
        })
    }
}

pub(super) struct OptimizedLoopEnv<'a> {
    backend_id: u64,
    activation: &'a super::Activation,
    function: &'a FastFunction<'a>,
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
        }
        Some(NativeValue::from_bits(bits))
    }
}

/// A typed array has no own length slot. Check the actual inherited getter on
/// each entry, since even replacing it in place can leave the shape unchanged.
/// No JavaScript runs while the kernel holds the unshared view.
fn read_typed_array_length(object: &JsObject, context: Option<&Context>) -> Option<JsValue> {
    // Layout inference only inspects the value. Every execution checks the call limit.
    if context.is_some_and(Context::exceeds_runtime_limits) {
        return None;
    }
    let (_, view) = View::typed_array(object, true)?;
    let key = PropertyKey::from(StaticJsStrings::LENGTH);
    let receiver = object.try_borrow().ok()?;
    if receiver.shape().lookup(&key).is_some() {
        return None;
    }
    let mut next = receiver.prototype();
    while let Some(holder) = next {
        if !holder.uses_ordinary_named_reads() {
            return None;
        }
        let holder = holder.try_borrow().ok()?;
        if let Some(slot) = holder.shape().lookup(&key) {
            if !slot.attributes.has_get() {
                return None;
            }
            let getter = holder
                .properties()
                .storage
                .get(slot.index as usize)?
                .as_object_borrowed()?;
            getter.try_borrow().ok()?;
            let native = getter.downcast_ref::<NativeFunctionObject>()?;
            return native
                .f
                .is_pointer(BuiltinTypedArray::length)
                .then(|| JsValue::new(view.len as i32));
        }
        next = holder.prototype();
    }
    None
}

fn read_named_in_code(
    context: Option<&Context>,
    code: &CodeBlock,
    object: &JsObject,
    ic: u32,
    length: bool,
) -> Option<JsValue> {
    if length && object.is_array() {
        return Some(object.try_borrow().ok()?.properties().storage[0].clone());
    }
    if !object.uses_ordinary_named_reads() {
        return if length {
            read_typed_array_length(object, context)
        } else {
            None
        };
    }
    let cache = &code.ic[ic as usize];
    let own = {
        let borrowed = object.try_borrow().ok()?;
        cache.read_data(&borrowed)
    };
    own.or_else(|| cache.read_chain_value(object))
        .or_else(|| read_data_through_chain(object, cache))
}

fn read_mutable_own_data_optimized(
    code: &CodeBlock,
    object: &JsObject,
    ic: u32,
) -> Option<JsValue> {
    if !ptr::eq(
        object.vtable(),
        &raw const crate::object::internal_methods::ORDINARY_INTERNAL_METHODS,
    ) {
        return None;
    }
    let borrowed = object.try_borrow().ok()?;
    let props = borrowed.properties();
    let shape = props.shape.to_shared()?;
    let cache = &code.ic[ic as usize];
    let key = PropertyKey::from(cache.name.clone());
    let slot = shape.lookup(&key)?;
    if slot
        .attributes
        .intersects(SlotAttributes::PROTOTYPE | SlotAttributes::GET | SlotAttributes::SET)
        || !slot.attributes.contains(SlotAttributes::WRITABLE)
    {
        return None;
    }
    let value = props.storage.get(slot.index as usize)?;
    if !value.is_number() {
        return None;
    }
    cache.set(&props.shape, slot);
    Some(value.clone())
}

static ALWAYS_POISONED: u8 = 1;

extern "C" fn fast_binding_env_poison_flag(
    realm: *const Realm,
    callee: *const JsValue,
) -> *const u8 {
    // SAFETY: `realm` is owned by `KernelDeps` and `callee` stays live across the call.
    let realm = unsafe { &*realm };
    if realm.environment().poisoned() {
        return &raw const ALWAYS_POISONED;
    }
    let Some(object) = (unsafe { callee.as_ref() }).and_then(JsValue::as_object_borrowed) else {
        return &raw const ALWAYS_POISONED;
    };
    if !OrdinaryFunction::is_function_object(&object) || object.try_borrow().is_err() {
        return &raw const ALWAYS_POISONED;
    }
    let Some(ordinary) = object.downcast_ref::<OrdinaryFunction>() else {
        return &raw const ALWAYS_POISONED;
    };
    match ordinary
        .environments
        .current_declarative_ref(realm.environment())
    {
        Some(environment) if !environment.with() => environment.jit_poison_flag().cast::<u8>(),
        _ => &raw const ALWAYS_POISONED,
    }
}

fn read_binding_optimized(
    code: &CodeBlock,
    realm: &Realm,
    callee: *const JsValue,
    index: u32,
) -> Option<JsValue> {
    with_optimized_binding(code, realm, callee, index, DeclarativeEnvironment::get)
}

fn with_optimized_binding<T>(
    code: &CodeBlock,
    realm: &Realm,
    callee: *const JsValue,
    index: u32,
    read: impl FnOnce(&DeclarativeEnvironment, u32) -> Option<T>,
) -> Option<T> {
    if !super::graph::binding_env_unpoisoned_ref(callee, realm.environment()) {
        return None;
    }
    let locator = &code.bindings[index as usize];
    match locator.scope() {
        BindingLocatorScope::GlobalDeclarative => {
            read(realm.environment(), locator.binding_index())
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
            read(environment, locator.binding_index())
        }
        BindingLocatorScope::GlobalObject => None,
    }
}

fn read_global_in_code(
    realm: &Realm,
    callee: *const JsValue,
    code: &CodeBlock,
    index: u32,
    ic: u32,
    is_callee_code: bool,
) -> Option<JsValue> {
    let locator = &code.bindings[index as usize];
    if !locator.is_global()
        || realm.environment().poisoned()
        || realm.is_global_lex_shadowed(locator.name())
    {
        return None;
    }
    if !is_callee_code && !super::graph::binding_env_unpoisoned_ref(callee, realm.environment()) {
        return None;
    }
    let global = realm.global_object();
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

fn read_string_proto_in_code(realm: &Realm, code: &CodeBlock, ic: u32) -> Option<JsValue> {
    let name = &code.ic[ic as usize].name;
    if *name == StaticJsStrings::LENGTH {
        return None;
    }
    let key = PropertyKey::from(name.clone());
    if !matches!(key, PropertyKey::String(_)) {
        return None;
    }
    let object = realm.intrinsics().constructors().string().prototype();
    if !object.is::<JsString>() && !object.uses_ordinary_named_reads() {
        return None;
    }
    let borrowed = object.try_borrow().ok()?;
    let slot = borrowed.shape().lookup(&key)?;
    if slot
        .attributes
        .intersects(SlotAttributes::PROTOTYPE | SlotAttributes::GET | SlotAttributes::SET)
    {
        return None;
    }
    borrowed
        .properties()
        .storage
        .get(slot.index as usize)
        .cloned()
}

/// Extract raw code-unit pointer, length, and encoding (`1` = Latin-1, `2` = UTF-16)
/// from a rooted `*const JsValue` holding a `JsString`. Returns `0` on failure.
pub(super) extern "C" fn read_fast_string(
    owner: *const JsValue,
    out_data: *mut *const u8,
    out_len: *mut u32,
) -> u32 {
    // SAFETY: `owner` points to a live `JsValue` (rooted register or property slot).
    let Some(string) = (unsafe { owner.as_ref() }).and_then(JsValue::as_string_borrowed) else {
        return 0;
    };
    let Ok(len) = u32::try_from(string.len()) else {
        return 0;
    };
    // SAFETY: `out_data` and `out_len` are caller-provided stack slots.
    unsafe {
        *out_len = len;
        match string.as_str().variant() {
            JsStrVariant::Latin1(bytes) => {
                *out_data = bytes.as_ptr();
                1
            }
            JsStrVariant::Utf16(units) => {
                *out_data = units.as_ptr().cast::<u8>();
                2
            }
        }
    }
}

/// Read an own `i32` indexed element from a `JsObject` array with holey/element storage.
/// Returns `1` and writes `*out_val` on hit, or `0` on hole, OOB, accessor, or non-i32.
pub(super) extern "C" fn read_fast_holey_i32(
    owner: *const JsValue,
    key: u32,
    out_val: *mut i32,
) -> u32 {
    // SAFETY: `owner` points to a live `JsValue` (rooted register or property slot).
    let Some(object) = (unsafe { owner.as_ref() }).and_then(JsValue::as_object_borrowed) else {
        return 0;
    };
    let Ok(borrowed) = object.try_borrow() else {
        return 0;
    };
    let Some(Some(value)) = borrowed
        .properties()
        .indexed_properties()
        .get_simple_value(key)
    else {
        return 0;
    };
    let Some(int) = value.as_i32() else {
        return 0;
    };
    // SAFETY: `out_val` is a caller-provided stack slot.
    unsafe {
        *out_val = int;
    }
    1
}

/// An input resolved at kernel entry. A captured slot that the kernel
/// updates has a mutable variable in place of its initial value.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Register(u8),
    This,
    Binding(u32),
    /// A read from an inlined function's environment. The callee is a prior
    /// input whose identity is checked before loading the binding.
    CalleeBinding {
        code: u16,
        callee: u8,
        binding: u32,
    },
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
    /// An own data property on `String.prototype` (e.g. `charCodeAt`).
    StringProto {
        /// `0` for the outer function's `CodeBlock`; `1 + k` for `callee_codes[k]`.
        code: u16,
        ic: u32,
    },
}

impl Source {
    fn is_global_lexical(self, code: &CodeBlock) -> bool {
        matches!(self, Self::Binding(index)
            if code.bindings[index as usize].scope() == BindingLocatorScope::GlobalDeclarative)
    }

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
                    try_read_by_name_or_chain::<true>(object, context, ic.into()).or_else(|| {
                        read_typed_array_length(&*object.as_object_borrowed()?, Some(context))
                    })
                } else {
                    try_read_by_name_or_chain::<false>(object, context, ic.into())
                }
            }
            Self::CalleeBinding { .. }
            | Self::Global { .. }
            | Self::Named { .. }
            | Self::StringProto { .. } => None,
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
                    && (env.receiver.bits & JsValue::JIT_KIND_MASK)
                        != JsValue::JIT_FIRST_POINTER_TAG
                {
                    return None;
                }
                // SAFETY: receiver stays live for the activation.
                Some(unsafe { env.receiver.clone_value() })
            }
            Self::Binding(index) => {
                read_binding_optimized(env.function.code(), env.function.realm, env.callee, index)
            }
            Self::CalleeBinding {
                code,
                callee,
                binding,
            } => read_binding_optimized(
                resolve_code(code).0,
                env.function.realm,
                &raw const inputs[usize::from(callee)],
                binding,
            ),
            Self::Global { code, binding, ic } => {
                let (block, is_callee) = resolve_code(code);
                read_global_in_code(
                    env.function.realm,
                    env.callee,
                    block,
                    binding,
                    ic,
                    is_callee,
                )
            }
            Self::Named {
                object,
                code,
                ic,
                length,
            } => {
                let object = inputs[usize::from(object)].as_object_borrowed()?;
                let (block, _) = resolve_code(code);
                read_named_in_code(None, block, &object, ic, length)
            }
            Self::StringProto { code, ic } => {
                let (block, _) = resolve_code(code);
                read_string_proto_in_code(env.function.realm, block, ic)
            }
        }
    }

    /// Hot-path read for executing a compiled kernel directly from an optimizing-tier frame.
    #[inline]
    fn read_optimized_native(
        self,
        context: &Context,
        env: &OptimizedLoopEnv<'_>,
        inputs: &[NativeValue],
    ) -> Option<NativeValue> {
        match self {
            Self::Register(register) => Some(env.registers[usize::from(register)]),
            Self::This => {
                if !env.function.code().strict()
                    && (env.receiver.bits & JsValue::JIT_KIND_MASK)
                        != JsValue::JIT_FIRST_POINTER_TAG
                {
                    return None;
                }
                Some(env.receiver)
            }
            Self::Binding(index) => env.root_value(read_binding_optimized(
                env.function.code(),
                env.function.realm,
                env.callee,
                index,
            )?),
            Self::Global {
                code: 0,
                binding,
                ic,
            } => env.root_value(read_global_in_code(
                env.function.realm,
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
                // SAFETY: earlier inputs stay live for the entire activation.
                let object = unsafe { inputs[usize::from(object)].as_js_value_ref() }
                    .as_object_borrowed()?;
                env.root_value(read_named_in_code(
                    Some(context),
                    env.function.code(),
                    &object,
                    ic,
                    length,
                )?)
            }
            Self::CalleeBinding { .. }
            | Self::Global { .. }
            | Self::Named { .. }
            | Self::StringProto { .. } => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CalleeGuard {
    None,
    /// Native builtin or other callee requiring exact `JsObject` identity.
    Exact,
    /// Ordinary JS function validated by vtable/borrow, realm, and compiled
    /// (or lazy-source) `CodeBlock` pointer.
    Ordinary {
        /// `1 + pos` into `Layout::callee_codes`.
        code_index: u16,
        /// Require `OrdinaryFunction::environments.depth == 0` because the
        /// inlined body resolves globals against the realm environment only.
        require_empty_env: bool,
    },
}

struct Input {
    source: Source,
    kind: Kind,
    /// Guard the fast prologue must emit before using this callee input.
    callee_guard: CalleeGuard,
}

/// The representation a kernel must verify on each entry.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ArrayStorage {
    DenseI32,
    DenseF64,
    /// Boxed or holey values checked one load at a time.
    Boxed,
    /// A numeric view of an unshared, engine-owned buffer.
    Typed(TypedArrayKind),
}

#[derive(Clone, Copy)]
struct Array {
    input: u8,
    storage: ArrayStorage,
    /// All accesses to this view, including aliases and inlined calls, allow immutable storage.
    read_only: bool,
}

/// A scalarized mutable own-data property held in a loop variable and written back on exit.
#[derive(Clone, Copy)]
struct MutableProp {
    object: u8,
    /// `0` for the outer function's `CodeBlock`; `1 + k` for `callee_codes[k]`.
    code: u16,
    ic: u32,
    kind: Kind,
}

impl Array {
    fn element(self) -> Kind {
        match self.storage {
            ArrayStorage::DenseF64 => Kind::Double,
            ArrayStorage::DenseI32 | ArrayStorage::Boxed => Kind::Int,
            ArrayStorage::Typed(kind) => Self::typed_element(kind).expect("supported typed view"),
        }
    }

    /// Numeric representation of a typed load. The entire unsigned 32-bit range
    /// is exact as a double, including values above the signed integer limit.
    fn typed_element(kind: TypedArrayKind) -> Option<Kind> {
        match kind {
            TypedArrayKind::Int8
            | TypedArrayKind::Uint8
            | TypedArrayKind::Uint8Clamped
            | TypedArrayKind::Int16
            | TypedArrayKind::Uint16
            | TypedArrayKind::Int32 => Some(Kind::Int),
            TypedArrayKind::Uint32 | TypedArrayKind::Float32 | TypedArrayKind::Float64 => {
                Some(Kind::Double)
            }
            TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => None,
            #[cfg(feature = "float16")]
            TypedArrayKind::Float16 => None,
        }
    }

    /// Raw copies and scans use the full machine lane without an element conversion.
    fn has_native_lanes(self) -> bool {
        matches!(
            self.storage,
            ArrayStorage::DenseI32
                | ArrayStorage::DenseF64
                | ArrayStorage::Typed(TypedArrayKind::Int32)
        )
    }

    fn is_typed(self) -> bool {
        matches!(self.storage, ArrayStorage::Typed(_))
    }

    fn is_boxed(self) -> bool {
        self.storage == ArrayStorage::Boxed
    }
}

impl ArrayStorage {
    /// Only contiguous integer lanes support reassociating additions.
    /// Select the matching signedness and width while planning the kernel.
    fn sum_helper<const WRAPPING: bool>(self) -> Option<SumRange> {
        match self {
            Self::DenseI32 | Self::Typed(TypedArrayKind::Int32) => {
                Some(sum_range_helper::<i32, WRAPPING>())
            }
            Self::Typed(TypedArrayKind::Int8) => Some(sum_range_helper::<i8, WRAPPING>()),
            Self::Typed(TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped) => {
                Some(sum_range_helper::<u8, WRAPPING>())
            }
            Self::Typed(TypedArrayKind::Int16) => Some(sum_range_helper::<i16, WRAPPING>()),
            Self::Typed(TypedArrayKind::Uint16) => Some(sum_range_helper::<u16, WRAPPING>()),
            Self::Typed(TypedArrayKind::Uint32) => Some(sum_range_helper::<u32, WRAPPING>()),
            _ => None,
        }
    }

    fn classify(object: &JsObject) -> Option<Self> {
        use crate::object::IndexedPropertiesRef;
        if !object.is_array() {
            return View::typed_array(object, true).map(|(kind, _)| Self::Typed(kind));
        }
        match object
            .try_borrow()
            .ok()?
            .properties()
            .indexed_properties()
            .as_ref()
        {
            IndexedPropertiesRef::DenseI32(_) => Some(Self::DenseI32),
            IndexedPropertiesRef::DenseF64(_) => Some(Self::DenseF64),
            IndexedPropertiesRef::HoleyElement(_) | IndexedPropertiesRef::DenseElement(_) => {
                Some(Self::Boxed)
            }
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
    /// A cold/unseeded call site deopted once and already triggered a recompile.
    cold_call_recompiled: Cell<bool>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    Inside(usize),
    Outside(usize),
}

#[cfg(test)]
thread_local! {
    pub(super) static PREFIX_SCANS: Cell<usize> = const { Cell::new(0) };
}

/// A read-only common-prefix scan. Only the cursor escapes the loop.
pub(super) struct PrefixScan {
    pub(super) cursor: u8,
    pub(super) limit: u8,
    pub(super) extra: i32,
    pub(super) bases: [u8; 2],
    pub(super) binding: usize,
    pub(super) exit: u32,
}

/// A loop header that generated code can enter a kernel at.
pub(in crate::jit::baseline) struct Site {
    /// Header arrivals until the next attempt to enter a kernel.
    countdown: Cell<u32>,
    /// Direct Cranelift fast-entry for the active kernel, or null.
    /// Held in `Rc<Cell<*const u8>>` so a baseline `Site` can safely invalidate
    /// mirroring optimizing `Site`s via `Weak` references on overflow widening.
    fast_entry: Rc<Cell<*const u8>>,
    /// Weak handles to `fast_entry` cells of optimizing `Site`s borrowing kernels
    /// from this baseline `Site`.
    mirror_fast_entries: RefCell<Vec<Weak<Cell<*const u8>>>>,
    /// Monotonic counter incremented whenever `kernels` is cleared (e.g. overflow widening).
    generation: Cell<u32>,
    /// Optional baseline `Site` (owned by `tier.loops.sites`) whose compiled
    /// `FastEntry` kernels this optimizing `Site` reuses without recompiling.
    #[allow(clippy::struct_field_names)]
    borrowed_site: Cell<*const Site>,
    /// `generation` of `borrowed_site` when it was linked.
    borrowed_gen: Cell<u32>,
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
    /// Consecutive guard misses across existing compiled kernels.
    miss_streak: Cell<u32>,
    /// Guard misses to skip before attempting to compile another kernel for a
    /// site that already has compiled kernels.
    compile_cooldown: Cell<u32>,
    compile_retry: Cell<u32>,
}

impl Site {
    fn new(
        code: &CodeBlock,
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
        // Exclude dead code inside `[first..=last]` (such as a trailing backedge
        // after an unconditional `return`) by requiring forward reachability from
        // the header before backward reachability to the header.
        let mut reachable = vec![false; range.len()];
        reachable[0] = true;
        let mut reach_work = vec![0_usize];
        while let Some(index) = reach_work.pop() {
            for pc in successors(&range[index]) {
                if let Some(target) = find(pc)
                    && target >= first
                    && target <= last
                {
                    let rel = target - first;
                    if !reachable[rel] {
                        reachable[rel] = true;
                        reach_work.push(rel);
                    }
                }
            }
        }
        // Only the reachable bytecodes that can return to the header belong to the loop.
        let mut member = vec![false; range.len()];
        loop {
            let mut changed = false;
            for (index, op) in range.iter().enumerate().rev() {
                if !reachable[index] {
                    continue;
                }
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
        let mut has_store_named = false;
        let mut has_cold_deopt = false;
        let mut loop_operations = Vec::with_capacity(count);
        for (op, _) in range.iter().zip(&member).filter(|(_, member)| **member) {
            if super::needs_lexical_receiver(code, &op.instruction) {
                return None;
            }
            let step = match Step::decode(&op.instruction, allow_calls) {
                Some(step) => step,
                // A failed VM summary leaves the original call and update
                // in place. Only the call-aware kernel can run that body.
                None if allow_calls
                    && super::super::optimizable_iteration(code, &op.instruction) =>
                {
                    Step::Iteration
                }
                None if allow_calls && op.targets.len() <= 1 => {
                    has_cold_deopt = true;
                    Step::ColdDeopt
                }
                None => return None,
            };
            iterates |= matches!(step, Step::Iteration);
            has_calls |= matches!(step, Step::Call(_));
            has_store_named |= matches!(step, Step::StoreNamed(..));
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
                cold_call_recompiled: Cell::new(false),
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
                    && !matches!(op.step, Step::Iteration | Step::Call(_) | Step::ColdDeopt)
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
                if matches!(op.step, Step::ColdDeopt) {
                    continue;
                }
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
                op.depth = if has_cold_deopt {
                    depth.unwrap_or(0)
                } else {
                    depth?
                };
            }
        }
        let has_bindings = loop_operations
            .iter()
            .any(|op| matches!(op.step, Step::Hoisted(_, Source::Binding(_))));
        if has_store_named && has_bindings {
            return None;
        }
        let use_deopt = allow_calls && !has_bindings;
        if has_cold_deopt {
            if !use_deopt || matches!(loop_operations[0].step, Step::ColdDeopt) {
                return None;
            }
            // Verify the header can still reach a backedge without hitting any `ColdDeopt`.
            let mut visited = vec![false; loop_operations.len()];
            let mut stack = vec![0_usize];
            visited[0] = true;
            let mut can_loop = false;
            while let Some(idx) = stack.pop() {
                let op = &loop_operations[idx];
                if matches!(op.step, Step::ColdDeopt) {
                    continue;
                }
                for succ in std::iter::once(op.next).chain(op.branch) {
                    let Target::Inside(target) = succ else {
                        continue;
                    };
                    if target == 0 {
                        can_loop = true;
                        break;
                    }
                    if !matches!(loop_operations[target].step, Step::ColdDeopt) && !visited[target]
                    {
                        visited[target] = true;
                        stack.push(target);
                    }
                }
                if can_loop {
                    break;
                }
            }
            if !can_loop {
                return None;
            }
        }
        if !has_calls && !has_cold_deopt {
            Self::collapse_clamp_diamonds(&mut loop_operations);
        }
        let mut resumable_ops = Vec::new();
        let mut op_to_resume_slot = vec![u16::MAX; loop_operations.len()];
        op_to_resume_slot[0] = 0;
        resumable_ops.push(0);
        if !has_calls && !use_deopt {
            for (index, op) in loop_operations.iter().enumerate().skip(1) {
                let can_fail = match op.step {
                    Step::Binary(_, _, _, Binary::Compare(_))
                    | Step::LooseEqual(..)
                    | Step::Constant(..)
                    | Step::Move(..)
                    | Step::Not(..)
                    | Step::Clamp(..)
                    | Step::Compare(..)
                    | Step::Test(..)
                    | Step::Named(..)
                    | Step::StoreNamed(..)
                    | Step::StoreBinding(..)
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
                    | Step::Iteration
                    | Step::ColdDeopt => true,
                };
                if can_fail {
                    op_to_resume_slot[index] = resumable_ops.len() as u16;
                    resumable_ops.push(index);
                }
            }
        }
        Some(Self {
            countdown: Cell::new(threshold),
            fast_entry: Rc::new(Cell::new(ptr::null())),
            mirror_fast_entries: RefCell::default(),
            generation: Cell::new(0),
            borrowed_site: Cell::new(ptr::null()),
            borrowed_gen: Cell::new(0),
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
            miss_streak: Cell::new(0),
            compile_cooldown: Cell::new(0),
            compile_retry: Cell::new(32),
        })
    }

    /// Lowers `if (x < lo) x = lo; else if (x > hi) x = hi;` diamonds inside
    /// non-call loops into a single straight-line `Step::Clamp(x, lo, hi)` so
    /// counted-loop bounds analysis can prove the loop and emit branchless selects.
    fn collapse_clamp_diamonds(ops: &mut Vec<LoopOperation>) {
        let len = ops.len();
        if len < 7 {
            return;
        }
        let mut in_degree = vec![0_u16; len];
        in_degree[0] = 1;
        for op in ops.iter() {
            for target in std::iter::once(op.next).chain(op.branch) {
                if let Target::Inside(idx) = target {
                    in_degree[idx] = in_degree[idx].saturating_add(1);
                }
            }
        }
        let find_preceding_const =
            |ops: &[LoopOperation], before: usize, reg: u8| -> Option<(Kind, u64)> {
                let mut cur = before;
                while cur > 0 {
                    // Never walk across a CFG merge point (including `before` itself):
                    // `cur - 1` does not dominate `cur` when `in_degree[cur] != 1`.
                    if in_degree[cur] != 1 {
                        break;
                    }
                    cur -= 1;
                    let op = &ops[cur];
                    if op.branch.is_some() || op.next != Target::Inside(cur + 1) {
                        break;
                    }
                    if let Step::Constant(dst, kind, bits) = op.step
                        && dst == reg
                        && matches!(kind, Kind::Int | Kind::Double)
                    {
                        return Some((kind, bits));
                    }
                    if (op.step.effects().1 & bit(reg)) != 0 {
                        break;
                    }
                }
                None
            };
        let match_assign = |ops: &[LoopOperation],
                            start: usize,
                            end: usize,
                            dst: u8,
                            src: u8,
                            src_const: Option<(Kind, u64)>,
                            join_live: u64|
         -> bool {
            if start >= end {
                return false;
            }
            for idx in start..end {
                if in_degree[idx] != 1 || ops[idx].branch.is_some() {
                    return false;
                }
                if idx + 1 < end && ops[idx].next != Target::Inside(idx + 1) {
                    return false;
                }
            }
            match end - start {
                1 => match ops[start].step {
                    Step::Move(d, s) => d == dst && s == src,
                    Step::Constant(d, k, bits) => d == dst && src_const == Some((k, bits)),
                    _ => false,
                },
                2 => {
                    matches!(
                        (ops[start].step, ops[start + 1].step),
                        (Step::Constant(tmp, k, bits), Step::Move(d, s))
                            if tmp != dst
                                && tmp != src
                                && d == dst
                                && s == tmp
                                && src_const == Some((k, bits))
                                && (join_live & bit(tmp)) == 0
                    )
                }
                _ => false,
            }
        };

        let mut removed = vec![false; len];
        let mut any_changed = false;
        let mut a = 1_usize;
        while a + 4 < len {
            let (x, lo_reg) = match ops[a].step {
                Step::Compare(x, lo, IntCC::SignedGreaterThanOrEqual)
                | Step::Compare(lo, x, IntCC::SignedLessThanOrEqual)
                    if x != lo =>
                {
                    (x, lo)
                }
                _ => {
                    a += 1;
                    continue;
                }
            };
            let (Target::Inside(next_a), Some(Target::Inside(b))) = (ops[a].next, ops[a].branch)
            else {
                a += 1;
                continue;
            };
            if next_a != a + 1 || b <= a + 2 || b + 2 >= len || in_degree[b] != 1 {
                a += 1;
                continue;
            }
            let jmp_idx = b - 1;
            if !matches!(ops[jmp_idx].step, Step::Jump) || in_degree[jmp_idx] != 1 {
                a += 1;
                continue;
            }
            let Target::Inside(join) = ops[jmp_idx].next else {
                a += 1;
                continue;
            };
            if join <= b + 1 || join >= len {
                a += 1;
                continue;
            }
            let join_live = ops[join].live;
            let lo_const = find_preceding_const(ops, a, lo_reg);
            if !match_assign(ops, a + 1, jmp_idx, x, lo_reg, lo_const, join_live)
                || ops[jmp_idx - 1].next != Target::Inside(jmp_idx)
            {
                a += 1;
                continue;
            }

            // Optional constant load for `hi` at `b` before the second compare.
            let (hoist_hi, cmp_hi) = if let Step::Constant(hi_c, hk, hbits) = ops[b].step
                && matches!(hk, Kind::Int | Kind::Double)
                && hi_c != x
                && hi_c != lo_reg
                && (join_live & bit(hi_c)) == 0
                && ops[b].branch.is_none()
                && ops[b].next == Target::Inside(b + 1)
                && b + 2 < join
                && in_degree[b + 1] == 1
            {
                (Some((hi_c, hk, hbits)), b + 1)
            } else {
                (None, b)
            };

            let (x2, hi_reg) = match ops[cmp_hi].step {
                Step::Compare(x2, hi, IntCC::SignedLessThanOrEqual)
                | Step::Compare(hi, x2, IntCC::SignedGreaterThanOrEqual)
                    if x2 == x && hi != x =>
                {
                    (x2, hi)
                }
                _ => {
                    a += 1;
                    continue;
                }
            };
            debug_assert_eq!(x2, x);
            if ops[cmp_hi].next != Target::Inside(cmp_hi + 1)
                || ops[cmp_hi].branch != Some(Target::Inside(join))
            {
                a += 1;
                continue;
            }
            if let Some((hi_c, _, _)) = hoist_hi
                && hi_c != hi_reg
            {
                a += 1;
                continue;
            }
            let hi_const = hoist_hi
                .map(|(_, hk, hbits)| (hk, hbits))
                .or_else(|| find_preceding_const(ops, a, hi_reg));
            if !match_assign(ops, cmp_hi + 1, join, x, hi_reg, hi_const, join_live)
                || ops[join - 1].next != Target::Inside(join)
            {
                a += 1;
                continue;
            }

            let join_pc = ops[join].pc;
            let live_a = ops[a].live;
            if let Some((hi_c, hk, hbits)) = hoist_hi {
                ops[a].step = Step::Constant(hi_c, hk, hbits);
                ops[a].next = Target::Inside(a + 1);
                ops[a].branch = None;
                ops[a].next_pc = ops[a + 1].pc;

                ops[a + 1].step = Step::Clamp(x, lo_reg, hi_reg);
                ops[a + 1].next = Target::Inside(join);
                ops[a + 1].branch = None;
                ops[a + 1].next_pc = join_pc;
                ops[a + 1].live = live_a | bit(hi_c);

                for r in &mut removed[(a + 2)..join] {
                    *r = true;
                }
            } else {
                ops[a].step = Step::Clamp(x, lo_reg, hi_reg);
                ops[a].next = Target::Inside(join);
                ops[a].branch = None;
                ops[a].next_pc = join_pc;

                for r in &mut removed[(a + 1)..join] {
                    *r = true;
                }
            }
            any_changed = true;
            a = join;
        }
        if !any_changed {
            return;
        }
        let mut remap = vec![0_usize; len];
        let mut new_len = 0_usize;
        for (old_idx, &is_rem) in removed.iter().enumerate() {
            if !is_rem {
                remap[old_idx] = new_len;
                new_len += 1;
            }
        }
        let mut compacted = Vec::with_capacity(new_len);
        for (old_idx, mut op) in ops.drain(..).enumerate() {
            if removed[old_idx] {
                continue;
            }
            if let Target::Inside(t) = op.next {
                op.next = Target::Inside(remap[t]);
            }
            if let Some(Target::Inside(t)) = op.branch {
                op.branch = Some(Target::Inside(remap[t]));
            }
            compacted.push(op);
        }
        *ops = compacted;
    }

    fn clear_kernels_and_fast(&self) {
        self.kernels.borrow_mut().clear();
        self.fast_entry.set(ptr::null());
        self.miss_streak.set(0);
        self.compile_cooldown.set(0);
        self.compile_retry.set(32);
        self.generation.set(self.generation.get().wrapping_add(1));
        self.mirror_fast_entries.borrow_mut().retain(|weak| {
            if let Some(cell) = weak.upgrade() {
                cell.set(ptr::null());
                true
            } else {
                false
            }
        });
    }

    /// Returns `true` when there is a path from the loop header (`0`) back to
    /// `0` without visiting `skip` or any `Step::ColdDeopt`, meaning `skip`
    /// lies on a cold/optional branch that can safely deopt without preventing
    /// loop execution.
    pub(super) fn can_loop_without(&self, skip: usize) -> bool {
        if skip == 0 || matches!(self.operations[0].step, Step::ColdDeopt) {
            return false;
        }
        let count = self.operations.len();
        let mut visited = vec![false; count];
        let mut stack = vec![0_usize];
        visited[0] = true;
        while let Some(idx) = stack.pop() {
            let op = &self.operations[idx];
            if matches!(op.step, Step::ColdDeopt) {
                continue;
            }
            for succ in std::iter::once(op.next).chain(op.branch) {
                let Target::Inside(target) = succ else {
                    continue;
                };
                if target == 0 {
                    return true;
                }
                if target != skip
                    && !matches!(self.operations[target].step, Step::ColdDeopt)
                    && !visited[target]
                {
                    visited[target] = true;
                    stack.push(target);
                }
            }
        }
        false
    }

    /// Filter out loop sites that cannot pay back their `graph::emit` jump-table
    /// and CFG compile cost: oversized loops, loops whose element ICs already
    /// observed non-dense storage, and call-containing loops whose call sites
    /// statically or via seeded ICs cannot be inlined.
    fn validate_plan_site(&self, code: &CodeBlock, operations: &[Operation]) -> bool {
        use crate::vm::IndexedKind;

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Producer {
            FrameBinding,
            Global,
            Named(u32),
            CallResult,
            LoadResult,
            MutableProp,
            Other,
        }

        let has_load = self
            .operations
            .iter()
            .any(|op| matches!(op.step, Step::Load(..)));
        let has_store = self
            .operations
            .iter()
            .any(|op| matches!(op.step, Step::Store(..)));
        let has_store_named = self
            .operations
            .iter()
            .any(|op| matches!(op.step, Step::StoreNamed(..)));
        let max_ops = if self.use_deopt {
            MAX_DEOPT_PLAN_OPERATIONS
        } else if !self.has_calls && (has_load || has_store) {
            MAX_NUMERIC_PLAN_OPERATIONS
        } else {
            MAX_PLAN_OPERATIONS
        };
        if self.operations.len() > max_ops {
            return false;
        }
        if !self.has_calls && !has_load && !has_store && !has_store_named && operations.len() > 150
        {
            return false;
        }
        for (op_idx, op) in self.operations.iter().enumerate() {
            if self.use_deopt && self.can_loop_without(op_idx) {
                continue;
            }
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
            let has_bindings = self
                .operations
                .iter()
                .any(|op| matches!(op.step, Step::Hoisted(_, Source::Binding(_))));
            if !has_store
                && !has_bindings
                && self.operations.len() <= 24
                && (has_store_named || self.exits.len() >= 2)
            {
                return false;
            }
            if has_store_named && !has_load {
                let has_internal_branch = self
                    .operations
                    .iter()
                    .any(|op| matches!(op.branch, Some(Target::Inside(target)) if target != 0));
                if has_internal_branch {
                    return false;
                }
            }
            if has_load && has_store && self.operations.len() >= 6 {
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
            let mut from_named = 0_u64;
            loop {
                let prev = from_named;
                for op in &self.operations {
                    match op.step {
                        Step::Named(dst, _, _, false) => from_named |= bit(usize::from(dst)),
                        Step::Move(dst, src) if (from_named & bit(usize::from(src))) != 0 => {
                            from_named |= bit(usize::from(dst));
                        }
                        _ => {}
                    }
                }
                if from_named == prev {
                    break;
                }
            }
            let chased = from_named & self.operations[0].live;
            if chased != 0
                && self.operations.iter().any(|op| match op.step {
                    Step::Named(_, obj, _, _)
                    | Step::StoreNamed(obj, _, _)
                    | Step::Load(_, obj, _, _)
                    | Step::Store(obj, _, _) => (chased & bit(usize::from(obj))) != 0,
                    _ => false,
                })
            {
                return false;
            }
            return true;
        }

        let is_written_prop = |ic: u32| -> bool {
            has_store_named
                && code.ic.get(ic as usize).is_some_and(|read_ic| {
                    self.operations.iter().any(|op| {
                        matches!(
                            op.step,
                            Step::StoreNamed(_, _, write_ic)
                                if code
                                    .ic
                                    .get(write_ic as usize)
                                    .is_some_and(|w| w.name == read_ic.name)
                        )
                    })
                })
        };

        let merge = |a: Producer, b: Producer| {
            if a == b {
                a
            } else if a == Producer::CallResult || b == Producer::CallResult {
                Producer::CallResult
            } else if a == Producer::LoadResult || b == Producer::LoadResult {
                Producer::LoadResult
            } else if a == Producer::MutableProp || b == Producer::MutableProp {
                Producer::MutableProp
            } else {
                Producer::Other
            }
        };

        let count = self.operations.len();
        let mut reg_in: Vec<Option<[Producer; MAX_REGISTERS]>> = vec![None; count];
        let mut stack_in: Vec<Option<ArrayVec<Producer, MAX_LOOP_OPERANDS>>> = vec![None; count];
        reg_in[0] = Some([Producer::Other; MAX_REGISTERS]);
        stack_in[0] = Some(ArrayVec::new());
        let mut work = vec![0_usize];
        let mut reached_backedge = false;

        while let Some(index) = work.pop() {
            let mut regs = reg_in[index].expect("visited regs");
            let mut stack = stack_in[index].clone().expect("visited stack");
            let op = &self.operations[index];
            match op.step {
                Step::ColdDeopt => continue,
                Step::Hoisted(dst, source @ Source::Binding(_)) => {
                    // A top-level const callback has the same entry identity
                    // guard as a global function, even for a discarded result.
                    regs[usize::from(dst)] = if source.is_global_lexical(code) {
                        Producer::Global
                    } else {
                        Producer::FrameBinding
                    };
                }
                Step::Hoisted(dst, Source::Global { .. }) => {
                    regs[usize::from(dst)] = Producer::Global;
                }
                Step::Named(dst, obj, ic, length) => {
                    if matches!(
                        regs[usize::from(obj)],
                        Producer::CallResult | Producer::LoadResult | Producer::MutableProp
                    ) {
                        return false;
                    }
                    regs[usize::from(dst)] = if length {
                        Producer::Other
                    } else if is_written_prop(ic) {
                        Producer::MutableProp
                    } else {
                        Producer::Named(ic)
                    };
                }
                Step::StoreNamed(obj, _, _) => {
                    if matches!(
                        regs[usize::from(obj)],
                        Producer::CallResult | Producer::LoadResult | Producer::MutableProp
                    ) {
                        return false;
                    }
                }
                Step::Load(dst, obj, _, _) => {
                    if matches!(
                        regs[usize::from(obj)],
                        Producer::CallResult | Producer::LoadResult | Producer::MutableProp
                    ) {
                        return false;
                    }
                    regs[usize::from(dst)] = Producer::LoadResult;
                }
                Step::Store(obj, _, _) => {
                    if matches!(
                        regs[usize::from(obj)],
                        Producer::CallResult | Producer::LoadResult | Producer::MutableProp
                    ) {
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
                        regs[usize::from(dst)] = match popped {
                            Producer::CallResult => Producer::CallResult,
                            Producer::LoadResult => Producer::LoadResult,
                            Producer::MutableProp => Producer::MutableProp,
                            _ => Producer::Other,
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
                    if matches!(
                        callee,
                        Producer::FrameBinding | Producer::LoadResult | Producer::MutableProp
                    ) || matches!(
                        recv,
                        Producer::CallResult | Producer::LoadResult | Producer::MutableProp
                    ) {
                        return false;
                    }
                    // A bare call may be inlinable in either caller mode. Layout
                    // analysis checks the actual callee's strictness and uses of
                    // `this` before accepting an undefined receiver.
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
                    let is_backwards_store_only = !has_load && has_store && has_dec && !has_inc;
                    // A global function can update a numeric binding even
                    // when its result is discarded. The prologue guards its
                    // identity and layout checks all effects before entry.
                    let reject_unseeded = (is_void && callee != Producer::Global)
                        || (recv == Producer::Global && !has_store)
                        || is_backwards_store_only;
                    let ic_has_inlinable_inherited = |candidate: &crate::vm::InlineCache| {
                        let inherited = candidate.native_inherited_slots();
                        let own = candidate.native_own_snapshots();
                        !inherited.is_empty()
                            && own.is_empty()
                            && inherited.iter().any(|slot| {
                                let Some(obj) = slot.value.as_object_borrowed() else {
                                    return false;
                                };
                                if obj.try_borrow().is_err() {
                                    return false;
                                }
                                if let Some(native) = obj.downcast_ref::<NativeFunctionObject>() {
                                    return (argc == 2
                                        && (native.f.is_pointer(Math::max)
                                            || native.f.is_pointer(Math::min)))
                                        || (argc == 1
                                            && (native.f.is_pointer(Math::floor)
                                                || native
                                                    .f
                                                    .is_pointer(JsStringBuiltin::char_code_at)));
                                }
                                if !OrdinaryFunction::is_function_object(&obj) {
                                    return false;
                                }
                                let Some(ord) = obj.downcast_ref::<OrdinaryFunction>() else {
                                    return false;
                                };
                                if ord.environments.len() != 0 {
                                    return false;
                                }
                                ord.compiled_code_gc()
                                    .is_some_and(|c| CalleePlan::is_inlinable(&c, MAX_INLINE_DEPTH))
                            })
                    };
                    let allow_unseeded_method = is_void
                        && argc >= 2
                        && recv != Producer::Global
                        && self.operations.len() <= 64
                        && !is_backwards_store_only;
                    let mut call_ok = true;
                    if let Producer::Named(ic) = callee {
                        if let Some(ic_ref) = code.ic.get(ic as usize) {
                            let inherited = ic_ref.native_inherited_slots();
                            let own = ic_ref.native_own_snapshots();
                            let is_string_char_code_at = argc == 1
                                && ic_ref.name == crate::js_str!("charCodeAt")
                                && !is_backwards_store_only;
                            if !inherited.is_empty() && own.is_empty() {
                                if !ic_has_inlinable_inherited(ic_ref) {
                                    call_ok = false;
                                }
                            } else if reject_unseeded && !is_string_char_code_at {
                                let unseeded = inherited.is_empty() && own.is_empty();
                                let sibling_inlinable = unseeded
                                    && code.ic.iter().any(|other| {
                                        other.name == ic_ref.name
                                            && ic_has_inlinable_inherited(other)
                                    });
                                let sibling_seeded = unseeded
                                    && code.ic.iter().any(|other| {
                                        other.name == ic_ref.name
                                            && (!other.native_inherited_slots().is_empty()
                                                || !other.native_own_snapshots().is_empty())
                                    });
                                let accept_cold_method =
                                    unseeded && allow_unseeded_method && !sibling_seeded;
                                if !sibling_inlinable && !accept_cold_method {
                                    call_ok = false;
                                }
                            }
                        } else if reject_unseeded {
                            call_ok = false;
                        }
                    } else if reject_unseeded {
                        call_ok = false;
                    }
                    if !call_ok {
                        if self.use_deopt && self.can_loop_without(index) {
                            continue;
                        }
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
                if target_idx == 0 {
                    reached_backedge = true;
                }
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
        reached_backedge
    }

    pub(super) const fn has_calls(&self) -> bool {
        self.has_calls || self.use_deopt
    }

    pub(super) const fn has_js_calls(&self) -> bool {
        self.has_calls
    }

    /// True if executing this loop site can mutate any object property, indexed
    /// element, or run JS (which could invalidate `ConstDeps` or `FieldRepDeps`).
    pub(super) fn may_mutate_const_deps(&self) -> bool {
        self.has_calls
            || self.use_deopt
            || self.operations.iter().any(|op| {
                matches!(
                    op.step,
                    Step::Store(..) | Step::StoreNamed(..) | Step::StoreBinding(..) | Step::Call(_)
                )
            })
    }

    pub(super) fn has_indexed_access(&self) -> bool {
        self.operations
            .iter()
            .any(|op| matches!(op.step, Step::Load(..) | Step::Store(..)))
    }

    pub(super) fn call_pcs(&self) -> impl Iterator<Item = u32> + '_ {
        self.operations
            .iter()
            .filter(|op| matches!(op.step, Step::Call(_)))
            .map(|op| op.pc)
    }

    pub(super) fn can_loop_without_pc(&self, pc: u32) -> bool {
        self.use_deopt
            && self
                .operations
                .iter()
                .position(|op| op.pc == pc)
                .is_some_and(|idx| self.can_loop_without(idx))
    }

    pub(super) fn call_has_named_or_global_callee(&self, pc: u32) -> bool {
        let Some(idx) = self.operations.iter().position(|op| op.pc == pc) else {
            return false;
        };
        let Step::Call(argc) = self.operations[idx].step else {
            return false;
        };
        let mut needed_pushes = usize::from(argc) + 1;
        let mut cursor = idx;
        let mut callee_reg = None;
        while cursor > 0 {
            cursor -= 1;
            match self.operations[cursor].step {
                Step::Push(reg) => {
                    needed_pushes -= 1;
                    if needed_pushes == 0 {
                        callee_reg = Some(reg);
                        break;
                    }
                }
                Step::Call(_) | Step::Pop(_) => return false,
                _ => {}
            }
        }
        let Some(reg) = callee_reg else {
            return false;
        };
        self.operations.iter().any(|op| match op.step {
            Step::Named(dst, ..) | Step::Hoisted(dst, Source::Global { .. }) => dst == reg,
            _ => false,
        })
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
        let deopt = builder.create_block();
        builder.set_cold_block(deopt);
        let resume_points: Vec<_> = std::iter::once(interpret)
            .chain(
                self.operation_pcs()
                    .chain(self.exits.iter().map(|(pc, _)| *pc))
                    .map(|pc| blocks[&pc]),
            )
            .chain([preempt, deopt])
            .map(|block| builder.func.dfg.block_call(block, &[]))
            .collect();
        let table = builder.create_jump_table(JumpTableData::new(resume_points[0], &resume_points));
        builder.ins().br_table(resume, table);

        builder.switch_to_block(preempt);
        let status = builder
            .ins()
            .iconst(types::I64, crate::jit::JIT_BREAK_BIT as i64);
        builder.ins().jump(exit, &[status.into()]);

        builder.switch_to_block(deopt);
        let status = builder.ins().iconst(types::I64, 0);
        builder.ins().jump(exit, &[status.into()]);

        builder.switch_to_block(interpret);
    }

    /// Recognize `while (i < n [+ c] && a[x+i] === a[y+i]) ++i`.
    /// Validate the edges and liveness as well as the operand dependencies.
    pub(super) fn prefix_scan(
        &self,
        code: &CodeBlock,
        live_at: impl FnOnce(u32) -> u64,
    ) -> Option<PrefixScan> {
        use Step as S;
        let (body, extra) = match &*self.operations {
            [c, add, rest @ ..] if rest.len() == 13 => {
                let S::Constant(tmp, Kind::Int, bits) = c.step else {
                    return None;
                };
                let S::Binary(dst, len, rhs, Binary::Add) = add.step else {
                    return None;
                };
                if tmp != rhs || c.next != Target::Inside(1) || add.next != Target::Inside(2) {
                    return None;
                }
                (rest, Some((dst, len, bits as i32)))
            }
            ops => (ops, None),
        };
        let body: &[LoopOperation; 13] = body.try_into().ok()?;
        let [
            S::Binary(test, cursor, bound, Binary::Compare(IntCC::SignedLessThan)),
            S::Test(short, false),
            S::Hoisted(arr1, source @ Source::Binding(binding)),
            S::Binary(key1, x, offset1, Binary::Add),
            S::Load(left, obj1, k1, false),
            S::Hoisted(arr2, other),
            S::Binary(key2, y, offset2, Binary::Add),
            S::Load(right, obj2, k2, false),
            S::Binary(equal, lhs, rhs, Binary::Compare(IntCC::Equal)),
            S::Test(done, false),
            S::Iteration,
            S::Update(dst, src, 1),
            S::Jump,
        ] = body.each_ref().map(|op| op.step)
        else {
            return None;
        };
        let (computed, limit, extra) = extra.unwrap_or((bound, bound, 0));
        let &[(exit, _)] = self.exits.as_slice() else {
            return None;
        };
        let offset = self.operations.len() - body.len();
        let writes = self.written_registers();
        if source != other
            || !source.is_global_lexical(code)
            || computed != bound
            || test != short
            || test != done
            || equal != done
            || cursor != offset1
            || cursor != offset2
            || cursor != dst
            || cursor != src
            || arr1 != obj1
            || arr2 != obj2
            || key1 != k1
            || key2 != k2
            || arr1 == key1
            || arr2 == key2
            || left != lhs
            || right != rhs
            || [arr2, key2, right].contains(&left)
            || writes & (bit(x) | bit(y) | bit(limit)) != 0
            || writes & live_at(exit) & !bit(cursor) != 0
            || self.operations[..offset + 11]
                .iter()
                .any(|op| op.step.effects().1 & bit(cursor) != 0)
            || body[1].branch != Some(Target::Inside(offset + 9))
            || body[9].branch != Some(Target::Outside(0))
            || body[12].next != Target::Inside(0)
            || body[..12]
                .iter()
                .enumerate()
                .any(|(i, op)| op.next != Target::Inside(offset + i + 1))
        {
            return None;
        }
        #[cfg(test)]
        PREFIX_SCANS.set(PREFIX_SCANS.get() + 1);
        Some(PrefixScan {
            cursor,
            limit,
            extra,
            bases: [x, y],
            binding: binding as usize,
            exit,
        })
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

    fn baseline_deopt_resume_point(&self) -> u32 {
        self.preempt_resume_point() + 1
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
        if self.has_calls || self.use_deopt {
            return self.enter_fast_baseline(context, tier);
        }
        let (exit, had_kernels) = {
            let kernels = self.kernels.borrow();
            (
                kernels.iter().find_map(|kernel| kernel.run(context)),
                !kernels.is_empty(),
            )
        };
        let exit = if let Some(exit) = exit {
            exit
        } else {
            if !self.should_attempt_compile(had_kernels) {
                self.record_guard_miss(had_kernels);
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
                self.note_compile_miss(had_kernels);
                return None;
            };
            exit
        };
        self.miss_streak.set(0);
        if exit.failed.is_none() {
            self.retry.set(RETRY_ITERATIONS);
        }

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
                self.clear_kernels_and_fast();
            }
        }

        self.update_balance(&exit);
        Some(LoopEnterOutcome::Resume(self.resume_point(exit.target)))
    }

    fn enter_fast_baseline(
        &self,
        context: &mut Context,
        tier: &mut Tier,
    ) -> Option<LoopEnterOutcome> {
        struct ScopedActivation(MaybeUninit<super::Activation>);
        impl Drop for ScopedActivation {
            fn drop(&mut self) {
                // SAFETY: initialized in-place below before any early return after construction.
                unsafe { self.0.assume_init_drop() };
            }
        }

        // The prologue sees the callee's captured environments, not additional
        // dynamic scopes on the current interpreter frame.
        if !context.binding_locator_stable() {
            return None;
        }

        // Reserve enough interpreter frame/stack headroom so callee deopt
        // materialization (`Snapshot::restore` -> `prepare_function_call`) can
        // never hit recursion/stack limits.
        let limits = context.runtime_limits();
        let max_stack = MAX_CALL_FRAMES * (MAX_REGISTERS + MAX_LOOP_OPERANDS + MAX_CALL_ARGS + 4);
        if limits
            .recursion_depth(context.vm.frames.len(), context.vm.host_call_depth)
            .saturating_add(MAX_CALL_FRAMES)
            >= limits.recursion_limit()
            || context.vm.stack.len().saturating_add(max_stack) >= limits.stack_size_limit()
        {
            return None;
        }

        let reg_count = context.vm.frame().code_block().register_count as usize;
        if reg_count > MAX_REGISTERS {
            return None;
        }
        let realm_id = context.vm.frame().realm.jit_identity();
        let receiver_val = This::try_read(context).unwrap_or_else(JsValue::undefined);
        let receiver_native = NativeValue::borrowed(&receiver_val);
        let receiver_owner =
            if receiver_native.bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
                ptr::from_ref(&receiver_val)
            } else {
                ptr::null()
            };

        // SAFETY: `vm.stack` is not modified while `FastEntry` executes.
        let callee_val = ManuallyDrop::new(unsafe {
            ptr::read(context.vm.stack.frame_function(context.vm.frame()))
        });
        let callee_owner =
            if callee_val.jit_bits() & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
                ptr::from_ref::<JsValue>(&callee_val)
            } else {
                ptr::null()
            };

        let mut native_regs = [const { MaybeUninit::<NativeValue>::uninit() }; MAX_REGISTERS];
        let mut saved_regs =
            [const { MaybeUninit::<ManuallyDrop<JsValue>>::uninit() }; MAX_REGISTERS];
        for (i, (slot, saved)) in native_regs
            .iter_mut()
            .zip(&mut saved_regs)
            .take(reg_count)
            .enumerate()
        {
            // SAFETY: `vm.stack` owns the register value and is not mutated
            // until after all written values are cloned out of `native_regs`.
            let val = saved.write(ManuallyDrop::new(unsafe {
                ptr::read(context.vm.get_register(i))
            }));
            slot.write(NativeValue::borrowed(val));
        }

        let mut objects_slot = MaybeUninit::<ObjectRoots>::uninit();
        let objects: &ObjectRoots = ObjectRoots::init_in_place(&mut objects_slot);
        let const_gen = tier.const_gen_ptr();
        let const_watch = tier.const_watch_ptr();
        // SAFETY: `const_gen` points to `Tier::const_gen`'s heap-allocated storage.
        unsafe {
            let next_gen = (*const_gen).wrapping_add(1);
            *const_gen = if next_gen == 0 { 1 } else { next_gen };
        }
        let mut loop_iterations = context.vm.frame().loop_iteration_count;
        let mut activation_slot = ScopedActivation(MaybeUninit::<super::Activation>::uninit());
        let activation: &mut super::Activation = super::Activation::init_in_place(
            &mut activation_slot.0,
            &super::ActivationInit {
                objects: ptr::from_ref(objects),
                context: ptr::from_mut(context),
                tier: ptr::from_mut(tier),
                boundary: ptr::null_mut(),
                max_depth: 0,
                tail_call_depth_limit: 0,
                recursion_budget: 0,
                remaining_stack: 0,
                frame_stack_cost: 0,
                tier_max_frame_stack: ptr::null(),
                has_dynamic_target: false,
                stack_floor: 0,
                profile: ptr::null(),
                preemption_checks: false,
                #[cfg(test)]
                collect: false,
                const_gen,
                const_watch,
                fast_gc: boa_gc::jit::fast_gc_ptr(),
            },
        );

        // Snapshot matching fast-entry pointers before invoking so cold
        // overflow handlers can clear `self.kernels` without borrow conflicts.
        let fast_entries: ArrayVec<*const u8, MAX_KERNELS> = self
            .kernels
            .borrow()
            .iter()
            .filter(|kernel| kernel.realm_id == realm_id)
            .filter_map(|kernel| kernel.fast_entry)
            .collect();

        let had_kernels = !fast_entries.is_empty();
        let mut ran: Option<(*const u8, u32)> = None;
        for fast in fast_entries {
            // SAFETY: `fast` has the `FastEntry` ABI compiled into `Tier`'s module,
            // and `native_regs[..reg_count]` are initialized above.
            let entry: FastEntry = unsafe { std::mem::transmute(fast) };
            let resume = super::with_roots(objects, || {
                entry(
                    ptr::from_mut(activation),
                    native_regs.as_mut_ptr().cast::<NativeValue>(),
                    receiver_native.bits,
                    receiver_owner,
                    callee_owner,
                    &raw mut loop_iterations,
                )
            });
            if resume != 0 {
                ran = Some((fast, resume));
                break;
            }
        }

        if ran.is_none() {
            if !self.should_attempt_compile(had_kernels) {
                self.record_guard_miss(had_kernels);
                return None;
            }
            self.attempts.set(self.attempts.get() + 1);
            let code = Gc::clone(context.vm.frame().code_block());
            let realm = context.vm.frame().realm.clone();
            let (primary_object, primary_callee_bits) = callee_val
                .as_object_borrowed()
                .filter(|obj| OrdinaryFunction::is_function_object(obj) && obj.try_borrow().is_ok())
                .and_then(|obj| {
                    let ordinary = obj.downcast_ref::<OrdinaryFunction>()?;
                    (ordinary.environments.len() == 0)
                        .then(|| (callee_val.as_object(), Some(callee_val.jit_bits())))
                })
                .unwrap_or((None, None));
            let fast_fn = FastFunction {
                code: &code,
                realm: &realm,
                primary_callee_bits,
                primary_object,
            };
            let clock = CompileClock::start();
            let layout = {
                // SAFETY: `native_regs[..reg_count]` were initialized above.
                let reg_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        native_regs.as_mut_ptr().cast::<NativeValue>(),
                        reg_count,
                    )
                };
                let env = OptimizedLoopEnv {
                    backend_id: context.active_jit_backend_id,
                    activation,
                    function: &fast_fn,
                    registers: reg_slice,
                    receiver: receiver_native,
                    callee: callee_owner,
                };
                Layout::new_optimized(self, &env)
            };
            if layout.is_none() && !had_kernels {
                self.attempts.set(self.attempts.get().saturating_add(1));
            }
            let kernel =
                layout.and_then(|layout| emit::compile(tier, self, layout, Some(&fast_fn)));
            Tier::record_compile_time(&mut tier.stats, clock);
            let Some(kernel) = kernel else {
                self.note_compile_miss(had_kernels);
                return None;
            };
            tier.stats.loop_compiled += 1;
            let Some(fast) = kernel.fast_entry else {
                self.note_compile_miss(had_kernels);
                return None;
            };
            self.kernels.borrow_mut().push(kernel);
            tier.loops.fast_cache.insert(
                (code.debug_id, self.header, self.use_deopt),
                ptr::from_ref(self),
            );
            // SAFETY: `fast` has the `FastEntry` ABI compiled into `Tier`'s module,
            // and `native_regs[..reg_count]` are initialized above.
            let entry: FastEntry = unsafe { std::mem::transmute(fast) };
            let resume = super::with_roots(objects, || {
                entry(
                    ptr::from_mut(activation),
                    native_regs.as_mut_ptr().cast::<NativeValue>(),
                    receiver_native.bits,
                    receiver_owner,
                    callee_owner,
                    &raw mut loop_iterations,
                )
            });
            if resume == 0 {
                self.note_compile_miss(had_kernels);
                return None;
            }
            ran = Some((fast, resume));
        }

        let (fast, resume) = ran?;
        let entries = activation.loop_entries.get();
        let iters = activation.loop_iterations.get();
        let exits = activation.loop_exits.get();
        tier.stats.loop_entries += entries;
        tier.stats.loop_iterations = tier.stats.loop_iterations.saturating_add(iters);
        tier.stats.loop_exits += exits;

        let exited_or_deopted = resume == DEOPT_RESUME_CODE || exits != 0;
        let preempted = activation.preempted;
        self.record_fast_run(fast, exited_or_deopted, preempted);

        // Materialize every written register BEFORE touching `vm.stack` so all
        // `saved_regs` pointers referenced by `native_regs` remain live.
        let mut writes = ArrayVec::<(usize, JsValue), MAX_REGISTERS>::new();
        let mut mask = self.written_registers();
        while mask != 0 {
            let reg = mask.trailing_zeros() as usize;
            // SAFETY: `reg < reg_count` so `native_regs[reg]` is initialized and
            // points to `saved_regs`, `activation.roots`/`objects`, or a primitive.
            let val = unsafe { native_regs[reg].assume_init_ref().clone_value() };
            writes.push((reg, val));
            mask &= mask - 1;
        }
        for (reg, val) in writes {
            context.vm.set_register(reg, val);
        }
        context.vm.frame_mut().loop_iteration_count = loop_iterations;

        if resume == DEOPT_RESUME_CODE {
            let deopt = activation
                .loop_deopt
                .take()
                .expect("loop deopt metadata set before DEOPT_RESUME_CODE");
            let exit_frames = std::mem::take(&mut activation.exit_frames);
            super::with_roots(objects, || {
                context.vm.frame_mut().pc = deopt.pc;
                for value in deopt.operands {
                    context.vm.stack.push(value);
                }
                for frame in exit_frames.into_iter().rev() {
                    frame.restore(context, false, false, None);
                }
            });
            if preempted && let Err(error) = context.check_jit_preemption() {
                let pc = context.vm.frame().pc;
                let _ = context.jit_handle_preemption(error, pc);
                return Some(LoopEnterOutcome::PreemptHandled);
            }
            return Some(LoopEnterOutcome::Deopt);
        }

        if preempted {
            let base = self.preempt_resume_point();
            let offset = (resume - base) as usize;
            let target = if offset < self.resumable_ops.len() {
                Target::Inside(self.resumable_ops[offset])
            } else {
                Target::Outside(offset - self.resumable_ops.len())
            };
            return Some(LoopEnterOutcome::Preempt(target));
        }

        Some(LoopEnterOutcome::Resume(resume))
    }

    fn record_fast_run(&self, fast: *const u8, exited_or_deopted: bool, preempted: bool) {
        self.miss_streak.set(0);
        if !exited_or_deopted && !preempted {
            self.balance.set(0);
            self.retry.set(RETRY_ITERATIONS);
            self.countdown.set(1);
            self.fast_entry.set(fast);
        } else if exited_or_deopted {
            self.fast_entry.set(ptr::null());
        } else {
            self.countdown.set(1);
            self.fast_entry.set(fast);
        }
    }

    fn update_balance(&self, exit: &Completed) {
        const DEOPT_FAILURE_COST: i32 = 32;
        let iterations = i32::try_from(exit.iterations).unwrap_or(i32::MAX);
        let cost = ENTRY_COST
            + match exit.failed {
                Some(Failure::Other) if self.use_deopt => DEOPT_FAILURE_COST,
                Some(_) => FAILURE_COST,
                None => 0,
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
            return None;
        }
        let mut compile_with_tier = |tier: &mut Tier, context: &mut Context| {
            self.attempts.set(self.attempts.get() + 1);
            let clock = CompileClock::start();
            let layout = Layout::new_optimized(self, env);
            if layout.is_none()
                && self.kernels.borrow().is_empty()
                && self.borrowed_site.get().is_null()
            {
                self.attempts.set(self.attempts.get().saturating_add(1));
            }
            let kernel =
                layout.and_then(|layout| emit::compile(tier, self, layout, Some(env.function)));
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

    /// Decide whether a guard-miss should attempt compiling another kernel.
    /// When existing kernels are already present, gate additional compilation
    /// attempts behind an exponential cooldown so occasional uninitialized
    /// iterations do not repeatedly re-run layout analysis or disable working
    /// kernels.
    fn should_attempt_compile(&self, had_kernels: bool) -> bool {
        if self.kernels.borrow().is_full() || self.attempts.get() >= MAX_ATTEMPTS {
            return false;
        }
        if !had_kernels {
            return true;
        }
        let cooldown = self.compile_cooldown.get();
        if cooldown > 0 {
            self.compile_cooldown.set(cooldown - 1);
            return false;
        }
        true
    }

    /// Record a prologue guard miss when no kernel ran. Keep existing working
    /// kernels active across isolated misses and only engage exponential
    /// execution backoff after `MAX_GUARD_MISS_STREAK` consecutive misses.
    fn record_guard_miss(&self, had_kernels: bool) {
        if !had_kernels {
            self.delay();
            return;
        }
        let streak = self.miss_streak.get().saturating_add(1);
        self.miss_streak.set(streak);
        if streak >= MAX_GUARD_MISS_STREAK {
            self.delay();
        } else {
            self.countdown.set(1);
        }
    }

    /// Record a failed compilation attempt after a guard miss.
    fn note_compile_miss(&self, had_kernels: bool) {
        if had_kernels {
            let retry = self.compile_retry.get();
            self.compile_cooldown.set(retry);
            self.compile_retry.set(retry.saturating_mul(4).min(2048));
        }
        self.record_guard_miss(had_kernels);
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
    Deopt,
    PreemptHandled,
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
    let len = match properties.indexed_properties().as_ref() {
        crate::object::IndexedPropertiesRef::DenseI32(values) => values.len(),
        crate::object::IndexedPropertiesRef::DenseF64(values) => values.len(),
        _ => return 0,
    };
    if start > len {
        return 0;
    }
    let mut new_length = None;
    if end > len {
        if !array.extensible()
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
    if !properties.fill_dense_indexed_range(start, end, &JsValue::new(value)) {
        return 0;
    }
    if let Some(slot) = new_length {
        properties.write_slot(slot, JsValue::new(end as i32));
    }
    1
}

/// Fill a contiguous interval in one operation, growing dense storage if needed,
/// writing the refreshed `(data, len)` view to `out_view`, and returning the
/// bitmask of aliased array views in `owners[..array_count]` (or `0` on failure).
extern "C" fn fill_fast_dense_view(
    owners: *const *const JsValue,
    array_idx: usize,
    array_count: usize,
    start: i64,
    end: i64,
    value: i32,
    out_view: *mut View,
) -> u64 {
    if start < 0
        || end <= start
        || end > i64::from(i32::MAX)
        || array_idx >= array_count
        || array_count > MAX_ARRAYS
    {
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
    let (start, end) = (start as usize, end as usize);
    let new_length = match check_dense_grow(&array, start, end) {
        DenseGrow::Denied => return 0,
        DenseGrow::SameLength => None,
        DenseGrow::GrowSlot(slot) => Some(slot),
    };
    let properties = array.properties_mut();
    if !properties.fill_dense_indexed_range(start, end, &JsValue::new(value)) {
        return 0;
    }
    if let Some(slot) = new_length {
        properties.write_slot(slot, JsValue::new(end as i32));
    }
    let view = match properties.indexed_properties_mut().as_mut() {
        crate::object::IndexedPropertiesMut::DenseI32(values) => View {
            data: values.as_mut_ptr().cast(),
            len: values.len() as u64,
        },
        crate::object::IndexedPropertiesMut::DenseF64(mut values) => View {
            data: values.as_mut_ptr().cast(),
            len: values.len() as u64,
        },
        _ => return 0,
    };
    // SAFETY: caller provides a writable `View` stack slot.
    unsafe { out_view.write(view) };
    aliased_mask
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
    let len = match properties.indexed_properties().as_ref() {
        crate::object::IndexedPropertiesRef::DenseI32(values) => values.len(),
        crate::object::IndexedPropertiesRef::DenseF64(values) => values.len(),
        _ => return DenseGrow::Denied,
    };
    if start > len {
        return DenseGrow::Denied;
    }
    if end <= len {
        return DenseGrow::SameLength;
    }
    if !array.extensible()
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
        let cur_len = match array.properties().indexed_properties().as_ref() {
            crate::object::IndexedPropertiesRef::DenseI32(values) => values.len(),
            crate::object::IndexedPropertiesRef::DenseF64(values) => values.len(),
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
        match properties.indexed_properties_mut().as_mut() {
            crate::object::IndexedPropertiesMut::DenseI32(values) => {
                if dst_end > values.len() {
                    values.resize(dst_end, 0);
                }
                if dst_start != src_start {
                    values.copy_within(src_start..src_end, dst_start);
                }
            }
            crate::object::IndexedPropertiesMut::DenseF64(mut values) => {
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
            properties.write_slot(slot, JsValue::new(dst_end as i32));
        }
        return 1;
    }

    let Ok(src_arr) = src_obj.try_borrow() else {
        return 0;
    };
    let Ok(mut dst_arr) = dst_obj.try_borrow_mut() else {
        return 0;
    };
    let src_len = match src_arr.properties().indexed_properties().as_ref() {
        crate::object::IndexedPropertiesRef::DenseI32(values) => values.len(),
        crate::object::IndexedPropertiesRef::DenseF64(values) => values.len(),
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
        src_arr.properties().indexed_properties().as_ref(),
        dst_props.indexed_properties_mut().as_mut(),
    ) {
        (
            crate::object::IndexedPropertiesRef::DenseI32(src),
            crate::object::IndexedPropertiesMut::DenseI32(dst),
        ) => {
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
        (
            crate::object::IndexedPropertiesRef::DenseF64(src),
            crate::object::IndexedPropertiesMut::DenseF64(mut dst),
        ) => {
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
        (
            crate::object::IndexedPropertiesRef::DenseI32(src),
            crate::object::IndexedPropertiesMut::DenseF64(mut dst),
        ) => {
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
        dst_props.write_slot(slot, JsValue::new(dst_end as i32));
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
    if !array.extensible() {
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
    let view = match (properties.indexed_properties_mut().as_mut(), is_double) {
        (crate::object::IndexedPropertiesMut::DenseI32(values), 0)
            if values.len() == index as usize && values.len() < i32::MAX as usize =>
        {
            values.push(value_bits as i32);
            View {
                data: values.as_mut_ptr().cast(),
                len: values.len() as u64,
            }
        }
        (crate::object::IndexedPropertiesMut::DenseF64(mut values), 1)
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
        properties.write_slot(length_slot_index, JsValue::new(index + 1));
    }
    // SAFETY: caller provides a writable `View` stack slot.
    unsafe { out_view.write(view) };
    aliased_mask
}

extern "C" fn read_fast_array_length(
    activation: *const super::Activation,
    owner: *const JsValue,
    out_bits: *mut u64,
) -> u8 {
    // SAFETY: caller passes a live `JsValue` pointer and writable `u64` slot.
    let Some(object) = (unsafe { owner.as_ref() }).and_then(JsValue::as_object_borrowed) else {
        return 0;
    };
    let bits = if object.is_array() {
        let Ok(borrowed) = object.try_borrow() else {
            return 0;
        };
        borrowed.properties().storage[0].jit_bits()
    } else {
        // SAFETY: the activation and its context are live for the prologue.
        let context = unsafe { &*(*activation).context };
        let Some(length) = read_typed_array_length(&object, Some(context)) else {
            return 0;
        };
        length.jit_bits()
    };
    unsafe { out_bits.write(bits) };
    1
}

#[allow(
    clippy::too_many_arguments,
    reason = "cold binding-read helper for fast loop prologue"
)]
extern "C" fn read_fast_binding(
    activation_ptr: *mut super::Activation,
    realm: *const Realm,
    code: *const CodeBlock,
    callee_owner: *const JsValue,
    binding: u32,
    out_bits: *mut u64,
    out_owner: *mut *const JsValue,
) -> u8 {
    // SAFETY: activation, realm, code, and callee_owner remain live for this call.
    let (activation, realm, code) = unsafe { (&*activation_ptr, &*realm, &*code) };
    let Some((value, slot)) =
        with_optimized_binding(code, realm, callee_owner, binding, |env, index| {
            let value = env.get(index)?;
            // Numeric inputs need no GC root. Keep the address in the second
            // word for writeback and alias checks against other captures.
            let slot = if value.is_number() {
                env.jit_mutable_slot(index).unwrap_or(ptr::null())
            } else {
                ptr::null()
            };
            Some((value, slot))
        })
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
        slot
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
    realm: *const Realm,
    callee_owner: *const JsValue,
    code: *const CodeBlock,
    binding: u32,
    ic: u32,
    is_callee: u8,
    out_bits: *mut u64,
    out_owner: *mut *const JsValue,
) -> u8 {
    // SAFETY: activation, realm, code, and callee_owner remain live for this call.
    let (activation, realm, code) = unsafe { (&*activation_ptr, &*realm, &*code) };
    let Some(value) = read_global_in_code(realm, callee_owner, code, binding, ic, is_callee != 0)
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
            site.clear_kernels_and_fast();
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
    let undef = NativeValue::from_bits(JsValue::undefined().jit_bits());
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
        site.clear_kernels_and_fast();
    } else if failure == Failure::Other
        && matches!(op.step, Step::Call(_))
        && !op.cold_call_recompiled.replace(true)
    {
        // A previously unseeded call IC is about to execute in the interpreter
        // and seed its target; clear the kernel once so the next entry can inline it.
        site.clear_kernels_and_fast();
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
    parent: *const CalleeDeoptFrame,
    outer_op_index: u32,
    callee_pc: u32,
    callee_code_id: u64,
    failure_code: u8,
    callee_input_count: u8,
    callee_reg_count: u8,
    outer_depth: u8,
    callee_operand_count: u8,
    outer_iters: u64,
    callee_iters: u64,
    unaccounted_iters: u64,
    callee_live_mask: u64,
    outer_registers: *mut NativeValue,
    outer_operands: *const NativeValue,
    callee_inputs: *const NativeValue,
    callee_regs: *const NativeValue,
    callee_operands: *const NativeValue,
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
    // and the caller initialized all pointers and slices referenced by `frame` and
    // any linked `parent` frames.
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
    let mut cur_ptr = frame_ptr;
    while !cur_ptr.is_null() {
        let cur = unsafe { &*cur_ptr };
        let callee_inputs = unsafe {
            std::slice::from_raw_parts(cur.callee_inputs, usize::from(cur.callee_input_count))
        }
        .iter()
        .map(|value| unsafe { value.clone_value() })
        .collect();
        let callee_regs_slice = unsafe {
            std::slice::from_raw_parts(cur.callee_regs, usize::from(cur.callee_reg_count))
        };
        let callee_registers = callee_regs_slice
            .iter()
            .enumerate()
            .map(|(index, value)| {
                if cur.callee_live_mask & bit(index) == 0 {
                    JsValue::undefined()
                } else {
                    unsafe { value.clone_value() }
                }
            })
            .collect();
        let callee_operands = if cur.callee_operand_count == 0 {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    cur.callee_operands,
                    usize::from(cur.callee_operand_count),
                )
            }
            .iter()
            .map(|value| unsafe { value.clone_value() })
            .collect()
        };
        let callee_accumulator = unsafe { cur.callee_acc.clone_value() };
        activation.exit_frames.push(OptSnapshot {
            inputs: callee_inputs,
            registers: callee_registers,
            operands: callee_operands,
            bindings: ArrayVec::new(),
            accumulator: callee_accumulator,
            loop_iterations: cur.callee_iters,
            pc: cur.callee_pc,
        });
        cur_ptr = cur.parent;
    }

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
                drop(wide);
                site.clear_kernels_and_fast();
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
        || boa_gc::jit::has_active_borrows()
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

    let realm_id = function.realm.jit_identity();
    // Link a matching baseline `Site` from `tier.loops.fast_cache` on first entry
    // so optimizing-tier loops reuse baseline-compiled `FastEntry` kernels without
    // compiling the same loop a second time.
    if site.borrowed_site.get().is_null()
        && site.kernels.borrow().is_empty()
        && site.attempts.get() == 0
        && !tier_ptr.is_null()
    {
        // SAFETY: `tier_ptr` is alive for the duration of this optimizing activation.
        let cached_opt = unsafe {
            (*tier_ptr)
                .loops
                .fast_cache
                .get(&(function.code().debug_id, site.header, site.use_deopt))
                .copied()
        };
        if let Some(cached_ptr) = cached_opt {
            // SAFETY: baseline `Site`s live in `tier.loops.sites` for the full lifetime of `Tier`.
            let cached = unsafe { &*cached_ptr };
            if cached.use_deopt == site.use_deopt
                && cached.operations.len() == site.operations.len()
                && cached.exits == site.exits
                && cached.resumable_ops == site.resumable_ops
                && cached
                    .kernels
                    .borrow()
                    .iter()
                    .any(|k| k.realm_id == realm_id && k.fast_entry.is_some())
            {
                site.borrowed_site.set(cached_ptr);
                site.borrowed_gen.set(cached.generation.get());
                cached
                    .mirror_fast_entries
                    .borrow_mut()
                    .push(Rc::downgrade(&site.fast_entry));
            }
        }
    }

    // Copy active fast-entry pointers and release `kernels` borrows before invoking
    // any kernel, since a cold overflow exit may clear `kernels`.
    let mut fast_entries: ArrayVec<*const u8, { MAX_KERNELS * 2 }> = ArrayVec::new();
    let borrowed_ptr = site.borrowed_site.get();
    if !borrowed_ptr.is_null() {
        // SAFETY: baseline `Site`s live in `tier.loops.sites` for the full lifetime of `Tier`.
        let borrowed = unsafe { &*borrowed_ptr };
        if borrowed.generation.get() == site.borrowed_gen.get() {
            for fast in borrowed
                .kernels
                .borrow()
                .iter()
                .filter(|kernel| kernel.realm_id == realm_id)
                .filter_map(|kernel| kernel.fast_entry)
            {
                let _ = fast_entries.try_push(fast);
            }
        } else {
            // Baseline site was widened/cleared; unlink and sync widening state.
            site.borrowed_site.set(ptr::null());
            for (dst, src) in site.operations.iter().zip(borrowed.operations.iter()) {
                if src.wide.get() {
                    dst.wide.set(true);
                }
            }
            let mut dst_wide = site.callee_wide.borrow_mut();
            for (&k, &v) in borrowed.callee_wide.borrow().iter() {
                if v {
                    dst_wide.insert(k, true);
                }
            }
        }
    }
    for fast in site
        .kernels
        .borrow()
        .iter()
        .filter_map(|kernel| kernel.fast_entry)
    {
        let _ = fast_entries.try_push(fast);
    }
    let had_kernels = !fast_entries.is_empty() || !site.kernels.borrow().is_empty();
    for fast in fast_entries {
        // SAFETY: `activation_ptr` is valid and exclusively owned by this call.
        let before_exits = unsafe { (*activation_ptr).loop_exits.get() };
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
            let exited_or_deopted = resume == DEOPT_RESUME_CODE
                || unsafe { (*activation_ptr).loop_exits.get() } != before_exits;
            let preempted = unsafe { (*activation_ptr).preempted };
            site.record_fast_run(fast, exited_or_deopted, preempted);
            return resume;
        }
    }

    let mut attempted_compile = false;
    let result = {
        // SAFETY: emitter sized `registers` to `function.code().register_count`.
        let registers_slice = unsafe {
            std::slice::from_raw_parts_mut(registers, function.code().register_count as usize)
        };
        let fast_fn = FastFunction::from_opt(function);
        let mut env = OptimizedLoopEnv {
            backend_id: context.active_jit_backend_id,
            // SAFETY: shared reference ends before any mutable write to `activation_ptr`.
            activation: unsafe { &*activation_ptr },
            function: &fast_fn,
            registers: registers_slice,
            receiver: NativeValue::from_bits(receiver_bits),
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
        matched.or_else(|| {
            if !site.should_attempt_compile(had_kernels) {
                return None;
            }
            attempted_compile = true;
            site.compile_optimized(context, tier_ptr, &mut env, loop_iterations)
        })
    };

    let exit = match result {
        Some(CompiledOptimized::Fast(fast)) => {
            // SAFETY: `activation_ptr` is valid and exclusively owned by this call.
            let before_exits = unsafe { (*activation_ptr).loop_exits.get() };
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
                let exited_or_deopted = resume == DEOPT_RESUME_CODE
                    || unsafe { (*activation_ptr).loop_exits.get() } != before_exits;
                let preempted = unsafe { (*activation_ptr).preempted };
                site.record_fast_run(fast, exited_or_deopted, preempted);
                return resume;
            }
            site.note_compile_miss(had_kernels);
            return 0;
        }
        Some(CompiledOptimized::Standard(exit)) => {
            site.miss_streak.set(0);
            if exit.failed.is_none() {
                site.retry.set(RETRY_ITERATIONS);
            }
            exit
        }
        None => {
            if attempted_compile {
                site.note_compile_miss(had_kernels);
            } else {
                site.record_guard_miss(had_kernels);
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
        || boa_gc::jit::has_active_borrows()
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
    let jit_scope = boa_gc::jit::enter_borrow_scope();
    let entered = with_native_backend(context, |context, backend| {
        site.enter(context, backend.optimizing.as_deref_mut()?)
    })
    .flatten();
    drop(jit_scope);
    match entered {
        Some(LoopEnterOutcome::Resume(point)) => point,
        Some(LoopEnterOutcome::Deopt) => site.baseline_deopt_resume_point(),
        Some(LoopEnterOutcome::PreemptHandled) => site.preempt_resume_point(),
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
    data: *const u8,
    len: u64,
}

impl View {
    /// The input roots the view and buffer. Kernels cannot run JS, resize,
    /// detach or collect. Revalidate the pointer on every entry. Use the
    /// buffer's raw pointer, never a shared slice, for a writable view:
    /// multiple inputs can cover overlapping ranges in the same allocation.
    fn typed_array(object: &JsObject, read_only: bool) -> Option<(TypedArrayKind, Self)> {
        object.try_borrow().ok()?;
        let array = object.downcast_ref::<TypedArray>()?;
        let kind = array.kind();
        Array::typed_element(kind)?;
        let BufferObject::Buffer(buffer) = array.viewed_array_buffer() else {
            return None;
        };
        if !read_only {
            // No host slice may be live. Nothing can re-enter between this
            // check and the end of the kernel.
            buffer.try_borrow_mut().ok()?;
        }
        let buffer = buffer.try_borrow().ok()?;
        let buffer = buffer.data();
        if !array.jit_data_slot.is_null() {
            let data = buffer
                .jit_data_ptr()?
                .as_ptr()
                .wrapping_add(array.byte_offset() as usize);
            let len = array.jit_length;
            return i32::try_from(len)
                .is_ok()
                .then_some((kind, Self { data, len }));
        }
        // Only reads can use the current length of a resizable buffer.
        if !read_only || buffer.is_external() {
            return None;
        }
        let bytes = buffer.bytes()?;
        if array.is_out_of_bounds(bytes.len()) {
            return None;
        }
        let len = array.array_length(bytes.len());
        if len > i32::MAX as u64 {
            return None;
        }
        let start = array.byte_offset() as usize;
        let width = kind.element_size() as usize;
        let data = bytes
            .get(start..)?
            .get(..(len as usize).checked_mul(width)?)?
            .as_ptr();
        // The kernel emits naturally aligned loads with trusted memory flags.
        if !data.addr().is_multiple_of(width) {
            return None;
        }
        Some((kind, Self { data, len }))
    }
}

type SumRange = unsafe extern "C" fn(*const u8, usize, i64) -> i64;

/// Select the vector width when compiling a kernel, outside the hot path.
fn sum_range_helper<T: Copy + Into<i64>, const WRAPPING: bool>() -> SumRange {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe extern "C" fn avx2<T: Copy + Into<i64>, const WRAPPING: bool>(
            start: *const u8,
            count: usize,
            initial: i64,
        ) -> i64 {
            // SAFETY: Same range contract as the portable entry point.
            unsafe { sum_integer_range::<T, WRAPPING>(start, count, initial) }
        }
        return avx2::<T, WRAPPING>;
    }
    sum_integer_range::<T, WRAPPING>
}

/// # Safety
/// The entry guards prove that the view is contiguous, aligned, and backed
/// by dense i32 or unshared typed storage matching `T`. The bounds guard covers
/// the entire span. For ordinary addition the caller bounds the seed and
/// all partial sums to the exact integer range of a Number. The caller keeps
/// the owner live and cannot reenter JS.
#[allow(
    clippy::inline_always,
    reason = "vectorize the reduction using the selected CPU features"
)]
#[inline(always)]
unsafe extern "C" fn sum_integer_range<T: Copy + Into<i64>, const WRAPPING: bool>(
    start: *const u8,
    count: usize,
    initial: i64,
) -> i64 {
    #[cfg(all(test, not(feature = "trace")))]
    tests::SUMMED_LANES.set(tests::SUMMED_LANES.get() + count);
    // SAFETY: The caller proves the nonempty prefix is inside the live view.
    let values = unsafe { std::slice::from_raw_parts(start.cast::<T>(), count) };
    if WRAPPING {
        i64::from(crate::object::wrapping_sum_i32(values, initial as i32))
    } else {
        let mut total = initial;
        for &value in values {
            total += value.into();
        }
        total
    }
}

/// Returns the element kind the prologue must compare before using the view, or -1 on a miss.
extern "C" fn read_fast_typed_view(owner: *const JsValue, out: *mut View) -> i32 {
    // SAFETY: the input owner is live until the kernel returns.
    let Some((kind, view)) = (unsafe { owner.as_ref() })
        .and_then(JsValue::as_object_borrowed)
        .and_then(|object| View::typed_array(&object, true))
    else {
        return -1;
    };
    // SAFETY: the prologue supplies a stack slot for one view.
    unsafe { out.write(view) };
    kind as i32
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
    outer_code: Option<Gc<CodeBlock>>,
    realm: Option<Box<Realm>>,
}

struct Kernel {
    entry: Option<Entry>,
    fast_entry: Option<*const u8>,
    realm_id: usize,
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
    /// Standard kernels share view validation for VM and optimized callers.
    fn run_with_views<'a>(
        &self,
        entry: Entry,
        activation: &mut Activation,
        owner: impl Fn(u8) -> Option<JsObjectBorrow<'a>>,
    ) -> Option<u32> {
        let mut objects = ArrayVec::<_, MAX_ARRAYS>::new();
        for array in &self.arrays {
            objects.push(owner(array.input)?);
        }
        let mut borrows = ArrayVec::<_, MAX_ARRAYS>::new();
        for (index, array) in self.arrays.iter().enumerate() {
            // Check each typed view's own access mode, even for duplicate
            // inputs: an earlier read-only input cannot authorize a write.
            if let ArrayStorage::Typed(expected) = array.storage {
                let (kind, view) = View::typed_array(&objects[index], array.read_only)?;
                if kind != expected {
                    return None;
                }
                activation.views[index].write(view);
                continue;
            }
            // Two inputs can hold the same array. They share its borrow,
            // and generated code keeps their accesses in program order.
            if let Some(same) = objects[..index]
                .iter()
                .position(|object| JsObject::equals(object, &objects[index]))
            {
                if self.arrays[same].storage != array.storage {
                    return None;
                }
                activation.views[index] = activation.views[same];
                continue;
            }
            if !objects[index].is_array() || array.is_boxed() {
                return None;
            }
            let mut object = objects[index].try_borrow_mut().ok()?;
            let view = match (
                object.properties_mut().indexed_properties_mut().as_mut(),
                array.storage,
            ) {
                (crate::object::IndexedPropertiesMut::DenseI32(values), ArrayStorage::DenseI32) => {
                    View {
                        data: values.as_mut_ptr().cast(),
                        len: values.len() as u64,
                    }
                }
                (
                    crate::object::IndexedPropertiesMut::DenseF64(mut values),
                    ArrayStorage::DenseF64,
                ) => View {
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
        Some(entry(ptr::from_mut(activation)))
    }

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

        let exit = self.run_with_views(entry, &mut activation, |input| {
            inputs[usize::from(input)].as_object_borrowed()
        })?;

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
                Kind::Null => JsValue::null(),
                Kind::Object(input) | Kind::String(input) => inputs[usize::from(input)].clone(),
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
                let value = input.source.read_optimized_native(context, env, prefix)?;
                slot.write(input.kind.encode_native(value)?);
                inputs[index].write(value);
            }
        }
        // SAFETY: `inputs[..self.inputs.len()]` are initialized.
        let inputs = unsafe {
            std::slice::from_raw_parts(inputs.as_ptr().cast::<NativeValue>(), self.inputs.len())
        };

        let exit = self.run_with_views(entry, &mut activation, |input| {
            // SAFETY: inputs stay live for the entire optimizing activation.
            unsafe { inputs[usize::from(input)].as_js_value_ref() }.as_object_borrowed()
        })?;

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
            let raw = if matches!(
                kind,
                Kind::Undefined | Kind::Null | Kind::Object(_) | Kind::String(_)
            ) {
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
