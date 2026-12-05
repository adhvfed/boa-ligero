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
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, JumpTableData, MemFlags, SigRef, Value, condcodes::IntCC, types,
};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;
use rustc_hash::FxHashMap;

use crate::{
    Context, JsObject, JsValue,
    jit::{compile_clock::CompileClock, with_native_backend},
    object::IndexedProperties,
    vm::{
        CodeBlock,
        opcode::{
            GetName, GetNameGlobal, Instruction, RegisterOperand, This, try_read_by_name_or_chain,
        },
    },
};

use super::{
    super::{
        Operation,
        primitive::{Binary, Primitive},
    },
    HOT_LOOP_ITERATIONS, Tier,
};

mod analysis;
mod emit;
#[cfg(all(test, not(feature = "trace")))]
mod tests;

use analysis::Layout;

const MAX_REGISTERS: usize = 64;
const MAX_OPERATIONS: usize = 256;
const MAX_EXITS: usize = 8;
const MAX_INPUTS: usize = 32;
const MAX_ARRAYS: usize = 8;
const MAX_SITES: usize = 128;
/// Each distinct set of input types needs its own kernel.
const MAX_KERNELS: usize = 4;
/// Rejected layouts and replaced kernels also count as attempts.
const MAX_ATTEMPTS: u8 = 8;
/// Cranelift instructions generated for all kernels.
const MAX_WORK: usize = 50_000;

/// Iterations that repay one kernel entry.
const ENTRY_COST: i32 = 2;
/// Iterations that repay leaving a kernel at a failed check.
const FAILURE_COST: i32 = 6;
const MAX_BALANCE: i32 = 64;
const RETRY_ITERATIONS: u32 = 512;

type Entry = extern "C" fn(*mut Activation) -> u32;

pub(in crate::jit::baseline) struct Loops {
    sites: Vec<Box<[Site]>>,
    pub(super) threshold: u32,
    work: usize,
}

impl Loops {
    pub(super) fn new(threshold: u32) -> Self {
        Self {
            sites: Vec::new(),
            // Forced optimization also enters loops after a few iterations.
            threshold: if threshold < 8 {
                threshold
            } else {
                HOT_LOOP_ITERATIONS as u32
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
            .filter_map(|(header, last)| Site::new(operations, &live, header, last, self.threshold))
            .collect();
        sites.sort_unstable_by_key(|site| site.header);
        sites.truncate(capacity);
        sites.into_boxed_slice()
    }

    /// Whether a kernel can run every loop of a function. A kernel keeps
    /// numbers unboxed across a whole loop. The call-based optimizing tier
    /// reads each array element through a helper, so it runs such a loop
    /// ten times slower.
    pub(in crate::jit::baseline) fn covers_every_loop(
        code: &CodeBlock,
        operations: &[Operation],
    ) -> bool {
        if code.register_count as usize > MAX_REGISTERS {
            return false;
        }
        let mut ranges = FxHashMap::<u32, usize>::default();
        for (index, operation) in operations.iter().enumerate() {
            for &target in operation.targets.iter().filter(|pc| **pc <= operation.pc) {
                ranges.insert(target, index);
            }
        }
        if ranges.is_empty() {
            return false;
        }
        let live = Liveness::new(code, operations);
        let mut all_covered = true;
        let mut any_numeric_or_indexed = false;
        for (header, last) in ranges {
            if let Some(site) = Site::new(operations, &live, header, last, 0) {
                if site.has_indexed_op() {
                    return true;
                }
                any_numeric_or_indexed |= site.has_numeric_or_indexed_op();
            } else {
                all_covered = false;
            }
        }
        all_covered && any_numeric_or_indexed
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
    if let Some(step) = Step::decode(instruction) {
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
    let next = (!matches!(op.instruction, Instruction::Jump { .. })).then_some(op.next);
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
    Iteration,
    Jump,
}

impl Step {
    fn decode(instruction: &Instruction) -> Option<Self> {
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
                Source::Global(binding_index.into(), ic_index.into()),
            )),
            I::GetPropertyByName {
                dst,
                value,
                ic_index,
            } => Some(Self::Named(reg(dst)?, reg(value)?, ic_index.into(), false)),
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
            Self::Constant(dst, ..) | Self::Hoisted(dst, _) => (0, bit(dst)),
            Self::Move(dst, src)
            | Self::Update(dst, src, _)
            | Self::Int32(dst, src)
            | Self::Named(dst, src, ..) => (bit(src), bit(dst)),
            Self::Binary(dst, lhs, rhs, _)
            | Self::Remainder(dst, lhs, rhs)
            | Self::Load(dst, lhs, rhs, _) => (bit(lhs) | bit(rhs), bit(dst)),
            Self::Negate(value) | Self::Not(value) => (bit(value), bit(value)),
            Self::Compare(lhs, rhs, _) => (bit(lhs) | bit(rhs), 0),
            Self::Test(src, _) => (bit(src), 0),
            Self::Store(object, key, value) => (bit(object) | bit(key) | bit(value), 0),
            Self::Iteration | Self::Jump => (0, 0),
        }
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
}

/// A value that stays the same for as long as a kernel runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Register(u8),
    This,
    Binding(u32),
    Global(u32, u32),
    /// A named data property, or the `length`, of an earlier input.
    Named(u8, u32, bool),
}

impl Source {
    /// Read the value without any effect that JavaScript can observe.
    fn read(self, context: &Context, inputs: &[JsValue]) -> Option<JsValue> {
        match self {
            Self::Register(register) => Some(context.vm.get_register(register.into()).clone()),
            Self::This => This::try_read(context),
            Self::Binding(index) => GetName::try_read(index.into(), context),
            Self::Global(index, ic) => GetNameGlobal::try_read(index.into(), ic.into(), context),
            Self::Named(object, ic, length) => {
                let object = &inputs[usize::from(object)];
                if length {
                    try_read_by_name_or_chain::<true>(object, context, ic.into())
                } else {
                    try_read_by_name_or_chain::<false>(object, context, ic.into())
                }
            }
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
    /// The index of the next bytecode, or a resume point outside the loop.
    next: Target,
    branch: Option<Target>,
    step: Step,
    live: u64,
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
    pub(in crate::jit::baseline) header: u32,
    operations: Box<[LoopOperation]>,
    /// Bytecodes outside the loop that its branches reach.
    exits: ArrayVec<(u32, u64), MAX_EXITS>,
    kernels: RefCell<ArrayVec<Kernel, MAX_KERNELS>>,
    attempts: Cell<u8>,
    balance: Cell<i32>,
    retry: Cell<u32>,
}

impl Site {
    fn new(
        operations: &[Operation],
        live: &Liveness,
        header: u32,
        last: usize,
        threshold: u32,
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
        let mut loop_operations = Vec::with_capacity(count);
        for (op, _) in range.iter().zip(&member).filter(|(_, member)| **member) {
            let step = Step::decode(&op.instruction)?;
            iterates |= matches!(step, Step::Iteration);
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
                next,
                branch: if matches!(step, Step::Jump) {
                    None
                } else {
                    branch
                },
                step,
                live: live.at(op.pc),
                wide: Cell::new(false),
                overflowed: Cell::new(false),
            });
        }
        iterates.then(|| Self {
            countdown: Cell::new(threshold),
            header,
            operations: loop_operations.into_boxed_slice(),
            exits,
            kernels: RefCell::default(),
            attempts: Cell::new(0),
            balance: Cell::new(0),
            retry: Cell::new(RETRY_ITERATIONS),
        })
    }

    fn has_indexed_op(&self) -> bool {
        self.operations
            .iter()
            .any(|op| matches!(op.step, Step::Load(..) | Step::Store(..)))
    }

    fn has_numeric_or_indexed_op(&self) -> bool {
        self.operations.iter().any(|op| {
            matches!(
                op.step,
                Step::Binary(..)
                    | Step::Update(..)
                    | Step::Remainder(..)
                    | Step::Load(..)
                    | Step::Store(..)
            )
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
        let resume_points: Vec<_> = std::iter::once(interpret)
            .chain(
                self.operations
                    .iter()
                    .map(|op| op.pc)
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

    /// The operand of the jump table for a resume point. Zero means that no
    /// kernel ran.
    fn resume_point(&self, target: Target) -> u32 {
        let index = match target {
            Target::Inside(index) => index,
            Target::Outside(index) => self.operations.len() + index,
        };
        index as u32 + 1
    }

    fn preempt_resume_point(&self) -> u32 {
        (self.operations.len() + self.exits.len() + 1) as u32
    }

    fn target_pc(&self, target: Target) -> u32 {
        match target {
            Target::Inside(index) => self.operations[index].pc,
            Target::Outside(index) => self.exits[index].0,
        }
    }

    fn enter(&self, context: &mut Context, tier: &mut Tier) -> Option<LoopEnterOutcome> {
        let mut kernels = self.kernels.borrow_mut();
        let exit = kernels.iter().find_map(|kernel| kernel.run(context));
        let exit = if let Some(exit) = exit {
            exit
        } else {
            if kernels.is_full() || self.attempts.get() >= MAX_ATTEMPTS {
                self.delay();
                return None;
            }
            self.attempts.set(self.attempts.get() + 1);
            let clock = CompileClock::start();
            let kernel =
                Layout::new(self, context).and_then(|layout| emit::compile(tier, self, layout));
            Tier::record_compile_time(&mut tier.stats, clock);
            let Some(exit) = kernel.and_then(|kernel| {
                tier.stats.loop_compiled += 1;
                let exit = kernel.run(context);
                kernels.push(kernel);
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
            drop(kernels);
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
                kernels.clear();
            }
        }
        drop(kernels);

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
        // A resume at the header without an iteration made no progress.
        // Entering again would fail the same check.
        if balance <= -MAX_BALANCE || (exit.iterations == 0 && exit.target == Target::Inside(0)) {
            self.balance.set(0);
            self.delay();
        } else {
            self.countdown.set(1);
        }
        Some(LoopEnterOutcome::Resume(self.resume_point(exit.target)))
    }

    /// Run the boxed loop for a while. Each delay is longer than the last.
    fn delay(&self) {
        let retry = self.retry.get();
        self.countdown.set(retry);
        self.retry.set(retry.saturating_mul(2));
    }
}

enum LoopEnterOutcome {
    Resume(u32),
    Preempt(Target),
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

struct Kernel {
    entry: Entry,
    inputs: Box<[Input]>,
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
            (self.entry)(&raw mut activation)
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
}
