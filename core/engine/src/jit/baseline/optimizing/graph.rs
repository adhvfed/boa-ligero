//! Bytecode subset, control flow and guarded call targets for optimized code.

use std::{cell::Cell, ptr, rc::Rc};

use arrayvec::ArrayVec;
use boa_ast::scope::BindingLocatorScope;
use boa_gc::{Finalize, Gc, GcRefCell, Trace, with_roots};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    JsString, JsSymbol, JsValue,
    builtins::{
        Array, OrdinaryObject,
        function::{BoundFunction, OrdinaryFunction, ThisMode},
    },
    environments::{DeclarativeEnvironment, Environment},
    native_function::{NativeFunctionObject, NativeFunctionPointer},
    object::{
        ErasedObject, IndexedProperties, PROTOTYPE,
        internal_methods::prototype::{has_fixed_builtin, ordinary_chain_contains},
        shape::{Shape, SharedShape, shared_shape::TransitionKey, slot::SlotAttributes},
    },
    property::{PropertyDescriptor, PropertyKey},
    string::StaticJsStrings,
    value::IntegerOrInfinity,
    vm::{CodeBlock, Constant, Instruction, opcode::RegisterOperand},
};

use super::super::primitive::Primitive;
use super::{
    Activation, Feedback, Function, Key, MAX_ARGUMENTS, MAX_FRAMES, MAX_ROOTS, NativeTarget, Tier,
    Value,
};

mod emit;
pub(super) use emit::{Dependencies, compile};

pub(super) const MAX_BINDINGS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BindingRef {
    Global { ic_index: u32 },
    Declarative { binding_index: u32 },
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct InstanceOfSlot {
    vtable: usize,
    shape: usize,
    proto_index: u32,
}

#[derive(Default, Trace, Finalize)]
struct InstanceOfCache {
    #[unsafe_ignore_trace]
    slot: Cell<InstanceOfSlot>,
    owner: GcRefCell<Option<SharedShape>>,
}

impl InstanceOfCache {
    fn slot_ptr(&self) -> *const InstanceOfSlot {
        self.slot.as_ptr()
    }
}

/// The results of `typeof`, in the order of the tier's table of names.
pub(super) const TYPE_NAMES: [&str; 8] = [
    "undefined",
    "object",
    "boolean",
    "number",
    "string",
    "symbol",
    "function",
    "bigint",
];
const MAX_BYTECODES: usize = 512;
const MAX_REGISTERS: usize = 64;
const MAX_OPERANDS: usize = 24;
pub(super) const MAX_FRAME_STACK: usize = MAX_ARGUMENTS + 2 + MAX_REGISTERS + MAX_OPERANDS;
const MAX_INLINE_BYTECODES: usize = 24;
const MAX_INLINE_DEPTH: usize = 2;
const MAX_EXPANDED_BYTECODES: usize = 192;

#[derive(Clone, Copy)]
enum Step {
    This(RegisterOperand),
    Argument(RegisterOperand, usize),
    Accumulator(RegisterOperand),
    FromAccumulator(RegisterOperand),
    Push(RegisterOperand),
    Pop(Option<RegisterOperand>),
    Load(RegisterOperand, RegisterOperand, usize),
    Length(RegisterOperand, RegisterOperand, usize),
    Store(RegisterOperand, RegisterOperand, usize),
    EmptyObject(RegisterOperand),
    DefineOwnProperty(RegisterOperand, RegisterOperand, usize),
    NewArray(RegisterOperand),
    PushArray(RegisterOperand, RegisterOperand),
    LoadIndexed(RegisterOperand, RegisterOperand, RegisterOperand),
    StoreIndexed(RegisterOperand, RegisterOperand, RegisterOperand),
    Global(RegisterOperand, usize, Option<usize>),
    StoreGlobal(RegisterOperand, usize, Option<usize>),
    CaptureGlobalLocator(Option<RegisterOperand>, usize, Option<usize>),
    StoreCapturedGlobal(RegisterOperand, BindingRef),
    PopBinding,
    /// A binding of an environment that the closure captured.
    Captured(RegisterOperand, usize),
    /// A string of the constant pool.
    Literal(RegisterOperand, usize),
    TypeOf(RegisterOperand),
    InstanceOf(RegisterOperand, RegisterOperand, RegisterOperand),
    Remainder(RegisterOperand, RegisterOperand, RegisterOperand),
    Equal(
        RegisterOperand,
        RegisterOperand,
        RegisterOperand,
        Equality,
        bool,
    ),
    Not(RegisterOperand),
    Negate(RegisterOperand),
    Int32(RegisterOperand, RegisterOperand),
    Primitive(Primitive),
    Jump,
    LoopIteration,
    Call(usize),
    Construct(usize),
    CheckReturn,
    Return,
    Interpret,
}

#[derive(Clone, Copy)]
#[repr(u8)]
enum Equality {
    Strict,
    Loose,
    Value,
}

impl Step {
    const fn falls_through(self) -> bool {
        !matches!(self, Self::Jump | Self::Return | Self::Interpret)
    }

    fn decode(instruction: &Instruction, code: &CodeBlock) -> Option<Self> {
        use Instruction as I;
        Some(match *instruction {
            I::This { dst } => Self::This(dst),
            I::GetArgument { dst, index } => Self::Argument(dst, index.into()),
            I::SetAccumulator { src } => Self::Accumulator(src),
            I::SetRegisterFromAccumulator { dst } => Self::FromAccumulator(dst),
            I::PushFromRegister { src } => Self::Push(src),
            I::PopIntoRegister { dst } => Self::Pop(Some(dst)),
            I::Pop => Self::Pop(None),
            I::GetLengthProperty {
                dst,
                value,
                ic_index,
            } => Self::Length(dst, value, ic_index.into()),
            I::GetPropertyByName {
                dst,
                value,
                ic_index,
            }
            | I::GetPropertyByNameWithThis {
                dst,
                value,
                ic_index,
                ..
            } => Self::Load(dst, value, ic_index.into()),
            I::SetPropertyByName {
                object,
                value,
                ic_index,
            } => Self::Store(object, value, ic_index.into()),
            I::SetPropertyByNameWithThis {
                object,
                receiver,
                value,
                ic_index,
            } if u32::from(object) == u32::from(receiver) => {
                Self::Store(object, value, ic_index.into())
            }
            I::StoreEmptyObject { dst } => Self::EmptyObject(dst),
            I::DefineOwnPropertyByName {
                object,
                value,
                ic_index,
            } => Self::DefineOwnProperty(object, value, ic_index.into()),
            I::StoreNewArray { dst } => Self::NewArray(dst),
            I::PushValueToArray { value, array } => Self::PushArray(value, array),
            I::GetPropertyByValue {
                dst, object, key, ..
            }
            | I::GetPropertyByValuePush {
                dst, object, key, ..
            } => Self::LoadIndexed(dst, object, key),
            I::SetPropertyByValue {
                object,
                receiver,
                key,
                value,
                ..
            } if u32::from(object) == u32::from(receiver) => Self::StoreIndexed(object, key, value),
            I::GetNameGlobal {
                dst,
                binding_index,
                ic_index,
            } if code.bindings[usize::from(binding_index)].is_global() => {
                Self::Global(dst, binding_index.into(), Some(ic_index.into()))
            }
            I::GetName { dst, binding_index }
                if code.bindings[usize::from(binding_index)].scope()
                    == BindingLocatorScope::GlobalDeclarative =>
            {
                Self::Global(dst, binding_index.into(), None)
            }
            I::SetNameGlobal {
                src,
                binding_index,
                ic_index,
            } if code.bindings[usize::from(binding_index)].is_global() => {
                Self::StoreGlobal(src, binding_index.into(), Some(ic_index.into()))
            }
            I::SetName { src, binding_index }
                if code.bindings[usize::from(binding_index)].scope()
                    == BindingLocatorScope::GlobalDeclarative =>
            {
                Self::StoreGlobal(src, binding_index.into(), None)
            }
            I::GetLocatorGlobal {
                binding_index,
                ic_index,
            } if code.bindings[usize::from(binding_index)].is_global() => {
                Self::CaptureGlobalLocator(None, binding_index.into(), Some(ic_index.into()))
            }
            I::GetNameGlobalAndLocator {
                dst,
                binding_index,
                ic_index,
            } if code.bindings[usize::from(binding_index)].is_global() => {
                Self::CaptureGlobalLocator(Some(dst), binding_index.into(), Some(ic_index.into()))
            }
            I::GetLocator { binding_index }
                if code.bindings[usize::from(binding_index)].scope()
                    == BindingLocatorScope::GlobalDeclarative =>
            {
                Self::CaptureGlobalLocator(None, binding_index.into(), None)
            }
            I::GetNameAndLocator { dst, binding_index }
                if code.bindings[usize::from(binding_index)].scope()
                    == BindingLocatorScope::GlobalDeclarative =>
            {
                Self::CaptureGlobalLocator(Some(dst), binding_index.into(), None)
            }
            I::SetNameByLocator { src } => {
                Self::StoreCapturedGlobal(src, BindingRef::Global { ic_index: 0 })
            }
            I::PopBindingReference => Self::PopBinding,
            I::GetName { dst, binding_index }
                if matches!(
                    code.bindings[usize::from(binding_index)].scope(),
                    BindingLocatorScope::Stack(_)
                ) =>
            {
                Self::Captured(dst, binding_index.into())
            }
            I::StoreLiteral { dst, index }
                if matches!(code.constants[usize::from(index)], Constant::String(_)) =>
            {
                Self::Literal(dst, index.into())
            }
            I::TypeOf { value } => Self::TypeOf(value),
            I::InstanceOf { dst, lhs, rhs } => Self::InstanceOf(dst, lhs, rhs),
            I::Mod { dst, lhs, rhs } => Self::Remainder(dst, lhs, rhs),
            I::Eq { dst, lhs, rhs } => Self::Equal(dst, lhs, rhs, Equality::Loose, false),
            I::NotEq { dst, lhs, rhs } => Self::Equal(dst, lhs, rhs, Equality::Loose, true),
            I::StrictEq { dst, lhs, rhs } => Self::Equal(dst, lhs, rhs, Equality::Strict, false),
            I::StrictNotEq { dst, lhs, rhs } => Self::Equal(dst, lhs, rhs, Equality::Strict, true),
            I::LogicalNot { value } => Self::Not(value),
            I::Neg { value } => Self::Negate(value),
            I::ToInt32 { dst, src } => Self::Int32(dst, src),
            I::Jump { .. } => Self::Jump,
            I::IncrementLoopIteration => Self::LoopIteration,
            I::Call { argument_count } if usize::from(argument_count) <= MAX_ARGUMENTS => {
                Self::Call(argument_count.into())
            }
            I::New { argument_count } if usize::from(argument_count) <= MAX_ARGUMENTS => {
                Self::Construct(argument_count.into())
            }
            I::CheckReturn => Self::CheckReturn,
            I::Return => Self::Return,
            _ => Self::Primitive(Primitive::from_instruction(instruction)?),
        })
    }

    fn stack_effect(self, depth: usize) -> Option<usize> {
        match self {
            Self::Push(_) => Some(depth + 1),
            Self::Pop(_) => depth.checked_sub(1),
            Self::Call(argc) | Self::Construct(argc) => {
                depth.checked_sub(argc + 2).map(|depth| depth + 1)
            }
            _ => Some(depth),
        }
    }

    fn register_effects(self, instruction: &Instruction) -> (u64, u64) {
        let bit = |register: RegisterOperand| 1_u64 << u32::from(register);
        let (mut reads, writes) = match self {
            Self::This(dst)
            | Self::Argument(dst, _)
            | Self::FromAccumulator(dst)
            | Self::Pop(Some(dst))
            | Self::EmptyObject(dst)
            | Self::NewArray(dst)
            | Self::Global(dst, ..)
            | Self::CaptureGlobalLocator(Some(dst), ..)
            | Self::Captured(dst, _)
            | Self::Literal(dst, _)
            | Self::Primitive(Primitive::Constant(dst, _)) => (0, bit(dst)),
            Self::Accumulator(src)
            | Self::Push(src)
            | Self::StoreGlobal(src, ..)
            | Self::StoreCapturedGlobal(src, _)
            | Self::Primitive(
                Primitive::BooleanBranch(src, _) | Primitive::NullishBranch(src, _),
            ) => (bit(src), 0),
            Self::Not(value) | Self::Negate(value) | Self::TypeOf(value) => {
                (bit(value), bit(value))
            }
            Self::Interpret => (u64::MAX, 0),
            Self::Load(dst, src, _)
            | Self::Length(dst, src, _)
            | Self::Int32(dst, src)
            | Self::Primitive(Primitive::Move(dst, src) | Primitive::Update(dst, src, _)) => {
                (bit(src), bit(dst))
            }
            Self::LoadIndexed(dst, lhs, rhs)
            | Self::InstanceOf(dst, lhs, rhs)
            | Self::Equal(dst, lhs, rhs, ..)
            | Self::Remainder(dst, lhs, rhs)
            | Self::Primitive(Primitive::Binary(dst, lhs, rhs, _)) => {
                (bit(lhs) | bit(rhs), bit(dst))
            }
            Self::Store(object, src, _)
            | Self::DefineOwnProperty(object, src, _)
            | Self::PushArray(src, object)
            | Self::Primitive(Primitive::IntegerBranch(object, src, _)) => {
                (bit(object) | bit(src), 0)
            }
            Self::StoreIndexed(object, key, src) => (bit(object) | bit(key) | bit(src), 0),
            Self::Pop(None)
            | Self::CaptureGlobalLocator(None, ..)
            | Self::PopBinding
            | Self::Jump
            | Self::LoopIteration
            | Self::Call(_)
            | Self::Construct(_)
            | Self::CheckReturn
            | Self::Return => (0, 0),
        };
        // A load's slow path can invoke a getter with a receiver distinct
        // from the object that supplies the value.
        if let Instruction::GetPropertyByNameWithThis { receiver, .. }
        | Instruction::GetPropertyByValue { receiver, .. }
        | Instruction::GetPropertyByValuePush { receiver, .. } = *instruction
        {
            reads |= bit(receiver);
        }
        (reads, writes)
    }
}

struct Operation {
    pc: u32,
    next: u32,
    target: Option<u32>,
    depth: usize,
    bindings: ArrayVec<BindingRef, MAX_BINDINGS>,
    step: Step,
    reads: u64,
    writes: u64,
    live: u64,
}

pub(super) struct Plan {
    operations: Vec<Operation>,
    loops: Box<[super::loops::Site]>,
    pub(super) stack: usize,
    bytecodes: usize,
    pub(super) has_loop_count: bool,
    pub(super) materializes: bool,
    pub(super) pure_constructor: bool,
    methods: FxHashMap<u32, MethodLoad>,
}

impl Plan {
    pub(super) fn inlineable(&self) -> bool {
        self.bytecodes <= MAX_INLINE_BYTECODES
    }

    pub(super) fn needs_binding_env_guard(&self) -> bool {
        self.operations.iter().any(|op| {
            matches!(
                op.step,
                Step::Global(_, _, Some(_))
                    | Step::StoreGlobal(_, _, _)
                    | Step::CaptureGlobalLocator(_, _, _)
            )
        })
    }

    pub(super) fn new(code: &CodeBlock) -> Option<Self> {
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
        if baseline.operations.len() > MAX_BYTECODES {
            return None;
        }
        let mut pending = vec![(0, 0, ArrayVec::<BindingRef, MAX_BINDINGS>::new())];
        let mut operations: Vec<Option<Operation>> =
            (0..baseline.operations.len()).map(|_| None).collect();
        let mut plan = Self {
            operations: Vec::new(),
            loops: Box::default(),
            stack: 0,
            bytecodes: baseline.operations.len(),
            has_loop_count: false,
            materializes: false,
            pure_constructor: false,
            methods: FxHashMap::default(),
        };
        while let Some((pc, depth, bindings)) = pending.pop() {
            let index = baseline
                .operations
                .binary_search_by_key(&pc, |op| op.pc)
                .ok()?;
            if let Some(operation) = &operations[index] {
                if operation.depth != depth || operation.bindings != bindings {
                    return None;
                }
                continue;
            }
            let op = &baseline.operations[index];
            // A cold, unsupported path can resume at the original bytecode.
            // Its register map must retain every value for the interpreter.
            let mut step = Step::decode(&op.instruction, code).unwrap_or(Step::Interpret);
            let after = step.stack_effect(depth)?;
            if after > MAX_OPERANDS || (op.targets.len() > 1 && !matches!(step, Step::Interpret)) {
                return None;
            }
            let mut after_bindings = bindings.clone();
            match step {
                Step::CaptureGlobalLocator(_, binding_index, cache) => {
                    let binding = match cache {
                        Some(ic_index) => BindingRef::Global {
                            ic_index: ic_index as u32,
                        },
                        None => BindingRef::Declarative {
                            binding_index: binding_index as u32,
                        },
                    };
                    if after_bindings.try_push(binding).is_err() {
                        return None;
                    }
                }
                Step::StoreCapturedGlobal(src, _) => {
                    let binding = after_bindings.pop()?;
                    step = Step::StoreCapturedGlobal(src, binding);
                }
                Step::PopBinding => {
                    after_bindings.pop()?;
                }
                Step::Return if !bindings.is_empty() => return None,
                _ => {}
            }
            let target = if matches!(step, Step::Interpret) {
                None
            } else {
                op.targets.first().copied()
            };
            let fallthrough = step.falls_through().then_some(op.next);
            pending.extend(
                target
                    .into_iter()
                    .chain(fallthrough)
                    .map(|successor| (successor, after, after_bindings.clone())),
            );
            plan.stack = plan.stack.max(depth).max(after);
            plan.has_loop_count |= matches!(step, Step::LoopIteration);
            plan.materializes |= matches!(step, Step::Construct(_));
            let (reads, writes) = step.register_effects(&op.instruction);
            operations[index] = Some(Operation {
                pc: op.pc,
                next: op.next,
                target,
                depth,
                bindings,
                step,
                reads,
                writes,
                live: 0,
            });
        }
        plan.operations = operations.into_iter().flatten().collect();
        if !plan
            .operations
            .iter()
            .any(|op| matches!(op.step, Step::Return))
        {
            return None;
        }
        if plan.constructs_in_a_loop() {
            return None;
        }
        plan.pure_constructor = plan.compute_pure_constructor();
        plan.compute_liveness(code.register_count as usize);
        plan.find_method_loads();
        plan.loops = super::loops::Loops::collect_for_plan(code, &baseline.operations);
        Some(plan)
    }

    /// Whether the function is a loop-free leaf that only mutates own
    /// properties of its freshly constructed `this` receiver. A guard exit in
    /// such a constructor leaves no external side effects, so fast-path `new`
    /// can safely discard `this` and fall back to full `Opcode::New`.
    fn compute_pure_constructor(&self) -> bool {
        if self.has_loop_count || self.materializes || self.operations.is_empty() {
            return false;
        }
        let mut this_in = vec![u64::MAX; self.operations.len()];
        let mut visited = vec![false; self.operations.len()];
        this_in[0] = 0;
        visited[0] = true;
        for (index, op) in self.operations.iter().enumerate() {
            if !visited[index] {
                continue;
            }
            if op.target.is_some_and(|target| target <= op.pc) {
                return false;
            }
            let mut mask = this_in[index];
            match op.step {
                Step::Call(_)
                | Step::Construct(_)
                | Step::StoreGlobal(..)
                | Step::CaptureGlobalLocator(..)
                | Step::StoreCapturedGlobal(..)
                | Step::PopBinding
                | Step::StoreIndexed(..)
                | Step::Interpret => return false,
                Step::Store(target, _, _)
                | Step::DefineOwnProperty(target, _, _)
                | Step::PushArray(_, target) => {
                    if mask & (1_u64 << u32::from(target)) == 0 {
                        return false;
                    }
                }
                Step::This(dst) | Step::EmptyObject(dst) | Step::NewArray(dst) => {
                    mask |= 1_u64 << u32::from(dst);
                }
                Step::Primitive(Primitive::Move(dst, src)) => {
                    if mask & (1_u64 << u32::from(src)) != 0 {
                        mask |= 1_u64 << u32::from(dst);
                    } else {
                        mask &= !(1_u64 << u32::from(dst));
                    }
                }
                _ => {
                    mask &= !op.writes;
                }
            }
            if let Some(target) = op.target
                && let Ok(target_idx) = self.operations.binary_search_by_key(&target, |o| o.pc)
            {
                this_in[target_idx] &= mask;
                visited[target_idx] = true;
            }
            if op.step.falls_through() && index + 1 < self.operations.len() {
                this_in[index + 1] &= mask;
                visited[index + 1] = true;
            }
        }
        true
    }

    /// Whether a loop of the function runs `new`. A construction leaves
    /// optimized code through a boundary that rebuilds the caller's frame,
    /// which costs more than the same `new` in baseline code. The cost repeats
    /// for every iteration.
    fn constructs_in_a_loop(&self) -> bool {
        self.operations
            .iter()
            .filter_map(|op| {
                op.target
                    .filter(|target| *target <= op.pc)
                    .map(|t| (t, op.pc))
            })
            .any(|(header, latch)| {
                self.operations.iter().any(|op| {
                    matches!(op.step, Step::Construct(_)) && (header..=latch).contains(&op.pc)
                })
            })
    }

    /// The constant pool entries that the plan loads as literals.
    pub(super) fn literal_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.operations.iter().filter_map(|op| match op.step {
            Step::Literal(_, index) => Some(index),
            _ => None,
        })
    }

    pub(super) fn call_argument_count(&self, pc: u32) -> Option<usize> {
        let operation = self.operations.binary_search_by_key(&pc, |op| op.pc).ok()?;
        match self.operations[operation].step {
            Step::Call(argc) => Some(argc),
            _ => None,
        }
    }

    pub(super) fn bindings_at(&self, pc: u32) -> &[BindingRef] {
        let index = self
            .operations
            .binary_search_by_key(&pc, |op| op.pc)
            .expect("reachable snapshot PC");
        &self.operations[index].bindings
    }

    fn live_registers(&self, pc: u32) -> u64 {
        let index = self
            .operations
            .binary_search_by_key(&pc, |op| op.pc)
            .expect("reachable snapshot PC");
        self.operations[index].live
    }

    fn compute_liveness(&mut self, register_count: usize) {
        let register_mask = if register_count >= u64::BITS as usize {
            u64::MAX
        } else {
            (1_u64 << register_count) - 1
        };
        loop {
            let mut changed = false;
            for index in (0..self.operations.len()).rev() {
                let op = &self.operations[index];
                let mut after = op.target.map_or(0, |pc| self.live_registers(pc));
                if op.step.falls_through() {
                    after |= self.live_registers(op.next);
                }
                let before = (op.reads | (after & !op.writes)) & register_mask;
                changed |= before != op.live;
                self.operations[index].live = before;
            }
            if !changed {
                break;
            }
        }
    }

    fn find_method_loads(&mut self) {
        let targets = self
            .operations
            .iter()
            .filter_map(|op| op.target)
            .collect::<FxHashSet<_>>();
        for (position, call) in self.operations.iter().enumerate() {
            let Step::Call(argc) = call.step else {
                continue;
            };
            let Some(start) = position.checked_sub(argc + 3) else {
                continue;
            };
            let sequence = &self.operations[start..=position];
            let Step::Load(dst, receiver, index) = sequence[0].step else {
                continue;
            };
            // A different predecessor could bypass the load or an operand
            // push and use a selector from an earlier iteration.
            if sequence
                .windows(2)
                .any(|pair| pair[0].next != pair[1].pc || targets.contains(&pair[1].pc))
            {
                continue;
            }
            let [receiver_push, function_push, arguments @ ..] = &sequence[1..sequence.len() - 1]
            else {
                continue;
            };
            if matches!(receiver_push.step, Step::Push(reg) if u32::from(reg) == u32::from(receiver))
                && matches!(function_push.step, Step::Push(reg) if u32::from(reg) == u32::from(dst))
                && u32::from(receiver) != u32::from(dst)
                && arguments.iter().all(|op| matches!(op.step, Step::Push(_)))
            {
                self.methods.insert(
                    call.pc,
                    MethodLoad {
                        pc: sequence[0].pc,
                        index,
                    },
                );
            }
        }
    }
}

enum Call {
    Inline(Gc<Function>, Box<Selected>),
    Native(Gc<Function>, Rc<NativeTarget>, bool),
    SelfRecursive(Gc<Function>),
}

impl Call {
    fn function(&self) -> &Gc<Function> {
        match self {
            Self::Inline(function, _)
            | Self::Native(function, ..)
            | Self::SelfRecursive(function) => function,
        }
    }
}

#[derive(Clone, Copy)]
struct MethodLoad {
    pc: u32,
    index: usize,
}

struct CallSite {
    targets: Vec<Call>,
    method: Option<MethodLoad>,
}

/// A built-in function that optimized code computes without a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Intrinsic {
    Sqrt,
    Floor,
    Ceil,
    Trunc,
    Abs,
    Min,
    Max,
    MathRandom,
    MathPow,
    ArrayPush,
    ArrayPop,
    StringCharCodeAt,
    StringCharAt,
}

impl Intrinsic {
    /// The built-in that a callee is, when it takes `arguments` arguments.
    pub(super) fn of(callee: &JsValue, arguments: usize) -> Option<Self> {
        use crate::builtins::{array::Array, math::Math, string::String as JsStringBuiltin};
        let object = callee.as_object_borrowed()?;
        let native = object.downcast_ref::<NativeFunctionObject>()?;
        let candidates: [(NativeFunctionPointer, Self); 13] = [
            (Math::sqrt, Self::Sqrt),
            (Math::floor, Self::Floor),
            (Math::ceil, Self::Ceil),
            (Math::trunc, Self::Trunc),
            (Math::abs, Self::Abs),
            (Math::min, Self::Min),
            (Math::max, Self::Max),
            (Math::random, Self::MathRandom),
            (Math::pow, Self::MathPow),
            (Array::push, Self::ArrayPush),
            (Array::pop, Self::ArrayPop),
            (JsStringBuiltin::char_code_at, Self::StringCharCodeAt),
            (JsStringBuiltin::char_at, Self::StringCharAt),
        ];
        let (_, kind) = candidates
            .into_iter()
            .find(|(function, _)| native.f.is_pointer(*function))?;
        (arguments == kind.arguments()).then_some(kind)
    }

    const fn arguments(self) -> usize {
        match self {
            Self::MathRandom | Self::ArrayPop => 0,
            Self::Min | Self::Max | Self::MathPow => 2,
            _ => 1,
        }
    }
}

pub(super) struct Selected {
    calls: FxHashMap<u32, CallSite>,
    /// Calls that optimized code replaces by the built-in function that the
    /// site called, with the word of that function for the identity guard.
    intrinsics: FxHashMap<u32, (u64, Intrinsic)>,
    depth: usize,
    stack: usize,
    frame_stack: usize,
    recursive: bool,
    has_self_recursion: bool,
    materializes: bool,
}

impl Selected {
    fn retains_frame(&self, plan: &Plan) -> bool {
        plan.materializes
            && plan
                .operations
                .iter()
                .filter(|op| match op.step {
                    Step::Construct(_) => true,
                    Step::Call(_) => {
                        !self.calls.contains_key(&op.pc) && !self.intrinsics.contains_key(&op.pc)
                    }
                    _ => false,
                })
                .nth(1)
                .is_some()
    }
}

/// Select out-of-line dependencies to compile before a hot caller. A
/// polymorphic site needs its alternatives available together. Inside those
/// dependencies, both single- and multiple-target calls can need native code.
pub(super) fn dependencies(tier: &Tier, function: &Function, nested: bool) -> Vec<Gc<Function>> {
    let mut dependencies = Vec::new();
    for op in &function.plan.operations {
        let Step::Call(argc) = op.step else { continue };
        let Some(Feedback::Targets(targets)) = tier.sites.get(&(function.code().debug_id, op.pc))
        else {
            continue;
        };
        for key in targets {
            if *key == function.key {
                continue;
            }
            let Some(Some(candidate)) = tier.functions.get(key) else {
                continue;
            };
            if !nested
                && targets.len() < 2
                && !candidate.dependency_refresh
                && candidate.calls < tier.threshold / 2
            {
                continue;
            }
            let callee = &candidate.function;
            if key.arguments == argc
                && (callee.plan.materializes || !callee.plan.inlineable())
                && callee.same_origin(&function.realm, function.runnable.as_ref())
                && !dependencies
                    .iter()
                    .any(|existing| Gc::ptr_eq(existing, callee))
            {
                dependencies.push(Gc::clone(callee));
            }
        }
    }
    dependencies
}

pub(super) fn select(tier: &Tier, function: &Gc<Function>, compiling: &[Key]) -> Option<Selected> {
    let mut ancestors = vec![function.key];
    let mut budget = MAX_EXPANDED_BYTECODES.max(function.plan.operations.len());
    choose(
        tier,
        function.key,
        function,
        compiling,
        &mut ancestors,
        &mut budget,
    )
}

fn choose(
    tier: &Tier,
    root: Key,
    function: &Function,
    compiling: &[Key],
    ancestors: &mut Vec<Key>,
    budget: &mut usize,
) -> Option<Selected> {
    *budget = budget.checked_sub(function.plan.operations.len())?;
    let registers = function.code().register_count as usize;
    let mut selected = Selected {
        calls: FxHashMap::default(),
        intrinsics: FxHashMap::default(),
        depth: 1,
        stack: registers + function.plan.stack,
        frame_stack: function.frame_stack(),
        recursive: false,
        has_self_recursion: false,
        materializes: function.plan.materializes,
    };
    for op in &function.plan.operations {
        let Step::Call(argc) = op.step else { continue };
        if let Some((callee, kind)) = tier.intrinsics.get(&(function.code().debug_id, op.pc))
            && kind.arguments() == argc
        {
            selected
                .intrinsics
                .insert(op.pc, (callee.jit_bits(), *kind));
            continue;
        }
        let Some(Feedback::Targets(targets)) = tier.sites.get(&(function.code().debug_id, op.pc))
        else {
            continue;
        };
        let mut calls = Vec::with_capacity(targets.len());
        for &key in targets {
            if argc != key.arguments {
                continue;
            }
            let Some(Some(candidate)) = tier.functions.get(&key) else {
                continue;
            };
            let callee = &candidate.function;
            if !callee.same_origin(&function.realm, function.runnable.as_ref()) {
                continue;
            }
            let is_ancestor = ancestors
                .iter()
                .any(|ancestor| ancestor.code == key.code && ancestor.realm == key.realm);
            if key == root {
                selected.recursive = true;
                selected.has_self_recursion = true;
                selected.materializes |= callee.plan.materializes;
                selected.frame_stack = selected.frame_stack.max(callee.frame_stack());
                calls.push(Call::SelfRecursive(Gc::clone(callee)));
                continue;
            }
            if is_ancestor {
                if let Some(artifact) = &candidate.artifact
                    && artifact.enabled.get() != 0
                {
                    let callee_materializes = artifact.may_materialize();
                    selected.recursive = true;
                    selected.materializes |= callee_materializes;
                    selected.frame_stack = selected.frame_stack.max(artifact.frame_stack);
                    calls.push(Call::Native(
                        Gc::clone(callee),
                        Rc::clone(&candidate.target),
                        callee_materializes,
                    ));
                } else if compiling.contains(&key) {
                    let callee_materializes =
                        callee.plan.materializes || candidate.target.materializes.get();
                    selected.recursive = true;
                    selected.materializes |= callee_materializes;
                    selected.frame_stack = selected.frame_stack.max(callee.frame_stack());
                    calls.push(Call::Native(
                        Gc::clone(callee),
                        Rc::clone(&candidate.target),
                        callee_materializes,
                    ));
                }
                continue;
            }
            let inline = if ancestors.len() <= MAX_INLINE_DEPTH
                && !callee.plan.materializes
                && callee.plan.inlineable()
            {
                ancestors.push(key);
                let mut inline_budget = *budget;
                let result = choose(tier, root, callee, compiling, ancestors, &mut inline_budget);
                ancestors.pop();
                result.inspect(|_| *budget = inline_budget)
            } else {
                None
            };
            let (call, depth, stack, frame_stack, recursive, has_self_recursion, materializes) =
                if let Some(inline) = inline {
                    let (depth, stack, frame_stack, recursive, has_self_recursion, materializes) = (
                        inline.depth,
                        inline.stack,
                        inline.frame_stack,
                        inline.recursive,
                        inline.has_self_recursion,
                        inline.materializes,
                    );
                    (
                        Call::Inline(Gc::clone(callee), Box::new(inline)),
                        depth,
                        stack,
                        frame_stack,
                        recursive,
                        has_self_recursion,
                        materializes,
                    )
                } else if let Some(artifact) = &candidate.artifact
                    && artifact.enabled.get() != 0
                {
                    let callee_materializes = artifact.may_materialize();
                    (
                        Call::Native(
                            Gc::clone(callee),
                            Rc::clone(&candidate.target),
                            callee_materializes,
                        ),
                        artifact.depth,
                        artifact.stack,
                        artifact.frame_stack,
                        artifact.recursive,
                        false,
                        callee_materializes,
                    )
                } else if compiling.contains(&key) {
                    let callee_materializes =
                        callee.plan.materializes || candidate.target.materializes.get();
                    (
                        Call::Native(
                            Gc::clone(callee),
                            Rc::clone(&candidate.target),
                            callee_materializes,
                        ),
                        1,
                        callee.frame_stack(),
                        callee.frame_stack(),
                        true,
                        false,
                        callee_materializes,
                    )
                } else {
                    continue;
                };
            if !recursive && depth >= MAX_FRAMES {
                continue;
            }
            selected.depth = selected.depth.max(1 + depth);
            // The caller's call record is included in its current operand depth.
            selected.stack = selected.stack.max(registers + op.depth + stack);
            selected.frame_stack = selected.frame_stack.max(frame_stack);
            selected.recursive |= recursive;
            selected.has_self_recursion |= has_self_recursion;
            selected.materializes |= materializes;
            calls.push(call);
        }
        if !calls.is_empty() {
            let method = function.plan.methods.get(&op.pc).copied().filter(|method| {
                if calls.len() < 2 {
                    return false;
                }
                // Use the receiver/holder shapes already observed by the
                // interpreter, including the method in the current slot.
                let slots = function.code().ic[method.index].native_inherited_slots();
                calls
                    .iter()
                    .filter(|target| {
                        slots.iter().any(|slot| {
                            Key::from_value(&slot.value, argc) == Some(target.function().key)
                        })
                    })
                    .take(2)
                    .count()
                    == 2
            });
            selected.calls.insert(
                op.pc,
                CallSite {
                    targets: calls,
                    method,
                },
            );
        }
    }
    Some(selected)
}

extern "C" fn read(
    activation: *mut Activation,
    function: *const Function,
    index: usize,
    receiver: *const JsValue,
) -> *const JsValue {
    // SAFETY: the generated guard provides a live owner and rooted metadata.
    let result = unsafe {
        let Some(value) = receiver.as_ref() else {
            return ptr::null();
        };
        if let Some(object) = value.as_object_borrowed() {
            if !object.uses_ordinary_named_reads() {
                return ptr::null();
            }
            let Ok(object) = object.try_borrow() else {
                return ptr::null();
            };
            (&*function).code().ic[index].read_data_deep(&object)
        } else if let Some(string) = value.as_string_borrowed() {
            let ic = &(&*function).code().ic[index];
            if ic.name == StaticJsStrings::LENGTH {
                i32::try_from(string.len()).ok().map(JsValue::new)
            } else {
                let key = PropertyKey::from(ic.name.clone());
                if !matches!(key, PropertyKey::String(_)) {
                    return ptr::null();
                }
                let prototype = (&*function)
                    .realm
                    .intrinsics()
                    .constructors()
                    .string()
                    .prototype();
                if !prototype.is::<crate::JsString>() && !prototype.uses_ordinary_named_reads() {
                    return ptr::null();
                }
                let Ok(prototype) = prototype.try_borrow() else {
                    return ptr::null();
                };
                let Some(slot) = prototype.shape().lookup(&key) else {
                    return ptr::null();
                };
                if slot.attributes.intersects(
                    SlotAttributes::PROTOTYPE | SlotAttributes::GET | SlotAttributes::SET,
                ) {
                    return ptr::null();
                }
                prototype
                    .properties()
                    .storage
                    .get(slot.index as usize)
                    .cloned()
            }
        } else {
            return ptr::null();
        }
    };
    // SAFETY: the activation is live and owns the next uninitialized slot.
    result.map_or(ptr::null(), |value| unsafe {
        (&*activation).roots.push(value)
    })
}

extern "C" fn length(owner: *const JsValue) -> u64 {
    // SAFETY: a non-null owner holds the typed receiver through the load.
    let Some(value) = (unsafe { owner.as_ref() }) else {
        return JsValue::null().jit_bits();
    };
    if let Some(array) = value.as_object_borrowed()
        && array.is_array()
        && let Ok(array) = array.try_borrow()
    {
        // The Array exotic object reserves its first own slot for length.
        return array.properties().storage[0].jit_bits();
    }
    value.as_string().map_or_else(
        || JsValue::null().jit_bits(),
        |string| JsValue::from(string.len() as u32).jit_bits(),
    )
}

extern "C" fn write(
    activation: *mut Activation,
    function: *const Function,
    index: usize,
    receiver: *const JsValue,
    bits: u64,
    owner: *const JsValue,
) -> u8 {
    // SAFETY: both source owners, when present, belong to the native activation
    // or its immutable entry record. The fast path runs no JS and does not allocate.
    let (object_ref, value) = unsafe {
        let Some(object) = receiver.as_ref().and_then(JsValue::as_object_borrowed) else {
            return 0;
        };
        if !object.uses_ordinary_named_writes() {
            return 0;
        }
        let result = {
            let Ok(mut borrowed) = object.try_borrow_mut() else {
                return 0;
            };
            let value = Value { bits, owner }.clone_value();
            (&*function).code().ic[index].write_data(&mut borrowed, value)
        };
        match result {
            Ok(()) => return 1,
            Err(value) => (object, value),
        }
    };

    // Slow path: ordinary property update or shape-transitioning addition.
    // Allocating a new shape or IC weak ref can trigger GC, so root borrowed
    // objects from the activation and never hold a mutable borrow across GC.
    let ic = unsafe { &(&*function).code().ic[index] };
    let key: PropertyKey = ic.name.clone().into();
    if matches!(key, PropertyKey::Index(_)) {
        return 0;
    }

    with_roots(unsafe { &(*activation).objects }, || {
        let Ok(obj_ref) = object_ref.try_borrow() else {
            return 0;
        };
        if let Some(slot) = obj_ref.shape().lookup(&key) {
            if slot.attributes.is_accessor_descriptor()
                || !slot.attributes.contains(SlotAttributes::WRITABLE)
            {
                return 0;
            }
            let slot_index = slot.index as usize;
            if slot_index >= obj_ref.properties().storage.len() {
                return 0;
            }
            let shape = obj_ref.shape().clone();
            drop(obj_ref);
            let Ok(mut obj_mut) = object_ref.try_borrow_mut() else {
                return 0;
            };
            obj_mut.properties_mut().storage[slot_index].overwrite(value);
            drop(obj_mut);
            ic.set(&shape, slot);
            return 1;
        }

        if !obj_ref.extensible {
            return 0;
        }

        let before = obj_ref.shape().clone();
        let mut next = before.prototype();
        drop(obj_ref);

        // Verify full OrdinarySet prototype chain semantics: every prototype up
        // to the first holder must use ordinary lookup, and the property must
        // not be an accessor or a non-writable data property.
        while let Some(proto) = next {
            if !proto.uses_ordinary_set_lookup() {
                return 0;
            }
            let Ok(proto_ref) = proto.try_borrow() else {
                return 0;
            };
            if let Some(slot) = proto_ref.shape().lookup(&key) {
                if slot.attributes.is_accessor_descriptor()
                    || !slot.attributes.contains(SlotAttributes::WRITABLE)
                {
                    return 0;
                }
                break;
            }
            next = proto_ref.shape().prototype();
        }

        if before.is_shared() {
            let mut after = before.clone();
            after.insert_property_transition(TransitionKey {
                property_key: key.clone(),
                attributes: SlotAttributes::WRITABLE
                    | SlotAttributes::ENUMERABLE
                    | SlotAttributes::CONFIGURABLE,
            });
            let Ok(mut obj_mut) = object_ref.try_borrow_mut() else {
                return 0;
            };
            let properties = obj_mut.properties_mut();
            properties.shape = after;
            properties.storage.push(value);
            drop(obj_mut);
            if let Ok(obj_ref) = object_ref.try_borrow() {
                ic.cache_addition(&key, &before, &obj_ref);
            }
            1
        } else {
            let Ok(mut obj_mut) = object_ref.try_borrow_mut() else {
                return 0;
            };
            u8::from(obj_mut.properties_mut().try_insert_default_named(&key, &value))
        }
    })
}

extern "C" fn float_rem(lhs: f64, rhs: f64) -> f64 {
    (lhs % rhs).copysign(lhs)
}

extern "C" fn new_empty_object(
    activation: *mut Activation,
    function: *const Function,
) -> *const JsValue {
    // SAFETY: activation and function metadata stay live for the native call.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let object = with_roots(unsafe { &(*activation).objects }, || {
        unsafe { &*function }
            .realm
            .intrinsics()
            .templates()
            .ordinary_object()
            .create(OrdinaryObject, Vec::default())
    });
    unsafe { (&*activation).roots.push(JsValue::from(object)) }
}

extern "C" fn define_own_property(
    activation: *mut Activation,
    function: *const Function,
    index: usize,
    receiver: *const JsValue,
    bits: u64,
    owner: *const JsValue,
) -> u8 {
    // SAFETY: owners stay live for the activation. The fast path runs no JS
    // and allocates no GC objects.
    let (object_ref, value) = unsafe {
        let Some(object) = receiver.as_ref().and_then(JsValue::as_object_borrowed) else {
            return 0;
        };
        if !object.uses_ordinary_named_writes() {
            return 0;
        }
        let primitive;
        let value_ref = if let Some(owner) = owner.as_ref() {
            owner
        } else {
            primitive = JsValue::from_jit_primitive(bits);
            &primitive
        };
        let defined = {
            let Ok(mut borrowed) = object.try_borrow_mut() else {
                return 0;
            };
            (&*function).code().ic[index].define_data(&mut borrowed, value_ref)
        };
        if defined {
            return 1;
        }
        (object, value_ref.clone())
    };

    let ic = unsafe { &(&*function).code().ic[index] };
    let key: PropertyKey = ic.name.clone().into();
    if matches!(key, PropertyKey::Index(_)) {
        return 0;
    }

    // Slow path: ordinary own data property definition (never consults
    // prototypes or invokes setters). Root borrowed objects and avoid holding
    // a mutable GcRefCell borrow across any GC allocation.
    with_roots(unsafe { &(*activation).objects }, || {
        let Ok(obj_ref) = object_ref.try_borrow() else {
            return 0;
        };
        let default_attributes =
            SlotAttributes::WRITABLE | SlotAttributes::ENUMERABLE | SlotAttributes::CONFIGURABLE;
        if let Some(slot) = obj_ref.shape().lookup(&key) {
            if slot.attributes != default_attributes {
                return 0;
            }
            let slot_index = slot.index as usize;
            if slot_index >= obj_ref.properties().storage.len() {
                return 0;
            }
            drop(obj_ref);
            let Ok(mut obj_mut) = object_ref.try_borrow_mut() else {
                return 0;
            };
            obj_mut.properties_mut().storage[slot_index].overwrite(value);
            return 1;
        }

        if !obj_ref.extensible {
            return 0;
        }

        let before = obj_ref.shape().clone();
        drop(obj_ref);

        if before.is_shared() {
            let mut after = before.clone();
            after.insert_property_transition(TransitionKey {
                property_key: key.clone(),
                attributes: default_attributes,
            });
            let Ok(mut obj_mut) = object_ref.try_borrow_mut() else {
                return 0;
            };
            let properties = obj_mut.properties_mut();
            properties.shape = after;
            properties.storage.push(value);
            drop(obj_mut);
            if let Ok(obj_ref) = object_ref.try_borrow() {
                ic.cache_definition(&key, &before, &obj_ref);
            }
            1
        } else {
            let Ok(mut obj_mut) = object_ref.try_borrow_mut() else {
                return 0;
            };
            u8::from(obj_mut.properties_mut().try_insert_default_named(&key, &value))
        }
    })
}

extern "C" fn new_array(activation: *mut Activation, function: *const Function) -> *const JsValue {
    // SAFETY: activation and function metadata stay live for the native call.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let array = with_roots(unsafe { &(*activation).objects }, || {
        unsafe { &*function }
            .realm
            .intrinsics()
            .templates()
            .array()
            .create(Array, [JsValue::new(0)])
    });
    unsafe { (&*activation).roots.push(JsValue::from(array)) }
}

extern "C" fn push_array(array: *const JsValue, bits: u64, owner: *const JsValue) -> u8 {
    // SAFETY: source and array owners stay live for the native call.
    let Some(object) = (unsafe { array.as_ref() }).and_then(JsValue::as_object_borrowed) else {
        return 0;
    };
    if !object.is_array() {
        return 0;
    }
    let Ok(mut object) = object.try_borrow_mut() else {
        return 0;
    };
    let Some(len) = object.properties().storage.first().and_then(JsValue::as_i32) else {
        return 0;
    };
    let Some(next_len) = (len >= 0).then(|| len.checked_add(1)).flatten() else {
        return 0;
    };
    let primitive;
    let value = if let Some(owner) = unsafe { owner.as_ref() } {
        owner
    } else {
        primitive = unsafe { JsValue::from_jit_primitive(bits) };
        &primitive
    };
    if object.properties_mut().indexed_properties.push_dense(value) {
        object.properties_mut().storage[0] = JsValue::new(next_len);
        return 1;
    }
    0
}

extern "C" fn concat_strings(
    activation: *mut Activation,
    lhs_bits: u64,
    lhs_owner: *const JsValue,
    rhs_bits: u64,
    rhs_owner: *const JsValue,
) -> *const JsValue {
    // SAFETY: non-null owners stay live for the activation; null owners hold
    // valid non-owning primitives.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let result = unsafe {
        if let Some(left) = lhs_owner.as_ref().and_then(JsValue::as_string) {
            if let Some(right) = rhs_owner.as_ref().and_then(JsValue::as_string) {
                JsString::concat(left.as_str(), right.as_str())
            } else if rhs_owner.is_null()
                && let Some(right) = JsValue::from_jit_primitive(rhs_bits).as_i32()
            {
                left.concat_number(right)
            } else {
                return ptr::null();
            }
        } else if lhs_owner.is_null()
            && let Some(left) = JsValue::from_jit_primitive(lhs_bits).as_i32()
            && let Some(right) = rhs_owner.as_ref().and_then(JsValue::as_string)
        {
            right.concat_after_number(left)
        } else {
            return ptr::null();
        }
    };
    unsafe { (&*activation).roots.push(JsValue::from(result)) }
}

extern "C" fn write_slot(slot: *mut JsValue, bits: u64, owner: *const JsValue) {
    // SAFETY: the guards verified an ordinary unborrowed data slot. Clone
    // its source before replacing it, using the typed owner for pointers.
    unsafe {
        let value = Value { bits, owner }.clone_value();
        (&mut *slot).overwrite(value);
    }
}

pub(super) fn binding_env_unpoisoned_ref(
    callee: *const JsValue,
    global_env: &Gc<DeclarativeEnvironment>,
) -> bool {
    let Some(object) = (unsafe { callee.as_ref() }).and_then(JsValue::as_object_borrowed) else {
        return false;
    };
    if !OrdinaryFunction::is_function_object(&object) || object.try_borrow().is_err() {
        return false;
    }
    let Some(ordinary) = object.downcast_ref::<OrdinaryFunction>() else {
        return false;
    };
    ordinary
        .environments
        .current_declarative_ref(global_env)
        .is_some_and(|environment| !environment.with() && !environment.poisoned())
}

static ALWAYS_POISONED: u8 = 1;

extern "C" fn binding_env_poison_flag(
    function: *const Function,
    callee: *const JsValue,
) -> *const u8 {
    // SAFETY: metadata and callee owner remain live for the activation.
    let function = unsafe { &*function };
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
        .current_declarative_ref(function.realm.environment())
    {
        Some(environment) if !environment.with() => environment.jit_poison_flag().cast::<u8>(),
        _ => &raw const ALWAYS_POISONED,
    }
}

extern "C" fn global(
    activation: *mut Activation,
    function: *const Function,
    callee: *const JsValue,
    binding: usize,
    cache: usize,
) -> *const JsValue {
    // SAFETY: metadata and callee owner remain live for the activation.
    let function = unsafe { &*function };
    if !binding_env_unpoisoned_ref(callee, function.realm.environment()) {
        return ptr::null();
    }
    let realm = &function.realm;
    let value = if cache == usize::MAX {
        realm
            .environment()
            .get(function.code().bindings[binding].binding_index())
    } else {
        let global = realm.global_object();
        if !global.uses_ordinary_property_reads() {
            return ptr::null();
        }
        let Ok(object) = global.try_borrow() else {
            return ptr::null();
        };
        function.code().ic[cache].read_data(&object)
    };
    // SAFETY: the activation is live and owns the next uninitialized slot.
    value.map_or(ptr::null(), |value| unsafe {
        (&*activation).roots.push(value)
    })
}

extern "C" fn write_global(
    function: *const Function,
    cache: usize,
    bits: u64,
    owner: *const JsValue,
) -> u8 {
    // SAFETY: metadata and source owner remain live for the activation.
    let function = unsafe { &*function };
    let global = function.realm.global_object();
    if !global.uses_ordinary_named_writes() {
        return 0;
    }
    let Ok(mut object) = global.try_borrow_mut() else {
        return 0;
    };
    let key: PropertyKey = function.code().ic[cache].name.clone().into();
    let Some(slot) = object.shape().lookup(&key) else {
        return 0;
    };
    if slot
        .attributes
        .intersects(SlotAttributes::PROTOTYPE | SlotAttributes::GET | SlotAttributes::SET)
        || !slot.attributes.contains(SlotAttributes::WRITABLE)
    {
        return 0;
    }
    let Some(dest) = object.properties_mut().storage.get_mut(slot.index as usize) else {
        return 0;
    };
    let value = unsafe { Value { bits, owner }.clone_value() };
    dest.overwrite(value);
    1
}

extern "C" fn write_global_declarative(
    function: *const Function,
    binding: usize,
    bits: u64,
    owner: *const JsValue,
) -> u8 {
    // SAFETY: metadata and source owner remain live for the activation.
    let function = unsafe { &*function };
    let env = function.realm.environment();
    let index = function.code().bindings[binding].binding_index() as usize;
    let Some(global_env) = env.kind().as_global() else {
        return 0;
    };
    let Ok(mut bindings) = global_env.bindings().try_borrow_mut() else {
        return 0;
    };
    let Some(Some(dest)) = bindings.get_mut(index) else {
        return 0;
    };
    let value = unsafe { Value { bits, owner }.clone_value() };
    dest.overwrite(value);
    1
}

/// Zero-GC fallback for `lhs instanceof rhs`.
/// Returns `0` for `false`, `1` for `true`, and `2` when generated code must deopt.
extern "C" fn instance_of(
    cache: *const InstanceOfCache,
    lhs_owner: *const JsValue,
    rhs_owner: *const JsValue,
) -> u8 {
    // SAFETY: cache lives in the artifact's dependencies and value owners stay live
    // for the entire activation.
    let cache = unsafe { &*cache };
    let Some(rhs_obj) = (unsafe { rhs_owner.as_ref() }).and_then(JsValue::as_object_borrowed)
    else {
        return 2;
    };
    if !rhs_obj.is_callable()
        || !rhs_obj.uses_ordinary_property_reads()
        || rhs_obj.is::<BoundFunction>()
    {
        return 2;
    }
    let Ok(rhs_borrow) = rhs_obj.try_borrow() else {
        return 2;
    };
    let shape = rhs_borrow.shape();
    if shape
        .lookup(&PropertyKey::Symbol(JsSymbol::has_instance()))
        .is_some()
        || !shape.with_prototype(|holder| holder.is_some_and(has_fixed_builtin))
    {
        return 2;
    }
    let Some(proto_index) = rhs_borrow
        .properties()
        .get_own_named_data_property_index(&PropertyKey::String(PROTOTYPE))
    else {
        return 2;
    };
    if cache.slot.get().shape == 0
        && let Some(shared) = shape.as_shared()
    {
        let (tag, shape_id) = shape.jit_identity();
        debug_assert_eq!(tag, Shape::JIT_SHARED_TAG);
        *cache.owner.borrow_mut() = Some(shared.clone());
        cache.slot.set(InstanceOfSlot {
            vtable: ptr::from_ref(rhs_obj.vtable()) as usize,
            shape: shape_id,
            proto_index,
        });
    }
    // Check `lhs` is an object after confirming `rhs` uses the built-in
    // `Function.prototype[@@hasInstance]` and before validating `rhs.prototype`.
    let Some(lhs_obj) = (unsafe { lhs_owner.as_ref() }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    let Some(expected) = rhs_borrow
        .properties()
        .storage
        .get(proto_index as usize)
        .and_then(JsValue::as_object_borrowed)
    else {
        return 2;
    };
    match ordinary_chain_contains(&lhs_obj, &expected) {
        Some(true) => 1,
        Some(false) => 0,
        None => 2,
    }
}

/// The address of an initialized binding in an environment that the live callee
/// closure captured, or null when generated code has to leave for the interpreter.
/// An index beyond the captured environments names a scope that the function
/// itself pushes. The captured stack has no such environment.
extern "C" fn captured_slot(
    function: *const Function,
    callee: *const JsValue,
    binding: usize,
) -> *const JsValue {
    // SAFETY: metadata and callee owner remain live for the activation.
    let function = unsafe { &*function };
    let Some(object) = (unsafe { callee.as_ref() }).and_then(JsValue::as_object_borrowed) else {
        return ptr::null();
    };
    if !OrdinaryFunction::is_function_object(&object) || object.try_borrow().is_err() {
        return ptr::null();
    }
    let Some(ordinary) = object.downcast_ref::<OrdinaryFunction>() else {
        return ptr::null();
    };
    if ordinary
        .environments
        .current_declarative_ref(function.realm.environment())
        .is_none_or(|environment| environment.with() || environment.poisoned())
    {
        return ptr::null();
    }
    let locator = &function.code().bindings[binding];
    let BindingLocatorScope::Stack(index) = locator.scope() else {
        return ptr::null();
    };
    let Some(Environment::Declarative(environment)) = ordinary.environments.get(index as usize)
    else {
        return ptr::null();
    };
    // An `eval` poisons a function environment before it resizes or deletes
    // its bindings, whichever environment the closure itself runs in.
    if environment.is_function() && environment.poisoned() {
        return ptr::null();
    }
    environment
        .jit_slot(locator.binding_index())
        .unwrap_or(ptr::null())
}

/// The `typeof` string of a value, as an entry of the tier's table of names.
extern "C" fn type_of(bits: u64, owner: *const JsValue, names: *const JsValue) -> *const JsValue {
    // SAFETY: a null owner denotes a valid non-owning primitive. Otherwise the
    // owner is a live value of the activation. The table has `TYPE_NAMES`
    // entries.
    unsafe {
        let primitive;
        let value = if let Some(value) = owner.as_ref() {
            value
        } else {
            primitive = JsValue::from_jit_primitive(bits);
            &primitive
        };
        let index = if value.is_object() {
            // Only an object can be callable, or behave as `undefined`. The
            // three names that an object can have differ in length.
            match value.type_of().len() {
                6 => 1,
                8 => 6,
                _ => 0,
            }
        } else if value.is_number() {
            3
        } else if value.is_string() {
            4
        } else if value.is_boolean() {
            2
        } else if value.is_undefined() {
            0
        } else if value.is_null() {
            1
        } else if value.is_symbol() {
            5
        } else {
            7
        };
        names.add(index)
    }
}

extern "C" fn read_indexed(
    activation: *mut Activation,
    receiver: *const JsValue,
    index: i32,
    out: *mut Value,
) -> u8 {
    // SAFETY: any receiver points to a live native owner.
    let Some(array) = (unsafe { receiver.as_ref() }).and_then(JsValue::as_object_borrowed) else {
        return 0;
    };
    if index < 0 || !array.is_array() {
        return 0;
    }
    let Ok(array) = array.try_borrow() else {
        return 0;
    };
    let idx = index as usize;
    match &array.properties().indexed_properties {
        IndexedProperties::DenseI32(values) => {
            let Some(&value) = values.get(idx) else {
                return 0;
            };
            // SAFETY: caller provides a valid writable Value slot.
            unsafe {
                out.write(Value {
                    bits: JsValue::new(value).jit_bits(),
                    owner: ptr::null(),
                });
            }
            return 1;
        }
        IndexedProperties::DenseF64(values) => {
            let Some(&value) = values.get(idx) else {
                return 0;
            };
            // SAFETY: caller provides a valid writable Value slot.
            unsafe {
                out.write(Value {
                    bits: JsValue::new(value).jit_bits(),
                    owner: ptr::null(),
                });
            }
            return 1;
        }
        _ => {}
    }
    let Some(value) = array.properties().get_indexed_data_property(index as u32) else {
        return 0;
    };
    let bits = value.jit_bits();
    let owner = if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
        // SAFETY: the activation is live and owns the next uninitialized slot.
        let owner = unsafe { (&*activation).roots.push(value) };
        if owner.is_null() {
            return 0;
        }
        owner
    } else {
        ptr::null()
    };
    // SAFETY: caller provides a valid writable Value slot.
    unsafe {
        out.write(Value { bits, owner });
    }
    1
}

extern "C" fn write_indexed(
    receiver: *const JsValue,
    index: i32,
    bits: u64,
    owner: *const JsValue,
) -> u8 {
    // SAFETY: source owners stay live for the whole optimized activation.
    let Some(array) = (unsafe { receiver.as_ref() }).and_then(JsValue::as_object_borrowed) else {
        return 0;
    };
    if index < 0 || !array.is_array() {
        return 0;
    }
    let Ok(mut array) = array.try_borrow_mut() else {
        return 0;
    };
    if owner.is_null()
        && bits & JsValue::JIT_KIND_MASK == JsValue::JIT_INT32_TAG
        && let IndexedProperties::DenseI32(values) = &mut array.properties_mut().indexed_properties
        && let Some(slot) = values.get_mut(index as usize)
    {
        *slot = bits as i32;
        return 1;
    }
    let primitive;
    // SAFETY: the source is live throughout the store. Only non-owning
    // primitives are reconstructed from the unboxed word.
    let value = if let Some(owner) = unsafe { owner.as_ref() } {
        owner
    } else {
        primitive = unsafe { JsValue::from_jit_primitive(bits) };
        &primitive
    };
    let index = index as u32;
    if array.properties_mut().replace_element(index, value) {
        return 1;
    }

    if !array.extensible {
        return 0;
    }
    let key = PropertyKey::from(index);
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
        let grows = f64::from(index) >= old_len;
        if grows && !length_slot.attributes.contains(SlotAttributes::WRITABLE) {
            return 0;
        }
        if !unshadowed_index(&properties.shape, &key, 4) {
            return 0;
        }
        (length_slot.index as usize, grows)
    };
    let properties = array.properties_mut();
    let pushed = properties
        .indexed_properties
        .dense_len()
        .is_some_and(|len| len == index as usize)
        && properties.indexed_properties.push_dense(value);
    if !pushed {
        properties.insert(
            &key,
            PropertyDescriptor::builder()
                .value(value.clone())
                .writable(true)
                .enumerable(true)
                .configurable(true)
                .build(),
        );
    }
    if grows {
        properties.storage[length_slot_index] = JsValue::new(index + 1);
    }
    1
}

fn unshadowed_index(shape: &Shape, key: &PropertyKey, remaining: u8) -> bool {
    shape.with_prototype(|prototype| {
        let Some(prototype) = prototype else {
            return true;
        };
        remaining != 0
            && prototype.uses_ordinary_set_lookup()
            && prototype.try_borrow().is_ok_and(|object| {
                !object.properties().contains_key(key)
                    && unshadowed_index(object.shape(), key, remaining - 1)
            })
    })
}

extern "C" fn truthy(bits: u64, owner: *const JsValue) -> u8 {
    // SAFETY: a null owner denotes a valid non-owning primitive.
    u8::from(unsafe {
        owner.as_ref().map_or_else(
            || JsValue::from_jit_primitive(bits).to_boolean(),
            JsValue::to_boolean,
        )
    })
}

extern "C" fn equal(
    left: u64,
    left_owner: *const JsValue,
    right: u64,
    right_owner: *const JsValue,
    mode: u8,
) -> u8 {
    // SAFETY: null owners denote valid non-owning primitives. Owned words are
    // never reinterpreted as JsValues, even for comparisons.
    unsafe {
        let (left_primitive, right_primitive);
        let left = if let Some(left) = left_owner.as_ref() {
            left
        } else {
            left_primitive = JsValue::from_jit_primitive(left);
            &left_primitive
        };
        let right = if let Some(right) = right_owner.as_ref() {
            right
        } else {
            right_primitive = JsValue::from_jit_primitive(right);
            &right_primitive
        };
        if mode == Equality::Value as u8 {
            return u8::from(left == right);
        }
        if mode == Equality::Strict as u8 || left.get_type() == right.get_type() {
            return u8::from(left.strict_equals(right));
        }
        if left.is_null_or_undefined() || right.is_null_or_undefined() {
            #[cfg(feature = "annex-b")]
            if left
                .as_object_borrowed()
                .or_else(|| right.as_object_borrowed())
                .is_some_and(|object| object.is_html_dda())
            {
                return 1;
            }
            return u8::from(left.is_null_or_undefined() && right.is_null_or_undefined());
        }
    }
    2
}

extern "C" fn math_random() -> f64 {
    rand::random::<f64>()
}

extern "C" fn math_pow(base: f64, exponent: f64) -> f64 {
    // Match ECMAScript Number::exponentiate edge cases where Rust's `f64::powf` differs.
    if exponent.is_nan() || (base.abs().to_bits() == 1.0_f64.to_bits() && exponent.is_infinite()) {
        return f64::NAN;
    }
    base.powf(exponent)
}

fn chain_has_no_elements(array: &ErasedObject) -> bool {
    let mut next = array.shape().prototype();
    for _ in 0..4 {
        let Some(prototype) = next else {
            return true;
        };
        if !prototype.uses_ordinary_property_reads() {
            return false;
        }
        let Ok(borrowed) = prototype.try_borrow() else {
            return false;
        };
        if !borrowed.properties().indexed_properties.is_known_empty() {
            return false;
        }
        next = borrowed.shape().prototype();
    }
    false
}

fn plain_dense_array_length(array: &ErasedObject, array_shape: usize) -> Option<usize> {
    if array.properties().shape.to_addr_usize() != array_shape {
        return None;
    }
    let length = usize::try_from(array.properties().storage[0].as_i32()?).ok()?;
    (array.properties().indexed_properties.dense_len()? == length).then_some(length)
}

extern "C" fn array_push(
    receiver_owner: *const JsValue,
    bits: u64,
    owner: *const JsValue,
    array_shape: usize,
) -> u64 {
    // SAFETY: receiver_owner and non-null owner point to live rooted JsValues.
    let Some(object) = (unsafe { receiver_owner.as_ref() }).and_then(JsValue::as_object_borrowed)
    else {
        return JsValue::null().jit_bits();
    };
    if !object.is_array() {
        return JsValue::null().jit_bits();
    }
    let Ok(mut array) = object.try_borrow_mut() else {
        return JsValue::null().jit_bits();
    };
    let Some(length) = plain_dense_array_length(&array, array_shape) else {
        return JsValue::null().jit_bits();
    };
    let Some(new_length) = length
        .checked_add(1)
        .and_then(|len| i32::try_from(len).ok())
    else {
        return JsValue::null().jit_bits();
    };
    if !array.extensible || !chain_has_no_elements(&array) {
        return JsValue::null().jit_bits();
    }
    let primitive;
    // SAFETY: only non-owning primitives have a null owner.
    let value = if let Some(owner) = unsafe { owner.as_ref() } {
        owner
    } else {
        primitive = unsafe { JsValue::from_jit_primitive(bits) };
        &primitive
    };
    let properties = array.properties_mut();
    let pushed = properties.indexed_properties.push_dense(value);
    debug_assert!(pushed, "dense storage always accepts a push");
    properties.storage[0] = JsValue::new(new_length);
    JsValue::new(new_length).jit_bits()
}

extern "C" fn array_pop(
    activation: *mut Activation,
    receiver_owner: *const JsValue,
    array_shape: usize,
    out: *mut Value,
) -> u8 {
    // SAFETY: receiver_owner points to a live rooted JsValue when non-null.
    let Some(object) = (unsafe { receiver_owner.as_ref() }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    if !object.is_array() {
        return 0;
    }
    let Ok(mut array) = object.try_borrow_mut() else {
        return 0;
    };
    let Some(length) = plain_dense_array_length(&array, array_shape) else {
        return 0;
    };
    if length == 0 {
        // SAFETY: caller provides a valid writable Value slot.
        unsafe {
            out.write(Value {
                bits: JsValue::undefined().jit_bits(),
                owner: ptr::null(),
            });
        }
        return 1;
    }
    // Check root capacity before mutating the array when the popped element may
    // require a root slot (non-primitive heap value in DenseElement).
    let needs_root = matches!(
        array.properties().indexed_properties,
        IndexedProperties::DenseElement(_)
    );
    if needs_root && unsafe { (*activation).roots.is_full() } {
        return 0;
    }
    let properties = array.properties_mut();
    let Some(element) = properties.indexed_properties.pop_dense() else {
        return 0;
    };
    properties.storage[0] = JsValue::new(length as i32 - 1);
    let bits = element.jit_bits();
    let owner = if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
        // SAFETY: activation is live and checked to have root capacity above.
        unsafe { (*activation).roots.push(element) }
    } else {
        ptr::null()
    };
    debug_assert!(
        !needs_root
            || owner.is_null() == (bits & JsValue::JIT_KIND_MASK < JsValue::JIT_FIRST_POINTER_TAG)
    );
    // SAFETY: caller provides a valid writable Value slot.
    unsafe {
        out.write(Value { bits, owner });
    }
    1
}

fn string_index(bits: u64, owner: *const JsValue) -> Option<IntegerOrInfinity> {
    if !owner.is_null() {
        return None;
    }
    // SAFETY: a null owner denotes a valid non-owning primitive.
    let value = unsafe { JsValue::from_jit_primitive(bits) };
    if value.is_undefined() {
        Some(IntegerOrInfinity::Integer(0))
    } else {
        value.as_number().map(IntegerOrInfinity::from)
    }
}

extern "C" fn string_char_code_at(
    receiver_owner: *const JsValue,
    arg_bits: u64,
    arg_owner: *const JsValue,
) -> u64 {
    // SAFETY: receiver_owner points to a live rooted JsValue when non-null.
    let Some(string) = (unsafe { receiver_owner.as_ref() }).and_then(JsValue::as_string_borrowed)
    else {
        return JsValue::null().jit_bits();
    };
    let Some(position) = string_index(arg_bits, arg_owner) else {
        return JsValue::null().jit_bits();
    };
    match position {
        IntegerOrInfinity::Integer(index) => {
            if let Ok(index) = usize::try_from(index)
                && let Some(unit) = string.code_unit_at(index)
            {
                JsValue::new(i32::from(unit)).jit_bits()
            } else {
                JsValue::nan().jit_bits()
            }
        }
        IntegerOrInfinity::PositiveInfinity | IntegerOrInfinity::NegativeInfinity => {
            JsValue::nan().jit_bits()
        }
    }
}

extern "C" fn string_char_at(
    activation: *mut Activation,
    receiver_owner: *const JsValue,
    arg_bits: u64,
    arg_owner: *const JsValue,
) -> *const JsValue {
    // SAFETY: receiver_owner points to a live rooted JsValue when non-null.
    let Some(string) = (unsafe { receiver_owner.as_ref() }).and_then(JsValue::as_string_borrowed)
    else {
        return ptr::null();
    };
    let Some(position) = string_index(arg_bits, arg_owner) else {
        return ptr::null();
    };
    let result: JsValue = match position {
        IntegerOrInfinity::Integer(index) if index >= 0 && (index as usize) < string.len() => {
            let index = index as usize;
            crate::js_string!(string.get_expect(index..=index)).into()
        }
        _ => crate::js_string!().into(),
    };
    // SAFETY: activation is live and roots.push returns null when full.
    unsafe { (*activation).roots.push(result) }
}
