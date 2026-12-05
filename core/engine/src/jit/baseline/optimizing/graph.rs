//! Bytecode subset, control flow and guarded call targets for optimized code.

use std::{
    cell::{Cell, OnceCell},
    ptr,
    rc::Rc,
};

use arrayvec::ArrayVec;
use boa_ast::scope::BindingLocatorScope;
use boa_gc::{Finalize, Gc, GcRefCell, Trace, with_roots};
use rustc_hash::{FxHashMap, FxHashSet};
use thin_vec::ThinVec;

#[cfg(not(feature = "trace"))]
use crate::builtins::function::BuiltInFunctionObject;
#[cfg(not(feature = "trace"))]
use crate::vm::{opcode::ReceiverApplyForward, read_data_through_chain};
use crate::{
    JsObject, JsString, JsSymbol, JsValue, JsVariant,
    builtins::{
        Array, BuiltInConstructor, OrdinaryObject,
        function::{BoundFunction, OrdinaryFunction, ThisMode, try_construct_ordinary_receiver},
    },
    environments::{DeclarativeEnvironment, Environment},
    js_string,
    native_function::{NativeFunctionObject, NativeFunctionPointer},
    object::{
        ErasedObject, IndexedProperties, ObjectStorage, PROTOTYPE,
        internal_methods::prototype::{has_fixed_builtin, ordinary_chain_contains},
        shape::{
            Shape, SharedShape, chain::ChainCell, shared_shape::TransitionKey, slot::SlotAttributes,
        },
    },
    property::{PropertyDescriptor, PropertyKey},
    string::StaticJsStrings,
    value::IntegerOrInfinity,
    vm::{CodeBlock, Constant, Instruction, NativeNamedSlot, opcode::RegisterOperand},
};

use super::super::primitive::{Binary, Primitive};
use super::{
    Activation, ConstructFeedback, ConstructTarget, Feedback, Function, Key, MAX_ARGUMENTS,
    MAX_FRAMES, MAX_ROOTS, NativeTarget, Tier, Value,
};

mod emit;
pub(super) use emit::{Dependencies, compile};

pub(super) const MAX_BINDINGS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BindingRef {
    Global { ic_index: u32 },
    Declarative { binding_index: u32 },
    Captured { binding_index: u32 },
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
pub(super) const MAX_REGISTERS: usize = 64;
pub(super) const MAX_OPERANDS: usize = 24;
pub(super) const MAX_LIVE_OWNERS: usize = MAX_REGISTERS + MAX_OPERANDS + 1;
pub(super) const MAX_FRAME_STACK: usize = MAX_ARGUMENTS + 2 + MAX_REGISTERS + MAX_OPERANDS;
const MAX_INLINE_BYTECODES: usize = 24;
const MAX_MONO_INLINE_BYTECODES: usize = 48;
const MAX_INLINE_DEPTH: usize = 3;
const MAX_EXPANDED_BYTECODES: usize = 320;
const LARGE_FUNCTION_INLINE_BUDGET: usize = 192;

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
    NewI32Array(RegisterOperand, usize, (RegisterOperand, i32)),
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
    StoreCaptured(RegisterOperand, usize),
    CaptureCapturedLocator(Option<RegisterOperand>, usize),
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
            I::SetName { src, binding_index }
                if matches!(
                    code.bindings[usize::from(binding_index)].scope(),
                    BindingLocatorScope::Stack(_)
                ) =>
            {
                Self::StoreCaptured(src, binding_index.into())
            }
            I::GetLocator { binding_index }
                if matches!(
                    code.bindings[usize::from(binding_index)].scope(),
                    BindingLocatorScope::Stack(_)
                ) =>
            {
                Self::CaptureCapturedLocator(None, binding_index.into())
            }
            I::GetNameAndLocator { dst, binding_index }
                if matches!(
                    code.bindings[usize::from(binding_index)].scope(),
                    BindingLocatorScope::Stack(_)
                ) =>
            {
                Self::CaptureCapturedLocator(Some(dst), binding_index.into())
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
            | Self::CaptureCapturedLocator(Some(dst), _)
            | Self::Literal(dst, _)
            | Self::Primitive(Primitive::Constant(dst, _)) => (0, bit(dst)),
            Self::NewI32Array(dst, _, (tmp, _)) => (0, bit(dst) | bit(tmp)),
            Self::Accumulator(src)
            | Self::Push(src)
            | Self::StoreGlobal(src, ..)
            | Self::StoreCapturedGlobal(src, _)
            | Self::StoreCaptured(src, _)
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
            | Self::CaptureCapturedLocator(None, _)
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

#[derive(Clone)]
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

const MAX_INITIALIZER_PROPERTIES: usize = 8;
const MAX_LITERAL_PROPERTIES: usize = 16;

pub(super) struct FinalShapeInit {
    pub(super) keys: Vec<PropertyKey>,
    pub(super) pc_to_slot: FxHashMap<u32, usize>,
    pub(super) returns_non_object: bool,
}

#[allow(clippy::struct_excessive_bools)]
pub(super) struct Plan {
    operations: Vec<Operation>,
    loops: Box<[super::loops::Site]>,
    pub(super) stack: usize,
    bytecodes: usize,
    pub(super) has_loop_count: bool,
    pub(super) has_nested_calls: bool,
    pub(super) materializes: bool,
    pub(super) pure_constructor: bool,
    pub(super) pure_constructor_with_construct: bool,
    pub(super) final_shape_init: Option<FinalShapeInit>,
    i32_arrays: Vec<Box<[i32]>>,
    methods: FxHashMap<u32, MethodLoad>,
    /// The keys of each object literal that starts in its final shape, by
    /// the pc of its `EmptyObject`.
    pub(super) literals: FxHashMap<u32, Box<[PropertyKey]>>,
    /// The slot that each property definition of such a literal fills, by
    /// the pc of its `DefineOwnProperty`.
    pub(super) literal_slots: FxHashMap<u32, u32>,
}

impl Finalize for Plan {}

// SAFETY: `Plan::loops` is the only field containing GC-managed references.
unsafe impl Trace for Plan {
    boa_gc::custom_trace!(this, mark, {
        for site in &this.loops {
            mark(site);
        }
    });
}

impl Plan {
    pub(super) const fn is_pure_constructor_candidate(&self) -> bool {
        self.pure_constructor || self.pure_constructor_with_construct
    }

    pub(super) fn inlineable(&self) -> bool {
        self.bytecodes <= MAX_INLINE_BYTECODES
    }

    pub(super) fn mono_inlineable(&self) -> bool {
        self.bytecodes <= MAX_MONO_INLINE_BYTECODES && !self.has_loop_count && self.materializes
    }

    /// Marks every operation that can reach a `Step::Return` along CFG edges.
    /// Operations with `false` always exit via `Step::Interpret` (e.g. cold
    /// `throw` guards like `if (!v) throw ...`) and cannot observe a virtual
    /// object without deoptimizing and materializing it first.
    pub(super) fn can_return_flags(&self) -> Vec<bool> {
        let len = self.operations.len();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); len];
        let mut can_return = vec![false; len];
        let mut worklist = Vec::new();
        for (index, op) in self.operations.iter().enumerate() {
            if matches!(op.step, Step::Return) {
                can_return[index] = true;
                worklist.push(index);
            }
            if let Some(target) = op.target
                && let Ok(succ) = self.operations.binary_search_by_key(&target, |o| o.pc)
            {
                preds[succ].push(index);
            }
            if op.step.falls_through() && index + 1 < len {
                preds[index + 1].push(index);
            }
        }
        while let Some(index) = worklist.pop() {
            for &pred in &preds[index] {
                if !can_return[pred] {
                    can_return[pred] = true;
                    worklist.push(pred);
                }
            }
        }
        can_return
    }

    pub(super) fn needs_binding_env_guard(&self) -> bool {
        self.operations.iter().any(|op| {
            matches!(
                op.step,
                Step::Global(_, _, Some(_))
                    | Step::StoreGlobal(_, _, _)
                    | Step::CaptureGlobalLocator(_, _, _)
                    | Step::CaptureCapturedLocator(None, _)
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
            has_nested_calls: false,
            materializes: false,
            pure_constructor: false,
            pure_constructor_with_construct: false,
            final_shape_init: None,
            i32_arrays: Vec::new(),
            methods: FxHashMap::default(),
            literals: FxHashMap::default(),
            literal_slots: FxHashMap::default(),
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
                Step::CaptureCapturedLocator(_, binding_index) => {
                    let binding = BindingRef::Captured {
                        binding_index: binding_index as u32,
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
            plan.has_nested_calls |= matches!(step, Step::Call(_) | Step::Construct(_));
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
        plan.fuse_i32_arrays();
        plan.pure_constructor = plan.compute_pure_constructor(false);
        plan.pure_constructor_with_construct =
            plan.materializes && plan.compute_pure_constructor(true);
        plan.final_shape_init = plan.compute_final_shape_init(code);
        plan.find_object_literals(code);
        plan.compute_liveness(code.register_count as usize);
        plan.find_method_loads();
        plan.loops = super::loops::Loops::collect_for_plan(code, &baseline.operations);
        Some(plan)
    }

    /// Finds object literals such as `{ left, right }` whose object can be
    /// created in its final shape.
    ///
    /// A literal qualifies when the operations after its `EmptyObject` run
    /// in a straight line and only its property definitions use the
    /// object's register. Nothing else can then see the object before its
    /// last definition. The object starts with every property set to
    /// `undefined`, and each definition writes its slot. When generated code
    /// leaves halfway, the interpreter redefines the remaining properties,
    /// which keeps their order.
    fn find_object_literals(&mut self, code: &CodeBlock) {
        let targets = self
            .operations
            .iter()
            .filter_map(|op| op.target)
            .collect::<FxHashSet<u32>>();
        for (index, op) in self.operations.iter().enumerate() {
            let Step::EmptyObject(object) = op.step else {
                continue;
            };
            let bit = 1_u64 << u32::from(object);
            let mut keys = Vec::new();
            let mut slots = Vec::new();
            let mut previous = op;
            for next in &self.operations[index + 1..] {
                if next.pc != previous.next
                    || !previous.step.falls_through()
                    || targets.contains(&next.pc)
                    || keys.len() == MAX_LITERAL_PROPERTIES
                {
                    break;
                }
                match next.step {
                    Step::DefineOwnProperty(target, src, ic)
                        if u32::from(target) == u32::from(object)
                            && u32::from(src) != u32::from(object) =>
                    {
                        let key = PropertyKey::from(code.ic[ic].name.clone());
                        if matches!(key, PropertyKey::Index(_)) || keys.contains(&key) {
                            break;
                        }
                        slots.push((next.pc, keys.len() as u32));
                        keys.push(key);
                    }
                    _ if (next.reads | next.writes) & bit != 0 || next.target.is_some() => break,
                    _ => {}
                }
                previous = next;
            }
            if !keys.is_empty() {
                self.literals.insert(op.pc, keys.into_boxed_slice());
                self.literal_slots.extend(slots);
            }
        }
    }

    /// Fuses straight-line constant `i32` array literals (`NewArray`, then
    /// repeated `Constant(tmp, i32)` + `PushArray(tmp, arr)`) into a single
    /// `Step::NewI32Array` allocation with exact-size `DenseI32` storage.
    fn fuse_i32_arrays(&mut self) {
        let mut jump_targets = FxHashSet::default();
        for op in &self.operations {
            if let Some(target) = op.target {
                jump_targets.insert(target);
            }
        }
        let mut fused = Vec::with_capacity(self.operations.len());
        let mut i = 0;
        while i < self.operations.len() {
            if let Step::NewArray(arr) = self.operations[i].step
                && self.operations[i].target.is_none()
            {
                let mut values = Vec::new();
                let mut elem_tmp: Option<RegisterOperand> = None;
                let mut j = i + 1;
                while j + 1 < self.operations.len() {
                    let load = &self.operations[j];
                    let push = &self.operations[j + 1];
                    if jump_targets.contains(&load.pc)
                        || jump_targets.contains(&push.pc)
                        || load.target.is_some()
                        || push.target.is_some()
                    {
                        break;
                    }
                    let Step::Primitive(Primitive::Constant(tmp, bits)) = load.step else {
                        break;
                    };
                    let Step::PushArray(push_val, push_arr) = push.step else {
                        break;
                    };
                    if u32::from(tmp) == u32::from(arr)
                        || u32::from(push_val) != u32::from(tmp)
                        || u32::from(push_arr) != u32::from(arr)
                        || (bits & JsValue::JIT_KIND_MASK) != JsValue::JIT_INT32_TAG
                    {
                        break;
                    }
                    if let Some(expected_tmp) = elem_tmp {
                        if u32::from(expected_tmp) != u32::from(tmp) {
                            break;
                        }
                    } else {
                        elem_tmp = Some(tmp);
                    }
                    values.push((bits as u32) as i32);
                    j += 2;
                }
                if let (Some(tmp), Some(&last_val)) = (elem_tmp, values.last()) {
                    let array_index = self.i32_arrays.len();
                    self.i32_arrays.push(values.into_boxed_slice());
                    let start = &self.operations[i];
                    let end = &self.operations[j - 1];
                    let writes = (1_u64 << u32::from(arr)) | (1_u64 << u32::from(tmp));
                    fused.push(Operation {
                        pc: start.pc,
                        next: end.next,
                        target: None,
                        depth: start.depth,
                        bindings: start.bindings.clone(),
                        step: Step::NewI32Array(arr, array_index, (tmp, last_val)),
                        reads: 0,
                        writes,
                        live: 0,
                    });
                    i = j;
                    continue;
                }
            }
            fused.push(self.operations[i].clone());
            i += 1;
        }
        self.operations = fused;
    }

    /// Whether the function is a loop-free leaf that only mutates own
    /// properties of its freshly constructed `this` receiver (and when
    /// `allow_construct` is set, nested `Step::Construct` sites that must
    /// themselves resolve to pure constructors). A guard exit in such a
    /// constructor leaves no external side effects, so fast-path `new` can
    /// safely discard `this` and fall back to full `Opcode::New`.
    fn compute_pure_constructor(&self, allow_construct: bool) -> bool {
        if self.has_loop_count
            || (!allow_construct && self.materializes)
            || self.operations.is_empty()
        {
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
                | Step::StoreGlobal(..)
                | Step::CaptureGlobalLocator(..)
                | Step::StoreCapturedGlobal(..)
                | Step::StoreCaptured(..)
                | Step::CaptureCapturedLocator(..)
                | Step::PopBinding
                | Step::StoreIndexed(..)
                | Step::Interpret => return false,
                Step::Construct(_) if !allow_construct => return false,
                Step::Construct(_) => {}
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
                Step::NewI32Array(dst, _, (tmp, _)) => {
                    mask |= 1_u64 << u32::from(dst);
                    mask &= !(1_u64 << u32::from(tmp));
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

    /// Recognize a pure constructor whose every execution path adds the exact
    /// same sequence of `1..=MAX_INITIALIZER_PROPERTIES` distinct named own
    /// properties to `this` without letting `this` escape or allocating roots.
    /// Such constructors can stage property values in SSA variables and
    /// allocate the object directly in its final shape in a single call.
    fn compute_final_shape_init(&self, code: &CodeBlock) -> Option<FinalShapeInit> {
        if !self.pure_constructor || self.operations.is_empty() {
            return None;
        }
        let len = self.operations.len();
        let mut must_this_in = vec![u64::MAX; len];
        let mut may_this_in = vec![0_u64; len];
        let mut writes_in: Vec<Option<usize>> = vec![None; len];
        must_this_in[0] = 0;
        writes_in[0] = Some(0);

        let mut keys: Vec<PropertyKey> = Vec::new();
        let mut pc_to_slot = FxHashMap::default();
        let mut return_writes: Option<usize> = None;
        let mut returns_non_object = true;

        for (index, op) in self.operations.iter().enumerate() {
            let Some(mut writes_count) = writes_in[index] else {
                continue;
            };
            if op.target.is_some_and(|target| target <= op.pc) {
                return None;
            }
            let mut must_this = must_this_in[index];
            let mut may_this = may_this_in[index];
            match op.step {
                Step::This(dst) => {
                    let bit = 1_u64 << u32::from(dst);
                    must_this |= bit;
                    may_this |= bit;
                }
                Step::Argument(dst, _) | Step::Literal(dst, _) | Step::FromAccumulator(dst) => {
                    let bit = 1_u64 << u32::from(dst);
                    must_this &= !bit;
                    may_this &= !bit;
                }
                Step::Accumulator(src) => {
                    if may_this & (1_u64 << u32::from(src)) != 0 {
                        return None;
                    }
                    returns_non_object = false;
                }
                Step::Primitive(Primitive::Move(dst, src)) => {
                    let dst_bit = 1_u64 << u32::from(dst);
                    let src_bit = 1_u64 << u32::from(src);
                    if must_this & src_bit != 0 {
                        must_this |= dst_bit;
                    } else {
                        must_this &= !dst_bit;
                    }
                    if may_this & src_bit != 0 {
                        may_this |= dst_bit;
                    } else {
                        may_this &= !dst_bit;
                    }
                }
                Step::Primitive(Primitive::Binary(_, _, _, Binary::Add)) => return None,
                Step::Primitive(_)
                | Step::Not(_)
                | Step::Negate(_)
                | Step::Int32(..)
                | Step::Remainder(..)
                | Step::Equal(..) => {
                    if op.reads & may_this != 0 {
                        return None;
                    }
                    must_this &= !op.writes;
                    may_this &= !op.writes;
                }
                Step::Store(target, src, ic_index) => {
                    if must_this & (1_u64 << u32::from(target)) == 0
                        || may_this & (1_u64 << u32::from(src)) != 0
                    {
                        return None;
                    }
                    let slot = writes_count;
                    if slot >= MAX_INITIALIZER_PROPERTIES {
                        return None;
                    }
                    let key = PropertyKey::from(code.ic.get(ic_index)?.name.clone());
                    if !matches!(key, PropertyKey::String(_)) {
                        return None;
                    }
                    if keys.len() == slot {
                        if keys.contains(&key) {
                            return None;
                        }
                        keys.push(key);
                    } else if keys.get(slot) != Some(&key) {
                        return None;
                    }
                    pc_to_slot.insert(op.pc, slot);
                    writes_count += 1;
                }
                Step::Jump | Step::CheckReturn => {}
                Step::Return => {
                    if let Some(expected) = return_writes {
                        if expected != writes_count {
                            return None;
                        }
                    } else {
                        return_writes = Some(writes_count);
                    }
                }
                _ => return None,
            }

            let mut propagate = |succ: usize| -> Option<()> {
                if let Some(existing) = writes_in[succ] {
                    if existing != writes_count {
                        return None;
                    }
                } else {
                    writes_in[succ] = Some(writes_count);
                }
                must_this_in[succ] &= must_this;
                may_this_in[succ] |= may_this;
                Some(())
            };
            if let Some(target) = op.target {
                let target_idx = self
                    .operations
                    .binary_search_by_key(&target, |o| o.pc)
                    .ok()?;
                propagate(target_idx)?;
            }
            if op.step.falls_through() && index + 1 < len {
                propagate(index + 1)?;
            }
        }

        let count = return_writes?;
        if count == 0 || count != keys.len() {
            return None;
        }
        Some(FinalShapeInit {
            keys,
            pc_to_slot,
            returns_non_object,
        })
    }

    /// Whether a loop of the function contains an unresolved `new` that would
    /// leave optimized code through a materializing boundary on every iteration.
    fn has_unresolved_construct_in_a_loop(
        &self,
        constructs: &FxHashMap<u32, ConstructSite>,
    ) -> bool {
        self.operations
            .iter()
            .filter_map(|op| {
                op.target
                    .filter(|target| *target <= op.pc)
                    .map(|t| (t, op.pc))
            })
            .any(|(header, latch)| {
                self.operations.iter().any(|op| {
                    matches!(op.step, Step::Construct(_))
                        && !constructs.contains_key(&op.pc)
                        && (header..=latch).contains(&op.pc)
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

    pub(super) fn construct_argument_count(&self, pc: u32) -> Option<usize> {
        let operation = self.operations.binary_search_by_key(&pc, |op| op.pc).ok()?;
        match self.operations[operation].step {
            Step::Construct(argc) => Some(argc),
            _ => None,
        }
    }

    pub(super) fn construct_sites(&self) -> impl Iterator<Item = (u32, usize)> + '_ {
        self.operations.iter().filter_map(|op| match op.step {
            Step::Construct(argc) => Some((op.pc, argc)),
            _ => None,
        })
    }

    pub(super) fn call_sites(&self) -> impl Iterator<Item = u32> + '_ {
        self.operations.iter().filter_map(|op| match op.step {
            Step::Call(_) => Some(op.pc),
            _ => None,
        })
    }

    pub(super) fn bindings_at(&self, pc: u32) -> &[BindingRef] {
        let index = self
            .operations
            .binary_search_by_key(&pc, |op| op.pc)
            .expect("reachable snapshot PC");
        &self.operations[index].bindings
    }

    pub(super) fn live_registers(&self, pc: u32) -> u64 {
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

    /// Names the value of every register, operand slot and the accumulator
    /// when each operation starts. See [`ValueClasses`].
    ///
    /// `inputs` is the number of frame inputs. Control can also enter each
    /// operation in `opaque` with values this analysis does not see.
    pub(super) fn value_classes(&self, inputs: usize, opaque: &FxHashSet<u32>) -> ValueClasses {
        const UNSEEN: u32 = u32::MAX;
        let len = self.operations.len();
        let mut classes = ValueClasses {
            inputs,
            operations: len,
            entries: vec![[UNSEEN; VALUE_LOCATIONS]; len],
        };
        let index_of = |pc: u32| self.operations.binary_search_by_key(&pc, |op| op.pc).ok();
        let unknown = [0; VALUE_LOCATIONS];
        let mut pending = Vec::with_capacity(len);
        let mut queued = vec![false; len];
        let enter = |classes: &mut ValueClasses,
                     pending: &mut Vec<usize>,
                     queued: &mut [bool],
                     index: usize,
                     incoming: &[u32; VALUE_LOCATIONS]| {
            let mut changed = false;
            for (location, &value) in incoming.iter().enumerate() {
                // A value that this operation's merge named before belongs
                // to an earlier entry. Re-entering starts a new one.
                let value = if classes.merges_at(value, index) {
                    0
                } else {
                    value
                };
                let merged = classes.merged(index, location);
                let entry = &mut classes.entries[index][location];
                let next = if *entry == UNSEEN || *entry == value {
                    value
                } else {
                    merged
                };
                if next != *entry {
                    *entry = next;
                    changed = true;
                }
            }
            if changed && !queued[index] {
                queued[index] = true;
                pending.push(index);
            }
        };
        if len > 0 {
            enter(&mut classes, &mut pending, &mut queued, 0, &unknown);
        }
        for (index, op) in self.operations.iter().enumerate() {
            if opaque.contains(&op.pc) {
                enter(&mut classes, &mut pending, &mut queued, index, &unknown);
            }
        }
        while let Some(index) = pending.pop() {
            queued[index] = false;
            let op = &self.operations[index];
            let mut state = classes.entries[index];
            classes.transfer(index, op, &mut state);
            let fallthrough = op.step.falls_through().then_some(op.next);
            for successor in op.target.into_iter().chain(fallthrough) {
                if let Some(successor) = index_of(successor) {
                    enter(&mut classes, &mut pending, &mut queued, successor, &state);
                }
            }
        }
        for entry in &mut classes.entries {
            for value in entry.iter_mut() {
                if *value == UNSEEN {
                    *value = 0;
                }
            }
        }
        classes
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

/// Registers, then operand slots, then the accumulator.
pub(super) const VALUE_LOCATIONS: usize = MAX_REGISTERS + MAX_OPERANDS + 1;
pub(super) const ACCUMULATOR_LOCATION: usize = MAX_REGISTERS + MAX_OPERANDS;

/// Where a value class starts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ClassOrigin {
    /// The input of the frame with this index, which keeps its value for the
    /// whole frame.
    Input(usize),
    /// The result of the operation with this index. Running the operation
    /// again starts a new value.
    Result(usize),
    /// The value of a location when control enters the operation with this
    /// index. Entering the operation again starts a new value.
    Merge(usize),
}

/// The value each register, operand slot and the accumulator holds when an
/// operation starts, as a class number.
///
/// Two locations with the same class at one operation hold the same value.
/// Class 0 names no value. A class only describes the latest value from its
/// origin, so the analysis forgets every copy of an older value.
pub(super) struct ValueClasses {
    inputs: usize,
    operations: usize,
    entries: Vec<[u32; VALUE_LOCATIONS]>,
}

impl ValueClasses {
    pub(super) fn input(index: usize) -> u32 {
        index as u32 + 1
    }

    pub(super) fn result(&self, operation: usize, slot: usize) -> u32 {
        (1 + self.inputs + operation * 2 + slot) as u32
    }

    fn merged(&self, operation: usize, location: usize) -> u32 {
        (1 + self.inputs + self.operations * 2 + operation * VALUE_LOCATIONS + location) as u32
    }

    fn merges_at(&self, class: u32, operation: usize) -> bool {
        self.origin(class) == Some(ClassOrigin::Merge(operation))
    }

    /// Where `class` starts, or `None` for class 0.
    pub(super) fn origin(&self, class: u32) -> Option<ClassOrigin> {
        let class = (class as usize).checked_sub(1)?;
        if class < self.inputs {
            return Some(ClassOrigin::Input(class));
        }
        let class = class - self.inputs;
        if class < self.operations * 2 {
            return Some(ClassOrigin::Result(class / 2));
        }
        let class = class - self.operations * 2;
        (class < self.operations * VALUE_LOCATIONS)
            .then_some(ClassOrigin::Merge(class / VALUE_LOCATIONS))
    }

    /// The class of a register when the operation with this index starts.
    pub(super) fn register(&self, operation: usize, register: RegisterOperand) -> u32 {
        self.entries[operation][u32::from(register) as usize]
    }

    /// The class of an operand slot when the operation with this index starts.
    pub(super) fn operand(&self, operation: usize, slot: usize) -> u32 {
        self.entries[operation][MAX_REGISTERS + slot]
    }

    /// The class of the accumulator when the operation with this index starts.
    pub(super) fn accumulator(&self, operation: usize) -> u32 {
        self.entries[operation][ACCUMULATOR_LOCATION]
    }

    /// The full class table when the operation with this index starts.
    pub(super) fn state(&self, operation: usize) -> &[u32; VALUE_LOCATIONS] {
        &self.entries[operation]
    }

    /// Returns the class table produced immediately after `op` executes.
    fn transfer_copy(&self, index: usize, op: &Operation) -> [u32; VALUE_LOCATIONS] {
        let mut state = self.entries[index];
        self.transfer(index, op, &mut state);
        state
    }

    fn transfer(&self, index: usize, op: &Operation, state: &mut [u32; VALUE_LOCATIONS]) {
        let define = |state: &mut [u32; VALUE_LOCATIONS], location: usize, class: u32| {
            for value in state.iter_mut() {
                if *value == class {
                    *value = 0;
                }
            }
            state[location] = class;
        };
        let register = |register: RegisterOperand| u32::from(register) as usize;
        match op.step {
            Step::This(dst) => state[register(dst)] = Self::input(0),
            Step::Argument(dst, argument) if argument + 2 < self.inputs => {
                state[register(dst)] = Self::input(argument + 2);
            }
            Step::Accumulator(src) => state[ACCUMULATOR_LOCATION] = state[register(src)],
            Step::FromAccumulator(dst) => state[register(dst)] = state[ACCUMULATOR_LOCATION],
            Step::Push(src) => state[MAX_REGISTERS + op.depth] = state[register(src)],
            Step::Pop(Some(dst)) => state[register(dst)] = state[MAX_REGISTERS + op.depth - 1],
            Step::Primitive(Primitive::Move(dst, src)) => {
                state[register(dst)] = state[register(src)];
            }
            Step::Call(argc) | Step::Construct(argc) => {
                let first = op.depth - argc - 2;
                for slot in first..MAX_OPERANDS {
                    state[MAX_REGISTERS + slot] = 0;
                }
                define(state, MAX_REGISTERS + first, self.result(index, 0));
                state[ACCUMULATOR_LOCATION] = 0;
            }
            _ => {
                let mut slot = 0;
                let mut writes = op.writes;
                while writes != 0 {
                    let location = writes.trailing_zeros() as usize;
                    writes &= writes - 1;
                    if slot < 2 {
                        define(state, location, self.result(index, slot));
                    } else {
                        state[location] = 0;
                    }
                    slot += 1;
                }
            }
        }
    }
}

/// Static value representation known at compile time for a register, operand
/// slot, or accumulator.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) enum KnownType {
    #[default]
    Bottom,
    /// Exact constant 64-bit NaN-boxed `JsValue` bits (always a non-owning primitive).
    Const(u64),
    /// Guaranteed `JsValue::JIT_INT32_TAG`.
    Int32,
    /// Guaranteed IEEE-754 double (`(bits & JIT_KIND_MASK) < JIT_INT32_TAG`).
    Float,
    /// Guaranteed `Int32 | Float`.
    Number,
    /// Guaranteed boolean (`true` or `false`).
    Bool,
    /// Guaranteed `null` or `undefined`.
    Nullish,
    /// Guaranteed `JsValue::JIT_FIRST_POINTER_TAG`.
    Object,
    /// Guaranteed `JsValue::JIT_STRING_TAG`.
    String,
    /// Unconstrained value.
    Any,
}

impl KnownType {
    pub(super) fn kind(self) -> Self {
        match self {
            Self::Const(bits) => {
                let tag = bits & JsValue::JIT_KIND_MASK;
                if tag == JsValue::JIT_INT32_TAG {
                    Self::Int32
                } else if tag < JsValue::JIT_INT32_TAG {
                    Self::Float
                } else if tag == JsValue::from(false).jit_bits() {
                    Self::Bool
                } else if tag == JsValue::null().jit_bits() {
                    Self::Nullish
                } else {
                    Self::Any
                }
            }
            other => other,
        }
    }

    pub(super) fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bottom, x) | (x, Self::Bottom) => x,
            (a, b) if a == b => a,
            (a, b) => match (a.kind(), b.kind()) {
                (Self::Int32, Self::Int32) => Self::Int32,
                (Self::Float, Self::Float) => Self::Float,
                (Self::Bool, Self::Bool) => Self::Bool,
                (Self::Nullish, Self::Nullish) => Self::Nullish,
                (Self::Object, Self::Object) => Self::Object,
                (Self::String, Self::String) => Self::String,
                (
                    Self::Int32 | Self::Float | Self::Number,
                    Self::Int32 | Self::Float | Self::Number,
                ) => Self::Number,
                _ => Self::Any,
            },
        }
    }

    pub(super) fn is_int32(self) -> bool {
        matches!(self.kind(), Self::Int32)
    }

    pub(super) fn is_float(self) -> bool {
        matches!(self.kind(), Self::Float)
    }

    pub(super) fn is_number(self) -> bool {
        matches!(self.kind(), Self::Int32 | Self::Float | Self::Number)
    }

    pub(super) fn is_bool(self) -> bool {
        matches!(self.kind(), Self::Bool)
    }

    pub(super) fn is_nullish(self) -> bool {
        matches!(self.kind(), Self::Nullish)
    }

    pub(super) fn is_object(self) -> bool {
        matches!(self.kind(), Self::Object)
    }

    pub(super) fn is_word_eq(self) -> bool {
        matches!(self.kind(), Self::Bool | Self::Nullish | Self::Object)
    }

    pub(super) fn is_non_owning(self) -> bool {
        matches!(
            self.kind(),
            Self::Int32 | Self::Float | Self::Number | Self::Bool | Self::Nullish
        )
    }

    pub(super) fn as_const_bits(self) -> Option<u64> {
        match self {
            Self::Const(bits) => Some(bits),
            _ => None,
        }
    }

    pub(super) fn as_const_i32(self) -> Option<i32> {
        match self {
            Self::Const(bits) if (bits & JsValue::JIT_KIND_MASK) == JsValue::JIT_INT32_TAG => {
                Some(bits as u32 as i32)
            }
            _ => None,
        }
    }

    pub(super) fn as_const_f64(self) -> Option<f64> {
        match self {
            Self::Const(bits) if (bits & JsValue::JIT_KIND_MASK) < JsValue::JIT_INT32_TAG => {
                Some(f64::from_bits(bits))
            }
            _ => None,
        }
    }

    fn refine_number(self) -> Self {
        match self {
            Self::Any | Self::Bottom => Self::Number,
            other => other,
        }
    }

    fn refine_int32(self) -> Self {
        match self {
            Self::Any | Self::Bottom | Self::Number => Self::Int32,
            other => other,
        }
    }

    fn refine_object(self) -> Self {
        match self {
            Self::Any | Self::Bottom => Self::Object,
            other => other,
        }
    }
}

/// Unboxed Cranelift register storage kind for a frame register whose every
/// live read and write has a uniform primitive representation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum RegUnboxedKind {
    I32,
    F64,
    Bool,
}

/// Known static value types at entry to each operation in a [`Plan`].
pub(super) struct ValueTypes {
    entries: Vec<[KnownType; VALUE_LOCATIONS]>,
    return_type: KnownType,
}

impl ValueTypes {
    pub(super) fn register(&self, operation: usize, register: RegisterOperand) -> KnownType {
        self.entries[operation][u32::from(register) as usize]
    }

    pub(super) fn operand(&self, operation: usize, slot: usize) -> KnownType {
        self.entries[operation][MAX_REGISTERS + slot]
    }

    pub(super) fn return_type(&self) -> KnownType {
        self.return_type
    }

    /// Computes which registers in `plan` can be stored purely unboxed across
    /// the entire frame (including loop phis), lazily boxed only on deopt or
    /// when a boxed value is required.
    pub(super) fn unboxed_registers(
        &self,
        plan: &Plan,
        register_count: usize,
        input_types: &[KnownType],
        loop_written_mask: u64,
    ) -> Vec<Option<RegUnboxedKind>> {
        let mut kinds = vec![None; register_count];
        for (reg_idx, slot_kind) in kinds.iter_mut().enumerate().take(register_count) {
            if loop_written_mask & (1_u64 << reg_idx) != 0 {
                continue;
            }
            let mut written_ty = KnownType::Bottom;
            let mut live_ty = KnownType::Bottom;
            let bit = 1_u64 << reg_idx;
            for (op_idx, op) in plan.operations.iter().enumerate() {
                let entry_ty = self.entries[op_idx][reg_idx];
                if plan.live_registers(op.pc) & bit != 0 || op.reads & bit != 0 {
                    live_ty = live_ty.join(entry_ty);
                }
                if op.writes & bit != 0 {
                    let written =
                        Self::written_register_type(op, &self.entries[op_idx], input_types);
                    written_ty = written_ty.join(written);
                }
            }
            let combined = written_ty.join(live_ty);
            *slot_kind = match (written_ty, combined.kind()) {
                (KnownType::Bottom, _) => None,
                (_, KnownType::Int32) => Some(RegUnboxedKind::I32),
                (_, KnownType::Float) => Some(RegUnboxedKind::F64),
                (_, KnownType::Bool) => Some(RegUnboxedKind::Bool),
                _ => None,
            };
        }
        kinds
    }

    fn written_register_type(
        op: &Operation,
        entry: &[KnownType; VALUE_LOCATIONS],
        input_types: &[KnownType],
    ) -> KnownType {
        let reg = |r: RegisterOperand| entry[u32::from(r) as usize];
        match op.step {
            Step::Argument(_, arg) if !input_types.is_empty() => input_types
                .get(arg + 2)
                .copied()
                .unwrap_or_else(|| KnownType::Const(JsValue::undefined().jit_bits())),
            Step::Primitive(Primitive::Constant(_, bits)) => KnownType::Const(bits),
            Step::Primitive(Primitive::Move(_, src)) => reg(src),
            Step::Primitive(Primitive::Update(..)) | Step::Int32(..) => KnownType::Int32,
            Step::Primitive(Primitive::Binary(_, lhs, rhs, operation)) => match operation {
                Binary::And
                | Binary::Or
                | Binary::Xor
                | Binary::ShiftLeft
                | Binary::ShiftRight
                | Binary::UnsignedShiftRight => KnownType::Int32,
                Binary::Compare(_) => KnownType::Bool,
                Binary::Add => {
                    let (l, r) = (reg(lhs), reg(rhs));
                    if l.is_number() && r.is_number() {
                        if l.is_float() || r.is_float() {
                            KnownType::Float
                        } else {
                            KnownType::Number
                        }
                    } else {
                        KnownType::Any
                    }
                }
                Binary::Sub | Binary::Mul | Binary::Div => {
                    let (l, r) = (reg(lhs), reg(rhs));
                    if l.is_float() || r.is_float() {
                        KnownType::Float
                    } else {
                        KnownType::Number
                    }
                }
            },
            Step::Equal(..) | Step::Not(_) | Step::InstanceOf(..) => KnownType::Bool,
            Step::Negate(src) => {
                if reg(src).is_float() {
                    KnownType::Float
                } else {
                    KnownType::Number
                }
            }
            Step::FromAccumulator(_) => entry[ACCUMULATOR_LOCATION],
            Step::Pop(Some(_)) => entry[MAX_REGISTERS + op.depth - 1],
            Step::NewI32Array(_, _, (_, last_val)) => {
                // Writes both dst (Object) and tmp (Int32); be conservative
                // for the register unless distinguished by caller.
                let _ = last_val;
                KnownType::Any
            }
            _ => KnownType::Any,
        }
    }
}

impl Plan {
    /// Computes forward static [`KnownType`] information for every operation in
    /// the plan, propagating `input_types` from an inlined caller when present
    /// and respecting `opaque` OSR resume points.
    pub(super) fn value_types(
        &self,
        selected: &Selected,
        input_types: &[KnownType],
        opaque: &FxHashSet<u32>,
    ) -> ValueTypes {
        let len = self.operations.len();
        let mut entries = vec![[KnownType::Bottom; VALUE_LOCATIONS]; len];
        let index_of = |pc: u32| self.operations.binary_search_by_key(&pc, |op| op.pc).ok();
        let undefined = KnownType::Const(JsValue::undefined().jit_bits());
        let initial = [undefined; VALUE_LOCATIONS];
        let unknown = [KnownType::Any; VALUE_LOCATIONS];
        let mut pending = Vec::with_capacity(len);
        let mut queued = vec![false; len];
        let enter = |entries: &mut [[KnownType; VALUE_LOCATIONS]],
                     pending: &mut Vec<usize>,
                     queued: &mut [bool],
                     index: usize,
                     incoming: &[KnownType; VALUE_LOCATIONS]| {
            let mut changed = false;
            for (loc, &ty) in incoming.iter().enumerate() {
                let next = entries[index][loc].join(ty);
                if next != entries[index][loc] {
                    entries[index][loc] = next;
                    changed = true;
                }
            }
            if changed && !queued[index] {
                queued[index] = true;
                pending.push(index);
            }
        };
        if len > 0 {
            enter(&mut entries, &mut pending, &mut queued, 0, &initial);
        }
        for (index, op) in self.operations.iter().enumerate() {
            if opaque.contains(&op.pc) {
                enter(&mut entries, &mut pending, &mut queued, index, &unknown);
            }
        }
        let empty_opaque = FxHashSet::default();
        while let Some(index) = pending.pop() {
            queued[index] = false;
            let op = &self.operations[index];
            let mut state = entries[index];
            let reg = |r: RegisterOperand| u32::from(r) as usize;
            match op.step {
                Step::This(dst) => {
                    state[reg(dst)] = input_types.first().copied().unwrap_or(KnownType::Any);
                }
                Step::Argument(dst, arg) => {
                    state[reg(dst)] = if input_types.is_empty() {
                        KnownType::Any
                    } else {
                        input_types.get(arg + 2).copied().unwrap_or(undefined)
                    };
                }
                Step::Accumulator(src) => state[ACCUMULATOR_LOCATION] = state[reg(src)],
                Step::FromAccumulator(dst) => state[reg(dst)] = state[ACCUMULATOR_LOCATION],
                Step::Push(src) => state[MAX_REGISTERS + op.depth] = state[reg(src)],
                Step::Pop(Some(dst)) => state[reg(dst)] = state[MAX_REGISTERS + op.depth - 1],
                Step::EmptyObject(dst) | Step::NewArray(dst) => state[reg(dst)] = KnownType::Object,
                Step::NewI32Array(dst, _, (tmp, last_val)) => {
                    state[reg(dst)] = KnownType::Object;
                    state[reg(tmp)] = KnownType::Const(JsValue::new(last_val).jit_bits());
                }
                Step::Literal(dst, _) => state[reg(dst)] = KnownType::String,
                Step::TypeOf(val) => state[reg(val)] = KnownType::String,
                Step::InstanceOf(dst, _, _) | Step::Equal(dst, _, _, _, _) => {
                    state[reg(dst)] = KnownType::Bool;
                }
                Step::Not(val) => state[reg(val)] = KnownType::Bool,
                Step::Negate(val) => {
                    let t = state[reg(val)];
                    state[reg(val)] = if t.is_float() {
                        KnownType::Float
                    } else {
                        KnownType::Number
                    };
                }
                Step::Int32(dst, src) => {
                    let s = reg(src);
                    let d = reg(dst);
                    if s != d {
                        state[s] = state[s].refine_number();
                    }
                    state[d] = KnownType::Int32;
                }
                Step::Remainder(dst, lhs, rhs) => {
                    let (d, l, r) = (reg(dst), reg(lhs), reg(rhs));
                    if l != d {
                        state[l] = state[l].refine_number();
                    }
                    if r != d {
                        state[r] = state[r].refine_number();
                    }
                    state[d] = KnownType::Number;
                }
                Step::LoadIndexed(dst, obj, key) => {
                    let (d, o, k) = (reg(dst), reg(obj), reg(key));
                    if o != d {
                        state[o] = state[o].refine_object();
                    }
                    if k != d {
                        state[k] = state[k].refine_number();
                    }
                    state[d] = KnownType::Any;
                }
                Step::StoreIndexed(obj, key, _) => {
                    let (o, k) = (reg(obj), reg(key));
                    state[o] = state[o].refine_object();
                    state[k] = state[k].refine_number();
                }
                Step::Primitive(primitive) => match primitive {
                    Primitive::Constant(dst, bits) => state[reg(dst)] = KnownType::Const(bits),
                    Primitive::Move(dst, src) => state[reg(dst)] = state[reg(src)],
                    Primitive::Update(dst, src, _) => {
                        let (d, s) = (reg(dst), reg(src));
                        if s != d {
                            state[s] = state[s].refine_int32();
                        }
                        state[d] = KnownType::Int32;
                    }
                    Primitive::Binary(dst, lhs, rhs, operation) => {
                        let (d, l, r) = (reg(dst), reg(lhs), reg(rhs));
                        let (lt, rt) = (state[l], state[r]);
                        let res = match operation {
                            Binary::And
                            | Binary::Or
                            | Binary::Xor
                            | Binary::ShiftLeft
                            | Binary::ShiftRight
                            | Binary::UnsignedShiftRight => {
                                if l != d {
                                    state[l] = lt.refine_number();
                                }
                                if r != d {
                                    state[r] = rt.refine_number();
                                }
                                KnownType::Int32
                            }
                            Binary::Compare(_) => {
                                if l != d {
                                    state[l] = lt.refine_number();
                                }
                                if r != d {
                                    state[r] = rt.refine_number();
                                }
                                KnownType::Bool
                            }
                            Binary::Add => {
                                if lt.is_number() && rt.is_number() {
                                    if lt.is_float() || rt.is_float() {
                                        KnownType::Float
                                    } else {
                                        KnownType::Number
                                    }
                                } else {
                                    KnownType::Any
                                }
                            }
                            Binary::Sub | Binary::Mul | Binary::Div => {
                                if l != d {
                                    state[l] = lt.refine_number();
                                }
                                if r != d {
                                    state[r] = rt.refine_number();
                                }
                                if lt.is_float() || rt.is_float() {
                                    KnownType::Float
                                } else {
                                    KnownType::Number
                                }
                            }
                        };
                        state[d] = res;
                    }
                    Primitive::IntegerBranch(lhs, rhs, cc) => {
                        if cc != cranelift_codegen::ir::condcodes::IntCC::NotEqual {
                            let (l, r) = (reg(lhs), reg(rhs));
                            state[l] = state[l].refine_number();
                            state[r] = state[r].refine_number();
                        }
                    }
                    Primitive::BooleanBranch(..) | Primitive::NullishBranch(..) => {}
                },
                Step::Call(argc) => {
                    let first = op.depth - argc - 2;
                    let result_type = if let Some((_, kind)) = selected.intrinsics.get(&op.pc) {
                        match kind {
                            Intrinsic::ArrayPush => KnownType::Int32,
                            Intrinsic::Sqrt
                            | Intrinsic::Floor
                            | Intrinsic::Ceil
                            | Intrinsic::Trunc
                            | Intrinsic::Abs
                            | Intrinsic::Min
                            | Intrinsic::Max
                            | Intrinsic::MathRandom
                            | Intrinsic::MathPow
                            | Intrinsic::StringCharCodeAt => KnownType::Number,
                            Intrinsic::StringCharAt | Intrinsic::String => KnownType::String,
                            Intrinsic::ArrayPop => KnownType::Any,
                        }
                    } else if let Some(site) = selected.calls.get(&op.pc)
                        && !site.boundary
                        && !site.targets.is_empty()
                        && site.targets.iter().all(|c| matches!(c, Call::Inline(..)))
                    {
                        let call_inputs: Vec<KnownType> = if site.fn_call.is_some() {
                            let mut inputs = Vec::with_capacity(argc.saturating_sub(1) + 2);
                            if argc >= 1 {
                                inputs.push(state[MAX_REGISTERS + first + 2]);
                            } else {
                                inputs.push(KnownType::Const(JsValue::undefined().jit_bits()));
                            }
                            inputs.push(KnownType::Object);
                            if argc >= 2 {
                                for slot in (first + 3)..op.depth {
                                    inputs.push(state[MAX_REGISTERS + slot]);
                                }
                            }
                            inputs
                        } else {
                            (first..op.depth)
                                .map(|slot| state[MAX_REGISTERS + slot])
                                .collect()
                        };
                        let mut joined = KnownType::Bottom;
                        for target in &site.targets {
                            if let Call::Inline(callee, callee_selected) = target {
                                let sub = callee.plan.value_types(
                                    callee_selected,
                                    &call_inputs,
                                    &empty_opaque,
                                );
                                joined = joined.join(sub.return_type());
                            }
                        }
                        if joined == KnownType::Bottom {
                            KnownType::Any
                        } else {
                            joined
                        }
                    } else {
                        KnownType::Any
                    };
                    for slot in first..MAX_OPERANDS {
                        state[MAX_REGISTERS + slot] = KnownType::Any;
                    }
                    state[MAX_REGISTERS + first] = result_type;
                    state[ACCUMULATOR_LOCATION] = KnownType::Any;
                }
                Step::Construct(argc) => {
                    let first = op.depth - argc - 2;
                    for slot in first..MAX_OPERANDS {
                        state[MAX_REGISTERS + slot] = KnownType::Any;
                    }
                    state[MAX_REGISTERS + first] = KnownType::Object;
                    state[ACCUMULATOR_LOCATION] = KnownType::Any;
                }
                _ => {
                    let mut writes = op.writes;
                    while writes != 0 {
                        let location = writes.trailing_zeros() as usize;
                        writes &= writes - 1;
                        state[location] = KnownType::Any;
                    }
                }
            }
            let fallthrough = op.step.falls_through().then_some(op.next);
            for successor in op.target.into_iter().chain(fallthrough) {
                if let Some(successor) = index_of(successor) {
                    enter(&mut entries, &mut pending, &mut queued, successor, &state);
                }
            }
        }
        let mut return_type = KnownType::Bottom;
        for (index, op) in self.operations.iter().enumerate() {
            if matches!(op.step, Step::Return) {
                return_type = return_type.join(entries[index][ACCUMULATOR_LOCATION]);
            }
        }
        if return_type == KnownType::Bottom {
            return_type = KnownType::Any;
        }
        for entry in &mut entries {
            for ty in entry.iter_mut() {
                if *ty == KnownType::Bottom {
                    *ty = KnownType::Any;
                }
            }
        }
        ValueTypes {
            entries,
            return_type,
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
    boundary: bool,
    fn_call: Option<u64>,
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
    String,
}

impl Intrinsic {
    /// The built-in that a callee is, when it takes `arguments` arguments.
    pub(super) fn of(callee: &JsValue, arguments: usize) -> Option<Self> {
        use crate::builtins::{array::Array, math::Math, string::String as JsStringBuiltin};
        let object = callee.as_object_borrowed()?;
        let native = object.downcast_ref::<NativeFunctionObject>()?;
        let candidates: [(NativeFunctionPointer, Self); 14] = [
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
            (
                <JsStringBuiltin as BuiltInConstructor>::constructor,
                Self::String,
            ),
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

enum ConstructKind {
    Direct,
    #[cfg(not(feature = "trace"))]
    ApplyForward {
        wrapper: JsObject,
        wrapper_code: Gc<CodeBlock>,
        forward: ReceiverApplyForward,
    },
}

struct OrdinaryConstructSite {
    kind: ConstructKind,
    target: Call,
    returns_result: bool,
    pure: bool,
}

enum ConstructSite {
    Array { callee_bits: u64 },
    Ordinary(Box<OrdinaryConstructSite>),
}

#[derive(Finalize, Trace)]
struct DirectConstructFastCache {
    #[unsafe_ignore_trace]
    ctor_shape_addr: usize,
    _ctor_shape: SharedShape,
    #[unsafe_ignore_trace]
    proto_slot_index: usize,
    #[unsafe_ignore_trace]
    expected_proto_bits: u64,
    _expected_proto: JsObject,
    instance_shape: Shape,
}

#[derive(Default)]
pub(super) struct DirectConstructMeta {
    fast_cache: OnceCell<DirectConstructFastCache>,
}

impl Finalize for DirectConstructMeta {}

// SAFETY: `fast_cache` is traced if initialized.
unsafe impl Trace for DirectConstructMeta {
    boa_gc::custom_trace!(this, mark, {
        if let Some(cache) = this.fast_cache.get() {
            mark(cache);
        }
    });
}

#[derive(Finalize, Trace)]
struct DirectInitConstructFastCache {
    #[unsafe_ignore_trace]
    ctor_shape_addr: usize,
    _ctor_shape: SharedShape,
    #[unsafe_ignore_trace]
    proto_slot_index: usize,
    #[unsafe_ignore_trace]
    expected_proto_bits: u64,
    _expected_proto: JsObject,
    final_shape: Shape,
    #[unsafe_ignore_trace]
    chain_cell: Rc<ChainCell>,
}

pub(super) struct DirectInitConstructMeta {
    keys: Box<[PropertyKey]>,
    fast_cache: OnceCell<DirectInitConstructFastCache>,
}

impl Finalize for DirectInitConstructMeta {}

// SAFETY: `keys` contains no GC pointers; `fast_cache` is traced if initialized.
unsafe impl Trace for DirectInitConstructMeta {
    boa_gc::custom_trace!(this, mark, {
        if let Some(cache) = this.fast_cache.get() {
            mark(cache);
        }
    });
}

impl DirectInitConstructMeta {
    fn new(keys: Box<[PropertyKey]>) -> Self {
        Self {
            keys,
            fast_cache: OnceCell::new(),
        }
    }
}

#[cfg(not(feature = "trace"))]
#[derive(Finalize, Trace)]
struct ApplyForwardFastCache {
    #[unsafe_ignore_trace]
    wrapper_shape_addr: usize,
    _wrapper_shape: SharedShape,
    #[unsafe_ignore_trace]
    proto_slot_index: usize,
    #[unsafe_ignore_trace]
    expected_proto_bits: u64,
    expected_proto: JsObject,
    #[unsafe_ignore_trace]
    proto_chain: Rc<ChainCell>,
    instance_shape: Shape,
    #[unsafe_ignore_trace]
    target_slot_index: usize,
    #[unsafe_ignore_trace]
    expected_target_bits: u64,
    expected_target: JsValue,
    #[unsafe_ignore_trace]
    target_shape_addr: usize,
    _target_shape: SharedShape,
    expected_fn_proto: JsObject,
    #[unsafe_ignore_trace]
    fn_proto_chain: Rc<ChainCell>,
    #[unsafe_ignore_trace]
    apply_slot_index: usize,
    #[unsafe_ignore_trace]
    expected_apply_bits: u64,
    _expected_apply: JsValue,
}

#[cfg(not(feature = "trace"))]
pub(super) struct ApplyForwardConstructMeta {
    wrapper: JsObject,
    wrapper_code: Gc<CodeBlock>,
    target_ic: usize,
    apply_ic: usize,
    expected_target_key: Key,
    expected_target_bits: Option<u64>,
    fast_cache: OnceCell<ApplyForwardFastCache>,
}

#[cfg(not(feature = "trace"))]
impl Finalize for ApplyForwardConstructMeta {}

// SAFETY: all GC-managed fields (`wrapper`, `wrapper_code`, and initialized `fast_cache`) are traced.
#[cfg(not(feature = "trace"))]
unsafe impl Trace for ApplyForwardConstructMeta {
    boa_gc::custom_trace!(this, mark, {
        mark(&this.wrapper);
        mark(&this.wrapper_code);
        if let Some(cache) = this.fast_cache.get() {
            mark(cache);
        }
    });
}

#[cfg(not(feature = "trace"))]
impl ApplyForwardConstructMeta {
    fn new(
        wrapper: JsObject,
        wrapper_code: Gc<CodeBlock>,
        forward: ReceiverApplyForward,
        expected_target_key: Key,
        expected_target_bits: Option<u64>,
    ) -> Self {
        Self {
            wrapper,
            wrapper_code,
            target_ic: forward.target_ic,
            apply_ic: forward.apply_ic,
            expected_target_key,
            expected_target_bits,
            fast_cache: OnceCell::new(),
        }
    }
}

#[cfg(not(feature = "trace"))]
#[derive(Finalize, Trace)]
struct ApplyForwardInitFastCache {
    #[unsafe_ignore_trace]
    wrapper_shape_addr: usize,
    _wrapper_shape: SharedShape,
    #[unsafe_ignore_trace]
    proto_slot_index: usize,
    #[unsafe_ignore_trace]
    expected_proto_bits: u64,
    expected_proto: JsObject,
    #[unsafe_ignore_trace]
    chain_cell: Rc<ChainCell>,
    final_shape: Shape,
    #[unsafe_ignore_trace]
    target_slot_index: usize,
    #[unsafe_ignore_trace]
    expected_target_bits: u64,
    expected_target: JsValue,
    #[unsafe_ignore_trace]
    target_shape_addr: usize,
    _target_shape: SharedShape,
    expected_fn_proto: JsObject,
    #[unsafe_ignore_trace]
    fn_proto_chain: Rc<ChainCell>,
    #[unsafe_ignore_trace]
    apply_slot_index: usize,
    #[unsafe_ignore_trace]
    expected_apply_bits: u64,
    _expected_apply: JsValue,
}

#[cfg(not(feature = "trace"))]
pub(super) struct ApplyForwardInitConstructMeta {
    wrapper: JsObject,
    wrapper_code: Gc<CodeBlock>,
    target_ic: usize,
    apply_ic: usize,
    expected_target_key: Key,
    expected_target_bits: Option<u64>,
    keys: Box<[PropertyKey]>,
    fast_cache: OnceCell<ApplyForwardInitFastCache>,
}

#[cfg(not(feature = "trace"))]
impl Finalize for ApplyForwardInitConstructMeta {}

// SAFETY: all GC-managed fields (`wrapper`, `wrapper_code`, and initialized `fast_cache`) are traced.
#[cfg(not(feature = "trace"))]
unsafe impl Trace for ApplyForwardInitConstructMeta {
    boa_gc::custom_trace!(this, mark, {
        mark(&this.wrapper);
        mark(&this.wrapper_code);
        if let Some(cache) = this.fast_cache.get() {
            mark(cache);
        }
    });
}

#[cfg(not(feature = "trace"))]
impl ApplyForwardInitConstructMeta {
    fn new(
        wrapper: JsObject,
        wrapper_code: Gc<CodeBlock>,
        forward: ReceiverApplyForward,
        expected_target_key: Key,
        expected_target_bits: Option<u64>,
        keys: Box<[PropertyKey]>,
    ) -> Self {
        Self {
            wrapper,
            wrapper_code,
            target_ic: forward.target_ic,
            apply_ic: forward.apply_ic,
            expected_target_key,
            expected_target_bits,
            keys,
            fast_cache: OnceCell::new(),
        }
    }
}

#[allow(clippy::struct_excessive_bools)]
pub(super) struct Selected {
    calls: FxHashMap<u32, CallSite>,
    boundary_calls: FxHashSet<u32>,
    constructs: FxHashMap<u32, ConstructSite>,
    /// Calls that optimized code replaces by the built-in function that the
    /// site called, with the word of that function for the identity guard.
    intrinsics: FxHashMap<u32, (u64, Intrinsic)>,
    depth: usize,
    stack: usize,
    frame_stack: usize,
    recursive: bool,
    has_self_recursion: bool,
    materializes: bool,
    pure_constructor: bool,
}

impl Selected {
    fn retains_frame(&self, plan: &Plan) -> bool {
        self.materializes
            && plan
                .operations
                .iter()
                .filter(|op| match op.step {
                    Step::Construct(_) => !self.constructs.contains_key(&op.pc),
                    Step::Call(_) => {
                        self.boundary_calls.contains(&op.pc)
                            || self.calls.get(&op.pc).is_some_and(|site| site.boundary)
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
    let mut visited = vec![function.key];
    let mut remaining_budget =
        MAX_EXPANDED_BYTECODES.saturating_sub(function.plan.operations.len());
    let caller_refreshing = tier
        .functions
        .get(&function.key)
        .and_then(Option::as_ref)
        .is_some_and(|caller| caller.versions > 0);
    collect_dependencies(
        tier,
        function,
        nested,
        caller_refreshing,
        0,
        &mut visited,
        &mut remaining_budget,
        &mut dependencies,
    );
    dependencies
}

#[allow(clippy::too_many_arguments)]
fn collect_dependencies(
    tier: &Tier,
    function: &Function,
    nested: bool,
    caller_refreshing: bool,
    depth: usize,
    visited: &mut Vec<Key>,
    remaining_budget: &mut usize,
    dependencies: &mut Vec<Gc<Function>>,
) {
    for op in &function.plan.operations {
        match op.step {
            Step::Call(argc) => {
                let Some((targets, call_argc)) =
                    (match tier.sites.get(&(function.code().debug_id, op.pc)) {
                        Some(Feedback::Targets(targets)) => Some((targets, argc)),
                        _ => match tier.fn_call_sites.get(&(function.code().debug_id, op.pc)) {
                            Some((_, Feedback::Targets(targets))) => {
                                Some((targets, argc.saturating_sub(1)))
                            }
                            _ => None,
                        },
                    })
                else {
                    continue;
                };
                for key in targets {
                    if *key == function.key || visited.contains(key) {
                        continue;
                    }
                    let Some(Some(candidate)) = tier.functions.get(key) else {
                        continue;
                    };
                    if !nested
                        && !caller_refreshing
                        && targets.len() < 2
                        && !candidate.dependency_refresh
                        && candidate.calls < tier.threshold / 2
                    {
                        continue;
                    }
                    let callee = &candidate.function;
                    if key.arguments != call_argc
                        || !callee.same_origin(&function.realm, function.runnable.as_ref())
                    {
                        continue;
                    }
                    let callee_ops = callee.plan.operations.len();
                    let estimated_cost = callee_ops
                        + if callee.plan.has_nested_calls {
                            MAX_INLINE_BYTECODES
                        } else {
                            0
                        };
                    let callee_is_recursive = callee.plan.operations.iter().any(|callee_op| {
                        matches!(callee_op.step, Step::Call(_))
                            && (matches!(
                                tier.sites.get(&(callee.code().debug_id, callee_op.pc)),
                                Some(Feedback::Targets(callee_targets))
                                    if callee_targets.contains(key)
                                        || callee_targets.iter().any(|t| visited.contains(t))
                            ) || matches!(
                                tier.fn_call_sites.get(&(callee.code().debug_id, callee_op.pc)),
                                Some((_, Feedback::Targets(callee_targets)))
                                    if callee_targets.contains(key)
                                        || callee_targets.iter().any(|t| visited.contains(t))
                            ))
                    });
                    let inlineable = tier.can_inline_callee(candidate);
                    let exceeds_inline_budget =
                        callee_is_recursive || estimated_cost > *remaining_budget;
                    if inlineable && !callee_is_recursive {
                        *remaining_budget = remaining_budget.saturating_sub(estimated_cost);
                    }
                    if !inlineable
                        || exceeds_inline_budget
                        || depth >= MAX_INLINE_DEPTH
                        || candidate.dependency_refresh
                    {
                        if !dependencies
                            .iter()
                            .any(|existing| Gc::ptr_eq(existing, callee))
                        {
                            dependencies.push(Gc::clone(callee));
                        }
                    } else {
                        visited.push(*key);
                        collect_dependencies(
                            tier,
                            callee,
                            nested,
                            caller_refreshing,
                            depth + 1,
                            visited,
                            remaining_budget,
                            dependencies,
                        );
                        visited.pop();
                    }
                }
            }
            Step::Construct(argc) => {
                let Some(ConstructFeedback::Target(target)) =
                    tier.construct_sites.get(&(function.code().debug_id, op.pc))
                else {
                    continue;
                };
                let Some(key) = target.target_key() else {
                    continue;
                };
                if key == function.key || key.arguments != argc || visited.contains(&key) {
                    continue;
                }
                let Some(Some(candidate)) = tier.functions.get(&key) else {
                    continue;
                };
                let callee = &candidate.function;
                let is_direct = matches!(target, ConstructTarget::Direct { .. });
                let is_pure_candidate = callee.plan.is_pure_constructor_candidate();
                if (!is_pure_candidate && !is_direct)
                    || (is_direct && !callee.code().has_prototype_property())
                    || !callee.same_origin(&function.realm, function.runnable.as_ref())
                    || tier.has_unresolved_construct(callee)
                {
                    continue;
                }
                if !is_pure_candidate
                    && (tier.has_boundary_call(callee)
                        || candidate.target.materializes.get()
                        || candidate
                            .artifact
                            .as_ref()
                            .is_some_and(|artifact| artifact.may_materialize()))
                {
                    continue;
                }
                let callee_ops = callee.plan.operations.len();
                let staged_cost = if is_pure_candidate && callee.plan.final_shape_init.is_some() {
                    callee_ops.min(8)
                } else {
                    callee_ops
                };
                let may_exceed_inline_budget =
                    staged_cost > *remaining_budget || callee.plan.pure_constructor_with_construct;
                let inlineable = tier.can_inline_callee(candidate);
                if inlineable && staged_cost <= *remaining_budget {
                    *remaining_budget = remaining_budget.saturating_sub(staged_cost);
                }
                if !inlineable
                    || may_exceed_inline_budget
                    || depth >= MAX_INLINE_DEPTH
                    || nested
                    || caller_refreshing
                    || function.plan.has_loop_count
                    || candidate.dependency_refresh
                {
                    if !dependencies
                        .iter()
                        .any(|existing| Gc::ptr_eq(existing, callee))
                    {
                        dependencies.push(Gc::clone(callee));
                    }
                } else if !is_pure_candidate {
                    visited.push(key);
                    collect_dependencies(
                        tier,
                        callee,
                        nested,
                        caller_refreshing,
                        depth + 1,
                        visited,
                        remaining_budget,
                        dependencies,
                    );
                    visited.pop();
                }
            }
            _ => {}
        }
    }
}

fn constructs_final_shape_init(tier: &Tier, function: &Function) -> bool {
    if !function.plan.mono_inlineable() || tier.has_unresolved_construct(function) {
        return false;
    }
    let code_id = function.code().debug_id;
    function.plan.construct_sites().any(|(pc, argc)| {
        let Some(ConstructFeedback::Target(target)) = tier.construct_sites.get(&(code_id, pc))
        else {
            return false;
        };
        let Some(key) = target.target_key() else {
            return false;
        };
        if key.arguments != argc {
            return false;
        }
        let Some(Some(candidate)) = tier.functions.get(&key) else {
            return false;
        };
        let ctor = &candidate.function;
        if !ctor.plan.is_pure_constructor_candidate() {
            return false;
        }
        let returns_result = match target {
            ConstructTarget::Direct { .. } => true,
            #[cfg(not(feature = "trace"))]
            ConstructTarget::ApplyForward { forward, .. } => forward.returns_result,
            ConstructTarget::Array { .. } => return false,
        };
        ctor.plan
            .final_shape_init
            .as_ref()
            .is_some_and(|init| !returns_result || init.returns_non_object)
    })
}

pub(super) fn select(tier: &Tier, function: &Gc<Function>, compiling: &[Key]) -> Option<Selected> {
    let mut ancestors = vec![function.key];
    let caller_code = function.code().debug_id;
    let has_virtual_call = function.plan.operations.iter().any(|op| {
        matches!(op.step, Step::Call(_))
            && matches!(
                tier.sites.get(&(caller_code, op.pc)),
                Some(Feedback::Targets(targets))
                    if targets.len() == 1
                        && tier
                            .functions
                            .get(&targets[0])
                            .and_then(Option::as_ref)
                            .is_some_and(|entry| constructs_final_shape_init(tier, &entry.function))
            )
    });
    let mut budget = if has_virtual_call {
        MAX_EXPANDED_BYTECODES.max(function.plan.operations.len() + LARGE_FUNCTION_INLINE_BUDGET)
    } else {
        MAX_EXPANDED_BYTECODES.max(function.plan.operations.len())
    };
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
        boundary_calls: FxHashSet::default(),
        constructs: FxHashMap::default(),
        intrinsics: FxHashMap::default(),
        depth: 1,
        stack: registers + function.plan.stack,
        frame_stack: function.frame_stack(),
        recursive: false,
        has_self_recursion: false,
        materializes: false,
        pure_constructor: false,
    };
    if function
        .plan
        .loops
        .iter()
        .any(super::loops::Site::has_calls)
    {
        selected.depth = selected.depth.max(2);
        selected.stack = selected
            .stack
            .max(registers + function.plan.stack + MAX_FRAME_STACK);
        selected.frame_stack = selected.frame_stack.max(MAX_FRAME_STACK);
    }
    let mut all_constructs_pure = true;
    for op in &function.plan.operations {
        match op.step {
            Step::Construct(argc) => {
                type ResolvedConstruct = (ConstructSite, usize, usize, usize, bool, bool, bool);
                let resolved = (|| -> Option<ResolvedConstruct> {
                    let ConstructFeedback::Target(feedback) = tier
                        .construct_sites
                        .get(&(function.code().debug_id, op.pc))?
                    else {
                        return None;
                    };
                    if let ConstructTarget::Array {
                        callee,
                        argc: target_argc,
                    } = feedback
                    {
                        if *target_argc != argc {
                            return None;
                        }
                        return Some((
                            ConstructSite::Array {
                                callee_bits: JsValue::from(callee.clone()).jit_bits(),
                            },
                            0,
                            0,
                            0,
                            false,
                            false,
                            true,
                        ));
                    }
                    let key = feedback.target_key()?;
                    if key.arguments != argc || key == root {
                        return None;
                    }
                    let is_ancestor = ancestors
                        .iter()
                        .any(|ancestor| ancestor.code == key.code && ancestor.realm == key.realm);
                    if is_ancestor {
                        return None;
                    }
                    let candidate = tier.functions.get(&key)?.as_ref()?;
                    let callee = &candidate.function;
                    let is_direct = matches!(feedback, ConstructTarget::Direct { .. });
                    let is_pure_candidate = callee.plan.is_pure_constructor_candidate();
                    if (!is_pure_candidate && !is_direct)
                        || !callee.same_origin(&function.realm, function.runnable.as_ref())
                    {
                        return None;
                    }
                    let (kind, returns_result) = match feedback {
                        ConstructTarget::Direct { .. } => {
                            if !callee.code().has_prototype_property() {
                                return None;
                            }
                            (ConstructKind::Direct, true)
                        }
                        #[cfg(not(feature = "trace"))]
                        ConstructTarget::ApplyForward {
                            wrapper,
                            wrapper_code,
                            forward,
                            ..
                        } => (
                            ConstructKind::ApplyForward {
                                wrapper: wrapper.clone(),
                                wrapper_code: wrapper_code.clone(),
                                forward: *forward,
                            },
                            forward.returns_result,
                        ),
                        ConstructTarget::Array { .. } => unreachable!("handled above"),
                    };
                    let is_staged_init = is_pure_candidate
                        && callee
                            .plan
                            .final_shape_init
                            .as_ref()
                            .is_some_and(|init| !returns_result || init.returns_non_object);
                    let inline = if ((ancestors.len() <= MAX_INLINE_DEPTH
                        && callee.plan.inlineable())
                        || (is_staged_init && ancestors.len() <= MAX_INLINE_DEPTH + 1))
                        && !compiling.contains(&key)
                    {
                        ancestors.push(key);
                        let mut inline_budget = if is_staged_init {
                            (*budget).max(callee.plan.operations.len())
                        } else {
                            *budget
                        };
                        let result =
                            choose(tier, root, callee, compiling, ancestors, &mut inline_budget)
                                .filter(|inline| {
                                    !inline.materializes && (is_direct || inline.pure_constructor)
                                });
                        ancestors.pop();
                        result.inspect(|_| {
                            if is_staged_init {
                                *budget =
                                    budget.saturating_sub(callee.plan.operations.len().min(8));
                            } else {
                                *budget = inline_budget;
                            }
                        })
                    } else {
                        None
                    };
                    let (target, depth, stack, frame_stack, recursive, has_self_recursion, pure) =
                        if let Some(inline) = inline {
                            let (depth, stack, frame_stack, recursive, has_self_recursion, pure) = (
                                inline.depth,
                                inline.stack,
                                inline.frame_stack,
                                inline.recursive,
                                inline.has_self_recursion,
                                inline.pure_constructor,
                            );
                            (
                                Call::Inline(Gc::clone(callee), Box::new(inline)),
                                depth,
                                stack,
                                frame_stack,
                                recursive,
                                has_self_recursion,
                                pure,
                            )
                        } else if let Some(artifact) = &candidate.artifact
                            && artifact.enabled.get() != 0
                            && !artifact.may_materialize()
                            && (is_direct || artifact.pure_constructor)
                        {
                            (
                                Call::Native(
                                    Gc::clone(callee),
                                    Rc::clone(&candidate.target),
                                    false,
                                ),
                                artifact.depth,
                                artifact.stack,
                                artifact.frame_stack,
                                artifact.recursive,
                                false,
                                artifact.pure_constructor,
                            )
                        } else if is_direct
                            && compiling.contains(&key)
                            && !tier.has_boundary_call(callee)
                            && !tier.has_unresolved_construct(callee)
                            && !candidate.target.materializes.get()
                        {
                            (
                                Call::Native(
                                    Gc::clone(callee),
                                    Rc::clone(&candidate.target),
                                    false,
                                ),
                                1,
                                callee.frame_stack(),
                                callee.frame_stack(),
                                true,
                                false,
                                false,
                            )
                        } else {
                            return None;
                        };
                    if !recursive && depth >= MAX_FRAMES {
                        return None;
                    }
                    Some((
                        ConstructSite::Ordinary(Box::new(OrdinaryConstructSite {
                            kind,
                            target,
                            returns_result,
                            pure,
                        })),
                        depth,
                        stack,
                        frame_stack,
                        recursive,
                        has_self_recursion,
                        pure,
                    ))
                })();
                if let Some((
                    site,
                    depth,
                    stack,
                    frame_stack,
                    recursive,
                    has_self_recursion,
                    pure,
                )) = resolved
                {
                    if !pure {
                        all_constructs_pure = false;
                    }
                    selected.depth = selected.depth.max(1 + depth);
                    selected.stack = selected.stack.max(registers + op.depth + stack);
                    selected.frame_stack = selected.frame_stack.max(frame_stack);
                    selected.recursive |= recursive;
                    selected.has_self_recursion |= has_self_recursion;
                    selected.constructs.insert(op.pc, site);
                } else {
                    all_constructs_pure = false;
                    let boundary = tier
                        .boundary_calls
                        .contains(&(function.code().debug_id, op.pc))
                        || matches!(
                            tier.construct_sites.get(&(function.code().debug_id, op.pc)),
                            Some(ConstructFeedback::Polymorphic)
                        );
                    if boundary {
                        selected.materializes = true;
                        selected.boundary_calls.insert(op.pc);
                    }
                }
            }
            Step::Call(argc) => {
                if let Some((callee, kind)) =
                    tier.intrinsics.get(&(function.code().debug_id, op.pc))
                    && kind.arguments() == argc
                {
                    selected
                        .intrinsics
                        .insert(op.pc, (callee.jit_bits(), *kind));
                    continue;
                }
                let boundary = tier
                    .boundary_calls
                    .contains(&(function.code().debug_id, op.pc));
                if boundary {
                    selected.materializes = true;
                }
                let Some((fn_call, targets, call_argc)) =
                    (match tier.sites.get(&(function.code().debug_id, op.pc)) {
                        Some(Feedback::Targets(targets)) => Some((None, targets, argc)),
                        _ => match tier.fn_call_sites.get(&(function.code().debug_id, op.pc)) {
                            Some((fn_call_val, Feedback::Targets(targets))) => Some((
                                Some(fn_call_val.jit_bits()),
                                targets,
                                argc.saturating_sub(1),
                            )),
                            _ => None,
                        },
                    })
                else {
                    if boundary {
                        selected.boundary_calls.insert(op.pc);
                    }
                    continue;
                };
                let mut calls = Vec::with_capacity(targets.len());
                for &key in targets {
                    if call_argc != key.arguments {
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
                            let callee_materializes = tier.has_unresolved_construct(callee)
                                || candidate.target.materializes.get();
                            selected.recursive = true;
                            selected.materializes |= callee_materializes;
                            selected.frame_stack = selected.frame_stack.max(callee.frame_stack());
                            calls.push(Call::Native(
                                Gc::clone(callee),
                                Rc::clone(&candidate.target),
                                callee_materializes,
                            ));
                        } else if ancestors.len() > 1 {
                            return None;
                        }
                        continue;
                    }
                    let mono_inlineable = targets.len() == 1
                        && fn_call.is_none()
                        && constructs_final_shape_init(tier, callee);
                    let inline = if ancestors.len() <= MAX_INLINE_DEPTH
                        && (callee.plan.inlineable() || mono_inlineable)
                        && !compiling.contains(&key)
                    {
                        ancestors.push(key);
                        let mut inline_budget = *budget;
                        let result =
                            choose(tier, root, callee, compiling, ancestors, &mut inline_budget)
                                .filter(|inline| !inline.materializes);
                        ancestors.pop();
                        result.inspect(|_| *budget = inline_budget)
                    } else {
                        None
                    };
                    let (
                        call,
                        depth,
                        stack,
                        frame_stack,
                        recursive,
                        has_self_recursion,
                        materializes,
                    ) = if let Some(inline) = inline {
                        let (
                            depth,
                            stack,
                            frame_stack,
                            recursive,
                            has_self_recursion,
                            materializes,
                        ) = (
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
                        let callee_materializes = tier.has_unresolved_construct(callee)
                            || candidate.target.materializes.get();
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
                    let method = if fn_call.is_some() {
                        None
                    } else {
                        function.plan.methods.get(&op.pc).copied().filter(|method| {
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
                                        Key::from_value(&slot.value, call_argc)
                                            == Some(target.function().key)
                                    })
                                })
                                .take(2)
                                .count()
                                == 2
                        })
                    };
                    selected.calls.insert(
                        op.pc,
                        CallSite {
                            targets: calls,
                            method,
                            boundary,
                            fn_call,
                        },
                    );
                } else if boundary {
                    selected.boundary_calls.insert(op.pc);
                }
            }
            _ => {}
        }
    }
    if function
        .plan
        .has_unresolved_construct_in_a_loop(&selected.constructs)
    {
        return None;
    }
    selected.pure_constructor = function.plan.pure_constructor
        || (function.plan.pure_constructor_with_construct
            && !selected.materializes
            && all_constructs_pure);
    Some(selected)
}

extern "C" fn read(
    activation: *mut Activation,
    function: *const Function,
    index: usize,
    receiver: *const JsValue,
) -> *const JsValue {
    // SAFETY: the generated guard provides a live owner and rooted metadata.
    let object_ref = unsafe {
        let Some(value) = receiver.as_ref() else {
            return ptr::null();
        };
        if let Some(object) = value.as_object_borrowed() {
            if !object.uses_ordinary_named_reads() {
                return ptr::null();
            }
            let result = {
                let Ok(borrowed) = object.try_borrow() else {
                    return ptr::null();
                };
                let ic = &(&*function).code().ic[index];
                let found = ic.read_data_deep(&borrowed);
                if found.is_some() {
                    ic.refresh_native_caches(&borrowed);
                }
                found
            };
            if let Some(value) = result {
                return (&*activation).roots.push(value);
            }
            object
        } else if let Some(string) = value.as_string_borrowed() {
            let ic = &(&*function).code().ic[index];
            let result = if ic.name == StaticJsStrings::LENGTH {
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
                if !prototype.is::<JsString>() && !prototype.uses_ordinary_named_reads() {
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
            };
            return result.map_or(ptr::null(), |value| (&*activation).roots.push(value));
        } else {
            return ptr::null();
        }
    };
    #[cfg(not(feature = "trace"))]
    {
        if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
            return ptr::null();
        }
        let ic = unsafe { &(&*function).code().ic[index] };
        let result = with_roots(unsafe { &(*activation).objects }, || {
            read_data_through_chain(&object_ref, ic)
        });
        result.map_or(ptr::null(), |value| unsafe {
            (&*activation).roots.push(value)
        })
    }
    #[cfg(feature = "trace")]
    {
        let _ = object_ref;
        ptr::null()
    }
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
            u8::from(
                obj_mut
                    .properties_mut()
                    .try_insert_default_named(&key, &value),
            )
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

/// The final shape of one object literal, built on first use.
pub(super) struct ObjectLiteralMeta {
    keys: Box<[PropertyKey]>,
    shape: OnceCell<Shape>,
}

impl Finalize for ObjectLiteralMeta {}

// SAFETY: `keys` contains no GC pointers; `shape` is traced if initialized.
unsafe impl Trace for ObjectLiteralMeta {
    boa_gc::custom_trace!(this, mark, {
        if let Some(shape) = this.shape.get() {
            mark(shape);
        }
    });
}

impl ObjectLiteralMeta {
    pub(super) fn new(keys: Box<[PropertyKey]>) -> Self {
        Self {
            keys,
            shape: OnceCell::new(),
        }
    }
}

/// Creates the object of a literal in its final shape, with every property
/// set to `undefined`.
extern "C" fn new_object_literal(
    activation: *mut Activation,
    function: *const Function,
    meta: *const ObjectLiteralMeta,
) -> *const JsValue {
    // SAFETY: activation, function metadata and the boxed literal metadata
    // stay live for the native call.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let meta = unsafe { &*meta };
    let object = with_roots(unsafe { &(*activation).objects }, || {
        let shape = if let Some(shape) = meta.shape.get() {
            shape.clone()
        } else {
            let empty = unsafe { &*function }
                .realm
                .intrinsics()
                .templates()
                .ordinary_object()
                .create(OrdinaryObject, Vec::default());
            let base = empty.try_borrow().ok()?.shape().clone();
            let shape = build_final_shape(&base, &meta.keys)?;
            drop(meta.shape.set(shape.clone()));
            shape
        };
        let storage = ObjectStorage::from_values(meta.keys.iter().map(|_| JsValue::undefined()));
        Some(JsObject::from_shape_storage_and_data(shape, storage, OrdinaryObject).upcast())
    });
    let Some(object) = object else {
        return ptr::null();
    };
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
            u8::from(
                obj_mut
                    .properties_mut()
                    .try_insert_default_named(&key, &value),
            )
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

extern "C" fn new_i32_array(
    activation: *mut Activation,
    function: *const Function,
    values: *const i32,
    len: usize,
) -> *const JsValue {
    // SAFETY: activation, function metadata, and static i32 slice stay live.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let slice = unsafe { std::slice::from_raw_parts(values, len) };
    let array = with_roots(unsafe { &(*activation).objects }, || {
        let dense: ThinVec<i32> = slice.iter().copied().collect();
        let array = unsafe { &*function }
            .realm
            .intrinsics()
            .templates()
            .array()
            .create(Array, [JsValue::new(slice.len() as u32)]);
        array.borrow_mut().properties_mut().indexed_properties = IndexedProperties::DenseI32(dense);
        array
    });
    unsafe { (&*activation).roots.push(JsValue::from(array)) }
}

extern "C" fn new_array_one(
    activation: *mut Activation,
    function: *const Function,
    bits: u64,
    owner: *const JsValue,
) -> *const JsValue {
    // SAFETY: activation, function metadata, and non-null owner stay live for the native call.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let primitive;
    let arg = if let Some(owner) = unsafe { owner.as_ref() } {
        owner
    } else {
        primitive = unsafe { JsValue::from_jit_primitive(bits) };
        &primitive
    };
    let array = if let Some(number) = arg.as_number() {
        let len = number as u32;
        #[allow(clippy::float_cmp)]
        if f64::from(len) != number {
            return ptr::null();
        }
        with_roots(unsafe { &(*activation).objects }, || {
            unsafe { &*function }
                .realm
                .intrinsics()
                .templates()
                .array()
                .create(Array, [JsValue::new(len)])
        })
    } else {
        let array = with_roots(unsafe { &(*activation).objects }, || {
            unsafe { &*function }
                .realm
                .intrinsics()
                .templates()
                .array()
                .create(Array, [JsValue::new(1)])
        });
        let pushed = array
            .borrow_mut()
            .properties_mut()
            .indexed_properties
            .push_dense(arg);
        debug_assert!(pushed);
        array
    };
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
    let Some(len) = object
        .properties()
        .storage
        .first()
        .and_then(JsValue::as_i32)
    else {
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

extern "C" fn to_string_primitive(
    activation: *mut Activation,
    bits: u64,
    owner: *const JsValue,
) -> *const JsValue {
    // SAFETY: a non-null owner stays live for the activation; a null owner holds
    // a valid non-owning primitive.
    if let Some(value) = unsafe { owner.as_ref() } {
        return if value.is_string() {
            owner
        } else {
            ptr::null()
        };
    }
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let primitive = unsafe { JsValue::from_jit_primitive(bits) };
    let string = match primitive.variant() {
        JsVariant::Integer32(integer) => JsString::from(integer),
        JsVariant::Float64(rational) => JsString::from(rational),
        JsVariant::Boolean(true) => js_string!("true"),
        JsVariant::Boolean(false) => js_string!("false"),
        JsVariant::Null => js_string!("null"),
        JsVariant::Undefined => js_string!("undefined"),
        _ => return ptr::null(),
    };
    unsafe { (&*activation).roots.push(JsValue::from(string)) }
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

pub(super) extern "C" fn binding_env_poison_flag(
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
        let ic = &function.code().ic[cache];
        let fast = global
            .try_borrow()
            .ok()
            .and_then(|object| ic.read_data(&object));
        match fast {
            Some(value) => Some(value),
            None => {
                #[cfg(not(feature = "trace"))]
                {
                    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
                        return ptr::null();
                    }
                    with_roots(unsafe { &(*activation).objects }, || {
                        read_data_through_chain(global, ic)
                    })
                }
                #[cfg(feature = "trace")]
                {
                    None
                }
            }
        }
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

extern "C" fn write_captured(
    function: *const Function,
    callee: *const JsValue,
    binding: usize,
    bits: u64,
    owner: *const JsValue,
) -> u8 {
    // SAFETY: metadata, callee owner, and source owner remain live for the activation.
    let function = unsafe { &*function };
    let Some(object) = (unsafe { callee.as_ref() }).and_then(JsValue::as_object_borrowed) else {
        return 0;
    };
    if !OrdinaryFunction::is_function_object(&object) || object.try_borrow().is_err() {
        return 0;
    }
    let Some(ordinary) = object.downcast_ref::<OrdinaryFunction>() else {
        return 0;
    };
    if ordinary
        .environments
        .current_declarative_ref(function.realm.environment())
        .is_none_or(|environment| environment.with() || environment.poisoned())
    {
        return 0;
    }
    let locator = &function.code().bindings[binding];
    let BindingLocatorScope::Stack(index) = locator.scope() else {
        return 0;
    };
    let Some(Environment::Declarative(environment)) = ordinary.environments.get(index as usize)
    else {
        return 0;
    };
    // An `eval` poisons a function environment before it resizes or deletes
    // its bindings, whichever environment the closure itself runs in.
    if environment.is_function() && environment.poisoned() {
        return 0;
    }
    let value = unsafe { Value { bits, owner }.clone_value() };
    u8::from(environment.jit_write_slot(locator.binding_index(), value))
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

extern "C" fn construct_ordinary_receiver(
    activation: *mut Activation,
    meta: *const DirectConstructMeta,
    callee: *const JsValue,
) -> *const JsValue {
    // SAFETY: activation, boxed metadata, and callee owner stay live for the native call.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let Some(callee_obj) = (unsafe { callee.as_ref() }).and_then(JsValue::as_object_borrowed)
    else {
        return ptr::null();
    };
    let meta = unsafe { &*meta };
    if let Some(cache) = meta.fast_cache.get()
        && callee_obj.uses_ordinary_named_reads()
    {
        let hit = callee_obj.try_borrow().is_ok_and(|ctor_ref| {
            ctor_ref
                .shape()
                .as_shared()
                .is_some_and(|shape| shape.to_addr_usize() == cache.ctor_shape_addr)
                && ctor_ref
                    .properties()
                    .storage
                    .get(cache.proto_slot_index)
                    .is_some_and(|slot| slot.jit_bits() == cache.expected_proto_bits)
        });
        if hit {
            let this_obj = with_roots(unsafe { &(*activation).objects }, || {
                JsObject::from_shape_and_data(cache.instance_shape.clone(), OrdinaryObject).upcast()
            });
            return unsafe { (&*activation).roots.push(JsValue::from(this_obj)) };
        }
    }

    let ctx = unsafe { &mut *(*activation).context };
    let Some(this_obj) = with_roots(unsafe { &(*activation).objects }, || {
        try_construct_ordinary_receiver(&callee_obj, ctx)
    }) else {
        return ptr::null();
    };
    if meta.fast_cache.get().is_none() && callee_obj.uses_ordinary_named_reads() {
        let cached = (|| -> Option<DirectConstructFastCache> {
            let ctor_ref = callee_obj.try_borrow().ok()?;
            let ctor_shape = ctor_ref.shape().as_shared()?.clone();
            let slot = ctor_shape.lookup(&PROTOTYPE.into())?;
            if slot.attributes.is_accessor_descriptor() {
                return None;
            }
            let proto_slot_index = slot.index as usize;
            let proto_val = ctor_ref.properties().storage.get(proto_slot_index)?;
            let proto_obj = proto_val.as_object()?;
            let expected_proto_bits = proto_val.jit_bits();
            drop(ctor_ref);
            let instance_shape = {
                let this_ref = this_obj.try_borrow().ok()?;
                let shape = this_ref.shape();
                if shape.as_shared().is_none() || shape.prototype().as_ref() != Some(&proto_obj) {
                    return None;
                }
                shape.clone()
            };
            Some(DirectConstructFastCache {
                ctor_shape_addr: ctor_shape.to_addr_usize(),
                _ctor_shape: ctor_shape,
                proto_slot_index,
                expected_proto_bits,
                _expected_proto: proto_obj,
                instance_shape,
            })
        })();
        if let Some(entry) = cached {
            drop(meta.fast_cache.set(entry));
        }
    }
    unsafe { (&*activation).roots.push(JsValue::from(this_obj)) }
}

#[cfg(not(feature = "trace"))]
extern "C" fn construct_apply_forward_receiver(
    activation: *mut Activation,
    meta: *const ApplyForwardConstructMeta,
    out_target_owner: *mut *const JsValue,
) -> *const JsValue {
    // SAFETY: activation and boxed metadata stay live for the native call.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let meta = unsafe { &*meta };

    // Fast path: validate wrapper -> prototype -> target -> Function.prototype.apply
    // against the write-once per-site cache and construct directly from the cached
    // instance shape without HashMap lookups, cloning `target`, or a second root slot.
    if let Some(cache) = meta.fast_cache.get()
        && cache.proto_chain.is_valid()
        && cache.fn_proto_chain.is_valid()
    {
        let hit = (|| -> Option<()> {
            if !meta.wrapper.uses_ordinary_named_reads() {
                return None;
            }
            {
                let wrapper_ref = meta.wrapper.try_borrow().ok()?;
                if wrapper_ref.shape().as_shared()?.to_addr_usize() != cache.wrapper_shape_addr {
                    return None;
                }
                if wrapper_ref
                    .properties()
                    .storage
                    .get(cache.proto_slot_index)?
                    .jit_bits()
                    != cache.expected_proto_bits
                {
                    return None;
                }
            }
            {
                // `cache.proto_chain.is_valid()` guarantees `expected_proto`'s
                // shape (and `target_slot_index`) has not changed.
                let proto_ref = cache.expected_proto.try_borrow().ok()?;
                if proto_ref
                    .properties()
                    .storage
                    .get(cache.target_slot_index)?
                    .jit_bits()
                    != cache.expected_target_bits
                {
                    return None;
                }
            }
            {
                let target_obj = cache.expected_target.as_object_borrowed()?;
                if !target_obj.uses_ordinary_named_reads() {
                    return None;
                }
                let target_ref = target_obj.try_borrow().ok()?;
                if target_ref.shape().as_shared()?.to_addr_usize() != cache.target_shape_addr {
                    return None;
                }
            }
            {
                // `cache.fn_proto_chain.is_valid()` guarantees `Function.prototype`'s
                // shape (and `apply_slot_index`) has not changed.
                let fn_proto_ref = cache.expected_fn_proto.try_borrow().ok()?;
                if fn_proto_ref
                    .properties()
                    .storage
                    .get(cache.apply_slot_index)?
                    .jit_bits()
                    != cache.expected_apply_bits
                {
                    return None;
                }
            }
            Some(())
        })()
        .is_some();
        if hit {
            let this_obj = with_roots(unsafe { &(*activation).objects }, || {
                JsObject::from_shape_and_data(cache.instance_shape.clone(), OrdinaryObject).upcast()
            });
            let this_owner = unsafe { (&*activation).roots.push(JsValue::from(this_obj)) };
            // SAFETY: `cache` is stored in a write-once `OnceCell` inside
            // `Dependencies`, so `&cache.expected_target` stays pinned and
            // GC-rooted for the entire activation.
            unsafe { out_target_owner.write(&raw const cache.expected_target) };
            return this_owner;
        }
    }

    if unsafe { (*activation).roots.len.get() } + 2 > MAX_ROOTS {
        return ptr::null();
    }
    let ctx = unsafe { &mut *(*activation).context };
    let result = with_roots(unsafe { &(*activation).objects }, || {
        let this_obj = try_construct_ordinary_receiver(&meta.wrapper, ctx)?;

        let target_ic = &meta.wrapper_code.ic[meta.target_ic];
        let apply_ic = &meta.wrapper_code.ic[meta.apply_ic];
        let target_val = read_data_through_chain(&this_obj, target_ic)?;
        let matches_target = meta
            .expected_target_bits
            .is_some_and(|bits| target_val.jit_bits() == bits)
            || Key::from_value(&target_val, meta.expected_target_key.arguments)
                == Some(meta.expected_target_key);
        if !matches_target {
            return None;
        }
        let target_obj = target_val.as_object_borrowed()?;
        let apply_val = read_data_through_chain(&target_obj, apply_ic)?;
        let apply_obj = apply_val.as_object_borrowed()?;
        if !BuiltInFunctionObject::is_apply(&apply_obj) {
            return None;
        }

        // Populate the write-once per-site fast cache for the common single-hop layout:
        // `wrapper.prototype -> Class.prototype (owns initialize)` and
        // `initialize -> Function.prototype (owns apply)`.
        if meta.fast_cache.get().is_none() && meta.wrapper.uses_ordinary_named_reads() {
            let cached = (|| -> Option<ApplyForwardFastCache> {
                let target_key: PropertyKey = target_ic.name.clone().into();
                let apply_key: PropertyKey = apply_ic.name.clone().into();
                let (wrapper_shape, proto_slot_index, expected_proto_bits, expected_proto) = {
                    let wrapper_ref = meta.wrapper.try_borrow().ok()?;
                    let wrapper_shape = wrapper_ref.shape().as_shared()?.clone();
                    let proto_slot = wrapper_shape.lookup(&PROTOTYPE.into())?;
                    if proto_slot.attributes.is_accessor_descriptor() {
                        return None;
                    }
                    let proto_slot_index = proto_slot.index as usize;
                    let proto_val = wrapper_ref.properties().storage.get(proto_slot_index)?;
                    let proto_obj = proto_val.as_object()?;
                    (
                        wrapper_shape,
                        proto_slot_index,
                        proto_val.jit_bits(),
                        proto_obj,
                    )
                };
                let instance_shape = {
                    let this_ref = this_obj.try_borrow().ok()?;
                    let this_shape = this_ref.shape().as_shared()?;
                    if this_shape.lookup(&target_key).is_some()
                        || this_shape.prototype().as_ref() != Some(&expected_proto)
                    {
                        return None;
                    }
                    this_ref.shape().clone()
                };
                let proto_chain = ChainCell::of_chain(&expected_proto)?;
                let target_slot_index = {
                    let proto_ref = expected_proto.try_borrow().ok()?;
                    let target_slot = proto_ref.shape().lookup(&target_key)?;
                    if target_slot.attributes.is_accessor_descriptor() {
                        return None;
                    }
                    let target_slot_index = target_slot.index as usize;
                    if proto_ref
                        .properties()
                        .storage
                        .get(target_slot_index)?
                        .jit_bits()
                        != target_val.jit_bits()
                    {
                        return None;
                    }
                    target_slot_index
                };
                if !target_obj.uses_ordinary_named_reads() {
                    return None;
                }
                let (target_shape, expected_fn_proto) = {
                    let target_ref = target_obj.try_borrow().ok()?;
                    let target_shape = target_ref.shape().as_shared()?.clone();
                    if target_shape.lookup(&apply_key).is_some() {
                        return None;
                    }
                    let fn_proto = target_shape.prototype()?;
                    (target_shape, fn_proto)
                };
                let fn_proto_chain = ChainCell::of_chain(&expected_fn_proto)?;
                let apply_slot_index = {
                    let fn_proto_ref = expected_fn_proto.try_borrow().ok()?;
                    let apply_slot = fn_proto_ref.shape().lookup(&apply_key)?;
                    if apply_slot.attributes.is_accessor_descriptor() {
                        return None;
                    }
                    let apply_slot_index = apply_slot.index as usize;
                    if fn_proto_ref
                        .properties()
                        .storage
                        .get(apply_slot_index)?
                        .jit_bits()
                        != apply_val.jit_bits()
                    {
                        return None;
                    }
                    apply_slot_index
                };
                if !proto_chain.is_valid() || !fn_proto_chain.is_valid() {
                    return None;
                }
                Some(ApplyForwardFastCache {
                    wrapper_shape_addr: wrapper_shape.to_addr_usize(),
                    _wrapper_shape: wrapper_shape,
                    proto_slot_index,
                    expected_proto_bits,
                    expected_proto,
                    proto_chain,
                    instance_shape,
                    target_slot_index,
                    expected_target_bits: target_val.jit_bits(),
                    expected_target: target_val.clone(),
                    target_shape_addr: target_shape.to_addr_usize(),
                    _target_shape: target_shape,
                    expected_fn_proto,
                    fn_proto_chain,
                    apply_slot_index,
                    expected_apply_bits: apply_val.jit_bits(),
                    _expected_apply: apply_val,
                })
            })();
            if let Some(entry) = cached {
                drop(meta.fast_cache.set(entry));
            }
        }

        Some((JsValue::from(this_obj), target_val))
    });
    let Some((this_val, target_val)) = result else {
        return ptr::null();
    };
    let target_owner = unsafe { (&*activation).roots.push(target_val) };
    let this_owner = unsafe { (&*activation).roots.push(this_val) };
    unsafe { out_target_owner.write(target_owner) };
    this_owner
}

/// Validates that every prototype in the chain starting at `first` uses
/// ordinary `[[Set]]` lookups and defines no accessor or non-writable property
/// for any of `keys`. Returns the watched [`ChainCell`] covering the chain.
fn chain_without_setters(first: &JsObject, keys: &[PropertyKey]) -> Option<Rc<ChainCell>> {
    let cell = ChainCell::of_chain(first)?;
    let mut covered = 0;
    let mut next = Some(first.clone());
    while let Some(object) = next {
        if covered == cell.len() || !object.uses_ordinary_set_lookup() {
            return None;
        }
        let object = object.try_borrow().ok()?;
        for key in keys {
            if object.shape().lookup(key).is_some_and(|slot| {
                slot.attributes.is_accessor_descriptor()
                    || !slot.attributes.contains(SlotAttributes::WRITABLE)
            }) {
                return None;
            }
        }
        covered += 1;
        next = object.shape().prototype();
    }
    (covered == cell.len() && cell.is_valid()).then_some(cell)
}

/// Computes the final [`SharedShape`] obtained by appending `keys` in order
/// with default ordinary data-property attributes onto `base_shape`.
fn build_final_shape(base_shape: &Shape, keys: &[PropertyKey]) -> Option<Shape> {
    let mut shape = base_shape.as_shared()?.clone();
    let default_attributes =
        SlotAttributes::WRITABLE | SlotAttributes::ENUMERABLE | SlotAttributes::CONFIGURABLE;
    for key in keys {
        if shape.lookup(key).is_some() {
            return None;
        }
        shape = shape.insert_property_transition(TransitionKey {
            property_key: key.clone(),
            attributes: default_attributes,
        });
    }
    Some(Shape::from(shape))
}

extern "C" fn construct_initialized_direct(
    activation: *mut Activation,
    meta: *const DirectInitConstructMeta,
    callee: *const JsValue,
    values: *const Value,
) -> *const JsValue {
    // SAFETY: activation, boxed metadata, callee owner, and staged value slots
    // stay live for the duration of the helper call.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let Some(callee_obj) = (unsafe { callee.as_ref() }).and_then(JsValue::as_object_borrowed)
    else {
        return ptr::null();
    };
    let meta = unsafe { &*meta };
    let count = meta.keys.len();

    if let Some(cache) = meta.fast_cache.get()
        && cache.chain_cell.is_valid()
        && callee_obj.uses_ordinary_named_reads()
    {
        let hit = callee_obj.try_borrow().is_ok_and(|ctor_ref| {
            ctor_ref
                .shape()
                .as_shared()
                .is_some_and(|shape| shape.to_addr_usize() == cache.ctor_shape_addr)
                && ctor_ref
                    .properties()
                    .storage
                    .get(cache.proto_slot_index)
                    .is_some_and(|slot| slot.jit_bits() == cache.expected_proto_bits)
        });
        if hit {
            let storage = ObjectStorage::from_values(
                (0..count).map(|index| unsafe { values.add(index).read().clone_value() }),
            );
            let this_obj = with_roots(unsafe { &(*activation).objects }, || {
                JsObject::from_shape_storage_and_data(
                    cache.final_shape.clone(),
                    storage,
                    OrdinaryObject,
                )
                .upcast()
            });
            return unsafe { (&*activation).roots.push(JsValue::from(this_obj)) };
        }
    }

    let ctx = unsafe { &mut *(*activation).context };
    let Some(this_obj) = with_roots(unsafe { &(*activation).objects }, || {
        let this_obj = try_construct_ordinary_receiver(&callee_obj, ctx)?;
        let base_shape = this_obj.try_borrow().ok()?.shape().clone();
        let chain_cell = match base_shape.prototype() {
            Some(proto) => Some(chain_without_setters(&proto, &meta.keys)?),
            None => None,
        };
        let final_shape = build_final_shape(&base_shape, &meta.keys)?;
        let storage = ObjectStorage::from_values(
            (0..count).map(|index| unsafe { values.add(index).read().clone_value() }),
        );
        {
            let mut this_ref = this_obj.try_borrow_mut().ok()?;
            let properties = this_ref.properties_mut();
            properties.storage = storage;
            properties.shape = final_shape.clone();
        }
        if meta.fast_cache.get().is_none()
            && let Some(chain_cell) = chain_cell
            && callee_obj.uses_ordinary_named_reads()
        {
            let cached = (|| -> Option<DirectInitConstructFastCache> {
                let ctor_ref = callee_obj.try_borrow().ok()?;
                let ctor_shape = ctor_ref.shape().as_shared()?.clone();
                let slot = ctor_shape.lookup(&PROTOTYPE.into())?;
                if slot.attributes.is_accessor_descriptor() {
                    return None;
                }
                let proto_slot_index = slot.index as usize;
                let proto_val = ctor_ref.properties().storage.get(proto_slot_index)?;
                let proto_obj = proto_val.as_object()?;
                let expected_proto_bits = proto_val.jit_bits();
                drop(ctor_ref);
                if base_shape.prototype().as_ref() != Some(&proto_obj) {
                    return None;
                }
                Some(DirectInitConstructFastCache {
                    ctor_shape_addr: ctor_shape.to_addr_usize(),
                    _ctor_shape: ctor_shape,
                    proto_slot_index,
                    expected_proto_bits,
                    _expected_proto: proto_obj,
                    final_shape,
                    chain_cell,
                })
            })();
            if let Some(entry) = cached {
                drop(meta.fast_cache.set(entry));
            }
        }
        Some(this_obj)
    }) else {
        return ptr::null();
    };
    unsafe { (&*activation).roots.push(JsValue::from(this_obj)) }
}

#[cfg(not(feature = "trace"))]
extern "C" fn construct_initialized_apply_forward(
    activation: *mut Activation,
    meta: *const ApplyForwardInitConstructMeta,
    values: *const Value,
) -> *const JsValue {
    // SAFETY: activation, boxed metadata, and staged value slots stay live for
    // the duration of the helper call.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let meta = unsafe { &*meta };
    let count = meta.keys.len();

    if let Some(cache) = meta.fast_cache.get()
        && cache.chain_cell.is_valid()
        && cache.fn_proto_chain.is_valid()
    {
        let hit = (|| -> Option<()> {
            if !meta.wrapper.uses_ordinary_named_reads() {
                return None;
            }
            {
                let wrapper_ref = meta.wrapper.try_borrow().ok()?;
                if wrapper_ref.shape().as_shared()?.to_addr_usize() != cache.wrapper_shape_addr {
                    return None;
                }
                if wrapper_ref
                    .properties()
                    .storage
                    .get(cache.proto_slot_index)?
                    .jit_bits()
                    != cache.expected_proto_bits
                {
                    return None;
                }
            }
            {
                // `cache.chain_cell.is_valid()` guarantees `expected_proto`'s
                // shape (and therefore `target_slot_index`) has not changed.
                let proto_ref = cache.expected_proto.try_borrow().ok()?;
                if proto_ref
                    .properties()
                    .storage
                    .get(cache.target_slot_index)?
                    .jit_bits()
                    != cache.expected_target_bits
                {
                    return None;
                }
            }
            {
                let target_obj = cache.expected_target.as_object_borrowed()?;
                if !target_obj.uses_ordinary_named_reads() {
                    return None;
                }
                let target_ref = target_obj.try_borrow().ok()?;
                if target_ref.shape().as_shared()?.to_addr_usize() != cache.target_shape_addr {
                    return None;
                }
            }
            {
                // `cache.fn_proto_chain.is_valid()` guarantees `Function.prototype`'s
                // shape (and `apply_slot_index`) has not changed.
                let fn_proto_ref = cache.expected_fn_proto.try_borrow().ok()?;
                if fn_proto_ref
                    .properties()
                    .storage
                    .get(cache.apply_slot_index)?
                    .jit_bits()
                    != cache.expected_apply_bits
                {
                    return None;
                }
            }
            Some(())
        })()
        .is_some();
        if hit {
            let storage = ObjectStorage::from_values(
                (0..count).map(|index| unsafe { values.add(index).read().clone_value() }),
            );
            let this_obj = with_roots(unsafe { &(*activation).objects }, || {
                JsObject::from_shape_storage_and_data(
                    cache.final_shape.clone(),
                    storage,
                    OrdinaryObject,
                )
                .upcast()
            });
            return unsafe { (&*activation).roots.push(JsValue::from(this_obj)) };
        }
    }

    let ctx = unsafe { &mut *(*activation).context };
    let Some(this_obj) = with_roots(unsafe { &(*activation).objects }, || {
        let this_obj = try_construct_ordinary_receiver(&meta.wrapper, ctx)?;

        let target_ic = &meta.wrapper_code.ic[meta.target_ic];
        let apply_ic = &meta.wrapper_code.ic[meta.apply_ic];
        let target_val = read_data_through_chain(&this_obj, target_ic)?;
        let matches_target = meta
            .expected_target_bits
            .is_some_and(|bits| target_val.jit_bits() == bits)
            || Key::from_value(&target_val, meta.expected_target_key.arguments)
                == Some(meta.expected_target_key);
        if !matches_target {
            return None;
        }
        let target_obj = target_val.as_object_borrowed()?;
        let apply_val = read_data_through_chain(&target_obj, apply_ic)?;
        let apply_obj = apply_val.as_object_borrowed()?;
        if !BuiltInFunctionObject::is_apply(&apply_obj) {
            return None;
        }

        let base_shape = this_obj.try_borrow().ok()?.shape().clone();
        let chain_cell = match base_shape.prototype() {
            Some(proto) => Some(chain_without_setters(&proto, &meta.keys)?),
            None => None,
        };
        let final_shape = build_final_shape(&base_shape, &meta.keys)?;
        let storage = ObjectStorage::from_values(
            (0..count).map(|index| unsafe { values.add(index).read().clone_value() }),
        );
        {
            let mut this_ref = this_obj.try_borrow_mut().ok()?;
            let properties = this_ref.properties_mut();
            properties.storage = storage;
            properties.shape = final_shape.clone();
        }

        if meta.fast_cache.get().is_none()
            && let Some(chain_cell) = chain_cell
            && meta.wrapper.uses_ordinary_named_reads()
        {
            let cached = (|| -> Option<ApplyForwardInitFastCache> {
                let target_key: PropertyKey = target_ic.name.clone().into();
                let apply_key: PropertyKey = apply_ic.name.clone().into();
                let (wrapper_shape, proto_slot_index, expected_proto_bits, expected_proto) = {
                    let wrapper_ref = meta.wrapper.try_borrow().ok()?;
                    let wrapper_shape = wrapper_ref.shape().as_shared()?.clone();
                    let proto_slot = wrapper_shape.lookup(&PROTOTYPE.into())?;
                    if proto_slot.attributes.is_accessor_descriptor() {
                        return None;
                    }
                    let proto_slot_index = proto_slot.index as usize;
                    let proto_val = wrapper_ref.properties().storage.get(proto_slot_index)?;
                    let proto_obj = proto_val.as_object()?;
                    (
                        wrapper_shape,
                        proto_slot_index,
                        proto_val.jit_bits(),
                        proto_obj,
                    )
                };
                if base_shape.as_shared()?.lookup(&target_key).is_some()
                    || base_shape.prototype().as_ref() != Some(&expected_proto)
                {
                    return None;
                }
                if !expected_proto.uses_ordinary_named_reads() {
                    return None;
                }
                let target_slot_index = {
                    let proto_ref = expected_proto.try_borrow().ok()?;
                    let target_slot = proto_ref.shape().lookup(&target_key)?;
                    if target_slot.attributes.is_accessor_descriptor() {
                        return None;
                    }
                    let target_slot_index = target_slot.index as usize;
                    if proto_ref
                        .properties()
                        .storage
                        .get(target_slot_index)?
                        .jit_bits()
                        != target_val.jit_bits()
                    {
                        return None;
                    }
                    target_slot_index
                };
                if !target_obj.uses_ordinary_named_reads() {
                    return None;
                }
                let (target_shape, expected_fn_proto) = {
                    let target_ref = target_obj.try_borrow().ok()?;
                    let target_shape = target_ref.shape().as_shared()?.clone();
                    if target_shape.lookup(&apply_key).is_some() {
                        return None;
                    }
                    let fn_proto = target_shape.prototype()?;
                    (target_shape, fn_proto)
                };
                let fn_proto_chain = ChainCell::of_chain(&expected_fn_proto)?;
                let apply_slot_index = {
                    let fn_proto_ref = expected_fn_proto.try_borrow().ok()?;
                    let apply_slot = fn_proto_ref.shape().lookup(&apply_key)?;
                    if apply_slot.attributes.is_accessor_descriptor() {
                        return None;
                    }
                    let apply_slot_index = apply_slot.index as usize;
                    if fn_proto_ref
                        .properties()
                        .storage
                        .get(apply_slot_index)?
                        .jit_bits()
                        != apply_val.jit_bits()
                    {
                        return None;
                    }
                    apply_slot_index
                };
                if !chain_cell.is_valid() || !fn_proto_chain.is_valid() {
                    return None;
                }
                Some(ApplyForwardInitFastCache {
                    wrapper_shape_addr: wrapper_shape.to_addr_usize(),
                    _wrapper_shape: wrapper_shape,
                    proto_slot_index,
                    expected_proto_bits,
                    expected_proto,
                    chain_cell,
                    final_shape,
                    target_slot_index,
                    expected_target_bits: target_val.jit_bits(),
                    expected_target: target_val.clone(),
                    target_shape_addr: target_shape.to_addr_usize(),
                    _target_shape: target_shape,
                    expected_fn_proto,
                    fn_proto_chain,
                    apply_slot_index,
                    expected_apply_bits: apply_val.jit_bits(),
                    _expected_apply: apply_val,
                })
            })();
            if let Some(entry) = cached {
                drop(meta.fast_cache.set(entry));
            }
        }

        Some(this_obj)
    }) else {
        return ptr::null();
    };
    unsafe { (&*activation).roots.push(JsValue::from(this_obj)) }
}

/// Compile-time template describing the exact final shape and own property
/// keys of a scalar-replaced `FinalShapeInit` object, used to materialize the
/// heap object lazily on cold deopt exits.
#[derive(Finalize, Trace)]
pub(super) struct MaterializeTemplate {
    final_shape: Shape,
    #[unsafe_ignore_trace]
    pub(super) final_shape_addr: usize,
    #[unsafe_ignore_trace]
    pub(super) keys: Rc<[PropertyKey]>,
}

/// Guard metadata for validating an allocation-elided `FinalShapeInit`
/// construction inline in Cranelift without any runtime helper call.
#[derive(Finalize, Trace)]
pub(super) enum VirtualConstructGuard {
    Direct {
        #[unsafe_ignore_trace]
        ctor_bits: u64,
        #[unsafe_ignore_trace]
        ctor_obj_ptr: usize,
        ctor_proto_field: NativeNamedSlot,
        #[unsafe_ignore_trace]
        expected_proto_bits: u64,
        #[unsafe_ignore_trace]
        chain_cell: Rc<ChainCell>,
        _ctor_obj: JsObject,
        _expected_proto: JsObject,
    },
    #[cfg(not(feature = "trace"))]
    ApplyForward {
        #[unsafe_ignore_trace]
        wrapper_obj_ptr: usize,
        wrapper_proto_field: NativeNamedSlot,
        #[unsafe_ignore_trace]
        expected_proto_bits: u64,
        #[unsafe_ignore_trace]
        proto_obj_ptr: usize,
        proto_target_field: NativeNamedSlot,
        #[unsafe_ignore_trace]
        expected_target_bits: u64,
        #[unsafe_ignore_trace]
        target_obj_ptr: usize,
        #[unsafe_ignore_trace]
        target_shape_addr: usize,
        #[unsafe_ignore_trace]
        fn_proto_obj_ptr: usize,
        fn_proto_apply_field: NativeNamedSlot,
        #[unsafe_ignore_trace]
        expected_apply_bits: u64,
        #[unsafe_ignore_trace]
        chain_cell: Rc<ChainCell>,
        #[unsafe_ignore_trace]
        fn_proto_chain: Rc<ChainCell>,
        _wrapper: JsObject,
        _expected_proto: JsObject,
        _expected_target: JsValue,
        _target_shape: SharedShape,
        _expected_fn_proto: JsObject,
        _expected_apply: JsValue,
    },
}

#[derive(Finalize, Trace)]
pub(super) struct VirtualConstructMeta {
    pub(super) template: MaterializeTemplate,
    pub(super) guard: VirtualConstructGuard,
}

impl VirtualConstructMeta {
    fn prepare(site: &OrdinaryConstructSite) -> Option<Self> {
        if !site.pure {
            return None;
        }
        let Call::Inline(ctor_fn, _) = &site.target else {
            return None;
        };
        let init = ctor_fn
            .plan
            .final_shape_init
            .as_ref()
            .filter(|init| !site.returns_result || init.returns_non_object)?;
        match &site.kind {
            ConstructKind::Direct => Self::prepare_direct(ctor_fn, &init.keys),
            #[cfg(not(feature = "trace"))]
            ConstructKind::ApplyForward {
                wrapper,
                wrapper_code,
                forward,
            } => Self::prepare_apply_forward(wrapper, wrapper_code, *forward, ctor_fn, &init.keys),
        }
    }

    fn prepare_direct(ctor_fn: &Function, keys: &[PropertyKey]) -> Option<Self> {
        let ctor_bits = ctor_fn.primary_callee_bits?;
        let ctor_obj = ctor_fn.primary_object.as_ref()?.clone();
        if !ctor_obj.uses_ordinary_named_reads() {
            return None;
        }
        let (expected_proto, expected_proto_bits) = {
            let ctor_ref = ctor_obj.try_borrow().ok()?;
            let slot = ctor_ref.shape().lookup(&PROTOTYPE.into())?;
            if slot.attributes.is_accessor_descriptor() {
                return None;
            }
            let proto_val = ctor_ref.properties().storage.get(slot.index as usize)?;
            (proto_val.as_object()?, proto_val.jit_bits())
        };
        let chain_cell = chain_without_setters(&expected_proto, keys)?;
        let root_shape = ctor_fn
            .realm
            .intrinsics()
            .templates()
            .ordinary_object()
            .shape()
            .previous()?;
        let base_shape =
            Shape::from(root_shape.change_prototype_transition(Some(expected_proto.clone())));
        let final_shape = build_final_shape(&base_shape, keys)?;
        let final_shape_addr =
            final_shape.as_shared()?.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET;
        // Capture `ctor_proto_field` after `chain_without_setters` in case any
        // shared shape transitioned to unique.
        let ctor_proto_field = {
            let ctor_ref = ctor_obj.try_borrow().ok()?;
            let slot = ctor_ref.shape().lookup(&PROTOTYPE.into())?;
            if slot.attributes.is_accessor_descriptor() {
                return None;
            }
            if ctor_ref
                .properties()
                .storage
                .get(slot.index as usize)?
                .jit_bits()
                != expected_proto_bits
            {
                return None;
            }
            NativeNamedSlot::new(ctor_ref.shape(), slot.index)
        };
        if !chain_cell.is_valid() {
            return None;
        }
        let ctor_obj_ptr = (ctor_bits & JsValue::JIT_POINTER_MASK) as usize;
        Some(Self {
            template: MaterializeTemplate {
                final_shape,
                final_shape_addr,
                keys: Rc::from(keys),
            },
            guard: VirtualConstructGuard::Direct {
                ctor_bits,
                ctor_obj_ptr,
                ctor_proto_field,
                expected_proto_bits,
                chain_cell,
                _ctor_obj: ctor_obj,
                _expected_proto: expected_proto,
            },
        })
    }

    #[cfg(not(feature = "trace"))]
    fn prepare_apply_forward(
        wrapper: &JsObject,
        wrapper_code: &CodeBlock,
        forward: ReceiverApplyForward,
        ctor_fn: &Function,
        keys: &[PropertyKey],
    ) -> Option<Self> {
        if !wrapper.uses_ordinary_named_reads() {
            return None;
        }
        let target_ic = &wrapper_code.ic[forward.target_ic];
        let apply_ic = &wrapper_code.ic[forward.apply_ic];
        let target_key: PropertyKey = target_ic.name.clone().into();
        let apply_key: PropertyKey = apply_ic.name.clone().into();

        let (expected_proto, expected_proto_bits) = {
            let wrapper_ref = wrapper.try_borrow().ok()?;
            let slot = wrapper_ref.shape().lookup(&PROTOTYPE.into())?;
            if slot.attributes.is_accessor_descriptor() {
                return None;
            }
            let proto_val = wrapper_ref.properties().storage.get(slot.index as usize)?;
            (proto_val.as_object()?, proto_val.jit_bits())
        };
        if !expected_proto.uses_ordinary_named_reads() {
            return None;
        }
        let root_shape = ctor_fn
            .realm
            .intrinsics()
            .templates()
            .ordinary_object()
            .shape()
            .previous()?;
        let base_shape =
            Shape::from(root_shape.change_prototype_transition(Some(expected_proto.clone())));
        if base_shape.as_shared()?.lookup(&target_key).is_some()
            || base_shape.prototype().as_ref() != Some(&expected_proto)
        {
            return None;
        }
        let chain_cell = chain_without_setters(&expected_proto, keys)?;
        let final_shape = build_final_shape(&base_shape, keys)?;
        let final_shape_addr =
            final_shape.as_shared()?.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET;

        let (proto_target_field, expected_target, expected_target_bits) = {
            let proto_ref = expected_proto.try_borrow().ok()?;
            let slot = proto_ref.shape().lookup(&target_key)?;
            if slot.attributes.is_accessor_descriptor() {
                return None;
            }
            let target_val = proto_ref.properties().storage.get(slot.index as usize)?;
            let matches_target = ctor_fn
                .primary_callee_bits
                .is_some_and(|bits| target_val.jit_bits() == bits)
                || Key::from_value(target_val, ctor_fn.key.arguments) == Some(ctor_fn.key);
            if !matches_target {
                return None;
            }
            (
                NativeNamedSlot::new(proto_ref.shape(), slot.index),
                target_val.clone(),
                target_val.jit_bits(),
            )
        };
        let target_obj = expected_target.as_object()?;
        if !target_obj.uses_ordinary_named_reads() {
            return None;
        }
        let (target_shape, expected_fn_proto) = {
            let target_ref = target_obj.try_borrow().ok()?;
            let target_shape = target_ref.shape().as_shared()?.clone();
            if target_shape.lookup(&apply_key).is_some() {
                return None;
            }
            let fn_proto = target_shape.prototype()?;
            (target_shape, fn_proto)
        };
        if !expected_fn_proto.uses_ordinary_named_reads() {
            return None;
        }
        let fn_proto_chain = ChainCell::of_chain(&expected_fn_proto)?;
        let (fn_proto_apply_field, expected_apply, expected_apply_bits) = {
            let fn_proto_ref = expected_fn_proto.try_borrow().ok()?;
            let slot = fn_proto_ref.shape().lookup(&apply_key)?;
            if slot.attributes.is_accessor_descriptor() {
                return None;
            }
            let apply_val = fn_proto_ref.properties().storage.get(slot.index as usize)?;
            let apply_obj = apply_val.as_object_borrowed()?;
            if !BuiltInFunctionObject::is_apply(&apply_obj) {
                return None;
            }
            (
                NativeNamedSlot::new(fn_proto_ref.shape(), slot.index),
                apply_val.clone(),
                apply_val.jit_bits(),
            )
        };
        let wrapper_proto_field = {
            let wrapper_ref = wrapper.try_borrow().ok()?;
            let slot = wrapper_ref.shape().lookup(&PROTOTYPE.into())?;
            if slot.attributes.is_accessor_descriptor() {
                return None;
            }
            if wrapper_ref
                .properties()
                .storage
                .get(slot.index as usize)?
                .jit_bits()
                != expected_proto_bits
            {
                return None;
            }
            NativeNamedSlot::new(wrapper_ref.shape(), slot.index)
        };
        if !chain_cell.is_valid() || !fn_proto_chain.is_valid() {
            return None;
        }
        let wrapper_obj_ptr =
            (JsValue::from(wrapper.clone()).jit_bits() & JsValue::JIT_POINTER_MASK) as usize;
        let proto_obj_ptr = (expected_proto_bits & JsValue::JIT_POINTER_MASK) as usize;
        let target_obj_ptr = (expected_target_bits & JsValue::JIT_POINTER_MASK) as usize;
        let fn_proto_obj_ptr = (JsValue::from(expected_fn_proto.clone()).jit_bits()
            & JsValue::JIT_POINTER_MASK) as usize;
        Some(Self {
            template: MaterializeTemplate {
                final_shape,
                final_shape_addr,
                keys: Rc::from(keys),
            },
            guard: VirtualConstructGuard::ApplyForward {
                wrapper_obj_ptr,
                wrapper_proto_field,
                expected_proto_bits,
                proto_obj_ptr,
                proto_target_field,
                expected_target_bits,
                target_obj_ptr,
                target_shape_addr: target_shape.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET,
                fn_proto_obj_ptr,
                fn_proto_apply_field,
                expected_apply_bits,
                chain_cell,
                fn_proto_chain,
                _wrapper: wrapper.clone(),
                _expected_proto: expected_proto,
                _expected_target: expected_target,
                _target_shape: target_shape,
                _expected_fn_proto: expected_fn_proto,
                _expected_apply: expected_apply,
            },
        })
    }
}

/// Materializes a scalar-replaced `FinalShapeInit` object on a cold deopt
/// path, storing the rooted `JsValue` inside `activation.exit_virtuals` so its
/// pointer stays valid and GC-rooted until exit capture finishes.
pub(super) extern "C" fn materialize_virtual_object(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    values: *const Value,
    count: usize,
) -> *const JsValue {
    // SAFETY: called only on cold deopt exit; activation, template, and
    // spilled field values stay live for the duration of the call.
    let template = unsafe { &*template };
    let storage = ObjectStorage::from_values(
        (0..count).map(|index| unsafe { values.add(index).read().clone_value() }),
    );
    let obj = with_roots(unsafe { &(*activation).objects }, || {
        JsObject::from_shape_storage_and_data(template.final_shape.clone(), storage, OrdinaryObject)
            .upcast()
    });
    let boxed = Box::new(JsValue::from(obj));
    let ptr = ptr::from_ref(&*boxed);
    unsafe {
        (*activation).exit_virtuals.push(boxed);
    }
    ptr
}
