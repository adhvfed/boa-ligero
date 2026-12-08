//! Bytecode subset, control flow and guarded call targets for optimized code.

use std::{
    cell::{Cell, OnceCell},
    ptr,
    rc::Rc,
};

use arrayvec::ArrayVec;
use boa_ast::scope::BindingLocatorScope;
use boa_gc::{Finalize, Gc, GcRefCell, Trace};
use rustc_hash::{FxHashMap, FxHashSet};
use thin_vec::ThinVec;

#[cfg(not(feature = "trace"))]
use crate::builtins::function::BuiltInFunctionObject;
#[cfg(not(feature = "trace"))]
use crate::vm::{opcode::ReceiverApplyForward, read_data_through_chain};
use crate::{
    JsObject, JsStr, JsString, JsSymbol, JsValue, JsVariant,
    builtins::{
        Array, BuiltInConstructor, OrdinaryObject,
        function::{BoundFunction, OrdinaryFunction, ThisMode, try_construct_ordinary_receiver},
    },
    environments::{DeclarativeEnvironment, Environment},
    js_string,
    native_function::{NativeFunctionObject, NativeFunctionPointer},
    object::{
        ErasedObject, IndexedProperties, ObjectStorage, PROTOTYPE,
        internal_methods::{
            ordinary_get_prototype_of,
            prototype::{has_fixed_builtin, ordinary_chain_contains},
        },
        shape::{
            Shape, SharedShape, chain::ChainCell, shared_shape::TransitionKey, slot::SlotAttributes,
        },
    },
    property::{PropertyDescriptor, PropertyKey},
    string::StaticJsStrings,
    value::IntegerOrInfinity,
    vm::{
        CodeBlock, Constant, Instruction, NativeNamedSlot, create_function_object_fast,
        opcode::RegisterOperand,
    },
};

use super::super::primitive::{Binary, Primitive};
use super::{
    Activation, ConstructFeedback, ConstructTarget, Feedback, Function, Key, MAX_ARGUMENTS,
    MAX_FRAMES, MAX_ROOTS, NativeTarget, ShapeTarget, Tier, Value, WrittenGlobals,
    WrittenProperties,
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
    rhs_bits: u64,
    rhs_shape: usize,
    rhs_version_ptr: usize,
    rhs_version: u64,
    proto_offset: usize,
    expected_proto_bits: u64,
    lhs_hit_shape: usize,
    lhs_miss_shape: usize,
    lhs_miss_chain_valid_ptr: usize,
}

#[derive(Default, Trace, Finalize)]
struct InstanceOfCache {
    #[unsafe_ignore_trace]
    slot: Cell<InstanceOfSlot>,
    rhs_owner: GcRefCell<Option<JsObject>>,
    owner: GcRefCell<Option<Shape>>,
    proto_owner: GcRefCell<Option<JsObject>>,
    lhs_hit_owner: GcRefCell<Option<SharedShape>>,
    lhs_miss_owner: GcRefCell<Option<SharedShape>>,
    #[unsafe_ignore_trace]
    lhs_miss_chain: GcRefCell<Option<Rc<ChainCell>>>,
}

impl InstanceOfCache {
    fn slot_ptr(&self) -> *const InstanceOfSlot {
        self.slot.as_ptr()
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct UniqueOwnSlot {
    pub(super) shape: usize,
    pub(super) version_ptr: usize,
    pub(super) version: u64,
    pub(super) index: u32,
}

#[derive(Default, Trace, Finalize)]
pub(super) struct UniqueOwnCache {
    #[unsafe_ignore_trace]
    slot: Cell<UniqueOwnSlot>,
    owner: GcRefCell<Option<Shape>>,
}

impl UniqueOwnCache {
    pub(super) fn slot_ptr(&self) -> *const UniqueOwnSlot {
        self.slot.as_ptr()
    }

    fn observe(&self, shape: &Shape, index: u32) {
        let (tag, identity) = shape.jit_identity();
        if tag != Shape::JIT_UNIQUE_TAG {
            return;
        }
        let Some(version_ptr) = shape.jit_layout_version_ptr() else {
            return;
        };
        let version = shape.layout_version();
        let old_owner = self.owner.borrow_mut().replace(shape.clone());
        self.slot.set(UniqueOwnSlot {
            shape: identity,
            version_ptr: version_ptr as usize,
            version,
            index,
        });
        drop(old_owner);
    }
}

struct StoreTransitionEntry {
    before_addr: usize,
    shape_identity: usize,
    is_prototype: bool,
    checked_epoch: Cell<u64>,
    invalidates_const: Cell<bool>,
    before_shape: Shape,
    after_shape: Shape,
    chain_cell: Option<Rc<ChainCell>>,
}

struct StoreOwnEntry {
    shape_addr: usize,
    shape_identity: usize,
    is_prototype: bool,
    checked_epoch: Cell<u64>,
    invalidates_const: Cell<bool>,
    shape: Shape,
    slot_index: usize,
}

#[derive(Default)]
struct StoreCacheInner {
    transitions: ArrayVec<StoreTransitionEntry, 8>,
    own_slots: ArrayVec<StoreOwnEntry, 8>,
}

impl Finalize for StoreCacheInner {}

// SAFETY: Every GC-managed `Shape` inside `transitions` and `own_slots` is traced.
unsafe impl Trace for StoreCacheInner {
    boa_gc::custom_trace!(this, mark, {
        for entry in &this.transitions {
            mark(&entry.before_shape);
            mark(&entry.after_shape);
        }
        for entry in &this.own_slots {
            mark(&entry.shape);
        }
    });
}

#[derive(Default, Trace, Finalize)]
pub(super) struct StoreCache {
    inner: GcRefCell<StoreCacheInner>,
}

/// Per-site cache of outer captured binding slot pointers (plus trailing
/// binding-environment poison-flag pointer at index `binding_count`) for
/// closures with outer captures, keyed by `(callee_bits, Tier::const_gen)` and
/// pinning the cached closure object across GC.
#[repr(C)]
#[derive(Trace, Finalize)]
pub(super) struct CapturedSlotsCache {
    #[unsafe_ignore_trace]
    pub(super) callee_bits: Cell<u64>,
    #[unsafe_ignore_trace]
    pub(super) generation: Cell<u64>,
    #[unsafe_ignore_trace]
    last_miss_callee: Cell<u64>,
    #[unsafe_ignore_trace]
    binding_count: usize,
    #[unsafe_ignore_trace]
    promote_immediately: bool,
    #[unsafe_ignore_trace]
    slots: Box<[Cell<*const JsValue>]>,
    callee_owner: GcRefCell<Option<JsObject>>,
}

impl CapturedSlotsCache {
    pub(super) fn new(binding_count: usize, promote_immediately: bool) -> Self {
        let slots = (0..=binding_count).map(|_| Cell::new(ptr::null())).collect();
        Self {
            callee_bits: Cell::new(0),
            generation: Cell::new(0),
            last_miss_callee: Cell::new(0),
            binding_count,
            promote_immediately,
            slots,
            callee_owner: GcRefCell::new(None),
        }
    }

    pub(super) fn slots_ptr(&self) -> *mut *const JsValue {
        // SAFETY: `Cell<*const JsValue>` is `#[repr(transparent)]` over `*const JsValue`.
        self.slots.as_ptr().cast::<*const JsValue>().cast_mut()
    }
}

#[derive(Trace, Finalize)]
struct ArrayProtoChain {
    array_proto: JsObject,
    object_proto: JsObject,
    #[unsafe_ignore_trace]
    chain_cell: Rc<ChainCell>,
}

#[derive(Trace, Finalize)]
pub(super) struct ArrayProtoMeta {
    #[unsafe_ignore_trace]
    array_shape_addr: usize,
    fast_chain: Option<ArrayProtoChain>,
}

impl ArrayProtoMeta {
    pub(super) fn new(realm: &crate::realm::Realm) -> Self {
        let array_shape = realm.intrinsics().templates().array().shape();
        let array_shape_addr = array_shape.to_addr_usize();
        let fast_chain = (|| -> Option<ArrayProtoChain> {
            let array_proto = array_shape.prototype()?;
            if !array_proto.uses_ordinary_property_reads() {
                return None;
            }
            let object_proto = array_proto.try_borrow().ok()?.shape().prototype()?;
            if !object_proto.uses_ordinary_property_reads() {
                return None;
            }
            if object_proto
                .try_borrow()
                .ok()?
                .shape()
                .prototype()
                .is_some()
            {
                return None;
            }
            let chain_cell = ChainCell::of_chain(&array_proto)?;
            if !chain_cell.is_valid() {
                return None;
            }
            Some(ArrayProtoChain {
                array_proto,
                object_proto,
                chain_cell,
            })
        })();
        Self {
            array_shape_addr,
            fast_chain,
        }
    }

    pub(super) fn inline_fast_ptrs(&self) -> Option<(usize, usize, usize, usize)> {
        let chain = self.fast_chain.as_ref()?;
        let array_proto_ptr = (JsValue::from(chain.array_proto.clone()).jit_bits()
            & JsValue::JIT_POINTER_MASK) as usize;
        let object_proto_ptr = (JsValue::from(chain.object_proto.clone()).jit_bits()
            & JsValue::JIT_POINTER_MASK) as usize;
        Some((
            self.array_shape_addr - SharedShape::JIT_VALUE_OFFSET,
            chain.chain_cell.valid_ptr() as usize,
            array_proto_ptr,
            object_proto_ptr,
        ))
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

pub(super) fn type_name_index(value: &JsValue) -> Option<usize> {
    let string = value.as_string_borrowed()?;
    let s = string.as_str();
    let bytes = s.as_latin1()?;
    let idx = match bytes {
        b"undefined" => 0,
        b"object" => 1,
        b"boolean" => 2,
        b"number" => 3,
        b"string" => 4,
        b"symbol" => 5,
        b"function" => 6,
        b"bigint" => 7,
        _ => return None,
    };
    Some(idx)
}
const MAX_BYTECODES: usize = 512;
pub(super) const MAX_REGISTERS: usize = 64;
pub(super) const MAX_OPERANDS: usize = 24;
pub(super) const MAX_LIVE_OWNERS: usize = MAX_REGISTERS + MAX_OPERANDS + 1 + 64;
pub(super) const MAX_FRAME_STACK: usize = MAX_ARGUMENTS + 2 + MAX_REGISTERS + MAX_OPERANDS;
const MAX_INLINE_BYTECODES: usize = 24;
const MAX_MONO_INLINE_BYTECODES: usize = 50;
const MAX_MONO_LOOP_INLINE_BYTECODES: usize = 36;
const MAX_MONO_CTOR_INLINE_BYTECODES: usize = 96;
const MAX_POLY_INLINE_BYTECODES: usize = 64;
const MAX_LOOP_ROOT_POLY_INLINE_BYTECODES: usize = 128;
const MAX_INLINE_DEPTH: usize = 3;
const MAX_EXPANDED_BYTECODES: usize = 320;
const LOOP_ROOT_INLINE_BUDGET: usize = 1280;
const LARGE_FUNCTION_INLINE_BUDGET: usize = 640;
const APPLY_FORWARD_INLINE_BUDGET: usize = 1600;

#[derive(Clone, Copy)]
enum ConcatThird {
    Register(RegisterOperand),
    Literal(RegisterOperand, usize),
}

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
    Concat3(
        RegisterOperand,
        RegisterOperand,
        RegisterOperand,
        ConcatThird,
    ),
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
    /// Initialize a binding in the function's own declarative environment.
    PutLexical(RegisterOperand, usize),
    DefInitVar(RegisterOperand, usize),
    DefVar(usize),
    /// Instantiate an inner closure from the constant function pool.
    GetFunction(RegisterOperand, usize),
    /// Virtual non-escaping `arguments` object (`mapped = true` for mapped, `false` for unmapped).
    VirtualArguments(RegisterOperand, bool),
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
    CaseBranch(RegisterOperand, RegisterOperand),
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
            I::PutLexicalValue { src, binding_index }
                if matches!(
                    code.bindings[usize::from(binding_index)].scope(),
                    BindingLocatorScope::Stack(_)
                ) =>
            {
                Self::PutLexical(src, binding_index.into())
            }
            I::DefInitVar { src, binding_index }
                if matches!(
                    code.bindings[usize::from(binding_index)].scope(),
                    BindingLocatorScope::Stack(_)
                ) =>
            {
                Self::DefInitVar(src, binding_index.into())
            }
            I::DefVar { binding_index }
                if matches!(
                    code.bindings[usize::from(binding_index)].scope(),
                    BindingLocatorScope::Stack(_)
                ) =>
            {
                Self::DefVar(binding_index.into())
            }
            I::GetFunction { dst, index } => Self::GetFunction(dst, index.into()),
            I::CreateMappedArgumentsObject { dst }
                if code.mapped_arguments_binding_indices.is_empty() =>
            {
                Self::VirtualArguments(dst, true)
            }
            I::CreateUnmappedArgumentsObject { dst } => Self::VirtualArguments(dst, false),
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
            I::Case {
                value, condition, ..
            } => Self::CaseBranch(value, condition),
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
            | Self::GetFunction(dst, _)
            | Self::VirtualArguments(dst, _)
            | Self::Literal(dst, _)
            | Self::Primitive(Primitive::Constant(dst, _)) => (0, bit(dst)),
            Self::NewI32Array(dst, _, (tmp, _)) => (0, bit(dst) | bit(tmp)),
            Self::Concat3(dst, a, b, third) => match third {
                ConcatThird::Register(c) => (bit(a) | bit(b) | bit(c), bit(dst)),
                ConcatThird::Literal(c, _) => (bit(a) | bit(b), bit(dst) | bit(c)),
            },
            Self::Accumulator(src)
            | Self::Push(src)
            | Self::StoreGlobal(src, ..)
            | Self::StoreCapturedGlobal(src, _)
            | Self::StoreCaptured(src, _)
            | Self::PutLexical(src, _)
            | Self::DefInitVar(src, _)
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
            | Self::CaseBranch(object, src)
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
            | Self::DefVar(_)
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
    pub(super) bytecodes: usize,
    pub(super) has_loop_count: bool,
    pub(super) has_nested_calls: bool,
    pub(super) materializes: bool,
    pub(super) needs_vm_frame: bool,
    pub(super) lazy_vm_env: bool,
    pub(super) own_scope_stack_idx: Option<u32>,
    pub(super) own_scope_bindings: u32,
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
    /// `Step::Load` PCs whose loaded value dies before any mutating, escaping,
    /// allocating, calling, returning, or backedge operation, so its slot
    /// pointer can serve directly as `owner` without borrowing or cloning.
    pub(super) transient_loads: FxHashSet<u32>,
    /// `Step::Load` PCs that are transient except for a terminal `Step::Store`
    /// value write (safe when no virtual/staged object stores exist in the frame).
    pub(super) store_transient_loads: FxHashSet<u32>,
    /// Whether this plan contains non-escaping virtual `arguments` objects.
    pub(super) has_virtual_arguments: bool,
    /// PCs of `Step::Length` / `Step::Load("length")` reading a virtual `arguments`.
    varg_length_pcs: FxHashSet<u32>,
    /// Whether each operation index can reach a `Step::Return` along CFG edges.
    pub(super) can_return: Vec<bool>,
    /// Whether this plan reads a named property directly off `this`.
    pub(super) reads_this: bool,
    /// Whether this plan writes a named property directly to `this`.
    pub(super) writes_this: bool,
    /// Bitmask of argument indices `0..8` whose named properties this plan reads.
    pub(super) reads_args: u8,
    /// Bitmask of argument indices `0..8` whose named properties this plan writes.
    pub(super) writes_args: u8,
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
    pub(super) fn is_outer_captured(&self, code: &CodeBlock, binding: usize) -> bool {
        let Some(locator) = code.bindings.get(binding) else {
            return false;
        };
        let BindingLocatorScope::Stack(scope_idx) = locator.scope() else {
            return false;
        };
        match self.own_scope_stack_idx {
            Some(own_idx) => scope_idx < own_idx,
            None => !code.has_function_scope(),
        }
    }

    pub(super) fn own_binding_index(&self, code: &CodeBlock, binding: usize) -> Option<u32> {
        let own_idx = self.own_scope_stack_idx?;
        let locator = code.bindings.get(binding)?;
        match locator.scope() {
            BindingLocatorScope::Stack(scope_idx)
                if scope_idx == own_idx && locator.binding_index() < self.own_scope_bindings =>
            {
                Some(locator.binding_index())
            }
            _ => None,
        }
    }

    pub(super) const fn is_pure_constructor_candidate(&self) -> bool {
        !self.needs_vm_frame && (self.pure_constructor || self.pure_constructor_with_construct)
    }

    pub(super) fn inlineable(&self) -> bool {
        !self.needs_vm_frame && self.bytecodes <= MAX_INLINE_BYTECODES
    }

    pub(super) fn is_tiny_leaf(&self) -> bool {
        !self.needs_vm_frame
            && !self.has_nested_calls
            && !self.has_loop_count
            && !self.materializes
            && self.bytecodes <= MAX_INLINE_BYTECODES
    }

    pub(super) fn mono_inlineable(&self) -> bool {
        if self.needs_vm_frame {
            return false;
        }
        if self.has_loop_count {
            self.bytecodes <= MAX_MONO_LOOP_INLINE_BYTECODES
                && !self.materializes
                && self.loops.is_empty()
        } else {
            self.bytecodes <= MAX_MONO_INLINE_BYTECODES
        }
    }

    pub(super) fn mono_ctor_inlineable(&self) -> bool {
        !self.needs_vm_frame
            && self.bytecodes <= MAX_MONO_CTOR_INLINE_BYTECODES
            && !self.has_loop_count
            && self.materializes
    }

    pub(super) fn poly_inlineable(&self) -> bool {
        !self.needs_vm_frame
            && !self.materializes
            && self.loops.is_empty()
            && self.bytecodes <= MAX_POLY_INLINE_BYTECODES
    }

    pub(super) fn loop_root_poly_inlineable(&self) -> bool {
        !self.needs_vm_frame
            && !self.materializes
            && self.loops.is_empty()
            && self.bytecodes <= MAX_LOOP_ROOT_POLY_INLINE_BYTECODES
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
            || code.has_sloppy_direct_eval()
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
        let (own_scope_stack_idx, own_scope_bindings) = if code.has_function_scope() {
            let own_scope = code.constant_scope(0);
            (
                own_scope.scope_index().checked_sub(1),
                own_scope.num_bindings_non_local(),
            )
        } else {
            (None, 0)
        };
        let mut plan = Self {
            operations: Vec::new(),
            loops: Box::default(),
            stack: 0,
            bytecodes: baseline.operations.len(),
            has_loop_count: false,
            has_nested_calls: false,
            materializes: code.has_function_scope(),
            needs_vm_frame: code.has_function_scope(),
            lazy_vm_env: false,
            own_scope_stack_idx,
            own_scope_bindings,
            pure_constructor: false,
            pure_constructor_with_construct: false,
            final_shape_init: None,
            i32_arrays: Vec::new(),
            methods: FxHashMap::default(),
            literals: FxHashMap::default(),
            literal_slots: FxHashMap::default(),
            transient_loads: FxHashSet::default(),
            store_transient_loads: FxHashSet::default(),
            has_virtual_arguments: false,
            varg_length_pcs: FxHashSet::default(),
            can_return: Vec::new(),
            reads_this: false,
            writes_this: false,
            reads_args: 0,
            writes_args: 0,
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
                    after_bindings.try_push(binding).ok()?;
                }
                Step::CaptureCapturedLocator(_, binding_index) => {
                    let binding = BindingRef::Captured {
                        binding_index: binding_index as u32,
                    };
                    after_bindings.try_push(binding).ok()?;
                }
                Step::StoreCapturedGlobal(src, _) => {
                    let binding = after_bindings.pop()?;
                    step = Step::StoreCapturedGlobal(src, binding);
                }
                Step::PopBinding => {
                    after_bindings.pop()?;
                }
                Step::Return if !bindings.is_empty() => {
                    return None;
                }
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
            let step_needs_vm_frame = matches!(
                step,
                Step::GetFunction(..)
                    | Step::PutLexical(..)
                    | Step::DefInitVar(..)
                    | Step::DefVar(..)
            );
            plan.needs_vm_frame |= step_needs_vm_frame;
            plan.materializes |= matches!(step, Step::Construct(_)) || step_needs_vm_frame;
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
        plan.can_return = plan.can_return_flags();
        plan.materializes = plan.needs_vm_frame
            || plan
                .operations
                .iter()
                .enumerate()
                .any(|(i, op)| plan.can_return[i] && matches!(op.step, Step::Construct(_)));
        if code.has_function_scope()
            && plan.own_scope_stack_idx.is_some()
            && plan.own_scope_bindings <= 32
            && !plan.operations.iter().any(|op| op.target == Some(0))
        {
            let bindings_ok = plan.operations.iter().all(|op| match op.step {
                Step::PutLexical(_, b) | Step::DefInitVar(_, b) | Step::DefVar(b) => {
                    plan.own_binding_index(code, b).is_some()
                }
                Step::Captured(_, b)
                | Step::StoreCaptured(_, b)
                | Step::CaptureCapturedLocator(_, b) => {
                    plan.own_binding_index(code, b).is_some() || plan.is_outer_captured(code, b)
                }
                Step::StoreCapturedGlobal(_, BindingRef::Captured { binding_index }) => {
                    let b = binding_index as usize;
                    plan.own_binding_index(code, b).is_some() || plan.is_outer_captured(code, b)
                }
                _ => true,
            });
            if bindings_ok {
                // Enable lazy FunctionEnvironment materialization only when at
                // least one `Step::Return` is reachable without `GetFunction`.
                let len = plan.operations.len();
                let mut seen = vec![false; len];
                let mut stack = Vec::new();
                let mut has_fast_return = false;
                if len > 0 {
                    seen[0] = true;
                    stack.push(0usize);
                }
                while let Some(idx) = stack.pop() {
                    let op = &plan.operations[idx];
                    match op.step {
                        Step::Return => {
                            has_fast_return = true;
                            break;
                        }
                        Step::GetFunction(..) | Step::Construct(_) | Step::Interpret => continue,
                        _ => {}
                    }
                    if let Some(target_pc) = op.target
                        && let Ok(t_idx) =
                            plan.operations.binary_search_by_key(&target_pc, |o| o.pc)
                        && !seen[t_idx]
                    {
                        seen[t_idx] = true;
                        stack.push(t_idx);
                    }
                    if op.step.falls_through()
                        && let Ok(n_idx) = plan.operations.binary_search_by_key(&op.next, |o| o.pc)
                        && !seen[n_idx]
                    {
                        seen[n_idx] = true;
                        stack.push(n_idx);
                    }
                }
                plan.lazy_vm_env = has_fast_return;
            }
        }
        if !plan.needs_vm_frame {
            plan.pure_constructor = plan.compute_pure_constructor(false);
            plan.pure_constructor_with_construct =
                plan.materializes && plan.compute_pure_constructor(true);
            plan.final_shape_init = plan.compute_final_shape_init(code);
        }
        plan.find_object_literals(code);
        plan.compute_liveness(code.register_count as usize);
        if plan.fuse_string_concats() {
            plan.can_return = plan.can_return_flags();
            plan.compute_liveness(code.register_count as usize);
        }
        if !plan.validate_virtual_arguments(code) {
            return None;
        }
        plan.compute_transient_loads(code);
        plan.find_method_loads();
        {
            let mut this_regs: u64 = 0;
            let mut arg_regs: [u64; 8] = [0; 8];
            for op in &plan.operations {
                match op.step {
                    Step::This(dst) => this_regs |= 1_u64 << u32::from(dst),
                    Step::Argument(dst, idx) if idx < 8 => {
                        arg_regs[idx] |= 1_u64 << u32::from(dst);
                    }
                    Step::Primitive(Primitive::Move(dst, src)) => {
                        let dst_bit = 1_u64 << u32::from(dst);
                        let src_bit = 1_u64 << u32::from(src);
                        if this_regs & src_bit != 0 {
                            this_regs |= dst_bit;
                        }
                        for regs in &mut arg_regs {
                            if *regs & src_bit != 0 {
                                *regs |= dst_bit;
                            }
                        }
                    }
                    Step::Load(_, src, _) => {
                        let src_bit = 1_u64 << u32::from(src);
                        if this_regs & src_bit != 0 {
                            plan.reads_this = true;
                        }
                        for (idx, &regs) in arg_regs.iter().enumerate() {
                            if regs & src_bit != 0 {
                                plan.reads_args |= 1_u8 << idx;
                            }
                        }
                    }
                    Step::Store(dst, _, _) => {
                        let dst_bit = 1_u64 << u32::from(dst);
                        if this_regs & dst_bit != 0 {
                            plan.writes_this = true;
                        }
                        for (idx, &regs) in arg_regs.iter().enumerate() {
                            if regs & dst_bit != 0 {
                                plan.writes_args |= 1_u8 << idx;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !plan.has_virtual_arguments {
            plan.loops = super::loops::Loops::collect_for_plan(code, &baseline.operations);
        }
        Some(plan)
    }

    /// Verifies that every [`Step::VirtualArguments`] in the plan is strictly
    /// non-escaping: its class is never merged with a different live value at
    /// a CFG join, and every operation that reads it is either a pure copy,
    /// `.length`, indexed read `arguments[i]`, or cold `Step::Interpret`.
    fn validate_virtual_arguments(&mut self, code: &CodeBlock) -> bool {
        let mut varg_ops = Vec::new();
        for (op_index, op) in self.operations.iter().enumerate() {
            if matches!(op.step, Step::VirtualArguments(..)) {
                varg_ops.push(op_index);
            }
        }
        if varg_ops.is_empty() {
            return true;
        }
        let empty = FxHashSet::default();
        let classes = self.value_classes(0, &empty);
        let varg_classes: FxHashSet<u32> = varg_ops
            .iter()
            .map(|&op_index| classes.result(op_index, 0))
            .collect();
        let index_of = |pc: u32| self.operations.binary_search_by_key(&pc, |op| op.pc).ok();

        for (op_index, op) in self.operations.iter().enumerate() {
            let state = classes.state(op_index);
            let is_varg_reg = |register: RegisterOperand| {
                varg_classes.contains(&state[u32::from(register) as usize])
            };

            // Ensure no live virtual-arguments class is lost or mixed at a CFG merge.
            let after = classes.transfer_copy(op_index, op);
            let fallthrough = op.step.falls_through().then_some(op.next);
            for succ_pc in op.target.into_iter().chain(fallthrough) {
                if let Some(succ_idx) = index_of(succ_pc) {
                    let succ_op = &self.operations[succ_idx];
                    let succ_state = classes.state(succ_idx);
                    for (loc, &cls) in after.iter().enumerate() {
                        if !varg_classes.contains(&cls) || succ_state[loc] == cls {
                            continue;
                        }
                        let is_live = if loc < MAX_REGISTERS {
                            succ_op.live & (1_u64 << loc) != 0
                        } else if loc < ACCUMULATOR_LOCATION {
                            loc - MAX_REGISTERS < succ_op.depth
                        } else {
                            true
                        };
                        if is_live {
                            return false;
                        }
                    }
                }
            }

            match op.step {
                Step::Interpret
                | Step::Primitive(Primitive::Move(_, _))
                | Step::Accumulator(_)
                | Step::FromAccumulator(_)
                | Step::Push(_)
                | Step::Pop(_) => {}
                Step::Length(_, src, _) => {
                    if is_varg_reg(src) {
                        self.varg_length_pcs.insert(op.pc);
                    }
                }
                Step::Load(_, src, ic_index) => {
                    if is_varg_reg(src) {
                        if code.ic[ic_index].name != StaticJsStrings::LENGTH {
                            return false;
                        }
                        self.varg_length_pcs.insert(op.pc);
                    }
                }
                Step::LoadIndexed(_, _, key) => {
                    if is_varg_reg(key) {
                        return false;
                    }
                }
                Step::Call(argc) | Step::Construct(argc) => {
                    let first = op.depth - argc - 2;
                    for slot in first..op.depth {
                        if varg_classes.contains(&state[MAX_REGISTERS + slot]) {
                            return false;
                        }
                    }
                }
                Step::Return => {
                    if varg_classes.contains(&state[ACCUMULATOR_LOCATION]) {
                        return false;
                    }
                }
                _ => {
                    let mut reads = op.reads;
                    while reads != 0 {
                        let reg = reads.trailing_zeros() as usize;
                        reads &= reads - 1;
                        if reg < MAX_REGISTERS && varg_classes.contains(&state[reg]) {
                            return false;
                        }
                    }
                }
            }
        }
        self.has_virtual_arguments = true;
        true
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

    /// Fuses straight-line 3-way string concatenations (`(a + b) + c`, with an
    /// optional intervening `Step::Literal` loading `c`) into a single
    /// `Step::Concat3` allocation when at least one of `a`/`b` is statically
    /// known to be a string and the intermediate sum register is dead after the
    /// second addition.
    fn fuse_string_concats(&mut self) -> bool {
        let mut jump_targets = FxHashSet::default();
        for op in &self.operations {
            if let Some(target) = op.target {
                jump_targets.insert(target);
            }
        }
        let mut fused = Vec::with_capacity(self.operations.len());
        let mut fused_any = false;
        let mut known_string: u64 = 0;
        let mut i = 0;
        while i < self.operations.len() {
            let op = &self.operations[i];
            if jump_targets.contains(&op.pc) {
                known_string = 0;
            }
            if let Step::Primitive(Primitive::Binary(t, a, b, Binary::Add)) = op.step
                && op.target.is_none()
                && (known_string & ((1_u64 << u32::from(a)) | (1_u64 << u32::from(b)))) != 0
            {
                let t_bit = 1_u64 << u32::from(t);
                // Case A: Add(t, a, b); Literal(c, lit_idx); Add(dst, t, c)
                if i + 2 < self.operations.len() {
                    let mid = &self.operations[i + 1];
                    let op2 = &self.operations[i + 2];
                    if let Step::Literal(c, lit_idx) = mid.step
                        && let Step::Primitive(Primitive::Binary(dst, lhs2, rhs2, Binary::Add)) =
                            op2.step
                        && !jump_targets.contains(&mid.pc)
                        && !jump_targets.contains(&op2.pc)
                        && mid.pc == op.next
                        && op2.pc == mid.next
                        && op2.target.is_none()
                        && u32::from(c) != u32::from(t)
                        && u32::from(lhs2) == u32::from(t)
                        && u32::from(rhs2) == u32::from(c)
                        && (u32::from(t) == u32::from(dst)
                            || self.operations.get(i + 3).is_some_and(|next| {
                                next.pc == op2.next && (next.live & t_bit) == 0
                            }))
                    {
                        let reads = (1_u64 << u32::from(a)) | (1_u64 << u32::from(b));
                        let writes = (1_u64 << u32::from(dst)) | (1_u64 << u32::from(c));
                        fused.push(Operation {
                            pc: op.pc,
                            next: op2.next,
                            target: None,
                            depth: op.depth,
                            bindings: op.bindings.clone(),
                            step: Step::Concat3(dst, a, b, ConcatThird::Literal(c, lit_idx)),
                            reads,
                            writes,
                            live: 0,
                        });
                        known_string |= writes;
                        fused_any = true;
                        i += 3;
                        continue;
                    }
                }
                // Case B: Add(t, a, b); Add(dst, t, c)
                if i + 1 < self.operations.len() {
                    let op2 = &self.operations[i + 1];
                    if let Step::Primitive(Primitive::Binary(dst, lhs2, rhs2, Binary::Add)) =
                        op2.step
                        && !jump_targets.contains(&op2.pc)
                        && op2.pc == op.next
                        && op2.target.is_none()
                        && u32::from(lhs2) == u32::from(t)
                        && u32::from(rhs2) != u32::from(t)
                        && (u32::from(t) == u32::from(dst)
                            || self.operations.get(i + 2).is_some_and(|next| {
                                next.pc == op2.next && (next.live & t_bit) == 0
                            }))
                    {
                        let reads = (1_u64 << u32::from(a))
                            | (1_u64 << u32::from(b))
                            | (1_u64 << u32::from(rhs2));
                        let writes = 1_u64 << u32::from(dst);
                        fused.push(Operation {
                            pc: op.pc,
                            next: op2.next,
                            target: None,
                            depth: op.depth,
                            bindings: op.bindings.clone(),
                            step: Step::Concat3(dst, a, b, ConcatThird::Register(rhs2)),
                            reads,
                            writes,
                            live: 0,
                        });
                        known_string |= writes;
                        fused_any = true;
                        i += 2;
                        continue;
                    }
                }
            }
            match op.step {
                Step::Literal(dst, _) | Step::TypeOf(dst) => {
                    known_string |= 1_u64 << u32::from(dst);
                }
                Step::Primitive(Primitive::Move(dst, src)) => {
                    let dst_bit = 1_u64 << u32::from(dst);
                    if (known_string & (1_u64 << u32::from(src))) != 0 {
                        known_string |= dst_bit;
                    } else {
                        known_string &= !dst_bit;
                    }
                }
                Step::Primitive(Primitive::Binary(dst, lhs, rhs, Binary::Add))
                    if (known_string & ((1_u64 << u32::from(lhs)) | (1_u64 << u32::from(rhs))))
                        != 0 =>
                {
                    known_string |= 1_u64 << u32::from(dst);
                }
                _ => {
                    known_string &= !op.writes;
                }
            }
            if !op.step.falls_through() || op.target.is_some() {
                known_string = 0;
            }
            fused.push(op.clone());
            i += 1;
        }
        if fused_any {
            self.operations = fused;
        }
        fused_any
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
        if !self.is_pure_constructor_candidate() || self.operations.is_empty() {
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
                Step::Argument(dst, _)
                | Step::Literal(dst, _)
                | Step::FromAccumulator(dst)
                | Step::Global(dst, _, _)
                | Step::Captured(dst, _)
                | Step::Pop(Some(dst))
                | Step::EmptyObject(dst)
                | Step::NewArray(dst) => {
                    let bit = 1_u64 << u32::from(dst);
                    must_this &= !bit;
                    may_this &= !bit;
                }
                Step::Pop(None) | Step::Construct(_) | Step::Jump | Step::CheckReturn => {}
                Step::NewI32Array(dst, _, (tmp, _)) => {
                    let mask = (1_u64 << u32::from(dst)) | (1_u64 << u32::from(tmp));
                    must_this &= !mask;
                    may_this &= !mask;
                }
                Step::Load(dst, src, _) | Step::Length(dst, src, _) => {
                    if may_this & (1_u64 << u32::from(src)) != 0 {
                        return None;
                    }
                    let bit = 1_u64 << u32::from(dst);
                    must_this &= !bit;
                    may_this &= !bit;
                }
                Step::Push(src) => {
                    if may_this & (1_u64 << u32::from(src)) != 0 {
                        return None;
                    }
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
                self.operations.iter().enumerate().any(|(i, op)| {
                    self.can_return[i]
                        && matches!(op.step, Step::Construct(_))
                        && !constructs.contains_key(&op.pc)
                        && (header..=latch).contains(&op.pc)
                })
            })
    }

    /// The constant pool entries that the plan loads as literals.
    pub(super) fn literal_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.operations.iter().filter_map(|op| match op.step {
            Step::Literal(_, index) | Step::Concat3(_, _, _, ConcatThird::Literal(_, index)) => {
                Some(index)
            }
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
        self.operations
            .iter()
            .enumerate()
            .filter_map(|(i, op)| match op.step {
                Step::Construct(argc) if self.can_return[i] => Some((op.pc, argc)),
                _ => None,
            })
    }

    pub(super) fn call_sites(&self) -> impl Iterator<Item = u32> + '_ {
        self.operations
            .iter()
            .enumerate()
            .filter_map(|(i, op)| match op.step {
                Step::Call(_) if self.can_return[i] => Some(op.pc),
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

    /// Identifies `Step::Load` operations whose result dies along every path
    /// before any mutating, allocating, calling, returning, escaping, or
    /// loop-backedge operation. On the fast path these loads can pass the
    /// storage slot pointer directly as `owner`, skipping `borrow_object` and
    /// `clone_root`.
    fn compute_transient_loads(&mut self, code: &CodeBlock) {
        let len = self.operations.len();
        let mut seen = vec![0_u64; len];
        let mut worklist = Vec::new();
        for start_idx in 0..len {
            let is_indexed_load = matches!(self.operations[start_idx].step, Step::LoadIndexed(..));
            let captured_binding = match self.operations[start_idx].step {
                Step::Captured(_, binding) => Some(binding),
                _ => None,
            };
            let (Step::Load(dst, _, _)
            | Step::LoadIndexed(dst, _, _)
            | Step::Captured(dst, _)
            | Step::Global(dst, _, _)
            | Step::CaptureGlobalLocator(Some(dst), _, _)) = self.operations[start_idx].step
            else {
                continue;
            };
            let Ok(next_idx) = self
                .operations
                .binary_search_by_key(&self.operations[start_idx].next, |o| o.pc)
            else {
                continue;
            };
            seen.fill(0);
            worklist.clear();
            let dst_bit = 1_u64 << u32::from(dst);
            let initial = dst_bit & self.operations[next_idx].live;
            if initial != 0 {
                seen[next_idx] = initial;
                worklist.push((next_idx, initial));
            }
            let mut transient = true;
            let mut used_in_store = false;
            let mut crossed_backedge = false;
            while let Some((idx, tracked)) = worklist.pop() {
                let op = &self.operations[idx];
                let after = match op.step {
                    Step::Primitive(Primitive::Move(move_dst, move_src)) => {
                        let dst_m = 1_u64 << u32::from(move_dst);
                        let src_m = 1_u64 << u32::from(move_src);
                        if tracked & src_m != 0 {
                            tracked | dst_m
                        } else {
                            tracked & !dst_m
                        }
                    }
                    Step::Push(src) | Step::Accumulator(src) => {
                        if tracked & (1_u64 << u32::from(src)) != 0 {
                            transient = false;
                            break;
                        }
                        tracked
                    }
                    Step::Store(_, _, _) => {
                        if crossed_backedge {
                            transient = false;
                            break;
                        }
                        let next_live = self
                            .operations
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| self.operations[n].live);
                        if tracked & next_live != 0 {
                            transient = false;
                            break;
                        }
                        used_in_store = true;
                        0
                    }
                    Step::StoreIndexed(_, _, _) => {
                        if is_indexed_load {
                            if crossed_backedge {
                                transient = false;
                                break;
                            }
                            let next_live = self
                                .operations
                                .binary_search_by_key(&op.next, |o| o.pc)
                                .ok()
                                .map_or(u64::MAX, |n| self.operations[n].live);
                            if tracked & next_live != 0 {
                                transient = false;
                                break;
                            }
                            used_in_store = true;
                            0
                        } else {
                            tracked & !op.writes
                        }
                    }
                    Step::StoreCaptured(_, write_binding) => {
                        if captured_binding.is_some_and(|read_binding| {
                            code.bindings[read_binding].name()
                                == code.bindings[write_binding].name()
                        }) {
                            if crossed_backedge {
                                transient = false;
                                break;
                            }
                            let next_live = self
                                .operations
                                .binary_search_by_key(&op.next, |o| o.pc)
                                .ok()
                                .map_or(u64::MAX, |n| self.operations[n].live);
                            if tracked & next_live != 0 {
                                transient = false;
                                break;
                            }
                            used_in_store = true;
                            0
                        } else {
                            tracked & !op.writes
                        }
                    }
                    Step::Load(_, _, _)
                    | Step::Length(_, _, _)
                    | Step::LoadIndexed(_, _, _)
                    | Step::Global(_, _, _)
                    | Step::Captured(_, _)
                    | Step::Literal(_, _)
                    | Step::This(_)
                    | Step::Argument(_, _)
                    | Step::FromAccumulator(_)
                    | Step::Pop(_)
                    | Step::PopBinding
                    | Step::CheckReturn
                    | Step::TypeOf(_)
                    | Step::InstanceOf(_, _, _)
                    | Step::Remainder(_, _, _)
                    | Step::Equal(_, _, _, _, _)
                    | Step::CaseBranch(_, _)
                    | Step::Not(_)
                    | Step::Negate(_)
                    | Step::Int32(_, _)
                    | Step::Primitive(_)
                    | Step::Jump => tracked & !op.writes,
                    _ => {
                        transient = false;
                        break;
                    }
                };
                if after == 0 {
                    continue;
                }
                if let Some(target_pc) = op.target {
                    if target_pc <= op.pc {
                        if used_in_store {
                            transient = false;
                            break;
                        }
                        crossed_backedge = true;
                    }
                    if let Ok(t_idx) = self.operations.binary_search_by_key(&target_pc, |o| o.pc) {
                        let next_tracked = after & self.operations[t_idx].live;
                        if next_tracked & !seen[t_idx] != 0 {
                            seen[t_idx] |= next_tracked;
                            worklist.push((t_idx, seen[t_idx]));
                        }
                    } else {
                        transient = false;
                        break;
                    }
                }
                if op.step.falls_through() {
                    if let Ok(n_idx) = self.operations.binary_search_by_key(&op.next, |o| o.pc) {
                        let next_tracked = after & self.operations[n_idx].live;
                        if next_tracked & !seen[n_idx] != 0 {
                            seen[n_idx] |= next_tracked;
                            worklist.push((n_idx, seen[n_idx]));
                        }
                    } else {
                        transient = false;
                        break;
                    }
                }
            }
            if transient {
                let pc = self.operations[start_idx].pc;
                if used_in_store {
                    self.store_transient_loads.insert(pc);
                } else {
                    self.transient_loads.insert(pc);
                }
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
            let Some(first) = call.depth.checked_sub(argc + 2) else {
                continue;
            };
            let mut pos = position;
            let mut pure_push_args = true;
            while pos > 0 {
                let prev = &self.operations[pos - 1];
                let curr = &self.operations[pos];
                // A different predecessor could bypass the load or an operand
                // push and use a selector from an earlier iteration.
                if !prev.step.falls_through() || prev.next != curr.pc || targets.contains(&curr.pc)
                {
                    break;
                }
                pos -= 1;
                let op = &self.operations[pos];
                if op.depth >= first + 2 {
                    if !matches!(op.step, Step::Push(_)) {
                        pure_push_args = false;
                    }
                    continue;
                }
                if op.depth != first + 1 {
                    break;
                }
                if pos < 2 {
                    break;
                }
                let load_op = &self.operations[pos - 2];
                let receiver_push = &self.operations[pos - 1];
                let function_push = op;
                if !load_op.step.falls_through()
                    || load_op.next != receiver_push.pc
                    || targets.contains(&receiver_push.pc)
                    || !receiver_push.step.falls_through()
                    || receiver_push.next != function_push.pc
                    || targets.contains(&function_push.pc)
                {
                    break;
                }
                let Step::Load(dst, receiver, index) = load_op.step else {
                    break;
                };
                if matches!(receiver_push.step, Step::Push(reg) if u32::from(reg) == u32::from(receiver))
                    && matches!(function_push.step, Step::Push(reg) if u32::from(reg) == u32::from(dst))
                    && u32::from(receiver) != u32::from(dst)
                {
                    let dst_idx = u32::from(dst);
                    let dst_bit = 1_u64 << dst_idx;
                    let elidable = pure_push_args
                        && self.operations[(pos + 1)..position].iter().all(
                            |arg| !matches!(arg.step, Step::Push(r) if u32::from(r) == dst_idx),
                        )
                        && (self.live_registers(call.pc) & dst_bit) == 0
                        && (self.live_registers(call.next) & dst_bit) == 0;
                    self.methods.insert(
                        call.pc,
                        MethodLoad {
                            pc: load_op.pc,
                            index,
                            elidable,
                        },
                    );
                }
                break;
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
    /// Guaranteed canonical `TYPE_NAMES[0..8]` string from `Tier::type_names`.
    TypeName,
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
                (Self::TypeName, Self::TypeName) => Self::TypeName,
                (Self::String | Self::TypeName, Self::String | Self::TypeName) => Self::String,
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
    call_results: FxHashMap<u32, KnownType>,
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

    pub(super) fn call_result(&self, pc: u32) -> KnownType {
        self.call_results
            .get(&pc)
            .copied()
            .unwrap_or(KnownType::Any)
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
            Step::TypeOf(_) => KnownType::TypeName,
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
            Step::Concat3(..) => KnownType::String,
            _ => KnownType::Any,
        }
    }
}

impl Plan {
    /// Computes forward static [`KnownType`] information for every operation in
    /// the plan, propagating `input_types` from an inlined caller when present
    /// and respecting `opaque` OSR resume points.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn value_types(
        &self,
        function: &Function,
        selected: &Selected,
        input_types: &[KnownType],
        opaque: &FxHashSet<u32>,
        argc: usize,
        skip_const_globals: &FxHashSet<(usize, u32)>,
        self_return_type: KnownType,
    ) -> ValueTypes {
        let len = self.operations.len();
        let mut entries = vec![[KnownType::Bottom; VALUE_LOCATIONS]; len];
        let mut call_results = FxHashMap::default();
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
        let strict = function.code().strict();
        while let Some(index) = pending.pop() {
            queued[index] = false;
            let op = &self.operations[index];
            let mut state = entries[index];
            let reg = |r: RegisterOperand| u32::from(r) as usize;
            match op.step {
                Step::This(dst) => {
                    let ty = input_types.first().copied().unwrap_or(KnownType::Any);
                    state[reg(dst)] = if strict { ty } else { ty.refine_object() };
                }
                Step::Global(dst, _, Some(cache))
                | Step::CaptureGlobalLocator(Some(dst), _, Some(cache)) => {
                    state[reg(dst)] = function
                        .global_primitive_const(cache)
                        .filter(|(access, _)| {
                            !skip_const_globals.contains(&(access.object, access.field.index))
                        })
                        .map_or(KnownType::Any, |(_, bits)| KnownType::Const(bits));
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
                Step::EmptyObject(dst)
                | Step::NewArray(dst)
                | Step::GetFunction(dst, _)
                | Step::VirtualArguments(dst, _) => {
                    state[reg(dst)] = KnownType::Object;
                }
                Step::Length(dst, _, _) | Step::Load(dst, _, _)
                    if self.varg_length_pcs.contains(&op.pc) =>
                {
                    state[reg(dst)] = KnownType::Const(JsValue::new(argc as i32).jit_bits());
                }
                Step::NewI32Array(dst, _, (tmp, last_val)) => {
                    state[reg(dst)] = KnownType::Object;
                    state[reg(tmp)] = KnownType::Const(JsValue::new(last_val).jit_bits());
                }
                Step::Concat3(dst, _, _, third) => {
                    if let ConcatThird::Literal(c, index) = third
                        && u32::from(c) != u32::from(dst)
                    {
                        state[reg(c)] = if type_name_index(&function.literals[&index]).is_some() {
                            KnownType::TypeName
                        } else {
                            KnownType::String
                        };
                    }
                    state[reg(dst)] = KnownType::String;
                }
                Step::Literal(dst, index) => {
                    state[reg(dst)] = if type_name_index(&function.literals[&index]).is_some() {
                        KnownType::TypeName
                    } else {
                        KnownType::String
                    };
                }
                Step::TypeOf(val) => state[reg(val)] = KnownType::TypeName,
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
                            Intrinsic::Sqrt | Intrinsic::MathRandom => KnownType::Float,
                            Intrinsic::Floor
                            | Intrinsic::Ceil
                            | Intrinsic::Trunc
                            | Intrinsic::Abs
                            | Intrinsic::Min
                            | Intrinsic::Max
                            | Intrinsic::MathPow
                            | Intrinsic::StringCharCodeAt => KnownType::Number,
                            Intrinsic::StringCharAt | Intrinsic::String => KnownType::String,
                            Intrinsic::ArrayPop => KnownType::Any,
                        }
                    } else if let Some(site) = selected.calls.get(&op.pc)
                        && !site.boundary
                        && !site.targets.is_empty()
                    {
                        let mut joined = KnownType::Bottom;
                        let mut call_inputs_opt: Option<Vec<KnownType>> = None;
                        for target in &site.targets {
                            let ty = match target {
                                Call::Inline(callee, callee_selected) => {
                                    let call_inputs = call_inputs_opt.get_or_insert_with(|| {
                                        if site.fn_call.is_some() {
                                            let mut inputs =
                                                Vec::with_capacity(argc.saturating_sub(1) + 2);
                                            if argc >= 1 {
                                                inputs.push(state[MAX_REGISTERS + first + 2]);
                                            } else {
                                                inputs.push(KnownType::Const(
                                                    JsValue::undefined().jit_bits(),
                                                ));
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
                                        }
                                    });
                                    callee
                                        .plan
                                        .value_types(
                                            callee,
                                            callee_selected,
                                            call_inputs,
                                            &empty_opaque,
                                            callee.key.arguments,
                                            skip_const_globals,
                                            self_return_type,
                                        )
                                        .return_type()
                                }
                                Call::Native(_, _, _, Some(st)) => st.return_type.get(),
                                Call::SelfRecursive(_) => self_return_type,
                                Call::Native(_, _, _, None) | Call::NativeVmFrame(..) => {
                                    KnownType::Any
                                }
                            };
                            joined = joined.join(ty);
                            if joined == KnownType::Any {
                                break;
                            }
                        }
                        joined
                    } else {
                        KnownType::Any
                    };
                    call_results.insert(
                        op.pc,
                        if result_type == KnownType::Bottom {
                            KnownType::Any
                        } else {
                            result_type
                        },
                    );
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
            call_results,
        }
    }
}

enum Call {
    Inline(Gc<Function>, Box<Selected>),
    Native(
        Gc<Function>,
        Rc<NativeTarget>,
        bool,
        Option<Rc<ShapeTarget>>,
    ),
    NativeVmFrame(Gc<Function>, Rc<NativeTarget>),
    SelfRecursive(Gc<Function>),
}

impl Call {
    fn function(&self) -> &Gc<Function> {
        match self {
            Self::Inline(function, _)
            | Self::Native(function, ..)
            | Self::NativeVmFrame(function, _)
            | Self::SelfRecursive(function) => function,
        }
    }
}

#[derive(Clone, Copy)]
struct MethodLoad {
    pc: u32,
    index: usize,
    elidable: bool,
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
    ctor_bits: u64,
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
    expected_target_obj: JsObject,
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
    expected_target_obj: JsObject,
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
    preserves_shapes: bool,
    preserves_shapes_as_staged_ctor: bool,
    stable_shape_preservation: bool,
    stable_shape_preservation_as_staged_ctor: bool,
    may_allocate_gc: bool,
    written_globals: WrittenGlobals,
    written_properties: WrittenProperties,
    written_properties_as_staged_ctor: WrittenProperties,
    written_captured: WrittenProperties,
}

impl Selected {
    fn retains_frame(&self, plan: &Plan) -> bool {
        self.materializes
            && plan
                .operations
                .iter()
                .enumerate()
                .filter(|(i, op)| {
                    plan.can_return[*i]
                        && match op.step {
                            Step::Construct(_) => !self.constructs.contains_key(&op.pc),
                            Step::Call(_) => {
                                self.boundary_calls.contains(&op.pc)
                                    || self.calls.get(&op.pc).is_some_and(|site| site.boundary)
                            }
                            _ => false,
                        }
                })
                .nth(1)
                .is_some()
    }
}

/// Select out-of-line dependencies to compile before a hot caller. A
/// polymorphic site needs its alternatives available together. Inside those
fn lookup_ordinary_property_chain(object: &JsObject, key: &PropertyKey) -> Option<JsValue> {
    let mut current = Some(object.clone());
    for _ in 0..4 {
        let obj = current?;
        if !obj.uses_ordinary_property_reads() {
            return None;
        }
        let borrowed = obj.try_borrow().ok()?;
        if let Some(slot) = borrowed.shape().lookup(key) {
            if slot.attributes.is_accessor_descriptor() {
                return None;
            }
            return borrowed
                .properties()
                .storage
                .get(slot.index as usize)
                .cloned();
        }
        current = borrowed.shape().prototype();
    }
    None
}

fn cached_values_for_origin(
    function: &Function,
    classes: &ValueClasses,
    origin: usize,
    depth: usize,
) -> ArrayVec<JsValue, 8> {
    let mut values = ArrayVec::new();
    if depth == 0 {
        return values;
    }
    match function.plan.operations[origin].step {
        Step::Load(_, src, ic_index) => {
            if let Some((_, Some(snapshot))) = function.string_prototype_slot(ic_index) {
                drop(values.try_push((*snapshot).clone()));
            }
            for slot in function.code().ic[ic_index].native_inherited_slots() {
                if values.try_push((*slot.value).clone()).is_err() {
                    break;
                }
            }
            if values.is_empty()
                && let Some(ClassOrigin::Result(src_origin)) =
                    classes.origin(classes.register(origin, src))
            {
                let key = function.code().ic[ic_index].name.clone().into();
                for parent in cached_values_for_origin(function, classes, src_origin, depth - 1) {
                    if let Some(object) = parent.as_object_borrowed()
                        && let Some(found) = lookup_ordinary_property_chain(&object, &key)
                        && values.try_push(found).is_err()
                    {
                        break;
                    }
                }
            }
        }
        Step::Global(_, binding_index, cache) => {
            let key: PropertyKey = if let Some(cache) = cache {
                function.code().ic[cache].name.clone().into()
            } else {
                function.code().bindings[binding_index]
                    .name()
                    .clone()
                    .into()
            };
            let global = function.realm.global_object();
            if let Some(found) = lookup_ordinary_property_chain(global, &key) {
                drop(values.try_push(found));
            }
        }
        _ => {}
    }
    values
}

/// Seed unobserved call, construct, and intrinsic sites from already-populated
/// inline caches and global slots so a function compiled before running in the
/// baseline tier discovers its callees on its first version instead of exiting
/// and recompiling once per call site.
pub(super) fn seed_feedback(tier: &mut Tier, function: &Function) {
    let code_id = function.code().debug_id;
    let has_unobserved = function.plan.operations.iter().enumerate().any(|(i, op)| {
        function.plan.can_return[i]
            && match op.step {
                Step::Call(_) => {
                    let site = (code_id, op.pc);
                    !tier.sites.contains_key(&site)
                        && !tier.fn_call_sites.contains_key(&site)
                        && !tier.intrinsics.contains_key(&site)
                        && !tier.boundary_calls.contains(&site)
                }
                Step::Construct(_) => {
                    let site = (code_id, op.pc);
                    !tier.construct_sites.contains_key(&site)
                        && !tier.boundary_calls.contains(&site)
                }
                _ => false,
            }
    });
    if !has_unobserved {
        return;
    }

    let classes = function
        .plan
        .value_classes(function.key.arguments + 2, &FxHashSet::default());
    for (op_index, op) in function.plan.operations.iter().enumerate() {
        if !function.plan.can_return[op_index] {
            continue;
        }
        let site = (code_id, op.pc);
        match op.step {
            Step::Call(argc) => {
                if tier.sites.contains_key(&site)
                    || tier.fn_call_sites.contains_key(&site)
                    || tier.intrinsics.contains_key(&site)
                    || tier.boundary_calls.contains(&site)
                {
                    continue;
                }
                let first = op.depth - argc - 2;
                let Some(ClassOrigin::Result(origin)) =
                    classes.origin(classes.operand(op_index, first + 1))
                else {
                    continue;
                };
                for val in cached_values_for_origin(function, &classes, origin, 6) {
                    if let Some(kind) = Intrinsic::of(&val, argc) {
                        if tier.intrinsics.len() < super::MAX_SITES {
                            tier.intrinsics.entry(site).or_insert((val, kind));
                        }
                        break;
                    }
                    #[cfg(not(feature = "trace"))]
                    if val
                        .as_object_borrowed()
                        .is_some_and(|obj| BuiltInFunctionObject::is_call(&obj))
                    {
                        if let Some(ClassOrigin::Result(target_origin)) =
                            classes.origin(classes.operand(op_index, first))
                        {
                            let target_argc = argc.saturating_sub(1);
                            for target_val in
                                cached_values_for_origin(function, &classes, target_origin, 6)
                            {
                                let Some(key) = Key::from_value(&target_val, target_argc) else {
                                    continue;
                                };
                                let Some(candidate) = Tier::remember_function(
                                    &mut tier.functions,
                                    &mut tier.stats,
                                    &tier.max_frame_stack,
                                    tier.threshold,
                                    &function.realm,
                                    key,
                                    &target_val,
                                ) else {
                                    continue;
                                };
                                if !candidate
                                    .function
                                    .same_origin(&function.realm, function.runnable.as_ref())
                                    || (argc == 0 && !candidate.function.code().strict())
                                {
                                    continue;
                                }
                                Tier::observe_fn_call_site(
                                    &mut tier.fn_call_sites,
                                    code_id,
                                    op.pc,
                                    &val,
                                    key,
                                );
                            }
                        }
                        continue;
                    }
                    let Some(key) = Key::from_value(&val, argc) else {
                        continue;
                    };
                    let Some(candidate) = Tier::remember_function(
                        &mut tier.functions,
                        &mut tier.stats,
                        &tier.max_frame_stack,
                        tier.threshold,
                        &function.realm,
                        key,
                        &val,
                    ) else {
                        continue;
                    };
                    if !candidate
                        .function
                        .same_origin(&function.realm, function.runnable.as_ref())
                    {
                        continue;
                    }
                    Tier::observe(&mut tier.sites, code_id, op.pc, key);
                }
            }
            Step::Construct(argc) => {
                if tier.construct_sites.contains_key(&site) || tier.boundary_calls.contains(&site) {
                    continue;
                }
                let first = op.depth - argc - 2;
                let Some(ClassOrigin::Result(origin)) =
                    classes.origin(classes.operand(op_index, first + 1))
                else {
                    continue;
                };
                for val in cached_values_for_origin(function, &classes, origin, 6) {
                    if let Some(target) = tier.classify_construct_target(
                        &function.realm,
                        function.runnable.as_ref(),
                        &val,
                        argc,
                    ) {
                        Tier::observe_construct_site(
                            &mut tier.construct_sites,
                            code_id,
                            op.pc,
                            target,
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

/// dependencies, both single- and multiple-target calls can need native code.
pub(super) fn dependencies(tier: &Tier, function: &Function, nested: bool) -> Vec<Gc<Function>> {
    let mut dependencies = Vec::new();
    let mut visited = vec![function.key];
    let loop_root = is_poly_pure_loop_root(tier, function);
    let total_budget = inline_budget(tier, function, loop_root);
    let mut remaining_budget = total_budget.saturating_sub(function.plan.operations.len());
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
        loop_root,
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
    loop_root: bool,
    depth: usize,
    visited: &mut Vec<Key>,
    remaining_budget: &mut usize,
    dependencies: &mut Vec<Gc<Function>>,
) {
    for (op_index, op) in function.plan.operations.iter().enumerate() {
        if !function.plan.can_return[op_index] {
            continue;
        }
        match op.step {
            Step::Call(argc) => {
                let Some((targets, call_argc, is_fn_call)) =
                    (match tier.sites.get(&(function.code().debug_id, op.pc)) {
                        Some(Feedback::Targets(targets)) => Some((targets, argc, false)),
                        _ => match tier.fn_call_sites.get(&(function.code().debug_id, op.pc)) {
                            Some((_, Feedback::Targets(targets))) => {
                                Some((targets, argc.saturating_sub(1), true))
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
                        && depth == 0
                        && targets.len() < 2
                        && !candidate.dependency_refresh
                        && candidate.calls < tier.threshold / 2
                    {
                        continue;
                    }
                    let callee = &candidate.function;
                    if key.arguments != call_argc
                        || (callee.plan.needs_vm_frame && !callee.plan.lazy_vm_env)
                        || !callee.same_origin(&function.realm, function.runnable.as_ref())
                    {
                        continue;
                    }
                    let callee_ops = callee.plan.operations.len();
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
                    let mono_inlineable = targets.len() == 1
                        && !is_fn_call
                        && (callee.plan.mono_inlineable()
                            || constructs_final_shape_init(tier, callee));
                    let poly_inlineable = (2..=4).contains(&targets.len())
                        && !is_fn_call
                        && depth < 2
                        && if loop_root {
                            callee.plan.loop_root_poly_inlineable()
                                || (targets.len() == 2
                                    && loop_root_poly_ctor_inlineable(tier, callee))
                        } else {
                            callee.plan.poly_inlineable()
                        };
                    let inlineable = tier.can_inline_callee(candidate);
                    let extra_inlineable = !inlineable
                        && (mono_inlineable || poly_inlineable)
                        && !tier.has_unresolved_construct(callee)
                        && !tier.has_boundary_call(callee)
                        && !candidate.target.materializes.get()
                        && !candidate
                            .artifact
                            .as_ref()
                            .is_some_and(|artifact| artifact.may_materialize());
                    let max_depth = if loop_root {
                        MAX_INLINE_DEPTH + 2
                    } else {
                        MAX_INLINE_DEPTH
                    };
                    let estimated_cost = callee_ops
                        + if callee.plan.has_nested_calls {
                            MAX_INLINE_BYTECODES
                        } else {
                            0
                        };
                    let exceeds_inline_budget =
                        callee_is_recursive || estimated_cost > *remaining_budget;
                    if (inlineable || extra_inlineable) && !callee_is_recursive {
                        *remaining_budget = remaining_budget.saturating_sub(estimated_cost);
                    }
                    if (!inlineable
                        || exceeds_inline_budget
                        || depth >= max_depth
                        || candidate.dependency_refresh)
                        && !dependencies
                            .iter()
                            .any(|existing| Gc::ptr_eq(existing, callee))
                    {
                        dependencies.push(Gc::clone(callee));
                    }
                    if (inlineable || extra_inlineable)
                        && !callee_is_recursive
                        && depth < max_depth
                        && callee_ops <= *remaining_budget + estimated_cost
                    {
                        visited.push(*key);
                        collect_dependencies(
                            tier,
                            callee,
                            nested,
                            caller_refreshing,
                            loop_root,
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
                    || callee.plan.needs_vm_frame
                    || (is_direct && !callee.code().has_prototype_property())
                    || !callee.same_origin(&function.realm, function.runnable.as_ref())
                    || tier.has_unresolved_construct(callee)
                {
                    continue;
                }
                let callee_materializes = !is_pure_candidate
                    && (tier.has_boundary_call(callee)
                        || candidate.target.materializes.get()
                        || candidate
                            .artifact
                            .as_ref()
                            .is_some_and(|artifact| artifact.may_materialize()));
                let callee_ops = callee.plan.operations.len();
                let staged_cost = if is_pure_candidate && callee.plan.final_shape_init.is_some() {
                    callee_ops.min(8)
                } else {
                    callee_ops
                };
                let may_exceed_inline_budget =
                    staged_cost > *remaining_budget || callee.plan.pure_constructor_with_construct;
                let inlineable = !callee_materializes && tier.can_inline_callee(candidate);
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
                        loop_root,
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

fn constructs_final_shape_init_kind(
    tier: &Tier,
    function: &Function,
    apply_forward_only: bool,
) -> bool {
    if !function.plan.mono_ctor_inlineable() || tier.has_unresolved_construct(function) {
        return false;
    }
    let code_id = function.code().debug_id;
    function.plan.construct_sites().any(|(pc, argc)| {
        let Some(ConstructFeedback::Target(target)) = tier.construct_sites.get(&(code_id, pc))
        else {
            return false;
        };
        let returns_result = match target {
            ConstructTarget::Direct { .. } if !apply_forward_only => true,
            #[cfg(not(feature = "trace"))]
            ConstructTarget::ApplyForward { forward, .. } => forward.returns_result,
            ConstructTarget::Direct { .. } | ConstructTarget::Array { .. } => return false,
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
        ctor.plan
            .final_shape_init
            .as_ref()
            .is_some_and(|init| !returns_result || init.returns_non_object)
    })
}

fn constructs_final_shape_init(tier: &Tier, function: &Function) -> bool {
    constructs_final_shape_init_kind(tier, function, false)
}

fn loop_root_poly_ctor_inlineable(tier: &Tier, function: &Function) -> bool {
    if function.plan.needs_vm_frame
        || !function.plan.loops.is_empty()
        || function.plan.bytecodes > 180
        || tier.has_unresolved_construct(function)
    {
        return false;
    }
    let code_id = function.code().debug_id;
    function.plan.construct_sites().any(|(pc, argc)| {
        let Some(ConstructFeedback::Target(target)) = tier.construct_sites.get(&(code_id, pc))
        else {
            return false;
        };
        let returns_result = match target {
            ConstructTarget::Direct { .. } => true,
            #[cfg(not(feature = "trace"))]
            ConstructTarget::ApplyForward { forward, .. } => forward.returns_result,
            ConstructTarget::Array { .. } => return false,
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
        candidate.function.plan.is_pure_constructor_candidate()
            && candidate
                .function
                .plan
                .final_shape_init
                .as_ref()
                .is_some_and(|init| !returns_result || init.returns_non_object)
    })
}

fn has_poly_call_site(tier: &Tier, function: &Function) -> bool {
    let caller_code = function.code().debug_id;
    function.plan.operations.iter().any(|op| {
        matches!(op.step, Step::Call(_))
            && matches!(
                tier.sites.get(&(caller_code, op.pc)),
                Some(Feedback::Targets(targets))
                    if (2..=4).contains(&targets.len())
            )
    })
}

fn is_poly_pure_loop_root(tier: &Tier, function: &Function) -> bool {
    if function.plan.needs_vm_frame
        || !function.plan.has_loop_count
        || function.plan.operations.len() > 96
        || tier.has_unresolved_construct(function)
    {
        return false;
    }
    if has_poly_call_site(tier, function) {
        return true;
    }
    let caller_code = function.code().debug_id;
    function.plan.operations.iter().any(|op| {
        if !matches!(op.step, Step::Call(_)) {
            return false;
        }
        let Some(Feedback::Targets(targets)) = tier.sites.get(&(caller_code, op.pc)) else {
            return false;
        };
        targets.len() == 1
            && tier
                .functions
                .get(&targets[0])
                .and_then(|entry| entry.as_ref())
                .is_some_and(|entry| has_poly_call_site(tier, &entry.function))
    })
}

fn inline_budget(tier: &Tier, function: &Function, loop_root: bool) -> usize {
    let caller_code = function.code().debug_id;
    let mut has_virtual_call = false;
    let mut has_apply_forward_virtual_call = false;
    for op in &function.plan.operations {
        if !matches!(op.step, Step::Call(_)) {
            continue;
        }
        let Some(Feedback::Targets(targets)) = tier.sites.get(&(caller_code, op.pc)) else {
            continue;
        };
        if targets.len() == 2 && loop_root {
            if targets.iter().all(|key| {
                tier.functions
                    .get(key)
                    .and_then(|entry| entry.as_ref())
                    .is_some_and(|entry| loop_root_poly_ctor_inlineable(tier, &entry.function))
            }) {
                has_apply_forward_virtual_call = true;
                break;
            }
            continue;
        }
        if targets.len() != 1 {
            continue;
        }
        let Some(Some(entry)) = tier.functions.get(&targets[0]) else {
            continue;
        };
        if constructs_final_shape_init_kind(tier, &entry.function, true) {
            has_apply_forward_virtual_call = true;
            break;
        }
        if constructs_final_shape_init(tier, &entry.function) {
            has_virtual_call = true;
        }
    }
    let extra = if has_apply_forward_virtual_call {
        APPLY_FORWARD_INLINE_BUDGET
    } else if has_virtual_call {
        LARGE_FUNCTION_INLINE_BUDGET
    } else {
        0
    };
    let base = if loop_root {
        LOOP_ROOT_INLINE_BUDGET
    } else {
        MAX_EXPANDED_BYTECODES
    };
    base.max(function.plan.operations.len() + extra)
}

pub(super) fn is_speculative_store_ic(
    ic_fallback_sites: &FxHashSet<(u64, u32)>,
    function: &Function,
    pc: u32,
    index: usize,
) -> bool {
    if ic_fallback_sites.contains(&(function.code().debug_id, pc)) {
        return false;
    }
    let ic = &function.code().ic[index];
    if ic.megamorphic.get() {
        return false;
    }
    let own = ic.native_own_snapshots();
    !own.is_empty() && !own.is_full() && own.iter().all(|entry| entry.writable)
}

pub(super) fn site_skipped_for_calls(site: &super::loops::Site, selected: &Selected) -> bool {
    site.has_js_calls()
        && site.call_pcs().any(|pc| {
            if let Some(c) = selected.calls.get(&pc) {
                !c.targets.is_empty()
                    && c.targets.iter().all(|t| match t {
                        Call::Inline(callee, ..) | Call::Native(callee, ..) => {
                            !super::loops::is_inlinable_callee(callee.code())
                        }
                        Call::SelfRecursive(..) | Call::NativeVmFrame(..) => true,
                    })
            } else {
                !site.can_loop_without_pc(pc)
                    && !selected.boundary_calls.contains(&pc)
                    && !selected.intrinsics.contains_key(&pc)
                    && !site.call_has_named_or_global_callee(pc)
            }
        })
}

pub(super) fn estimate_shape_target(
    tier: &Tier,
    function: &Gc<Function>,
) -> Option<(WrittenGlobals, WrittenProperties, WrittenProperties)> {
    fn visit(
        tier: &Tier,
        function: &Function,
        staged_ctor: bool,
        visited: &mut FxHashSet<(Key, bool)>,
        written: &mut WrittenGlobals,
        written_props: &mut WrittenProperties,
        written_captured: &mut WrittenProperties,
    ) -> bool {
        if !visited.insert((function.key, staged_ctor)) {
            return true;
        }
        if function.plan.needs_vm_frame
            || function
                .plan
                .loops
                .iter()
                .any(super::loops::Site::has_js_calls)
        {
            return false;
        }
        if tier.has_boundary_call(function) {
            return false;
        }
        let staged_pcs = staged_ctor
            .then(|| {
                function
                    .plan
                    .final_shape_init
                    .as_ref()
                    .map(|init| &init.pc_to_slot)
            })
            .flatten();
        if staged_ctor && staged_pcs.is_none() {
            return false;
        }
        let code = function.code();
        for (op_index, op) in function.plan.operations.iter().enumerate() {
            if !function.plan.can_return[op_index] {
                continue;
            }
            match op.step {
                Step::Store(_, _, _) => {
                    if staged_pcs.is_some_and(|pcs| pcs.contains_key(&op.pc)) {
                        // Writes only to the freshly staged `this` object.
                    } else {
                        return false;
                    }
                }
                Step::StoreIndexed(..) => {
                    written_props.insert(&StaticJsStrings::LENGTH);
                }
                Step::DefineOwnProperty(..)
                | Step::PushArray(..)
                | Step::DefVar(..)
                | Step::DefInitVar(..)
                | Step::PutLexical(..) => return false,
                Step::StoreCaptured(_, binding) => {
                    written_captured.insert(code.bindings[binding].name());
                }
                Step::StoreGlobal(_, _, Some(cache)) => {
                    if let Some(access) = function.global_writable_slot(cache) {
                        written.insert((access.object, access.field.index));
                    } else {
                        *written = WrittenGlobals::All;
                        *written_captured = WrittenProperties::All;
                    }
                }
                Step::StoreGlobal(_, _, None) => {
                    *written = WrittenGlobals::All;
                    *written_captured = WrittenProperties::All;
                }
                Step::StoreCapturedGlobal(_, BindingRef::Global { ic_index }) => {
                    if let Some(access) = function.global_writable_slot(ic_index as usize) {
                        written.insert((access.object, access.field.index));
                    } else {
                        *written = WrittenGlobals::All;
                        *written_captured = WrittenProperties::All;
                    }
                }
                Step::StoreCapturedGlobal(_, BindingRef::Captured { binding_index }) => {
                    written_captured.insert(code.bindings[binding_index as usize].name());
                }
                Step::Construct(_) => {
                    match tier.construct_sites.get(&(function.code().debug_id, op.pc)) {
                        Some(ConstructFeedback::Target(ConstructTarget::Array { .. })) | None => {}
                        Some(ConstructFeedback::Target(ConstructTarget::Direct { key })) => {
                            let Some(Some(candidate)) = tier.functions.get(key) else {
                                continue;
                            };
                            if !visit(
                                tier,
                                &candidate.function,
                                true,
                                visited,
                                written,
                                written_props,
                                written_captured,
                            ) {
                                return false;
                            }
                        }
                        #[cfg(not(feature = "trace"))]
                        Some(ConstructFeedback::Target(ConstructTarget::ApplyForward {
                            target_key,
                            ..
                        })) => {
                            let Some(Some(candidate)) = tier.functions.get(target_key) else {
                                continue;
                            };
                            if !visit(
                                tier,
                                &candidate.function,
                                true,
                                visited,
                                written,
                                written_props,
                                written_captured,
                            ) {
                                return false;
                            }
                        }
                        Some(ConstructFeedback::Polymorphic) => return false,
                    }
                }
                Step::Call(argc) => {
                    if let Some((_, kind)) = tier.intrinsics.get(&(function.code().debug_id, op.pc))
                        && kind.arguments() == argc
                    {
                        if matches!(kind, Intrinsic::ArrayPush | Intrinsic::ArrayPop) {
                            written_props.insert(&StaticJsStrings::LENGTH);
                        }
                        continue;
                    }
                    let targets = match tier.sites.get(&(function.code().debug_id, op.pc)) {
                        Some(Feedback::Targets(targets)) => Some((targets, argc)),
                        _ => match tier.fn_call_sites.get(&(function.code().debug_id, op.pc)) {
                            Some((_, Feedback::Targets(targets))) => {
                                Some((targets, argc.saturating_sub(1)))
                            }
                            _ => None,
                        },
                    };
                    if let Some((targets, call_argc)) = targets {
                        for &key in targets {
                            if call_argc != key.arguments {
                                continue;
                            }
                            let Some(Some(candidate)) = tier.functions.get(&key) else {
                                continue;
                            };
                            if let Some(st) = &candidate.shape_target
                                && !st.retired.get()
                            {
                                written.union_with(&st.written_globals);
                                written_props.union_with(&st.written_properties);
                                written_captured.union_with(&st.written_captured);
                                continue;
                            }
                            if let Some(artifact) = &candidate.artifact
                                && artifact.enabled.get() != 0
                            {
                                return false;
                            }
                            if !visit(
                                tier,
                                &candidate.function,
                                false,
                                visited,
                                written,
                                written_props,
                                written_captured,
                            ) {
                                return false;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        true
    }

    let mut visited = FxHashSet::default();
    let mut written = WrittenGlobals::empty();
    let mut written_props = WrittenProperties::empty();
    let mut written_captured = WrittenProperties::empty();
    visit(
        tier,
        function,
        false,
        &mut visited,
        &mut written,
        &mut written_props,
        &mut written_captured,
    )
    .then_some((written, written_props, written_captured))
}

pub(super) fn select(tier: &Tier, function: &Gc<Function>, compiling: &[Key]) -> Option<Selected> {
    let mut ancestors = vec![function.key];
    let loop_root = is_poly_pure_loop_root(tier, function);
    let mut budget = inline_budget(tier, function, loop_root);
    choose(
        tier,
        function.key,
        function,
        compiling,
        loop_root,
        &mut ancestors,
        &mut budget,
    )
}

fn choose(
    tier: &Tier,
    root: Key,
    function: &Function,
    compiling: &[Key],
    loop_root: bool,
    ancestors: &mut Vec<Key>,
    budget: &mut usize,
) -> Option<Selected> {
    type ResolvedConstruct = (ConstructSite, usize, usize, usize, bool, bool, bool, bool);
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
        materializes: function.plan.needs_vm_frame,
        pure_constructor: false,
        preserves_shapes: false,
        preserves_shapes_as_staged_ctor: false,
        stable_shape_preservation: false,
        stable_shape_preservation_as_staged_ctor: false,
        may_allocate_gc: true,
        written_globals: WrittenGlobals::empty(),
        written_properties: WrittenProperties::empty(),
        written_properties_as_staged_ctor: WrittenProperties::empty(),
        written_captured: WrittenProperties::empty(),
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
    let mut preserves_shapes = !function.plan.needs_vm_frame;
    let mut preserves_shapes_as_staged_ctor =
        function.plan.final_shape_init.is_some() && preserves_shapes;
    let mut stable_shape_preservation = preserves_shapes;
    let mut stable_shape_preservation_as_staged_ctor = preserves_shapes_as_staged_ctor;
    let mut may_allocate_gc = !function.plan.loops.is_empty() || function.plan.needs_vm_frame;
    let mut written_globals = WrittenGlobals::empty();
    let mut written_properties = WrittenProperties::empty();
    let mut written_properties_as_staged_ctor = WrittenProperties::empty();
    let mut written_captured = if function.plan.needs_vm_frame {
        WrittenProperties::All
    } else {
        WrittenProperties::empty()
    };
    let loop_ranges: Vec<_> = function
        .plan
        .operations
        .iter()
        .filter_map(|op| {
            op.target
                .filter(|&target| target <= op.pc)
                .map(|target| target..=op.pc)
        })
        .collect();
    let op_order: Vec<usize> = if loop_ranges.is_empty() {
        (0..function.plan.operations.len()).collect()
    } else {
        let mut order = Vec::with_capacity(function.plan.operations.len());
        for (idx, op) in function.plan.operations.iter().enumerate() {
            if loop_ranges.iter().any(|range| range.contains(&op.pc)) {
                order.push(idx);
            }
        }
        for (idx, op) in function.plan.operations.iter().enumerate() {
            if !loop_ranges.iter().any(|range| range.contains(&op.pc)) {
                order.push(idx);
            }
        }
        order
    };
    for op_index in op_order {
        let op = &function.plan.operations[op_index];
        if !function.plan.can_return[op_index] {
            continue;
        }
        match op.step {
            Step::Construct(argc) => {
                may_allocate_gc = true;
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
                            false,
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
                    if callee.plan.needs_vm_frame {
                        return None;
                    }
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
                        || (is_staged_init && ancestors.len() <= MAX_INLINE_DEPTH + 2))
                        && !compiling.contains(&key)
                    {
                        ancestors.push(key);
                        let mut inline_budget = if is_staged_init {
                            (*budget).max(callee.plan.operations.len())
                        } else {
                            *budget
                        };
                        let result = choose(
                            tier,
                            root,
                            callee,
                            compiling,
                            loop_root,
                            ancestors,
                            &mut inline_budget,
                        )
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
                    let (
                        target,
                        depth,
                        stack,
                        frame_stack,
                        recursive,
                        has_self_recursion,
                        pure,
                        materializes,
                    ) = if let Some(inline) = inline {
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
                            false,
                        )
                    } else if let Some(artifact) = &candidate.artifact
                        && artifact.enabled.get() != 0
                        && (is_direct || (!artifact.may_materialize() && artifact.pure_constructor))
                    {
                        let callee_materializes = artifact.may_materialize();
                        (
                            Call::Native(
                                Gc::clone(callee),
                                Rc::clone(&candidate.target),
                                callee_materializes,
                                None,
                            ),
                            artifact.depth,
                            artifact.stack,
                            artifact.frame_stack,
                            artifact.recursive,
                            false,
                            !callee_materializes && artifact.pure_constructor,
                            callee_materializes,
                        )
                    } else if is_direct && compiling.contains(&key) {
                        let callee_materializes = tier.has_boundary_call(callee)
                            || tier.has_unresolved_construct(callee)
                            || candidate.target.materializes.get();
                        (
                            Call::Native(
                                Gc::clone(callee),
                                Rc::clone(&candidate.target),
                                callee_materializes,
                                None,
                            ),
                            1,
                            callee.frame_stack(),
                            callee.frame_stack(),
                            true,
                            false,
                            false,
                            callee_materializes,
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
                        materializes,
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
                    materializes,
                )) = resolved
                {
                    if !pure {
                        all_constructs_pure = false;
                    }
                    match &site {
                        ConstructSite::Array { .. } => {}
                        ConstructSite::Ordinary(ord) => {
                            if let Call::Inline(ctor_fn, ctor_sel) = &ord.target
                                && ctor_fn.plan.final_shape_init.is_some()
                                && ctor_sel.preserves_shapes_as_staged_ctor
                            {
                                stable_shape_preservation &=
                                    ctor_sel.stable_shape_preservation_as_staged_ctor;
                                stable_shape_preservation_as_staged_ctor &=
                                    ctor_sel.stable_shape_preservation_as_staged_ctor;
                                written_globals.union_with(&ctor_sel.written_globals);
                                written_properties
                                    .union_with(&ctor_sel.written_properties_as_staged_ctor);
                                written_properties_as_staged_ctor
                                    .union_with(&ctor_sel.written_properties_as_staged_ctor);
                                written_captured.union_with(&ctor_sel.written_captured);
                            } else {
                                preserves_shapes = false;
                                preserves_shapes_as_staged_ctor = false;
                                stable_shape_preservation = false;
                                stable_shape_preservation_as_staged_ctor = false;
                                written_properties = WrittenProperties::All;
                                written_properties_as_staged_ctor = WrittenProperties::All;
                                written_captured = WrittenProperties::All;
                            }
                        }
                    }
                    selected.depth = selected.depth.max(1 + depth);
                    selected.stack = selected.stack.max(registers + op.depth + stack);
                    selected.frame_stack = selected.frame_stack.max(frame_stack);
                    selected.recursive |= recursive;
                    selected.has_self_recursion |= has_self_recursion;
                    selected.materializes |= materializes;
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
                        preserves_shapes = false;
                        preserves_shapes_as_staged_ctor = false;
                        written_properties = WrittenProperties::All;
                        written_properties_as_staged_ctor = WrittenProperties::All;
                        written_captured = WrittenProperties::All;
                        selected.boundary_calls.insert(op.pc);
                    }
                }
            }
            Step::Call(argc) => {
                if let Some((callee, kind)) =
                    tier.intrinsics.get(&(function.code().debug_id, op.pc))
                    && kind.arguments() == argc
                {
                    if matches!(kind, Intrinsic::ArrayPush | Intrinsic::ArrayPop) {
                        let length = StaticJsStrings::LENGTH;
                        written_properties.insert(&length);
                        written_properties_as_staged_ctor.insert(&length);
                    } else if matches!(kind, Intrinsic::String) {
                        may_allocate_gc = true;
                    }
                    selected
                        .intrinsics
                        .insert(op.pc, (callee.jit_bits(), *kind));
                    continue;
                }
                let mut boundary = tier
                    .boundary_calls
                    .contains(&(function.code().debug_id, op.pc));
                if boundary {
                    selected.materializes = true;
                    may_allocate_gc = true;
                    preserves_shapes = false;
                    preserves_shapes_as_staged_ctor = false;
                    written_properties = WrittenProperties::All;
                    written_properties_as_staged_ctor = WrittenProperties::All;
                    written_captured = WrittenProperties::All;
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
                    may_allocate_gc = true;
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
                    if callee.plan.needs_vm_frame && !callee.plan.lazy_vm_env {
                        selected.materializes = true;
                        may_allocate_gc = true;
                        preserves_shapes = false;
                        preserves_shapes_as_staged_ctor = false;
                        written_globals = WrittenGlobals::All;
                        written_properties = WrittenProperties::All;
                        written_properties_as_staged_ctor = WrittenProperties::All;
                        written_captured = WrittenProperties::All;
                        if callee.same_origin(&function.realm, function.runnable.as_ref()) {
                            let is_ancestor = ancestors.iter().any(|ancestor| {
                                ancestor.code == key.code && ancestor.realm == key.realm
                            });
                            if let Some(artifact) = &candidate.artifact
                                && artifact.enabled.get() != 0
                            {
                                if is_ancestor {
                                    selected.recursive = true;
                                } else {
                                    selected.depth = selected.depth.max(artifact.depth + 1);
                                    selected.stack =
                                        selected.stack.max(artifact.stack + function.frame_stack());
                                    selected.recursive |= artifact.recursive;
                                }
                                selected.frame_stack =
                                    selected.frame_stack.max(artifact.frame_stack);
                                calls.push(Call::NativeVmFrame(
                                    Gc::clone(callee),
                                    Rc::clone(&candidate.target),
                                ));
                                continue;
                            }
                            if compiling.contains(&key) {
                                selected.recursive = true;
                                selected.frame_stack =
                                    selected.frame_stack.max(callee.frame_stack());
                                calls.push(Call::NativeVmFrame(
                                    Gc::clone(callee),
                                    Rc::clone(&candidate.target),
                                ));
                                continue;
                            }
                        }
                        boundary = true;
                        continue;
                    }
                    if !callee.same_origin(&function.realm, function.runnable.as_ref()) {
                        continue;
                    }
                    let is_ancestor = ancestors
                        .iter()
                        .any(|ancestor| ancestor.code == key.code && ancestor.realm == key.realm);
                    if key == root {
                        selected.recursive = true;
                        selected.has_self_recursion = true;
                        may_allocate_gc = true;
                        selected.frame_stack = selected.frame_stack.max(callee.frame_stack());
                        calls.push(Call::SelfRecursive(Gc::clone(callee)));
                        continue;
                    }
                    if is_ancestor {
                        may_allocate_gc = true;
                        if let Some(artifact) = &candidate.artifact
                            && artifact.enabled.get() != 0
                        {
                            let callee_materializes = artifact.may_materialize();
                            let shape_target = (!callee_materializes)
                                .then(|| {
                                    candidate
                                        .shape_target
                                        .as_ref()
                                        .filter(|st| !st.retired.get() && st.is_active())
                                        .cloned()
                                })
                                .flatten();
                            if let Some(ref st) = shape_target {
                                written_globals.union_with(&st.written_globals);
                                written_properties.union_with(&st.written_properties);
                                written_properties_as_staged_ctor
                                    .union_with(&st.written_properties);
                                written_captured.union_with(&st.written_captured);
                            } else {
                                preserves_shapes = false;
                                preserves_shapes_as_staged_ctor = false;
                                written_properties = WrittenProperties::All;
                                written_properties_as_staged_ctor = WrittenProperties::All;
                                written_captured = WrittenProperties::All;
                            }
                            selected.recursive = true;
                            selected.materializes |= callee_materializes;
                            selected.frame_stack = selected.frame_stack.max(artifact.frame_stack);
                            calls.push(Call::Native(
                                Gc::clone(callee),
                                Rc::clone(&candidate.target),
                                callee_materializes,
                                shape_target,
                            ));
                        } else if compiling.contains(&key) {
                            let callee_materializes = tier.has_boundary_call(callee)
                                || tier.has_unresolved_construct(callee)
                                || candidate.target.materializes.get()
                                || callee.plan.needs_vm_frame;
                            let shape_target = (!callee_materializes)
                                .then(|| {
                                    candidate
                                        .shape_target
                                        .as_ref()
                                        .filter(|st| !st.retired.get())
                                        .cloned()
                                })
                                .flatten();
                            if let Some(ref st) = shape_target {
                                written_globals.union_with(&st.written_globals);
                                written_properties.union_with(&st.written_properties);
                                written_properties_as_staged_ctor
                                    .union_with(&st.written_properties);
                                written_captured.union_with(&st.written_captured);
                            } else {
                                preserves_shapes = false;
                                preserves_shapes_as_staged_ctor = false;
                                written_properties = WrittenProperties::All;
                                written_properties_as_staged_ctor = WrittenProperties::All;
                                written_captured = WrittenProperties::All;
                            }
                            selected.recursive = true;
                            selected.materializes |= callee_materializes;
                            selected.frame_stack = selected.frame_stack.max(callee.frame_stack());
                            calls.push(Call::Native(
                                Gc::clone(callee),
                                Rc::clone(&candidate.target),
                                callee_materializes,
                                shape_target,
                            ));
                        } else if ancestors.len() > 1 {
                            return None;
                        }
                        continue;
                    }
                    let mono_inlineable = targets.len() == 1
                        && fn_call.is_none()
                        && (callee.plan.mono_inlineable()
                            || constructs_final_shape_init(tier, callee));
                    let poly_inlineable = (2..=4).contains(&targets.len())
                        && fn_call.is_none()
                        && ancestors.len() <= 2
                        && if loop_root {
                            callee.plan.loop_root_poly_inlineable()
                                || (targets.len() == 2
                                    && loop_root_poly_ctor_inlineable(tier, callee))
                        } else {
                            callee.plan.poly_inlineable()
                        };
                    let max_depth = if loop_root || callee.plan.is_tiny_leaf() {
                        MAX_INLINE_DEPTH + 2
                    } else {
                        MAX_INLINE_DEPTH
                    };
                    let inline = if ancestors.len() <= max_depth
                        && (callee.plan.inlineable() || mono_inlineable || poly_inlineable)
                        && !compiling.contains(&key)
                    {
                        ancestors.push(key);
                        let mut inline_budget = *budget;
                        let result = choose(
                            tier,
                            root,
                            callee,
                            compiling,
                            loop_root,
                            ancestors,
                            &mut inline_budget,
                        )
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
                        preserves_shapes &= inline.preserves_shapes;
                        preserves_shapes_as_staged_ctor &= inline.preserves_shapes;
                        stable_shape_preservation &= inline.stable_shape_preservation;
                        stable_shape_preservation_as_staged_ctor &= inline.stable_shape_preservation;
                        may_allocate_gc |= inline.may_allocate_gc;
                        written_globals.union_with(&inline.written_globals);
                        written_properties.union_with(&inline.written_properties);
                        written_properties_as_staged_ctor.union_with(&inline.written_properties);
                        written_captured.union_with(&inline.written_captured);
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
                        may_allocate_gc = true;
                        let callee_materializes = artifact.may_materialize();
                        let shape_target = (!callee_materializes)
                            .then(|| {
                                candidate
                                    .shape_target
                                    .as_ref()
                                    .filter(|st| !st.retired.get() && st.is_active())
                                    .cloned()
                            })
                            .flatten();
                        if let Some(ref st) = shape_target {
                            written_globals.union_with(&st.written_globals);
                            written_properties.union_with(&st.written_properties);
                            written_properties_as_staged_ctor.union_with(&st.written_properties);
                            written_captured.union_with(&st.written_captured);
                        } else {
                            preserves_shapes = false;
                            preserves_shapes_as_staged_ctor = false;
                            written_properties = WrittenProperties::All;
                            written_properties_as_staged_ctor = WrittenProperties::All;
                            written_captured = WrittenProperties::All;
                        }
                        (
                            Call::Native(
                                Gc::clone(callee),
                                Rc::clone(&candidate.target),
                                callee_materializes,
                                shape_target,
                            ),
                            artifact.depth,
                            artifact.stack,
                            artifact.frame_stack,
                            artifact.recursive,
                            false,
                            callee_materializes,
                        )
                    } else if compiling.contains(&key) {
                        may_allocate_gc = true;
                        let callee_materializes = tier.has_boundary_call(callee)
                            || tier.has_unresolved_construct(callee)
                            || candidate.target.materializes.get()
                            || callee.plan.needs_vm_frame;
                        let shape_target = (!callee_materializes)
                            .then(|| {
                                candidate
                                    .shape_target
                                    .as_ref()
                                    .filter(|st| !st.retired.get())
                                    .cloned()
                            })
                            .flatten();
                        if let Some(ref st) = shape_target {
                            written_globals.union_with(&st.written_globals);
                            written_properties.union_with(&st.written_properties);
                            written_properties_as_staged_ctor.union_with(&st.written_properties);
                            written_captured.union_with(&st.written_captured);
                        } else {
                            preserves_shapes = false;
                            preserves_shapes_as_staged_ctor = false;
                            written_properties = WrittenProperties::All;
                            written_properties_as_staged_ctor = WrittenProperties::All;
                            written_captured = WrittenProperties::All;
                        }
                        (
                            Call::Native(
                                Gc::clone(callee),
                                Rc::clone(&candidate.target),
                                callee_materializes,
                                shape_target,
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
                if calls.is_empty() {
                    may_allocate_gc = true;
                    if boundary {
                        selected.boundary_calls.insert(op.pc);
                    }
                } else {
                    let method = if fn_call.is_some() {
                        None
                    } else {
                        function.plan.methods.get(&op.pc).copied().filter(|method| {
                            // Use the receiver/holder shapes already observed by the
                            // interpreter, including the method in the current slot.
                            let slots = function.code().ic[method.index].native_inherited_slots();
                            let needed = calls.len().min(2);
                            calls
                                .iter()
                                .filter(|target| {
                                    slots.iter().any(|slot| {
                                        Key::from_value(&slot.value, call_argc)
                                            == Some(target.function().key)
                                    })
                                })
                                .take(needed)
                                .count()
                                == needed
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
                }
            }
            Step::Store(_, _, index) => {
                let is_staged_init = function
                    .plan
                    .final_shape_init
                    .as_ref()
                    .is_some_and(|init| init.pc_to_slot.contains_key(&op.pc));
                stable_shape_preservation = false;
                if !is_staged_init {
                    stable_shape_preservation_as_staged_ctor = false;
                }
                if !tier.no_speculate_ic_hosts.contains(&root)
                    && is_speculative_store_ic(&tier.ic_fallback_sites, function, op.pc, index)
                {
                    let name = &function.code().ic[index].name;
                    written_properties.insert(name);
                    if !is_staged_init {
                        written_properties_as_staged_ctor.insert(name);
                    }
                } else {
                    may_allocate_gc = true;
                    preserves_shapes = false;
                    written_properties = WrittenProperties::All;
                    if !is_staged_init {
                        preserves_shapes_as_staged_ctor = false;
                        written_properties_as_staged_ctor = WrittenProperties::All;
                        written_captured = WrittenProperties::All;
                    }
                }
            }
            Step::StoreIndexed(..) => {
                let length = StaticJsStrings::LENGTH;
                written_properties.insert(&length);
                written_properties_as_staged_ctor.insert(&length);
            }
            Step::StoreCaptured(_, binding) => {
                written_captured.insert(function.code().bindings[binding].name());
            }
            Step::EmptyObject(..)
            | Step::NewArray(..)
            | Step::NewI32Array(..)
            | Step::Concat3(..)
            | Step::GetFunction(..)
            | Step::Interpret => {
                may_allocate_gc = true;
            }
            Step::DefineOwnProperty(..)
            | Step::PushArray(..)
            | Step::DefVar(..)
            | Step::DefInitVar(..)
            | Step::PutLexical(..) => {
                may_allocate_gc = true;
                preserves_shapes = false;
                preserves_shapes_as_staged_ctor = false;
                written_properties = WrittenProperties::All;
                written_properties_as_staged_ctor = WrittenProperties::All;
                written_captured = WrittenProperties::All;
            }
            Step::StoreGlobal(_, _, Some(cache)) => {
                if let Some(access) = function.global_writable_slot(cache) {
                    written_globals.insert((access.object, access.field.index));
                } else {
                    written_globals = WrittenGlobals::All;
                    written_captured = WrittenProperties::All;
                }
            }
            Step::StoreGlobal(_, _, None) => {
                written_globals = WrittenGlobals::All;
                written_captured = WrittenProperties::All;
            }
            Step::StoreCapturedGlobal(_, BindingRef::Global { ic_index }) => {
                if let Some(access) = function.global_writable_slot(ic_index as usize) {
                    written_globals.insert((access.object, access.field.index));
                } else {
                    written_globals = WrittenGlobals::All;
                    written_captured = WrittenProperties::All;
                }
            }
            Step::StoreCapturedGlobal(_, BindingRef::Captured { binding_index }) => {
                written_captured.insert(function.code().bindings[binding_index as usize].name());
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
    let has_active_calling_loop = ancestors.len() == 1 && !function.plan.has_virtual_arguments && {
        let ops = &function.plan.operations;
        let has_pc = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).is_ok();
        function.plan.loops.iter().any(|site| {
            site.has_js_calls()
                && site.operation_pcs().chain(site.exit_pcs()).all(has_pc)
                && !site_skipped_for_calls(site, &selected)
        })
    };
    if selected.materializes {
        may_allocate_gc = true;
        preserves_shapes = false;
        preserves_shapes_as_staged_ctor = false;
        stable_shape_preservation = false;
        stable_shape_preservation_as_staged_ctor = false;
        written_properties = WrittenProperties::All;
        written_properties_as_staged_ctor = WrittenProperties::All;
        written_captured = WrittenProperties::All;
    } else if has_active_calling_loop {
        stable_shape_preservation = false;
        stable_shape_preservation_as_staged_ctor = false;
        written_properties = WrittenProperties::All;
        written_properties_as_staged_ctor = WrittenProperties::All;
    }
    selected.preserves_shapes = preserves_shapes;
    selected.preserves_shapes_as_staged_ctor = preserves_shapes_as_staged_ctor;
    selected.stable_shape_preservation = preserves_shapes && stable_shape_preservation;
    selected.stable_shape_preservation_as_staged_ctor =
        preserves_shapes_as_staged_ctor && stable_shape_preservation_as_staged_ctor;
    selected.may_allocate_gc = may_allocate_gc;
    selected.written_globals = written_globals;
    selected.written_properties = written_properties;
    selected.written_properties_as_staged_ctor = written_properties_as_staged_ctor;
    selected.written_captured = written_captured;
    selected.pure_constructor = function.plan.pure_constructor
        || (function.plan.pure_constructor_with_construct
            && !selected.materializes
            && all_constructs_pure);
    Some(selected)
}

extern "C" fn read_unique(
    activation: *mut Activation,
    function: *const Function,
    index: usize,
    receiver: *const JsValue,
    unique_cache: *const UniqueOwnCache,
) -> *const JsValue {
    // SAFETY: the generated guard provides a live owner and rooted metadata.
    unsafe {
        if let Some(object) = receiver.as_ref().and_then(JsValue::as_object_borrowed)
            && object.uses_ordinary_named_reads()
            && let Ok(borrowed) = object.try_borrow()
            && borrowed.shape().is_unique()
        {
            let ic = &(&*function).code().ic[index];
            let key = PropertyKey::from(ic.name.clone());
            if !matches!(key, PropertyKey::Index(_))
                && let Some(slot) = borrowed.shape().lookup(&key)
                && !slot.attributes.intersects(
                    SlotAttributes::PROTOTYPE | SlotAttributes::GET | SlotAttributes::SET,
                )
                && let Some(val) = borrowed.properties().storage.get(slot.index as usize)
            {
                let value = val.clone();
                let shape = borrowed.shape().clone();
                let slot_index = slot.index;
                drop(borrowed);
                if let Some(cache) = unique_cache.as_ref() {
                    cache.observe(&shape, slot_index);
                }
                return (&*activation).roots.push(value);
            }
        }
    }
    read(activation, function, index, receiver)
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
        let result = read_data_through_chain(&object_ref, ic);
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
    activation: *const Activation,
    cache: *const StoreCache,
    function: *const Function,
    index: usize,
    receiver: *const JsValue,
    bits: u64,
    owner: *const JsValue,
) -> u8 {
    // SAFETY: both source owners, when present, belong to the native activation
    // or its immutable entry record, and `cache` is boxed in `Dependencies`.
    // The fast path runs no JS and does not allocate on the GC heap.
    let activation = unsafe { &*activation };
    let watch = activation.const_watch();
    let cache = unsafe { &*cache };
    let (object_ref, value) = unsafe {
        let Some(object) = receiver.as_ref().and_then(JsValue::as_object_borrowed) else {
            return 0;
        };
        if !object.uses_ordinary_named_writes() {
            return 0;
        }
        let result = {
            let value = Value { bits, owner }.clone_value();
            let Ok(mut borrowed) = object.try_borrow_mut() else {
                return 0;
            };
            let before_addr = borrowed.shape().to_addr_usize();
            let mut cache_full = false;
            if let Ok(inner) = cache.inner.try_borrow() {
                for entry in &inner.transitions {
                    if entry.before_addr == before_addr
                        && borrowed.extensible
                        && entry.chain_cell.as_ref().is_none_or(|c| c.is_valid())
                    {
                        let properties = borrowed.properties_mut();
                        properties.shape = entry.after_shape.clone();
                        properties.storage.push(value);
                        let epoch = watch.epoch();
                        let invalidates = if entry.checked_epoch.get() == epoch {
                            entry.invalidates_const.get()
                        } else {
                            let inv =
                                entry.is_prototype || watch.contains_shape(entry.shape_identity);
                            entry.invalidates_const.set(inv);
                            entry.checked_epoch.set(epoch);
                            inv
                        };
                        if invalidates {
                            activation.bump_const_gen();
                            return 2;
                        }
                        return 1;
                    }
                }
                for entry in &inner.own_slots {
                    if entry.shape_addr == before_addr {
                        let properties = borrowed.properties_mut();
                        if entry.slot_index < properties.storage.len() {
                            properties.storage[entry.slot_index].overwrite(value);
                            let epoch = watch.epoch();
                            let invalidates = if entry.checked_epoch.get() == epoch {
                                entry.invalidates_const.get()
                            } else {
                                let inv = entry.is_prototype
                                    || watch.contains_shape(entry.shape_identity);
                                entry.invalidates_const.set(inv);
                                entry.checked_epoch.set(epoch);
                                inv
                            };
                            if invalidates {
                                activation.bump_const_gen();
                                return 2;
                            }
                            return 1;
                        }
                    }
                }
                cache_full = inner.transitions.is_full() && inner.own_slots.is_full();
            }
            if cache_full {
                let is_shared = borrowed.shape().is_shared();
                let (_, shape_identity) = borrowed.shape().jit_identity();
                let res = (&*function).code().ic[index].write_data(&mut borrowed, value);
                match res {
                    Ok(()) => {
                        let is_proto = (&*function).code().ic[index].name == PROTOTYPE;
                        if !is_shared || is_proto || watch.contains_shape(shape_identity) {
                            activation.bump_const_gen();
                            return 2;
                        }
                        return 1;
                    }
                    Err(value) => Err(value),
                }
            } else {
                Err(value)
            }
        };
        match result {
            Ok(()) => {
                activation.bump_const_gen();
                return 2;
            }
            Err(value) => (object, value),
        }
    };

    // Slow path: ordinary property update or shape-transitioning addition.
    // `OptimizingTier::run` keeps borrowed objects rooted; never hold a mutable
    // `GcRefCell` borrow across any GC allocation.
    let ic = unsafe { &(&*function).code().ic[index] };
    let is_prototype = ic.name == PROTOTYPE;
    let key: PropertyKey = ic.name.clone().into();
    if matches!(key, PropertyKey::Index(_)) {
        return 0;
    }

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
        if shape.is_shared() {
            let (_, shape_identity) = shape.jit_identity();
            let epoch = watch.epoch();
            let invalidates = is_prototype || watch.contains_shape(shape_identity);
            if let Ok(mut inner) = cache.inner.try_borrow_mut() {
                let shape_addr = shape.to_addr_usize();
                if !inner.own_slots.is_full()
                    && !inner
                        .own_slots
                        .iter()
                        .any(|entry| entry.shape_addr == shape_addr)
                {
                    inner.own_slots.push(StoreOwnEntry {
                        shape_addr,
                        shape_identity,
                        is_prototype,
                        checked_epoch: Cell::new(epoch),
                        invalidates_const: Cell::new(invalidates),
                        shape,
                        slot_index,
                    });
                }
            }
            if invalidates {
                activation.bump_const_gen();
                return 2;
            }
            return 1;
        }
        activation.bump_const_gen();
        return 2;
    }

    if !obj_ref.extensible {
        return 0;
    }

    let before = obj_ref.shape().clone();
    let proto = before.prototype();
    drop(obj_ref);

    // Verify full OrdinarySet prototype chain semantics: every prototype up
    // to the first holder must use ordinary lookup, and the property must
    // not be an accessor or a non-writable data property.
    let mut next = proto.clone();
    while let Some(proto_obj) = next {
        if !proto_obj.uses_ordinary_set_lookup() {
            return 0;
        }
        let Ok(proto_ref) = proto_obj.try_borrow() else {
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
        let cached_chain = match &proto {
            Some(proto_obj) => {
                chain_without_setters(proto_obj, std::slice::from_ref(&key)).map(Some)
            }
            None => Some(None),
        };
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
        properties.shape = after.clone();
        properties.storage.push(value);
        drop(obj_mut);
        let (_, shape_identity) = before.jit_identity();
        let epoch = watch.epoch();
        let invalidates = is_prototype || watch.contains_shape(shape_identity);
        if let Some(chain_cell) = cached_chain
            && let Ok(mut inner) = cache.inner.try_borrow_mut()
        {
            let before_addr = before.to_addr_usize();
            inner.transitions.retain(|entry| {
                entry.before_addr != before_addr
                    && entry.chain_cell.as_ref().is_none_or(|c| c.is_valid())
            });
            if !inner.transitions.is_full() {
                inner.transitions.push(StoreTransitionEntry {
                    before_addr,
                    shape_identity,
                    is_prototype,
                    checked_epoch: Cell::new(epoch),
                    invalidates_const: Cell::new(invalidates),
                    before_shape: before.clone(),
                    after_shape: after,
                    chain_cell,
                });
            }
        }
        if let Ok(obj_ref) = object_ref.try_borrow() {
            ic.cache_addition(&key, &before, &obj_ref);
        }
        if invalidates {
            activation.bump_const_gen();
            2
        } else {
            1
        }
    } else {
        let Ok(mut obj_mut) = object_ref.try_borrow_mut() else {
            return 0;
        };
        if obj_mut
            .properties_mut()
            .try_insert_default_named(&key, &value)
        {
            activation.bump_const_gen();
            2
        } else {
            0
        }
    }
}

extern "C" fn float_rem(lhs: f64, rhs: f64) -> f64 {
    (lhs % rhs).copysign(lhs)
}

extern "C" fn new_empty_object(
    activation: *mut Activation,
    function: *const Function,
) -> *const JsValue {
    // SAFETY: activation and function metadata stay live for the native call.
    if unsafe { (*activation).objects_is_full() } {
        return ptr::null();
    }
    let object = unsafe { &*function }
        .realm
        .intrinsics()
        .templates()
        .ordinary_object()
        .create(OrdinaryObject, Vec::default());
    unsafe { (&*activation).push_object(object) }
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
    if unsafe { (*activation).objects_is_full() } {
        return ptr::null();
    }
    let meta = unsafe { &*meta };
    let object = (|| {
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
        Some(JsObject::from_shape_and_values(
            shape,
            std::iter::repeat_n(JsValue::undefined(), meta.keys.len()),
            OrdinaryObject,
        ))
    })();
    let Some(object) = object else {
        return ptr::null();
    };
    unsafe { (&*activation).push_object(object) }
}

extern "C" fn define_own_property(
    _activation: *mut Activation,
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
    // prototypes or invokes setters). Never hold a mutable `GcRefCell` borrow
    // across any GC allocation.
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
}

extern "C" fn new_array(activation: *mut Activation, function: *const Function) -> *const JsValue {
    // SAFETY: activation and function metadata stay live for the native call.
    if unsafe { (*activation).objects_is_full() } {
        return ptr::null();
    }
    let array = unsafe { &*function }
        .realm
        .intrinsics()
        .templates()
        .array()
        .create(Array, [JsValue::new(0)]);
    unsafe { (&*activation).push_object(array) }
}

extern "C" fn new_i32_array(
    activation: *mut Activation,
    function: *const Function,
    values: *const i32,
    len: usize,
) -> *const JsValue {
    // SAFETY: activation, function metadata, and static i32 slice stay live.
    if unsafe { (*activation).objects_is_full() } {
        return ptr::null();
    }
    let slice = unsafe { std::slice::from_raw_parts(values, len) };
    let dense = ThinVec::from(slice);
    let array = unsafe { &*function }
        .realm
        .intrinsics()
        .templates()
        .array()
        .create_with_indexed_properties(
            Array,
            [JsValue::new(slice.len() as u32)],
            IndexedProperties::DenseI32(dense),
        );
    unsafe { (&*activation).push_object(array) }
}

extern "C" fn new_i32_array_into_slot(
    function: *const Function,
    slot: *mut JsValue,
    values: *const i32,
    len: usize,
) {
    // SAFETY: function metadata and static i32 slice stay live; `slot` points
    // into an unescaped object literal rooted by the activation whose storage
    // is never reallocated and currently holds `undefined`.
    let slice = unsafe { std::slice::from_raw_parts(values, len) };
    let dense = ThinVec::from(slice);
    let array = unsafe { &*function }
        .realm
        .intrinsics()
        .templates()
        .array()
        .create_with_indexed_properties(
            Array,
            [JsValue::new(slice.len() as u32)],
            IndexedProperties::DenseI32(dense),
        );
    unsafe {
        debug_assert!((*slot).is_undefined());
        ptr::write(slot, JsValue::from(array));
    }
}

extern "C" fn new_array_one(
    activation: *mut Activation,
    function: *const Function,
    bits: u64,
    owner: *const JsValue,
) -> *const JsValue {
    // SAFETY: activation, function metadata, and non-null owner stay live for the native call.
    if unsafe { (*activation).objects_is_full() } {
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
        unsafe { &*function }
            .realm
            .intrinsics()
            .templates()
            .array()
            .create(Array, [JsValue::new(len)])
    } else {
        let array = unsafe { &*function }
            .realm
            .intrinsics()
            .templates()
            .array()
            .create(Array, [JsValue::new(1)]);
        let pushed = array
            .borrow_mut()
            .properties_mut()
            .indexed_properties
            .push_dense(arg);
        debug_assert!(pushed);
        array
    };
    unsafe { (&*activation).push_object(array) }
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
        if let Some(left) = lhs_owner.as_ref().and_then(JsValue::as_string_borrowed) {
            if let Some(right) = rhs_owner.as_ref().and_then(JsValue::as_string_borrowed) {
                JsString::concat(left.as_str(), right.as_str())
            } else if rhs_owner.is_null() {
                match JsValue::from_jit_primitive(rhs_bits).variant() {
                    JsVariant::Integer32(right) => left.concat_number(right),
                    JsVariant::Float64(right) => left.concat_f64(right),
                    _ => return ptr::null(),
                }
            } else {
                return ptr::null();
            }
        } else if lhs_owner.is_null()
            && let Some(right) = rhs_owner.as_ref().and_then(JsValue::as_string_borrowed)
        {
            match JsValue::from_jit_primitive(lhs_bits).variant() {
                JsVariant::Integer32(left) => right.concat_after_number(left),
                JsVariant::Float64(left) => right.concat_after_f64(left),
                _ => return ptr::null(),
            }
        } else {
            return ptr::null();
        }
    };
    unsafe { (&*activation).roots.push(JsValue::from(result)) }
}

#[inline]
fn format_i32_latin1(value: i32, buf: &mut [u8; 16]) -> &[u8] {
    let mut n = value.unsigned_abs();
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if value < 0 {
        pos -= 1;
        buf[pos] = b'-';
    }
    &buf[pos..]
}

#[inline]
fn concat_3_js_strs(sa: JsStr<'_>, sb: JsStr<'_>, sc: JsStr<'_>) -> JsString {
    if let (
        boa_string::JsStrVariant::Latin1(a),
        boa_string::JsStrVariant::Latin1(b),
        boa_string::JsStrVariant::Latin1(c),
    ) = (sa.variant(), sb.variant(), sc.variant())
    {
        if a.len() + b.len() <= 64 && c.len() <= 64 {
            let mut ab = std::mem::MaybeUninit::<[u8; 64]>::uninit();
            let dst = ab.as_mut_ptr().cast::<u8>();
            // SAFETY: `a.len() + b.len() <= 64`, `dst` is 64-byte stack storage,
            // and we only read the initialized prefix `..a.len() + b.len()`.
            let prefix = unsafe {
                ptr::copy_nonoverlapping(a.as_ptr(), dst, a.len());
                ptr::copy_nonoverlapping(b.as_ptr(), dst.add(a.len()), b.len());
                std::slice::from_raw_parts(dst.cast_const(), a.len() + b.len())
            };
            JsString::concat(JsStr::latin1(prefix), JsStr::latin1(c))
        } else if a.len() <= 64 && b.len() + c.len() <= 64 {
            let mut bc = std::mem::MaybeUninit::<[u8; 64]>::uninit();
            let dst = bc.as_mut_ptr().cast::<u8>();
            // SAFETY: `b.len() + c.len() <= 64`, `dst` is 64-byte stack storage,
            // and we only read the initialized prefix `..b.len() + c.len()`.
            let suffix = unsafe {
                ptr::copy_nonoverlapping(b.as_ptr(), dst, b.len());
                ptr::copy_nonoverlapping(c.as_ptr(), dst.add(b.len()), c.len());
                std::slice::from_raw_parts(dst.cast_const(), b.len() + c.len())
            };
            JsString::concat(JsStr::latin1(a), JsStr::latin1(suffix))
        } else {
            JsString::concat_array(&[sa, sb, sc])
        }
    } else {
        JsString::concat_array(&[sa, sb, sc])
    }
}

#[inline]
unsafe fn build_concat_strings_3(
    a_bits: u64,
    a_owner: *const JsValue,
    b_bits: u64,
    b_owner: *const JsValue,
    c_bits: u64,
    c_owner: *const JsValue,
) -> Option<JsString> {
    // SAFETY: caller guarantees non-null owners stay live and null owners hold
    // valid non-owning primitives.
    unsafe {
        let a_str = a_owner.as_ref().and_then(JsValue::as_string_borrowed);
        let b_str = b_owner.as_ref().and_then(JsValue::as_string_borrowed);
        let c_str = c_owner.as_ref().and_then(JsValue::as_string_borrowed);
        if let (Some(sa), Some(sb), Some(sc)) = (&a_str, &b_str, &c_str) {
            return Some(concat_3_js_strs(sa.as_str(), sb.as_str(), sc.as_str()));
        }
        let mut buf_a = [0u8; 16];
        let mut buf_b = [0u8; 16];
        let mut buf_c = [0u8; 16];
        let mut a_or_b_string = false;
        let sa = if let Some(s) = &a_str {
            a_or_b_string = true;
            s.as_str()
        } else if a_owner.is_null()
            && let Some(n) = JsValue::from_jit_primitive(a_bits).as_i32()
        {
            JsStr::latin1(format_i32_latin1(n, &mut buf_a))
        } else {
            return None;
        };
        let sb = if let Some(s) = &b_str {
            a_or_b_string = true;
            s.as_str()
        } else if b_owner.is_null()
            && let Some(n) = JsValue::from_jit_primitive(b_bits).as_i32()
        {
            JsStr::latin1(format_i32_latin1(n, &mut buf_b))
        } else {
            return None;
        };
        if !a_or_b_string {
            return None;
        }
        let sc = if let Some(s) = &c_str {
            s.as_str()
        } else if c_owner.is_null()
            && let Some(n) = JsValue::from_jit_primitive(c_bits).as_i32()
        {
            JsStr::latin1(format_i32_latin1(n, &mut buf_c))
        } else {
            return None;
        };
        Some(concat_3_js_strs(sa, sb, sc))
    }
}

extern "C" fn concat_strings_3(
    activation: *mut Activation,
    a_bits: u64,
    a_owner: *const JsValue,
    b_bits: u64,
    b_owner: *const JsValue,
    c_bits: u64,
    c_owner: *const JsValue,
) -> *const JsValue {
    // SAFETY: non-null owners stay live for the activation; null owners hold
    // valid non-owning primitives.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let Some(result) =
        (unsafe { build_concat_strings_3(a_bits, a_owner, b_bits, b_owner, c_bits, c_owner) })
    else {
        return ptr::null();
    };
    unsafe { (&*activation).roots.push(JsValue::from(result)) }
}

extern "C" fn concat_strings_3_into_slot(
    slot: *mut JsValue,
    a_bits: u64,
    a_owner: *const JsValue,
    b_bits: u64,
    b_owner: *const JsValue,
    c_bits: u64,
    c_owner: *const JsValue,
) -> u8 {
    // SAFETY: non-null owners stay live for the activation; null owners hold
    // valid non-owning primitives; `slot` points into an unescaped object
    // literal rooted by the activation.
    let Some(result) =
        (unsafe { build_concat_strings_3(a_bits, a_owner, b_bits, b_owner, c_bits, c_owner) })
    else {
        return 0;
    };
    unsafe {
        debug_assert!((*slot).is_undefined());
        ptr::write(slot, JsValue::from(result));
    }
    1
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
    if !OrdinaryFunction::is_function_object(&object) {
        return &raw const ALWAYS_POISONED;
    }
    #[cfg(not(feature = "trace"))]
    // SAFETY: `OrdinaryFunction::is_function_object` verified the concrete
    // type, `callee` keeps it alive, and no JS runs while reading `environments`.
    let Some(ordinary) = (unsafe { object.downcast_ref_unguarded::<OrdinaryFunction>() }) else {
        return &raw const ALWAYS_POISONED;
    };
    #[cfg(feature = "trace")]
    let Some(ordinary) = ({
        if object.try_borrow().is_err() {
            return &raw const ALWAYS_POISONED;
        }
        object.downcast_ref::<OrdinaryFunction>()
    }) else {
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

#[inline]
unsafe fn current_frame_environments(
    activation: *const Activation,
    ctx: &crate::Context,
) -> &crate::environments::EnvironmentStack {
    // SAFETY: `activation` and `ctx` remain live for the duration of the native helper call.
    if let Some(environments) = unsafe { (*activation).active_environments.as_ref() } {
        environments
    } else {
        &ctx.vm.frame().environments
    }
}

extern "C" fn frame_binding_env_poison_flag(
    activation: *mut Activation,
    function: *const Function,
) -> *const u8 {
    // SAFETY: activation, context, and function metadata stay live for the activation.
    let function = unsafe { &*function };
    let ctx = unsafe { &*(*activation).context };
    match unsafe { current_frame_environments(activation, ctx) }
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
    let unpoisoned = if function.code().has_function_scope() && !function.plan.lazy_vm_env {
        let ctx = unsafe { &*(*activation).context };
        unsafe { current_frame_environments(activation, ctx) }
            .current_declarative_ref(function.realm.environment())
            .is_some_and(|environment| !environment.with() && !environment.poisoned())
    } else {
        binding_env_unpoisoned_ref(callee, function.realm.environment())
    };
    if !unpoisoned {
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
                    read_data_through_chain(global, ic)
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
    let Some(rhs_val) = (unsafe { rhs_owner.as_ref() }) else {
        return 2;
    };
    let Some(rhs_obj) = rhs_val.as_object_borrowed() else {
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
    let rhs_bits = rhs_val.jit_bits();
    let proto_val = rhs_borrow.properties().storage.get(proto_index as usize);
    let expected = proto_val.and_then(JsValue::as_object_borrowed);
    if cache.slot.get().rhs_bits == 0
        && let Some(proto_val) = proto_val
        && let Some(ref expected_obj) = expected
    {
        let (_, shape_id) = shape.jit_identity();
        let (version_ptr, version) = shape
            .jit_layout_version_ptr()
            .map_or((0, 0), |ptr| (ptr as usize, shape.layout_version()));
        *cache.rhs_owner.borrow_mut() = Some(JsObject::clone(&rhs_obj));
        *cache.owner.borrow_mut() = Some(shape.clone());
        *cache.proto_owner.borrow_mut() = Some(JsObject::clone(expected_obj));
        cache.slot.set(InstanceOfSlot {
            rhs_bits,
            rhs_shape: shape_id,
            rhs_version_ptr: version_ptr,
            rhs_version: version,
            proto_offset: (proto_index as usize) * size_of::<JsValue>(),
            expected_proto_bits: proto_val.jit_bits(),
            lhs_hit_shape: 0,
            lhs_miss_shape: 0,
            lhs_miss_chain_valid_ptr: 0,
        });
    }
    // Check `lhs` is an object after confirming `rhs` uses the built-in
    // `Function.prototype[@@hasInstance]` and before validating `rhs.prototype`.
    let Some(lhs_obj) = (unsafe { lhs_owner.as_ref() }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    let Some(expected) = expected else {
        return 2;
    };
    let current_slot = cache.slot.get();
    let proto_matches = current_slot.rhs_bits == rhs_bits
        && proto_val.is_some_and(|v| v.jit_bits() == current_slot.expected_proto_bits);
    let lhs_ordinary_proto = ptr::eq(
        lhs_obj.vtable().__get_prototype_of__ as *const (),
        ordinary_get_prototype_of as *const (),
    );
    if proto_matches
        && current_slot.lhs_hit_shape == 0
        && lhs_ordinary_proto
        && let Ok(lhs_borrow) = lhs_obj.try_borrow()
        && let Some(lhs_shared) = lhs_borrow.shape().as_shared()
        && lhs_shared.prototype().as_ref() == Some(&expected)
    {
        let lhs_shape_id = lhs_shared.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET;
        *cache.lhs_hit_owner.borrow_mut() = Some(lhs_shared.clone());
        cache.slot.set(InstanceOfSlot {
            lhs_hit_shape: lhs_shape_id,
            ..current_slot
        });
        return 1;
    }
    let result = ordinary_chain_contains(&lhs_obj, &expected);
    drop(rhs_borrow);
    match result {
        Some(true) => 1,
        Some(false) => {
            if proto_matches && current_slot.lhs_miss_shape == 0 && lhs_ordinary_proto {
                let miss_shared = lhs_obj
                    .try_borrow()
                    .ok()
                    .and_then(|borrow| borrow.shape().as_shared().cloned());
                if let Some(lhs_shared) = miss_shared {
                    let chain = match lhs_shared.prototype() {
                        Some(first) => {
                            let mut chain_len = 0usize;
                            let mut cursor = Some(first.clone());
                            let mut valid_walk = true;
                            while let Some(obj) = cursor {
                                chain_len += 1;
                                if chain_len > 32
                                    || !ptr::eq(
                                        obj.vtable().__get_prototype_of__ as *const (),
                                        ordinary_get_prototype_of as *const (),
                                    )
                                {
                                    valid_walk = false;
                                    break;
                                }
                                let Ok(borrow) = obj.try_borrow() else {
                                    valid_walk = false;
                                    break;
                                };
                                cursor = borrow.shape().prototype();
                            }
                            if valid_walk {
                                ChainCell::of_chain(&first).filter(|cell| cell.len() == chain_len)
                            } else {
                                None
                            }
                        }
                        None => Some(ChainCell::empty()),
                    };
                    if let Some(cell) = chain {
                        let lhs_shape_id =
                            lhs_shared.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET;
                        let valid_ptr = cell.valid_ptr() as usize;
                        *cache.lhs_miss_owner.borrow_mut() = Some(lhs_shared);
                        *cache.lhs_miss_chain.borrow_mut() = Some(cell);
                        cache.slot.set(InstanceOfSlot {
                            lhs_miss_shape: lhs_shape_id,
                            lhs_miss_chain_valid_ptr: valid_ptr,
                            ..current_slot
                        });
                    }
                }
            }
            0
        }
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

extern "C" fn frame_captured_slot(
    activation: *mut Activation,
    function: *const Function,
    binding: usize,
) -> *const JsValue {
    // SAFETY: activation, context, and function metadata remain live for the activation.
    let function = unsafe { &*function };
    let ctx = unsafe { &*(*activation).context };
    let environments = unsafe { current_frame_environments(activation, ctx) };
    if environments
        .current_declarative_ref(function.realm.environment())
        .is_none_or(|environment| environment.with() || environment.poisoned())
    {
        return ptr::null();
    }
    let locator = &function.code().bindings[binding];
    let BindingLocatorScope::Stack(index) = locator.scope() else {
        return ptr::null();
    };
    let Some(Environment::Declarative(environment)) = environments.get(index as usize) else {
        return ptr::null();
    };
    if environment.is_function() && environment.poisoned() {
        return ptr::null();
    }
    environment
        .jit_slot(locator.binding_index())
        .unwrap_or(ptr::null())
}

extern "C" fn frame_write_captured(
    activation: *mut Activation,
    function: *const Function,
    binding: usize,
    bits: u64,
    owner: *const JsValue,
) -> u8 {
    // SAFETY: activation, context, function metadata, and source owner remain live.
    let function = unsafe { &*function };
    let ctx = unsafe { &*(*activation).context };
    let environments = unsafe { current_frame_environments(activation, ctx) };
    if environments
        .current_declarative_ref(function.realm.environment())
        .is_none_or(|environment| environment.with() || environment.poisoned())
    {
        return 0;
    }
    let locator = &function.code().bindings[binding];
    let BindingLocatorScope::Stack(index) = locator.scope() else {
        return 0;
    };
    let Some(Environment::Declarative(environment)) = environments.get(index as usize) else {
        return 0;
    };
    if environment.is_function() && environment.poisoned() {
        return 0;
    }
    let value = unsafe { Value { bits, owner }.clone_value() };
    u8::from(environment.jit_write_slot(locator.binding_index(), value))
}

#[repr(C)]
pub(super) struct FrameBindingInit {
    pub(super) binding: usize,
    pub(super) bits: u64,
    pub(super) owner: *const JsValue,
}

pub(super) const FRAME_BINDING_INIT_DEF_VAR: usize = 1_usize << (usize::BITS - 1);
pub(super) const FRAME_BINDING_INIT_WANT_SLOT: usize = 1_usize << (usize::BITS - 2);
const FRAME_BINDING_INIT_FLAGS: usize = FRAME_BINDING_INIT_DEF_VAR | FRAME_BINDING_INIT_WANT_SLOT;

extern "C" fn init_frame_binding(
    activation: *mut Activation,
    function: *const Function,
    binding: usize,
    bits: u64,
    owner: *const JsValue,
) -> *const JsValue {
    // SAFETY: activation, context, function metadata, and source owner remain live.
    let function = unsafe { &*function };
    let ctx = unsafe { &*(*activation).context };
    let environments = unsafe { current_frame_environments(activation, ctx) };
    if environments
        .current_declarative_ref(function.realm.environment())
        .is_none_or(|environment| environment.with() || environment.poisoned())
    {
        return ptr::null();
    }
    let locator = &function.code().bindings[binding];
    let BindingLocatorScope::Stack(index) = locator.scope() else {
        return ptr::null();
    };
    let Some(Environment::Declarative(environment)) = environments.get(index as usize) else {
        return ptr::null();
    };
    let bidx = locator.binding_index();
    if environment.kind().as_module().is_some()
        || (environment.is_function() && environment.poisoned())
        || environment.is_absent_binding(bidx)
    {
        return ptr::null();
    }
    let value = unsafe { Value { bits, owner }.clone_value() };
    environment.set(bidx, value);
    environment.jit_slot(bidx).unwrap_or(ptr::null())
}

extern "C" fn def_var_binding(
    activation: *mut Activation,
    function: *const Function,
    binding: usize,
) -> *const JsValue {
    // SAFETY: activation, context, and function metadata stay live for the native call.
    let function = unsafe { &*function };
    let ctx = unsafe { &*(*activation).context };
    let environments = unsafe { current_frame_environments(activation, ctx) };
    if environments
        .current_declarative_ref(function.realm.environment())
        .is_none_or(|environment| environment.with() || environment.poisoned())
    {
        return ptr::null();
    }
    let locator = &function.code().bindings[binding];
    let BindingLocatorScope::Stack(index) = locator.scope() else {
        return ptr::null();
    };
    let Some(Environment::Declarative(environment)) = environments.get(index as usize) else {
        return ptr::null();
    };
    let bidx = locator.binding_index();
    if environment.kind().as_module().is_some()
        || (environment.is_function() && environment.poisoned())
        || environment.is_absent_binding(bidx)
    {
        return ptr::null();
    }
    if let Some(slot) = environment.jit_slot(bidx) {
        return slot;
    }
    environment.set(bidx, JsValue::undefined());
    environment.jit_slot(bidx).unwrap_or(ptr::null())
}

extern "C" fn init_frame_bindings_batch(
    activation: *mut Activation,
    function: *const Function,
    items: *mut FrameBindingInit,
    count: usize,
) -> u8 {
    if count == 0 {
        return 1;
    }
    // SAFETY: activation, context, function metadata, items buffer, and source owners remain live.
    let function = unsafe { &*function };
    let ctx = unsafe { &*(*activation).context };
    let environments = unsafe { current_frame_environments(activation, ctx) };
    if environments
        .current_declarative_ref(function.realm.environment())
        .is_none_or(|environment| environment.with() || environment.poisoned())
    {
        return 0;
    }
    let bindings = &function.code().bindings;
    let slice = unsafe { std::slice::from_raw_parts_mut(items, count) };

    // Fast path: all bindings in the batch target a single FunctionEnvironment
    // (the overwhelmingly common case for function prologues). Avoids pass-2
    // binding/environment re-lookups and per-item DeclarativeEnvironmentKind dispatch.
    if count <= 32 {
        let first_locator = &bindings[slice[0].binding & !FRAME_BINDING_INIT_FLAGS];
        if let BindingLocatorScope::Stack(first_scope) = first_locator.scope()
            && let Some(Environment::Declarative(env)) = environments.get(first_scope as usize)
            && let Some(func_env) = env.kind().as_function()
        {
            if env.poisoned() {
                return 0;
            }
            let mut bidxs = [0u32; 32];
            let mut all_same_scope = true;
            for (i, item) in slice.iter().enumerate() {
                let locator = &bindings[item.binding & !FRAME_BINDING_INIT_FLAGS];
                if locator.scope() != BindingLocatorScope::Stack(first_scope) {
                    all_same_scope = false;
                    break;
                }
                let bidx = locator.binding_index();
                if func_env.is_absent_binding(bidx) {
                    return 0;
                }
                bidxs[i] = bidx;
            }
            if all_same_scope {
                for (item, &bidx) in slice.iter_mut().zip(&bidxs[..count]) {
                    let is_def_var = (item.binding & FRAME_BINDING_INIT_DEF_VAR) != 0;
                    let want_slot = (item.binding & FRAME_BINDING_INIT_WANT_SLOT) != 0;
                    if is_def_var {
                        func_env.set_if_uninitialized(bidx, JsValue::undefined());
                    } else {
                        let value = unsafe {
                            Value {
                                bits: item.bits,
                                owner: item.owner,
                            }
                            .clone_value()
                        };
                        func_env.set(bidx, value);
                    }
                    if want_slot {
                        item.owner = func_env.jit_slot(bidx).unwrap_or(ptr::null());
                    }
                }
                return 1;
            }
        }
    }

    // General path: multiple scopes, >32 items, or non-function declarative scope.
    // Pre-validate every binding before mutating any slot so failure leaves
    // zero side effects and cleanly deopts to the first op in the run.
    let mut cached_scope = usize::MAX;
    let mut cached_env: Option<&DeclarativeEnvironment> = None;
    for item in slice.iter() {
        let binding = item.binding & !FRAME_BINDING_INIT_FLAGS;
        let locator = &bindings[binding];
        let BindingLocatorScope::Stack(index) = locator.scope() else {
            return 0;
        };
        let scope_idx = index as usize;
        let environment = if scope_idx == cached_scope {
            cached_env.expect("cached declarative environment")
        } else {
            let Some(Environment::Declarative(env)) = environments.get(scope_idx) else {
                return 0;
            };
            if env.kind().as_module().is_some() || (env.is_function() && env.poisoned()) {
                return 0;
            }
            cached_scope = scope_idx;
            cached_env = Some(env);
            env
        };
        if environment.is_absent_binding(locator.binding_index()) {
            return 0;
        }
    }
    for item in slice.iter_mut() {
        let is_def_var = (item.binding & FRAME_BINDING_INIT_DEF_VAR) != 0;
        let want_slot = (item.binding & FRAME_BINDING_INIT_WANT_SLOT) != 0;
        let binding = item.binding & !FRAME_BINDING_INIT_FLAGS;
        let locator = &bindings[binding];
        let BindingLocatorScope::Stack(index) = locator.scope() else {
            unreachable!("pre-validated stack scope");
        };
        let scope_idx = index as usize;
        let environment = if scope_idx == cached_scope {
            cached_env.expect("cached declarative environment")
        } else {
            let Some(Environment::Declarative(env)) = environments.get(scope_idx) else {
                unreachable!("pre-validated declarative environment");
            };
            cached_scope = scope_idx;
            cached_env = Some(env);
            env
        };
        let bidx = locator.binding_index();
        if is_def_var {
            environment.set_if_uninitialized(bidx, JsValue::undefined());
        } else {
            let value = unsafe {
                Value {
                    bits: item.bits,
                    owner: item.owner,
                }
                .clone_value()
            };
            environment.set(bidx, value);
        }
        if want_slot {
            item.owner = environment.jit_slot(bidx).unwrap_or(ptr::null());
        }
    }
    1
}

fn fill_captured_slots_from(
    code: &CodeBlock,
    realm: &crate::realm::Realm,
    environments: &crate::environments::EnvironmentStack,
    binding_ids: &[u32],
    out: &mut [*const JsValue],
) -> Option<*const u8> {
    let Some(current_env) = environments
        .current_declarative_ref(realm.environment())
        .filter(|environment| !environment.with() && !environment.poisoned())
    else {
        out.fill(ptr::null());
        return None;
    };
    let poison_flag = current_env.jit_poison_flag().cast::<u8>();
    let mut cached_scope = usize::MAX;
    let mut cached_env: Option<&DeclarativeEnvironment> = None;
    let mut cached_func = None;
    let mut all_non_null = true;
    for (&binding, dst) in binding_ids.iter().zip(out.iter_mut()) {
        let locator = &code.bindings[binding as usize];
        let BindingLocatorScope::Stack(index) = locator.scope() else {
            *dst = ptr::null();
            all_non_null = false;
            continue;
        };
        let scope_idx = index as usize;
        if scope_idx != cached_scope {
            cached_scope = scope_idx;
            let Some(Environment::Declarative(env)) = environments.get(scope_idx) else {
                cached_env = None;
                cached_func = None;
                *dst = ptr::null();
                all_non_null = false;
                continue;
            };
            if let Some(func_env) = env.kind().as_function() {
                if env.poisoned() {
                    cached_env = None;
                    cached_func = None;
                    *dst = ptr::null();
                    all_non_null = false;
                    continue;
                }
                cached_env = Some(env);
                cached_func = Some(func_env);
            } else {
                cached_env = Some(env);
                cached_func = None;
            }
        }
        let slot = if let Some(func_env) = cached_func {
            func_env
                .jit_slot(locator.binding_index())
                .unwrap_or(ptr::null())
        } else if let Some(env) = cached_env {
            env.jit_slot(locator.binding_index()).unwrap_or(ptr::null())
        } else {
            ptr::null()
        };
        if slot.is_null() {
            all_non_null = false;
        }
        *dst = slot;
    }
    all_non_null.then_some(poison_flag)
}

extern "C" fn fetch_captured_slots_batch_cached(
    activation: *mut Activation,
    function: *const Function,
    callee_bits: u64,
    callee: *const JsValue,
    bindings_ptr: *const u32,
    cache_ptr: *const CapturedSlotsCache,
    local_slots_ptr: *mut *const JsValue,
) -> usize {
    // SAFETY: activation, function, callee owner, bindings slice, boxed cache, and optional
    // caller stack buffer stay live for the duration of this call.
    let cache = unsafe { &*cache_ptr };
    let count = cache.binding_count;
    let total = count + 1;
    let use_local = !local_slots_ptr.is_null();
    let target_ptr = if use_local {
        local_slots_ptr
    } else {
        cache.slots_ptr()
    };
    let out_slots = unsafe { std::slice::from_raw_parts_mut(target_ptr, total) };
    let function = unsafe { &*function };
    let code = function.code();
    let binding_ids = unsafe { std::slice::from_raw_parts(bindings_ptr, count) };
    debug_assert!(
        binding_ids
            .iter()
            .all(|&b| function.plan.is_outer_captured(code, b as usize))
    );
    let clear_on_fail = |cache: &CapturedSlotsCache, out_slots: &mut [*const JsValue]| {
        if !use_local || cache.callee_bits.get() == callee_bits {
            cache.callee_bits.set(0);
            *cache.callee_owner.borrow_mut() = None;
        }
        out_slots.fill(ptr::null());
    };
    let Some(object) = (unsafe { callee.as_ref() }).and_then(JsValue::as_object_borrowed) else {
        clear_on_fail(cache, out_slots);
        return 0;
    };
    if !OrdinaryFunction::is_function_object(&object) {
        clear_on_fail(cache, out_slots);
        return 0;
    }
    #[cfg(not(feature = "trace"))]
    // SAFETY: `OrdinaryFunction::is_function_object` verified the concrete
    // type, `callee` keeps it alive, and no JS runs while reading `environments`.
    let Some(ordinary) = (unsafe { object.downcast_ref_unguarded::<OrdinaryFunction>() }) else {
        clear_on_fail(cache, out_slots);
        return 0;
    };
    #[cfg(feature = "trace")]
    let Some(ordinary) = ({
        if object.try_borrow().is_err() {
            clear_on_fail(cache, out_slots);
            return 0;
        }
        object.downcast_ref::<OrdinaryFunction>()
    }) else {
        clear_on_fail(cache, out_slots);
        return 0;
    };
    let Some(poison_flag) = fill_captured_slots_from(
        code,
        &function.realm,
        &ordinary.environments,
        binding_ids,
        &mut out_slots[..count],
    ) else {
        clear_on_fail(cache, out_slots);
        return 0;
    };
    if callee_bits == 0 {
        clear_on_fail(cache, out_slots);
        return 0;
    }
    // The trailing slot stores an opaque `*const u8` poison-flag address loaded
    // back as a raw word by JIT code; it is never dereferenced as `JsValue`.
    #[allow(clippy::cast_ptr_alignment)]
    {
        out_slots[count] = poison_flag.cast::<JsValue>();
    }
    let generation = unsafe { *(*activation).const_gen };
    if use_local {
        if cache.promote_immediately || cache.last_miss_callee.get() == callee_bits {
            // Promote into the shared cache so future / recursive invocations
            // hit inline without calling Rust.
            let cache_slots = unsafe { std::slice::from_raw_parts_mut(cache.slots_ptr(), total) };
            cache_slots.copy_from_slice(out_slots);
            *cache.callee_owner.borrow_mut() = Some(JsObject::clone(&object));
            cache.callee_bits.set(callee_bits);
            cache.generation.set(generation);
        } else {
            cache.last_miss_callee.set(callee_bits);
        }
        local_slots_ptr as usize
    } else {
        *cache.callee_owner.borrow_mut() = Some(JsObject::clone(&object));
        cache.callee_bits.set(callee_bits);
        cache.generation.set(generation);
        cache.slots_ptr() as usize
    }
}

/// Stack-allocated storage for a lazily materialized `EnvironmentStack` inside
/// a `lazy_vm_env` JIT frame.
#[repr(C)]
pub(super) struct LazyVmEnv {
    pub(super) active: u8,
    prev_env: *const crate::environments::EnvironmentStack,
    env: std::mem::MaybeUninit<crate::environments::EnvironmentStack>,
}

/// Arguments passed on the stack from JIT code to [`materialize_lazy_vm_env`].
#[repr(C)]
pub(super) struct LazyEnvArgs {
    pub(super) this_val: Value,
    pub(super) callee_val: Value,
    pub(super) init_mask: u64,
    pub(super) values: *mut Value,
    pub(super) out_slots: *mut *const JsValue,
}

const _: () = assert!(align_of::<LazyVmEnv>() <= 8 && align_of::<LazyEnvArgs>() <= 8);

extern "C" fn materialize_lazy_vm_env(
    activation: *mut Activation,
    function: *const Function,
    lazy: *mut LazyVmEnv,
    args: *const LazyEnvArgs,
) {
    // SAFETY: `activation`, `function`, `lazy`, `args`, `values[..num_bindings]`,
    // and `out_slots[..num_bindings]` remain live for the duration of the call.
    // The caller initialized `lazy.active = 0` at entry and verified at `pc == 0`
    // that `this_val` is valid for `build_fast_vm_environments` and `callee_val`
    // is an ordinary function with `has_function_scope()`.
    if unsafe { (*lazy).active } != 0 {
        return;
    }
    let function = unsafe { &*function };
    let args = unsafe { &*args };
    let own_idx = function
        .plan
        .own_scope_stack_idx
        .expect("lazy vm env own scope") as usize;
    let num_bindings = function.plan.own_scope_bindings as usize;
    let callee_ref = unsafe { args.callee_val.owner.as_ref() }.expect("lazy env callee owner");
    let env = super::build_fast_vm_environments(callee_ref, args.this_val)
        .expect("lazy vm env build after entry this guard");
    let values = unsafe { std::slice::from_raw_parts_mut(args.values, num_bindings) };
    let out_slots = unsafe { std::slice::from_raw_parts_mut(args.out_slots, num_bindings) };
    let unpoisoned = env
        .current_declarative_ref(function.realm.environment())
        .is_some_and(|e| !e.with() && !e.poisoned());
    let undef_bits = JsValue::undefined().jit_bits();
    if let Some(Environment::Declarative(decl)) = env.get(own_idx) {
        for (idx, (val, slot_out)) in values.iter_mut().zip(out_slots.iter_mut()).enumerate() {
            if (args.init_mask >> idx) & 1 != 0 {
                let js_val = unsafe { val.clone_value() };
                decl.set(idx as u32, js_val);
                *slot_out = if unpoisoned {
                    decl.jit_slot(idx as u32).unwrap_or(ptr::null())
                } else {
                    ptr::null()
                };
            } else {
                *slot_out = ptr::null();
            }
            val.bits = undef_bits;
            val.owner = ptr::null();
        }
    } else {
        for val in values.iter_mut() {
            val.bits = undef_bits;
            val.owner = ptr::null();
        }
        out_slots.fill(ptr::null());
    }
    unsafe {
        (*lazy).prev_env = (*activation).active_environments;
        (*lazy).env.write(env);
        (*lazy).active = 1;
        (*activation).active_environments = (*lazy).env.as_ptr();
    }
}

extern "C" fn drop_lazy_vm_env(activation: *mut Activation, lazy: *mut LazyVmEnv) {
    // SAFETY: `lazy.active` is initialized to 0 in the prologue and set to 1
    // iff `materialize_lazy_vm_env` initialized `lazy.env`.
    unsafe {
        if (*lazy).active == 0 {
            return;
        }
        (*lazy).active = 0;
        (*activation).active_environments = (*lazy).prev_env;
        (*lazy).env.assume_init_drop();
    }
}

extern "C" fn get_function(
    activation: *mut Activation,
    function: *const Function,
    index: usize,
) -> *const JsValue {
    // SAFETY: activation, context, and function metadata stay live for the native call.
    if unsafe { (*activation).objects_is_full() } {
        return ptr::null();
    }
    let function = unsafe { &*function };
    let code = function.code().constant_function(index);
    let ctx = unsafe { &mut *(*activation).context };
    let closure = if let Some(environments) = unsafe { (*activation).active_environments.as_ref() }
    {
        let code = code.lazy_compiled.get().cloned().unwrap_or(code);
        if code.is_generator() || code.is_async() {
            return ptr::null();
        }
        let name: JsValue = code.name().clone().into();
        let length: JsValue = code.length.into();
        let script_or_module = function
            .runnable
            .clone()
            .or_else(|| ctx.get_active_script_or_module());
        let has_prototype_property = code.has_prototype_property();
        let ordinary = OrdinaryFunction::new(
            code,
            environments.snapshot_for_closure(),
            script_or_module,
            function.realm.clone(),
        );
        let templates = function.realm.intrinsics().templates();
        if has_prototype_property {
            let prototype = templates
                .function_prototype()
                .create(OrdinaryObject, [JsValue::undefined()]);
            let constructor = templates
                .function_with_prototype()
                .create(ordinary, [length, name, prototype.clone().into()]);
            prototype.borrow_mut().properties_mut().storage[0] = constructor.clone().into();
            constructor
        } else {
            templates.function().create(ordinary, [length, name])
        }
    } else {
        create_function_object_fast(code, ctx)
    };
    unsafe { (&*activation).push_object(closure) }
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
        let owner = unsafe { (&*activation).push_root(value) };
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
    activation: *const Activation,
    receiver: *const JsValue,
    index: i32,
    bits: u64,
    owner: *const JsValue,
    meta: *const ArrayProtoMeta,
) -> u8 {
    // SAFETY: source owners and boxed meta stay live for the whole optimized activation.
    let meta = unsafe { &*meta };
    let Some(receiver_ref) = (unsafe { receiver.as_ref() }) else {
        return 0;
    };
    let Some(array) = receiver_ref.as_object_borrowed() else {
        return 0;
    };
    if index < 0 || !array.is_array() {
        return 0;
    }
    let Ok(mut array) = array.try_borrow_mut() else {
        return 0;
    };
    if bits & JsValue::JIT_KIND_MASK == JsValue::JIT_INT32_TAG
        && let IndexedProperties::DenseI32(values) = &mut array.properties_mut().indexed_properties
        && let Some(slot) = values.get_mut(index as usize)
    {
        *slot = bits as i32;
        return 1;
    }
    // SAFETY: the source is live throughout the store. Clone before mutating
    // `indexed_properties` so a transient owner pointing into the same array
    // cannot dangle across reallocation, and never dereference `owner` for
    // primitives whose bits are already unboxed.
    let value = unsafe { Value { bits, owner }.clone_value() };
    let value = &value;
    let index = index as u32;
    if array.properties_mut().replace_element(index, value) {
        return 1;
    }

    if !array.extensible {
        return 0;
    }
    let key = PropertyKey::from(index);
    let dense_append = array
        .properties()
        .indexed_properties
        .dense_len()
        .is_some_and(|len| len == index as usize);
    let (length_slot_index, grows) = {
        let properties = array.properties();
        if !dense_append && properties.contains_key(&key) {
            return 0;
        }
        if properties.shape.to_addr_usize() == meta.array_shape_addr {
            let Some(old_len) = properties.storage[0].as_number() else {
                return 0;
            };
            let grows = f64::from(index) >= old_len;
            let unshadowed = if let Some(chain) = &meta.fast_chain
                && chain.chain_cell.is_valid()
            {
                #[cfg(not(feature = "trace"))]
                // SAFETY: `meta` keeps both prototypes alive, and `shape == array_shape`
                // guarantees `array` does not alias `Array.prototype` or `Object.prototype`.
                unsafe {
                    chain
                        .array_proto
                        .try_borrow_unguarded()
                        .is_some_and(|p| p.properties().indexed_properties.is_known_empty())
                        && chain
                            .object_proto
                            .try_borrow_unguarded()
                            .is_some_and(|p| p.properties().indexed_properties.is_known_empty())
                }
                #[cfg(feature = "trace")]
                {
                    chain
                        .array_proto
                        .try_borrow()
                        .is_ok_and(|p| p.properties().indexed_properties.is_known_empty())
                        && chain
                            .object_proto
                            .try_borrow()
                            .is_ok_and(|p| p.properties().indexed_properties.is_known_empty())
                }
            } else {
                unshadowed_index(&properties.shape, &key, 4)
            };
            if !unshadowed {
                return 0;
            }
            (0, grows)
        } else {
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
        }
    };
    let properties = array.properties_mut();
    let pushed = dense_append && properties.indexed_properties.push_dense(value);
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
        let (tag, shape_id) = properties.shape.jit_identity();
        let array_addr = (receiver_ref.jit_bits() & JsValue::JIT_POINTER_MASK) as usize;
        // SAFETY: `activation` stays live for the entire native activation.
        let activation = unsafe { &*activation };
        let watch = activation.const_watch();
        if watch.contains_object(array_addr)
            || (tag == Shape::JIT_SHARED_TAG && watch.contains_shape(shape_id))
        {
            activation.bump_const_gen();
            return 2;
        }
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
    let left_kind = left & JsValue::JIT_KIND_MASK;
    let right_kind = right & JsValue::JIT_KIND_MASK;
    if left == right && left_kind >= JsValue::JIT_INT32_TAG {
        return 1;
    }
    if left_kind == JsValue::JIT_STRING_TAG && right_kind == JsValue::JIT_STRING_TAG {
        // SAFETY: string values always have non-null live owners.
        if let (Some(l), Some(r)) = (unsafe { left_owner.as_ref() }, unsafe {
            right_owner.as_ref()
        }) && let (Some(left_str), Some(right_str)) =
            (l.as_string_borrowed(), r.as_string_borrowed())
        {
            return u8::from(left_str.as_str() == right_str.as_str());
        }
    }
    if mode == Equality::Strict as u8
        && left_kind != right_kind
        && (left_kind > JsValue::JIT_INT32_TAG || right_kind > JsValue::JIT_INT32_TAG)
    {
        return 0;
    }
    // SAFETY: null owners denote valid non-owning primitives. Owned words are
    // never reinterpreted as JsValues, even for comparisons.
    unsafe {
        let (left_primitive, right_primitive);
        let left = if left_kind >= JsValue::JIT_FIRST_POINTER_TAG
            && let Some(left) = left_owner.as_ref()
        {
            left
        } else {
            left_primitive = JsValue::from_jit_primitive(left);
            &left_primitive
        };
        let right = if right_kind >= JsValue::JIT_FIRST_POINTER_TAG
            && let Some(right) = right_owner.as_ref()
        {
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
    if base.is_finite() && (0.0..=1024.0).contains(&exponent) && exponent.fract() == 0.0 {
        let mut exp = exponent as u32;
        let mut acc = 1.0_f64;
        let mut factor = base;
        while exp != 0 {
            if (exp & 1) != 0 {
                acc *= factor;
            }
            exp >>= 1;
            if exp != 0 {
                factor *= factor;
            }
        }
        return acc;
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
    meta: *const ArrayProtoMeta,
) -> u64 {
    // SAFETY: receiver_owner, non-null owner, and boxed meta stay live for the call.
    let meta = unsafe { &*meta };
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
    let Some(length) = plain_dense_array_length(&array, meta.array_shape_addr) else {
        return JsValue::null().jit_bits();
    };
    let Some(new_length) = length
        .checked_add(1)
        .and_then(|len| i32::try_from(len).ok())
    else {
        return JsValue::null().jit_bits();
    };
    if !array.extensible {
        return JsValue::null().jit_bits();
    }
    let no_elements = if let Some(chain) = &meta.fast_chain
        && chain.chain_cell.is_valid()
    {
        #[cfg(not(feature = "trace"))]
        // SAFETY: `meta` keeps both prototypes alive, and `array.shape == array_shape`
        // (whose prototype is `Array.prototype`) guarantees `array` does not alias
        // `Array.prototype` or `Object.prototype`.
        unsafe {
            chain
                .array_proto
                .try_borrow_unguarded()
                .is_some_and(|p| p.properties().indexed_properties.is_known_empty())
                && chain
                    .object_proto
                    .try_borrow_unguarded()
                    .is_some_and(|p| p.properties().indexed_properties.is_known_empty())
        }
        #[cfg(feature = "trace")]
        {
            chain
                .array_proto
                .try_borrow()
                .is_ok_and(|p| p.properties().indexed_properties.is_known_empty())
                && chain
                    .object_proto
                    .try_borrow()
                    .is_ok_and(|p| p.properties().indexed_properties.is_known_empty())
        }
    } else {
        chain_has_no_elements(&array)
    };
    if !no_elements {
        return JsValue::null().jit_bits();
    }
    // SAFETY: the source is live throughout the push. Clone before mutating
    // `indexed_properties` so a transient owner pointing into the same array
    // cannot dangle across reallocation, and never dereference `owner` for
    // primitives whose bits are already unboxed.
    let value = unsafe { Value { bits, owner }.clone_value() };
    let properties = array.properties_mut();
    let pushed = properties.indexed_properties.push_dense(&value);
    debug_assert!(pushed, "dense storage always accepts a push");
    properties.storage[0] = JsValue::new(new_length);
    JsValue::new(new_length).jit_bits()
}

extern "C" fn array_push_dense_grow(
    receiver_owner: *const JsValue,
    bits: u64,
    owner: *const JsValue,
    new_len_bits: u64,
) -> u64 {
    // SAFETY: Caller already verified receiver is an unborrowed extensible plain
    // dense array with clean prototype chain and `len == dense_len < i32::MAX`.
    // Clone before mutating `indexed_properties` so a transient owner pointing
    // into the same array cannot dangle across reallocation.
    let value = unsafe { Value { bits, owner }.clone_value() };
    let Some(object) = (unsafe { receiver_owner.as_ref() }).and_then(JsValue::as_object_borrowed)
    else {
        return JsValue::null().jit_bits();
    };
    let Ok(mut array) = object.try_borrow_mut() else {
        return JsValue::null().jit_bits();
    };
    let properties = array.properties_mut();
    let pushed = properties.indexed_properties.push_dense(&value);
    debug_assert!(pushed, "dense storage always accepts a push");
    // SAFETY: `new_len_bits` is a JIT-encoded `i32` primitive (`len + 1`).
    properties.storage[0] = unsafe { JsValue::from_jit_primitive(new_len_bits) };
    new_len_bits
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
        unsafe { (*activation).push_root(element) }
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
    if unsafe { (*activation).objects_is_full() } {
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
        #[cfg(not(feature = "trace"))]
        // SAFETY: `callee` keeps the object alive; this probe only inspects
        // layout and data slots, and the reference expires before allocating.
        let hit = unsafe { callee_obj.try_borrow_unguarded() }.is_some_and(|ctor_ref| {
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
        #[cfg(feature = "trace")]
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
            let this_obj =
                JsObject::from_shape_and_data(cache.instance_shape.clone(), OrdinaryObject)
                    .upcast();
            return unsafe { (&*activation).push_object(this_obj) };
        }
    }

    let ctx = unsafe { &mut *(*activation).context };
    let Some(this_obj) = try_construct_ordinary_receiver(&callee_obj, ctx) else {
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
    unsafe { (&*activation).push_object(this_obj) }
}

#[cfg(not(feature = "trace"))]
extern "C" fn construct_apply_forward_receiver(
    activation: *mut Activation,
    meta: *const ApplyForwardConstructMeta,
    out_target_owner: *mut *const JsValue,
) -> *const JsValue {
    // SAFETY: activation and boxed metadata stay live for the native call.
    if unsafe { (*activation).objects_is_full() } {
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
        // SAFETY: metadata owns each object and verified `uses_ordinary_named_reads()`
        // (immutable vtable) once when populating `fast_cache`. All references expire
        // before allocating.
        let hit = (|| -> Option<()> {
            {
                let wrapper_ref = unsafe { meta.wrapper.try_borrow_unguarded() }?;
                if wrapper_ref.shape().to_addr_usize() != cache.wrapper_shape_addr {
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
                let proto_ref = unsafe { cache.expected_proto.try_borrow_unguarded() }?;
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
                let target_ref = unsafe { cache.expected_target_obj.try_borrow_unguarded() }?;
                if target_ref.shape().to_addr_usize() != cache.target_shape_addr {
                    return None;
                }
            }
            {
                // `cache.fn_proto_chain.is_valid()` guarantees `Function.prototype`'s
                // shape (and `apply_slot_index`) has not changed.
                let fn_proto_ref = unsafe { cache.expected_fn_proto.try_borrow_unguarded() }?;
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
            let this_obj =
                JsObject::from_shape_and_data(cache.instance_shape.clone(), OrdinaryObject)
                    .upcast();
            let this_owner = unsafe { (&*activation).push_object(this_obj) };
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
    let result = (|| {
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
                    expected_target_obj: target_obj.clone(),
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
    })();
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

/// Allocates an ordinary object with `shape` and `count` staged property values,
/// specializing small fixed arities (1..=4) to avoid generic iterator overhead.
#[inline]
unsafe fn alloc_initialized_ordinary(shape: Shape, values: *const Value, count: usize) -> JsObject {
    // SAFETY: caller guarantees `values` points to `count` valid staged `Value` slots.
    unsafe {
        match count {
            1 => JsObject::from_shape_and_values(
                shape,
                [values.read().clone_value()].into_iter(),
                OrdinaryObject,
            ),
            2 => JsObject::from_shape_and_values(
                shape,
                [
                    values.read().clone_value(),
                    values.add(1).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            3 => JsObject::from_shape_and_values(
                shape,
                [
                    values.read().clone_value(),
                    values.add(1).read().clone_value(),
                    values.add(2).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            4 => JsObject::from_shape_and_values(
                shape,
                [
                    values.read().clone_value(),
                    values.add(1).read().clone_value(),
                    values.add(2).read().clone_value(),
                    values.add(3).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            5 => JsObject::from_shape_and_values(
                shape,
                [
                    values.read().clone_value(),
                    values.add(1).read().clone_value(),
                    values.add(2).read().clone_value(),
                    values.add(3).read().clone_value(),
                    values.add(4).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            6 => JsObject::from_shape_and_values(
                shape,
                [
                    values.read().clone_value(),
                    values.add(1).read().clone_value(),
                    values.add(2).read().clone_value(),
                    values.add(3).read().clone_value(),
                    values.add(4).read().clone_value(),
                    values.add(5).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            7 => JsObject::from_shape_and_values(
                shape,
                [
                    values.read().clone_value(),
                    values.add(1).read().clone_value(),
                    values.add(2).read().clone_value(),
                    values.add(3).read().clone_value(),
                    values.add(4).read().clone_value(),
                    values.add(5).read().clone_value(),
                    values.add(6).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            8 => JsObject::from_shape_and_values(
                shape,
                [
                    values.read().clone_value(),
                    values.add(1).read().clone_value(),
                    values.add(2).read().clone_value(),
                    values.add(3).read().clone_value(),
                    values.add(4).read().clone_value(),
                    values.add(5).read().clone_value(),
                    values.add(6).read().clone_value(),
                    values.add(7).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            _ => JsObject::from_shape_and_values(
                shape,
                (0..count).map(|index| values.add(index).read().clone_value()),
                OrdinaryObject,
            ),
        }
    }
}

extern "C" fn construct_initialized_direct_2(
    activation: *mut Activation,
    meta: *const DirectInitConstructMeta,
    callee: *const JsValue,
    v0_bits: u64,
    v0_owner: *const JsValue,
    v1_bits: u64,
    v1_owner: *const JsValue,
) -> *const JsValue {
    // SAFETY: activation, boxed metadata, callee owner, and field owners
    // stay live for the duration of the helper call.
    if unsafe { (*activation).objects_is_full() } {
        return ptr::null();
    }
    let Some(callee_val) = (unsafe { callee.as_ref() }) else {
        return ptr::null();
    };
    let Some(callee_obj) = callee_val.as_object_borrowed() else {
        return ptr::null();
    };
    let meta_ref = unsafe { &*meta };
    if let Some(cache) = meta_ref.fast_cache.get()
        && cache.chain_cell.is_valid()
        && (callee_val.jit_bits() == cache.ctor_bits || callee_obj.uses_ordinary_named_reads())
    {
        #[cfg(not(feature = "trace"))]
        let hit = unsafe { callee_obj.try_borrow_unguarded() }.is_some_and(|ctor_ref| {
            ctor_ref.shape().to_addr_usize() == cache.ctor_shape_addr
                && ctor_ref
                    .properties()
                    .storage
                    .get(cache.proto_slot_index)
                    .is_some_and(|slot| slot.jit_bits() == cache.expected_proto_bits)
        });
        #[cfg(feature = "trace")]
        let hit = callee_obj.try_borrow().is_ok_and(|ctor_ref| {
            ctor_ref.shape().to_addr_usize() == cache.ctor_shape_addr
                && ctor_ref
                    .properties()
                    .storage
                    .get(cache.proto_slot_index)
                    .is_some_and(|slot| slot.jit_bits() == cache.expected_proto_bits)
        });
        if hit {
            let v0 = unsafe {
                Value {
                    bits: v0_bits,
                    owner: v0_owner,
                }
                .clone_value()
            };
            let v1 = unsafe {
                Value {
                    bits: v1_bits,
                    owner: v1_owner,
                }
                .clone_value()
            };
            let this_obj = JsObject::from_shape_and_values(
                cache.final_shape.clone(),
                [v0, v1].into_iter(),
                OrdinaryObject,
            );
            return unsafe { (&*activation).push_object(this_obj) };
        }
    }
    let staged = [
        Value {
            bits: v0_bits,
            owner: v0_owner,
        },
        Value {
            bits: v1_bits,
            owner: v1_owner,
        },
    ];
    construct_initialized_direct(activation, meta, callee, staged.as_ptr())
}

extern "C" fn construct_initialized_direct(
    activation: *mut Activation,
    meta: *const DirectInitConstructMeta,
    callee: *const JsValue,
    values: *const Value,
) -> *const JsValue {
    // SAFETY: activation, boxed metadata, callee owner, and staged value slots
    // stay live for the duration of the helper call.
    if unsafe { (*activation).objects_is_full() } {
        return ptr::null();
    }
    let Some(callee_val) = (unsafe { callee.as_ref() }) else {
        return ptr::null();
    };
    let Some(callee_obj) = callee_val.as_object_borrowed() else {
        return ptr::null();
    };
    let meta = unsafe { &*meta };
    let count = meta.keys.len();

    if let Some(cache) = meta.fast_cache.get()
        && cache.chain_cell.is_valid()
        && (callee_val.jit_bits() == cache.ctor_bits || callee_obj.uses_ordinary_named_reads())
    {
        #[cfg(not(feature = "trace"))]
        // SAFETY: `callee` keeps the object alive; this probe only inspects
        // layout and data slots, and the reference expires before allocating.
        let hit = unsafe { callee_obj.try_borrow_unguarded() }.is_some_and(|ctor_ref| {
            ctor_ref.shape().to_addr_usize() == cache.ctor_shape_addr
                && ctor_ref
                    .properties()
                    .storage
                    .get(cache.proto_slot_index)
                    .is_some_and(|slot| slot.jit_bits() == cache.expected_proto_bits)
        });
        #[cfg(feature = "trace")]
        let hit = callee_obj.try_borrow().is_ok_and(|ctor_ref| {
            ctor_ref.shape().to_addr_usize() == cache.ctor_shape_addr
                && ctor_ref
                    .properties()
                    .storage
                    .get(cache.proto_slot_index)
                    .is_some_and(|slot| slot.jit_bits() == cache.expected_proto_bits)
        });
        if hit {
            let this_obj =
                unsafe { alloc_initialized_ordinary(cache.final_shape.clone(), values, count) };
            return unsafe { (&*activation).push_object(this_obj) };
        }
    }

    let ctx = unsafe { &mut *(*activation).context };
    let Some(this_obj) = (|| {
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
                    ctor_bits: callee_val.jit_bits(),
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
    })() else {
        return ptr::null();
    };
    unsafe { (&*activation).push_object(this_obj) }
}

#[cfg(not(feature = "trace"))]
extern "C" fn construct_initialized_apply_forward(
    activation: *mut Activation,
    meta: *const ApplyForwardInitConstructMeta,
    values: *const Value,
) -> *const JsValue {
    // SAFETY: activation, boxed metadata, and staged value slots stay live for
    // the duration of the helper call.
    if unsafe { (*activation).objects_is_full() } {
        return ptr::null();
    }
    let meta = unsafe { &*meta };
    let count = meta.keys.len();

    if let Some(cache) = meta.fast_cache.get()
        && cache.chain_cell.is_valid()
        && cache.fn_proto_chain.is_valid()
    {
        // SAFETY: metadata owns each object and verified `uses_ordinary_named_reads()`
        // (immutable vtable) once when populating `fast_cache`. All references expire
        // before allocating.
        let hit = (|| -> Option<()> {
            {
                let wrapper_ref = unsafe { meta.wrapper.try_borrow_unguarded() }?;
                if wrapper_ref.shape().to_addr_usize() != cache.wrapper_shape_addr {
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
                let proto_ref = unsafe { cache.expected_proto.try_borrow_unguarded() }?;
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
                let target_ref = unsafe { cache.expected_target_obj.try_borrow_unguarded() }?;
                if target_ref.shape().to_addr_usize() != cache.target_shape_addr {
                    return None;
                }
            }
            {
                // `cache.fn_proto_chain.is_valid()` guarantees `Function.prototype`'s
                // shape (and `apply_slot_index`) has not changed.
                let fn_proto_ref = unsafe { cache.expected_fn_proto.try_borrow_unguarded() }?;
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
            let this_obj =
                unsafe { alloc_initialized_ordinary(cache.final_shape.clone(), values, count) };
            return unsafe { (&*activation).push_object(this_obj) };
        }
    }

    let ctx = unsafe { &mut *(*activation).context };
    let Some(this_obj) = (|| {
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
                    expected_target_obj: target_obj.clone(),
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
    })() else {
        return ptr::null();
    };
    unsafe { (&*activation).push_object(this_obj) }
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
pub(super) struct VirtualStateEntry {
    pub(super) final_shape: Shape,
    #[unsafe_ignore_trace]
    pub(super) final_shape_addr: usize,
    #[unsafe_ignore_trace]
    pub(super) slot_order: Box<[usize]>,
    #[unsafe_ignore_trace]
    pub(super) keys: Rc<[PropertyKey]>,
}

#[derive(Finalize, Trace)]
pub(super) struct VirtualStateTable {
    pub(super) entries: Box<[VirtualStateEntry]>,
}

#[derive(Finalize, Trace)]
pub(super) struct VirtualConstructMeta {
    pub(super) template: MaterializeTemplate,
    pub(super) base_shape: Shape,
    #[unsafe_ignore_trace]
    pub(super) base_shape_addr: usize,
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
        let base_shape_addr =
            base_shape.as_shared()?.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET;
        let ctor_obj_ptr = (ctor_bits & JsValue::JIT_POINTER_MASK) as usize;
        Some(Self {
            template: MaterializeTemplate {
                final_shape,
                final_shape_addr,
                keys: Rc::from(keys),
            },
            base_shape,
            base_shape_addr,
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
        let base_shape_addr =
            base_shape.as_shared()?.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET;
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
            base_shape,
            base_shape_addr,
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

    /// Extends the prototype setter guard to cover all `union_keys` and builds
    /// a `VirtualStateTable` with exact final shapes and slot orders for each
    /// discovered key sequence in `state_key_lists`.
    pub(super) fn extend_with_states(
        &mut self,
        state_key_lists: &[Vec<PropertyKey>],
        union_keys: &[PropertyKey],
    ) -> Option<VirtualStateTable> {
        let expected_proto = match &self.guard {
            VirtualConstructGuard::Direct {
                _expected_proto: expected_proto,
                ..
            } => expected_proto.clone(),
            #[cfg(not(feature = "trace"))]
            VirtualConstructGuard::ApplyForward {
                _expected_proto: expected_proto,
                ..
            } => expected_proto.clone(),
        };
        let wide_chain = chain_without_setters(&expected_proto, union_keys)?;
        if !wide_chain.is_valid() {
            return None;
        }
        let mut entries = Vec::with_capacity(state_key_lists.len());
        for keys in state_key_lists {
            let final_shape = build_final_shape(&self.base_shape, keys)?;
            let final_shape_addr =
                final_shape.as_shared()?.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET;
            let mut slot_order = Vec::with_capacity(keys.len());
            for key in keys {
                let idx = union_keys.iter().position(|k| k == key)?;
                slot_order.push(idx);
            }
            entries.push(VirtualStateEntry {
                final_shape,
                final_shape_addr,
                slot_order: slot_order.into_boxed_slice(),
                keys: Rc::from(keys.as_slice()),
            });
        }
        match &mut self.guard {
            VirtualConstructGuard::Direct { chain_cell, .. } => *chain_cell = wide_chain,
            #[cfg(not(feature = "trace"))]
            VirtualConstructGuard::ApplyForward { chain_cell, .. } => *chain_cell = wide_chain,
        }
        Some(VirtualStateTable {
            entries: entries.into_boxed_slice(),
        })
    }

    /// Extends only the prototype setter guard to cover all `union_keys`
    /// (used for additional construct metas that share an existing `VirtualStateTable`).
    pub(super) fn widen_guard_keys(&mut self, union_keys: &[PropertyKey]) -> Option<()> {
        let expected_proto = match &self.guard {
            VirtualConstructGuard::Direct {
                _expected_proto: expected_proto,
                ..
            } => expected_proto.clone(),
            #[cfg(not(feature = "trace"))]
            VirtualConstructGuard::ApplyForward {
                _expected_proto: expected_proto,
                ..
            } => expected_proto.clone(),
        };
        let wide_chain = chain_without_setters(&expected_proto, union_keys)?;
        if !wide_chain.is_valid() {
            return None;
        }
        match &mut self.guard {
            VirtualConstructGuard::Direct { chain_cell, .. } => *chain_cell = wide_chain,
            #[cfg(not(feature = "trace"))]
            VirtualConstructGuard::ApplyForward { chain_cell, .. } => *chain_cell = wide_chain,
        }
        Some(())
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
    let obj = JsObject::from_shape_and_values(
        template.final_shape.clone(),
        (0..count).map(|index| unsafe { values.add(index).read().clone_value() }),
        OrdinaryObject,
    );
    let boxed = Box::new(JsValue::from(obj));
    let ptr = ptr::from_ref(&*boxed);
    unsafe {
        (*activation).exit_virtuals.push(boxed);
    }
    ptr
}

/// Materializes a multi-state (growing) virtual object on a cold deopt path.
pub(super) extern "C" fn materialize_virtual_object_state(
    activation: *mut Activation,
    table: *const VirtualStateTable,
    state_id: usize,
    values: *const Value,
) -> *const JsValue {
    // SAFETY: called only on cold deopt exit; activation, table, and spilled
    // union field values stay live for the duration of the call.
    let entry = unsafe { &(&*table).entries[state_id] };
    let obj = JsObject::from_shape_and_values(
        entry.final_shape.clone(),
        entry
            .slot_order
            .iter()
            .map(|&idx| unsafe { values.add(idx).read().clone_value() }),
        OrdinaryObject,
    );
    let boxed = Box::new(JsValue::from(obj));
    let ptr = ptr::from_ref(&*boxed);
    unsafe {
        (*activation).exit_virtuals.push(boxed);
    }
    ptr
}

/// Materializes a scalar-replaced `FinalShapeInit` object on a live execution
/// path (such as `Step::Return` or a merge-loss edge), pushing the rooted
/// `JsValue` into `activation.roots` and returning null if the root table is
/// full so the caller can deopt without side effects.
pub(super) extern "C" fn materialize_live_virtual_object(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    values: *const Value,
    count: usize,
) -> *const JsValue {
    // SAFETY: activation, template, and spilled field values stay live for the
    // duration of the call. Check root capacity before allocating so a null
    // return performs no side effects.
    let activation_ref = unsafe { &*activation };
    if activation_ref.objects_is_full() {
        return ptr::null();
    }
    let template = unsafe { &*template };
    let obj = unsafe { alloc_initialized_ordinary(template.final_shape.clone(), values, count) };
    activation_ref.push_object(obj)
}

/// Register-argument specialization of [`materialize_live_virtual_object`] for
/// 2-field objects (e.g. `sc_Pair(car, cdr)`), avoiding stack-spilling `Value`
/// pairs in hot recursive constructors.
pub(super) extern "C" fn materialize_live_virtual_object_2(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    v0_bits: u64,
    v0_owner: *const JsValue,
    v1_bits: u64,
    v1_owner: *const JsValue,
) -> *const JsValue {
    // SAFETY: activation, template, and field owners stay live for the
    // duration of the call. Check root capacity before allocating.
    let activation_ref = unsafe { &*activation };
    if activation_ref.objects_is_full() {
        return ptr::null();
    }
    let template = unsafe { &*template };
    let v0 = unsafe {
        Value {
            bits: v0_bits,
            owner: v0_owner,
        }
        .clone_value()
    };
    let v1 = unsafe {
        Value {
            bits: v1_bits,
            owner: v1_owner,
        }
        .clone_value()
    };
    let obj = JsObject::from_shape_and_values(
        template.final_shape.clone(),
        [v0, v1].into_iter(),
        OrdinaryObject,
    );
    activation_ref.push_object(obj)
}

/// Register-argument specialization of [`materialize_live_virtual_object`] for
/// 3-field objects (e.g. `Vector(x, y, z)`, `Color(r, g, b)`), fitting in
/// ARM64 `x0..x7` without stack-spilling `Value` pairs.
#[allow(clippy::too_many_arguments)]
pub(super) extern "C" fn materialize_live_virtual_object_3(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    v0_bits: u64,
    v0_owner: *const JsValue,
    v1_bits: u64,
    v1_owner: *const JsValue,
    v2_bits: u64,
    v2_owner: *const JsValue,
) -> *const JsValue {
    // SAFETY: activation, template, and field owners stay live for the
    // duration of the call. Check root capacity before allocating.
    let activation_ref = unsafe { &*activation };
    if activation_ref.objects_is_full() {
        return ptr::null();
    }
    let template = unsafe { &*template };
    let v0 = unsafe {
        Value {
            bits: v0_bits,
            owner: v0_owner,
        }
        .clone_value()
    };
    let v1 = unsafe {
        Value {
            bits: v1_bits,
            owner: v1_owner,
        }
        .clone_value()
    };
    let v2 = unsafe {
        Value {
            bits: v2_bits,
            owner: v2_owner,
        }
        .clone_value()
    };
    let obj = JsObject::from_shape_and_values(
        template.final_shape.clone(),
        [v0, v1, v2].into_iter(),
        OrdinaryObject,
    );
    activation_ref.push_object(obj)
}

/// Materializes a multi-state (growing) virtual object on a live execution
/// path, selecting the exact shape and property insertion order for `state_id`.
pub(super) extern "C" fn materialize_live_virtual_object_state(
    activation: *mut Activation,
    table: *const VirtualStateTable,
    state_id: usize,
    values: *const Value,
) -> *const JsValue {
    // SAFETY: activation, table, and spilled union field values stay live for
    // the duration of the call. Check root capacity before allocating.
    let activation_ref = unsafe { &*activation };
    if activation_ref.objects_is_full() {
        return ptr::null();
    }
    let entry = unsafe { &(&*table).entries[state_id] };
    let order = &*entry.slot_order;
    let shape = entry.final_shape.clone();
    // SAFETY: `order` indices are validated against `values` union slots.
    let obj = unsafe {
        match order {
            [i0] => JsObject::from_shape_and_values(
                shape,
                [values.add(*i0).read().clone_value()].into_iter(),
                OrdinaryObject,
            ),
            [i0, i1] => JsObject::from_shape_and_values(
                shape,
                [
                    values.add(*i0).read().clone_value(),
                    values.add(*i1).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            [i0, i1, i2] => JsObject::from_shape_and_values(
                shape,
                [
                    values.add(*i0).read().clone_value(),
                    values.add(*i1).read().clone_value(),
                    values.add(*i2).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            [i0, i1, i2, i3] => JsObject::from_shape_and_values(
                shape,
                [
                    values.add(*i0).read().clone_value(),
                    values.add(*i1).read().clone_value(),
                    values.add(*i2).read().clone_value(),
                    values.add(*i3).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            [i0, i1, i2, i3, i4] => JsObject::from_shape_and_values(
                shape,
                [
                    values.add(*i0).read().clone_value(),
                    values.add(*i1).read().clone_value(),
                    values.add(*i2).read().clone_value(),
                    values.add(*i3).read().clone_value(),
                    values.add(*i4).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            [i0, i1, i2, i3, i4, i5] => JsObject::from_shape_and_values(
                shape,
                [
                    values.add(*i0).read().clone_value(),
                    values.add(*i1).read().clone_value(),
                    values.add(*i2).read().clone_value(),
                    values.add(*i3).read().clone_value(),
                    values.add(*i4).read().clone_value(),
                    values.add(*i5).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            [i0, i1, i2, i3, i4, i5, i6] => JsObject::from_shape_and_values(
                shape,
                [
                    values.add(*i0).read().clone_value(),
                    values.add(*i1).read().clone_value(),
                    values.add(*i2).read().clone_value(),
                    values.add(*i3).read().clone_value(),
                    values.add(*i4).read().clone_value(),
                    values.add(*i5).read().clone_value(),
                    values.add(*i6).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            [i0, i1, i2, i3, i4, i5, i6, i7] => JsObject::from_shape_and_values(
                shape,
                [
                    values.add(*i0).read().clone_value(),
                    values.add(*i1).read().clone_value(),
                    values.add(*i2).read().clone_value(),
                    values.add(*i3).read().clone_value(),
                    values.add(*i4).read().clone_value(),
                    values.add(*i5).read().clone_value(),
                    values.add(*i6).read().clone_value(),
                    values.add(*i7).read().clone_value(),
                ]
                .into_iter(),
                OrdinaryObject,
            ),
            _ => JsObject::from_shape_and_values(
                shape,
                order
                    .iter()
                    .map(|&idx| values.add(idx).read().clone_value()),
                OrdinaryObject,
            ),
        }
    };
    activation_ref.push_object(obj)
}

/// Materializes a non-escaping virtual `arguments` object on a cold deopt
/// path, storing the rooted `JsValue` inside `activation.exit_virtuals`.
pub(super) extern "C" fn materialize_virtual_arguments(
    activation: *mut Activation,
    function: *const Function,
    inputs: *const Value,
    argc: usize,
    mapped: usize,
) -> *const JsValue {
    // SAFETY: called only on cold deopt exit; activation, function, and
    // spilled inputs stay live for the duration of the call.
    let function = unsafe { &*function };
    let ctx = unsafe { &mut *(*activation).context };
    let values: Vec<JsValue> = (0..argc)
        .map(|index| unsafe { inputs.add(index + 2).read().clone_value() })
        .collect();
    let obj = if mapped != 0 {
        let func_val = unsafe { inputs.add(1).read().clone_value() };
        let func_obj = func_val
            .as_object()
            .expect("virtual arguments callee must be an object");
        let env = unsafe { (*activation).active_environments.as_ref() }
            .and_then(|envs| envs.current_declarative_ref(function.realm.environment()))
            .or_else(|| {
                ctx.vm.frames.last().and_then(|frame| {
                    frame
                        .environments
                        .current_declarative_ref(function.realm.environment())
                })
            })
            .cloned()
            .unwrap_or_else(|| function.realm.environment().clone());
        crate::builtins::function::arguments::MappedArguments::new(
            &func_obj,
            &[],
            &values,
            &env,
            ctx,
        )
    } else {
        crate::builtins::function::arguments::UnmappedArguments::new(&values, ctx)
    };
    let boxed = Box::new(JsValue::from(obj));
    let ptr = ptr::from_ref(&*boxed);
    unsafe {
        (*activation).exit_virtuals.push(boxed);
    }
    ptr
}
