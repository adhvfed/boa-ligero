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

#[cfg(not(feature = "trace"))]
use crate::builtins::function::BuiltInFunctionObject;
use crate::builtins::typed_array::typed_array_get_index;
#[cfg(not(feature = "trace"))]
use crate::vm::{opcode::ReceiverApplyForward, read_data_through_chain};
use crate::{
    JsObject, JsStr, JsString, JsSymbol, JsValue, JsVariant,
    builtins::{
        Array, BuiltInConstructor, OrdinaryObject,
        function::{
            BoundFunction, OrdinaryFunction, ThisMode, arguments::MappedArguments,
            try_construct_ordinary_receiver,
        },
    },
    environments::{DeclarativeEnvironment, Environment},
    native_function::{NativeFunctionObject, NativeFunctionPointer},
    object::{
        ErasedObject, IndexedProperties, JitInlineTemplate, ObjectStorage, PROTOTYPE, SharedI32,
        SharedI32Handle,
        internal_methods::{
            VTABLE_TAG_MAPPED_ARGUMENTS, ordinary_get_prototype_of,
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
    Activation, ConstructFeedback, ConstructTarget, DEOPT_SENTINEL, Feedback, Function, Key,
    MAX_ARGUMENTS, MAX_FRAMES, MAX_ROOTS, NativeTarget, ShapeTarget, Tier, Value, WrittenGlobals,
    WrittenProperties,
};

mod emit;
#[cfg(test)]
pub(super) use emit::REPEATED_PREFIXES;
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
pub(super) struct InstanceOfSlot {
    pub(super) rhs_bits: u64,
    pub(super) rhs_shape: usize,
    pub(super) rhs_version_ptr: usize,
    pub(super) rhs_version: u64,
    pub(super) proto_offset: usize,
    pub(super) expected_proto_bits: u64,
    pub(super) lhs_hit_shape: usize,
    pub(super) lhs_miss_shape: usize,
    pub(super) lhs_miss_chain_valid_ptr: usize,
}

#[derive(Default, Trace, Finalize)]
pub(super) struct InstanceOfCache {
    #[unsafe_ignore_trace]
    pub(super) slot: Cell<InstanceOfSlot>,
    rhs_owner: GcRefCell<Option<JsObject>>,
    owner: GcRefCell<Option<Shape>>,
    proto_owner: GcRefCell<Option<JsObject>>,
    lhs_hit_owner: GcRefCell<Option<SharedShape>>,
    lhs_miss_owner: GcRefCell<Option<SharedShape>>,
    #[unsafe_ignore_trace]
    lhs_miss_chain: GcRefCell<Option<Rc<ChainCell>>>,
}

pub(super) struct ConstInstanceOfInfo {
    pub(super) rhs_obj: JsObject,
    pub(super) rhs_obj_ptr: usize,
    pub(super) rhs_bits: u64,
    pub(super) rhs_shape: usize,
    pub(super) is_shared_shape: bool,
    pub(super) rhs_shape_owner: Shape,
    pub(super) rhs_version_ptr: usize,
    pub(super) rhs_version: u64,
    pub(super) proto_index: u32,
    pub(super) expected_proto: JsObject,
    pub(super) expected_proto_ptr: usize,
    pub(super) expected_proto_bits: u64,
}

impl InstanceOfCache {
    pub(super) fn slot_ptr(&self) -> *const InstanceOfSlot {
        self.slot.as_ptr()
    }

    pub(super) fn from_const_info(
        info: &ConstInstanceOfInfo,
        hit: Option<(usize, SharedShape)>,
        miss: Option<(usize, SharedShape, Rc<ChainCell>)>,
    ) -> Self {
        let (lhs_hit_shape, lhs_hit_owner) = match hit {
            Some((id, shape)) => (id, Some(shape)),
            None => (0, None),
        };
        let (lhs_miss_shape, lhs_miss_chain_valid_ptr, lhs_miss_owner, lhs_miss_chain) = match miss
        {
            Some((id, shape, cell)) => (id, cell.valid_ptr() as usize, Some(shape), Some(cell)),
            None => (0, 0, None, None),
        };
        Self {
            slot: Cell::new(InstanceOfSlot {
                rhs_bits: info.rhs_bits,
                rhs_shape: info.rhs_shape,
                rhs_version_ptr: info.rhs_version_ptr,
                rhs_version: info.rhs_version,
                proto_offset: (info.proto_index as usize) * size_of::<JsValue>(),
                expected_proto_bits: info.expected_proto_bits,
                lhs_hit_shape,
                lhs_miss_shape,
                lhs_miss_chain_valid_ptr,
            }),
            rhs_owner: GcRefCell::new(Some(info.rhs_obj.clone())),
            owner: GcRefCell::new(Some(info.rhs_shape_owner.clone())),
            proto_owner: GcRefCell::new(Some(info.expected_proto.clone())),
            lhs_hit_owner: GcRefCell::new(lhs_hit_owner),
            lhs_miss_owner: GcRefCell::new(lhs_miss_owner),
            lhs_miss_chain: GcRefCell::new(lhs_miss_chain),
        }
    }
}

pub(super) fn inspect_const_instanceof(rhs_obj: &JsObject) -> Option<ConstInstanceOfInfo> {
    if !rhs_obj.is_callable()
        || !rhs_obj.uses_ordinary_property_reads()
        || rhs_obj.is::<BoundFunction>()
    {
        return None;
    }
    let rhs_borrow = rhs_obj.try_borrow().ok()?;
    let shape = rhs_borrow.shape();
    if shape
        .lookup(&PropertyKey::Symbol(JsSymbol::has_instance()))
        .is_some()
        || !shape.with_prototype(|holder| holder.is_some_and(has_fixed_builtin))
    {
        return None;
    }
    let proto_index = rhs_borrow
        .properties()
        .get_own_named_data_property_index(&PropertyKey::String(PROTOTYPE))?;
    let proto_val = rhs_borrow.properties().storage.get(proto_index as usize)?;
    let expected_proto = proto_val.as_object_borrowed()?.clone();
    let expected_proto_bits = proto_val.jit_bits();
    let expected_proto_ptr = (expected_proto_bits & JsValue::JIT_POINTER_MASK) as usize;
    let rhs_bits = JsValue::from(rhs_obj.clone()).jit_bits();
    let rhs_obj_ptr = (rhs_bits & JsValue::JIT_POINTER_MASK) as usize;
    let (shape_tag, rhs_shape) = shape.jit_identity();
    let (rhs_version_ptr, rhs_version) = shape
        .jit_layout_version_ptr()
        .map_or((0, 0), |ptr| (ptr as usize, shape.layout_version()));
    Some(ConstInstanceOfInfo {
        rhs_obj: rhs_obj.clone(),
        rhs_obj_ptr,
        rhs_bits,
        rhs_shape,
        is_shared_shape: shape_tag == Shape::JIT_SHARED_TAG,
        rhs_shape_owner: shape.clone(),
        rhs_version_ptr,
        rhs_version,
        proto_index,
        expected_proto,
        expected_proto_ptr,
        expected_proto_bits,
    })
}

pub(super) fn find_const_instanceof_miss_chain(
    lhs_shared: &SharedShape,
    expected: &JsObject,
) -> Option<Rc<ChainCell>> {
    if !lhs_shared.is_ordinary_named_reads() {
        return None;
    }
    match lhs_shared.prototype() {
        Some(first) => {
            let mut chain_len = 0usize;
            let mut cursor = Some(first.clone());
            while let Some(obj) = cursor {
                if obj == *expected {
                    return None;
                }
                chain_len += 1;
                if chain_len > 32
                    || !ptr::eq(
                        obj.vtable().__get_prototype_of__ as *const (),
                        ordinary_get_prototype_of as *const (),
                    )
                {
                    return None;
                }
                let borrow = obj.try_borrow().ok()?;
                cursor = borrow.shape().prototype();
            }
            ChainCell::of_chain(&first).filter(|cell| cell.len() == chain_len)
        }
        None => Some(ChainCell::empty()),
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

/// A validated outer binding's location in a closure's environment stack.
#[derive(Clone, Copy)]
struct CapturedBinding {
    scope: u32,
    index: u32,
}

/// Per-site outer binding slots followed by the environment poison flag.
/// Raw pointers do not retain the closure. Cache hits require matching
/// callee identity, binding generation, and GC epoch.
#[repr(C)]
#[derive(Trace, Finalize)]
pub(super) struct CapturedSlotsCache {
    #[unsafe_ignore_trace]
    pub(super) callee_bits: Cell<u64>,
    #[unsafe_ignore_trace]
    pub(super) generation: Cell<u64>,
    #[unsafe_ignore_trace]
    pub(super) gc_epoch: Cell<u64>,
    #[unsafe_ignore_trace]
    last_miss_callee: Cell<u64>,
    #[unsafe_ignore_trace]
    bindings: Box<[CapturedBinding]>,
    #[unsafe_ignore_trace]
    promote_immediately: bool,
    #[unsafe_ignore_trace]
    slots: Box<[Cell<*const JsValue>]>,
}

impl CapturedSlotsCache {
    fn new(bindings: Box<[CapturedBinding]>, promote_immediately: bool) -> Self {
        let slots = (0..=bindings.len())
            .map(|_| Cell::new(ptr::null()))
            .collect();
        Self {
            callee_bits: Cell::new(0),
            generation: Cell::new(0),
            gc_epoch: Cell::new(0),
            last_miss_callee: Cell::new(0),
            bindings,
            promote_immediately,
            slots,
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

    pub(super) fn fast_chain_parts(&self) -> Option<(Rc<ChainCell>, JsObject, JsObject)> {
        let chain = self.fast_chain.as_ref()?;
        Some((
            Rc::clone(&chain.chain_cell),
            chain.array_proto.clone(),
            chain.object_proto.clone(),
        ))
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

/// Prototype-chain & built-in guards for optimizing-JIT `for..of` over dense arrays.
#[derive(Finalize, Trace)]
pub(super) struct ArrayIteratorMeta {
    #[unsafe_ignore_trace]
    array_shape_addr: usize,
    #[unsafe_ignore_trace]
    array_proto_chain: Option<Rc<ChainCell>>,
    #[unsafe_ignore_trace]
    iter_proto_chain: Option<Rc<ChainCell>>,
    array_proto: Option<JsObject>,
    object_proto: Option<JsObject>,
    iter_proto: Option<JsObject>,
}

impl ArrayIteratorMeta {
    pub(super) fn new(realm: &crate::realm::Realm) -> Self {
        use crate::builtins::array::ArrayIterator;

        type VerifiedIterChains = (Rc<ChainCell>, Rc<ChainCell>, JsObject, JsObject, JsObject);

        let array_shape = realm.intrinsics().templates().array().shape();
        let array_shape_addr = array_shape.to_addr_usize();
        let verified = (|| -> Option<VerifiedIterChains> {
            let array_proto = array_shape.prototype()?;
            if !array_proto.uses_ordinary_property_reads() {
                return None;
            }
            let object_proto = array_proto.try_borrow().ok()?.shape().prototype()?;
            if !object_proto.uses_ordinary_property_reads()
                || object_proto
                    .try_borrow()
                    .ok()?
                    .shape()
                    .prototype()
                    .is_some()
            {
                return None;
            }
            // Verify `Array.prototype[Symbol.iterator]` is pristine `Array::values`.
            {
                let ap_ref = array_proto.try_borrow().ok()?;
                let slot = ap_ref
                    .properties()
                    .shape
                    .lookup(&JsSymbol::iterator().into())?;
                if slot.attributes.is_accessor_descriptor() {
                    return None;
                }
                let val = &ap_ref.properties().storage[slot.index as usize];
                let func = val.as_object_borrowed()?;
                let native = func.downcast_ref::<NativeFunctionObject>()?;
                if !native.f.is_pointer(Array::values) {
                    return None;
                }
            }
            // Verify `%ArrayIteratorPrototype%.next` is pristine `ArrayIterator::next`
            // and no `return` property exists on `%ArrayIteratorPrototype%`'s prototype chain.
            let iter_proto = realm.intrinsics().objects().iterator_prototypes().array();
            if !iter_proto.uses_ordinary_property_reads() {
                return None;
            }
            {
                let ip_ref = iter_proto.try_borrow().ok()?;
                let next_key: PropertyKey = crate::js_string!("next").into();
                let next_slot = ip_ref.properties().shape.lookup(&next_key)?;
                if next_slot.attributes.is_accessor_descriptor() {
                    return None;
                }
                let next_val = &ip_ref.properties().storage[next_slot.index as usize];
                let next_fn = next_val.as_object_borrowed()?;
                let native = next_fn.downcast_ref::<NativeFunctionObject>()?;
                if !native.f.is_pointer(ArrayIterator::next) {
                    return None;
                }
            }
            let return_key: PropertyKey = crate::js_string!("return").into();
            let mut cur = Some(iter_proto.clone());
            for _ in 0..4 {
                let Some(obj) = cur else {
                    break;
                };
                if !obj.uses_ordinary_property_reads() {
                    return None;
                }
                let b = obj.try_borrow().ok()?;
                if b.properties().shape.lookup(&return_key).is_some() {
                    return None;
                }
                cur = b.shape().prototype();
            }
            if cur.is_some() {
                return None;
            }
            let array_proto_chain = ChainCell::of_chain(&array_proto)?;
            let iter_proto_chain = ChainCell::of_chain(&iter_proto)?;
            if !array_proto_chain.is_valid() || !iter_proto_chain.is_valid() {
                return None;
            }
            Some((
                array_proto_chain,
                iter_proto_chain,
                array_proto,
                object_proto,
                iter_proto,
            ))
        })();
        match verified {
            Some((array_proto_chain, iter_proto_chain, array_proto, object_proto, iter_proto)) => {
                Self {
                    array_shape_addr,
                    array_proto_chain: Some(array_proto_chain),
                    iter_proto_chain: Some(iter_proto_chain),
                    array_proto: Some(array_proto),
                    object_proto: Some(object_proto),
                    iter_proto: Some(iter_proto),
                }
            }
            None => Self {
                array_shape_addr,
                array_proto_chain: None,
                iter_proto_chain: None,
                array_proto: None,
                object_proto: None,
                iter_proto: None,
            },
        }
    }

    pub(super) fn inline_fast_ptrs(&self) -> Option<(usize, usize, usize, usize, usize)> {
        let ap_chain = self.array_proto_chain.as_ref()?;
        let ip_chain = self.iter_proto_chain.as_ref()?;
        let ap_obj = self.array_proto.as_ref()?;
        let op_obj = self.object_proto.as_ref()?;
        let array_proto_ptr =
            (JsValue::from(ap_obj.clone()).jit_bits() & JsValue::JIT_POINTER_MASK) as usize;
        let object_proto_ptr =
            (JsValue::from(op_obj.clone()).jit_bits() & JsValue::JIT_POINTER_MASK) as usize;
        Some((
            (self.array_shape_addr - SharedShape::JIT_VALUE_OFFSET) | Shape::JIT_INLINE_STORAGE_BIT,
            ap_chain.valid_ptr() as usize,
            ip_chain.valid_ptr() as usize,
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
const MAX_LOOP_ROOT_MONO_LOOP_INLINE_BYTECODES: usize = 80;
const MAX_MONO_CTOR_INLINE_BYTECODES: usize = 96;
const MAX_POLY_INLINE_BYTECODES: usize = 64;
const MAX_SHAPE_PRESERVING_POLY_INLINE_BYTECODES: usize = 96;
const MAX_SELF_INLINE_BYTECODES: usize = 72;
const MAX_LOOP_ROOT_POLY_INLINE_BYTECODES: usize = 128;
const MAX_INLINE_DEPTH: usize = 3;
const MAX_EXPANDED_BYTECODES: usize = 384;
const LOOP_ROOT_INLINE_BUDGET: usize = 1536;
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
    LexicalThis(RegisterOperand),
    Argument(RegisterOperand, usize),
    Accumulator(RegisterOperand),
    FromAccumulator(RegisterOperand),
    Push(RegisterOperand),
    Pop(Option<RegisterOperand>),
    Load(RegisterOperand, RegisterOperand, usize),
    Length(RegisterOperand, RegisterOperand, usize),
    Store(RegisterOperand, RegisterOperand, usize),
    GetPrivate(RegisterOperand, RegisterOperand, usize),
    SetPrivate(RegisterOperand, RegisterOperand, usize),
    InPrivate(RegisterOperand, usize, RegisterOperand),
    ForOfInit(RegisterOperand),
    ForOfNext,
    ForOfDone(RegisterOperand),
    ForOfValue(RegisterOperand),
    ForOfReturn(RegisterOperand, RegisterOperand),
    EmptyObject(RegisterOperand),
    DefineOwnProperty(RegisterOperand, RegisterOperand, usize),
    NewArray(RegisterOperand),
    NewI32Array(RegisterOperand, usize, (RegisterOperand, i32)),
    ConcatRange(RegisterOperand, RegisterOperand, RegisterOperand),
    Concat3(
        RegisterOperand,
        RegisterOperand,
        RegisterOperand,
        ConcatThird,
    ),
    PushArray(RegisterOperand, RegisterOperand),
    LoadIndexed(RegisterOperand, RegisterOperand, RegisterOperand, usize),
    StoreIndexed(RegisterOperand, RegisterOperand, RegisterOperand, usize),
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
    CoerceToString(RegisterOperand, RegisterOperand),
    TypeOf(RegisterOperand),
    InstanceOf(RegisterOperand, RegisterOperand, RegisterOperand),
    Remainder(RegisterOperand, RegisterOperand, RegisterOperand),
    Power(RegisterOperand, RegisterOperand, RegisterOperand),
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

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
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
            I::This { dst } => {
                if code.this_mode == ThisMode::Lexical {
                    Self::LexicalThis(dst)
                } else {
                    Self::This(dst)
                }
            }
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
            I::GetPrivateField {
                dst,
                object,
                name_index,
            } => Self::GetPrivate(dst, object, name_index.into()),
            I::SetPrivateField {
                value,
                object,
                name_index,
            } => Self::SetPrivate(object, value, name_index.into()),
            I::InPrivate { dst, index, rhs } => Self::InPrivate(dst, index.into(), rhs),
            I::GetIterator { src } => Self::ForOfInit(src),
            I::IteratorNext => Self::ForOfNext,
            I::IteratorDone { dst } => Self::ForOfDone(dst),
            I::IteratorValue { dst } => Self::ForOfValue(dst),
            I::IteratorReturn { value, called } => Self::ForOfReturn(value, called),
            I::StoreEmptyObject { dst } => Self::EmptyObject(dst),
            I::DefineOwnPropertyByName {
                object,
                value,
                ic_index,
            } => Self::DefineOwnProperty(object, value, ic_index.into()),
            I::StoreNewArray { dst } => Self::NewArray(dst),
            I::PushValueToArray { value, array } => Self::PushArray(value, array),
            I::GetPropertyByValue {
                dst,
                object,
                key,
                ic_index,
                ..
            }
            | I::GetPropertyByValuePush {
                dst,
                object,
                key,
                ic_index,
                ..
            } => Self::LoadIndexed(dst, object, key, usize::from(ic_index)),
            I::SetPropertyByValue {
                object,
                receiver,
                key,
                value,
                ic_index,
                ..
            } if u32::from(object) == u32::from(receiver) => {
                Self::StoreIndexed(object, key, value, usize::from(ic_index))
            }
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
            I::CoerceToString { dst, src } => Self::CoerceToString(dst, src),
            // The template compiler has already converted every register in this range.
            I::ConcatStrings { dst, first, last } => {
                match u32::from(last).checked_sub(u32::from(first))? {
                    0 => return None,
                    1 => Self::Primitive(Primitive::Binary(dst, first, last, Binary::Add)),
                    2 => Self::Concat3(
                        dst,
                        first,
                        (u32::from(first) + 1).into(),
                        ConcatThird::Register(last),
                    ),
                    _ => Self::ConcatRange(dst, first, last),
                }
            }
            I::TypeOf { value } => Self::TypeOf(value),
            I::InstanceOf { dst, lhs, rhs } => Self::InstanceOf(dst, lhs, rhs),
            I::Mod { dst, lhs, rhs } => Self::Remainder(dst, lhs, rhs),
            I::Pow { dst, lhs, rhs } => Self::Power(dst, lhs, rhs),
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
            _ if super::super::optimizable_iteration(code, instruction) => Self::LoopIteration,
            I::Call { argument_count } | I::CallTail { argument_count }
                if usize::from(argument_count) <= MAX_ARGUMENTS =>
            {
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
            | Self::LexicalThis(dst)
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
            | Self::ForOfDone(dst)
            | Self::ForOfValue(dst)
            | Self::Primitive(Primitive::Constant(dst, _)) => (0, bit(dst)),
            Self::NewI32Array(dst, _, (tmp, _)) => (0, bit(dst) | bit(tmp)),
            Self::ConcatRange(dst, first, last) => {
                // Subtraction covers first..last, even when last is register 63.
                ((bit(last) - bit(first)) | bit(last), bit(dst))
            }
            Self::Concat3(dst, a, b, third) => match third {
                ConcatThird::Register(c) => (bit(a) | bit(b) | bit(c), bit(dst)),
                ConcatThird::Literal(c, _) => (bit(a) | bit(b), bit(dst) | bit(c)),
            },
            Self::Accumulator(src)
            | Self::Push(src)
            | Self::ForOfInit(src)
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
            | Self::GetPrivate(dst, src, _)
            | Self::InPrivate(dst, _, src)
            | Self::CoerceToString(dst, src)
            | Self::Int32(dst, src)
            | Self::Primitive(Primitive::Move(dst, src) | Primitive::Update(dst, src, _)) => {
                (bit(src), bit(dst))
            }
            Self::LoadIndexed(dst, lhs, rhs, _)
            | Self::InstanceOf(dst, lhs, rhs)
            | Self::Equal(dst, lhs, rhs, ..)
            | Self::Remainder(dst, lhs, rhs)
            | Self::Power(dst, lhs, rhs)
            | Self::Primitive(Primitive::Binary(dst, lhs, rhs, _)) => {
                (bit(lhs) | bit(rhs), bit(dst))
            }
            Self::Store(object, src, _)
            | Self::SetPrivate(object, src, _)
            | Self::DefineOwnProperty(object, src, _)
            | Self::PushArray(src, object)
            | Self::CaseBranch(object, src)
            | Self::Primitive(Primitive::IntegerBranch(object, src, _)) => {
                (bit(object) | bit(src), 0)
            }
            Self::StoreIndexed(object, key, src, _) => (bit(object) | bit(key) | bit(src), 0),
            Self::ForOfReturn(val, called) => (0, bit(val) | bit(called)),
            Self::ForOfNext
            | Self::Pop(None)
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
    iter_depth: u8,
    bindings: ArrayVec<BindingRef, MAX_BINDINGS>,
    step: Step,
    is_tail_call: bool,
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

/// Abstract tracking of local non-escaping closure references across registers,
/// operand stack slots, and the accumulator.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum VClosureAbs {
    /// Unreached / uninitialized abstract state.
    Bot,
    /// Definite non-closure value.
    Other,
    /// Definite virtual closure `id` (from `GetFunction`).
    Definite(u32),
    /// Virtual closure `id` read from an own binding (may be `undefined` if
    /// read before the `StoreCaptured`/`PutLexical`/`DefInitVar` ran).
    Maybe(u32),
    /// Conflicting / escaped value.
    Top,
}

impl VClosureAbs {
    fn join(self, other: Self) -> (Self, Option<u32>, Option<u32>) {
        if self == other {
            return (self, None, None);
        }
        match (self, other) {
            (Self::Bot, x) | (x, Self::Bot) => (x, None, None),
            (Self::Definite(a), Self::Maybe(b)) | (Self::Maybe(a), Self::Definite(b)) if a == b => {
                (Self::Maybe(a), None, None)
            }
            (a, b) => (Self::Top, a.closure_id(), b.closure_id()),
        }
    }

    pub(super) const fn closure_id(self) -> Option<u32> {
        match self {
            Self::Definite(id) | Self::Maybe(id) => Some(id),
            Self::Bot | Self::Other | Self::Top => None,
        }
    }
}

/// A statically non-escaping `Step::GetFunction` site inside a `Plan` that is
/// invoked at a single `Step::Call` entry site in the defining frame.
#[derive(Clone, Copy)]
pub(super) struct LocalClosureCandidate {
    /// PC of the `Step::GetFunction(dst, fn_index)` instruction.
    pub(super) get_pc: u32,
    /// Constant function index in `CodeBlock::constants`.
    pub(super) fn_index: usize,
    /// If stored into a dedicated own function-scope binding, its binding index
    /// within `own_scope_stack_idx`.
    pub(super) own_binding_index: Option<u32>,
    /// Single `Step::Call(argc)` entry PC in this defining frame.
    pub(super) entry_call_pc: u32,
    /// Argument count at `entry_call_pc`.
    pub(super) entry_argc: usize,
    /// Whether `entry_call_pc` is a proper tail call.
    pub(super) entry_is_tail: bool,
}

#[derive(Clone)]
pub(super) struct VClosureAbsState {
    pub(super) regs: [VClosureAbs; MAX_REGISTERS],
    pub(super) ops: [VClosureAbs; MAX_OPERANDS],
    pub(super) acc: VClosureAbs,
}

impl VClosureAbsState {
    pub(super) fn bot() -> Self {
        Self {
            regs: [VClosureAbs::Bot; MAX_REGISTERS],
            ops: [VClosureAbs::Bot; MAX_OPERANDS],
            acc: VClosureAbs::Bot,
        }
    }

    pub(super) fn other() -> Self {
        Self {
            regs: [VClosureAbs::Other; MAX_REGISTERS],
            ops: [VClosureAbs::Other; MAX_OPERANDS],
            acc: VClosureAbs::Other,
        }
    }
}

/// Only `CallTail` can discard the caller. A regular call followed by a return
/// still needs a distinct frame on deopt so the VM can enforce its limits.
fn is_proper_tail_return(ops: &[Operation], call_idx: usize) -> bool {
    ops[call_idx].is_tail_call && is_tail_return_after_call(ops, call_idx)
}

/// Returns `true` if `ops[call_idx]` (a `Step::Call`) flows directly into
/// `Step::Return` without intervening side effects, mutations, or value changes.
fn is_tail_return_after_call(ops: &[Operation], call_idx: usize) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Loc {
        StackTop,
        Reg(usize),
        Acc,
    }
    let mut loc = Loc::StackTop;
    let mut pc = ops[call_idx].next;
    for _ in 0..16 {
        let Ok(idx) = ops.binary_search_by_key(&pc, |o| o.pc) else {
            return false;
        };
        let op = &ops[idx];
        match op.step {
            Step::Jump => {
                let Some(target) = op.target else {
                    return false;
                };
                pc = target;
            }
            Step::Pop(Some(dst)) if loc == Loc::StackTop => {
                loc = Loc::Reg(usize::from(dst));
                pc = op.next;
            }
            Step::Primitive(Primitive::Move(dst, src)) if loc == Loc::Reg(usize::from(src)) => {
                loc = Loc::Reg(usize::from(dst));
                pc = op.next;
            }
            Step::Accumulator(src) if loc == Loc::Reg(usize::from(src)) => {
                loc = Loc::Acc;
                pc = op.next;
            }
            Step::FromAccumulator(dst) if loc == Loc::Acc => {
                loc = Loc::Reg(usize::from(dst));
                pc = op.next;
            }
            Step::CheckReturn if loc == Loc::Acc => {
                pc = op.next;
            }
            Step::Return => return loc == Loc::Acc,
            _ => return false,
        }
    }
    false
}

#[allow(clippy::struct_excessive_bools)]
pub(super) struct Plan {
    operations: Vec<Operation>,
    loops: Box<[super::loops::Site]>,
    pub(super) stack: usize,
    pub(super) max_iter_depth: u8,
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
    i32_arrays: Vec<SharedI32Handle>,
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
    /// Statically non-escaping local closures eligible for virtualization.
    pub(super) local_closures: Vec<LocalClosureCandidate>,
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
        self.outer_capture(code, binding).is_some()
    }

    fn outer_capture(&self, code: &CodeBlock, binding: usize) -> Option<CapturedBinding> {
        let locator = code.bindings.get(binding)?;
        let BindingLocatorScope::Stack(scope) = locator.scope() else {
            return None;
        };
        let outer = match self.own_scope_stack_idx {
            Some(own_idx) => scope < own_idx,
            None => !code.has_function_scope(),
        };
        outer.then(|| CapturedBinding {
            scope,
            index: locator.binding_index(),
        })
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
        !self.needs_vm_frame && self.max_iter_depth == 0 && self.bytecodes <= MAX_INLINE_BYTECODES
    }

    fn call_inline_depth(&self, loop_root: bool, is_fn_call: bool) -> usize {
        if is_fn_call {
            MAX_INLINE_DEPTH
        } else if loop_root || self.is_tiny_leaf() {
            MAX_INLINE_DEPTH + 2
        } else {
            MAX_INLINE_DEPTH
        }
    }

    // Specialize Function.prototype.call for non-materializing, loop-free leaf
    // callees (including leaf super-constructors like `Constraint.call(this, ...)`
    // and leaf super-methods like `markInputs.call(this, mark)`). Avoiding
    // call-containing constructors prevents recursive solver chains from blowing
    // inline depth and I-cache budgets.
    fn fn_call_inlineable(&self) -> bool {
        !self.needs_vm_frame
            && !self.has_nested_calls
            && !self.has_loop_count
            && !self.materializes
            && self.loops.is_empty()
            && self.bytecodes <= MAX_MONO_INLINE_BYTECODES
    }

    pub(super) fn has_tail_call(&self) -> bool {
        self.operations.iter().any(|op| op.is_tail_call)
    }

    pub(super) fn is_tiny_leaf(&self) -> bool {
        !self.needs_vm_frame
            && !self.has_nested_calls
            && !self.has_loop_count
            && !self.materializes
            && self.bytecodes <= MAX_INLINE_BYTECODES
    }

    /// In a small template leaf the VM already performs the conversion and
    /// join in native helpers. A fresh optimizing activation costs more than
    /// the surrounding register operations. Keep the plan for inlining into
    /// a hot caller, which shares its activation and root storage.
    pub(super) fn prefers_inline_entry(&self) -> bool {
        self.is_tiny_leaf()
            && self
                .operations
                .iter()
                .any(|op| matches!(op.step, Step::CoerceToString(..)))
    }

    pub(super) fn mono_inlineable(&self) -> bool {
        if self.needs_vm_frame || self.max_iter_depth != 0 {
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

    pub(super) fn loop_root_mono_inlineable(&self) -> bool {
        if self.needs_vm_frame || self.max_iter_depth != 0 {
            return false;
        }
        if self.has_loop_count {
            self.bytecodes <= MAX_LOOP_ROOT_MONO_LOOP_INLINE_BYTECODES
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

    pub(super) fn shape_preserving_poly_inlineable(&self) -> bool {
        !self.needs_vm_frame
            && !self.materializes
            && self.loops.is_empty()
            && self.bytecodes <= MAX_SHAPE_PRESERVING_POLY_INLINE_BYTECODES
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
                Step::Global(..)
                    | Step::StoreGlobal(_, _, _)
                    | Step::CaptureGlobalLocator(_, _, _)
                    | Step::CaptureCapturedLocator(None, _)
            )
        })
    }

    pub(super) fn new(code: &CodeBlock) -> Option<Self> {
        const MAX_FOR_OF_DEPTH: u8 = 2;

        if !code.is_ordinary()
            || code.is_class_constructor()
            || code.has_sloppy_direct_eval()
            || code.has_binding_identifier()
            || code.register_count as usize > MAX_REGISTERS
        {
            return None;
        }

        let baseline = super::super::Plan::new(code).ok()?;
        let mut forbidden_handler_pcs = FxHashSet::default();
        if !code.handlers.is_empty() {
            // Only admit exception handlers generated by `compile_for_of_iteration`:
            // body handlers start at `IteratorValue` with handler target `MaybeException`,
            // and their nested close handlers start at `IteratorReturn`.
            let op_at = |pc: u32| {
                baseline
                    .operations
                    .binary_search_by_key(&pc, |op| op.pc)
                    .ok()
                    .map(|idx| &baseline.operations[idx].instruction)
            };
            for h in &code.handlers {
                let is_body = matches!(
                    op_at(h.start.as_u32()),
                    Some(Instruction::IteratorValue { .. })
                ) && matches!(
                    op_at(h.end.as_u32()),
                    Some(Instruction::MaybeException { .. })
                );
                let is_close = matches!(
                    op_at(h.start.as_u32()),
                    Some(Instruction::IteratorReturn { .. })
                );
                if !is_body && !is_close {
                    return None;
                }
                if is_body {
                    forbidden_handler_pcs.insert(h.end.as_u32());
                }
            }
        }
        #[cfg(not(feature = "trace"))]
        if baseline.has_fused_regexp_loop(code) {
            return None;
        }
        if baseline.operations.len() > MAX_BYTECODES {
            return None;
        }
        // Include cold branches: a later bailout can resume at any of them.
        if code.this_mode == ThisMode::Lexical
            && baseline
                .operations
                .iter()
                .any(|op| super::needs_unsupported_lexical_receiver(code, &op.instruction))
        {
            return None;
        }
        let mut pending = vec![(0, 0, 0u8, ArrayVec::<BindingRef, MAX_BINDINGS>::new())];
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
            max_iter_depth: 0,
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
            local_closures: Vec::new(),
            can_return: Vec::new(),
            reads_this: false,
            writes_this: false,
            reads_args: 0,
            writes_args: 0,
        };
        while let Some((pc, depth, iter_depth, bindings)) = pending.pop() {
            if forbidden_handler_pcs.contains(&pc) {
                return None;
            }
            let index = baseline
                .operations
                .binary_search_by_key(&pc, |op| op.pc)
                .ok()?;
            if let Some(operation) = &operations[index] {
                if operation.depth != depth
                    || operation.iter_depth != iter_depth
                    || operation.bindings != bindings
                {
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
            let after_iter_depth = match step {
                Step::ForOfInit(_) => {
                    if iter_depth >= MAX_FOR_OF_DEPTH {
                        return None;
                    }
                    iter_depth + 1
                }
                Step::ForOfNext | Step::ForOfDone(_) | Step::ForOfValue(_) => {
                    if iter_depth == 0 {
                        return None;
                    }
                    iter_depth
                }
                Step::ForOfReturn(..) => {
                    if iter_depth == 0 {
                        return None;
                    }
                    iter_depth - 1
                }
                Step::Return if iter_depth != 0 => return None,
                _ => iter_depth,
            };
            plan.max_iter_depth = plan.max_iter_depth.max(after_iter_depth);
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
                    .map(|successor| (successor, after, after_iter_depth, after_bindings.clone())),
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
            let is_tail_call = matches!(op.instruction, Instruction::CallTail { .. });
            let (reads, writes) = step.register_effects(&op.instruction);
            operations[index] = Some(Operation {
                pc: op.pc,
                next: op.next,
                target,
                depth,
                iter_depth,
                bindings,
                step,
                is_tail_call,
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
        if !plan.needs_vm_frame && code.this_mode != ThisMode::Lexical {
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
        if !plan.has_virtual_arguments {
            plan.find_local_closures(code);
        }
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
                // Enable lazy FunctionEnvironment materialization when at least
                // one `Step::Return` is reachable without a non-virtual
                // `GetFunction` (non-escaping `local_closures` may be elided at
                // compile time and do not require eager materialization).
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
                        Step::GetFunction(..) => {
                            if !plan.local_closures.iter().any(|c| c.get_pc == op.pc) {
                                continue;
                            }
                        }
                        Step::Interpret => continue,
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
                Step::LoadIndexed(_, _, key, _) => {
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

    /// Identifies non-escaping local closures (`Step::GetFunction`) that flow
    /// only through pure copies and at most one dedicated own function-scope
    /// binding to a single `Step::Call` entry site in this function.
    fn find_local_closures(&mut self, code: &CodeBlock) {
        const MAX_LOCAL_CLOSURES: usize = 8;
        let mut get_sites: Vec<(usize, u32, usize)> = Vec::new();
        for (op_index, op) in self.operations.iter().enumerate() {
            if let Step::GetFunction(_, fn_index) = op.step {
                let child = code.constant_function(fn_index);
                let child = child.lazy_compiled.get().cloned().unwrap_or(child);
                if child.is_ordinary()
                    && !child.is_class_constructor()
                    && child.handlers.is_empty()
                    && !child.has_sloppy_direct_eval()
                    && !child.has_binding_identifier()
                {
                    get_sites.push((op_index, op.pc, fn_index));
                }
            }
        }
        if get_sites.is_empty() || get_sites.len() > MAX_LOCAL_CLOSURES {
            return;
        }
        let n = get_sites.len();
        let mut get_op_to_cid: FxHashMap<usize, u32> = FxHashMap::default();
        for (cid, &(op_index, _, _)) in get_sites.iter().enumerate() {
            get_op_to_cid.insert(op_index, cid as u32);
        }

        let len = self.operations.len();
        let own_count = self.own_scope_bindings as usize;
        if own_count > 32 {
            return;
        }
        let mut states = vec![VClosureAbsState::bot(); len];
        let mut in_work = vec![false; len];
        let mut work = Vec::new();
        if len > 0 {
            states[0] = VClosureAbsState::other();
            in_work[0] = true;
            work.push(0usize);
        }

        let mut escaped = vec![false; n];
        let mut binding_owner: [Option<u32>; 32] = [None; 32];
        let mut binding_non_closure = [false; 32];
        let mut cand_binding: Vec<Option<u32>> = vec![None; n];
        let mut binding_readers: [Vec<usize>; 32] = std::array::from_fn(|_| Vec::new());
        for (op_index, op) in self.operations.iter().enumerate() {
            match op.step {
                Step::Captured(_, b) | Step::CaptureCapturedLocator(Some(_), b) => {
                    if let Some(bidx) = self.own_binding_index(code, b) {
                        binding_readers[bidx as usize].push(op_index);
                    }
                }
                _ => {}
            }
        }

        let index_of = |pc: u32| self.operations.binary_search_by_key(&pc, |op| op.pc).ok();

        while let Some(op_index) = work.pop() {
            in_work[op_index] = false;
            let op = &self.operations[op_index];
            let mut next = states[op_index].clone();
            let mark_escape = |abs: VClosureAbs, escaped: &mut [bool]| {
                if let Some(cid) = abs.closure_id() {
                    escaped[cid as usize] = true;
                }
            };
            match op.step {
                Step::GetFunction(dst, _) => {
                    next.regs[usize::from(dst)] = get_op_to_cid
                        .get(&op_index)
                        .map_or(VClosureAbs::Other, |&cid| VClosureAbs::Definite(cid));
                }
                Step::Primitive(Primitive::Move(dst, src)) => {
                    next.regs[usize::from(dst)] = next.regs[usize::from(src)];
                }
                Step::Accumulator(src) => {
                    next.acc = next.regs[usize::from(src)];
                }
                Step::FromAccumulator(dst) => {
                    next.regs[usize::from(dst)] = next.acc;
                }
                Step::Push(src) => {
                    next.ops[op.depth] = next.regs[usize::from(src)];
                }
                Step::Pop(Some(dst)) => {
                    next.regs[usize::from(dst)] = next.ops[op.depth - 1];
                    next.ops[op.depth - 1] = VClosureAbs::Other;
                }
                Step::Pop(None) => {
                    next.ops[op.depth - 1] = VClosureAbs::Other;
                }
                Step::DefVar(_) | Step::Interpret => {}
                Step::StoreCaptured(src, b) | Step::PutLexical(src, b) => {
                    let val = next.regs[usize::from(src)];
                    if let Some(bidx) = self.own_binding_index(code, b) {
                        let bidx_usize = bidx as usize;
                        if let Some(cid) = val.closure_id() {
                            if binding_non_closure[bidx_usize] {
                                escaped[cid as usize] = true;
                            } else if let Some(prev) = binding_owner[bidx_usize] {
                                if prev != cid {
                                    escaped[prev as usize] = true;
                                    escaped[cid as usize] = true;
                                }
                            } else if let Some(prev_b) = cand_binding[cid as usize]
                                && prev_b != bidx
                            {
                                escaped[cid as usize] = true;
                            } else {
                                binding_owner[bidx_usize] = Some(cid);
                                cand_binding[cid as usize] = Some(bidx);
                                for &reader_idx in &binding_readers[bidx_usize] {
                                    if states[reader_idx].regs[0] != VClosureAbs::Bot
                                        && !in_work[reader_idx]
                                    {
                                        in_work[reader_idx] = true;
                                        work.push(reader_idx);
                                    }
                                }
                            }
                        } else if val != VClosureAbs::Bot {
                            binding_non_closure[bidx_usize] = true;
                            if let Some(prev) = binding_owner[bidx_usize] {
                                escaped[prev as usize] = true;
                            }
                        }
                    } else {
                        mark_escape(val, &mut escaped);
                    }
                }
                Step::DefInitVar(src, b) => {
                    let val = next.regs[usize::from(src)];
                    if let Some(bidx) = self.own_binding_index(code, b) {
                        let bidx_usize = bidx as usize;
                        if let Some(cid) = val.closure_id() {
                            if binding_non_closure[bidx_usize] {
                                escaped[cid as usize] = true;
                            } else if let Some(prev) = binding_owner[bidx_usize] {
                                if prev != cid {
                                    escaped[prev as usize] = true;
                                    escaped[cid as usize] = true;
                                }
                            } else if let Some(prev_b) = cand_binding[cid as usize]
                                && prev_b != bidx
                            {
                                escaped[cid as usize] = true;
                            } else {
                                binding_owner[bidx_usize] = Some(cid);
                                cand_binding[cid as usize] = Some(bidx);
                                for &reader_idx in &binding_readers[bidx_usize] {
                                    if states[reader_idx].regs[0] != VClosureAbs::Bot
                                        && !in_work[reader_idx]
                                    {
                                        in_work[reader_idx] = true;
                                        work.push(reader_idx);
                                    }
                                }
                            }
                        }
                    } else {
                        mark_escape(val, &mut escaped);
                    }
                }
                Step::StoreCapturedGlobal(src, BindingRef::Captured { binding_index }) => {
                    let b = binding_index as usize;
                    let val = next.regs[usize::from(src)];
                    if let Some(bidx) = self.own_binding_index(code, b) {
                        let bidx_usize = bidx as usize;
                        if let Some(cid) = val.closure_id() {
                            if binding_non_closure[bidx_usize] {
                                escaped[cid as usize] = true;
                            } else if let Some(prev) = binding_owner[bidx_usize] {
                                if prev != cid {
                                    escaped[prev as usize] = true;
                                    escaped[cid as usize] = true;
                                }
                            } else if let Some(prev_b) = cand_binding[cid as usize]
                                && prev_b != bidx
                            {
                                escaped[cid as usize] = true;
                            } else {
                                binding_owner[bidx_usize] = Some(cid);
                                cand_binding[cid as usize] = Some(bidx);
                                for &reader_idx in &binding_readers[bidx_usize] {
                                    if states[reader_idx].regs[0] != VClosureAbs::Bot
                                        && !in_work[reader_idx]
                                    {
                                        in_work[reader_idx] = true;
                                        work.push(reader_idx);
                                    }
                                }
                            }
                        } else if val != VClosureAbs::Bot {
                            binding_non_closure[bidx_usize] = true;
                            if let Some(prev) = binding_owner[bidx_usize] {
                                escaped[prev as usize] = true;
                            }
                        }
                    } else {
                        mark_escape(val, &mut escaped);
                    }
                }
                Step::Captured(dst, b) | Step::CaptureCapturedLocator(Some(dst), b) => {
                    let val = if let Some(bidx) = self.own_binding_index(code, b)
                        && !binding_non_closure[bidx as usize]
                        && let Some(cid) = binding_owner[bidx as usize]
                    {
                        VClosureAbs::Maybe(cid)
                    } else {
                        VClosureAbs::Other
                    };
                    next.regs[usize::from(dst)] = val;
                }
                Step::Call(argc) => {
                    let first = op.depth - argc - 2;
                    mark_escape(next.ops[first], &mut escaped);
                    for &val in &next.ops[(first + 2)..op.depth] {
                        mark_escape(val, &mut escaped);
                    }
                    next.ops[first..op.depth].fill(VClosureAbs::Other);
                    next.acc = VClosureAbs::Other;
                }
                Step::Construct(argc) => {
                    let first = op.depth - argc - 2;
                    for slot in &mut next.ops[first..op.depth] {
                        mark_escape(*slot, &mut escaped);
                        *slot = VClosureAbs::Other;
                    }
                    next.acc = VClosureAbs::Other;
                }
                Step::Return | Step::CheckReturn => {
                    mark_escape(next.acc, &mut escaped);
                }
                _ => {
                    let mut reads = op.reads;
                    while reads != 0 {
                        let reg = reads.trailing_zeros() as usize;
                        reads &= reads - 1;
                        if reg < MAX_REGISTERS {
                            mark_escape(next.regs[reg], &mut escaped);
                        }
                    }
                    let mut writes = op.writes;
                    while writes != 0 {
                        let reg = writes.trailing_zeros() as usize;
                        writes &= writes - 1;
                        if reg < MAX_REGISTERS {
                            next.regs[reg] = VClosureAbs::Other;
                        }
                    }
                }
            }

            let fallthrough = op.step.falls_through().then_some(op.next);
            for succ_pc in op.target.into_iter().chain(fallthrough) {
                let Some(succ_idx) = index_of(succ_pc) else {
                    continue;
                };
                let succ_op = &self.operations[succ_idx];
                let mut changed = false;
                for reg in 0..MAX_REGISTERS {
                    let incoming = if succ_op.live & (1_u64 << reg) != 0 {
                        next.regs[reg]
                    } else {
                        VClosureAbs::Other
                    };
                    let (joined, e1, e2) = states[succ_idx].regs[reg].join(incoming);
                    if let Some(c) = e1 {
                        escaped[c as usize] = true;
                    }
                    if let Some(c) = e2 {
                        escaped[c as usize] = true;
                    }
                    if joined != states[succ_idx].regs[reg] {
                        states[succ_idx].regs[reg] = joined;
                        changed = true;
                    }
                }
                for slot in 0..succ_op.depth {
                    let (joined, e1, e2) = states[succ_idx].ops[slot].join(next.ops[slot]);
                    if let Some(c) = e1 {
                        escaped[c as usize] = true;
                    }
                    if let Some(c) = e2 {
                        escaped[c as usize] = true;
                    }
                    if joined != states[succ_idx].ops[slot] {
                        states[succ_idx].ops[slot] = joined;
                        changed = true;
                    }
                }
                let (joined_acc, e1, e2) = states[succ_idx].acc.join(next.acc);
                if let Some(c) = e1 {
                    escaped[c as usize] = true;
                }
                if let Some(c) = e2 {
                    escaped[c as usize] = true;
                }
                if joined_acc != states[succ_idx].acc {
                    states[succ_idx].acc = joined_acc;
                    changed = true;
                }
                if changed && !in_work[succ_idx] {
                    in_work[succ_idx] = true;
                    work.push(succ_idx);
                }
            }
        }

        // Collect all `Step::Call(argc)` sites invoking each non-escaping candidate.
        let mut call_sites: Vec<Vec<(usize, u32, usize)>> = vec![Vec::new(); n];
        for (op_index, op) in self.operations.iter().enumerate() {
            if let Step::Call(argc) = op.step {
                let first = op.depth - argc - 2;
                let callee_abs = states[op_index].ops[first + 1];
                if let Some(cid) = callee_abs.closure_id() {
                    call_sites[cid as usize].push((op_index, op.pc, argc));
                } else if callee_abs == VClosureAbs::Top {
                    // Any candidate merged into Top was already marked escaped above.
                }
            }
        }

        for (cid, &(_, get_pc, fn_index)) in get_sites.iter().enumerate() {
            if escaped[cid] || call_sites[cid].len() != 1 {
                continue;
            }
            let (call_idx, entry_call_pc, entry_argc) = call_sites[cid][0];
            let entry_is_tail = is_tail_return_after_call(&self.operations, call_idx);
            self.local_closures.push(LocalClosureCandidate {
                get_pc,
                fn_index,
                own_binding_index: cand_binding[cid],
                entry_call_pc,
                entry_argc,
                entry_is_tail,
            });
        }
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
                    self.i32_arrays.push(SharedI32::intern_or_rc(&values));
                    let start = &self.operations[i];
                    let end = &self.operations[j - 1];
                    let writes = (1_u64 << u32::from(arr)) | (1_u64 << u32::from(tmp));
                    fused.push(Operation {
                        pc: start.pc,
                        next: end.next,
                        target: None,
                        depth: start.depth,
                        iter_depth: start.iter_depth,
                        bindings: start.bindings.clone(),
                        step: Step::NewI32Array(arr, array_index, (tmp, last_val)),
                        is_tail_call: false,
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
                            iter_depth: op.iter_depth,
                            bindings: op.bindings.clone(),
                            step: Step::Concat3(dst, a, b, ConcatThird::Literal(c, lit_idx)),
                            is_tail_call: false,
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
                            iter_depth: op.iter_depth,
                            bindings: op.bindings.clone(),
                            step: Step::Concat3(dst, a, b, ConcatThird::Register(rhs2)),
                            is_tail_call: false,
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
                Step::Literal(dst, _) | Step::TypeOf(dst) | Step::CoerceToString(dst, _) => {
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
                | Step::SetPrivate(..)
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
                | Step::Power(..)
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

    pub(super) fn exit_layout(&self, pc: u32) -> (u64, &[BindingRef]) {
        let index = self
            .operations
            .binary_search_by_key(&pc, |op| op.pc)
            .expect("reachable snapshot PC");
        let op = &self.operations[index];
        (op.live, &op.bindings)
    }

    pub(super) fn live_registers(&self, pc: u32) -> u64 {
        self.exit_layout(pc).0
    }

    /// Returns `true` if `accumulator` can be read (`Return`, `FromAccumulator`,
    /// or `Interpret`) along any path starting at `start_idx` before being
    /// overwritten by `Step::Accumulator`.
    pub(super) fn is_accumulator_live(&self, start_idx: usize) -> bool {
        let len = self.operations.len();
        let mut visited = vec![false; len];
        let mut stack = vec![start_idx];
        visited[start_idx] = true;
        while let Some(idx) = stack.pop() {
            let op = &self.operations[idx];
            match op.step {
                Step::Return | Step::FromAccumulator(_) | Step::Interpret => return true,
                Step::Accumulator(_) => continue,
                _ => {}
            }
            if let Some(target_pc) = op.target
                && let Ok(t_idx) = self.operations.binary_search_by_key(&target_pc, |o| o.pc)
                && !visited[t_idx]
            {
                visited[t_idx] = true;
                stack.push(t_idx);
            }
            if op.step.falls_through()
                && let Ok(n_idx) = self.operations.binary_search_by_key(&op.next, |o| o.pc)
                && !visited[n_idx]
            {
                visited[n_idx] = true;
                stack.push(n_idx);
            }
        }
        false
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
            | Step::LoadIndexed(dst, _, _, _)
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
                    Step::StoreIndexed(..) => {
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
                    | Step::GetPrivate(_, _, _)
                    | Step::InPrivate(_, _, _)
                    | Step::ForOfInit(_)
                    | Step::ForOfNext
                    | Step::ForOfDone(_)
                    | Step::ForOfValue(_)
                    | Step::ForOfReturn(..)
                    | Step::LoadIndexed(..)
                    | Step::Global(_, _, _)
                    | Step::Captured(_, _)
                    | Step::Literal(_, _)
                    | Step::This(_)
                    | Step::LexicalThis(_)
                    | Step::Argument(_, _)
                    | Step::FromAccumulator(_)
                    | Step::Pop(_)
                    | Step::PopBinding
                    | Step::CheckReturn
                    | Step::TypeOf(_)
                    | Step::InstanceOf(_, _, _)
                    | Step::Remainder(_, _, _)
                    | Step::Power(_, _, _)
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
        const MONOTONE_FALLBACK_ROUND: usize = 16;
        let len = self.operations.len();
        let mut classes = ValueClasses {
            inputs,
            operations: len,
            entries: vec![[UNSEEN; VALUE_LOCATIONS]; len],
        };
        if len == 0 {
            return classes;
        }
        let index_of = |pc: u32| self.operations.binary_search_by_key(&pc, |op| op.pc).ok();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); len];
        let mut succs: Vec<[Option<usize>; 2]> = vec![[None, None]; len];
        let mut seed_unknown = vec![false; len];
        seed_unknown[0] = true;
        for (index, op) in self.operations.iter().enumerate() {
            if opaque.contains(&op.pc) {
                seed_unknown[index] = true;
            }
            let fallthrough = op.step.falls_through().then_some(op.next);
            let mut slot = 0;
            for successor in op.target.into_iter().chain(fallthrough) {
                if let Some(successor) = index_of(successor) {
                    preds[successor].push(index);
                    succs[index][slot] = Some(successor);
                    slot += 1;
                }
            }
        }
        let mut outs = vec![[UNSEEN; VALUE_LOCATIONS]; len];
        let mut visited = vec![false; len];
        let mut dirty = seed_unknown.clone();
        let mut any_dirty = true;
        let mut round = 0usize;
        while any_dirty {
            any_dirty = false;
            round += 1;
            let force_monotone = round > MONOTONE_FALLBACK_ROUND;
            for index in 0..len {
                if !dirty[index] {
                    continue;
                }
                dirty[index] = false;
                let mut incoming = if seed_unknown[index] {
                    [0; VALUE_LOCATIONS]
                } else {
                    [UNSEEN; VALUE_LOCATIONS]
                };
                for &pred in &preds[index] {
                    if !visited[pred] {
                        continue;
                    }
                    let pred_out = &outs[pred];
                    for (location, &raw) in pred_out.iter().enumerate() {
                        // A value that this operation's merge named before belongs
                        // to an earlier entry. Re-entering starts a new one.
                        let value = if classes.merges_at(raw, index) {
                            0
                        } else {
                            raw
                        };
                        let cur = &mut incoming[location];
                        if *cur == UNSEEN || *cur == value {
                            *cur = value;
                        } else {
                            *cur = classes.merged(index, location);
                        }
                    }
                }
                if force_monotone {
                    let old = &classes.entries[index];
                    for location in 0..VALUE_LOCATIONS {
                        if old[location] != UNSEEN && old[location] != incoming[location] {
                            incoming[location] = classes.merged(index, location);
                        }
                    }
                }
                if !visited[index] || incoming != classes.entries[index] {
                    visited[index] = true;
                    classes.entries[index] = incoming;
                    let mut out = incoming;
                    classes.transfer(index, &self.operations[index], &mut out);
                    outs[index] = out;
                    for succ in succs[index].into_iter().flatten() {
                        dirty[succ] = true;
                        any_dirty = true;
                    }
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
    /// Guaranteed non-owning primitive (`Int32 | Float | Bool | Nullish`).
    NonOwning,
    /// Guaranteed `JsValue::JIT_FIRST_POINTER_TAG`.
    Object,
    /// Guaranteed `JsValue::JIT_FIRST_POINTER_TAG` whose `[obj + SHAPE_OFFSET]`
    /// equals the pinned, stable, ordinary-named-reads raw shape word.
    ObjectShape(usize),
    /// Guaranteed `null` or `JsValue::JIT_FIRST_POINTER_TAG` (`{ null } ∪ Objects`).
    ObjectOrNull,
    /// Guaranteed `null` or `ObjectShape(raw)`.
    ObjectShapeOrNull(usize),
    /// Guaranteed `JsValue::JIT_STRING_TAG`.
    String,
    /// Guaranteed static (non-refcounted) `JsValue::JIT_STRING_TAG`.
    StaticString,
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
                } else if tag == JsValue::JIT_NULLISH_TAG {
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
            (a, b) if a.is_null_const() && b.is_object_or_null() => b
                .as_object_shape_or_null()
                .map_or(Self::ObjectOrNull, Self::ObjectShapeOrNull),
            (a, b) if b.is_null_const() && a.is_object_or_null() => a
                .as_object_shape_or_null()
                .map_or(Self::ObjectOrNull, Self::ObjectShapeOrNull),
            (Self::ObjectShape(a), Self::ObjectShape(b))
                if (a & !Shape::JIT_INLINE_STORAGE_BIT) == (b & !Shape::JIT_INLINE_STORAGE_BIT) =>
            {
                Self::ObjectShape(a & b)
            }
            (
                Self::ObjectShape(a) | Self::ObjectShapeOrNull(a),
                Self::ObjectShape(b) | Self::ObjectShapeOrNull(b),
            ) if (a & !Shape::JIT_INLINE_STORAGE_BIT) == (b & !Shape::JIT_INLINE_STORAGE_BIT) => {
                Self::ObjectShapeOrNull(a & b)
            }
            (a, b) => match (a.kind(), b.kind()) {
                (Self::Int32, Self::Int32) => Self::Int32,
                (Self::Float, Self::Float) => Self::Float,
                (Self::Bool, Self::Bool) => Self::Bool,
                (Self::Nullish, Self::Nullish) => Self::Nullish,
                (Self::Object | Self::ObjectShape(_), Self::Object | Self::ObjectShape(_)) => {
                    Self::Object
                }
                (
                    Self::Object
                    | Self::ObjectShape(_)
                    | Self::ObjectOrNull
                    | Self::ObjectShapeOrNull(_),
                    Self::Object
                    | Self::ObjectShape(_)
                    | Self::ObjectOrNull
                    | Self::ObjectShapeOrNull(_),
                ) => Self::ObjectOrNull,
                (Self::TypeName, Self::TypeName) => Self::TypeName,
                (Self::StaticString | Self::TypeName, Self::StaticString | Self::TypeName) => {
                    Self::StaticString
                }
                (
                    Self::String | Self::StaticString | Self::TypeName,
                    Self::String | Self::StaticString | Self::TypeName,
                ) => Self::String,
                (
                    Self::Int32 | Self::Float | Self::Number,
                    Self::Int32 | Self::Float | Self::Number,
                ) => Self::Number,
                (
                    Self::Int32
                    | Self::Float
                    | Self::Number
                    | Self::Bool
                    | Self::Nullish
                    | Self::NonOwning,
                    Self::Int32
                    | Self::Float
                    | Self::Number
                    | Self::Bool
                    | Self::Nullish
                    | Self::NonOwning,
                ) => Self::NonOwning,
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

    pub(super) fn is_string(self) -> bool {
        matches!(
            self.kind(),
            Self::String | Self::StaticString | Self::TypeName
        )
    }

    pub(super) fn is_static_string(self) -> bool {
        matches!(self.kind(), Self::StaticString | Self::TypeName)
    }

    pub(super) fn inherited_value_known_type(value: &JsValue) -> Self {
        if value.is_null() {
            Self::Const(JsValue::JIT_NULL_BITS)
        } else if value.is_undefined() {
            Self::Const(JsValue::undefined().jit_bits())
        } else if value.is_boolean() {
            Self::Bool
        } else if value.as_integer32().is_some() {
            Self::Int32
        } else if value.is_number() {
            Self::Float
        } else if value.is_object() {
            Self::Object
        } else if let Some(s) = value.as_string_borrowed() {
            if s.is_static() {
                Self::StaticString
            } else {
                Self::String
            }
        } else {
            Self::Any
        }
    }

    pub(super) fn is_null_const(self) -> bool {
        matches!(self, Self::Const(bits) if bits == JsValue::null().jit_bits())
    }

    pub(super) fn is_object(self) -> bool {
        matches!(self.kind(), Self::Object | Self::ObjectShape(_))
    }

    pub(super) fn is_object_or_null(self) -> bool {
        matches!(
            self.kind(),
            Self::Object | Self::ObjectShape(_) | Self::ObjectOrNull | Self::ObjectShapeOrNull(_)
        ) || self.is_null_const()
    }

    pub(super) fn as_object_shape(self) -> Option<usize> {
        match self {
            Self::ObjectShape(raw) => Some(raw),
            _ => None,
        }
    }

    pub(super) fn as_object_shape_or_null(self) -> Option<usize> {
        match self {
            Self::ObjectShape(raw) | Self::ObjectShapeOrNull(raw) => Some(raw),
            _ => None,
        }
    }

    pub(super) fn is_word_eq(self) -> bool {
        matches!(
            self.kind(),
            Self::Bool
                | Self::Nullish
                | Self::Object
                | Self::ObjectShape(_)
                | Self::ObjectOrNull
                | Self::ObjectShapeOrNull(_)
        )
    }

    pub(super) fn is_non_owning(self) -> bool {
        matches!(
            self.kind(),
            Self::Int32 | Self::Float | Self::Number | Self::Bool | Self::Nullish | Self::NonOwning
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
            Self::Any | Self::Bottom | Self::NonOwning => Self::Number,
            other => other,
        }
    }

    fn refine_int32(self) -> Self {
        match self {
            Self::Any | Self::Bottom | Self::NonOwning | Self::Number => Self::Int32,
            other => other,
        }
    }

    pub(super) fn refine_object(self) -> Self {
        match self {
            Self::Any | Self::Bottom | Self::ObjectOrNull => Self::Object,
            Self::ObjectShapeOrNull(raw) => Self::ObjectShape(raw),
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

/// Context for speculative `SharedShape` field-representation inference during
/// [`Plan::value_types`].
pub(super) struct FieldRepContext<'a> {
    pub(super) allow_speculate_ic: bool,
    pub(super) ic_fallback_sites: &'a FxHashSet<(u64, u32)>,
    pub(super) deps: &'a mut Vec<emit::FieldRepDep>,
    pub(super) has_stability_deps: &'a mut bool,
}

type ArmReceiverShapes = Vec<(usize, SharedShape)>;

/// Static metadata for one virtual object class during [`Plan::value_types`].
#[derive(Clone)]
pub(super) struct VirtualTypeTarget {
    pub(super) id: u32,
    pub(super) keys: Rc<[PropertyKey]>,
    pub(super) growing: bool,
    pub(super) state_keys: Option<Rc<[Rc<[PropertyKey]>]>>,
}

/// Virtual-object type context threaded through [`Plan::value_types`].
pub(super) struct VirtualTypeContext<'a> {
    pub(super) classes: &'a ValueClasses,
    pub(super) class_to_vobj: &'a FxHashMap<u32, VirtualTypeTarget>,
    pub(super) virtual_constructs: &'a FxHashMap<u32, usize>,
    pub(super) virtual_deferred_constructs: &'a FxHashMap<u32, (u32, usize, usize)>,
    pub(super) copy_edges: &'a FxHashMap<(usize, u32), Vec<(u32, u32)>>,
    pub(super) virtual_op_states: &'a FxHashMap<(usize, u32), u32>,
    /// Per `vobj.id` field states: `(joined_type, has_float_write)`.
    pub(super) field_types: &'a mut FxHashMap<u32, Vec<(KnownType, bool)>>,
    /// `(vobj.id, slot_idx)` pairs promoted to unboxed `F64` field storage.
    pub(super) forced_f64: &'a FxHashSet<(u32, usize)>,
}

fn join_vfield(slot: &mut (KnownType, bool), ty: KnownType, force_float: bool) -> bool {
    let next_ty = slot.0.join(ty);
    let next_float = slot.1 || force_float || ty.is_float();
    if next_ty != slot.0 || next_float != slot.1 {
        *slot = (next_ty, next_float);
        true
    } else {
        false
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
enum FloatDemand {
    #[default]
    None,
    Neutral,
    Float,
    Blocked,
}

impl FloatDemand {
    const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, x) | (x, Self::None) => x,
            (Self::Blocked, _) | (_, Self::Blocked) => Self::Blocked,
            (Self::Float, _) | (_, Self::Float) => Self::Float,
            (Self::Neutral, Self::Neutral) => Self::Neutral,
        }
    }
}

/// Float-demand hints passed from a caller into an inlined callee's
/// [`Plan::value_types`].
#[derive(Clone, Copy, Default)]
pub(super) struct FloatDemandHint {
    pub(super) return_float: bool,
    pub(super) return_vfields_float: bool,
}

#[derive(Default)]
struct FloatDemandState {
    ops: Vec<bool>,
    call_float_return: FxHashSet<u32>,
    call_return_vfields_float: FxHashSet<u32>,
    vfield_demands: FxHashMap<(u32, usize), FloatDemand>,
    arg_demands: Vec<FloatDemand>,
}

impl FloatDemandState {
    fn has_any(&self) -> bool {
        self.ops.iter().any(|&b| b)
            || !self.call_float_return.is_empty()
            || !self.call_return_vfields_float.is_empty()
    }
}

/// Known static value types at entry to each operation in a [`Plan`].
pub(super) struct ValueTypes {
    entries: Vec<[KnownType; VALUE_LOCATIONS]>,
    return_type: KnownType,
    call_results: FxHashMap<u32, KnownType>,
    load_results: FxHashMap<u32, KnownType>,
    float_demanded: Vec<bool>,
    call_float_return: FxHashSet<u32>,
    call_return_vfields_float: FxHashSet<u32>,
}

impl ValueTypes {
    pub(super) fn register(&self, operation: usize, register: RegisterOperand) -> KnownType {
        self.entries[operation][u32::from(register) as usize]
    }

    pub(super) fn register_index(&self, operation: usize, index: usize) -> KnownType {
        self.entries[operation][index]
    }

    pub(super) fn operand(&self, operation: usize, slot: usize) -> KnownType {
        self.entries[operation][MAX_REGISTERS + slot]
    }

    pub(super) fn accumulator(&self, operation: usize) -> KnownType {
        self.entries[operation][ACCUMULATOR_LOCATION]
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

    pub(super) fn is_float_demanded(&self, operation: usize) -> bool {
        self.float_demanded.get(operation).copied().unwrap_or(false)
    }

    pub(super) fn call_wants_float_return(&self, pc: u32) -> bool {
        self.call_float_return.contains(&pc)
    }

    pub(super) fn call_wants_return_vfields_float(&self, pc: u32) -> bool {
        self.call_return_vfields_float.contains(&pc)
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
            let mut has_float_write = false;
            let mut all_float_or_direct_const_i32 = true;
            let mut used_by_update = false;
            let mut read_as_int32 = false;
            let bit = 1_u64 << reg_idx;
            for (op_idx, op) in plan.operations.iter().enumerate() {
                let entry_ty = self.entries[op_idx][reg_idx];
                if plan.live_registers(op.pc) & bit != 0 || op.reads & bit != 0 {
                    live_ty = live_ty.join(entry_ty);
                }
                if op.reads & bit != 0 && entry_ty.is_int32() {
                    read_as_int32 = true;
                }
                if let Step::Primitive(Primitive::Update(_, src, _)) = op.step
                    && u32::from(src) as usize == reg_idx
                {
                    used_by_update = true;
                }
                if op.writes & bit != 0 {
                    let dead_const_write =
                        matches!(op.step, Step::Primitive(Primitive::Constant(..)))
                            && op.target.is_none()
                            && (plan.live_registers(op.next) & bit) == 0;
                    if !dead_const_write {
                        let written = self.written_register_type(
                            op_idx,
                            op,
                            &self.entries[op_idx],
                            input_types,
                        );
                        written_ty = written_ty.join(written);
                        if written.is_float() {
                            has_float_write = true;
                        } else if !(matches!(
                            op.step,
                            Step::Primitive(Primitive::Constant(_, _) | Primitive::Move(_, _))
                        ) && written.as_const_i32().is_some())
                        {
                            all_float_or_direct_const_i32 = false;
                        }
                    }
                }
            }
            let combined = written_ty.join(live_ty);
            *slot_kind = match (written_ty, combined.kind()) {
                (KnownType::Bottom, _) => None,
                (_, KnownType::Int32) => Some(RegUnboxedKind::I32),
                (_, KnownType::Float) => Some(RegUnboxedKind::F64),
                (_, KnownType::Number)
                    if has_float_write
                        && all_float_or_direct_const_i32
                        && !used_by_update
                        && !read_as_int32 =>
                {
                    Some(RegUnboxedKind::F64)
                }
                (_, KnownType::Bool) => Some(RegUnboxedKind::Bool),
                _ => None,
            };
        }
        kinds
    }

    fn written_register_type(
        &self,
        op_idx: usize,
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
            Step::Load(..) | Step::Length(..) => self
                .load_results
                .get(&op.pc)
                .copied()
                .unwrap_or(KnownType::Any),
            Step::Primitive(Primitive::Constant(_, bits)) => KnownType::Const(bits),
            Step::Primitive(Primitive::Move(_, src)) => reg(src),
            Step::Primitive(Primitive::Update(..)) | Step::Int32(..) => KnownType::Int32,
            Step::Power(..) => KnownType::Float,
            Step::Primitive(Primitive::Binary(_, lhs, rhs, operation)) => match operation {
                Binary::And
                | Binary::Or
                | Binary::Xor
                | Binary::ShiftLeft
                | Binary::ShiftRight
                | Binary::UnsignedShiftRight => KnownType::Int32,
                Binary::Compare(_) => KnownType::Bool,
                Binary::Add => {
                    if self.is_float_demanded(op_idx) {
                        KnownType::Float
                    } else {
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
                }
                Binary::Sub | Binary::Mul | Binary::Div => {
                    if self.is_float_demanded(op_idx) {
                        KnownType::Float
                    } else {
                        let (l, r) = (reg(lhs), reg(rhs));
                        if l.is_float() || r.is_float() {
                            KnownType::Float
                        } else {
                            KnownType::Number
                        }
                    }
                }
            },
            Step::Equal(..)
            | Step::Not(_)
            | Step::InstanceOf(..)
            | Step::InPrivate(..)
            | Step::ForOfDone(_) => KnownType::Bool,
            Step::TypeOf(_) => KnownType::TypeName,
            Step::Negate(src) => {
                if self.is_float_demanded(op_idx) || reg(src).is_float() {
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
            Step::Concat3(..) | Step::ConcatRange(..) | Step::CoerceToString(..) => {
                KnownType::String
            }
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
        hint: FloatDemandHint,
        mut vctx: Option<&mut VirtualTypeContext<'_>>,
        mut field_reps: Option<&mut FieldRepContext<'_>>,
    ) -> ValueTypes {
        let saved_vfields = vctx
            .as_ref()
            .filter(|vc| !vc.field_types.is_empty())
            .map(|vc| vc.field_types.clone());
        let empty_demand = FloatDemandState::default();
        let first = self.value_types_pass(
            function,
            selected,
            input_types,
            opaque,
            argc,
            skip_const_globals,
            self_return_type,
            &empty_demand,
            vctx.as_deref_mut(),
            field_reps.as_deref_mut(),
        );
        let demand = self.compute_float_demanded(
            function,
            selected,
            &first.entries,
            hint,
            None,
            vctx.as_deref(),
            0,
        );
        if !demand.has_any() {
            return first;
        }
        if let Some(vc) = vctx.as_deref_mut() {
            if let Some(saved) = saved_vfields {
                *vc.field_types = saved;
            } else {
                vc.field_types.clear();
            }
        }
        self.value_types_pass(
            function,
            selected,
            input_types,
            opaque,
            argc,
            skip_const_globals,
            self_return_type,
            &demand,
            vctx,
            field_reps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn value_types_pass(
        &self,
        function: &Function,
        selected: &Selected,
        input_types: &[KnownType],
        opaque: &FxHashSet<u32>,
        argc: usize,
        skip_const_globals: &FxHashSet<(usize, u32)>,
        self_return_type: KnownType,
        demand: &FloatDemandState,
        mut vctx: Option<&mut VirtualTypeContext<'_>>,
        mut field_reps: Option<&mut FieldRepContext<'_>>,
    ) -> ValueTypes {
        let len = self.operations.len();
        let mut entries = vec![[KnownType::Bottom; VALUE_LOCATIONS]; len];
        let mut call_results = FxHashMap::default();
        let mut load_results = FxHashMap::default();
        let index_of = |pc: u32| self.operations.binary_search_by_key(&pc, |op| op.pc).ok();
        let undefined = KnownType::Const(JsValue::undefined().jit_bits());
        let initial = [undefined; VALUE_LOCATIONS];
        let unknown = [KnownType::Any; VALUE_LOCATIONS];
        let mut pending = Vec::with_capacity(len);
        let mut queued = vec![false; len];
        let mut reached = vec![false; len];

        // Map each `vobj_id` to ops that read from it (`Step::Load` and `Step::Call`
        // passing it as an input virtual) so field-type updates re-queue them.
        let mut vdependents: FxHashMap<u32, Vec<usize>> = FxHashMap::default();
        if let Some(ref vc) = vctx {
            for (op_idx, op) in self.operations.iter().enumerate() {
                match op.step {
                    Step::Load(_, src, _) => {
                        let class = vc.classes.register(op_idx, src);
                        if let Some(vt) = vc.class_to_vobj.get(&class) {
                            vdependents.entry(vt.id).or_default().push(op_idx);
                        }
                    }
                    Step::Call(call_argc) => {
                        let first = op.depth - call_argc - 2;
                        for slot in first..op.depth {
                            let class = vc.classes.operand(op_idx, slot);
                            if let Some(vt) = vc.class_to_vobj.get(&class) {
                                let list = vdependents.entry(vt.id).or_default();
                                if list.last() != Some(&op_idx) {
                                    list.push(op_idx);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let enter = |entries: &mut [[KnownType; VALUE_LOCATIONS]],
                     pending: &mut Vec<usize>,
                     queued: &mut [bool],
                     reached: &mut [bool],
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
            if !reached[index] {
                reached[index] = true;
                changed = true;
            }
            if changed && !queued[index] {
                queued[index] = true;
                pending.push(index);
            }
        };
        let requeue_vobj = |vobj_id: u32,
                            vdependents: &FxHashMap<u32, Vec<usize>>,
                            reached: &[bool],
                            queued: &mut [bool],
                            pending: &mut Vec<usize>| {
            if let Some(ops) = vdependents.get(&vobj_id) {
                for &dep in ops {
                    if reached[dep] && !queued[dep] {
                        queued[dep] = true;
                        pending.push(dep);
                    }
                }
            }
        };
        if len > 0 {
            enter(
                &mut entries,
                &mut pending,
                &mut queued,
                &mut reached,
                0,
                &initial,
            );
        }
        for (index, op) in self.operations.iter().enumerate() {
            if opaque.contains(&op.pc) {
                enter(
                    &mut entries,
                    &mut pending,
                    &mut queued,
                    &mut reached,
                    index,
                    &unknown,
                );
            }
        }
        let empty_opaque = FxHashSet::default();
        let strict = function.code().strict();
        let mut jump_targets: FxHashSet<u32> = opaque.iter().copied().collect();
        for op in &self.operations {
            if let Some(target) = op.target {
                jump_targets.insert(target);
            }
        }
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
                Step::LexicalThis(dst) => {
                    state[reg(dst)] = KnownType::Any;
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
                | Step::GetFunction(dst, _)
                | Step::VirtualArguments(dst, _) => {
                    state[reg(dst)] = KnownType::Object;
                }
                Step::NewArray(dst) => {
                    state[reg(dst)] = if let Some(fr) = field_reps.as_deref_mut()
                        && fr.allow_speculate_ic
                        && *fr.has_stability_deps
                    {
                        let array_shape = function.realm.intrinsics().templates().array().shape();
                        if array_shape.is_stable() && array_shape.is_ordinary_named_reads() {
                            emit::record_shape_stability_dep(fr.deps, array_shape);
                            KnownType::ObjectShape(array_shape.jit_raw_shape(true))
                        } else {
                            KnownType::Object
                        }
                    } else {
                        KnownType::Object
                    };
                }
                Step::Length(dst, _, _) | Step::Load(dst, _, _)
                    if self.varg_length_pcs.contains(&op.pc) =>
                {
                    let ty = KnownType::Const(JsValue::new(argc as i32).jit_bits());
                    state[reg(dst)] = ty;
                    load_results.insert(op.pc, ty);
                }
                Step::Length(dst, _, ic_index) => {
                    let speculate_i32 = field_reps.as_ref().is_some_and(|fr| {
                        is_speculative_length_i32(
                            fr.allow_speculate_ic,
                            fr.ic_fallback_sites,
                            function,
                            op.pc,
                            ic_index,
                        )
                    });
                    let ty = if speculate_i32 {
                        KnownType::Int32
                    } else {
                        KnownType::Any
                    };
                    state[reg(dst)] = ty;
                    load_results.insert(op.pc, ty);
                }
                Step::Load(dst, src, ic_index) => {
                    let mut loaded = KnownType::Any;
                    let mut is_virtual_receiver = false;
                    if let Some(ref vc) = vctx {
                        let src_class = vc.classes.register(index, src);
                        if let Some(vt) = vc.class_to_vobj.get(&src_class) {
                            // Loads on scalar-replaced virtual objects bypass the heap IC
                            // shape and `SlotRep` guards (and virtual stores never observe
                            // or widen heap `SharedShape` slot reps), so never speculate a
                            // narrow `FieldRep` from the heap IC when the virtual field type
                            // is unknown or the property is not guaranteed own.
                            is_virtual_receiver = true;
                            if let Some(ic) = function.code().ic.get(ic_index) {
                                let key = PropertyKey::from(ic.name.clone());
                                let own_guaranteed = if !vt.growing {
                                    true
                                } else if let Some(ref state_keys) = vt.state_keys
                                    && let Some(&mask) =
                                        vc.virtual_op_states.get(&(index, src_class))
                                {
                                    mask != 0
                                        && (0..state_keys.len()).all(|s| {
                                            (mask & (1u32 << s)) == 0
                                                || state_keys[s].contains(&key)
                                        })
                                } else {
                                    false
                                };
                                if own_guaranteed
                                    && let Some(slot_idx) = vt.keys.iter().position(|k| k == &key)
                                {
                                    loaded = if vc.forced_f64.contains(&(vt.id, slot_idx)) {
                                        KnownType::Float
                                    } else {
                                        vc.field_types
                                            .get(&vt.id)
                                            .and_then(|fs| fs.get(slot_idx))
                                            .map_or(KnownType::Any, |&(ty, _)| ty)
                                    };
                                }
                            }
                        }
                    }
                    if !is_virtual_receiver
                        && loaded == KnownType::Any
                        && let Some(ref mut fr) = field_reps
                        && fr.allow_speculate_ic
                        && let Some(ic) = function.code().ic.get(ic_index)
                    {
                        let recv_clean = state[reg(src)]
                            .as_object_shape_or_null()
                            .map(|r| r & !Shape::JIT_INLINE_STORAGE_BIT);
                        let all_own = ic.native_own_snapshots();
                        let filtered_own: Vec<_> = if let Some(rc) = recv_clean {
                            all_own
                                .iter()
                                .filter(|e| e.shape() == rc && e.is_ordinary_named_reads())
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let all_inherited = ic.native_inherited_slots();
                        let inherited_ready =
                            !all_inherited.is_empty() || !ic.has_observed_inherited();
                        let ic_speculative = !ic.megamorphic.get()
                            && inherited_ready
                            && !all_own.is_full()
                            && !all_inherited.is_full()
                            && all_own.len() + all_inherited.len() < all_own.capacity()
                            && !fr
                                .ic_fallback_sites
                                .contains(&(function.code().debug_id, op.pc));
                        let (own, inherited_ty): (Vec<_>, Option<KnownType>) =
                            if !filtered_own.is_empty() {
                                (filtered_own, None)
                            } else if recv_clean.is_none()
                                && ic_speculative
                                && (!all_own.is_empty() || !all_inherited.is_empty())
                            {
                                let inh_ty = (!all_inherited.is_empty()).then(|| {
                                    all_inherited.iter().fold(KnownType::Bottom, |acc, e| {
                                        acc.join(KnownType::inherited_value_known_type(&e.value))
                                    })
                                });
                                (all_own.iter().collect(), inh_ty)
                            } else {
                                (Vec::new(), None)
                            };
                        if !own.is_empty() {
                            let rep = own[1..]
                                .iter()
                                .fold(own[0].slot_rep(), |acc, e| acc.join(e.slot_rep()));
                            if rep != crate::object::shape::shared_shape::SlotRep::Any
                                && inherited_ty != Some(KnownType::Any)
                            {
                                let agreed_slot_shape = if matches!(
                                    rep,
                                    crate::object::shape::shared_shape::SlotRep::Object
                                        | crate::object::shape::shared_shape::SlotRep::ObjectOrNull
                                ) {
                                    own[0].stable_slot_shape().and_then(|(target0, raw0)| {
                                        let target0_addr = target0.to_addr_usize();
                                        let mut merged_raw = raw0;
                                        for e in &own[1..] {
                                            let (t, r) = e.stable_slot_shape()?;
                                            if t.to_addr_usize() != target0_addr {
                                                return None;
                                            }
                                            merged_raw &= r;
                                        }
                                        Some((target0, merged_raw))
                                    })
                                } else {
                                    None
                                };
                                let own_ty = if let Some((_, merged_raw)) = agreed_slot_shape {
                                    if rep == crate::object::shape::shared_shape::SlotRep::Object {
                                        KnownType::ObjectShape(merged_raw)
                                    } else {
                                        KnownType::ObjectShapeOrNull(merged_raw)
                                    }
                                } else {
                                    match rep {
                                        crate::object::shape::shared_shape::SlotRep::Int32 => {
                                            KnownType::Int32
                                        }
                                        crate::object::shape::shared_shape::SlotRep::Number => {
                                            KnownType::Number
                                        }
                                        crate::object::shape::shared_shape::SlotRep::Bool => {
                                            KnownType::Bool
                                        }
                                        crate::object::shape::shared_shape::SlotRep::NonOwning => {
                                            KnownType::NonOwning
                                        }
                                        crate::object::shape::shared_shape::SlotRep::Object => {
                                            KnownType::Object
                                        }
                                        crate::object::shape::shared_shape::SlotRep::ObjectOrNull => {
                                            KnownType::ObjectOrNull
                                        }
                                        crate::object::shape::shared_shape::SlotRep::Any => {
                                            KnownType::Any
                                        }
                                    }
                                };
                                let combined = match inherited_ty {
                                    Some(inh_ty) => own_ty.join(inh_ty),
                                    None => own_ty,
                                };
                                if combined != KnownType::Any {
                                    if combined.as_object_shape_or_null().is_some()
                                        && let Some((ref target_shape, _)) = agreed_slot_shape
                                    {
                                        for entry in &own {
                                            let entry_raw = entry.raw_slot_shape();
                                            emit::record_field_rep_slot_shape_dep(
                                                fr.deps,
                                                entry.shared_shape(),
                                                entry.index,
                                                rep,
                                                target_shape,
                                                entry_raw,
                                            );
                                        }
                                    } else {
                                        for entry in &own {
                                            emit::record_field_rep_dep(
                                                fr.deps,
                                                entry.shared_shape(),
                                                entry.index,
                                                rep,
                                            );
                                        }
                                    }
                                    loaded = combined;
                                }
                            }
                        } else if let Some(inh_ty) = inherited_ty
                            && inh_ty != KnownType::Any
                        {
                            loaded = inh_ty;
                        } else if let Some(rc) = recv_clean
                            && let Some(recv_shape) = emit::lookup_known_shape(fr.deps, rc).cloned()
                            && recv_shape.is_stable()
                            && recv_shape.is_ordinary_named_reads()
                            && let Some(slot) =
                                recv_shape.lookup(&PropertyKey::from(ic.name.clone()))
                            && !slot.attributes.is_accessor_descriptor()
                        {
                            let rep = recv_shape.slot_rep(slot.index);
                            if rep != crate::object::shape::shared_shape::SlotRep::Any {
                                emit::record_shape_stability_dep(fr.deps, &recv_shape);
                                *fr.has_stability_deps = true;
                                if matches!(
                                    rep,
                                    crate::object::shape::shared_shape::SlotRep::Object
                                        | crate::object::shape::shared_shape::SlotRep::ObjectOrNull
                                ) && let Some((target_shape, raw_shape)) =
                                    recv_shape.stable_slot_shape(slot.index)
                                {
                                    emit::record_field_rep_slot_shape_dep(
                                        fr.deps,
                                        &recv_shape,
                                        slot.index,
                                        rep,
                                        &target_shape,
                                        raw_shape,
                                    );
                                    loaded = if rep
                                        == crate::object::shape::shared_shape::SlotRep::Object
                                    {
                                        KnownType::ObjectShape(raw_shape)
                                    } else {
                                        KnownType::ObjectShapeOrNull(raw_shape)
                                    };
                                } else {
                                    emit::record_field_rep_dep(
                                        fr.deps,
                                        &recv_shape,
                                        slot.index,
                                        rep,
                                    );
                                    loaded = match rep {
                                        crate::object::shape::shared_shape::SlotRep::Int32 => {
                                            KnownType::Int32
                                        }
                                        crate::object::shape::shared_shape::SlotRep::Number => {
                                            KnownType::Number
                                        }
                                        crate::object::shape::shared_shape::SlotRep::Bool => {
                                            KnownType::Bool
                                        }
                                        crate::object::shape::shared_shape::SlotRep::NonOwning => {
                                            KnownType::NonOwning
                                        }
                                        crate::object::shape::shared_shape::SlotRep::Object => {
                                            KnownType::Object
                                        }
                                        crate::object::shape::shared_shape::SlotRep::ObjectOrNull => {
                                            KnownType::ObjectOrNull
                                        }
                                        crate::object::shape::shared_shape::SlotRep::Any => {
                                            KnownType::Any
                                        }
                                    };
                                }
                            }
                        }
                    }
                    state[reg(dst)] = loaded;
                    if loaded != KnownType::Bottom {
                        load_results.insert(op.pc, loaded);
                    }
                }
                Step::Store(target, src, ic_index) => {
                    if let Some(ref mut vc) = vctx {
                        let target_class = vc.classes.register(index, target);
                        if let Some(vt) = vc.class_to_vobj.get(&target_class)
                            && let Some(ic) = function.code().ic.get(ic_index)
                        {
                            let key = PropertyKey::from(ic.name.clone());
                            if let Some(slot_idx) = vt.keys.iter().position(|k| k == &key)
                                && let Some(fields) = vc.field_types.get_mut(&vt.id)
                                && slot_idx < fields.len()
                            {
                                let val_ty = state[reg(src)];
                                if join_vfield(&mut fields[slot_idx], val_ty, false) {
                                    requeue_vobj(
                                        vt.id,
                                        &vdependents,
                                        &reached,
                                        &mut queued,
                                        &mut pending,
                                    );
                                }
                            }
                        }
                    }
                }
                Step::NewI32Array(dst, _, (tmp, last_val)) => {
                    state[reg(dst)] = KnownType::Object;
                    state[reg(tmp)] = KnownType::Const(JsValue::new(last_val).jit_bits());
                }
                Step::Concat3(dst, _, _, third) => {
                    if let ConcatThird::Literal(c, index) = third
                        && u32::from(c) != u32::from(dst)
                    {
                        let lit = &function.literals[&index];
                        state[reg(c)] = if type_name_index(lit).is_some() {
                            KnownType::TypeName
                        } else if lit
                            .as_string_borrowed()
                            .as_deref()
                            .is_some_and(JsString::is_static)
                        {
                            KnownType::StaticString
                        } else {
                            KnownType::String
                        };
                    }
                    state[reg(dst)] = KnownType::String;
                }
                Step::Literal(dst, index) => {
                    let lit = &function.literals[&index];
                    state[reg(dst)] = if type_name_index(lit).is_some() {
                        KnownType::TypeName
                    } else if lit
                        .as_string_borrowed()
                        .as_deref()
                        .is_some_and(JsString::is_static)
                    {
                        KnownType::StaticString
                    } else {
                        KnownType::String
                    };
                }
                Step::ConcatRange(dst, ..) | Step::CoerceToString(dst, _) => {
                    state[reg(dst)] = KnownType::String;
                }
                Step::TypeOf(val) => state[reg(val)] = KnownType::TypeName,
                Step::InstanceOf(dst, _, _) | Step::Equal(dst, _, _, _, _) => {
                    state[reg(dst)] = KnownType::Bool;
                }
                Step::GetPrivate(dst, obj, _) => {
                    let (d, o) = (reg(dst), reg(obj));
                    if o != d {
                        state[o] = state[o].refine_object();
                    }
                    state[d] = KnownType::Any;
                }
                Step::SetPrivate(obj, _, _) => {
                    state[reg(obj)] = state[reg(obj)].refine_object();
                }
                Step::InPrivate(dst, _, rhs) => {
                    let (d, r) = (reg(dst), reg(rhs));
                    if r != d {
                        state[r] = state[r].refine_object();
                    }
                    state[d] = KnownType::Bool;
                }
                Step::ForOfInit(_) | Step::ForOfNext => {}
                Step::ForOfDone(dst) => state[reg(dst)] = KnownType::Bool,
                Step::ForOfValue(dst) => state[reg(dst)] = KnownType::Any,
                Step::ForOfReturn(val, called) => {
                    state[reg(val)] = KnownType::Nullish;
                    state[reg(called)] = KnownType::Bool;
                }
                Step::Not(val) => state[reg(val)] = KnownType::Bool,
                Step::Negate(val) => {
                    let t = state[reg(val)];
                    state[reg(val)] =
                        if demand.ops.get(index).copied().unwrap_or(false) || t.is_float() {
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
                Step::Remainder(dst, lhs, rhs) | Step::Power(dst, lhs, rhs) => {
                    let (d, l, r) = (reg(dst), reg(lhs), reg(rhs));
                    if l != d {
                        state[l] = state[l].refine_number();
                    }
                    if r != d {
                        state[r] = state[r].refine_number();
                    }
                    state[d] = if matches!(op.step, Step::Power(..)) {
                        KnownType::Float
                    } else {
                        KnownType::Number
                    };
                }
                Step::LoadIndexed(dst, obj, key, _) => {
                    let (d, o, k) = (reg(dst), reg(obj), reg(key));
                    if o != d {
                        // `LoadIndexed` succeeds on both objects and strings (never null/undefined).
                        state[o] = match state[o] {
                            KnownType::ObjectOrNull => KnownType::Object,
                            KnownType::ObjectShapeOrNull(raw) => KnownType::ObjectShape(raw),
                            other => other,
                        };
                    }
                    if k != d {
                        state[k] = state[k].refine_number();
                    }
                    state[d] = KnownType::Any;
                }
                Step::StoreIndexed(obj, key, _, _) => {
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
                        let force_f64 = demand.ops.get(index).copied().unwrap_or(false);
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
                                if force_f64 {
                                    if l != d {
                                        state[l] = lt.refine_number();
                                    }
                                    if r != d {
                                        state[r] = rt.refine_number();
                                    }
                                    KnownType::Float
                                } else if lt.is_number() && rt.is_number() {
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
                                if force_f64 || lt.is_float() || rt.is_float() {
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
                            Intrinsic::ArrayPush
                            | Intrinsic::MathImul
                            | Intrinsic::StringIndexOf(_)
                            | Intrinsic::DataViewGet(
                                DataViewKind::Int8
                                | DataViewKind::Uint8
                                | DataViewKind::Int16
                                | DataViewKind::Uint16
                                | DataViewKind::Int32,
                                _,
                            ) => KnownType::Int32,
                            Intrinsic::Sqrt | Intrinsic::MathRandom | Intrinsic::MathPow => {
                                KnownType::Float
                            }
                            Intrinsic::Floor
                            | Intrinsic::Ceil
                            | Intrinsic::Trunc
                            | Intrinsic::Abs
                            | Intrinsic::Min
                            | Intrinsic::Max
                            | Intrinsic::Number
                            | Intrinsic::StringCharCodeAt
                            | Intrinsic::DataViewGet(
                                DataViewKind::Uint32
                                | DataViewKind::Float32
                                | DataViewKind::Float64,
                                _,
                            ) => KnownType::Number,
                            Intrinsic::MapHas(_)
                            | Intrinsic::SetHas(_)
                            | Intrinsic::WeakMapHas(_) => KnownType::Bool,
                            Intrinsic::DataViewSet(..) => KnownType::Nullish,
                            Intrinsic::StringCharAt
                            | Intrinsic::String
                            | Intrinsic::StringSlice(_)
                            | Intrinsic::ArrayJoin(_) => KnownType::String,
                            Intrinsic::ArrayPop
                            | Intrinsic::ArraySlice(_)
                            | Intrinsic::ArraySplice(_)
                            | Intrinsic::MapGet(_)
                            | Intrinsic::MapSet(_)
                            | Intrinsic::SetAdd(_)
                            | Intrinsic::WeakMapGet(_)
                            | Intrinsic::WeakMapSet(_)
                            | Intrinsic::StringSplit(_)
                            | Intrinsic::ObjectKeys
                            | Intrinsic::ObjectAssign(_) => KnownType::Any,
                        }
                    } else if let Some(site) = selected.calls.get(&op.pc)
                        && !site.boundary
                        && !site.targets.is_empty()
                    {
                        let mut joined = KnownType::Bottom;
                        let mut call_inputs_opt: Option<Vec<KnownType>> = None;
                        let mut call_virtual_inputs: Vec<(usize, VirtualTypeTarget)> = Vec::new();
                        let mut ret_vtarget: Option<VirtualTypeTarget> = None;
                        if let Some(ref vc) = vctx {
                            if site.fn_call.is_some() {
                                if argc >= 1 {
                                    let class = vc.classes.operand(index, first + 2);
                                    if let Some(vt) = vc.class_to_vobj.get(&class) {
                                        call_virtual_inputs.push((0, vt.clone()));
                                    }
                                }
                                if argc >= 2 {
                                    for (i, slot) in ((first + 3)..op.depth).enumerate() {
                                        let class = vc.classes.operand(index, slot);
                                        if let Some(vt) = vc.class_to_vobj.get(&class) {
                                            call_virtual_inputs.push((i + 2, vt.clone()));
                                        }
                                    }
                                }
                            } else {
                                for (i, slot) in (first..op.depth).enumerate() {
                                    let class = vc.classes.operand(index, slot);
                                    if let Some(vt) = vc.class_to_vobj.get(&class) {
                                        call_virtual_inputs.push((i, vt.clone()));
                                    }
                                }
                            }
                            let ret_class = vc.classes.result(index, 0);
                            if let Some(vt) = vc.class_to_vobj.get(&ret_class) {
                                ret_vtarget = Some(vt.clone());
                            }
                        }
                        let has_call_virtuals =
                            !call_virtual_inputs.is_empty() || ret_vtarget.is_some();
                        let method_arm_shapes: Option<Vec<(usize, ArmReceiverShapes)>> =
                            if !has_call_virtuals
                                && site.fn_call.is_none()
                                && let Some(method) = site.method
                                && state[MAX_REGISTERS + first].as_object_shape().is_none()
                                && let Some(ref fr) = field_reps
                                && fr.allow_speculate_ic
                                && !fr
                                    .ic_fallback_sites
                                    .contains(&(function.code().debug_id, method.pc))
                                && !fr
                                    .ic_fallback_sites
                                    .contains(&(function.code().debug_id, op.pc))
                                && let Some(ic) = function.code().ic.get(method.index)
                                && !ic.megamorphic.get()
                                && ic.native_own_snapshots().is_empty()
                            {
                                let inherited = ic.native_inherited_slots();
                                let straight_line_clean =
                                    index_of(method.pc).is_some_and(|m_idx| {
                                        if !matches!(
                                            self.operations[m_idx].step,
                                            Step::Load(_, _, load_ic) if load_ic == method.index
                                        ) {
                                            return false;
                                        }
                                        let mut cur = m_idx;
                                        for _ in 0..16 {
                                            if self.operations[cur].target.is_some() {
                                                return false;
                                            }
                                            let Some(next_idx) =
                                                index_of(self.operations[cur].next)
                                            else {
                                                return false;
                                            };
                                            if jump_targets.contains(&self.operations[next_idx].pc)
                                            {
                                                return false;
                                            }
                                            if next_idx == index {
                                                return true;
                                            }
                                            if !matches!(
                                                self.operations[next_idx].step,
                                                Step::Push(..)
                                                    | Step::Pop(..)
                                                    | Step::This(..)
                                                    | Step::Argument(..)
                                                    | Step::Literal(..)
                                                    | Step::Accumulator(..)
                                                    | Step::FromAccumulator(..)
                                                    | Step::Primitive(
                                                        Primitive::Constant(..)
                                                            | Primitive::Move(..)
                                                    )
                                            ) {
                                                return false;
                                            }
                                            cur = next_idx;
                                        }
                                        false
                                    });
                                if straight_line_clean && !inherited.is_empty() {
                                    let all_exact = inherited
                                        .iter()
                                        .all(crate::vm::NativeInheritedSlot::is_exact_shape);
                                    let mut per_target: Vec<Vec<(usize, SharedShape)>> =
                                        vec![Vec::new(); site.targets.len()];
                                    let mut all_valid = true;
                                    for entry in &inherited {
                                        let shared = entry.receiver_shared_shape();
                                        if !shared.is_stable() || !shared.is_ordinary_named_reads()
                                        {
                                            all_valid = false;
                                            break;
                                        }
                                        let Some(t_idx) = site.targets.iter().position(|target| {
                                            Key::from_value(
                                                &entry.value,
                                                target.function().key.arguments,
                                            ) == Some(target.function().key)
                                        }) else {
                                            all_valid = false;
                                            break;
                                        };
                                        let raw = if all_exact {
                                            entry
                                                .exact_receiver_shape()
                                                .unwrap_or_else(|| entry.receiver_shape())
                                        } else {
                                            entry.receiver_shape()
                                        };
                                        let list = &mut per_target[t_idx];
                                        if !list.iter().any(|&(r, _)| r == raw) {
                                            list.push((raw, shared.clone()));
                                        }
                                    }
                                    all_valid.then(|| {
                                        per_target
                                            .into_iter()
                                            .enumerate()
                                            .filter(|(_, shapes)| !shapes.is_empty())
                                            .collect()
                                    })
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                        for (target_idx, target) in site.targets.iter().enumerate() {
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
                                    if has_call_virtuals && let Some(ref mut vc) = vctx {
                                        let callee_classes = callee
                                            .plan
                                            .value_classes(callee.key.arguments + 2, &empty_opaque);
                                        let mut callee_class_to_vobj = FxHashMap::default();
                                        let mut callee_vconstructs = FxHashMap::default();
                                        let empty_deferred = FxHashMap::default();
                                        let empty_copies = FxHashMap::default();
                                        let mut touched_ids: Vec<u32> = Vec::new();
                                        for (in_idx, vt) in &call_virtual_inputs {
                                            callee_class_to_vobj
                                                .insert(ValueClasses::input(*in_idx), vt.clone());
                                            if !touched_ids.contains(&vt.id) {
                                                touched_ids.push(vt.id);
                                            }
                                        }
                                        if let Some(ref rvt) = ret_vtarget {
                                            if !touched_ids.contains(&rvt.id) {
                                                touched_ids.push(rvt.id);
                                            }
                                            let mut unique_ret: Option<u32> = None;
                                            let mut single_ret = true;
                                            for (c_idx, c_op) in
                                                callee.plan.operations.iter().enumerate()
                                            {
                                                if matches!(c_op.step, Step::Return) {
                                                    let rc = callee_classes.accumulator(c_idx);
                                                    match unique_ret {
                                                        None => unique_ret = Some(rc),
                                                        Some(prev) if prev == rc => {}
                                                        Some(_) => {
                                                            single_ret = false;
                                                            break;
                                                        }
                                                    }
                                                }
                                            }
                                            let mapped = if single_ret
                                                && let Some(rc) = unique_ret
                                                && rc != 0
                                            {
                                                match callee_classes.origin(rc) {
                                                    Some(ClassOrigin::Result(c_op_idx)) => {
                                                        let c_op =
                                                            &callee.plan.operations[c_op_idx];
                                                        match c_op.step {
                                                            Step::Construct { .. } => {
                                                                callee_class_to_vobj
                                                                    .insert(rc, rvt.clone());
                                                                callee_vconstructs
                                                                    .insert(c_op.pc, 0);
                                                                true
                                                            }
                                                            Step::Call { .. } => {
                                                                callee_class_to_vobj
                                                                    .insert(rc, rvt.clone());
                                                                true
                                                            }
                                                            _ => false,
                                                        }
                                                    }
                                                    _ => false,
                                                }
                                            } else {
                                                false
                                            };
                                            if !mapped
                                                && let Some(fields) =
                                                    vc.field_types.get_mut(&rvt.id)
                                            {
                                                let mut changed = false;
                                                for slot in fields.iter_mut() {
                                                    changed |=
                                                        join_vfield(slot, KnownType::Any, false);
                                                }
                                                if changed {
                                                    requeue_vobj(
                                                        rvt.id,
                                                        &vdependents,
                                                        &reached,
                                                        &mut queued,
                                                        &mut pending,
                                                    );
                                                }
                                            }
                                        }
                                        let before: Vec<(u32, Vec<(KnownType, bool)>)> =
                                            touched_ids
                                                .iter()
                                                .filter_map(|&id| {
                                                    vc.field_types
                                                        .get(&id)
                                                        .map(|fs| (id, fs.clone()))
                                                })
                                                .collect();
                                        let empty_op_states = FxHashMap::default();
                                        let mut callee_vctx = VirtualTypeContext {
                                            classes: &callee_classes,
                                            class_to_vobj: &callee_class_to_vobj,
                                            virtual_constructs: &callee_vconstructs,
                                            virtual_deferred_constructs: &empty_deferred,
                                            copy_edges: &empty_copies,
                                            virtual_op_states: &empty_op_states,
                                            field_types: vc.field_types,
                                            forced_f64: vc.forced_f64,
                                        };
                                        let mut callee_inputs = call_inputs.clone();
                                        for (in_idx, _) in &call_virtual_inputs {
                                            if *in_idx < callee_inputs.len() {
                                                callee_inputs[*in_idx] = KnownType::Object;
                                            }
                                        }
                                        let callee_hint = FloatDemandHint {
                                            return_float: demand.call_float_return.contains(&op.pc),
                                            return_vfields_float: demand
                                                .call_return_vfields_float
                                                .contains(&op.pc),
                                        };
                                        let rt = callee
                                            .plan
                                            .value_types(
                                                callee,
                                                callee_selected,
                                                &callee_inputs,
                                                &empty_opaque,
                                                callee.key.arguments,
                                                skip_const_globals,
                                                self_return_type,
                                                callee_hint,
                                                Some(&mut callee_vctx),
                                                field_reps.as_deref_mut(),
                                            )
                                            .return_type();
                                        for (id, prev) in before {
                                            if vc
                                                .field_types
                                                .get(&id)
                                                .is_some_and(|cur| *cur != prev)
                                            {
                                                requeue_vobj(
                                                    id,
                                                    &vdependents,
                                                    &reached,
                                                    &mut queued,
                                                    &mut pending,
                                                );
                                            }
                                        }
                                        rt
                                    } else {
                                        let callee_hint = FloatDemandHint {
                                            return_float: demand.call_float_return.contains(&op.pc),
                                            return_vfields_float: demand
                                                .call_return_vfields_float
                                                .contains(&op.pc),
                                        };
                                        if let Some(shapes) =
                                            method_arm_shapes.as_ref().and_then(|list| {
                                                list.iter()
                                                    .find(|(idx, _)| *idx == target_idx)
                                                    .map(|(_, s)| s.as_slice())
                                            })
                                            && !call_inputs.is_empty()
                                        {
                                            let mut arm_joined = KnownType::Bottom;
                                            let mut spec_inputs = call_inputs.clone();
                                            for (raw_shape, shared) in shapes {
                                                if let Some(ref mut fr) = field_reps {
                                                    emit::record_shape_stability_dep(
                                                        fr.deps, shared,
                                                    );
                                                    *fr.has_stability_deps = true;
                                                }
                                                spec_inputs[0] = KnownType::ObjectShape(*raw_shape);
                                                let arm_rt = callee
                                                    .plan
                                                    .value_types(
                                                        callee,
                                                        callee_selected,
                                                        &spec_inputs,
                                                        &empty_opaque,
                                                        callee.key.arguments,
                                                        skip_const_globals,
                                                        self_return_type,
                                                        callee_hint,
                                                        None,
                                                        field_reps.as_deref_mut(),
                                                    )
                                                    .return_type();
                                                arm_joined = arm_joined.join(arm_rt);
                                                if arm_joined == KnownType::Any {
                                                    break;
                                                }
                                            }
                                            arm_joined
                                        } else {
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
                                                    callee_hint,
                                                    None,
                                                    field_reps.as_deref_mut(),
                                                )
                                                .return_type()
                                        }
                                    }
                                }
                                Call::Native(_, _, _, Some(st), _) => {
                                    if has_call_virtuals && let Some(ref mut vc) = vctx {
                                        for (_, vt) in &call_virtual_inputs {
                                            if let Some(fields) = vc.field_types.get_mut(&vt.id) {
                                                let mut changed = false;
                                                for slot in fields.iter_mut() {
                                                    changed |=
                                                        join_vfield(slot, KnownType::Any, false);
                                                }
                                                if changed {
                                                    requeue_vobj(
                                                        vt.id,
                                                        &vdependents,
                                                        &reached,
                                                        &mut queued,
                                                        &mut pending,
                                                    );
                                                }
                                            }
                                        }
                                        if let Some(ref rvt) = ret_vtarget
                                            && let Some(fields) = vc.field_types.get_mut(&rvt.id)
                                        {
                                            let mut changed = false;
                                            for slot in fields.iter_mut() {
                                                changed |= join_vfield(slot, KnownType::Any, false);
                                            }
                                            if changed {
                                                requeue_vobj(
                                                    rvt.id,
                                                    &vdependents,
                                                    &reached,
                                                    &mut queued,
                                                    &mut pending,
                                                );
                                            }
                                        }
                                    }
                                    st.return_type.get()
                                }
                                Call::SelfRecursive(_) => self_return_type,
                                Call::Native(_, _, _, None, _) | Call::NativeVmFrame(..) => {
                                    if has_call_virtuals && let Some(ref mut vc) = vctx {
                                        for (_, vt) in &call_virtual_inputs {
                                            if let Some(fields) = vc.field_types.get_mut(&vt.id) {
                                                let mut changed = false;
                                                for slot in fields.iter_mut() {
                                                    changed |=
                                                        join_vfield(slot, KnownType::Any, false);
                                                }
                                                if changed {
                                                    requeue_vobj(
                                                        vt.id,
                                                        &vdependents,
                                                        &reached,
                                                        &mut queued,
                                                        &mut pending,
                                                    );
                                                }
                                            }
                                        }
                                        if let Some(ref rvt) = ret_vtarget
                                            && let Some(fields) = vc.field_types.get_mut(&rvt.id)
                                        {
                                            let mut changed = false;
                                            for slot in fields.iter_mut() {
                                                changed |= join_vfield(slot, KnownType::Any, false);
                                            }
                                            if changed {
                                                requeue_vobj(
                                                    rvt.id,
                                                    &vdependents,
                                                    &reached,
                                                    &mut queued,
                                                    &mut pending,
                                                );
                                            }
                                        }
                                    }
                                    KnownType::Any
                                }
                            };
                            joined = joined.join(ty);
                            if joined == KnownType::Any && !has_call_virtuals {
                                break;
                            }
                        }
                        if ret_vtarget.is_some() {
                            KnownType::Object
                        } else {
                            joined
                        }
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
                    if let Some(ref mut vc) = vctx
                        && vc.virtual_constructs.contains_key(&op.pc)
                    {
                        let dst_class = vc.classes.result(index, 0);
                        if let Some(vt) = vc.class_to_vobj.get(&dst_class)
                            && let Some(ConstructSite::Ordinary(site)) =
                                selected.constructs.get(&op.pc)
                            && let Call::Inline(ref ctor_fn, ref ctor_selected) = site.target
                            && let Some(ref init) = ctor_fn.plan.final_shape_init
                        {
                            let mut ctor_inputs = Vec::with_capacity(argc + 2);
                            ctor_inputs.push(KnownType::Object);
                            ctor_inputs.push(KnownType::Object);
                            for i in 0..argc {
                                ctor_inputs.push(state[MAX_REGISTERS + first + 2 + i]);
                            }
                            let ctor_vt = ctor_fn.plan.value_types(
                                ctor_fn,
                                ctor_selected,
                                &ctor_inputs,
                                &empty_opaque,
                                ctor_fn.key.arguments,
                                skip_const_globals,
                                self_return_type,
                                FloatDemandHint::default(),
                                None,
                                field_reps.as_deref_mut(),
                            );
                            let ctor_unboxed = ctor_vt.unboxed_registers(
                                &ctor_fn.plan,
                                ctor_fn.code().register_count as usize,
                                &ctor_inputs,
                                0,
                            );
                            let deferred_ctor_slot = vc
                                .virtual_deferred_constructs
                                .get(&op.pc)
                                .map(|&(_, _, s)| s);
                            let mut changed = false;
                            if let Some(fields) = vc.field_types.get_mut(&vt.id) {
                                for (ctor_op_idx, ctor_op) in
                                    ctor_fn.plan.operations.iter().enumerate()
                                {
                                    if let Step::Store(_, src, _) = ctor_op.step
                                        && let Some(&ctor_slot) = init.pc_to_slot.get(&ctor_op.pc)
                                        && let Some(key) = init.keys.get(ctor_slot)
                                        && let Some(vslot) = vt.keys.iter().position(|k| k == key)
                                        && vslot < fields.len()
                                    {
                                        let val_ty = if deferred_ctor_slot == Some(ctor_slot) {
                                            KnownType::Object
                                        } else {
                                            let mut t = ctor_vt.register(ctor_op_idx, src);
                                            if ctor_unboxed.get(u32::from(src) as usize).copied()
                                                == Some(Some(RegUnboxedKind::F64))
                                                && !t.is_float()
                                            {
                                                t = KnownType::Float;
                                            }
                                            t
                                        };
                                        changed |= join_vfield(&mut fields[vslot], val_ty, false);
                                    }
                                }
                            }
                            if changed {
                                requeue_vobj(
                                    vt.id,
                                    &vdependents,
                                    &reached,
                                    &mut queued,
                                    &mut pending,
                                );
                            }
                        }
                    }
                    for slot in first..MAX_OPERANDS {
                        state[MAX_REGISTERS + slot] = KnownType::Any;
                    }
                    state[MAX_REGISTERS + first] = if matches!(
                        selected.constructs.get(&op.pc),
                        Some(ConstructSite::Array { .. })
                    ) && let Some(fr) = field_reps.as_deref_mut()
                        && fr.allow_speculate_ic
                        && *fr.has_stability_deps
                    {
                        let array_shape = function.realm.intrinsics().templates().array().shape();
                        if array_shape.is_stable() && array_shape.is_ordinary_named_reads() {
                            emit::record_shape_stability_dep(fr.deps, array_shape);
                            KnownType::ObjectShape(array_shape.jit_raw_shape(true))
                        } else {
                            KnownType::Object
                        }
                    } else {
                        KnownType::Object
                    };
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
            let mut refine_edge: Option<(u32, usize, Option<usize>, bool)> = None;
            match op.step {
                Step::Primitive(Primitive::BooleanBranch(src, sense)) => {
                    let truthy_pc = if sense { op.target } else { fallthrough };
                    let falsy_pc = if sense { fallthrough } else { op.target };
                    let mut test_reg = reg(src);
                    let mut want_truthy = true;
                    if state[test_reg].is_object_or_null() && !state[test_reg].is_object() {
                        if let Some(pc) = truthy_pc {
                            refine_edge = Some((pc, test_reg, None, false));
                        }
                    } else {
                        let mut cur = index;
                        let mut steps = 0usize;
                        let mut written_between: u64 = 0;
                        while cur > 0
                            && steps < 6
                            && !jump_targets.contains(&self.operations[cur].pc)
                        {
                            let prev_idx = cur - 1;
                            let prev = &self.operations[prev_idx];
                            if !prev.step.falls_through() {
                                break;
                            }
                            steps += 1;
                            match prev.step {
                                Step::Not(r) if reg(r) == test_reg => {
                                    // Check `Move(r, orig); Not(r); BooleanBranch(r, sense)`:
                                    if prev_idx > 0
                                        && !jump_targets.contains(&prev.pc)
                                        && let Step::Primitive(Primitive::Move(mdst, morig)) =
                                            self.operations[prev_idx - 1].step
                                        && reg(mdst) == test_reg
                                    {
                                        let orig = reg(morig);
                                        if orig < MAX_REGISTERS
                                            && (written_between & (1u64 << orig)) == 0
                                            && state[orig].is_object_or_null()
                                            && !state[orig].is_object()
                                        {
                                            let edge_pc =
                                                if want_truthy { falsy_pc } else { truthy_pc };
                                            if let Some(pc) = edge_pc {
                                                refine_edge = Some((pc, orig, None, false));
                                            }
                                            break;
                                        }
                                    }
                                    want_truthy = !want_truthy;
                                    written_between |= prev.writes;
                                    cur = prev_idx;
                                }
                                Step::Primitive(Primitive::Move(mdst, morig))
                                    if reg(mdst) == test_reg =>
                                {
                                    let orig = reg(morig);
                                    if orig < MAX_REGISTERS
                                        && (written_between & (1u64 << orig)) == 0
                                    {
                                        if state[orig].is_object_or_null()
                                            && !state[orig].is_object()
                                        {
                                            let edge_pc =
                                                if want_truthy { truthy_pc } else { falsy_pc };
                                            if let Some(pc) = edge_pc {
                                                refine_edge =
                                                    Some((pc, orig, Some(test_reg), false));
                                            }
                                            break;
                                        }
                                        test_reg = orig;
                                        written_between |= prev.writes;
                                        cur = prev_idx;
                                    } else {
                                        break;
                                    }
                                }
                                Step::Equal(edst, lhs, rhs, mode, negated)
                                    if reg(edst) == test_reg =>
                                {
                                    let l = reg(lhs);
                                    let r = reg(rhs);
                                    let lt = entries[prev_idx][l];
                                    let rt = entries[prev_idx][r];
                                    let is_null_side = |t: KnownType| match mode {
                                        Equality::Strict => t.is_null_const(),
                                        Equality::Loose => t.is_nullish(),
                                        Equality::Value => false,
                                    };
                                    let target_reg = if is_null_side(rt)
                                        && lt.is_object_or_null()
                                        && !lt.is_object()
                                    {
                                        Some(l)
                                    } else if is_null_side(lt)
                                        && rt.is_object_or_null()
                                        && !rt.is_object()
                                    {
                                        Some(r)
                                    } else {
                                        None
                                    };
                                    if let Some(treg) = target_reg
                                        && treg < MAX_REGISTERS
                                        && (written_between & (1u64 << treg)) == 0
                                        && (prev.writes & (1u64 << treg)) == 0
                                    {
                                        let edge_pc = if want_truthy == negated {
                                            truthy_pc
                                        } else {
                                            falsy_pc
                                        };
                                        if let Some(pc) = edge_pc {
                                            let alias_orig = if prev_idx > 0
                                                && !jump_targets.contains(&prev.pc)
                                                && let Step::Primitive(Primitive::Move(mdst, morig)) =
                                                    self.operations[prev_idx - 1].step
                                                && reg(mdst) == treg
                                                && reg(morig) < MAX_REGISTERS
                                                && (written_between & (1u64 << reg(morig))) == 0
                                                && (prev.writes & (1u64 << reg(morig))) == 0
                                            {
                                                Some(reg(morig))
                                            } else {
                                                None
                                            };
                                            refine_edge = Some((pc, treg, alias_orig, false));
                                        }
                                    }
                                    break;
                                }
                                Step::InstanceOf(idst, lhs, _) if reg(idst) == test_reg => {
                                    // Non-deopting `instanceof` returns `true` only when `lhs`
                                    // is an object (custom `@@hasInstance` always deopts).
                                    let treg = reg(lhs);
                                    if treg < MAX_REGISTERS
                                        && (written_between & (1u64 << treg)) == 0
                                        && (prev.writes & (1u64 << treg)) == 0
                                        && !entries[prev_idx][treg].is_object()
                                    {
                                        let edge_pc =
                                            if want_truthy { truthy_pc } else { falsy_pc };
                                        if let Some(pc) = edge_pc {
                                            let alias_orig = if prev_idx > 0
                                                && !jump_targets.contains(&prev.pc)
                                                && let Step::Primitive(Primitive::Move(mdst, morig)) =
                                                    self.operations[prev_idx - 1].step
                                                && reg(mdst) == treg
                                                && reg(morig) < MAX_REGISTERS
                                                && (written_between & (1u64 << reg(morig))) == 0
                                                && (prev.writes & (1u64 << reg(morig))) == 0
                                            {
                                                Some(reg(morig))
                                            } else {
                                                None
                                            };
                                            refine_edge = Some((pc, treg, alias_orig, true));
                                        }
                                    }
                                    break;
                                }
                                _ => {
                                    if test_reg < 64 && (prev.writes & (1u64 << test_reg)) != 0 {
                                        break;
                                    }
                                    written_between |= prev.writes;
                                    cur = prev_idx;
                                }
                            }
                        }
                    }
                }
                Step::Primitive(Primitive::NullishBranch(src, true)) => {
                    let sreg = reg(src);
                    if let Some(pc) = fallthrough
                        && state[sreg].is_object_or_null()
                        && !state[sreg].is_object()
                    {
                        refine_edge = Some((pc, sreg, None, false));
                    }
                }
                _ => {}
            }
            for successor_pc in op.target.into_iter().chain(fallthrough) {
                if let Some(ref mut vc) = vctx
                    && let Some(copies) = vc.copy_edges.get(&(index, successor_pc))
                {
                    for &(src_id, dst_id) in copies {
                        if src_id == dst_id {
                            continue;
                        }
                        if let Some(src_fields) = vc.field_types.get(&src_id).cloned()
                            && let Some(dst_fields) = vc.field_types.get_mut(&dst_id)
                        {
                            let mut changed = false;
                            for (slot_idx, (src_ty, src_float)) in
                                src_fields.into_iter().enumerate()
                            {
                                if let Some(dst_slot) = dst_fields.get_mut(slot_idx) {
                                    let effective = if vc.forced_f64.contains(&(src_id, slot_idx)) {
                                        KnownType::Float
                                    } else {
                                        src_ty
                                    };
                                    changed |= join_vfield(dst_slot, effective, src_float);
                                }
                            }
                            if changed {
                                requeue_vobj(
                                    dst_id,
                                    &vdependents,
                                    &reached,
                                    &mut queued,
                                    &mut pending,
                                );
                            }
                        }
                    }
                }
                if let Some(successor) = index_of(successor_pc) {
                    if let Some((rpc, r1, r2, force_object)) = refine_edge
                        && rpc == successor_pc
                    {
                        let mut refined = state;
                        let apply = |ty: KnownType| {
                            if force_object {
                                if ty == KnownType::Bottom {
                                    KnownType::Bottom
                                } else if matches!(ty, KnownType::Any | KnownType::ObjectOrNull) {
                                    KnownType::Object
                                } else if let KnownType::ObjectShapeOrNull(raw) = ty {
                                    KnownType::ObjectShape(raw)
                                } else if ty.is_object() {
                                    ty
                                } else {
                                    KnownType::Bottom
                                }
                            } else if ty.is_null_const() {
                                KnownType::Bottom
                            } else if ty == KnownType::ObjectOrNull {
                                KnownType::Object
                            } else if let KnownType::ObjectShapeOrNull(raw) = ty {
                                KnownType::ObjectShape(raw)
                            } else {
                                ty
                            }
                        };
                        refined[r1] = apply(refined[r1]);
                        if let Some(r2) = r2 {
                            refined[r2] = apply(refined[r2]);
                        }
                        enter(
                            &mut entries,
                            &mut pending,
                            &mut queued,
                            &mut reached,
                            successor,
                            &refined,
                        );
                    } else {
                        enter(
                            &mut entries,
                            &mut pending,
                            &mut queued,
                            &mut reached,
                            successor,
                            &state,
                        );
                    }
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
        for ty in load_results.values_mut() {
            if *ty == KnownType::Bottom {
                *ty = KnownType::Any;
            }
        }
        ValueTypes {
            entries,
            return_type,
            call_results,
            load_results,
            float_demanded: demand.ops.clone(),
            call_float_return: demand.call_float_return.clone(),
            call_return_vfields_float: demand.call_return_vfields_float.clone(),
        }
    }

    /// Backward float-demand analysis: identifies numeric arithmetic and
    /// negation operations whose outputs only flow into float-preferring
    /// consumers (seeded by division, float `Math.*` intrinsics, float
    /// operands, or caller float-demand hints) and never into integer-only
    /// operations or escaping non-float uses.
    #[allow(clippy::too_many_arguments)]
    fn compute_float_demanded(
        &self,
        function: &Function,
        selected: &Selected,
        entries: &[[KnownType; VALUE_LOCATIONS]],
        hint: FloatDemandHint,
        staged_store_demands: Option<(&FxHashMap<u32, usize>, &[FloatDemand])>,
        vctx: Option<&VirtualTypeContext<'_>>,
        depth: usize,
    ) -> FloatDemandState {
        let len = self.operations.len();
        if len == 0 {
            return FloatDemandState::default();
        }
        let has_vobjs = vctx.is_some_and(|vc| !vc.class_to_vobj.is_empty());
        if (depth == 0 || !has_vobjs)
            && !hint.return_float
            && !hint.return_vfields_float
            && !staged_store_demands.is_some_and(|(_, d)| d.contains(&FloatDemand::Float))
        {
            let mut has_seed = false;
            for (idx, op) in self.operations.iter().enumerate() {
                let entry_ty = &entries[idx];
                match op.step {
                    Step::Power(..) => {
                        has_seed = true;
                        break;
                    }
                    Step::Negate(val) => {
                        if entry_ty[u32::from(val) as usize].is_float() {
                            has_seed = true;
                            break;
                        }
                    }
                    Step::Primitive(Primitive::Binary(_, lhs, rhs, binop)) => {
                        let lt = entry_ty[u32::from(lhs) as usize];
                        let rt = entry_ty[u32::from(rhs) as usize];
                        match binop {
                            Binary::Div => {
                                if !lt.is_int32() || !rt.is_int32() {
                                    has_seed = true;
                                    break;
                                }
                            }
                            Binary::Compare(_) | Binary::Sub | Binary::Mul | Binary::Add
                                if lt.is_float() || rt.is_float() =>
                            {
                                has_seed = true;
                                break;
                            }
                            _ => {}
                        }
                    }
                    Step::Call(_) => {
                        if matches!(
                            selected.intrinsics.get(&op.pc),
                            Some((_, Intrinsic::Sqrt | Intrinsic::MathPow))
                        ) {
                            has_seed = true;
                            break;
                        }
                        if depth < 3
                            && has_vobjs
                            && let Some(site) = selected.calls.get(&op.pc)
                            && !site.boundary
                            && site.targets.len() == 1
                            && let Call::Inline(ref callee, _) = site.targets[0]
                            && callee.key != function.key
                        {
                            has_seed = true;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if !has_seed {
                return FloatDemandState::default();
            }
        }
        let index_of = |pc: u32| self.operations.binary_search_by_key(&pc, |op| op.pc).ok();
        let mut in_states = vec![[FloatDemand::None; VALUE_LOCATIONS]; len];
        let mut ops_demanded = vec![false; len];
        let mut call_float_return = FxHashSet::default();
        let mut call_return_vfields_float = FxHashSet::default();
        let mut vfield_demands: FxHashMap<(u32, usize), FloatDemand> = FxHashMap::default();
        let mut arg_demands = vec![FloatDemand::None; function.key.arguments.max(8)];
        let empty_opaque = FxHashSet::default();

        // Pre-seed returned virtual object fields if caller requested float fields.
        if hint.return_vfields_float
            && let Some(vc) = vctx
        {
            for (idx, op) in self.operations.iter().enumerate() {
                if matches!(op.step, Step::Return) {
                    let rc = vc.classes.accumulator(idx);
                    if let Some(vt) = vc.class_to_vobj.get(&rc)
                        && !vt.growing
                    {
                        for slot_idx in 0..vt.keys.len() {
                            vfield_demands.insert((vt.id, slot_idx), FloatDemand::Float);
                        }
                    }
                }
            }
        }

        // Memoize recursive callee / constructor demand queries per (op_idx, ret_float, ret_vfields).
        let mut callee_cache: FxHashMap<(usize, bool, bool), FloatDemandState> =
            FxHashMap::default();
        let mut ctor_arg_cache: FxHashMap<(usize, Vec<FloatDemand>), Vec<FloatDemand>> =
            FxHashMap::default();

        // Bounded backward fixpoint (4-element lattice of height 3).
        for _iter in 0..8 {
            let mut changed = false;

            // Propagate virtual field demands backward across copy edges.
            if let Some(vc) = vctx {
                for copies in vc.copy_edges.values() {
                    for &(src_id, dst_id) in copies {
                        if src_id == dst_id {
                            continue;
                        }
                        let dst_entries: Vec<(usize, FloatDemand)> = vfield_demands
                            .iter()
                            .filter_map(|(&(id, slot), &d)| (id == dst_id).then_some((slot, d)))
                            .collect();
                        for (slot, d) in dst_entries {
                            let entry = vfield_demands.entry((src_id, slot)).or_default();
                            let merged = entry.merge(d);
                            if merged != *entry {
                                *entry = merged;
                                changed = true;
                            }
                        }
                    }
                }
            }

            for index in (0..len).rev() {
                let op = &self.operations[index];
                let mut out_state = [FloatDemand::None; VALUE_LOCATIONS];
                let fallthrough = op.step.falls_through().then_some(op.next);
                for succ_pc in op.target.into_iter().chain(fallthrough) {
                    if let Some(succ) = index_of(succ_pc) {
                        for loc in 0..VALUE_LOCATIONS {
                            out_state[loc] = out_state[loc].merge(in_states[succ][loc]);
                        }
                    }
                }
                let mut state = out_state;
                let reg = |r: RegisterOperand| u32::from(r) as usize;
                let entry_ty = &entries[index];

                match op.step {
                    Step::Return => {
                        state[ACCUMULATOR_LOCATION] = if hint.return_float {
                            FloatDemand::Float
                        } else {
                            FloatDemand::Blocked
                        };
                    }
                    Step::Jump | Step::LoopIteration => {}
                    Step::This(dst) | Step::LexicalThis(dst) => {
                        state[reg(dst)] = FloatDemand::None;
                    }
                    Step::Argument(dst, arg) => {
                        let d = state[reg(dst)];
                        state[reg(dst)] = FloatDemand::None;
                        if arg >= arg_demands.len() {
                            arg_demands.resize(arg + 1, FloatDemand::None);
                        }
                        let merged = arg_demands[arg].merge(d);
                        if merged != arg_demands[arg] {
                            arg_demands[arg] = merged;
                            changed = true;
                        }
                    }
                    Step::Accumulator(src) => {
                        let d = state[ACCUMULATOR_LOCATION];
                        state[ACCUMULATOR_LOCATION] = FloatDemand::None;
                        state[reg(src)] = state[reg(src)].merge(d);
                    }
                    Step::FromAccumulator(dst) => {
                        let d = state[reg(dst)];
                        state[reg(dst)] = FloatDemand::None;
                        state[ACCUMULATOR_LOCATION] = state[ACCUMULATOR_LOCATION].merge(d);
                    }
                    Step::Push(src) => {
                        let slot = MAX_REGISTERS + op.depth;
                        let d = state[slot];
                        state[slot] = FloatDemand::None;
                        state[reg(src)] = state[reg(src)].merge(d);
                    }
                    Step::Pop(Some(dst)) => {
                        let d = state[reg(dst)];
                        state[reg(dst)] = FloatDemand::None;
                        let slot = MAX_REGISTERS + op.depth - 1;
                        state[slot] = state[slot].merge(d);
                    }
                    Step::Pop(None) => {
                        state[MAX_REGISTERS + op.depth - 1] = FloatDemand::None;
                    }
                    Step::Equal(dst, lhs, rhs, _, _) => {
                        state[reg(dst)] = FloatDemand::None;
                        state[reg(lhs)] = state[reg(lhs)].merge(FloatDemand::Neutral);
                        state[reg(rhs)] = state[reg(rhs)].merge(FloatDemand::Neutral);
                    }
                    Step::Not(val) => {
                        state[reg(val)] = FloatDemand::Neutral;
                    }
                    Step::Negate(val) => {
                        let v = reg(val);
                        let d = state[v];
                        let vt = entry_ty[v];
                        if d == FloatDemand::Float || vt.is_float() {
                            if !ops_demanded[index] {
                                ops_demanded[index] = true;
                                changed = true;
                            }
                            state[v] = FloatDemand::Float;
                        } else if d == FloatDemand::Neutral {
                            state[v] = FloatDemand::Neutral;
                        } else {
                            state[v] = FloatDemand::Blocked;
                        }
                    }
                    Step::Load(dst, src, ic_index) => {
                        let d = state[reg(dst)];
                        state[reg(dst)] = FloatDemand::None;
                        if let Some(vc) = vctx {
                            let src_class = vc.classes.register(index, src);
                            if let Some(vt) = vc.class_to_vobj.get(&src_class)
                                && !vt.growing
                                && let Some(ic) = function.code().ic.get(ic_index)
                            {
                                let key = PropertyKey::from(ic.name.clone());
                                if let Some(slot_idx) = vt.keys.iter().position(|k| k == &key) {
                                    let entry =
                                        vfield_demands.entry((vt.id, slot_idx)).or_default();
                                    let merged = entry.merge(d);
                                    if merged != *entry {
                                        *entry = merged;
                                        changed = true;
                                    }
                                }
                            }
                        }
                        state[reg(src)] = state[reg(src)].merge(FloatDemand::Blocked);
                    }
                    Step::Store(target, src, ic_index) => {
                        let mut src_dem = FloatDemand::Blocked;
                        if let Some((pc_to_slot, slot_demands)) = staged_store_demands
                            && let Some(&slot_idx) = pc_to_slot.get(&op.pc)
                        {
                            src_dem = slot_demands
                                .get(slot_idx)
                                .copied()
                                .unwrap_or(FloatDemand::Blocked);
                        } else if let Some(vc) = vctx {
                            let target_class = vc.classes.register(index, target);
                            if let Some(vt) = vc.class_to_vobj.get(&target_class)
                                && !vt.growing
                                && let Some(ic) = function.code().ic.get(ic_index)
                            {
                                let key = PropertyKey::from(ic.name.clone());
                                if let Some(slot_idx) = vt.keys.iter().position(|k| k == &key) {
                                    src_dem = vfield_demands
                                        .get(&(vt.id, slot_idx))
                                        .copied()
                                        .unwrap_or(FloatDemand::Neutral);
                                }
                            }
                        }
                        state[reg(src)] = state[reg(src)].merge(src_dem);
                        state[reg(target)] = state[reg(target)].merge(FloatDemand::Blocked);
                    }
                    Step::Power(dst, lhs, rhs) => {
                        state[reg(dst)] = FloatDemand::None;
                        state[reg(lhs)] = state[reg(lhs)].merge(FloatDemand::Float);
                        state[reg(rhs)] = state[reg(rhs)].merge(FloatDemand::Float);
                    }
                    Step::Primitive(primitive) => match primitive {
                        Primitive::Constant(dst, _) => {
                            state[reg(dst)] = FloatDemand::None;
                        }
                        Primitive::Move(dst, src) => {
                            let d = state[reg(dst)];
                            state[reg(dst)] = FloatDemand::None;
                            state[reg(src)] = state[reg(src)].merge(d);
                        }
                        Primitive::Update(dst, src, _) => {
                            state[reg(dst)] = FloatDemand::None;
                            state[reg(src)] = state[reg(src)].merge(FloatDemand::Blocked);
                        }
                        Primitive::IntegerBranch(lhs, rhs, _) => {
                            state[reg(lhs)] = state[reg(lhs)].merge(FloatDemand::Neutral);
                            state[reg(rhs)] = state[reg(rhs)].merge(FloatDemand::Neutral);
                        }
                        Primitive::BooleanBranch(src, _) | Primitive::NullishBranch(src, _) => {
                            state[reg(src)] = state[reg(src)].merge(FloatDemand::Neutral);
                        }
                        Primitive::Binary(dst, lhs, rhs, operation) => {
                            let (d_idx, l_idx, r_idx) = (reg(dst), reg(lhs), reg(rhs));
                            let dst_dem = state[d_idx];
                            state[d_idx] = FloatDemand::None;
                            let (lt, rt) = (entry_ty[l_idx], entry_ty[r_idx]);
                            match operation {
                                Binary::Compare(_) => {
                                    let prop = if lt.is_float() || rt.is_float() {
                                        FloatDemand::Float
                                    } else {
                                        FloatDemand::Neutral
                                    };
                                    state[l_idx] = state[l_idx].merge(prop);
                                    state[r_idx] = state[r_idx].merge(prop);
                                }
                                Binary::Div => {
                                    if dst_dem != FloatDemand::Blocked
                                        && (!lt.is_int32() || !rt.is_int32())
                                    {
                                        if !ops_demanded[index] {
                                            ops_demanded[index] = true;
                                            changed = true;
                                        }
                                        state[l_idx] = state[l_idx].merge(FloatDemand::Float);
                                        state[r_idx] = state[r_idx].merge(FloatDemand::Float);
                                    } else {
                                        state[l_idx] = state[l_idx].merge(FloatDemand::Blocked);
                                        state[r_idx] = state[r_idx].merge(FloatDemand::Blocked);
                                    }
                                }
                                Binary::Sub | Binary::Mul => {
                                    if dst_dem == FloatDemand::Float
                                        || lt.is_float()
                                        || rt.is_float()
                                    {
                                        if !ops_demanded[index] {
                                            ops_demanded[index] = true;
                                            changed = true;
                                        }
                                        state[l_idx] = state[l_idx].merge(FloatDemand::Float);
                                        state[r_idx] = state[r_idx].merge(FloatDemand::Float);
                                    } else if dst_dem == FloatDemand::Neutral {
                                        state[l_idx] = state[l_idx].merge(FloatDemand::Neutral);
                                        state[r_idx] = state[r_idx].merge(FloatDemand::Neutral);
                                    } else {
                                        state[l_idx] = state[l_idx].merge(FloatDemand::Blocked);
                                        state[r_idx] = state[r_idx].merge(FloatDemand::Blocked);
                                    }
                                }
                                Binary::Add => {
                                    let neither_string = !lt.is_string() && !rt.is_string();
                                    if neither_string
                                        && (dst_dem == FloatDemand::Float
                                            || (lt.is_number()
                                                && rt.is_number()
                                                && (lt.is_float() || rt.is_float())))
                                    {
                                        if !ops_demanded[index] {
                                            ops_demanded[index] = true;
                                            changed = true;
                                        }
                                        state[l_idx] = state[l_idx].merge(FloatDemand::Float);
                                        state[r_idx] = state[r_idx].merge(FloatDemand::Float);
                                    } else if dst_dem == FloatDemand::Neutral
                                        && lt.is_number()
                                        && rt.is_number()
                                    {
                                        state[l_idx] = state[l_idx].merge(FloatDemand::Neutral);
                                        state[r_idx] = state[r_idx].merge(FloatDemand::Neutral);
                                    } else {
                                        state[l_idx] = state[l_idx].merge(FloatDemand::Blocked);
                                        state[r_idx] = state[r_idx].merge(FloatDemand::Blocked);
                                    }
                                }
                                Binary::And
                                | Binary::Or
                                | Binary::Xor
                                | Binary::ShiftLeft
                                | Binary::ShiftRight
                                | Binary::UnsignedShiftRight => {
                                    state[l_idx] = state[l_idx].merge(FloatDemand::Blocked);
                                    state[r_idx] = state[r_idx].merge(FloatDemand::Blocked);
                                }
                            }
                        }
                    },
                    Step::Call(argc) => {
                        let first = op.depth - argc - 2;
                        let ret_dem = state[MAX_REGISTERS + first];
                        for slot in first..MAX_OPERANDS {
                            state[MAX_REGISTERS + slot] = FloatDemand::None;
                        }
                        state[ACCUMULATOR_LOCATION] = FloatDemand::None;
                        state[MAX_REGISTERS + first] = FloatDemand::Blocked;
                        state[MAX_REGISTERS + first + 1] = FloatDemand::Blocked;
                        if let Some((_, kind)) = selected.intrinsics.get(&op.pc) {
                            match kind {
                                Intrinsic::Sqrt => {
                                    if argc >= 1 {
                                        state[MAX_REGISTERS + first + 2] = FloatDemand::Float;
                                    }
                                }
                                Intrinsic::MathPow => {
                                    if argc >= 1 {
                                        state[MAX_REGISTERS + first + 2] = FloatDemand::Float;
                                    }
                                    if argc >= 2 {
                                        state[MAX_REGISTERS + first + 3] = FloatDemand::Float;
                                    }
                                }
                                Intrinsic::Min
                                | Intrinsic::Max
                                | Intrinsic::Abs
                                | Intrinsic::Floor
                                | Intrinsic::Ceil
                                | Intrinsic::Trunc => {
                                    let prop = match ret_dem {
                                        FloatDemand::Float => FloatDemand::Float,
                                        FloatDemand::Neutral => FloatDemand::Neutral,
                                        _ => FloatDemand::Blocked,
                                    };
                                    for i in 0..argc {
                                        state[MAX_REGISTERS + first + 2 + i] = prop;
                                    }
                                }
                                _ => {
                                    for i in 0..argc {
                                        state[MAX_REGISTERS + first + 2 + i] = FloatDemand::Blocked;
                                    }
                                }
                            }
                        } else if depth < 3
                            && let Some(site) = selected.calls.get(&op.pc)
                            && !site.boundary
                            && site.targets.len() == 1
                            && let Call::Inline(ref callee, ref callee_selected) = site.targets[0]
                            && callee.key != function.key
                        {
                            let mut call_virtual_inputs: Vec<(usize, VirtualTypeTarget)> =
                                Vec::new();
                            let mut ret_vtarget: Option<VirtualTypeTarget> = None;
                            if let Some(vc) = vctx {
                                if site.fn_call.is_some() {
                                    if argc >= 1 {
                                        let c = vc.classes.operand(index, first + 2);
                                        if let Some(vt) = vc.class_to_vobj.get(&c) {
                                            call_virtual_inputs.push((0, vt.clone()));
                                        }
                                        for (i, slot) in (first + 3..op.depth).enumerate() {
                                            let c = vc.classes.operand(index, slot);
                                            if let Some(vt) = vc.class_to_vobj.get(&c) {
                                                call_virtual_inputs.push((i + 2, vt.clone()));
                                            }
                                        }
                                    }
                                } else {
                                    for (i, slot) in (first..op.depth).enumerate() {
                                        let c = vc.classes.operand(index, slot);
                                        if let Some(vt) = vc.class_to_vobj.get(&c) {
                                            call_virtual_inputs.push((i, vt.clone()));
                                        }
                                    }
                                }
                                let ret_class = vc.classes.result(index, 0);
                                if let Some(vt) = vc.class_to_vobj.get(&ret_class)
                                    && !vt.growing
                                {
                                    ret_vtarget = Some(vt.clone());
                                }
                            }
                            let ret_float = ret_dem == FloatDemand::Float;
                            let ret_vfields_float = ret_vtarget.as_ref().is_some_and(|rvt| {
                                let mut has_float = false;
                                let mut has_blocked = false;
                                for slot_idx in 0..rvt.keys.len() {
                                    match vfield_demands.get(&(rvt.id, slot_idx)).copied() {
                                        Some(FloatDemand::Float) => has_float = true,
                                        Some(FloatDemand::Blocked) => has_blocked = true,
                                        _ => {}
                                    }
                                }
                                has_float && !has_blocked
                            });
                            if ret_float && call_float_return.insert(op.pc) {
                                changed = true;
                            }
                            if ret_vfields_float && call_return_vfields_float.insert(op.pc) {
                                changed = true;
                            }
                            if ret_float || ret_vfields_float || !call_virtual_inputs.is_empty() {
                                let cache_key = (index, ret_float, ret_vfields_float);
                                let sub = callee_cache.entry(cache_key).or_insert_with(|| {
                                    let callee_classes = callee
                                        .plan
                                        .value_classes(callee.key.arguments + 2, &empty_opaque);
                                    let mut callee_class_to_vobj = FxHashMap::default();
                                    let mut callee_vconstructs = FxHashMap::default();
                                    let empty_deferred = FxHashMap::default();
                                    let empty_copies = FxHashMap::default();
                                    let mut dummy_fields = FxHashMap::default();
                                    let empty_forced = FxHashSet::default();
                                    for (in_idx, vt) in &call_virtual_inputs {
                                        callee_class_to_vobj
                                            .insert(ValueClasses::input(*in_idx), vt.clone());
                                    }
                                    if let Some(ref rvt) = ret_vtarget {
                                        let mut unique_ret: Option<u32> = None;
                                        let mut single_ret = true;
                                        for (c_idx, c_op) in
                                            callee.plan.operations.iter().enumerate()
                                        {
                                            if matches!(c_op.step, Step::Return) {
                                                let rc = callee_classes.accumulator(c_idx);
                                                match unique_ret {
                                                    None => unique_ret = Some(rc),
                                                    Some(prev) if prev == rc => {}
                                                    Some(_) => {
                                                        single_ret = false;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                        if single_ret
                                            && let Some(rc) = unique_ret
                                            && rc != 0
                                            && let Some(ClassOrigin::Result(c_op_idx)) =
                                                callee_classes.origin(rc)
                                        {
                                            let c_op = &callee.plan.operations[c_op_idx];
                                            match c_op.step {
                                                Step::Construct { .. } => {
                                                    callee_class_to_vobj.insert(rc, rvt.clone());
                                                    callee_vconstructs.insert(c_op.pc, 0);
                                                }
                                                Step::Call { .. } => {
                                                    callee_class_to_vobj.insert(rc, rvt.clone());
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                    let empty_op_states = FxHashMap::default();
                                    let callee_vctx = VirtualTypeContext {
                                        classes: &callee_classes,
                                        class_to_vobj: &callee_class_to_vobj,
                                        virtual_constructs: &callee_vconstructs,
                                        virtual_deferred_constructs: &empty_deferred,
                                        copy_edges: &empty_copies,
                                        virtual_op_states: &empty_op_states,
                                        field_types: &mut dummy_fields,
                                        forced_f64: &empty_forced,
                                    };
                                    let dummy_entries = vec![
                                        [KnownType::Any; VALUE_LOCATIONS];
                                        callee.plan.operations.len()
                                    ];
                                    callee.plan.compute_float_demanded(
                                        callee,
                                        callee_selected,
                                        &dummy_entries,
                                        FloatDemandHint {
                                            return_float: ret_float,
                                            return_vfields_float: ret_vfields_float,
                                        },
                                        None,
                                        Some(&callee_vctx),
                                        depth + 1,
                                    )
                                });
                                for (&(vid, slot_idx), &d) in &sub.vfield_demands {
                                    let entry = vfield_demands.entry((vid, slot_idx)).or_default();
                                    let merged = entry.merge(d);
                                    if merged != *entry {
                                        *entry = merged;
                                        changed = true;
                                    }
                                }
                                let arg_offset = usize::from(site.fn_call.is_some());
                                for i in 0..argc {
                                    let d = if i >= arg_offset {
                                        sub.arg_demands
                                            .get(i - arg_offset)
                                            .copied()
                                            .unwrap_or(FloatDemand::Blocked)
                                    } else {
                                        FloatDemand::Blocked
                                    };
                                    state[MAX_REGISTERS + first + 2 + i] = if d == FloatDemand::None
                                    {
                                        FloatDemand::Blocked
                                    } else {
                                        d
                                    };
                                }
                            } else {
                                for i in 0..argc {
                                    state[MAX_REGISTERS + first + 2 + i] = FloatDemand::Blocked;
                                }
                            }
                        } else {
                            for i in 0..argc {
                                state[MAX_REGISTERS + first + 2 + i] = FloatDemand::Blocked;
                            }
                        }
                    }
                    Step::Construct(argc) => {
                        let first = op.depth - argc - 2;
                        for slot in first..MAX_OPERANDS {
                            state[MAX_REGISTERS + slot] = FloatDemand::None;
                        }
                        state[ACCUMULATOR_LOCATION] = FloatDemand::None;
                        state[MAX_REGISTERS + first] = FloatDemand::Blocked;
                        state[MAX_REGISTERS + first + 1] = FloatDemand::Blocked;
                        let mut applied = false;
                        if depth < 3
                            && let Some(vc) = vctx
                            && vc.virtual_constructs.contains_key(&op.pc)
                            && let Some(vt) = vc.class_to_vobj.get(&vc.classes.result(index, 0))
                            && !vt.growing
                            && let Some(ConstructSite::Ordinary(site)) =
                                selected.constructs.get(&op.pc)
                            && let Call::Inline(ref ctor_fn, ref ctor_selected) = site.target
                            && let Some(ref init) = ctor_fn.plan.final_shape_init
                        {
                            let slot_demands: Vec<FloatDemand> = init
                                .keys
                                .iter()
                                .map(|key| {
                                    vt.keys
                                        .iter()
                                        .position(|k| k == key)
                                        .and_then(|vslot| vfield_demands.get(&(vt.id, vslot)))
                                        .copied()
                                        .unwrap_or(FloatDemand::Blocked)
                                })
                                .collect();
                            if slot_demands.contains(&FloatDemand::Float) {
                                let ctor_args = ctor_arg_cache
                                    .entry((index, slot_demands.clone()))
                                    .or_insert_with(|| {
                                        let dummy_entries = vec![
                                            [KnownType::Any; VALUE_LOCATIONS];
                                            ctor_fn.plan.operations.len()
                                        ];
                                        ctor_fn
                                            .plan
                                            .compute_float_demanded(
                                                ctor_fn,
                                                ctor_selected,
                                                &dummy_entries,
                                                FloatDemandHint::default(),
                                                Some((&init.pc_to_slot, &slot_demands)),
                                                None,
                                                depth + 1,
                                            )
                                            .arg_demands
                                    });
                                for i in 0..argc {
                                    let d =
                                        ctor_args.get(i).copied().unwrap_or(FloatDemand::Blocked);
                                    state[MAX_REGISTERS + first + 2 + i] = if d == FloatDemand::None
                                    {
                                        FloatDemand::Blocked
                                    } else {
                                        d
                                    };
                                }
                                applied = true;
                            }
                        }
                        if !applied {
                            for i in 0..argc {
                                state[MAX_REGISTERS + first + 2 + i] = FloatDemand::Blocked;
                            }
                        }
                    }
                    _ => {
                        let mut writes = op.writes;
                        while writes != 0 {
                            let loc = writes.trailing_zeros() as usize;
                            writes &= writes - 1;
                            state[loc] = FloatDemand::None;
                        }
                        let mut reads = op.reads;
                        while reads != 0 {
                            let loc = reads.trailing_zeros() as usize;
                            reads &= reads - 1;
                            state[loc] = FloatDemand::Blocked;
                        }
                    }
                }

                if state != in_states[index] {
                    in_states[index] = state;
                    changed = true;
                }
            }

            if !changed {
                break;
            }
        }

        FloatDemandState {
            ops: ops_demanded,
            call_float_return,
            call_return_vfields_float,
            vfield_demands,
            arg_demands,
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
        bool,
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

/// Numeric element type for `DataView.prototype.get*` / `set*` intrinsics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum DataViewKind {
    Int8 = 0,
    Uint8 = 1,
    Int16 = 2,
    Uint16 = 3,
    Int32 = 4,
    Uint32 = 5,
    Float32 = 6,
    Float64 = 7,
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
    MathImul,
    ArrayPush,
    ArrayPop,
    ArraySlice(usize),
    ArraySplice(usize),
    ArrayJoin(usize),
    StringCharCodeAt,
    StringCharAt,
    StringIndexOf(usize),
    StringSlice(usize),
    StringSplit(usize),
    String,
    Number,
    MapGet(usize),
    MapHas(usize),
    MapSet(usize),
    SetHas(usize),
    SetAdd(usize),
    WeakMapGet(usize),
    WeakMapHas(usize),
    WeakMapSet(usize),
    DataViewGet(DataViewKind, usize),
    DataViewSet(DataViewKind, usize),
    ObjectKeys,
    ObjectAssign(usize),
}

impl Intrinsic {
    /// The built-in that a callee is, when it takes `arguments` arguments.
    pub(super) fn of(callee: &JsValue, arguments: usize) -> Option<Self> {
        use crate::builtins::{
            array::Array, dataview::DataView, map::Map, math::Math, number::Number,
            object::OrdinaryObject, set::Set, string::String as JsStringBuiltin, weak_map::WeakMap,
        };
        let object = callee.as_object_borrowed()?;
        let native = object.downcast_ref::<NativeFunctionObject>()?;
        let candidates: &[(NativeFunctionPointer, Self)] = &[
            (Math::sqrt, Self::Sqrt),
            (Math::floor, Self::Floor),
            (Math::ceil, Self::Ceil),
            (Math::trunc, Self::Trunc),
            (Math::abs, Self::Abs),
            (Math::min, Self::Min),
            (Math::max, Self::Max),
            (Math::random, Self::MathRandom),
            (Math::pow, Self::MathPow),
            (Math::imul, Self::MathImul),
            (Array::push, Self::ArrayPush),
            (Array::pop, Self::ArrayPop),
            (Array::slice, Self::ArraySlice(arguments)),
            (Array::splice, Self::ArraySplice(arguments)),
            (Array::join, Self::ArrayJoin(arguments)),
            (JsStringBuiltin::char_code_at, Self::StringCharCodeAt),
            (JsStringBuiltin::char_at, Self::StringCharAt),
            (JsStringBuiltin::index_of, Self::StringIndexOf(arguments)),
            (JsStringBuiltin::slice, Self::StringSlice(arguments)),
            (JsStringBuiltin::split, Self::StringSplit(arguments)),
            (
                <JsStringBuiltin as BuiltInConstructor>::constructor,
                Self::String,
            ),
            (<Number as BuiltInConstructor>::constructor, Self::Number),
            (Map::get, Self::MapGet(arguments)),
            (Map::has, Self::MapHas(arguments)),
            (Map::set, Self::MapSet(arguments)),
            (Set::has, Self::SetHas(arguments)),
            (Set::add, Self::SetAdd(arguments)),
            (WeakMap::get, Self::WeakMapGet(arguments)),
            (WeakMap::has, Self::WeakMapHas(arguments)),
            (WeakMap::set, Self::WeakMapSet(arguments)),
            (
                DataView::get_int8,
                Self::DataViewGet(DataViewKind::Int8, arguments),
            ),
            (
                DataView::get_uint8,
                Self::DataViewGet(DataViewKind::Uint8, arguments),
            ),
            (
                DataView::get_int16,
                Self::DataViewGet(DataViewKind::Int16, arguments),
            ),
            (
                DataView::get_uint16,
                Self::DataViewGet(DataViewKind::Uint16, arguments),
            ),
            (
                DataView::get_int32,
                Self::DataViewGet(DataViewKind::Int32, arguments),
            ),
            (
                DataView::get_uint32,
                Self::DataViewGet(DataViewKind::Uint32, arguments),
            ),
            (
                DataView::get_float32,
                Self::DataViewGet(DataViewKind::Float32, arguments),
            ),
            (
                DataView::get_float64,
                Self::DataViewGet(DataViewKind::Float64, arguments),
            ),
            (
                DataView::set_int8,
                Self::DataViewSet(DataViewKind::Int8, arguments),
            ),
            (
                DataView::set_uint8,
                Self::DataViewSet(DataViewKind::Uint8, arguments),
            ),
            (
                DataView::set_int16,
                Self::DataViewSet(DataViewKind::Int16, arguments),
            ),
            (
                DataView::set_uint16,
                Self::DataViewSet(DataViewKind::Uint16, arguments),
            ),
            (
                DataView::set_int32,
                Self::DataViewSet(DataViewKind::Int32, arguments),
            ),
            (
                DataView::set_uint32,
                Self::DataViewSet(DataViewKind::Uint32, arguments),
            ),
            (
                DataView::set_float32,
                Self::DataViewSet(DataViewKind::Float32, arguments),
            ),
            (
                DataView::set_float64,
                Self::DataViewSet(DataViewKind::Float64, arguments),
            ),
            (OrdinaryObject::keys, Self::ObjectKeys),
            (OrdinaryObject::assign, Self::ObjectAssign(arguments)),
        ];
        let &(_, kind) = candidates
            .iter()
            .find(|(function, _)| native.f.is_pointer(*function))?;
        let valid_argc = match kind {
            Self::MapGet(a)
            | Self::MapHas(a)
            | Self::SetHas(a)
            | Self::SetAdd(a)
            | Self::WeakMapGet(a)
            | Self::WeakMapHas(a)
            | Self::ArrayJoin(a) => a <= 1,
            Self::MapSet(a) | Self::WeakMapSet(a) => a <= 2,
            Self::DataViewGet(_, a)
            | Self::StringIndexOf(a)
            | Self::StringSlice(a)
            | Self::StringSplit(a) => (1..=2).contains(&a),
            Self::DataViewSet(_, a) => (2..=3).contains(&a),
            Self::ObjectAssign(a) => (1..=8).contains(&a),
            _ => arguments == kind.arguments() && arguments <= 8,
        };
        valid_argc.then_some(kind)
    }

    pub(super) const fn arguments(self) -> usize {
        match self {
            Self::MathRandom | Self::ArrayPop => 0,
            Self::ArraySlice(argc)
            | Self::ArraySplice(argc)
            | Self::ArrayJoin(argc)
            | Self::StringIndexOf(argc)
            | Self::StringSlice(argc)
            | Self::StringSplit(argc)
            | Self::MapGet(argc)
            | Self::MapHas(argc)
            | Self::MapSet(argc)
            | Self::SetHas(argc)
            | Self::SetAdd(argc)
            | Self::WeakMapGet(argc)
            | Self::WeakMapHas(argc)
            | Self::WeakMapSet(argc)
            | Self::DataViewGet(_, argc)
            | Self::DataViewSet(_, argc)
            | Self::ObjectAssign(argc) => argc,
            Self::Min | Self::Max | Self::MathPow | Self::MathImul => 2,
            _ => 1,
        }
    }

    /// Whether executing this intrinsic may allocate GC-managed memory or
    /// strings that require GC-safe slot-cache invalidation.
    pub(super) const fn may_allocate_gc(self) -> bool {
        matches!(
            self,
            Self::String
                | Self::ArraySlice(_)
                | Self::ArraySplice(_)
                | Self::ArrayJoin(_)
                | Self::StringSlice(_)
                | Self::StringSplit(_)
                | Self::WeakMapSet(_)
                | Self::ObjectKeys
                | Self::ObjectAssign(_)
        )
    }

    /// Whether executing this intrinsic may mutate arbitrary ordinary object
    /// properties or shapes (requiring full shape/property clobbering).
    pub(super) const fn mutates_arbitrary_objects(self) -> bool {
        matches!(self, Self::ObjectAssign(_))
    }

    /// Whether executing this intrinsic may return a value aliasing an input
    /// object or container entry.
    pub(super) const fn result_may_alias(self) -> bool {
        matches!(
            self,
            Self::MapGet(_)
                | Self::MapSet(_)
                | Self::SetAdd(_)
                | Self::WeakMapGet(_)
                | Self::WeakMapSet(_)
                | Self::ObjectAssign(_)
        )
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
    #[unsafe_ignore_trace]
    inline_slots: usize,
    #[unsafe_ignore_trace]
    inline_alloc: Option<JitInlineTemplate<OrdinaryObject>>,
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
    inline_alloc: Option<JitInlineTemplate<OrdinaryObject>>,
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
    inline_slots: usize,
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
    inline_alloc: Option<JitInlineTemplate<OrdinaryObject>>,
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

pub(super) struct VirtualClosureSite {
    pub(super) id: u32,
    pub(super) fn_index: usize,
    pub(super) own_binding_index: Option<u32>,
    pub(super) has_tail_calls: bool,
    pub(super) has_sloppy_tail_calls: bool,
    pub(super) callee: Gc<Function>,
    pub(super) selected: Box<Selected>,
}

#[allow(clippy::struct_excessive_bools)]
pub(super) struct Selected {
    calls: FxHashMap<u32, CallSite>,
    boundary_calls: FxHashSet<u32>,
    pub(super) accessor_boundaries: FxHashSet<u32>,
    constructs: FxHashMap<u32, ConstructSite>,
    /// Calls that optimized code replaces by the built-in function that the
    /// site called, with the word of that function for the identity guard.
    intrinsics: FxHashMap<u32, (u64, Intrinsic)>,
    /// Non-escaping local closures invoked inline at their single entry `Step::Call` PC.
    pub(super) virtual_closures: FxHashMap<u32, VirtualClosureSite>,
    /// `Step::GetFunction` PCs elided for virtual closures (`get_pc -> vc_id`).
    pub(super) elided_get_functions: FxHashMap<u32, u32>,
    /// Own-binding store PCs writing a virtual closure into its dedicated binding (`pc -> vc_id`).
    pub(super) vclosure_binding_stores: FxHashMap<u32, u32>,
    /// `Step::Captured` / `CaptureCapturedLocator` PCs reading a virtual closure binding (`pc -> vc_id`).
    pub(super) vclosure_ref_loads: FxHashMap<u32, u32>,
    /// `Step::Call` PCs that tail-jump to an active virtual closure (`call_pc -> vc_id`).
    pub(super) vclosure_tail_calls: FxHashMap<u32, u32>,
    /// Per-operation abstract virtual closure reference states for cold deopt snapshots.
    pub(super) vclosure_abs_states: Option<Vec<VClosureAbsState>>,
    /// Extra frames a loop kernel can restore on top of this function.
    loop_call_frames: usize,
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
        if !self.materializes {
            return false;
        }
        let has_loop = plan
            .operations
            .iter()
            .any(|op| op.target.is_some_and(|t| t <= op.pc));
        let mut boundary_ops = plan.operations.iter().enumerate().filter(|(i, op)| {
            plan.can_return[*i]
                && match op.step {
                    Step::Construct(_) => !self.constructs.contains_key(&op.pc),
                    Step::Call(_) => {
                        self.boundary_calls.contains(&op.pc)
                            || self.calls.get(&op.pc).is_some_and(|site| site.boundary)
                    }
                    Step::Load(..) | Step::Store(..) => self.accessor_boundaries.contains(&op.pc),
                    _ => false,
                }
        });
        if has_loop {
            boundary_ops.next().is_some()
        } else {
            boundary_ops.nth(1).is_some()
        }
    }

    fn stays_lazy(&self, function: &Function) -> bool {
        if self.materializes
            || !self.boundary_calls.is_empty()
            || !self.accessor_boundaries.is_empty()
            || self.calls.values().any(|site| {
                site.boundary
                    || site
                        .targets
                        .iter()
                        .any(|target| matches!(target, Call::NativeVmFrame(..)))
            })
        {
            return false;
        }
        for (idx, op) in function.plan.operations.iter().enumerate() {
            if !function.plan.can_return[idx] {
                continue;
            }
            match op.step {
                Step::GetFunction(..) if !self.elided_get_functions.contains_key(&op.pc) => {
                    return false;
                }
                Step::Construct(_) if !self.constructs.contains_key(&op.pc) => {
                    return false;
                }
                _ => {}
            }
        }
        true
    }

    fn has_self_recursive_vclosure(&self) -> bool {
        if self
            .virtual_closures
            .values()
            .any(|site| site.selected.has_self_recursion)
        {
            return true;
        }
        self.calls.values().any(|site| {
            site.targets.iter().any(|target| {
                matches!(target, Call::Inline(_, sub) if sub.has_self_recursive_vclosure())
            })
        })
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
                        let same_realm = val
                            .as_object_borrowed()
                            .and_then(|object| {
                                object
                                    .downcast_ref::<NativeFunctionObject>()
                                    .map(|native| native.realm.as_ref() == Some(&function.realm))
                            })
                            .unwrap_or(false);
                        if same_realm && tier.intrinsics.len() < super::MAX_SITES {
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
                    let extended = if is_fn_call {
                        callee.plan.fn_call_inlineable() && targets.len() == 1
                    } else {
                        extended_inline_candidate(
                            tier,
                            function,
                            callee,
                            targets.len(),
                            loop_root,
                            depth,
                        )
                    };
                    let inlineable = (!is_fn_call || callee.plan.fn_call_inlineable())
                        && tier.can_inline_callee(candidate);
                    let extra_inlineable = !inlineable
                        && extended
                        && !tier.has_unresolved_construct(callee)
                        && !tier.has_boundary_call(callee)
                        && !candidate.target.materializes.get()
                        && !candidate
                            .artifact
                            .as_ref()
                            .is_some_and(|artifact| artifact.may_materialize());
                    let max_depth = callee.plan.call_inline_depth(loop_root, is_fn_call);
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
    if depth < 4
        && !function.plan.local_closures.is_empty()
        && (!function.plan.needs_vm_frame || function.plan.lazy_vm_env)
        && !function.plan.has_virtual_arguments
    {
        for cand in &function.plan.local_closures {
            let child_code = function.code().constant_function(cand.fn_index);
            let child_code = child_code
                .lazy_compiled
                .get()
                .cloned()
                .unwrap_or(child_code);
            let child_key = Key {
                code: child_code.debug_id,
                realm: function.key.realm,
                arguments: cand.entry_argc,
            };
            if visited.contains(&child_key) {
                continue;
            }
            let Some(Some(candidate)) = tier.functions.get(&child_key) else {
                continue;
            };
            let child = &candidate.function;
            if (child.plan.needs_vm_frame && !child.plan.lazy_vm_env)
                || child.plan.has_virtual_arguments
                || !child.same_origin(&function.realm, function.runnable.as_ref())
            {
                continue;
            }
            visited.push(child_key);
            collect_dependencies(
                tier,
                child,
                true,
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

/// Dependency discovery and selection must allow the same candidates.
/// Function.prototype.call dispatch guards the builtin identity and shifts
/// the receiver and arguments before entering the ordinary inline body.
fn extended_inline_candidate(
    tier: &Tier,
    _parent: &Function,
    callee: &Function,
    targets: usize,
    loop_root: bool,
    depth: usize,
) -> bool {
    match targets {
        1 => {
            (if loop_root {
                callee.plan.loop_root_mono_inlineable()
            } else {
                callee.plan.mono_inlineable()
            }) || constructs_final_shape_init(tier, callee)
        }
        2..=4 if depth < 2 => {
            if loop_root {
                callee.plan.loop_root_poly_inlineable()
                    || (targets == 2 && loop_root_poly_ctor_inlineable(tier, callee))
            } else {
                callee.plan.poly_inlineable()
                    || (callee.plan.shape_preserving_poly_inlineable()
                        && tier
                            .functions
                            .get(&callee.key)
                            .and_then(|e| e.as_ref())
                            .and_then(|e| e.artifact.as_ref())
                            .is_some_and(|a| a.preserves_shapes))
            }
        }
        _ => false,
    }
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
    } else if has_virtual_call || !function.plan.local_closures.is_empty() {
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

pub(super) fn is_speculative_length_i32(
    allow_speculate_ic: bool,
    ic_fallback_sites: &FxHashSet<(u64, u32)>,
    function: &Function,
    pc: u32,
    index: usize,
) -> bool {
    allow_speculate_ic
        && !ic_fallback_sites.contains(&(function.code().debug_id, pc))
        && function.code().ic.get(index).is_none_or(|ic| {
            !ic.megamorphic.get()
                && !ic.has_observed_inherited()
                && ic.native_own_snapshots().is_empty()
                && ic.native_inherited_slots().is_empty()
        })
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
    if !selected.accessor_boundaries.is_empty()
        && site
            .operation_pcs()
            .any(|pc| selected.accessor_boundaries.contains(&pc))
    {
        return true;
    }
    site.has_js_calls()
        && site.call_pcs().any(|pc| {
            if let Some(c) = selected.calls.get(&pc) {
                !c.targets.is_empty()
                    && c.targets.iter().all(|t| match t {
                        // Keep direct calls to functions with their own loop kernels
                        // when the caller has no indexed accesses to optimize.
                        Call::Native(callee, ..)
                            if !callee.plan.loops.is_empty() && !site.has_indexed_access() =>
                        {
                            true
                        }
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
                Step::DefineOwnProperty(..) if function.plan.literal_slots.contains_key(&op.pc) => {
                    // Writes directly into a freshly allocated, unescaped object literal's slot.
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
                Step::StoreGlobal(_, _, None)
                | Step::StoreCapturedGlobal(_, BindingRef::Declarative { .. }) => {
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
                        if kind.mutates_arbitrary_objects() {
                            return false;
                        }
                        if matches!(
                            kind,
                            Intrinsic::ArrayPush | Intrinsic::ArrayPop | Intrinsic::ArraySplice(_)
                        ) {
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

#[derive(Clone, Copy)]
struct ActiveVirtualClosure {
    id: u32,
    scope_stack_idx: u32,
    binding_index: u32,
    argc: usize,
    tail_reachable: bool,
}

struct VClosureFrameAnalysis {
    states: Vec<VClosureAbsState>,
    binding_stores: FxHashMap<u32, u32>,
    ref_loads: FxHashMap<u32, u32>,
    tail_calls: FxHashMap<u32, u32>,
    sloppy_tail_targets: FxHashSet<u32>,
}

/// Verifies all references to active ancestor virtual closures and own local
/// virtual closures within `function`, rejecting any escape, mutation of an
/// ancestor closure binding, or non-tail/mismatched call to an ancestor closure.
fn compute_vclosure_frame_analysis(
    function: &Function,
    active_vclosures: &[ActiveVirtualClosure],
    own_vclosures: &[(u32, LocalClosureCandidate)],
) -> Option<VClosureFrameAnalysis> {
    let code = function.code();
    let ops = &function.plan.operations;
    let len = ops.len();

    let mut get_pc_to_id: FxHashMap<u32, u32> = FxHashMap::default();
    let mut own_entry_pcs: FxHashMap<u32, (u32, usize)> = FxHashMap::default();
    let mut binding_map: FxHashMap<(u32, u32), (u32, bool)> = FxHashMap::default();
    for avc in active_vclosures {
        binding_map.insert((avc.scope_stack_idx, avc.binding_index), (avc.id, false));
    }
    for &(vc_id, cand) in own_vclosures {
        get_pc_to_id.insert(cand.get_pc, vc_id);
        own_entry_pcs.insert(cand.entry_call_pc, (vc_id, cand.entry_argc));
        if let Some(bidx) = cand.own_binding_index {
            let own_scope = function.plan.own_scope_stack_idx?;
            binding_map.insert((own_scope, bidx), (vc_id, true));
        }
    }

    let lookup_binding = |binding: usize| -> Option<(u32, bool)> {
        let locator = code.bindings.get(binding)?;
        let BindingLocatorScope::Stack(scope_idx) = locator.scope() else {
            return None;
        };
        binding_map
            .get(&(scope_idx, locator.binding_index()))
            .copied()
    };

    let mut states = vec![VClosureAbsState::bot(); len];
    let mut in_work = vec![false; len];
    let mut work = Vec::new();
    if len > 0 {
        states[0] = VClosureAbsState::other();
        in_work[0] = true;
        work.push(0usize);
    }

    let mut binding_stores = FxHashMap::default();
    let mut ref_loads = FxHashMap::default();
    let mut tail_calls = FxHashMap::default();
    let mut sloppy_tail_targets = FxHashSet::default();
    let index_of = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).ok();

    while let Some(op_index) = work.pop() {
        in_work[op_index] = false;
        let op = &ops[op_index];
        let mut next = states[op_index].clone();
        match op.step {
            Step::GetFunction(dst, _) => {
                next.regs[usize::from(dst)] = get_pc_to_id
                    .get(&op.pc)
                    .map_or(VClosureAbs::Other, |&id| VClosureAbs::Definite(id));
            }
            Step::Primitive(Primitive::Move(dst, src)) => {
                next.regs[usize::from(dst)] = next.regs[usize::from(src)];
            }
            Step::Accumulator(src) => {
                next.acc = next.regs[usize::from(src)];
            }
            Step::FromAccumulator(dst) => {
                next.regs[usize::from(dst)] = next.acc;
            }
            Step::Push(src) => {
                next.ops[op.depth] = next.regs[usize::from(src)];
            }
            Step::Pop(Some(dst)) => {
                next.regs[usize::from(dst)] = next.ops[op.depth - 1];
                next.ops[op.depth - 1] = VClosureAbs::Other;
            }
            Step::Pop(None) => {
                next.ops[op.depth - 1] = VClosureAbs::Other;
            }
            Step::DefVar(b) => {
                if let Some((_, is_own)) = lookup_binding(b)
                    && !is_own
                {
                    return None;
                }
            }
            Step::Interpret => {}
            Step::StoreCaptured(src, b) | Step::PutLexical(src, b) => {
                let val = next.regs[usize::from(src)];
                if let Some((vc_id, is_own)) = lookup_binding(b) {
                    if !is_own || val.closure_id() != Some(vc_id) {
                        return None;
                    }
                    binding_stores.insert(op.pc, vc_id);
                } else if val.closure_id().is_some() {
                    return None;
                }
            }
            Step::DefInitVar(src, b) => {
                let val = next.regs[usize::from(src)];
                if let Some((vc_id, is_own)) = lookup_binding(b) {
                    if !is_own {
                        return None;
                    }
                    if val.closure_id() == Some(vc_id) {
                        binding_stores.insert(op.pc, vc_id);
                    } else if val.closure_id().is_some() {
                        return None;
                    }
                } else if val.closure_id().is_some() {
                    return None;
                }
            }
            Step::StoreCapturedGlobal(src, BindingRef::Captured { binding_index }) => {
                let b = binding_index as usize;
                let val = next.regs[usize::from(src)];
                if let Some((vc_id, is_own)) = lookup_binding(b) {
                    if !is_own || val.closure_id() != Some(vc_id) {
                        return None;
                    }
                    binding_stores.insert(op.pc, vc_id);
                } else if val.closure_id().is_some() {
                    return None;
                }
            }
            Step::Captured(dst, b) | Step::CaptureCapturedLocator(Some(dst), b) => {
                if let Some((vc_id, is_own)) = lookup_binding(b) {
                    ref_loads.insert(op.pc, vc_id);
                    next.regs[usize::from(dst)] = if is_own {
                        VClosureAbs::Maybe(vc_id)
                    } else {
                        VClosureAbs::Definite(vc_id)
                    };
                } else {
                    next.regs[usize::from(dst)] = VClosureAbs::Other;
                }
            }
            Step::Call(argc) => {
                let first = op.depth - argc - 2;
                if next.ops[first].closure_id().is_some()
                    || next.ops[(first + 2)..op.depth]
                        .iter()
                        .any(|slot| slot.closure_id().is_some())
                {
                    return None;
                }
                let callee_abs = next.ops[first + 1];
                if callee_abs == VClosureAbs::Top {
                    return None;
                }
                if let Some(vc_id) = callee_abs.closure_id() {
                    if let Some(&(expected_id, expected_argc)) = own_entry_pcs.get(&op.pc) {
                        if vc_id != expected_id || argc != expected_argc {
                            return None;
                        }
                    } else {
                        let avc = active_vclosures.iter().find(|a| a.id == vc_id)?;
                        if argc != avc.argc
                            || !avc.tail_reachable
                            || !is_tail_return_after_call(ops, op_index)
                        {
                            return None;
                        }
                        tail_calls.insert(op.pc, vc_id);
                        if !op.is_tail_call {
                            sloppy_tail_targets.insert(vc_id);
                        }
                    }
                }
                next.ops[first..op.depth].fill(VClosureAbs::Other);
                next.acc = VClosureAbs::Other;
            }
            Step::Construct(argc) => {
                let first = op.depth - argc - 2;
                for slot in &mut next.ops[first..op.depth] {
                    if slot.closure_id().is_some() {
                        return None;
                    }
                    *slot = VClosureAbs::Other;
                }
                next.acc = VClosureAbs::Other;
            }
            Step::Return | Step::CheckReturn => {
                if next.acc.closure_id().is_some() {
                    return None;
                }
            }
            _ => {
                let mut reads = op.reads;
                while reads != 0 {
                    let reg = reads.trailing_zeros() as usize;
                    reads &= reads - 1;
                    if reg < MAX_REGISTERS && next.regs[reg].closure_id().is_some() {
                        return None;
                    }
                }
                let mut writes = op.writes;
                while writes != 0 {
                    let reg = writes.trailing_zeros() as usize;
                    writes &= writes - 1;
                    if reg < MAX_REGISTERS {
                        next.regs[reg] = VClosureAbs::Other;
                    }
                }
            }
        }

        let fallthrough = op.step.falls_through().then_some(op.next);
        for succ_pc in op.target.into_iter().chain(fallthrough) {
            let Some(succ_idx) = index_of(succ_pc) else {
                continue;
            };
            let succ_op = &ops[succ_idx];
            let mut changed = false;
            for reg in 0..MAX_REGISTERS {
                let incoming = if succ_op.live & (1_u64 << reg) != 0 {
                    next.regs[reg]
                } else {
                    VClosureAbs::Other
                };
                let (joined, e1, e2) = states[succ_idx].regs[reg].join(incoming);
                if e1.is_some() || e2.is_some() {
                    return None;
                }
                if joined != states[succ_idx].regs[reg] {
                    states[succ_idx].regs[reg] = joined;
                    changed = true;
                }
            }
            for slot in 0..succ_op.depth {
                let (joined, e1, e2) = states[succ_idx].ops[slot].join(next.ops[slot]);
                if e1.is_some() || e2.is_some() {
                    return None;
                }
                if joined != states[succ_idx].ops[slot] {
                    states[succ_idx].ops[slot] = joined;
                    changed = true;
                }
            }
            let (joined_acc, e1, e2) = states[succ_idx].acc.join(next.acc);
            if e1.is_some() || e2.is_some() {
                return None;
            }
            if joined_acc != states[succ_idx].acc {
                states[succ_idx].acc = joined_acc;
                changed = true;
            }
            if changed && !in_work[succ_idx] {
                in_work[succ_idx] = true;
                work.push(succ_idx);
            }
        }
    }

    Some(VClosureFrameAnalysis {
        states,
        binding_stores,
        ref_loads,
        tail_calls,
        sloppy_tail_targets,
    })
}

pub(super) fn select(tier: &Tier, function: &Gc<Function>, compiling: &[Key]) -> Option<Selected> {
    let mut ancestors = vec![function.key];
    let loop_root = is_poly_pure_loop_root(tier, function);
    let mut budget = inline_budget(tier, function, loop_root);
    let mut next_vc_id = 0_u32;
    let mut used_tail_targets = FxHashMap::default();
    if let Some(selected) = choose(
        tier,
        function.key,
        function,
        compiling,
        loop_root,
        true,
        &[],
        &mut next_vc_id,
        &mut used_tail_targets,
        &mut ancestors,
        &mut budget,
    ) && !(selected.materializes && selected.has_self_recursive_vclosure())
    {
        return Some(selected);
    }
    if !function.plan.local_closures.is_empty() {
        ancestors.clear();
        ancestors.push(function.key);
        budget = inline_budget(tier, function, loop_root);
        next_vc_id = 0;
        used_tail_targets.clear();
        return choose(
            tier,
            function.key,
            function,
            compiling,
            loop_root,
            false,
            &[],
            &mut next_vc_id,
            &mut used_tail_targets,
            &mut ancestors,
            &mut budget,
        );
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn choose(
    tier: &Tier,
    root: Key,
    function: &Function,
    compiling: &[Key],
    loop_root: bool,
    allow_vclosures: bool,
    active_vclosures: &[ActiveVirtualClosure],
    next_vc_id: &mut u32,
    used_tail_targets: &mut FxHashMap<u32, bool>,
    ancestors: &mut Vec<Key>,
    budget: &mut usize,
) -> Option<Selected> {
    type ResolvedConstruct = (ConstructSite, usize, usize, usize, bool, bool, bool, bool);
    *budget = budget.checked_sub(function.plan.operations.len())?;
    let registers = function.code().register_count as usize;
    let can_host_vclosures = allow_vclosures
        && !function.plan.local_closures.is_empty()
        && (!function.plan.needs_vm_frame || function.plan.lazy_vm_env)
        && !function.plan.has_virtual_arguments
        && active_vclosures.len() < 4
        && function
            .plan
            .operations
            .iter()
            .enumerate()
            .all(|(idx, op)| {
                !function.plan.can_return[idx]
                    || !matches!(op.step, Step::GetFunction(..))
                    || function
                        .plan
                        .local_closures
                        .iter()
                        .any(|c| c.get_pc == op.pc)
            });
    let mut own_vclosures: Vec<(u32, LocalClosureCandidate)> = Vec::new();
    if can_host_vclosures {
        for &cand in &function.plan.local_closures {
            let id = *next_vc_id;
            *next_vc_id += 1;
            own_vclosures.push((id, cand));
        }
    }
    let vclosure_analysis = if !active_vclosures.is_empty() || !own_vclosures.is_empty() {
        Some(compute_vclosure_frame_analysis(
            function,
            active_vclosures,
            &own_vclosures,
        )?)
    } else {
        None
    };
    let (vclosure_binding_stores, vclosure_ref_loads, vclosure_tail_calls, vclosure_abs_states) =
        if let Some(analysis) = vclosure_analysis {
            for &vc_id in analysis.tail_calls.values() {
                let entry = used_tail_targets.entry(vc_id).or_insert(false);
                if analysis.sloppy_tail_targets.contains(&vc_id) {
                    *entry = true;
                }
            }
            (
                analysis.binding_stores,
                analysis.ref_loads,
                analysis.tail_calls,
                Some(analysis.states),
            )
        } else {
            (
                FxHashMap::default(),
                FxHashMap::default(),
                FxHashMap::default(),
                None,
            )
        };
    let mut selected = Selected {
        calls: FxHashMap::default(),
        boundary_calls: FxHashSet::default(),
        accessor_boundaries: FxHashSet::default(),
        constructs: FxHashMap::default(),
        intrinsics: FxHashMap::default(),
        virtual_closures: FxHashMap::default(),
        elided_get_functions: FxHashMap::default(),
        vclosure_binding_stores,
        vclosure_ref_loads,
        vclosure_tail_calls,
        vclosure_abs_states,
        loop_call_frames: 0,
        depth: 1,
        stack: registers + function.plan.stack,
        frame_stack: function.frame_stack(),
        recursive: false,
        has_self_recursion: false,
        materializes: function.plan.needs_vm_frame && !function.plan.lazy_vm_env,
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
        selected.loop_call_frames = super::loops::MAX_CALL_FRAMES;
        selected.depth += selected.loop_call_frames;
        selected.stack += selected.loop_call_frames * MAX_FRAME_STACK;
        selected.frame_stack = selected.frame_stack.max(MAX_FRAME_STACK);
    }
    let mut all_constructs_pure = true;
    let mut preserves_shapes = !function.plan.needs_vm_frame;
    let mut preserves_shapes_as_staged_ctor =
        function.plan.final_shape_init.is_some() && preserves_shapes;
    let mut stable_shape_preservation = preserves_shapes;
    let mut stable_shape_preservation_as_staged_ctor = preserves_shapes_as_staged_ctor;
    let mut may_allocate_gc = function.plan.needs_vm_frame;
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
                            false,
                            &[],
                            next_vc_id,
                            used_tail_targets,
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
                                false,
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
                                false,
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
                    may_allocate_gc = true;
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
                    let boundary = op.iter_depth == 0
                        && (tier
                            .boundary_calls
                            .contains(&(function.code().debug_id, op.pc))
                            || matches!(
                                tier.construct_sites.get(&(function.code().debug_id, op.pc)),
                                Some(ConstructFeedback::Polymorphic)
                            ));
                    if boundary {
                        may_allocate_gc = true;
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
                if selected.vclosure_tail_calls.contains_key(&op.pc) {
                    selected.recursive = true;
                    may_allocate_gc = true;
                    preserves_shapes = false;
                    preserves_shapes_as_staged_ctor = false;
                    stable_shape_preservation = false;
                    stable_shape_preservation_as_staged_ctor = false;
                    written_globals = WrittenGlobals::All;
                    written_properties = WrittenProperties::All;
                    written_properties_as_staged_ctor = WrittenProperties::All;
                    written_captured = WrittenProperties::All;
                    continue;
                }
                if let Some(&(vc_id, cand)) = own_vclosures
                    .iter()
                    .find(|&&(_, cand)| cand.entry_call_pc == op.pc)
                {
                    if cand.entry_argc != argc {
                        return None;
                    }
                    let child_code = function.code().constant_function(cand.fn_index);
                    let child_code = child_code
                        .lazy_compiled
                        .get()
                        .cloned()
                        .unwrap_or(child_code);
                    let child_key = Key {
                        code: child_code.debug_id,
                        realm: function.key.realm,
                        arguments: cand.entry_argc,
                    };
                    // A virtual closure is inlined directly from `candidate.function`
                    // and never reads `child_key`'s standalone compiled artifact, so
                    // `compiling.contains(&child_key)` must not block virtualization
                    // when an inner closure compiles first and pulls its recursive
                    // enclosing host into `compiling` as a dependency.
                    if child_key == root
                        || ancestors.iter().any(|ancestor| {
                            ancestor.code == child_key.code && ancestor.realm == child_key.realm
                        })
                    {
                        return None;
                    }
                    let candidate = tier.functions.get(&child_key)?.as_ref()?;
                    let child = &candidate.function;
                    if (child.plan.needs_vm_frame && !child.plan.lazy_vm_env)
                        || child.plan.has_virtual_arguments
                        || !child.same_origin(&function.realm, function.runnable.as_ref())
                    {
                        return None;
                    }
                    let mut next_active =
                        Vec::with_capacity(active_vclosures.len() + own_vclosures.len());
                    for avc in active_vclosures {
                        next_active.push(ActiveVirtualClosure {
                            tail_reachable: avc.tail_reachable && cand.entry_is_tail,
                            ..*avc
                        });
                    }
                    if let Some(own_scope) = function.plan.own_scope_stack_idx {
                        for &(other_id, other_cand) in &own_vclosures {
                            if let Some(bidx) = other_cand.own_binding_index {
                                next_active.push(ActiveVirtualClosure {
                                    id: other_id,
                                    scope_stack_idx: own_scope,
                                    binding_index: bidx,
                                    argc: other_cand.entry_argc,
                                    tail_reachable: other_id == vc_id,
                                });
                            }
                        }
                    }
                    ancestors.push(child_key);
                    let child_sel = choose(
                        tier,
                        root,
                        child,
                        compiling,
                        loop_root,
                        true,
                        &next_active,
                        next_vc_id,
                        used_tail_targets,
                        ancestors,
                        budget,
                    );
                    ancestors.pop();
                    let child_sel = child_sel?;
                    if !child_sel.stays_lazy(child)
                        || (!child_sel.recursive && child_sel.depth >= MAX_FRAMES)
                    {
                        return None;
                    }
                    let has_tail_calls = used_tail_targets.contains_key(&vc_id);
                    let has_sloppy_tail_calls =
                        used_tail_targets.get(&vc_id).copied().unwrap_or(false);
                    selected.depth = selected.depth.max(1 + child_sel.depth);
                    selected.stack = selected.stack.max(registers + op.depth + child_sel.stack);
                    selected.frame_stack = selected.frame_stack.max(child_sel.frame_stack);
                    selected.recursive |= child_sel.recursive || has_tail_calls;
                    selected.has_self_recursion |= child_sel.has_self_recursion;
                    preserves_shapes &= child_sel.preserves_shapes;
                    preserves_shapes_as_staged_ctor &= child_sel.preserves_shapes;
                    stable_shape_preservation &= child_sel.stable_shape_preservation;
                    stable_shape_preservation_as_staged_ctor &= child_sel.stable_shape_preservation;
                    may_allocate_gc |= child_sel.may_allocate_gc || has_tail_calls;
                    written_globals.union_with(&child_sel.written_globals);
                    written_properties.union_with(&child_sel.written_properties);
                    written_properties_as_staged_ctor.union_with(&child_sel.written_properties);
                    written_captured.union_with(&child_sel.written_captured);
                    selected.elided_get_functions.insert(cand.get_pc, vc_id);
                    selected.virtual_closures.insert(
                        op.pc,
                        VirtualClosureSite {
                            id: vc_id,
                            fn_index: cand.fn_index,
                            own_binding_index: cand.own_binding_index,
                            has_tail_calls,
                            has_sloppy_tail_calls,
                            callee: Gc::clone(child),
                            selected: Box::new(child_sel),
                        },
                    );
                    continue;
                }
                if let Some((callee, kind)) =
                    tier.intrinsics.get(&(function.code().debug_id, op.pc))
                    && kind.arguments() == argc
                {
                    if kind.mutates_arbitrary_objects() {
                        preserves_shapes = false;
                        preserves_shapes_as_staged_ctor = false;
                        stable_shape_preservation = false;
                        stable_shape_preservation_as_staged_ctor = false;
                        written_properties = WrittenProperties::All;
                        written_properties_as_staged_ctor = WrittenProperties::All;
                    } else if matches!(
                        kind,
                        Intrinsic::ArrayPush | Intrinsic::ArrayPop | Intrinsic::ArraySplice(_)
                    ) {
                        let length = StaticJsStrings::LENGTH;
                        written_properties.insert(&length);
                        written_properties_as_staged_ctor.insert(&length);
                    }
                    if kind.may_allocate_gc() {
                        may_allocate_gc = true;
                    }
                    selected.depth = selected.depth.max(2);
                    selected
                        .intrinsics
                        .insert(op.pc, (callee.jit_bits(), *kind));
                    continue;
                }
                let mut boundary = op.iter_depth == 0
                    && tier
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
                    if boundary {
                        may_allocate_gc = true;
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
                    if callee.prefers_indexed_scan(tier.backend_id)
                        || (callee.plan.needs_vm_frame && !callee.plan.lazy_vm_env)
                    {
                        if op.iter_depth > 0 {
                            continue;
                        }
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
                        // A second expansion is useful for tiny arithmetic
                        // recurrences. Keep the normal inline budget, stack
                        // accounting and exit snapshots for every frame.
                        let tiny_self = callee.plan.bytecodes <= MAX_MONO_INLINE_BYTECODES
                            && callee.plan.operations.iter().all(|op| {
                                matches!(
                                    op.step,
                                    Step::Argument(..)
                                        | Step::Primitive(_)
                                        | Step::Global(..)
                                        | Step::Captured(..)
                                        | Step::Push(_)
                                        | Step::Pop(_)
                                        | Step::Accumulator(_)
                                        | Step::FromAccumulator(_)
                                        | Step::Call(_)
                                        | Step::Jump
                                        | Step::CheckReturn
                                        | Step::Return
                                )
                            });
                        let can_self_inline = (ancestors.len() == 1
                            || (ancestors.len() == 2 && ancestors[1] == root && tiny_self))
                            && !loop_root
                            && targets.len() == 1
                            && fn_call.is_none()
                            && !op.is_tail_call
                            && !is_tail_return_after_call(&function.plan.operations, op_index)
                            && !callee.plan.needs_vm_frame
                            && !callee.plan.has_loop_count
                            && callee.plan.bytecodes <= MAX_SELF_INLINE_BYTECODES;
                        if can_self_inline {
                            ancestors.push(key);
                            let mut inline_budget = *budget;
                            let inline = choose(
                                tier,
                                root,
                                callee,
                                compiling,
                                loop_root,
                                false,
                                &[],
                                next_vc_id,
                                used_tail_targets,
                                ancestors,
                                &mut inline_budget,
                            )
                            .filter(|inline| {
                                !inline.materializes
                                    && inline.constructs.is_empty()
                                    && inline.calls.values().all(|site| {
                                        site.targets
                                            .iter()
                                            .all(|t| matches!(t, Call::SelfRecursive(_))
                                                || (tiny_self && matches!(t, Call::Inline(f, sub)
                                                    if f.key == root && !sub.materializes && !sub.may_allocate_gc)))
                                    })
                            });
                            ancestors.pop();
                            if let Some(inline) = inline {
                                *budget = inline_budget;
                                selected.depth = selected.depth.max(1 + inline.depth);
                                selected.stack =
                                    selected.stack.max(registers + op.depth + inline.stack);
                                selected.frame_stack = selected.frame_stack.max(inline.frame_stack);
                                selected.recursive = true;
                                selected.has_self_recursion |= inline.has_self_recursion;
                                preserves_shapes &= inline.preserves_shapes;
                                preserves_shapes_as_staged_ctor &= inline.preserves_shapes;
                                stable_shape_preservation &= inline.stable_shape_preservation;
                                stable_shape_preservation_as_staged_ctor &=
                                    inline.stable_shape_preservation;
                                may_allocate_gc |= inline.may_allocate_gc;
                                written_globals.union_with(&inline.written_globals);
                                written_properties.union_with(&inline.written_properties);
                                written_properties_as_staged_ctor
                                    .union_with(&inline.written_properties);
                                written_captured.union_with(&inline.written_captured);
                                calls.push(Call::Inline(Gc::clone(callee), Box::new(inline)));
                                continue;
                            }
                        }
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
                            let shape_target = (!callee_materializes)
                                .then(|| {
                                    candidate
                                        .shape_target
                                        .as_ref()
                                        .filter(|st| !st.retired.get() && st.is_active())
                                        .cloned()
                                })
                                .flatten();
                            let callee_no_gc = !callee_materializes
                                && !artifact.may_allocate_gc
                                && !candidate.target.allocates_gc.get()
                                && candidate.target.is_no_gc_active()
                                && shape_target.as_ref().is_none_or(|st| !st.may_allocate_gc);
                            if !callee_no_gc {
                                may_allocate_gc = true;
                            }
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
                                callee_no_gc,
                            ));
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
                                false,
                            ));
                        } else if ancestors.len() > 1 {
                            return None;
                        }
                        continue;
                    }
                    let extended = fn_call.is_none()
                        && extended_inline_candidate(
                            tier,
                            function,
                            callee,
                            targets.len(),
                            loop_root,
                            ancestors.len() - 1,
                        );
                    let max_depth = callee.plan.call_inline_depth(loop_root, fn_call.is_some());
                    let inline = if ancestors.len() <= max_depth
                        && (if fn_call.is_some() {
                            callee.plan.fn_call_inlineable()
                        } else {
                            callee.plan.inlineable() || extended
                        })
                        && !compiling.contains(&key)
                        && (!op.is_tail_call || !callee.plan.has_tail_call())
                    {
                        ancestors.push(key);
                        let mut inline_budget = *budget;
                        let result = choose(
                            tier,
                            root,
                            callee,
                            compiling,
                            loop_root,
                            false,
                            &[],
                            next_vc_id,
                            used_tail_targets,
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
                        stable_shape_preservation_as_staged_ctor &=
                            inline.stable_shape_preservation;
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
                        let callee_materializes = artifact.may_materialize();
                        if op.iter_depth > 0 && callee_materializes {
                            continue;
                        }
                        let shape_target = (!callee_materializes)
                            .then(|| {
                                candidate
                                    .shape_target
                                    .as_ref()
                                    .filter(|st| !st.retired.get() && st.is_active())
                                    .cloned()
                            })
                            .flatten();
                        let callee_no_gc = !callee_materializes
                            && !artifact.may_allocate_gc
                            && !candidate.target.allocates_gc.get()
                            && candidate.target.is_no_gc_active()
                            && shape_target.as_ref().is_none_or(|st| !st.may_allocate_gc);
                        if !callee_no_gc {
                            may_allocate_gc = true;
                        }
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
                                callee_no_gc,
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
                                false,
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
                    if boundary {
                        may_allocate_gc = true;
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
            Step::Load(_, _, index) => {
                if ancestors.len() == 1
                    && op.iter_depth == 0
                    && function.code().ic[index].has_accessor_getter()
                {
                    may_allocate_gc = true;
                    selected.materializes = true;
                    preserves_shapes = false;
                    preserves_shapes_as_staged_ctor = false;
                    stable_shape_preservation = false;
                    stable_shape_preservation_as_staged_ctor = false;
                    written_globals = WrittenGlobals::All;
                    written_properties = WrittenProperties::All;
                    written_properties_as_staged_ctor = WrittenProperties::All;
                    written_captured = WrittenProperties::All;
                    selected.accessor_boundaries.insert(op.pc);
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
                if !is_staged_init
                    && ancestors.len() == 1
                    && op.iter_depth == 0
                    && function.code().ic[index].has_accessor_setter()
                {
                    may_allocate_gc = true;
                    selected.materializes = true;
                    preserves_shapes = false;
                    preserves_shapes_as_staged_ctor = false;
                    written_globals = WrittenGlobals::All;
                    written_properties = WrittenProperties::All;
                    written_properties_as_staged_ctor = WrittenProperties::All;
                    written_captured = WrittenProperties::All;
                    selected.accessor_boundaries.insert(op.pc);
                } else if !tier.no_speculate_ic_hosts.contains(&root)
                    && is_speculative_store_ic(&tier.ic_fallback_sites, function, op.pc, index)
                    && function.code().ic[index]
                        .native_write_transitions()
                        .is_empty()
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
            | Step::ConcatRange(..)
            | Step::CoerceToString(..)
            | Step::Concat3(..)
            | Step::GetFunction(..)
            | Step::Interpret => {
                may_allocate_gc = true;
            }
            Step::DefineOwnProperty(..) if function.plan.literal_slots.contains_key(&op.pc) => {
                // Writes directly into a freshly allocated, unescaped object literal's slot.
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
            Step::StoreGlobal(_, _, None)
            | Step::StoreCapturedGlobal(_, BindingRef::Declarative { .. }) => {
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
    if !own_vclosures.is_empty() && selected.virtual_closures.len() != own_vclosures.len() {
        return None;
    }
    if function.plan.lazy_vm_env && !selected.stays_lazy(function) {
        selected.materializes = true;
    }
    if (!selected.virtual_closures.is_empty() || !active_vclosures.is_empty())
        && !selected.stays_lazy(function)
    {
        return None;
    }
    let has_active_loop = !function.plan.has_virtual_arguments
        && selected.virtual_closures.is_empty()
        && active_vclosures.is_empty()
        && {
            let ops = &function.plan.operations;
            let has_pc = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).is_ok();
            function.plan.loops.iter().any(|site| {
                site.operation_pcs().chain(site.exit_pcs()).all(has_pc)
                    && !site_skipped_for_calls(site, &selected)
            })
        };
    if has_active_loop {
        may_allocate_gc = true;
    }
    let has_active_calling_loop = ancestors.len() == 1
        && !function.plan.has_virtual_arguments
        && selected.virtual_closures.is_empty()
        && active_vclosures.is_empty()
        && {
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
    receiver_bits: u64,
    unique_cache: *const UniqueOwnCache,
) -> *const JsValue {
    // SAFETY: the generated guard provides live bits and rooted metadata.
    unsafe {
        if let Some(object) = value_from_bits(&receiver_bits).as_object_borrowed()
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
                return (&*activation).roots.read_result(value);
            }
        }
    }
    read(activation, function, index, receiver_bits)
}

extern "C" fn read(
    activation: *mut Activation,
    function: *const Function,
    index: usize,
    receiver_bits: u64,
) -> *const JsValue {
    // SAFETY: the generated guard provides live bits and rooted metadata.
    let object_ref = unsafe {
        let value = value_from_bits(&receiver_bits);
        if let Some(object) = value.as_object_borrowed() {
            if !object.has_ordinary_internal_methods() {
                (&*function).code().ic[index].observe_non_ordinary();
            }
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
                return (&*activation).roots.read_result(value);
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
            return result.map_or(ptr::null(), |value| (&*activation).roots.read_result(value));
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
            (&*activation).roots.read_result(value)
        })
    }
    #[cfg(feature = "trace")]
    {
        let _ = object_ref;
        ptr::null()
    }
}

extern "C" fn length(bits: u64) -> u64 {
    // SAFETY: live bits hold the typed receiver through the load.
    let value = unsafe { value_from_bits(&bits) };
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
    receiver_bits: u64,
    bits: u64,
) -> u8 {
    // SAFETY: live receiver/value bits belong to the native activation or its
    // immutable entry record, and `cache` is boxed in `Dependencies`.
    // The fast path runs no JS and does not allocate on the GC heap.
    let activation = unsafe { &*activation };
    let watch = activation.const_watch();
    let ic = unsafe { &(&*function).code().ic[index] };
    let cache = unsafe { &*cache };
    let (object_ref, value) = unsafe {
        let Some(object) = value_from_bits(&receiver_bits).as_object_borrowed() else {
            return 0;
        };
        if !object.can_cache_named_write(&ic.name) {
            if ic.name == StaticJsStrings::LENGTH
                && bits & JsValue::JIT_KIND_MASK == JsValue::JIT_INT32_TAG
                && let Ok(len) = u32::try_from(bits as i32)
                && Array::try_set_length(&object, len, (*function).realm.intrinsics())
            {
                activation.bump_const_gen();
                return 2;
            }
            return 0;
        }
        let result = {
            let value = Value::from_bits(bits).clone_value();
            let Ok(mut borrowed) = object.try_borrow_mut() else {
                return 0;
            };
            let before_addr = borrowed.shape().to_addr_usize();
            let mut cache_full = false;
            if let Ok(inner) = cache.inner.try_borrow() {
                for entry in &inner.transitions {
                    if entry.before_addr == before_addr
                        && borrowed.extensible()
                        && entry.chain_cell.as_ref().is_none_or(|c| c.is_valid())
                    {
                        let properties = borrowed.properties_mut();
                        properties.storage.push(value);
                        properties.set_shape(entry.after_shape.clone());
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
                            properties.storage.set(entry.slot_index, value);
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
                let res = ic.write_data(&mut borrowed, value);
                match res {
                    Ok(()) => {
                        let is_proto = ic.name == PROTOTYPE;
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
        obj_mut.properties_mut().storage.set(slot_index, value);
        ic.set(obj_mut.shape(), slot);
        drop(obj_mut);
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

    if !obj_ref.extensible() {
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
        properties.storage.push(value);
        properties.set_shape(after.clone());
        drop(obj_mut);
        let (_, shape_identity) = before.jit_identity();
        let epoch = watch.epoch();
        let invalidates = is_prototype || watch.contains_shape(shape_identity);
        // A transition may cross a shape limit. A private layout must never
        // be installed on a second receiver by a cached store.
        if after.appends_to(&before)
            && let Some(chain_cell) = cached_chain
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

/// Returns the per-slot modular unsigned bounds `(min, span)` accepted by
/// slot `slot` of `shape` without widening its [`SlotRep`]. Returns the
/// impossible bound `(JIT_SYMBOL_TAG, 0)` when the slot is unobserved.
fn slot_rep_bounds_at(shape: &Shape, slot: usize) -> (u64, u64) {
    if slot >= 64 {
        return (i64::MIN.cast_unsigned(), u64::MAX);
    }
    shape
        .with_shared(|s| {
            let observed = s.owning_slots() | s.non_object_slots();
            if (observed & (1u64 << slot)) == 0 {
                return (JsValue::JIT_SYMBOL_TAG, 0);
            }
            let (lo, hi) = s.slot_rep(slot as u32).jit_signed_bounds();
            let min_u = lo.cast_unsigned();
            (min_u, hi.cast_unsigned().wrapping_sub(min_u))
        })
        .unwrap_or((i64::MIN.cast_unsigned(), u64::MAX))
}

fn shape_slot_bounds<const N: usize>(shape: &Shape, count: usize) -> [(u64, u64); N] {
    let mut out = [(i64::MIN.cast_unsigned(), u64::MAX); N];
    let limit = count.min(N);
    for (i, entry) in out.iter_mut().enumerate().take(limit) {
        *entry = slot_rep_bounds_at(shape, i);
    }
    out
}

fn shape_slot_shapes<const N: usize>(shape: &Shape, count: usize) -> [usize; N] {
    let mut out = [0usize; N];
    let limit = count.min(N);
    if let Some(shared) = shape.to_shared() {
        for (i, entry) in out.iter_mut().enumerate().take(limit) {
            if matches!(
                shared.slot_rep(i as u32),
                crate::object::shape::shared_shape::SlotRep::Object
                    | crate::object::shape::shared_shape::SlotRep::ObjectOrNull
            ) {
                *entry = match shared.raw_slot_shape(i as u32) {
                    usize::MAX => 0,
                    0 => 1,
                    raw => raw,
                };
            }
        }
    }
    out
}

#[allow(clippy::cast_ptr_alignment)]
#[inline]
unsafe fn slot_shape_mismatch(word: u64, expected: usize) -> bool {
    if expected == 0 || word == JsValue::JIT_NULL_BITS {
        return false;
    }
    let ptr = (word & JsValue::JIT_POINTER_MASK) as *const u8;
    // SAFETY: Caller verified `slot_bounds` for `Object`/`ObjectOrNull`, so any
    // non-null `word` points to a live `GcBox<ErasedVTableObject>`.
    let actual = unsafe {
        ptr.add(
            JsObject::JIT_PROPERTIES_OFFSET
                + std::mem::offset_of!(crate::object::PropertyMap, shape),
        )
        .cast::<usize>()
        .read()
    };
    (actual & (expected | !Shape::JIT_INLINE_STORAGE_BIT)) != expected
}

#[cold]
#[inline(never)]
unsafe fn slot_shapes_8_pair_mismatch_cold(shapes: &[usize; 8], a: u64, b: u64) -> bool {
    unsafe { slot_shape_mismatch(a, shapes[0]) || slot_shape_mismatch(b, shapes[1]) }
}

#[cold]
#[inline(never)]
unsafe fn slot_shapes_8_triple_mismatch_cold(shapes: &[usize; 8], a: u64, b: u64, c: u64) -> bool {
    unsafe {
        slot_shape_mismatch(a, shapes[0])
            || slot_shape_mismatch(b, shapes[1])
            || slot_shape_mismatch(c, shapes[2])
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn slot_shapes_slice_mismatch(shapes: &[usize; 8], words: &[u64]) -> bool {
    for (i, &w) in words.iter().enumerate() {
        if unsafe { slot_shape_mismatch(w, shapes[i]) } {
            return true;
        }
    }
    false
}

/// The final shape of one object literal, built on first use.
pub(super) struct ObjectLiteralMeta {
    keys: Box<[PropertyKey]>,
    cached: OnceCell<(Shape, Option<JitInlineTemplate<OrdinaryObject>>)>,
    slot_bounds: Cell<[(u64, u64); 2]>,
    array_index: usize,
    array_slot: u8,
}

impl Finalize for ObjectLiteralMeta {}

// SAFETY: `keys` and `JitInlineTemplate` contain no owned GC handles
// beyond `cached.0` (`Shape`), which is traced when initialized.
unsafe impl Trace for ObjectLiteralMeta {
    boa_gc::custom_trace!(this, mark, {
        if let Some((shape, _)) = this.cached.get() {
            mark(shape);
        }
    });
}

impl ObjectLiteralMeta {
    pub(super) fn new(keys: Box<[PropertyKey]>) -> Self {
        Self {
            keys,
            cached: OnceCell::new(),
            slot_bounds: Cell::new([(JsValue::JIT_SYMBOL_TAG, 0); 2]),
            array_index: 0,
            array_slot: 0,
        }
    }

    pub(super) fn new_with_i32_array(
        keys: Box<[PropertyKey]>,
        array_index: usize,
        array_slot: u8,
    ) -> Self {
        Self {
            keys,
            cached: OnceCell::new(),
            slot_bounds: Cell::new([(JsValue::JIT_SYMBOL_TAG, 0); 2]),
            array_index,
            array_slot,
        }
    }

    /// Observes the constant `(Object, String)` field pair of
    /// `new_object_literal_i32_array_concat3` once and caches `u64::MAX` since
    /// this site always writes an `Array` (`Object`) and `JsString` (`Any`) into
    /// its two fixed slots.
    #[cold]
    #[inline(never)]
    fn observe_fixed_pair_once_cold(&self, shape: &Shape, b0: u64, b1: u64) {
        shape.with_shared(|s| s.observe_slot_bits_slice(&[b0, b1]));
        self.slot_bounds
            .set([(i64::MIN.cast_unsigned(), u64::MAX); 2]);
    }

    #[inline]
    pub(super) fn get_or_init(
        &self,
        func: &Function,
    ) -> Option<&(Shape, Option<JitInlineTemplate<OrdinaryObject>>)> {
        if let Some(entry) = self.cached.get() {
            return Some(entry);
        }
        self.init_slow(func)
    }

    #[cold]
    #[inline(never)]
    fn init_slow(
        &self,
        func: &Function,
    ) -> Option<&(Shape, Option<JitInlineTemplate<OrdinaryObject>>)> {
        let empty = func
            .realm
            .intrinsics()
            .templates()
            .ordinary_object()
            .create(OrdinaryObject, Vec::default());
        let base = empty.try_borrow().ok()?.shape().clone();
        let shape = build_final_shape(&base, &self.keys)?;
        let inline_alloc = JsObject::jit_inline_ordinary_template(&shape, self.keys.len());
        drop(self.cached.set((shape, inline_alloc)));
        self.cached.get()
    }
}

/// Fast-path allocation for an object literal whose `count` inline slots are all initialized
/// to `undefined`, returning the tagged `JsObject` bits directly.
#[allow(clippy::cast_ptr_alignment, clippy::inline_always)]
#[inline(always)]
unsafe fn try_alloc_ordinary_fast_undefined_bits(
    activation: &Activation,
    tpl: &JitInlineTemplate<OrdinaryObject>,
    count: usize,
) -> Option<u64> {
    // SAFETY: The metadata pins the shape. The activation supplies this thread's
    // collector and we initialize the payload immediately, without a GC point.
    let (slot, payload) = unsafe { tpl.try_allocate(activation.fast_gc) }?;
    // SAFETY: The template reserves space for the caller's inline values.
    unsafe {
        let undef = JsValue::undefined().jit_bits();
        let dst_slots = payload.cast::<u64>();
        if count == 2 {
            dst_slots.write(undef);
            dst_slots.add(1).write(undef);
        } else {
            for idx in 0..count {
                dst_slots.add(idx).write(undef);
            }
        }
        let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
        Some(activation.push_object_bits_unrooted_raw(obj_bits))
    }
}

/// Move all fields into a matching inline template, returning the tagged `JsObject` bits.
/// On a miss the ordinary allocator takes the same owned values.
/// Sets `ObjectStorage::HAS_NON_GC_OWNED_TAG` in the freshly allocated or mutated `GcBox`.
#[allow(clippy::inline_always, clippy::cast_ptr_alignment)]
#[inline(always)]
unsafe fn mark_object_storage_non_gc_owned(gc_box: *mut u8) {
    // SAFETY: `gc_box` points to a valid `GcBox<VTableObject<T>>`.
    unsafe {
        let cap = gc_box
            .add(JsObject::JIT_STORAGE_CAPACITY_OFFSET)
            .cast::<u32>();
        *cap |= ObjectStorage::JIT_HAS_NON_GC_OWNED_TAG;
        boa_gc::clear_trivial_drop_raw(ptr::NonNull::new_unchecked(gc_box));
    }
}

#[cold]
pub(super) extern "C" fn mark_object_storage_non_gc_owned_jit(gc_box: *mut u8) {
    // SAFETY: JIT caller passes a freshly nursery-allocated `GcBox<VTableObject<OrdinaryObject>>`.
    unsafe { mark_object_storage_non_gc_owned(gc_box) };
}

/// Writes `fields` into a freshly allocated heap-owned inline `ObjectStorage` payload,
/// converting `JsObject` values to uncounted edges and setting `HAS_NON_GC_OWNED_TAG` if any
/// field owns a `JsString`, `JsSymbol`, or `JsBigInt`.
#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn write_inline_fields_uncounted<const N: usize>(
    gc_box: *mut u8,
    payload: *mut JsValue,
    fields: [JsValue; N],
) {
    let mut has_non_gc_owned = false;
    let dst = payload.cast::<std::mem::ManuallyDrop<JsValue>>();
    for (i, field) in fields.into_iter().enumerate() {
        if field.is_non_gc_owned() {
            has_non_gc_owned = true;
        }
        // SAFETY: `i < N` is reserved uninitialized inline storage.
        unsafe { dst.add(i).write(field.into_uncounted_object_slot()) };
    }
    if has_non_gc_owned {
        // SAFETY: `gc_box` is a freshly allocated `GcBox<VTableObject<T>>`.
        unsafe { mark_object_storage_non_gc_owned(gc_box) };
    }
}

#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn alloc_fixed_ordinary_bits_inner<const N: usize, const OBSERVE: bool>(
    activation: &Activation,
    shape: &Shape,
    template: Option<&JitInlineTemplate<OrdinaryObject>>,
    fields: [JsValue; N],
) -> u64 {
    if let Some(tpl) = template
        // SAFETY: The metadata pins the shape. The activation supplies this
        // thread's collector. All clones precede the reservation.
        && let Some((slot, payload)) = unsafe { tpl.try_allocate_exact::<N>(activation.fast_gc) }
    {
        if OBSERVE {
            shape.observe_slot_values(&fields);
        }
        // SAFETY: Initialize the N reserved slots as uncounted-object edges and root the object
        // without any intervening allocation or possible unwind.
        unsafe {
            write_inline_fields_uncounted(slot.as_ptr(), payload, fields);
            let bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return activation.push_object_bits_unrooted_raw(bits);
        }
    }
    let inline_capacity = template.map_or(N, JitInlineTemplate::inline_capacity);
    alloc_owned_ordinary_bits(activation, shape, inline_capacity, fields)
}

#[cold]
#[inline(never)]
fn alloc_owned_ordinary_bits<const N: usize>(
    activation: &Activation,
    shape: &Shape,
    inline_capacity: usize,
    fields: [JsValue; N],
) -> u64 {
    activation.push_object_bits(JsObject::from_shape_and_values_with_capacity(
        shape.clone(),
        fields.into_iter(),
        inline_capacity,
        OrdinaryObject,
    ))
}

/// Move all fields into a matching inline template. On a miss the ordinary
/// allocator takes the same owned values. The caller must ensure space for
/// the result in the activation and a template for exactly these N fields.
#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn alloc_fixed_ordinary<const N: usize>(
    activation: &Activation,
    shape: &Shape,
    template: Option<&JitInlineTemplate<OrdinaryObject>>,
    fields: [JsValue; N],
) -> *const JsValue {
    if let Some(tpl) = template
        // SAFETY: The metadata pins the shape. The activation supplies this
        // thread's collector. All clones precede the reservation.
        && let Some((slot, payload)) = unsafe { tpl.try_allocate_exact::<N>(activation.fast_gc) }
    {
        // SAFETY: Initialize the N reserved slots as uncounted-object edges and root the object
        // without any intervening allocation or possible unwind.
        shape.observe_slot_values(&fields);
        unsafe {
            write_inline_fields_uncounted(slot.as_ptr(), payload, fields);
            let bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return activation.push_object_bits_unrooted(bits);
        }
    }
    let inline_capacity = template.map_or(N, JitInlineTemplate::inline_capacity);
    alloc_owned_ordinary(activation, shape, inline_capacity, fields)
}

#[inline(never)]
fn alloc_owned_ordinary<const N: usize>(
    activation: &Activation,
    shape: &Shape,
    inline_capacity: usize,
    fields: [JsValue; N],
) -> *const JsValue {
    activation.push_object(JsObject::from_shape_and_values_with_capacity(
        shape.clone(),
        fields.into_iter(),
        inline_capacity,
        OrdinaryObject,
    ))
}

#[cold]
#[inline(never)]
extern "C" fn new_object_literal_slow(
    activation: *mut Activation,
    function: *const Function,
    meta: *const ObjectLiteralMeta,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let meta = unsafe { &*meta };
    let func = unsafe { &*function };
    let Some((shape, inline_alloc)) = meta.get_or_init(func) else {
        return 0;
    };
    // `DefineOwnProperty` writes arbitrary literal field values directly into
    // `storage[slot]` without calling back into Rust, so mark all literal slots
    // `Any` before returning the uninitialized object.
    for idx in 0..meta.keys.len() {
        shape.observe_slot_any(idx as u32);
    }
    if let Some(tpl) = inline_alloc
        && let Some(bits) =
            unsafe { try_alloc_ordinary_fast_undefined_bits(activation_ref, tpl, meta.keys.len()) }
    {
        return bits;
    }
    let object = JsObject::from_shape_and_values(
        shape.clone(),
        std::iter::repeat_n(JsValue::undefined(), meta.keys.len()),
        OrdinaryObject,
    );
    activation_ref.push_object_bits(object)
}

/// Creates the object of a literal in its final shape, with every property
/// set to `undefined`, returning the tagged `JsObject` bits (`0` on failure).
extern "C" fn new_object_literal(
    activation: *mut Activation,
    function: *const Function,
    meta: *const ObjectLiteralMeta,
) -> u64 {
    // SAFETY: activation, function metadata and the boxed literal metadata
    // stay live for the native call.
    let activation_ref = unsafe { &*activation };
    if activation_ref.objects_is_full() {
        return 0;
    }
    let meta_ref = unsafe { &*meta };
    if let Some((shape, Some(tpl))) = meta_ref.cached.get() {
        for idx in 0..meta_ref.keys.len() {
            shape.observe_slot_any(idx as u32);
        }
        if let Some(bits) = unsafe {
            try_alloc_ordinary_fast_undefined_bits(activation_ref, tpl, meta_ref.keys.len())
        } {
            return bits;
        }
    }
    new_object_literal_slow(activation, function, meta)
}

/// Fast-path allocation of a 1-slot (`length`) `Array` with `DenseI32` indexed storage using
/// the activation's `fast_gc` pointer and `Function.array_alloc`.
///
/// When `rooted` is `false`, the returned GC box has `ref_count == 0` ready for
/// `activation.push_object_bits_unrooted`; when `rooted` is `true`, it has `ref_count == 1`
/// ready for `JsObject::from_raw`.
#[allow(clippy::inline_always, clippy::cast_ptr_alignment)]
#[inline(always)]
unsafe fn try_alloc_array_fast_raw(
    activation: &Activation,
    tpl: &JitInlineTemplate<Array>,
    len_u32: u32,
    dense: IndexedProperties,
    rooted: bool,
) -> Result<ptr::NonNull<u8>, IndexedProperties> {
    // SAFETY: The metadata pins the shape. The activation supplies this thread's
    // collector and we initialize the payload immediately, without a GC point.
    let Some((slot, payload)) = (unsafe { tpl.try_allocate_exact::<1>(activation.fast_gc) }) else {
        return Err(dense);
    };
    let is_trivial_drop = dense.is_trivial_drop();
    // SAFETY: The template reserves space for the caller's inline values.
    unsafe {
        if rooted {
            let mut flags = JsObject::JIT_NO_PRE_SWEEP_BIT
                | JsObject::JIT_IN_UNCOUNTED_LIST_BIT
                | JsObject::JIT_NO_COUNTED_EDGES_BIT
                | 1;
            if cfg!(not(feature = "trace")) && is_trivial_drop {
                flags |= JsObject::JIT_TRIVIAL_DROP_BIT | JsObject::JIT_LEAF_TRACE_BIT;
            }
            slot.as_ptr()
                .add(JsObject::JIT_REF_COUNT_OFFSET)
                .cast::<u32>()
                .write(flags);
            if !is_trivial_drop {
                boa_gc::clear_trivial_drop_raw(slot);
            }
            boa_gc::record_rc_candidate_cold(slot.as_ptr());
        } else if !is_trivial_drop {
            boa_gc::clear_trivial_drop_raw(slot);
        }
        payload.write(JsValue::new(len_u32));
        // The template's default indexed storage owns no allocation.
        slot.as_ptr()
            .add(JsObject::JIT_INDEXED_PROPERTIES_OFFSET)
            .cast::<IndexedProperties>()
            .write(dense);
    }
    Ok(slot)
}

/// Allocate a nested array literal whose enclosing object will own its reference.
#[inline]
fn nested_i32_array(activation: &Activation, func: &Function, index: usize) -> JsObject {
    let (len, dense) = func.plan.i32_arrays[index].instantiate();
    let dense = if let Some(tpl) = &func.array_alloc {
        // SAFETY: The live function pins the template and the allocation is rooted.
        match unsafe { try_alloc_array_fast_raw(activation, tpl, len, dense, true) } {
            // SAFETY: The array is fully initialized with one owning reference.
            Ok(slot) => return unsafe { JsObject::from_raw(slot.cast()) },
            Err(dense) => dense,
        }
    } else {
        dense
    };
    func.realm
        .intrinsics()
        .templates()
        .array()
        .create_with_indexed_properties(Array, [JsValue::new(len)], dense)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_i32_array_concat3_outer_slow(
    activation_ref: &Activation,
    func: &Function,
    meta: &ObjectLiteralMeta,
    shape: &Shape,
    arr_tpl: &JitInlineTemplate<Array>,
    outer_slot: ptr::NonNull<u8>,
    outer_payload: *mut JsValue,
    len: u32,
    dense: IndexedProperties,
    string: JsString,
) -> u64 {
    // First attempt to refill the array nursery class (cannot trigger GC).
    let dense =
        match unsafe { try_alloc_array_fast_raw(activation_ref, arr_tpl, len, dense, false) } {
            Ok(arr_slot) => {
                let arr_bits = (arr_slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
                let str_val = JsValue::from(string);
                let str_bits = str_val.jit_bits();
                if meta.slot_bounds.get()[0].1 != u64::MAX {
                    let (b0, b1) = if meta.array_slot == 0 {
                        (arr_bits, str_bits)
                    } else {
                        (str_bits, arr_bits)
                    };
                    meta.observe_fixed_pair_once_cold(shape, b0, b1);
                }
                unsafe {
                    if str_val.is_non_gc_owned() {
                        mark_object_storage_non_gc_owned(outer_slot.as_ptr());
                    }
                    if meta.array_slot == 0 {
                        outer_payload.cast::<u64>().write(arr_bits);
                        outer_payload.add(1).write(str_val);
                    } else {
                        outer_payload.write(str_val);
                        outer_payload.add(1).cast::<u64>().write(arr_bits);
                    }
                    let outer_bits = (outer_slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
                    return activation_ref.push_object_bits_unrooted_raw(outer_bits);
                }
            }
            Err(dense) => dense,
        };
    // Nested array missed the fast arena (GC due); initialize and root `outer_slot` before
    // falling back to slow array allocation (which may trigger GC).
    unsafe {
        outer_payload.write(JsValue::undefined());
        outer_payload.add(1).write(JsValue::undefined());
        #[allow(clippy::cast_ptr_alignment)]
        outer_slot
            .as_ptr()
            .add(JsObject::JIT_REF_COUNT_OFFSET)
            .cast::<u32>()
            .write(
                JsObject::JIT_NO_PRE_SWEEP_BIT
                    | JsObject::JIT_IN_UNCOUNTED_LIST_BIT
                    | JsObject::JIT_NO_COUNTED_EDGES_BIT
                    | 1,
            );
        boa_gc::clear_trivial_drop_raw(outer_slot);
        boa_gc::record_rc_candidate_cold(outer_slot.as_ptr());
        let outer = JsObject::from_raw(outer_slot.cast());
        let array = func
            .realm
            .intrinsics()
            .templates()
            .array()
            .create_with_indexed_properties(Array, [JsValue::new(len)], dense);
        let (v0, v1) = if meta.array_slot == 0 {
            (JsValue::from(array), JsValue::from(string))
        } else {
            (JsValue::from(string), JsValue::from(array))
        };
        if meta.slot_bounds.get()[0].1 != u64::MAX {
            meta.observe_fixed_pair_once_cold(shape, v0.jit_bits(), v1.jit_bits());
        }
        {
            let mut obj_mut = outer.borrow_mut();
            obj_mut.properties_mut().storage.set(0, v0);
            obj_mut.properties_mut().storage.set(1, v1);
        }
        activation_ref.push_object_bits(outer)
    }
}

#[cold]
#[inline(never)]
unsafe fn new_object_literal_i32_array_concat3_slow(
    activation_ref: &Activation,
    func: &Function,
    meta: &ObjectLiteralMeta,
    string: JsString,
) -> u64 {
    let Some((shape, inline_alloc)) = meta.get_or_init(func) else {
        return 0;
    };
    let array = nested_i32_array(activation_ref, func, meta.array_index);
    let (v0, v1) = if meta.array_slot == 0 {
        (JsValue::from(array), JsValue::from(string))
    } else {
        (JsValue::from(string), JsValue::from(array))
    };
    if meta.slot_bounds.get()[0].1 != u64::MAX {
        meta.observe_fixed_pair_once_cold(shape, v0.jit_bits(), v1.jit_bits());
    }
    // SAFETY: Root capacity was checked before building the fields. Only
    // use an inline template for an exact two-slot literal.
    unsafe {
        alloc_fixed_ordinary_bits_inner::<2, false>(
            activation_ref,
            shape,
            inline_alloc.as_ref().filter(|_| meta.keys.len() == 2),
            [v0, v1],
        )
    }
}

/// Creates a 2-property object literal with one constant integer array
/// and one 3-part string concatenation in a single helper call, returning
/// the tagged `JsObject` bits (`0` on failure).
extern "C" fn new_object_literal_i32_array_concat3(
    activation: *mut Activation,
    function: *const Function,
    meta: *const ObjectLiteralMeta,
    a_bits: u64,
    b_bits: u64,
    c_bits: u64,
) -> u64 {
    // SAFETY: activation, function metadata, boxed literal metadata and
    // live operand words stay live for the native call.
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    if obj_idx >= MAX_ROOTS {
        return 0;
    }
    // Validate and build the concatenated string before allocating any GC
    // objects so a deopt leaves VM state untouched.
    let Some(string) = (unsafe { build_concat_strings_3(a_bits, b_bits, c_bits) }) else {
        return 0;
    };
    let meta = unsafe { &*meta };
    let func = unsafe { &*function };
    if let Some((shape, Some(tpl))) = meta.cached.get()
        && meta.keys.len() == 2
        && let Some(arr_tpl) = &func.array_alloc
        && let Some((outer_slot, outer_payload)) =
            // SAFETY: The metadata pins the template and `fast_gc` belongs to this thread.
            unsafe { tpl.try_allocate_exact_inline::<2>(activation_ref.fast_gc) }
    {
        let (len, dense) = func.plan.i32_arrays[meta.array_index].instantiate();
        if let Some((arr_slot, arr_payload)) =
            unsafe { arr_tpl.try_allocate_exact_inline::<1>(activation_ref.fast_gc) }
        {
            let is_trivial_drop = dense.is_trivial_drop();
            let arr_bits = (arr_slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            let str_val = JsValue::from(string);
            let str_bits = str_val.jit_bits();
            if meta.slot_bounds.get()[0].1 != u64::MAX {
                let (b0, b1) = if meta.array_slot == 0 {
                    (arr_bits, str_bits)
                } else {
                    (str_bits, arr_bits)
                };
                meta.observe_fixed_pair_once_cold(shape, b0, b1);
            }
            // SAFETY: Both `outer_slot` and `arr_slot` are unrooted young objects allocated
            // without any intervening GC point.
            unsafe {
                if !is_trivial_drop {
                    boa_gc::clear_trivial_drop_raw(arr_slot);
                }
                arr_payload.write(JsValue::new(len));
                #[allow(clippy::cast_ptr_alignment)]
                arr_slot
                    .as_ptr()
                    .add(JsObject::JIT_INDEXED_PROPERTIES_OFFSET)
                    .cast::<IndexedProperties>()
                    .write(dense);
                if str_val.is_non_gc_owned() {
                    mark_object_storage_non_gc_owned(outer_slot.as_ptr());
                }
                if meta.array_slot == 0 {
                    outer_payload.cast::<u64>().write(arr_bits);
                    outer_payload.add(1).write(str_val);
                } else {
                    outer_payload.write(str_val);
                    outer_payload.add(1).cast::<u64>().write(arr_bits);
                }
                let outer_bits = (outer_slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
                return objects.push_object_bits_unrooted_at(obj_idx, outer_bits);
            }
        }
        return unsafe {
            finish_i32_array_concat3_outer_slow(
                activation_ref,
                func,
                meta,
                shape,
                arr_tpl,
                outer_slot,
                outer_payload,
                len,
                dense,
                string,
            )
        };
    }
    unsafe { new_object_literal_i32_array_concat3_slow(activation_ref, func, meta, string) }
}

extern "C" fn define_own_property(
    _activation: *mut Activation,
    function: *const Function,
    index: usize,
    receiver_bits: u64,
    bits: u64,
) -> u8 {
    // SAFETY: live words stay valid for the activation. The fast path runs no JS
    // and allocates no GC objects.
    let (object_ref, value) = unsafe {
        let Some(object) = value_from_bits(&receiver_bits).as_object_borrowed() else {
            return 0;
        };
        if !object.uses_ordinary_named_writes() {
            return 0;
        }
        let value_ref = value_from_bits(&bits);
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
        obj_mut.properties_mut().write_slot(slot_index, value);
        return 1;
    }

    if !obj_ref.extensible() {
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
        properties.storage.push(value);
        properties.set_shape(after);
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
    let activation_ref = unsafe { &*activation };
    if activation_ref.objects_is_full() {
        return ptr::null();
    }
    let func = unsafe { &*function };
    if let Some(ref arr_tpl) = func.array_alloc
        && let Ok(slot) = unsafe {
            try_alloc_array_fast_raw(
                activation_ref,
                arr_tpl,
                0,
                IndexedProperties::default(),
                false,
            )
        }
    {
        let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
        return unsafe { activation_ref.push_object_bits_unrooted(obj_bits) };
    }
    let array = func
        .realm
        .intrinsics()
        .templates()
        .array()
        .create(Array, [JsValue::new(0)]);
    activation_ref.push_object(array)
}

extern "C" fn new_i32_array(
    activation: *mut Activation,
    function: *const Function,
    index: usize,
) -> *const JsValue {
    // SAFETY: activation and function metadata stay live.
    let activation_ref = unsafe { &*activation };
    if activation_ref.objects_is_full() {
        return ptr::null();
    }
    let func = unsafe { &*function };
    let (len, dense) = func.plan.i32_arrays[index].instantiate();
    let dense = if let Some(ref arr_tpl) = func.array_alloc {
        match unsafe { try_alloc_array_fast_raw(activation_ref, arr_tpl, len, dense, false) } {
            Ok(slot) => {
                let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
                return unsafe { activation_ref.push_object_bits_unrooted(obj_bits) };
            }
            Err(dense) => dense,
        }
    } else {
        dense
    };
    let array = func
        .realm
        .intrinsics()
        .templates()
        .array()
        .create_with_indexed_properties(Array, [JsValue::new(len)], dense);
    activation_ref.push_object(array)
}

extern "C" fn new_i32_array_into_slot(
    activation: *const Activation,
    function: *const Function,
    owner_gc_box: *mut u8,
    slot: *mut JsValue,
    index: usize,
) {
    // SAFETY: The activation and function stay live. The slot holds undefined in an unescaped,
    // heap-owned object literal rooted by the activation. Storing the array as an uncounted edge
    // plus firing the generational write barrier preserves `ObjectStorage` invariants even if
    // slow array allocation promoted `owner_gc_box`.
    let activation_ref = unsafe { &*activation };
    let func = unsafe { &*function };
    let (len, dense) = func.plan.i32_arrays[index].instantiate();
    if let Some(tpl) = &func.array_alloc {
        match unsafe { try_alloc_array_fast_raw(activation_ref, tpl, len, dense, false) } {
            Ok(arr_slot) => {
                let arr_bits = (arr_slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
                unsafe {
                    debug_assert!((*slot).is_undefined());
                    slot.cast::<u64>().write(arr_bits);
                    boa_gc::write_barrier_raw(ptr::NonNull::new_unchecked(owner_gc_box));
                }
                return;
            }
            Err(dense) => {
                let array = func
                    .realm
                    .intrinsics()
                    .templates()
                    .array()
                    .create_with_indexed_properties(Array, [JsValue::new(len)], dense);
                unsafe {
                    debug_assert!((*slot).is_undefined());
                    slot.cast::<std::mem::ManuallyDrop<JsValue>>()
                        .write(JsValue::from(array).into_uncounted_object_slot());
                    boa_gc::write_barrier_raw(ptr::NonNull::new_unchecked(owner_gc_box));
                }
                return;
            }
        }
    }
    let array = func
        .realm
        .intrinsics()
        .templates()
        .array()
        .create_with_indexed_properties(Array, [JsValue::new(len)], dense);
    unsafe {
        debug_assert!((*slot).is_undefined());
        slot.cast::<std::mem::ManuallyDrop<JsValue>>()
            .write(JsValue::from(array).into_uncounted_object_slot());
        boa_gc::write_barrier_raw(ptr::NonNull::new_unchecked(owner_gc_box));
    }
}

extern "C" fn new_array_one(
    activation: *mut Activation,
    function: *const Function,
    bits: u64,
) -> *const JsValue {
    // SAFETY: activation, function metadata, and live word stay valid for the native call.
    if unsafe { (*activation).objects_is_full() } {
        return ptr::null();
    }
    let arg = unsafe { value_from_bits(&bits) };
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
        let pushed = array.borrow_mut().properties_mut().push_dense_indexed(arg);
        debug_assert!(pushed);
        array
    };
    unsafe { (&*activation).push_object(array) }
}

extern "C" fn push_array(array_bits: u64, bits: u64) -> u8 {
    // SAFETY: live array and element words stay valid for the native call.
    let Some(object) = (unsafe { value_from_bits(&array_bits) }).as_object_borrowed() else {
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
    let value = unsafe { value_from_bits(&bits) };
    if object.properties_mut().push_dense_indexed(value) {
        object
            .properties_mut()
            .write_slot(0, JsValue::new(next_len));
        return 1;
    }
    0
}

extern "C" fn concat_string_range(
    activation: *mut Activation,
    values: *const JsValue,
    count: usize,
) -> *const JsValue {
    // SAFETY: The emitter spills one borrowed word for each register in
    // the range. Their owners remain live until this synchronous call ends.
    let values = unsafe { std::slice::from_raw_parts(values, count) };
    let Some(result) = crate::vm::opcode::ConcatStrings::join_many(values.iter()) else {
        return ptr::null();
    };
    // SAFETY: The activation is live and push returns null when full.
    unsafe { (*activation).roots.push(result.into()) }
}

#[cfg(test)]
thread_local! {
    pub(super) static UNIQUE_APPENDS: Cell<usize> = const { Cell::new(0) };
    pub(super) static FORCE_LITERAL_ARM_MISS: Cell<bool> = const { Cell::new(false) };
    pub(super) static LITERAL_EXIT_PREFIX: Cell<Option<usize>> = const { Cell::new(None) };
    pub(super) static INLINE_APPENDS: Cell<usize> = const { Cell::new(0) };
}

/// The inline guards proved that the last root belongs to this frame,
/// holds the left operand and has no remaining register or stack aliases.
extern "C" fn append_owned_string(
    activation: *mut Activation,
    slot: *mut JsValue,
    rhs: u64,
) -> u64 {
    // SAFETY: the slot is in the initialized prefix of RootSlots. The right
    // operand is live and distinct, and the helper cannot reenter or collect.
    unsafe {
        if (*(*activation).context).requires_execution_checkpoints() {
            return 0;
        }
        let Some(piece) = value_from_bits(&rhs).as_string_borrowed() else {
            return 0;
        };
        let appended = (*slot).try_append_unique(&piece);
        #[cfg(test)]
        if appended {
            UNIQUE_APPENDS.with(|n| n.set(n.get() + 1));
        }
        u64::from(appended)
    }
}

extern "C" fn concat_strings(
    activation: *mut Activation,
    lhs_bits: u64,
    rhs_bits: u64,
) -> *const JsValue {
    use crate::builtins::string::String as StringBuiltIn;

    // SAFETY: live operand words stay valid for the activation.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let result = unsafe {
        let context = &mut *(*activation).context;
        if context.instruction_budget_remaining().is_some() {
            return ptr::null();
        }
        let checkpoints = context.requires_execution_checkpoints();
        let numeric_concat_limit =
            StringBuiltIn::MAX_STRING_LENGTH - StringBuiltIn::MAX_FORMATTED_NUMBER_LENGTH;
        let lhs_val = value_from_bits(&lhs_bits);
        let rhs_val = value_from_bits(&rhs_bits);
        if let Some(left) = lhs_val.as_string_borrowed() {
            if let Some(right) = rhs_val.as_string_borrowed() {
                if StringBuiltIn::checked_concat_length(left.len(), right.len()).is_err() {
                    return ptr::null();
                }
                if checkpoints {
                    let Some((result, copied)) =
                        left.concat_within(&right, StringBuiltIn::concat_copy_limit(context))
                    else {
                        // Resume in the interpreter for a large, checkpointed copy.
                        return ptr::null();
                    };
                    if context.charge_native_work(copied as u64).is_err() {
                        (*activation).preempted = true;
                        return ptr::null();
                    }
                    result
                } else {
                    left.concat_with(&right)
                }
            } else if !checkpoints
                && left.len() <= numeric_concat_limit
                && (rhs_bits & JsValue::JIT_KIND_MASK) < JsValue::JIT_FIRST_POINTER_TAG
            {
                match rhs_val.variant() {
                    JsVariant::Integer32(right) => left.concat_number(right),
                    JsVariant::Float64(right) => left.concat_f64(right),
                    _ => return ptr::null(),
                }
            } else {
                return ptr::null();
            }
        } else if !checkpoints
            && (lhs_bits & JsValue::JIT_KIND_MASK) < JsValue::JIT_FIRST_POINTER_TAG
            && let Some(right) = rhs_val.as_string_borrowed()
            && right.len() <= numeric_concat_limit
        {
            match lhs_val.variant() {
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

struct Concat3Last {
    a_bits: u64,
    b_bits: u64,
    c_bits: u64,
    // Keep all three input strings alive so their raw pointer bits cannot be freed and
    // reused by a different string allocation while cached here.
    _inputs: [JsString; 3],
    result: JsString,
}

thread_local! {
    static CONCAT3_LAST: std::cell::UnsafeCell<Option<Concat3Last>> =
        const { std::cell::UnsafeCell::new(None) };
}

#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn build_concat_strings_3(a_bits: u64, b_bits: u64, c_bits: u64) -> Option<JsString> {
    if let Ok(Some(hit)) = CONCAT3_LAST.try_with(|cell| {
        // SAFETY: Thread-local and non-reentrant; `JsString::clone` never calls back here.
        let cached = unsafe { &*cell.get() };
        if let Some(entry) = cached
            && entry.a_bits == a_bits
            && entry.b_bits == b_bits
            && entry.c_bits == c_bits
        {
            Some(entry.result.clone())
        } else {
            None
        }
    }) {
        return Some(hit);
    }
    unsafe { build_concat_strings_3_miss(a_bits, b_bits, c_bits) }
}

#[cold]
#[inline(never)]
unsafe fn build_concat_strings_3_miss(a_bits: u64, b_bits: u64, c_bits: u64) -> Option<JsString> {
    fn concat(parts: [JsStr<'_>; 3]) -> Option<JsString> {
        use crate::builtins::string::String as StringBuiltIn;

        let first_two =
            StringBuiltIn::checked_concat_length(parts[0].len(), parts[1].len()).ok()?;
        StringBuiltIn::checked_concat_length(first_two, parts[2].len()).ok()?;
        Some(JsString::concat_array(&parts))
    }

    // SAFETY: caller guarantees all three words hold live `JsValue` bit patterns.
    unsafe {
        let a_val = value_from_bits(&a_bits);
        let b_val = value_from_bits(&b_bits);
        let c_val = value_from_bits(&c_bits);
        let a_str = a_val.as_string_borrowed();
        let b_str = b_val.as_string_borrowed();
        let c_str = c_val.as_string_borrowed();
        if let (Some(sa), Some(sb), Some(sc)) = (&a_str, &b_str, &c_str) {
            let result = concat([sa.as_str(), sb.as_str(), sc.as_str()])?;
            if result.len() <= 256 {
                let entry = Concat3Last {
                    a_bits,
                    b_bits,
                    c_bits,
                    _inputs: [
                        JsString::clone(sa),
                        JsString::clone(sb),
                        JsString::clone(sc),
                    ],
                    result: result.clone(),
                };
                // Drop any replaced entry outside the `UnsafeCell` borrow.
                let old = CONCAT3_LAST
                    .try_with(|cell| (*cell.get()).replace(entry))
                    .ok()
                    .flatten();
                drop(old);
            }
            return Some(result);
        }
        let mut buf_a = [0u8; 16];
        let mut buf_b = [0u8; 16];
        let mut buf_c = [0u8; 16];
        let mut a_or_b_string = false;
        let sa = if let Some(s) = &a_str {
            a_or_b_string = true;
            s.as_str()
        } else {
            let n = a_val.as_i32()?;
            JsStr::latin1(format_i32_latin1(n, &mut buf_a))
        };
        let sb = if let Some(s) = &b_str {
            a_or_b_string = true;
            s.as_str()
        } else {
            let n = b_val.as_i32()?;
            JsStr::latin1(format_i32_latin1(n, &mut buf_b))
        };
        if !a_or_b_string {
            return None;
        }
        let sc = if let Some(s) = &c_str {
            s.as_str()
        } else {
            let n = c_val.as_i32()?;
            JsStr::latin1(format_i32_latin1(n, &mut buf_c))
        };
        concat([sa, sb, sc])
    }
}

extern "C" fn concat_strings_3(
    activation: *mut Activation,
    a_bits: u64,
    b_bits: u64,
    c_bits: u64,
) -> *const JsValue {
    // SAFETY: live operand words stay valid for the activation.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return ptr::null();
    }
    let Some(result) = (unsafe { build_concat_strings_3(a_bits, b_bits, c_bits) }) else {
        return ptr::null();
    };
    unsafe { (&*activation).roots.push(JsValue::from(result)) }
}

extern "C" fn concat_strings_3_into_slot(
    owner_gc_box: *mut u8,
    slot: *mut JsValue,
    a_bits: u64,
    b_bits: u64,
    c_bits: u64,
) -> u8 {
    // SAFETY: live operand words stay valid for the activation; `slot` points
    // into an unescaped heap-owned object literal rooted by the activation.
    let Some(result) = (unsafe { build_concat_strings_3(a_bits, b_bits, c_bits) }) else {
        return 0;
    };
    unsafe {
        debug_assert!((*slot).is_undefined());
        mark_object_storage_non_gc_owned(owner_gc_box);
        ptr::write(slot, JsValue::from(result));
    }
    1
}

/// Both String(value) and template substitution convert non-symbol primitives
/// the same way. Objects and symbols resume the appropriate bytecode instead.
/// A template result must outlive a potentially borrowed property or binding.
/// Returns `0` on failure (a valid `JsString` word is never `0`).
extern "C" fn to_string_primitive<const ROOT_STRING: bool>(
    activation: *mut Activation,
    bits: u64,
) -> u64 {
    // SAFETY: `bits` is a live `JsValue` word. Avoid touching objects,
    // including virtual objects with no materialized backing.
    let kind = bits & JsValue::JIT_KIND_MASK;
    if kind == JsValue::JIT_FIRST_POINTER_TAG {
        return 0;
    }
    let value = unsafe { value_from_bits(&bits) };
    if value.is_string() {
        if ROOT_STRING {
            // SAFETY: The activation is live, and push returns null if full.
            let owner = unsafe { (*activation).roots.push(value.clone()) };
            return if owner.is_null() { 0 } else { bits };
        }
        return bits;
    }
    if value.is_symbol() {
        return 0;
    }
    // SAFETY: The activation is live. Avoid formatting if the result cannot be rooted.
    if unsafe { (*activation).roots.len.get() } >= MAX_ROOTS {
        return 0;
    }
    let Ok(string) = value.variant().into_primitive_string() else {
        return 0;
    };
    let is_static = string.is_static();
    let result = JsValue::from(string);
    let result_bits = result.jit_bits();
    if is_static {
        // Static strings have no heap refcount and live forever, so they need no root slot.
        return result_bits;
    }
    // SAFETY: The activation is live, and push returns null if full.
    let owner = unsafe { (*activation).roots.push(result) };
    if owner.is_null() { 0 } else { result_bits }
}

/// Convert a non-object, non-symbol, non-bigint JS primitive to a `Number`.
/// Returns `JsValue::null().jit_bits()` on failure (a valid Number is never `null`).
extern "C" fn to_number_primitive(bits: u64) -> u64 {
    let kind = bits & JsValue::JIT_KIND_MASK;
    if kind == JsValue::JIT_INT32_TAG {
        return bits;
    }
    // SAFETY: `bits` is a live `JsValue` word.
    let value = unsafe { value_from_bits(&bits) };
    if value.is_number() {
        return bits;
    }
    if kind == JsValue::JIT_STRING_TAG {
        let Some(string) = value.as_string_borrowed() else {
            return JsValue::null().jit_bits();
        };
        if let Some(bytes) = string.as_str().as_latin1()
            && !bytes.is_empty()
            && bytes.len() <= 9
            && bytes[0].is_ascii_digit()
            && (bytes.len() == 1 || bytes[0] != b'0')
        {
            let mut val: u32 = 0;
            let mut all_digits = true;
            for &b in bytes {
                let d = b.wrapping_sub(b'0');
                if d > 9 {
                    all_digits = false;
                    break;
                }
                val = val * 10 + u32::from(d);
            }
            if all_digits {
                return JsValue::new(val as i32).jit_bits();
            }
        }
        return JsValue::new(string.to_number()).jit_bits();
    }
    if bits == JsValue::undefined().jit_bits() {
        return JsValue::nan().jit_bits();
    }
    if bits == JsValue::null().jit_bits() || bits == JsValue::new(false).jit_bits() {
        return JsValue::new(0_i32).jit_bits();
    }
    if bits == JsValue::new(true).jit_bits() {
        return JsValue::new(1_i32).jit_bits();
    }
    JsValue::null().jit_bits()
}

extern "C" fn write_slot(slot: *mut JsValue, bits: u64) {
    // SAFETY: the guards verified a counted data slot (environment binding or dense array).
    // Clone its source before replacing it.
    unsafe {
        let value = Value::from_bits(bits).clone_value();
        (&mut *slot).overwrite(value);
    }
}

extern "C" fn write_dense_element_slot(
    owner_gc_box: *mut u8,
    hdr: *mut u8,
    slot: *mut JsValue,
    bits: u64,
) {
    // SAFETY: the guards verified an unborrowed heap-owned `DenseElementVec` slot inside
    // `owner_gc_box` whose header is `hdr`.
    unsafe {
        let src = value_from_bits(&bits);
        let is_obj = src.is_object();
        if src.is_non_gc_owned() {
            crate::object::DenseElementVec::set_has_non_gc_owned_raw(hdr);
            // SAFETY: `owner_gc_box` is the live 8-byte-aligned enclosing `GcBox` for `hdr`.
            #[allow(clippy::cast_ptr_alignment)]
            let cap = owner_gc_box
                .add(JsObject::JIT_STORAGE_CAPACITY_OFFSET)
                .cast::<u32>();
            *cap &= !ObjectStorage::JIT_CLEAN_INDEXED_CLASS_MASK;
        }
        let new_slot = src.clone_uncounted_object_slot();
        let slot_md = slot.cast::<std::mem::ManuallyDrop<JsValue>>();
        let mut old = slot_md.read();
        slot_md.write(new_slot);
        JsValue::drop_uncounted_object_slot(&mut old);
        if is_obj {
            boa_gc::write_barrier_raw(ptr::NonNull::new_unchecked(owner_gc_box));
        }
    }
}

extern "C" fn write_object_slot(owner_gc_box: *mut u8, slot: *mut JsValue, bits: u64) {
    // SAFETY: the guards verified an ordinary unborrowed heap-owned `ObjectStorage` slot inside
    // `owner_gc_box`.
    unsafe {
        let src = value_from_bits(&bits);
        let is_obj = src.is_object();
        if src.is_non_gc_owned() {
            mark_object_storage_non_gc_owned(owner_gc_box);
        }
        let new_slot = src.clone_uncounted_object_slot();
        let slot_md = slot.cast::<std::mem::ManuallyDrop<JsValue>>();
        let mut old = slot_md.read();
        slot_md.write(new_slot);
        JsValue::drop_uncounted_object_slot(&mut old);
        if is_obj {
            boa_gc::write_barrier_raw(ptr::NonNull::new_unchecked(owner_gc_box));
        }
    }
}

extern "C" fn write_new_object_slot(owner_gc_box: *mut u8, slot: *mut JsValue, bits: u64) {
    // SAFETY: the guards verified an ordinary unborrowed object with spare heap-owned storage
    // capacity at `slot` (index == length < capacity). Initialize the uninitialized slot before
    // bumping `storage.length`.
    unsafe {
        let src = value_from_bits(&bits);
        let is_obj = src.is_object();
        if src.is_non_gc_owned() {
            mark_object_storage_non_gc_owned(owner_gc_box);
        }
        let new_slot = src.clone_uncounted_object_slot();
        slot.cast::<std::mem::ManuallyDrop<JsValue>>()
            .write(new_slot);
        if is_obj {
            boa_gc::write_barrier_raw(ptr::NonNull::new_unchecked(owner_gc_box));
        }
    }
}

pub(super) fn verify_field_reps_inner(deps: &emit::FieldRepDeps, cur: u64) -> bool {
    if deps.verified_gen.get() == cur {
        return true;
    }
    for dep in &deps.deps {
        if !dep.is_valid() {
            return false;
        }
    }
    deps.verified_gen.set(cur);
    for st in &deps.lean_callees {
        let art_ptr = st.lean_artifact.get();
        if art_ptr.is_null() {
            continue;
        }
        // SAFETY: `lean_artifact` is non-null only while that `Artifact` is active
        // in `Tier.functions` (cleared on disable, retire, or replacement).
        let callee_art = unsafe { &*art_ptr };
        if !verify_field_reps_inner(&callee_art.dependencies.field_reps, cur) {
            st.clear_lean();
        }
    }
    true
}

/// Cold check invoked when `FIELD_REP_GEN` changed since this artifact last
/// verified its `SharedShape` field-representation assumptions. Returns `1` if
/// all dependencies still hold (refreshing `deps.verified_gen` and recursively
/// verifying direct lean callees), or `0` to deopt.
#[cold]
#[inline(never)]
pub(super) extern "C" fn verify_field_reps(deps_ptr: *const emit::FieldRepDeps) -> u8 {
    // SAFETY: `deps_ptr` is owned by the live `Artifact`'s `Dependencies`.
    let deps = unsafe { &*deps_ptr };
    let cur = crate::object::shape::shared_shape::FIELD_REP_GEN
        .load(std::sync::atomic::Ordering::Relaxed);
    u8::from(verify_field_reps_inner(deps, cur))
}

pub(super) fn verify_const_deps_inner(
    deps: &emit::ConstDeps,
    cur_gen: u64,
    activation: *mut Activation,
    is_root: bool,
) -> bool {
    if deps.verified_gen.get() == cur_gen {
        return true;
    }
    for dep in &deps.deps {
        if !dep.is_valid() {
            deps.failed.set(true);
            if is_root
                && !activation.is_null()
                && let Some((obj_addr, slot_idx)) = dep.mutated_global()
            {
                unsafe {
                    (*activation).mutated_global_object = obj_addr;
                    (*activation).mutated_global_index = slot_idx as usize;
                }
            }
            return false;
        }
    }
    let cache_ptr = deps.const_mask_cache.get();
    if !cache_ptr.is_null() {
        // SAFETY: `cache_ptr` points into the same live `Artifact`'s `Dependencies`.
        let cache = unsafe { &*cache_ptr };
        let mut val = cache.get();
        if val.generation != cur_gen {
            val.generation = cur_gen;
            val.masks = [0; 4];
            val.primary_holder_data = 0;
            cache.set(val);
        }
    }
    deps.verified_gen.set(cur_gen);
    for st in &deps.lean_callees {
        let art_ptr = st.lean_artifact.get();
        if art_ptr.is_null() {
            continue;
        }
        // SAFETY: `lean_artifact` is non-null only while that `Artifact` is active
        // in `Tier.functions` (cleared on disable, retire, or replacement).
        let callee_art = unsafe { &*art_ptr };
        if !verify_const_deps_inner(
            &callee_art.dependencies.const_deps,
            cur_gen,
            activation,
            false,
        ) {
            st.clear_lean();
        }
    }
    true
}

/// Re-verifies every compile-time [`emit::ConstDep`] assumption for an artifact
/// (and recursively for any direct lean callees) after `Tier::const_gen` advances.
/// Returns `1` if all dependencies still hold (updating `deps.verified_gen`), or
/// `0` to deopt (recording `mutated_global` and setting `deps.failed` so the
/// artifact retires and recompiles).
#[cold]
#[inline(never)]
pub(super) extern "C" fn verify_const_deps(
    activation: *mut Activation,
    deps_ptr: *const emit::ConstDeps,
    const_gen_ptr: *const u64,
) -> u8 {
    // SAFETY: `deps_ptr` is owned by the live `Artifact`'s `Dependencies`;
    // `const_gen_ptr` points to `Tier::const_gen`; `activation` is live for this call.
    let deps = unsafe { &*deps_ptr };
    let cur_gen = unsafe { *const_gen_ptr };
    u8::from(verify_const_deps_inner(deps, cur_gen, activation, true))
}

pub(super) fn binding_env_unpoisoned_ref(
    callee: *const JsValue,
    global_env: &Gc<DeclarativeEnvironment>,
) -> bool {
    let Some(object) = (unsafe { callee.as_ref() }).and_then(JsValue::as_object_borrowed) else {
        return false;
    };
    let Some(ordinary) = object.try_downcast_ref::<OrdinaryFunction>() else {
        return false;
    };
    ordinary
        .environments
        .current_declarative_ref(global_env)
        .is_some_and(|environment| !environment.with() && !environment.poisoned())
}

static ALWAYS_POISONED: u8 = 1;

#[inline]
unsafe fn value_from_bits(bits: &u64) -> &JsValue {
    unsafe { &*ptr::from_ref(bits).cast::<JsValue>() }
}

#[inline]
unsafe fn object_value_from_bits(bits: &u64) -> Option<&JsValue> {
    if (*bits & JsValue::JIT_KIND_MASK) == JsValue::JIT_FIRST_POINTER_TAG {
        Some(unsafe { &*ptr::from_ref(bits).cast::<JsValue>() })
    } else {
        None
    }
}

pub(super) extern "C" fn binding_env_poison_flag(
    function: *const Function,
    callee_bits: u64,
) -> *const u8 {
    // SAFETY: metadata and live callee bits remain live for the activation.
    let function = unsafe { &*function };
    let Some(object) =
        (unsafe { object_value_from_bits(&callee_bits) }).and_then(JsValue::as_object_borrowed)
    else {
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
    let Some(ordinary) = object.try_downcast_ref::<OrdinaryFunction>() else {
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

/// The realm keeps the environment alive, but later scripts can grow its
/// binding storage. Resolve the current slot only after the environment guard.
extern "C" fn global_declarative_slot(
    environment: *const DeclarativeEnvironment,
    index: usize,
) -> *const JsValue {
    // SAFETY: the compiled function keeps its realm alive for the activation.
    unsafe { &*environment }
        .jit_slot(index as u32)
        .unwrap_or(ptr::null())
}

extern "C" fn global(
    activation: *mut Activation,
    function: *const Function,
    callee_bits: u64,
    cache: usize,
) -> *const JsValue {
    // SAFETY: metadata and live callee bits remain live for the activation.
    let function = unsafe { &*function };
    let unpoisoned = if function.code().has_function_scope() && !function.plan.lazy_vm_env {
        let ctx = unsafe { &*(*activation).context };
        unsafe { current_frame_environments(activation, ctx) }
            .current_declarative_ref(function.realm.environment())
            .is_some_and(|environment| !environment.with() && !environment.poisoned())
    } else {
        let callee_ref =
            unsafe { object_value_from_bits(&callee_bits) }.map_or(ptr::null(), ptr::from_ref);
        binding_env_unpoisoned_ref(callee_ref, function.realm.environment())
    };
    if !unpoisoned {
        return ptr::null();
    }
    let global = function.realm.global_object();
    if !global.uses_ordinary_property_reads() {
        return ptr::null();
    }
    let ic = &function.code().ic[cache];
    let fast = global
        .try_borrow()
        .ok()
        .and_then(|object| ic.read_data(&object));
    let value = match fast {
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
    };
    // SAFETY: the activation is live and owns the next uninitialized slot.
    value.map_or(ptr::null(), |value| unsafe {
        (&*activation).roots.push(value)
    })
}

extern "C" fn write_global(function: *const Function, cache: usize, bits: u64) -> u8 {
    // SAFETY: metadata and source word remain live for the activation.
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
    let slot_index = slot.index as usize;
    if slot_index >= object.properties().storage.len() {
        return 0;
    }
    let value = unsafe { Value::from_bits(bits).clone_value() };
    object.properties_mut().storage.set(slot_index, value);
    1
}

extern "C" fn write_global_declarative(function: *const Function, binding: usize, bits: u64) -> u8 {
    // SAFETY: metadata and source word remain live for the activation.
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
    let value = unsafe { Value::from_bits(bits).clone_value() };
    dest.overwrite(value);
    1
}

/// Per-site monomorphic inline cache for `GetPrivate` / `SetPrivate` in
/// optimizing JIT code. Validated against `PRIVATE_ELEMENTS_EPOCH`, `callee_bits`,
/// and `obj_bits` before dereferencing `slot_ptr`.
#[repr(C)]
pub(super) struct PrivateFieldSiteCache {
    pub(super) epoch: Cell<u64>,
    pub(super) callee_bits: Cell<u64>,
    pub(super) obj_bits: Cell<u64>,
    pub(super) slot_ptr: Cell<*mut crate::object::PrivateSlot>,
}

impl PrivateFieldSiteCache {
    pub(super) const fn new() -> Self {
        Self {
            epoch: Cell::new(0),
            callee_bits: Cell::new(0),
            obj_bits: Cell::new(0),
            slot_ptr: Cell::new(ptr::null_mut()),
        }
    }
}

/// Zero-GC fast path for `GetPrivateField` that also populates `site_cache`
/// for inline Cranelift loads when the target is a private data field.
/// Writes `[value_bits, slot_ptr_or_zero]` into `out_bits[0..2]`.
extern "C" fn get_private_field_cached(
    code: *const CodeBlock,
    index: usize,
    callee_bits: u64,
    obj_bits: u64,
    site_cache: *const PrivateFieldSiteCache,
    out_bits: *mut u64,
) -> u8 {
    // SAFETY: `code`, `site_cache`, `callee_bits`, `obj_bits`, and `out_bits`
    // remain live and valid for the duration of this synchronous helper call.
    let code = unsafe { &*code };
    let Some(callee_val) = (unsafe { object_value_from_bits(&callee_bits) }) else {
        return 0;
    };
    let Some(callee_obj) = callee_val.as_object_borrowed() else {
        return 0;
    };
    let Some(ordinary) = callee_obj.try_downcast_ref::<OrdinaryFunction>() else {
        return 0;
    };
    let Some(obj_val) = (unsafe { object_value_from_bits(&obj_bits) }) else {
        return 0;
    };
    let Some(obj) = obj_val.as_object_borrowed() else {
        return 0;
    };
    let cache = &code.private_name_caches[index];
    let Some((kind_tag, key_or_brand, depth, slot)) = ordinary
        .environments
        .resolve_private_fast(code.constant_string_ref(cache.name as usize), cache)
    else {
        return 0;
    };
    let (bits, slot_ptr_word) = match kind_tag {
        crate::environments::PRIVATE_KIND_FIELD => {
            let Some(slot_ptr) =
                obj.try_find_private_field_slot_cached(key_or_brand, cache.slot_hint())
            else {
                return 0;
            };
            let site_cache = unsafe { &*site_cache };
            site_cache
                .epoch
                .set(crate::object::private_elements_epoch());
            site_cache.callee_bits.set(callee_bits);
            site_cache.obj_bits.set(obj_bits);
            site_cache.slot_ptr.set(slot_ptr);
            // SAFETY: `slot_ptr` is live in `PRIVATE_ELEMENTS` for `obj`.
            (
                unsafe { (*slot_ptr).value.jit_bits() },
                slot_ptr as usize as u64,
            )
        }
        crate::environments::PRIVATE_KIND_METHOD
            if obj.has_private_key_cached(key_or_brand, cache.slot_hint()) == Some(true) =>
        {
            let Some(bits) = ordinary
                .environments
                .resolve_private_method_jit_bits_at(depth, slot)
            else {
                return 0;
            };
            (bits, 0)
        }
        _ => return 0,
    };
    // SAFETY: Caller supplies an aligned writable `[u64; 2]` buffer.
    unsafe {
        out_bits.write(bits);
        out_bits.add(1).write(slot_ptr_word);
    }
    1
}

/// Zero-GC fast path for `SetPrivateField` that also populates `site_cache`
/// for inline Cranelift primitive writes.
extern "C" fn set_private_field_cached(
    code: *const CodeBlock,
    index: usize,
    callee_bits: u64,
    obj_bits: u64,
    value_bits: u64,
    site_cache: *const PrivateFieldSiteCache,
) -> u8 {
    // SAFETY: `code`, `site_cache`, `callee_bits`, `obj_bits`, and `value_bits`
    // remain live and valid for the duration of this synchronous helper call.
    let code = unsafe { &*code };
    let Some(callee_val) = (unsafe { object_value_from_bits(&callee_bits) }) else {
        return 0;
    };
    let Some(callee_obj) = callee_val.as_object_borrowed() else {
        return 0;
    };
    let Some(ordinary) = callee_obj.try_downcast_ref::<OrdinaryFunction>() else {
        return 0;
    };
    let Some(obj_val) = (unsafe { object_value_from_bits(&obj_bits) }) else {
        return 0;
    };
    let Some(obj) = obj_val.as_object_borrowed() else {
        return 0;
    };
    let cache = &code.private_name_caches[index];
    let Some((crate::environments::PRIVATE_KIND_FIELD, key, _, _)) = ordinary
        .environments
        .resolve_private_fast(code.constant_string_ref(cache.name as usize), cache)
    else {
        return 0;
    };
    let Some(slot_ptr) = obj.try_find_private_field_slot_cached(key, cache.slot_hint()) else {
        return 0;
    };
    let site_cache = unsafe { &*site_cache };
    site_cache
        .epoch
        .set(crate::object::private_elements_epoch());
    site_cache.callee_bits.set(callee_bits);
    site_cache.obj_bits.set(obj_bits);
    site_cache.slot_ptr.set(slot_ptr);
    let value = unsafe { Value::from_bits(value_bits).clone_value() };
    // SAFETY: `slot_ptr` points to a live `PrivateSlot` in `PRIVATE_ELEMENTS` for `obj`.
    let old = unsafe { ptr::replace(&raw mut (*slot_ptr).value, value) };
    drop(old);
    1
}

/// Zero-GC fast path for `GetPrivateField` on an already-object receiver.
///
/// Writes raw uncloned NaN-boxed `JsValue` bits to `*out_bits` and returns `1` on hit
/// (private field or private method), or `0` when generated code must deopt.
extern "C" fn get_private_field(
    code: *const CodeBlock,
    index: usize,
    callee_bits: u64,
    obj_bits: u64,
    out_bits: *mut u64,
) -> u8 {
    // SAFETY: `code` is owned by the compiled `Function` for the artifact's lifetime,
    // `callee_bits` and `obj_bits` are live values on the active JIT frame, and `out_bits`
    // is a valid aligned stack slot.
    let code = unsafe { &*code };
    let Some(callee_val) = (unsafe { object_value_from_bits(&callee_bits) }) else {
        return 0;
    };
    let Some(callee_obj) = callee_val.as_object_borrowed() else {
        return 0;
    };
    let Some(ordinary) = callee_obj.try_downcast_ref::<OrdinaryFunction>() else {
        return 0;
    };
    let Some(obj_val) = (unsafe { object_value_from_bits(&obj_bits) }) else {
        return 0;
    };
    let Some(obj) = obj_val.as_object_borrowed() else {
        return 0;
    };
    let cache = &code.private_name_caches[index];
    let Some((kind_tag, key_or_brand, depth, slot)) = ordinary
        .environments
        .resolve_private_fast(code.constant_string_ref(cache.name as usize), cache)
    else {
        return 0;
    };
    let bits = match kind_tag {
        crate::environments::PRIVATE_KIND_FIELD => {
            obj.try_get_private_field_jit_bits_cached(key_or_brand, cache.slot_hint())
        }
        crate::environments::PRIVATE_KIND_METHOD => {
            if obj.has_private_key_cached(key_or_brand, cache.slot_hint()) == Some(true) {
                ordinary
                    .environments
                    .resolve_private_method_jit_bits_at(depth, slot)
            } else {
                None
            }
        }
        _ => None,
    };
    let Some(bits) = bits else {
        return 0;
    };
    // SAFETY: Caller supplies an aligned writable `*mut u64`.
    unsafe { out_bits.write(bits) };
    1
}

/// Zero-GC fast path for `SetPrivateField` on an already-object receiver.
///
/// Returns `1` on hit (private field updated in place), or `0` when generated code must deopt.
extern "C" fn set_private_field(
    code: *const CodeBlock,
    index: usize,
    callee_bits: u64,
    obj_bits: u64,
    value_bits: u64,
) -> u8 {
    // SAFETY: `code` is owned by the compiled `Function` for the artifact's lifetime,
    // and `callee_bits`, `obj_bits`, `value_bits` are live values on the active JIT frame.
    let code = unsafe { &*code };
    let Some(callee_val) = (unsafe { object_value_from_bits(&callee_bits) }) else {
        return 0;
    };
    let Some(callee_obj) = callee_val.as_object_borrowed() else {
        return 0;
    };
    let Some(ordinary) = callee_obj.try_downcast_ref::<OrdinaryFunction>() else {
        return 0;
    };
    let Some(obj_val) = (unsafe { object_value_from_bits(&obj_bits) }) else {
        return 0;
    };
    let Some(obj) = obj_val.as_object_borrowed() else {
        return 0;
    };
    let cache = &code.private_name_caches[index];
    let Some((crate::environments::PRIVATE_KIND_FIELD, key, _, _)) = ordinary
        .environments
        .resolve_private_fast(code.constant_string_ref(cache.name as usize), cache)
    else {
        return 0;
    };
    let value = unsafe { Value::from_bits(value_bits).clone_value() };
    u8::from(
        obj.try_set_private_field_cached(key, value, cache.slot_hint())
            .is_ok(),
    )
}

/// Zero-GC fast path for `InPrivate` (`#name in rhs`) on an object receiver.
///
/// Returns `0` for `false`, `1` for `true`, and `2` when generated code must deopt.
extern "C" fn in_private(
    code: *const CodeBlock,
    index: usize,
    callee_bits: u64,
    rhs_bits: u64,
) -> u8 {
    // SAFETY: `code` is owned by the compiled `Function` for the artifact's lifetime,
    // and `callee_bits`, `rhs_bits` are live values on the active JIT frame.
    let code = unsafe { &*code };
    let Some(callee_val) = (unsafe { object_value_from_bits(&callee_bits) }) else {
        return 2;
    };
    let Some(callee_obj) = callee_val.as_object_borrowed() else {
        return 2;
    };
    let Some(ordinary) = callee_obj.try_downcast_ref::<OrdinaryFunction>() else {
        return 2;
    };
    let Some(rhs_val) = (unsafe { object_value_from_bits(&rhs_bits) }) else {
        return 2;
    };
    let Some(rhs_obj) = rhs_val.as_object_borrowed() else {
        return 2;
    };
    let cache = &code.private_name_caches[index];
    let Some((_, key_or_brand, _, _)) = ordinary
        .environments
        .resolve_private_fast(code.constant_string_ref(cache.name as usize), cache)
    else {
        return 2;
    };
    match rhs_obj.has_private_key_cached(key_or_brand, cache.slot_hint()) {
        Some(found) => u8::from(found),
        None => 2,
    }
}

/// Zero-GC fallback for `lhs instanceof rhs`.
/// Returns `0` for `false`, `1` for `true`, and `2` when generated code must deopt.
extern "C" fn instance_of(cache: *const InstanceOfCache, lhs_bits: u64, rhs_bits: u64) -> u8 {
    // SAFETY: cache lives in the artifact's dependencies and live object bits stay valid
    // for the entire activation.
    let cache = unsafe { &*cache };
    let Some(rhs_val) = (unsafe { object_value_from_bits(&rhs_bits) }) else {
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
    let Some(lhs_obj) =
        (unsafe { object_value_from_bits(&lhs_bits) }).and_then(JsValue::as_object_borrowed)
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
        && let Some(lhs_shared) = lhs_borrow.shape().to_shared()
        && lhs_shared.is_ordinary_named_reads()
        && lhs_shared.prototype().as_ref() == Some(&expected)
    {
        let mut lhs_shape_id = lhs_shared.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET;
        if lhs_borrow.shape().has_inline_storage() {
            lhs_shape_id |= Shape::JIT_INLINE_STORAGE_BIT;
        }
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
                let miss_shared = lhs_obj.try_borrow().ok().and_then(|borrow| {
                    let inline = borrow.shape().has_inline_storage();
                    borrow.shape().to_shared().map(|s| (s, inline))
                });
                if let Some((lhs_shared, lhs_inline)) = miss_shared
                    && lhs_shared.is_ordinary_named_reads()
                {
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
                        let mut lhs_shape_id =
                            lhs_shared.to_addr_usize() - SharedShape::JIT_VALUE_OFFSET;
                        if lhs_inline {
                            lhs_shape_id |= Shape::JIT_INLINE_STORAGE_BIT;
                        }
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

/// Resolves the live lexical `this` binding for a `ThisMode::Lexical` closure
/// from the environments captured on `callee_bits`.
///
/// Writes the NaN-boxed `JsValue` bits to `out_bits` and returns `1` on success,
/// or returns `0` when generated code must deopt to the interpreter (e.g. an
/// uninitialized derived-constructor `this` binding, active object borrow, or
/// non-ordinary/cross-realm callee).
extern "C" fn lexical_this(function: *const Function, callee_bits: u64, out_bits: *mut u64) -> u8 {
    // SAFETY: `function` stays live for the artifact's lifetime, `callee_bits` is
    // a live value on the active JIT frame, and `out_bits` is an aligned writable slot.
    let function = unsafe { &*function };
    let Some(object) =
        (unsafe { object_value_from_bits(&callee_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    let Some(ordinary) = object.try_downcast_ref::<OrdinaryFunction>() else {
        return 0;
    };
    if *ordinary.realm() != function.realm {
        return 0;
    }
    let Some(bits) = ordinary
        .environments
        .jit_this_binding_bits(ordinary.realm().global_this())
    else {
        return 0;
    };
    // SAFETY: Caller supplies an aligned writable `*mut u64`.
    unsafe { out_bits.write(bits) };
    1
}

/// The address of an initialized binding in an environment that the live callee
/// closure captured, or null when generated code has to leave for the interpreter.
/// An index beyond the captured environments names a scope that the function
/// itself pushes. The captured stack has no such environment.
extern "C" fn captured_slot(
    function: *const Function,
    callee_bits: u64,
    binding: usize,
) -> *const JsValue {
    // SAFETY: metadata and live callee bits remain live for the activation.
    let function = unsafe { &*function };
    let Some(object) =
        (unsafe { object_value_from_bits(&callee_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return ptr::null();
    };
    let Some(ordinary) = object.try_downcast_ref::<OrdinaryFunction>() else {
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
    callee_bits: u64,
    binding: usize,
    bits: u64,
) -> u8 {
    // SAFETY: metadata, live callee bits, and source word remain live for the activation.
    let function = unsafe { &*function };
    let Some(object) =
        (unsafe { object_value_from_bits(&callee_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    let Some(ordinary) = object.try_downcast_ref::<OrdinaryFunction>() else {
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
    let value = unsafe { Value::from_bits(bits).clone_value() };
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
) -> u8 {
    // SAFETY: activation, context, function metadata, and source word remain live.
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
    let value = unsafe { Value::from_bits(bits).clone_value() };
    u8::from(environment.jit_write_slot(locator.binding_index(), value))
}

#[repr(C)]
pub(super) struct FrameBindingInit {
    pub(super) binding: usize,
    pub(super) bits: u64,
    pub(super) slot_out: *const JsValue,
}

pub(super) const FRAME_BINDING_INIT_DEF_VAR: usize = 1_usize << (usize::BITS - 1);
pub(super) const FRAME_BINDING_INIT_WANT_SLOT: usize = 1_usize << (usize::BITS - 2);
const FRAME_BINDING_INIT_FLAGS: usize = FRAME_BINDING_INIT_DEF_VAR | FRAME_BINDING_INIT_WANT_SLOT;

extern "C" fn init_frame_binding(
    activation: *mut Activation,
    function: *const Function,
    binding: usize,
    bits: u64,
) -> *const JsValue {
    // SAFETY: activation, context, function metadata, and source word remain live.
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
    let value = unsafe { Value::from_bits(bits).clone_value() };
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
                        let value = unsafe { Value::from_bits(item.bits).clone_value() };
                        func_env.set(bidx, value);
                    }
                    if want_slot {
                        item.slot_out = func_env.jit_slot(bidx).unwrap_or(ptr::null());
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
            let value = unsafe { Value::from_bits(item.bits).clone_value() };
            environment.set(bidx, value);
        }
        if want_slot {
            item.slot_out = environment.jit_slot(bidx).unwrap_or(ptr::null());
        }
    }
    1
}

fn fill_captured_slots_from(
    realm: &crate::realm::Realm,
    environments: &crate::environments::EnvironmentStack,
    bindings: &[CapturedBinding],
    out: &mut [*const JsValue],
) -> Option<*const u8> {
    let current_env = environments
        .current_declarative_ref(realm.environment())
        .filter(|environment| !environment.with() && !environment.poisoned())?;
    // The compiler groups captures by scope. Resolve each live environment
    // once, and let the caller clear the entire batch on any failed lookup.
    let mut index = 0;
    while index < bindings.len() {
        let scope = bindings[index].scope;
        let Environment::Declarative(env) = environments.get(scope as usize)? else {
            return None;
        };
        let function = env.kind().as_function();
        if function.is_some() && env.poisoned() {
            return None;
        }
        while index < bindings.len() && bindings[index].scope == scope {
            let binding = bindings[index].index;
            out[index] = if let Some(function) = function {
                function.jit_slot(binding)?
            } else {
                env.jit_slot(binding)?
            };
            index += 1;
        }
    }
    Some(current_env.jit_poison_flag().cast::<u8>())
}

extern "C" fn fetch_captured_slots_batch_cached(
    _activation: *mut Activation,
    function: *const Function,
    callee_bits: u64,
    cache_ptr: *const CapturedSlotsCache,
    local_slots_ptr: *mut *const JsValue,
) -> usize {
    // SAFETY: activation, function, callee bits, boxed cache, and optional
    // caller stack buffer stay live for the duration of this call.
    let cache = unsafe { &*cache_ptr };
    let count = cache.bindings.len();
    let total = count + 1;
    let use_local = !local_slots_ptr.is_null();
    let target_ptr = if use_local {
        local_slots_ptr
    } else {
        cache.slots_ptr()
    };
    let out_slots = unsafe { std::slice::from_raw_parts_mut(target_ptr, total) };
    let function = unsafe { &*function };
    let clear_on_fail = |cache: &CapturedSlotsCache, out_slots: &mut [*const JsValue]| {
        if !use_local || cache.callee_bits.get() == callee_bits {
            cache.callee_bits.set(0);
            cache.gc_epoch.set(0);
        }
        out_slots.fill(ptr::null());
    };
    let Some(object) =
        (unsafe { object_value_from_bits(&callee_bits) }).and_then(JsValue::as_object_borrowed)
    else {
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
    let Some(ordinary) = object.try_downcast_ref::<OrdinaryFunction>() else {
        clear_on_fail(cache, out_slots);
        return 0;
    };
    let Some(poison_flag) = fill_captured_slots_from(
        &function.realm,
        &ordinary.environments,
        &cache.bindings,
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
    let generation = crate::environments::env_layout_gen();
    let gc_epoch = boa_gc::jit::collection_epoch();
    if use_local {
        if cache.promote_immediately || cache.last_miss_callee.get() == callee_bits {
            // Promote into the shared cache so future / recursive invocations
            // hit inline without calling Rust.
            let cache_slots = unsafe { std::slice::from_raw_parts_mut(cache.slots_ptr(), total) };
            cache_slots.copy_from_slice(out_slots);
            cache.callee_bits.set(callee_bits);
            cache.generation.set(generation);
            cache.gc_epoch.set(gc_epoch);
        } else {
            cache.last_miss_callee.set(callee_bits);
        }
        local_slots_ptr as usize
    } else {
        cache.callee_bits.set(callee_bits);
        cache.generation.set(generation);
        cache.gc_epoch.set(gc_epoch);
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
    let callee_ref = unsafe { args.callee_val.as_js_value_ref() };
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
        }
    } else {
        for val in values.iter_mut() {
            val.bits = undef_bits;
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
            prototype
                .borrow_mut()
                .properties_mut()
                .write_slot(0, constructor.clone().into());
            constructor
        } else {
            templates.function().create(ordinary, [length, name])
        }
    } else {
        create_function_object_fast(code, ctx)
    };
    unsafe { (&*activation).push_object(closure) }
}

/// Materializes an elided local virtual closure on a cold deopt path, storing
/// the rooted `JsValue` inside `activation.exit_virtuals` so its pointer stays
/// valid and GC-rooted until exit capture finishes.
///
/// When `own_binding_index != u32::MAX`, also writes the closure into the
/// defining frame's active environment binding so re-entering the interpreter
/// sees the initialized closure binding.
pub(super) extern "C" fn materialize_virtual_closure(
    activation: *mut Activation,
    function: *const Function,
    fn_index: usize,
    fallback_callee_bits: u64,
    own_binding_index: u32,
) -> *const JsValue {
    boa_gc::with_gc_deferred(|| {
        // SAFETY: activation, function, and fallback_callee_bits stay live for the
        // duration of the cold deopt exit sequence.
        let function = unsafe { &*function };
        let code = function.code().constant_function(fn_index);
        let code = code.lazy_compiled.get().cloned().unwrap_or(code);
        let ctx = unsafe { &mut *(*activation).context };
        let environments = if let Some(envs) = unsafe { (*activation).active_environments.as_ref() }
        {
            Some(envs.snapshot_for_closure())
        } else if let Some(callee_val) = unsafe { object_value_from_bits(&fallback_callee_bits) }
            && let Some(callee_obj) = callee_val.as_object_borrowed()
            && let Some(ordinary) = callee_obj.try_downcast_ref::<OrdinaryFunction>()
        {
            Some(ordinary.environments.clone())
        } else {
            None
        };
        let closure = if let Some(environments) = environments {
            let name: JsValue = code.name().clone().into();
            let length: JsValue = code.length.into();
            let script_or_module = function
                .runnable
                .clone()
                .or_else(|| ctx.get_active_script_or_module());
            let has_prototype_property = code.has_prototype_property();
            let ordinary =
                OrdinaryFunction::new(code, environments, script_or_module, function.realm.clone());
            let templates = function.realm.intrinsics().templates();
            if has_prototype_property {
                let prototype = templates
                    .function_prototype()
                    .create(OrdinaryObject, [JsValue::undefined()]);
                let constructor = templates
                    .function_with_prototype()
                    .create(ordinary, [length, name, prototype.clone().into()]);
                prototype
                    .borrow_mut()
                    .properties_mut()
                    .write_slot(0, constructor.clone().into());
                constructor
            } else {
                templates.function().create(ordinary, [length, name])
            }
        } else {
            create_function_object_fast(code, ctx)
        };
        if own_binding_index != u32::MAX
            && let Some(own_idx) = function.plan.own_scope_stack_idx
            && let Some(envs) = unsafe { (*activation).active_environments.as_ref() }
            && let Some(Environment::Declarative(decl)) = envs.get(own_idx as usize)
        {
            decl.set(own_binding_index, JsValue::from(closure.clone()));
        }
        let boxed = Box::new(JsValue::from(closure));
        let ptr = ptr::from_ref(&*boxed);
        unsafe {
            (*activation).exit_virtuals.push(boxed);
        }
        ptr
    })
}

/// The `typeof` string of a value, as an entry of the tier's table of names.
extern "C" fn type_of(bits: u64, names: *const JsValue) -> *const JsValue {
    // SAFETY: `bits` is a live `JsValue` word. The table has `TYPE_NAMES` entries.
    unsafe {
        let value = value_from_bits(&bits);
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

#[inline]
pub(super) fn read_mapped_arguments_index(object: &JsObject, index: u32) -> Option<JsValue> {
    let object = object.try_borrow_as::<MappedArguments>()?;
    if let Some(value) = object.data().get(index) {
        return Some(value);
    }
    object.properties().get_indexed_data_property(index)
}

extern "C" fn read_property_by_string(
    activation: *mut Activation,
    receiver_bits: u64,
    key_bits: u64,
    out: *mut Value,
) -> u8 {
    // SAFETY: live receiver_bits and key_bits remain valid for the activation.
    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    let Some(key_str) = (unsafe { value_from_bits(&key_bits) }).as_string_borrowed() else {
        return 0;
    };
    if !object.uses_ordinary_named_reads() {
        return 0;
    }
    let is_numeric_prefix = key_str
        .code_unit_at(0)
        .is_some_and(|u| (u16::from(b'0')..=u16::from(b'9')).contains(&u));
    if is_numeric_prefix && matches!(PropertyKey::from(key_str.clone()), PropertyKey::Index(_)) {
        return 0;
    }

    let mut current_owned: Option<JsObject> = None;
    for depth in 0..8 {
        let cur: &JsObject = if depth == 0 {
            &object
        } else {
            let Some(ref owned) = current_owned else {
                // SAFETY: caller provides a valid writable Value slot.
                unsafe {
                    out.write(Value::from_bits(JsValue::undefined().jit_bits()));
                }
                return 1;
            };
            owned
        };
        if !cur.uses_ordinary_named_reads() {
            return 0;
        }
        let Ok(borrowed) = cur.try_borrow() else {
            return 0;
        };
        if let Some(slot) = borrowed.properties().shape.lookup_str(&key_str) {
            if slot.attributes.is_accessor_descriptor() {
                return 0;
            }
            let value = &borrowed.properties().storage[slot.index as usize];
            let bits = value.jit_bits();
            if (bits & JsValue::JIT_KIND_MASK) < JsValue::JIT_FIRST_POINTER_TAG {
                // SAFETY: caller provides a valid writable Value slot.
                unsafe {
                    out.write(Value::from_bits(bits));
                }
                return 1;
            }
            let cloned = value.clone();
            drop(borrowed);
            let rooted = unsafe { (*activation).push_value_bits(cloned) };
            if rooted == DEOPT_SENTINEL {
                return 0;
            }
            // SAFETY: caller provides a valid writable Value slot.
            unsafe {
                out.write(Value::from_bits(rooted));
            }
            return 1;
        }
        let next_proto = borrowed.prototype();
        drop(borrowed);
        current_owned = next_proto;
        if current_owned.is_none() {
            // SAFETY: caller provides a valid writable Value slot.
            unsafe {
                out.write(Value::from_bits(JsValue::undefined().jit_bits()));
            }
            return 1;
        }
    }
    0
}

extern "C" fn read_indexed(
    activation: *mut Activation,
    receiver_bits: u64,
    index: i32,
    out: *mut Value,
) -> u8 {
    if receiver_bits & JsValue::JIT_KIND_MASK == JsValue::JIT_STRING_TAG {
        if index < 0 {
            return 0;
        }
        // SAFETY: live receiver bits remain valid for the activation.
        let Some(string) = (unsafe { value_from_bits(&receiver_bits) }).as_string_borrowed() else {
            return 0;
        };
        let Some(unit) = string.code_unit_at(index as usize) else {
            return 0;
        };
        let ch = JsString::from_code_unit(unit);
        let is_static = ch.is_static();
        let value = JsValue::from(ch);
        let bits = value.jit_bits();
        if !is_static {
            // SAFETY: the activation is live and owns the next uninitialized slot.
            let owner = unsafe { (&*activation).roots.push(value) };
            if owner.is_null() {
                return 0;
            }
        }
        // SAFETY: caller provides a valid writable Value slot.
        unsafe {
            out.write(Value::from_bits(bits));
        }
        return 1;
    }
    // SAFETY: live receiver bits remain valid for the activation.
    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    if index < 0 {
        return 0;
    }
    let index_u32 = index as u32;
    let value = if object.uses_ordinary_property_reads() {
        let Ok(object) = object.try_borrow() else {
            return 0;
        };
        let idx = index as usize;
        match object.properties().indexed_properties().as_ref() {
            crate::object::IndexedPropertiesRef::DenseI32(values) => {
                let Some(&value) = values.get(idx) else {
                    return 0;
                };
                // SAFETY: caller provides a valid writable Value slot.
                unsafe {
                    out.write(Value::from_bits(JsValue::new(value).jit_bits()));
                }
                return 1;
            }
            crate::object::IndexedPropertiesRef::DenseF64(values) => {
                let Some(&value) = values.get(idx) else {
                    return 0;
                };
                // SAFETY: caller provides a valid writable Value slot.
                unsafe {
                    out.write(Value::from_bits(JsValue::new(value).jit_bits()));
                }
                return 1;
            }
            _ => {}
        }
        let Some(value) = object.properties().get_indexed_data_property(index_u32) else {
            return 0;
        };
        value
    } else if object.vtable_tag() == VTABLE_TAG_MAPPED_ARGUMENTS {
        let Some(value) = read_mapped_arguments_index(&object, index_u32) else {
            return 0;
        };
        value
    } else {
        // Only values that need no root for the activation.
        let Some(value) = typed_array_get_index(&object, index_u32)
            .filter(|value| value.is_number() || value.is_undefined())
        else {
            return 0;
        };
        // SAFETY: caller provides a valid writable Value slot.
        unsafe {
            out.write(Value::from_bits(value.jit_bits()));
        }
        return 1;
    };
    let bits = value.jit_bits();
    if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
        // SAFETY: the activation is live and owns the next uninitialized slot.
        let owner = unsafe { (&*activation).roots.push(value) };
        if owner.is_null() {
            return 0;
        }
    }
    // SAFETY: caller provides a valid writable Value slot.
    unsafe {
        out.write(Value::from_bits(bits));
    }
    1
}

extern "C" fn write_indexed(
    activation: *const Activation,
    receiver_bits: u64,
    index: i32,
    bits: u64,
    meta: *const ArrayProtoMeta,
) -> u8 {
    // SAFETY: live value/receiver bits and boxed meta stay live for the activation.
    let meta = unsafe { &*meta };
    let Some(receiver_ref) = (unsafe { object_value_from_bits(&receiver_bits) }) else {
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
        && array
            .properties_mut()
            .replace_dense_i32_element(index as usize, bits as i32)
    {
        return 1;
    }
    // SAFETY: the source is live throughout the store. Clone before mutating
    // `indexed_properties` so a transient value pointing into the same array
    // cannot dangle across reallocation.
    let value = unsafe { Value::from_bits(bits).clone_value() };
    let value = &value;
    let index = index as u32;
    if array.properties_mut().replace_element(index, value) {
        return 1;
    }

    if !array.extensible() {
        return 0;
    }
    let key = PropertyKey::from(index);
    let dense_append = array
        .properties()
        .indexed_properties()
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
                        .is_some_and(|p| p.properties().indexed_properties().is_known_empty())
                        && chain
                            .object_proto
                            .try_borrow_unguarded()
                            .is_some_and(|p| p.properties().indexed_properties().is_known_empty())
                }
                #[cfg(feature = "trace")]
                {
                    chain
                        .array_proto
                        .try_borrow()
                        .is_ok_and(|p| p.properties().indexed_properties().is_known_empty())
                        && chain
                            .object_proto
                            .try_borrow()
                            .is_ok_and(|p| p.properties().indexed_properties().is_known_empty())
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
    let pushed = dense_append && properties.push_dense_indexed(value);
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
    let non_standard_array = properties.shape.to_addr_usize() != meta.array_shape_addr;
    if grows {
        properties.write_slot(length_slot_index, JsValue::new(index + 1));
    }
    if grows || non_standard_array {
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

extern "C" fn truthy(bits: u64) -> u8 {
    // SAFETY: `bits` is a live `JsValue` word.
    u8::from(unsafe { value_from_bits(&bits) }.to_boolean())
}

extern "C" fn equal(left: u64, right: u64, mode: u8) -> u8 {
    let left_kind = left & JsValue::JIT_KIND_MASK;
    let right_kind = right & JsValue::JIT_KIND_MASK;
    if left == right && left_kind >= JsValue::JIT_INT32_TAG {
        return 1;
    }
    if left_kind == JsValue::JIT_FIRST_POINTER_TAG && right_kind == JsValue::JIT_FIRST_POINTER_TAG {
        return 0;
    }
    if left_kind == JsValue::JIT_STRING_TAG && right_kind == JsValue::JIT_STRING_TAG {
        // SAFETY: both words are live string `JsValue`s.
        if let (Some(left_str), Some(right_str)) = unsafe {
            (
                value_from_bits(&left).as_string_borrowed(),
                value_from_bits(&right).as_string_borrowed(),
            )
        } {
            return u8::from(left_str.as_str() == right_str.as_str());
        }
    }
    if mode == Equality::Strict as u8
        && left_kind != right_kind
        && (left_kind > JsValue::JIT_INT32_TAG || right_kind > JsValue::JIT_INT32_TAG)
    {
        return 0;
    }
    // SAFETY: both words are live `JsValue` bit patterns.
    unsafe {
        let left = value_from_bits(&left);
        let right = value_from_bits(&right);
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
    crate::builtins::Number::exponentiate(base, exponent)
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
        if !borrowed.properties().indexed_properties().is_known_empty() {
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
    (array.properties().indexed_properties().dense_len()? == length).then_some(length)
}

extern "C" fn array_range<const SPLICE: bool, const DISCARD: bool>(
    activation: *mut Activation,
    words: *const JsValue,
    argc: usize,
) -> u64 {
    // SAFETY: generated code spills the receiver, guarded callee, and argc
    // borrowed arguments into a live, aligned stack slot for this call.
    let (activation, values) =
        unsafe { (&*activation, std::slice::from_raw_parts(words, argc + 2)) };
    let context = unsafe { &*activation.context };
    if (!DISCARD && activation.objects_is_full()) || context.exceeds_runtime_limits() {
        return 0;
    }
    let Some(callee) = values[1].as_object_borrowed() else {
        return 0;
    };
    if !callee
        .downcast_ref::<NativeFunctionObject>()
        .is_some_and(|f| f.realm.as_ref() == Some(context.realm()))
    {
        return 0;
    }
    let Some(result) = Array::dense_i32_range::<SPLICE, DISCARD>(&values[0], &values[2..], context)
    else {
        return 0;
    };
    if DISCARD {
        JsValue::undefined().jit_bits()
    } else {
        activation.push_object_bits(result.into_object().expect("array result"))
    }
}

extern "C" fn array_push(receiver_bits: u64, bits: u64, meta: *const ArrayProtoMeta) -> u64 {
    // SAFETY: live receiver_bits, value bits, and boxed meta stay live for the call.
    let meta = unsafe { &*meta };
    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return JsValue::null().jit_bits();
    };
    if !object.is_array() {
        return JsValue::null().jit_bits();
    }
    let Ok(mut array) = object.try_borrow_mut_dense_grow() else {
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
    if !array.extensible() {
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
                .is_some_and(|p| p.properties().indexed_properties().is_known_empty())
                && chain
                    .object_proto
                    .try_borrow_unguarded()
                    .is_some_and(|p| p.properties().indexed_properties().is_known_empty())
        }
        #[cfg(feature = "trace")]
        {
            chain
                .array_proto
                .try_borrow()
                .is_ok_and(|p| p.properties().indexed_properties().is_known_empty())
                && chain
                    .object_proto
                    .try_borrow()
                    .is_ok_and(|p| p.properties().indexed_properties().is_known_empty())
        }
    } else {
        chain_has_no_elements(&array)
    };
    if !no_elements {
        return JsValue::null().jit_bits();
    }
    // SAFETY: the source is live throughout the push. Clone before mutating
    // `indexed_properties` so a transient value pointing into the same array
    // cannot dangle across reallocation.
    let value = unsafe { Value::from_bits(bits).clone_value() };
    let properties = array.properties_mut();
    let pushed = properties.push_dense_indexed(&value);
    debug_assert!(pushed, "dense storage always accepts a push");
    properties.write_slot(0, JsValue::new(new_length));
    JsValue::new(new_length).jit_bits()
}

extern "C" fn array_push_dense_grow(receiver_bits: u64, bits: u64, new_len_bits: u64) -> u64 {
    // SAFETY: Caller already verified receiver is an unborrowed extensible plain
    // dense array with clean prototype chain and `len == dense_len < i32::MAX`.
    // Passing `&JsValue` from the local `bits` word avoids an extra counted
    // `Gc::inc_ref` + `dec_ref` roundtrip on `JsObject` pushes; reallocation copies
    // raw element words without dropping existing elements, so self-referential
    // values remain live until `clone_uncounted_object_slot` finishes.
    let value = unsafe { &*ptr::from_ref(&bits).cast::<JsValue>() };
    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return JsValue::null().jit_bits();
    };
    // SAFETY: `push_dense_indexed` and `write_slot` only mutate this object's
    // own storage/raw-arena buffers and never trigger GC, re-enter JS, or borrow
    // any `GcRefCell`.
    let Some(()) = (unsafe {
        object.with_unborrowed_mut_dense_grow(|array| {
            let properties = array.properties_mut();
            let pushed = properties.push_dense_indexed(value);
            debug_assert!(pushed, "dense storage always accepts a push");
            // SAFETY: `new_len_bits` is a JIT-encoded `i32` primitive (`len + 1`).
            properties.write_slot(0, JsValue::from_jit_primitive(new_len_bits));
        })
    }) else {
        return JsValue::null().jit_bits();
    };
    new_len_bits
}

extern "C" fn array_pop(
    activation: *mut Activation,
    receiver_bits: u64,
    array_shape: usize,
    out: *mut Value,
) -> u8 {
    // SAFETY: live receiver_bits remain valid for the activation.
    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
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
            out.write(Value::from_bits(JsValue::undefined().jit_bits()));
        }
        return 1;
    }
    // Check root capacity before mutating the array when the popped element may
    // require a root slot (non-primitive heap value in DenseElement).
    let needs_root = matches!(
        array.properties().indexed_properties().as_ref(),
        crate::object::IndexedPropertiesRef::DenseElement(_)
    );
    if needs_root && unsafe { (*activation).roots.is_full() || (*activation).objects_is_full() } {
        return 0;
    }
    let properties = array.properties_mut();
    let Some(element) = properties.pop_dense_indexed() else {
        return 0;
    };
    properties.write_slot(0, JsValue::new(length as i32 - 1));
    let bits = element.jit_bits();
    if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
        // SAFETY: activation is live and checked to have root capacity above.
        let owner = unsafe { (*activation).push_root(element) };
        debug_assert!(!needs_root || !owner.is_null());
    }
    // SAFETY: caller provides a valid writable Value slot.
    unsafe {
        out.write(Value::from_bits(bits));
    }
    1
}

fn string_index(bits: u64) -> Option<IntegerOrInfinity> {
    if (bits & JsValue::JIT_KIND_MASK) >= JsValue::JIT_FIRST_POINTER_TAG {
        return None;
    }
    // SAFETY: checked non-owning primitive tag above.
    let value = unsafe { JsValue::from_jit_primitive(bits) };
    if value.is_undefined() {
        Some(IntegerOrInfinity::Integer(0))
    } else {
        value.as_number().map(IntegerOrInfinity::from)
    }
}

extern "C" fn map_get_jit(activation: *mut Activation, receiver_bits: u64, key_bits: u64) -> u64 {
    use crate::builtins::{canonicalize_keyed_collection_key_ref, map::OrderedMap};

    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return DEOPT_SENTINEL;
    };
    #[cfg(not(feature = "trace"))]
    let Some(map) = (unsafe { object.downcast_ref_unguarded::<OrderedMap<JsValue>>() }) else {
        return DEOPT_SENTINEL;
    };
    #[cfg(feature = "trace")]
    let Some(map) = object.downcast_ref::<OrderedMap<JsValue>>() else {
        return DEOPT_SENTINEL;
    };
    let zero = JsValue::integer_zero();
    let raw_key = unsafe { value_from_bits(&key_bits) };
    let key = if key_bits & JsValue::JIT_KIND_MASK == JsValue::JIT_INT32_TAG {
        raw_key
    } else {
        canonicalize_keyed_collection_key_ref(raw_key, &zero)
    };
    let Some(val) = map.get(key) else {
        return JsValue::undefined().jit_bits();
    };
    let bits = val.jit_bits();
    if (bits & JsValue::JIT_KIND_MASK) < JsValue::JIT_FIRST_POINTER_TAG {
        return bits;
    }
    let cloned = val.clone();
    #[cfg(feature = "trace")]
    drop(map);
    unsafe { (*activation).push_value_bits(cloned) }
}

extern "C" fn map_has_jit(receiver_bits: u64, key_bits: u64) -> u8 {
    use crate::builtins::{canonicalize_keyed_collection_key_ref, map::OrderedMap};

    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return 2;
    };
    #[cfg(not(feature = "trace"))]
    let Some(map) = (unsafe { object.downcast_ref_unguarded::<OrderedMap<JsValue>>() }) else {
        return 2;
    };
    #[cfg(feature = "trace")]
    let Some(map) = object.downcast_ref::<OrderedMap<JsValue>>() else {
        return 2;
    };
    let zero = JsValue::integer_zero();
    let raw_key = unsafe { value_from_bits(&key_bits) };
    let key = if key_bits & JsValue::JIT_KIND_MASK == JsValue::JIT_INT32_TAG {
        raw_key
    } else {
        canonicalize_keyed_collection_key_ref(raw_key, &zero)
    };
    u8::from(map.contains_key(key))
}

extern "C" fn map_set_jit(
    activation: *mut Activation,
    receiver_bits: u64,
    key_bits: u64,
    val_bits: u64,
) -> u8 {
    use crate::builtins::{canonicalize_keyed_collection_key_ref, map::OrderedMap};

    let context = unsafe { &*(*activation).context };
    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    let Some(mut map) = object.downcast_mut::<OrderedMap<JsValue>>() else {
        return 0;
    };
    if context.requires_execution_checkpoints() && map.will_compact() {
        return 0;
    }
    let zero = JsValue::integer_zero();
    let raw_key = unsafe { value_from_bits(&key_bits) };
    let key = if key_bits & JsValue::JIT_KIND_MASK == JsValue::JIT_INT32_TAG {
        raw_key
    } else {
        canonicalize_keyed_collection_key_ref(raw_key, &zero)
    };
    let val = unsafe { Value::from_bits(val_bits).clone_value() };
    map.insert_or_update(key, val);
    1
}

extern "C" fn set_has_jit(receiver_bits: u64, key_bits: u64) -> u8 {
    use crate::builtins::{canonicalize_keyed_collection_key_ref, set::OrderedSet};

    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return 2;
    };
    #[cfg(not(feature = "trace"))]
    let Some(set) = (unsafe { object.downcast_ref_unguarded::<OrderedSet>() }) else {
        return 2;
    };
    #[cfg(feature = "trace")]
    let Some(set) = object.downcast_ref::<OrderedSet>() else {
        return 2;
    };
    let zero = JsValue::integer_zero();
    let raw_key = unsafe { value_from_bits(&key_bits) };
    let key = if key_bits & JsValue::JIT_KIND_MASK == JsValue::JIT_INT32_TAG {
        raw_key
    } else {
        canonicalize_keyed_collection_key_ref(raw_key, &zero)
    };
    u8::from(set.contains(key))
}

extern "C" fn set_add_jit(activation: *mut Activation, receiver_bits: u64, key_bits: u64) -> u8 {
    use crate::builtins::{canonicalize_keyed_collection_key_ref, set::OrderedSet};

    let context = unsafe { &*(*activation).context };
    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    let Some(mut set) = object.downcast_mut::<OrderedSet>() else {
        return 0;
    };
    if context.requires_execution_checkpoints() && set.will_compact() {
        return 0;
    }
    let zero = JsValue::integer_zero();
    let key = canonicalize_keyed_collection_key_ref(unsafe { value_from_bits(&key_bits) }, &zero);
    set.add_ref(key);
    1
}

extern "C" fn weakmap_get_jit(
    activation: *mut Activation,
    receiver_bits: u64,
    key_bits: u64,
) -> u64 {
    use crate::builtins::{symbol::is_registered_symbol, weak_map::NativeWeakMap};

    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return DEOPT_SENTINEL;
    };
    let Some(map) = object.downcast_ref::<NativeWeakMap>() else {
        return DEOPT_SENTINEL;
    };
    let key = unsafe { value_from_bits(&key_bits) };
    if let Some(obj) = key.as_object_borrowed() {
        let result = map.get_object_with(obj.inner(), |val| {
            let bits = val.jit_bits();
            if (bits & JsValue::JIT_KIND_MASK) < JsValue::JIT_FIRST_POINTER_TAG {
                (bits, None)
            } else {
                (0, Some(val.clone()))
            }
        });
        drop(map);
        return match result {
            None => JsValue::undefined().jit_bits(),
            Some((bits, None)) => bits,
            Some((_, Some(val))) => unsafe { (*activation).push_value_bits(val) },
        };
    }
    let found = if let Some(sym) = key.as_symbol()
        && !is_registered_symbol(&sym)
    {
        map.get_symbol(&sym)
    } else {
        return JsValue::undefined().jit_bits();
    };
    drop(map);
    match found {
        None => JsValue::undefined().jit_bits(),
        Some(val) => unsafe { (*activation).push_value_bits(val) },
    }
}

extern "C" fn weakmap_has_jit(receiver_bits: u64, key_bits: u64) -> u8 {
    use crate::builtins::{symbol::is_registered_symbol, weak_map::NativeWeakMap};

    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return 2;
    };
    let Some(map) = object.downcast_ref::<NativeWeakMap>() else {
        return 2;
    };
    let key = unsafe { value_from_bits(&key_bits) };
    if let Some(obj) = key.as_object_borrowed() {
        u8::from(map.contains_object(obj.inner()))
    } else if let Some(sym) = key.as_symbol()
        && !is_registered_symbol(&sym)
    {
        u8::from(map.contains_symbol(&sym))
    } else {
        0
    }
}

extern "C" fn weakmap_set_jit(receiver_bits: u64, key_bits: u64, val_bits: u64) -> u8 {
    use crate::builtins::weak_map::NativeWeakMap;

    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    let Some(mut map) = object.downcast_mut::<NativeWeakMap>() else {
        return 0;
    };
    let key = unsafe { value_from_bits(&key_bits) };
    let Some(key_obj) = key.as_object_borrowed() else {
        return 0;
    };
    let val = unsafe { Value::from_bits(val_bits).clone_value() };
    map.insert_object(key_obj.inner(), val);
    1
}

#[inline]
fn dataview_index(bits: u64) -> Option<u64> {
    if (bits & JsValue::JIT_KIND_MASK) >= JsValue::JIT_FIRST_POINTER_TAG {
        return None;
    }
    let val = unsafe { JsValue::from_jit_primitive(bits) };
    if let Some(i) = val.as_i32() {
        return u64::try_from(i).ok();
    }
    if val.is_undefined() {
        return Some(0);
    }
    let n = val.as_number()?;
    if n.is_nan() || n == 0.0 {
        return Some(0);
    }
    if !n.is_finite() || n < 0.0 || n > 9_007_199_254_740_991.0 {
        return None;
    }
    Some(n.trunc() as u64)
}

/// Per-site monomorphic inline cache for `DataView.prototype.get*` in
/// optimizing JIT code. Keeps the cached `DataView` object alive (via `Trace`)
/// for the artifact's lifetime so `dv_bits` cannot alias a freed object and
/// `data_slot` (`ArrayBuffer::jit_data_ptr_slot`) always points to a valid
/// attached-or-nulled pointer cell.
#[repr(C)]
pub(super) struct DataViewSiteCache {
    pub(super) dv_bits: Cell<u64>,
    pub(super) data_slot: Cell<*const *mut u8>,
    pub(super) byte_offset: Cell<u64>,
    pub(super) byte_len: Cell<u64>,
    keepalive: std::cell::RefCell<Option<JsObject>>,
}

impl DataViewSiteCache {
    pub(super) const fn new() -> Self {
        Self {
            dv_bits: Cell::new(0),
            data_slot: Cell::new(ptr::null()),
            byte_offset: Cell::new(0),
            byte_len: Cell::new(0),
            keepalive: std::cell::RefCell::new(None),
        }
    }
}

impl Finalize for DataViewSiteCache {}

// SAFETY: `keepalive` is traced if populated.
unsafe impl Trace for DataViewSiteCache {
    boa_gc::custom_trace!(this, mark, {
        if let Some(obj) = this.keepalive.borrow().as_ref() {
            mark(obj);
        }
    });
}

/// Per-site shape-transition plan cache for `Object.assign(empty, ...sources)`.
#[derive(Finalize)]
pub(super) struct ObjectAssignSiteCache {
    plan: std::cell::RefCell<Option<crate::builtins::object::ObjectAssignPlan>>,
}

// SAFETY: `ObjectAssignSiteCache` traces the `ObjectAssignPlan` inside `plan` if populated.
unsafe impl Trace for ObjectAssignSiteCache {
    boa_gc::custom_trace!(this, mark, {
        if let Ok(plan) = this.plan.try_borrow()
            && let Some(ref p) = *plan
        {
            mark(p);
        }
    });
}

impl ObjectAssignSiteCache {
    pub(super) const fn new() -> Self {
        Self {
            plan: std::cell::RefCell::new(None),
        }
    }
}

extern "C" fn dataview_get_cached<const KIND: u8>(
    cache: *const DataViewSiteCache,
    receiver_bits: u64,
    idx_bits: u64,
    le_bits: u64,
) -> u64 {
    use crate::builtins::{array_buffer::BufferObject, dataview::DataView};

    let bits = dataview_get_jit::<KIND>(receiver_bits, idx_bits, le_bits);
    if bits == DEOPT_SENTINEL {
        return DEOPT_SENTINEL;
    }
    let cache = unsafe { &*cache };
    if cache.dv_bits.get() == 0
        && let Some(object) = (unsafe { object_value_from_bits(&receiver_bits) })
            .and_then(JsValue::as_object_borrowed)
    {
        let info = object.downcast_ref::<DataView>().and_then(|view| {
            let BufferObject::Buffer(ref buf_obj) = view.viewed_array_buffer else {
                return None;
            };
            let buf_ref = buf_obj.try_borrow().ok()?;
            let bytes = buf_ref.data().bytes()?;
            buf_ref.data().jit_data_ptr()?;
            if view.is_out_of_bounds(bytes.len()) {
                return None;
            }
            Some((
                buf_ref.data().jit_data_ptr_slot(),
                view.byte_length(bytes.len()),
                view.byte_offset,
            ))
        });
        if let Some((data_slot, byte_len, byte_offset)) = info
            && let Ok(mut keep) = cache.keepalive.try_borrow_mut()
        {
            *keep = Some(object.clone());
            cache.data_slot.set(data_slot);
            cache.byte_offset.set(byte_offset);
            cache.byte_len.set(byte_len);
            cache.dv_bits.set(receiver_bits);
        }
    }
    bits
}

extern "C" fn object_assign_cached_jit(
    activation: *mut Activation,
    cache: *const ObjectAssignSiteCache,
    words: *const JsValue,
    arg_count: usize,
) -> u8 {
    // SAFETY: generated code spills `arg_count` arguments into a live aligned stack slot.
    let (activation, cache, args) = unsafe {
        (
            &*activation,
            &*cache,
            std::slice::from_raw_parts(words, arg_count),
        )
    };
    let context = unsafe { &*activation.context };
    if context.exceeds_runtime_limits() || args.is_empty() {
        return 0;
    }
    let Some(to) = args[0].as_object_borrowed() else {
        return 0;
    };
    if args.len() == 1 {
        return 1;
    }
    u8::from(OrdinaryObject::try_assign_cached(
        &cache.plan,
        &to,
        &args[1..],
        context,
    ))
}

extern "C" fn dataview_get_jit<const KIND: u8>(
    receiver_bits: u64,
    idx_bits: u64,
    le_bits: u64,
) -> u64 {
    use crate::builtins::{array_buffer::BufferObject, dataview::DataView};

    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return DEOPT_SENTINEL;
    };
    let Some(view) = object.downcast_ref::<DataView>() else {
        return DEOPT_SENTINEL;
    };
    let Some(get_index) = dataview_index(idx_bits) else {
        return DEOPT_SENTINEL;
    };
    let is_le = unsafe { value_from_bits(&le_bits) }.to_boolean();
    let BufferObject::Buffer(ref buf_obj) = view.viewed_array_buffer else {
        return DEOPT_SENTINEL;
    };
    let Ok(buf_ref) = buf_obj.try_borrow() else {
        return DEOPT_SENTINEL;
    };
    let Some(bytes) = buf_ref.data().bytes() else {
        return DEOPT_SENTINEL;
    };
    if view.is_out_of_bounds(bytes.len()) {
        return DEOPT_SENTINEL;
    }
    let elem_size: u64 = match KIND {
        0 | 1 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        7 => 8,
        _ => return DEOPT_SENTINEL,
    };
    let view_size = view.byte_length(bytes.len());
    if get_index.saturating_add(elem_size) > view_size {
        return DEOPT_SENTINEL;
    }
    let pos = (get_index + view.byte_offset) as usize;
    let slice = &bytes[pos..pos + elem_size as usize];
    let val: JsValue = match KIND {
        0 => JsValue::new(i32::from(slice[0] as i8)),
        1 => JsValue::new(i32::from(slice[0])),
        2 => {
            let b: [u8; 2] = slice.try_into().expect("2 bytes");
            let v = if is_le {
                i16::from_le_bytes(b)
            } else {
                i16::from_be_bytes(b)
            };
            JsValue::new(i32::from(v))
        }
        3 => {
            let b: [u8; 2] = slice.try_into().expect("2 bytes");
            let v = if is_le {
                u16::from_le_bytes(b)
            } else {
                u16::from_be_bytes(b)
            };
            JsValue::new(i32::from(v))
        }
        4 => {
            let b: [u8; 4] = slice.try_into().expect("4 bytes");
            let v = if is_le {
                i32::from_le_bytes(b)
            } else {
                i32::from_be_bytes(b)
            };
            JsValue::new(v)
        }
        5 => {
            let b: [u8; 4] = slice.try_into().expect("4 bytes");
            let v = if is_le {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            };
            JsValue::new(v)
        }
        6 => {
            let b: [u8; 4] = slice.try_into().expect("4 bytes");
            let v = if is_le {
                f32::from_le_bytes(b)
            } else {
                f32::from_be_bytes(b)
            };
            JsValue::new(f64::from(v))
        }
        7 => {
            let b: [u8; 8] = slice.try_into().expect("8 bytes");
            let v = if is_le {
                f64::from_le_bytes(b)
            } else {
                f64::from_be_bytes(b)
            };
            JsValue::new(v)
        }
        _ => return DEOPT_SENTINEL,
    };
    val.jit_bits()
}

extern "C" fn dataview_set_jit<const KIND: u8>(
    receiver_bits: u64,
    idx_bits: u64,
    val_bits: u64,
    le_bits: u64,
) -> u8 {
    use crate::builtins::{array_buffer::BufferObject, dataview::DataView};

    let Some(object) =
        (unsafe { object_value_from_bits(&receiver_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return 0;
    };
    let Some(view) = object.downcast_ref::<DataView>() else {
        return 0;
    };
    let Some(get_index) = dataview_index(idx_bits) else {
        return 0;
    };
    if (val_bits & JsValue::JIT_KIND_MASK) >= JsValue::JIT_FIRST_POINTER_TAG {
        return 0;
    }
    let val = unsafe { JsValue::from_jit_primitive(val_bits) };
    let num = if let Some(i) = val.as_i32() {
        f64::from(i)
    } else if let Some(n) = val.as_number() {
        n
    } else {
        return 0;
    };
    let is_le = unsafe { value_from_bits(&le_bits) }.to_boolean();
    let BufferObject::Buffer(ref buf_obj) = view.viewed_array_buffer else {
        return 0;
    };
    let Ok(mut buf_mut) = buf_obj.try_borrow_mut() else {
        return 0;
    };
    if buf_mut.data().is_immutable() {
        return 0;
    }
    let Some(bytes) = buf_mut.data_mut().bytes_mut() else {
        return 0;
    };
    if view.is_out_of_bounds(bytes.len()) {
        return 0;
    }
    let elem_size: u64 = match KIND {
        0 | 1 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        7 => 8,
        _ => return 0,
    };
    let view_size = view.byte_length(bytes.len());
    if get_index.saturating_add(elem_size) > view_size {
        return 0;
    }
    let pos = (get_index + view.byte_offset) as usize;
    let slice = &mut bytes[pos..pos + elem_size as usize];
    let to_i32 = || -> i32 {
        if let Some(i) = val.as_i32() {
            i
        } else {
            crate::builtins::number::f64_to_int32(num)
        }
    };
    match KIND {
        0 => slice[0] = (to_i32() as i8) as u8,
        1 => slice[0] = to_i32() as u8,
        2 => {
            let v = to_i32() as i16;
            slice.copy_from_slice(&if is_le {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            });
        }
        3 => {
            let v = to_i32() as u16;
            slice.copy_from_slice(&if is_le {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            });
        }
        4 => {
            let v = to_i32();
            slice.copy_from_slice(&if is_le {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            });
        }
        5 => {
            let v = to_i32() as u32;
            slice.copy_from_slice(&if is_le {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            });
        }
        6 => {
            let v = num as f32;
            slice.copy_from_slice(&if is_le {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            });
        }
        7 => {
            slice.copy_from_slice(&if is_le {
                num.to_le_bytes()
            } else {
                num.to_be_bytes()
            });
        }
        _ => return 0,
    }
    1
}

extern "C" fn string_index_of_jit(
    activation: *mut Activation,
    receiver_bits: u64,
    search_bits: u64,
    pos_bits: u64,
) -> u64 {
    let context = unsafe { &*(*activation).context };
    let Some(hay) = (unsafe { value_from_bits(&receiver_bits) }).as_string_borrowed() else {
        return DEOPT_SENTINEL;
    };
    let Some(needle) = (unsafe { value_from_bits(&search_bits) }).as_string_borrowed() else {
        return DEOPT_SENTINEL;
    };
    let Some(pos) = string_index(pos_bits) else {
        return DEOPT_SENTINEL;
    };
    let len = hay.len() as i64;
    let start = pos.clamp_finite(0, len) as usize;
    if context.requires_execution_checkpoints()
        && hay.len().saturating_sub(start) > crate::vm::NATIVE_WORK_CHUNK
    {
        return DEOPT_SENTINEL;
    }
    let found = hay.as_str().index_of(needle.as_str(), start);
    let idx = found.map_or(-1i32, |i| i as i32);
    JsValue::new(idx).jit_bits()
}

extern "C" fn string_slice_jit(
    activation: *mut Activation,
    receiver_bits: u64,
    start_bits: u64,
    end_bits: u64,
) -> u64 {
    let Some(string) = (unsafe { value_from_bits(&receiver_bits) }).as_string_borrowed() else {
        return DEOPT_SENTINEL;
    };
    let Some(start_val) = string_index(start_bits) else {
        return DEOPT_SENTINEL;
    };
    let len = string.len() as i64;
    let from = match start_val {
        IntegerOrInfinity::Integer(i) if i < 0 => (len + i).max(0),
        IntegerOrInfinity::Integer(i) => i.min(len),
        IntegerOrInfinity::PositiveInfinity => len,
        IntegerOrInfinity::NegativeInfinity => 0,
    } as usize;
    let to = if end_bits == JsValue::undefined().jit_bits() {
        len as usize
    } else {
        let Some(end_val) = string_index(end_bits) else {
            return DEOPT_SENTINEL;
        };
        let to_i64 = match end_val {
            IntegerOrInfinity::Integer(i) if i < 0 => (len + i).max(0),
            IntegerOrInfinity::Integer(i) => i.min(len),
            IntegerOrInfinity::PositiveInfinity => len,
            IntegerOrInfinity::NegativeInfinity => 0,
        };
        to_i64 as usize
    };
    let result: JsValue = if from >= to {
        StaticJsStrings::EMPTY_STRING.into()
    } else {
        // SAFETY: `from < to <= string.len()`.
        unsafe { JsString::slice_unchecked(&string, from, to) }.into()
    };
    let bits = result.jit_bits();
    if unsafe { (*activation).roots.push(result) }.is_null() {
        DEOPT_SENTINEL
    } else {
        bits
    }
}

extern "C" fn string_split_jit(
    activation: *mut Activation,
    receiver_bits: u64,
    sep_bits: u64,
    lim_bits: u64,
) -> u64 {
    let activation = unsafe { &*activation };
    if activation.objects_is_full() {
        return DEOPT_SENTINEL;
    }
    let context = unsafe { &*activation.context };
    let Some(string) = (unsafe { value_from_bits(&receiver_bits) }).as_string_borrowed() else {
        return DEOPT_SENTINEL;
    };
    let Some(sep) = (unsafe { value_from_bits(&sep_bits) }).as_string_borrowed() else {
        return DEOPT_SENTINEL;
    };
    let limit = if lim_bits == JsValue::undefined().jit_bits() {
        u32::MAX as usize
    } else if (lim_bits & JsValue::JIT_KIND_MASK) == JsValue::JIT_INT32_TAG {
        let i = unsafe { JsValue::from_jit_primitive(lim_bits) }
            .as_i32()
            .expect("checked i32");
        if i < 0 {
            return DEOPT_SENTINEL;
        }
        i as usize
    } else {
        return DEOPT_SENTINEL;
    };
    let Some(arr) =
        crate::builtins::string::String::try_split_string_jit(&string, &sep, limit, context)
    else {
        return DEOPT_SENTINEL;
    };
    let bits = activation.push_object_bits(arr);
    if bits == 0 { DEOPT_SENTINEL } else { bits }
}

extern "C" fn array_join_jit(
    activation: *mut Activation,
    receiver_bits: u64,
    sep_bits: u64,
) -> u64 {
    let activation = unsafe { &*activation };
    let context = unsafe { &*activation.context };
    let this_val = unsafe { value_from_bits(&receiver_bits) };
    let sep_val = unsafe { value_from_bits(&sep_bits) };
    let Some(joined) = Array::try_join_dense_jit(this_val, Some(sep_val), context) else {
        return DEOPT_SENTINEL;
    };
    let val: JsValue = joined.into();
    let bits = val.jit_bits();
    if activation.roots.push(val).is_null() {
        DEOPT_SENTINEL
    } else {
        bits
    }
}

extern "C" fn object_keys_jit(activation: *mut Activation, arg_bits: u64) -> u64 {
    let activation = unsafe { &*activation };
    if activation.objects_is_full() {
        return DEOPT_SENTINEL;
    }
    let context = unsafe { &*activation.context };
    if context.exceeds_runtime_limits() {
        return DEOPT_SENTINEL;
    }
    let Some(obj) =
        (unsafe { object_value_from_bits(&arg_bits) }).and_then(JsValue::as_object_borrowed)
    else {
        return DEOPT_SENTINEL;
    };
    let Some(arr) = OrdinaryObject::try_keys_ordinary(&obj, context) else {
        return DEOPT_SENTINEL;
    };
    let bits = activation.push_object_bits(arr);
    if bits == 0 { DEOPT_SENTINEL } else { bits }
}

extern "C" fn object_assign_jit(
    activation: *mut Activation,
    words: *const JsValue,
    arg_count: usize,
) -> u8 {
    // SAFETY: generated code spills `arg_count` arguments into a live aligned stack slot.
    let (activation, args) =
        unsafe { (&*activation, std::slice::from_raw_parts(words, arg_count)) };
    let context = unsafe { &*activation.context };
    if context.exceeds_runtime_limits() || args.is_empty() {
        return 0;
    }
    let Some(to) = args[0].as_object_borrowed() else {
        return 0;
    };
    if args.len() == 1 {
        return 1;
    }
    u8::from(OrdinaryObject::try_assign_plain_sources(
        &to,
        &args[1..],
        context,
    ))
}

extern "C" fn string_char_code_at(receiver_bits: u64, arg_bits: u64) -> u64 {
    // SAFETY: receiver_bits is a live `JsValue` word.
    let Some(string) = (unsafe { value_from_bits(&receiver_bits) }).as_string_borrowed() else {
        return JsValue::null().jit_bits();
    };
    let Some(position) = string_index(arg_bits) else {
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
    receiver_bits: u64,
    arg_bits: u64,
) -> *const JsValue {
    // SAFETY: receiver_bits is a live `JsValue` word.
    let Some(string) = (unsafe { value_from_bits(&receiver_bits) }).as_string_borrowed() else {
        return ptr::null();
    };
    let Some(position) = string_index(arg_bits) else {
        return ptr::null();
    };
    let result: JsValue = match position {
        IntegerOrInfinity::Integer(index) if index >= 0 => {
            string.code_unit_at(index as usize).map_or_else(
                || crate::js_string!().into(),
                |u| JsString::from_code_unit(u).into(),
            )
        }
        _ => crate::js_string!().into(),
    };
    // SAFETY: activation is live and roots.push returns null when full.
    unsafe { (*activation).roots.push(result) }
}

extern "C" fn construct_ordinary_receiver(
    activation: *mut Activation,
    meta: *const DirectConstructMeta,
    callee_bits: u64,
) -> *const JsValue {
    // SAFETY: activation, boxed metadata, and callee word stay live for the native call.
    if unsafe { (*activation).objects_is_full() } {
        return ptr::null();
    }
    let Some(callee_obj) =
        (unsafe { object_value_from_bits(&callee_bits) }).and_then(JsValue::as_object_borrowed)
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
                .with_shared(|shape| shape.to_addr_usize() == cache.ctor_shape_addr)
                .unwrap_or(false)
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
                .with_shared(|shape| shape.to_addr_usize() == cache.ctor_shape_addr)
                .unwrap_or(false)
                && ctor_ref
                    .properties()
                    .storage
                    .get(cache.proto_slot_index)
                    .is_some_and(|slot| slot.jit_bits() == cache.expected_proto_bits)
        });
        if hit {
            let activation_ref = unsafe { &*activation };
            if let Some(ref tpl) = cache.inline_alloc
                && let Some((slot, _payload)) = unsafe { tpl.try_allocate(activation_ref.fast_gc) }
            {
                let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
                return unsafe { activation_ref.push_object_bits_unrooted(obj_bits) };
            }
            let this_obj = JsObject::from_shape_and_data_with_inline_slots(
                cache.instance_shape.clone(),
                cache.inline_slots,
                OrdinaryObject,
            )
            .upcast();
            return activation_ref.push_object(this_obj);
        }
    }

    let ctx = unsafe { &mut *(*activation).context };
    let Some(this_obj) = try_construct_ordinary_receiver(&callee_obj, ctx) else {
        return ptr::null();
    };
    if meta.fast_cache.get().is_none() && callee_obj.uses_ordinary_named_reads() {
        let cached = (|| -> Option<DirectConstructFastCache> {
            let ctor_ref = callee_obj.try_borrow().ok()?;
            let ctor_shape = ctor_ref.shape().to_shared()?;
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
                if !shape.is_shared() || shape.prototype().as_ref() != Some(&proto_obj) {
                    return None;
                }
                shape.clone()
            };
            let inline_slots = JsObject::observed_constructor_inline_slots(&instance_shape);
            let inline_alloc =
                JsObject::jit_inline_ordinary_template_for_constructor(&instance_shape, 0);
            Some(DirectConstructFastCache {
                ctor_shape_addr: ctor_shape.to_addr_usize(),
                _ctor_shape: ctor_shape,
                proto_slot_index,
                expected_proto_bits,
                _expected_proto: proto_obj,
                instance_shape,
                inline_slots,
                inline_alloc,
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
            let this_obj = JsObject::from_shape_and_data_with_inline_slots(
                cache.instance_shape.clone(),
                cache.inline_slots,
                OrdinaryObject,
            )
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
                    let wrapper_shape = wrapper_ref.shape().to_shared()?;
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
                    let this_shape = this_ref.shape().to_shared()?;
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
                    let target_shape = target_ref.shape().to_shared()?;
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
                let inline_slots = JsObject::observed_constructor_inline_slots(&instance_shape);
                Some(ApplyForwardFastCache {
                    wrapper_shape_addr: wrapper_shape.to_addr_usize(),
                    _wrapper_shape: wrapper_shape,
                    proto_slot_index,
                    expected_proto_bits,
                    expected_proto,
                    proto_chain,
                    instance_shape,
                    inline_slots,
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
    let mut shape = base_shape.to_shared()?;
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

extern "C" fn construct_initialized_direct_2(
    activation: *mut Activation,
    meta: *const DirectInitConstructMeta,
    callee_bits: u64,
    v0_bits: u64,
    v1_bits: u64,
) -> *const JsValue {
    // The emitter selects this ABI only for exactly two staged fields.
    debug_assert_eq!(unsafe { &*meta }.keys.len(), 2);
    let staged = [v0_bits, v1_bits];
    construct_initialized_direct(activation, meta, callee_bits, staged.as_ptr().cast())
}

extern "C" fn construct_initialized_direct(
    activation: *mut Activation,
    meta: *const DirectInitConstructMeta,
    callee_bits: u64,
    values: *const JsValue,
) -> *const JsValue {
    // SAFETY: activation, boxed metadata, callee word, and staged value slots
    // stay live for the duration of the helper call.
    if unsafe { (*activation).objects_is_full() } {
        return ptr::null();
    }
    let Some(callee_val) = (unsafe { object_value_from_bits(&callee_bits) }) else {
        return ptr::null();
    };
    let Some(callee_obj) = callee_val.as_object_borrowed() else {
        return ptr::null();
    };
    let meta = unsafe { &*meta };
    // SAFETY: The emitter staged one borrowed NaN-boxed word per key.
    let values = unsafe { std::slice::from_raw_parts(values, meta.keys.len()) };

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
            let activation_ref = unsafe { &*activation };
            // SAFETY: The cache describes exactly the staged fields. The
            // activation has root capacity and all field owners are live.
            return unsafe {
                alloc_initialized_ordinary(
                    activation_ref,
                    &cache.final_shape,
                    cache.inline_alloc.as_ref(),
                    values,
                )
            };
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
        let storage = ObjectStorage::from_values(values.iter().cloned());
        {
            let mut this_ref = this_obj.try_borrow_mut().ok()?;
            let properties = this_ref.properties_mut();
            properties.storage = storage;
            properties.set_shape(final_shape.clone());
        }
        if meta.fast_cache.get().is_none()
            && let Some(chain_cell) = chain_cell
            && callee_obj.uses_ordinary_named_reads()
        {
            let cached = (|| -> Option<DirectInitConstructFastCache> {
                let ctor_ref = callee_obj.try_borrow().ok()?;
                let ctor_shape = ctor_ref.shape().to_shared()?;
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
                let inline_alloc = JsObject::jit_inline_ordinary_template_for_constructor(
                    &final_shape,
                    values.len(),
                );
                Some(DirectInitConstructFastCache {
                    ctor_bits: callee_val.jit_bits(),
                    ctor_shape_addr: ctor_shape.to_addr_usize(),
                    _ctor_shape: ctor_shape,
                    proto_slot_index,
                    expected_proto_bits,
                    _expected_proto: proto_obj,
                    final_shape,
                    inline_alloc,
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
    values: *const JsValue,
) -> *const JsValue {
    // SAFETY: activation, boxed metadata, and staged value slots stay live for
    // the duration of the helper call.
    if unsafe { (*activation).objects_is_full() } {
        return ptr::null();
    }
    let meta = unsafe { &*meta };
    // SAFETY: The emitter staged one borrowed NaN-boxed word per key.
    let values = unsafe { std::slice::from_raw_parts(values, meta.keys.len()) };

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
            let activation_ref = unsafe { &*activation };
            // SAFETY: The cache describes exactly the staged fields. The
            // activation has root capacity and all field owners are live.
            return unsafe {
                alloc_initialized_ordinary(
                    activation_ref,
                    &cache.final_shape,
                    cache.inline_alloc.as_ref(),
                    values,
                )
            };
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
        let storage = ObjectStorage::from_values(values.iter().cloned());
        {
            let mut this_ref = this_obj.try_borrow_mut().ok()?;
            let properties = this_ref.properties_mut();
            properties.storage = storage;
            properties.set_shape(final_shape.clone());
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
                    let wrapper_shape = wrapper_ref.shape().to_shared()?;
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
                if base_shape.with_shared(|s| s.lookup(&target_key).is_some())?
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
                    let target_shape = target_ref.shape().to_shared()?;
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
                let inline_alloc = JsObject::jit_inline_ordinary_template_for_constructor(
                    &final_shape,
                    values.len(),
                );
                Some(ApplyForwardInitFastCache {
                    wrapper_shape_addr: wrapper_shape.to_addr_usize(),
                    _wrapper_shape: wrapper_shape,
                    proto_slot_index,
                    expected_proto_bits,
                    expected_proto,
                    chain_cell,
                    final_shape,
                    inline_alloc,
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
    pub(super) final_shape: Shape,
    #[unsafe_ignore_trace]
    pub(super) final_shape_addr: usize,
    #[unsafe_ignore_trace]
    pub(super) keys: Rc<[PropertyKey]>,
    #[unsafe_ignore_trace]
    pub(super) inline_alloc: Option<JitInlineTemplate<OrdinaryObject>>,
    #[unsafe_ignore_trace]
    slot_bounds: Cell<[(u64, u64); 8]>,
    #[unsafe_ignore_trace]
    slot_shapes: Cell<[usize; 8]>,
    #[unsafe_ignore_trace]
    has_slot_shapes: Cell<bool>,
}

impl MaterializeTemplate {
    fn for_literal(function: &Function, keys: &[PropertyKey]) -> Option<Self> {
        let base = function
            .realm
            .intrinsics()
            .templates()
            .ordinary_object()
            .shape();
        let final_shape = build_final_shape(&Shape::from(base.clone()), keys)?;
        let slot_shapes = shape_slot_shapes::<8>(&final_shape, keys.len());
        Some(Self {
            final_shape_addr: final_shape.with_shared(SharedShape::to_addr_usize)?
                - SharedShape::JIT_VALUE_OFFSET,
            keys: Rc::from(keys),
            inline_alloc: JsObject::jit_inline_ordinary_template(&final_shape, keys.len()),
            slot_bounds: Cell::new(shape_slot_bounds::<8>(&final_shape, keys.len())),
            slot_shapes: Cell::new(slot_shapes),
            has_slot_shapes: Cell::new(slot_shapes.iter().any(|&s| s != 0)),
            final_shape,
        })
    }

    fn refresh_slot_shapes(&self, count: usize) {
        let shapes = shape_slot_shapes::<8>(&self.final_shape, count);
        self.has_slot_shapes.set(shapes.iter().any(|&s| s != 0));
        self.slot_shapes.set(shapes);
    }

    #[cold]
    #[inline(never)]
    fn observe_bits_1_cold(&self, a: u64) {
        self.final_shape
            .with_shared(|s| s.observe_slot_bits_slice(&[a]));
        self.slot_bounds
            .set(shape_slot_bounds::<8>(&self.final_shape, 1));
        self.refresh_slot_shapes(1);
    }

    #[cold]
    #[inline(never)]
    fn observe_bits_2_cold(&self, a: u64, b: u64) {
        self.final_shape
            .with_shared(|s| s.observe_slot_bits_slice(&[a, b]));
        self.slot_bounds
            .set(shape_slot_bounds::<8>(&self.final_shape, 2));
        self.refresh_slot_shapes(2);
    }

    #[cold]
    #[inline(never)]
    fn observe_bits_3_cold(&self, a: u64, b: u64, c: u64) {
        self.final_shape
            .with_shared(|s| s.observe_slot_bits_slice(&[a, b, c]));
        self.slot_bounds
            .set(shape_slot_bounds::<8>(&self.final_shape, 3));
        self.refresh_slot_shapes(3);
    }

    #[cold]
    #[inline(never)]
    fn observe_bits_slice_cold(&self, words: &[u64]) {
        self.final_shape
            .with_shared(|s| s.observe_slot_bits_slice(words));
        self.slot_bounds
            .set(shape_slot_bounds::<8>(&self.final_shape, words.len()));
        self.refresh_slot_shapes(words.len());
    }
}

/// Guard metadata for validating an allocation-elided `FinalShapeInit`
/// construction inline in Cranelift without any runtime helper call.
#[derive(Clone, Finalize, Trace)]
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
        #[unsafe_ignore_trace]
        proto_target_name: JsString,
        #[unsafe_ignore_trace]
        fn_proto_apply_name: JsString,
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
    #[unsafe_ignore_trace]
    pub(super) inline_alloc: Option<JitInlineTemplate<OrdinaryObject>>,
    #[unsafe_ignore_trace]
    pub(super) slot_bounds: Cell<[(u64, u64); 8]>,
    #[unsafe_ignore_trace]
    pub(super) slot_shapes: Cell<[usize; 8]>,
    #[unsafe_ignore_trace]
    pub(super) has_slot_shapes: Cell<bool>,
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
            final_shape.with_shared(SharedShape::to_addr_usize)? - SharedShape::JIT_VALUE_OFFSET;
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
            base_shape.with_shared(SharedShape::to_addr_usize)? - SharedShape::JIT_VALUE_OFFSET;
        let ctor_obj_ptr = (ctor_bits & JsValue::JIT_POINTER_MASK) as usize;
        let inline_alloc =
            JsObject::jit_inline_ordinary_template_for_constructor(&final_shape, keys.len());
        let slot_bounds = shape_slot_bounds::<8>(&final_shape, keys.len());
        let slot_shapes = shape_slot_shapes::<8>(&final_shape, keys.len());
        let has_slot_shapes = slot_shapes.iter().any(|&s| s != 0);
        Some(Self {
            template: MaterializeTemplate {
                final_shape,
                final_shape_addr,
                keys: Rc::from(keys),
                inline_alloc,
                slot_bounds: Cell::new(slot_bounds),
                slot_shapes: Cell::new(slot_shapes),
                has_slot_shapes: Cell::new(has_slot_shapes),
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
        if base_shape.with_shared(|s| s.lookup(&target_key).is_some())?
            || base_shape.prototype().as_ref() != Some(&expected_proto)
        {
            return None;
        }
        let chain_cell = chain_without_setters(&expected_proto, keys)?;
        let final_shape = build_final_shape(&base_shape, keys)?;
        let final_shape_addr =
            final_shape.with_shared(SharedShape::to_addr_usize)? - SharedShape::JIT_VALUE_OFFSET;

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
            let target_shape = target_ref.shape().to_shared()?;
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
            base_shape.with_shared(SharedShape::to_addr_usize)? - SharedShape::JIT_VALUE_OFFSET;
        let wrapper_obj_ptr =
            (JsValue::from(wrapper.clone()).jit_bits() & JsValue::JIT_POINTER_MASK) as usize;
        let proto_obj_ptr = (expected_proto_bits & JsValue::JIT_POINTER_MASK) as usize;
        let target_obj_ptr = (expected_target_bits & JsValue::JIT_POINTER_MASK) as usize;
        let fn_proto_obj_ptr = (JsValue::from(expected_fn_proto.clone()).jit_bits()
            & JsValue::JIT_POINTER_MASK) as usize;
        let inline_alloc =
            JsObject::jit_inline_ordinary_template_for_constructor(&final_shape, keys.len());
        let slot_bounds = shape_slot_bounds::<8>(&final_shape, keys.len());
        let slot_shapes = shape_slot_shapes::<8>(&final_shape, keys.len());
        let has_slot_shapes = slot_shapes.iter().any(|&s| s != 0);
        Some(Self {
            template: MaterializeTemplate {
                final_shape,
                final_shape_addr,
                keys: Rc::from(keys),
                inline_alloc,
                slot_bounds: Cell::new(slot_bounds),
                slot_shapes: Cell::new(slot_shapes),
                has_slot_shapes: Cell::new(has_slot_shapes),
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
                proto_target_name: target_ic.name.clone(),
                fn_proto_apply_name: apply_ic.name.clone(),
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
            let final_shape_addr = final_shape.with_shared(SharedShape::to_addr_usize)?
                - SharedShape::JIT_VALUE_OFFSET;
            let mut slot_order = Vec::with_capacity(keys.len());
            for key in keys {
                let idx = union_keys.iter().position(|k| k == key)?;
                slot_order.push(idx);
            }
            let inline_alloc = JsObject::jit_inline_ordinary_template(&final_shape, keys.len());
            let slot_bounds = Cell::new(shape_slot_bounds::<8>(&final_shape, keys.len()));
            let shapes = shape_slot_shapes::<8>(&final_shape, keys.len());
            let has_slot_shapes = Cell::new(shapes.iter().any(|&s| s != 0));
            entries.push(VirtualStateEntry {
                final_shape,
                final_shape_addr,
                slot_order: slot_order.into_boxed_slice(),
                keys: Rc::from(keys.as_slice()),
                inline_alloc,
                slot_bounds,
                slot_shapes: Cell::new(shapes),
                has_slot_shapes,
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
    values: *const JsValue,
    count: usize,
) -> *const JsValue {
    boa_gc::with_gc_deferred(|| {
        // SAFETY: called only on cold deopt exit; activation, template, and
        // spilled field values stay live for the duration of the call.
        let template = unsafe { &*template };
        let inline_capacity = template
            .inline_alloc
            .as_ref()
            .map_or(count, JitInlineTemplate::inline_capacity);
        // Deferred literals can exit before their last definition. Each key
        // appended exactly one transition. Only observe the completed prefix,
        // leaving the remaining definitions to the interpreter.
        let mut shape = template.final_shape.clone();
        for _ in count..template.keys.len() {
            shape = Shape::from(
                shape
                    .with_shared(|s| s.previous().cloned())
                    .flatten()
                    .expect("literal key has a parent shape"),
            );
        }
        let obj = JsObject::from_shape_and_values_with_capacity(
            shape,
            unsafe { std::slice::from_raw_parts(values, count) }
                .iter()
                .cloned(),
            inline_capacity,
            OrdinaryObject,
        );
        #[cfg(test)]
        if count < template.keys.len() {
            assert_eq!(obj.borrow().shape().keys(), &template.keys[..count]);
            LITERAL_EXIT_PREFIX.set(Some(count));
        }
        let boxed = Box::new(JsValue::from(obj));
        let ptr = ptr::from_ref(&*boxed);
        unsafe {
            (*activation).exit_virtuals.push(boxed);
        }
        ptr
    })
}

/// Materializes a multi-state (growing) virtual object on a cold deopt path.
pub(super) extern "C" fn materialize_virtual_object_state(
    activation: *mut Activation,
    table: *const VirtualStateTable,
    state_id: usize,
    values: *const JsValue,
) -> *const JsValue {
    boa_gc::with_gc_deferred(|| {
        // SAFETY: called only on cold deopt exit; activation, table, and spilled
        // union field values stay live for the duration of the call.
        let entry = unsafe { &(&*table).entries[state_id] };
        let obj = unsafe { entry.materialize(values) };
        let boxed = Box::new(JsValue::from(obj));
        let ptr = ptr::from_ref(&*boxed);
        unsafe {
            (*activation).exit_virtuals.push(boxed);
        }
        ptr
    })
}

/// Dispatch staged constructors and materialized objects through one set
/// of fixed-size specializations. The caller guarantees live field owners,
/// a matching shape and template, and space in the activation's object roots.
unsafe fn alloc_initialized_ordinary(
    activation: &Activation,
    shape: &Shape,
    template: Option<&JitInlineTemplate<OrdinaryObject>>,
    values: &[JsValue],
) -> *const JsValue {
    macro_rules! fixed {
        ($n:literal) => {
            alloc_fixed_ordinary::<$n>(
                activation,
                shape,
                template,
                <&[JsValue; $n]>::try_from(values)
                    .expect("matched length")
                    .clone(),
            )
        };
    }

    // SAFETY: The slice length selects the exact field count.
    unsafe {
        match values.len() {
            1 => fixed!(1),
            2 => fixed!(2),
            3 => fixed!(3),
            4 => fixed!(4),
            5 => fixed!(5),
            6 => fixed!(6),
            7 => fixed!(7),
            8 => fixed!(8),
            _ => activation.push_object(JsObject::from_shape_and_values(
                shape.clone(),
                values.iter().cloned(),
                OrdinaryObject,
            )),
        }
    }
}

#[cold]
#[inline(never)]
fn retain_rc_overflow() -> ! {
    std::process::abort();
}

#[cold]
#[inline(never)]
extern "C" fn retain_rc_overflow_u64() -> u64 {
    retain_rc_overflow();
}

/// Leaf-friendly variant of [`retain_fast_str`] that returns `Err(())` on `usize::MAX`
/// refcount overflow so hot allocation helpers can tail-call [`retain_rc_overflow_u64`]
/// instead of saving callee-saved registers.
#[allow(clippy::inline_always, clippy::cast_ptr_alignment)]
#[inline(always)]
unsafe fn retain_fast_str_try(bits: u64) -> Result<bool, ()> {
    if (bits as i64) >= (JsValue::JIT_STRING_TAG as i64) {
        // SAFETY: `bits` is a live String tag; StringHeader sits at offset 0.
        let ptr = bits.wrapping_sub(JsValue::JIT_STRING_TAG) as *mut u8;
        unsafe {
            let hdr = *ptr.cast::<u64>();
            if hdr & JsString::JIT_STATIC_FLAG == 0 {
                let rc = ptr.add(JsString::JIT_REFCOUNT_OFFSET).cast::<usize>();
                let Some(next) = (*rc).checked_add(1) else {
                    return Err(());
                };
                *rc = next;
                return Ok(true);
            }
        }
    }
    Ok(false)
}

#[allow(clippy::inline_always)]
#[inline(always)]
unsafe fn retain_fast_str(bits: u64) -> bool {
    match unsafe { retain_fast_str_try(bits) } {
        Ok(owned) => owned,
        Err(()) => retain_rc_overflow(),
    }
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_slow(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    values: *const JsValue,
    count: usize,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let template = unsafe { &*template };
    let slice = unsafe { std::slice::from_raw_parts(values, count) };
    activation_ref.push_object_bits(JsObject::from_shape_and_values(
        template.final_shape.clone(),
        slice.iter().cloned(),
        OrdinaryObject,
    ))
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_refill(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    values: *const JsValue,
    count: usize,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let tpl_ref = unsafe { &*template };
    let words = unsafe { std::slice::from_raw_parts(values.cast::<u64>(), count) };
    let mut max_word = i64::MIN;
    for &w in words {
        max_word = max_word.max(w as i64);
    }
    if max_word < (JsValue::JIT_SYMBOL_TAG as i64)
        && count == tpl_ref.keys.len()
        && let Some(tpl) = tpl_ref.inline_alloc.as_ref()
        && let Some((slot, payload)) = unsafe { tpl.try_allocate(activation_ref.fast_gc) }
    {
        if count <= 8 {
            let bounds: &Cell<[(u64, u64)]> = &tpl_ref.slot_bounds;
            let mut widen = false;
            for (i, &w) in words.iter().enumerate() {
                let (min, span) = bounds.as_slice_of_cells()[i].get();
                widen |= w.wrapping_sub(min) > span;
            }
            if !widen && tpl_ref.has_slot_shapes.get() {
                let shapes = tpl_ref.slot_shapes.get();
                for (i, &w) in words.iter().enumerate() {
                    if unsafe { slot_shape_mismatch(w, shapes[i]) } {
                        widen = true;
                        break;
                    }
                }
            }
            if widen {
                tpl_ref.observe_bits_slice_cold(words);
            }
        } else {
            tpl_ref
                .final_shape
                .with_shared(|s| s.observe_slot_bits_slice(words));
        }
        unsafe {
            if max_word >= (JsValue::JIT_STRING_TAG as i64) {
                let mut owned = false;
                for &w in words {
                    owned |= retain_fast_str(w);
                }
                if owned {
                    mark_object_storage_non_gc_owned(slot.as_ptr());
                }
            }
            ptr::copy_nonoverlapping(words.as_ptr(), payload.cast::<u64>(), count);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return activation_ref.push_object_bits_unrooted_raw(obj_bits);
        }
    }
    materialize_live_virtual_object_slow(activation, template, values, count)
}

/// Materializes a scalar-replaced `FinalShapeInit` object on a live execution
/// path (such as `Step::Return` or a merge-loss edge), pushing the rooted
/// `JsValue` into its activation's object roots and returning its tagged bits
/// (`0` if the root table is full so the caller can deopt without side effects).
pub(super) extern "C" fn materialize_live_virtual_object(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    values: *const JsValue,
    count: usize,
) -> u64 {
    // SAFETY: activation, template, and spilled field values stay live for the
    // duration of the call. Check root capacity before allocating so a zero
    // return performs no side effects.
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    if obj_idx >= MAX_ROOTS {
        return 0;
    }
    let tpl_ref = unsafe { &*template };
    if count > 8 || count != tpl_ref.keys.len() {
        return materialize_live_virtual_object_refill(activation, template, values, count);
    }
    let words = unsafe { std::slice::from_raw_parts(values.cast::<u64>(), count) };
    let bounds: &Cell<[(u64, u64)]> = &tpl_ref.slot_bounds;
    let mut max_word = i64::MIN;
    let mut widen = false;
    for (i, &w) in words.iter().enumerate() {
        max_word = max_word.max(w as i64);
        let (min, span) = bounds.as_slice_of_cells()[i].get();
        widen |= w.wrapping_sub(min) > span;
    }
    if max_word >= (JsValue::JIT_SYMBOL_TAG as i64) {
        return materialize_live_virtual_object_slow(activation, template, values, count);
    }
    if !widen
        && tpl_ref.has_slot_shapes.get()
        && unsafe { slot_shapes_slice_mismatch(&tpl_ref.slot_shapes.get(), words) }
    {
        widen = true;
    }
    if widen {
        return materialize_live_virtual_object_refill(activation, template, values, count);
    }
    if let Some(tpl) = tpl_ref.inline_alloc.as_ref()
        && let Some((slot, payload)) = unsafe { tpl.try_allocate_inline(activation_ref.fast_gc) }
    {
        unsafe {
            if max_word >= (JsValue::JIT_STRING_TAG as i64) {
                let mut owned = false;
                for &w in words {
                    let Ok(r) = retain_fast_str_try(w) else {
                        return retain_rc_overflow_u64();
                    };
                    owned |= r;
                }
                if owned {
                    mark_object_storage_non_gc_owned(slot.as_ptr());
                }
            }
            ptr::copy_nonoverlapping(words.as_ptr(), payload.cast::<u64>(), count);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return objects.push_object_bits_unrooted_at(obj_idx, obj_bits);
        }
    }
    materialize_live_virtual_object_refill(activation, template, values, count)
}

// All field owners remain live in the caller until this call returns.
#[inline]
unsafe fn clone_field(word: u64) -> JsValue {
    // SAFETY: Each word is the exact representation of a live JsValue.
    unsafe { (&*ptr::from_ref(&word).cast::<JsValue>()).clone() }
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_1_slow(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let template = unsafe { &*template };
    let inline_capacity = template
        .inline_alloc
        .as_ref()
        .map_or(1, JitInlineTemplate::inline_capacity);
    unsafe {
        alloc_owned_ordinary_bits(
            activation_ref,
            &template.final_shape,
            inline_capacity,
            [clone_field(a)],
        )
    }
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_1_refill(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let tpl_ref = unsafe { &*template };
    let [(min0, span0), ..] = tpl_ref.slot_bounds.get();
    if a.wrapping_sub(min0) > span0
        || (tpl_ref.has_slot_shapes.get()
            && unsafe { slot_shape_mismatch(a, tpl_ref.slot_shapes.get()[0]) })
    {
        tpl_ref.observe_bits_1_cold(a);
    }
    if let Some(tpl) = tpl_ref.inline_alloc.as_ref()
        && let Some((slot, payload)) = unsafe { tpl.try_allocate(activation_ref.fast_gc) }
    {
        unsafe {
            if (a as i64) >= (JsValue::JIT_STRING_TAG as i64) && retain_fast_str(a) {
                mark_object_storage_non_gc_owned(slot.as_ptr());
            }
            payload.cast::<u64>().write(a);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return activation_ref.push_object_bits_unrooted_raw(obj_bits);
        }
    }
    materialize_live_virtual_object_1_slow(activation, template, a)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn finish_materialize_live_virtual_object_1(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    let tpl_ref = unsafe { &*template };
    if let Some(tpl) = tpl_ref.inline_alloc.as_ref()
        && let Some((slot, payload)) = unsafe { tpl.try_allocate_inline(activation_ref.fast_gc) }
    {
        unsafe {
            if (a as i64) >= (JsValue::JIT_STRING_TAG as i64) {
                let Ok(ra) = retain_fast_str_try(a) else {
                    return retain_rc_overflow_u64();
                };
                if ra {
                    mark_object_storage_non_gc_owned(slot.as_ptr());
                }
            }
            payload.cast::<u64>().write(a);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return objects.push_object_bits_unrooted_at(obj_idx, obj_bits);
        }
    }
    materialize_live_virtual_object_1_refill(activation, template, a)
}

#[inline(never)]
extern "C" fn materialize_live_virtual_object_1_shapes(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
) -> u64 {
    let tpl_ref = unsafe { &*template };
    if unsafe { slot_shape_mismatch(a, tpl_ref.slot_shapes.get()[0]) } {
        return materialize_live_virtual_object_1_refill(activation, template, a);
    }
    finish_materialize_live_virtual_object_1(activation, template, a)
}

pub(super) extern "C" fn materialize_live_virtual_object_1(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    if obj_idx >= MAX_ROOTS {
        return 0;
    }
    if (a as i64) >= (JsValue::JIT_SYMBOL_TAG as i64) {
        return materialize_live_virtual_object_1_slow(activation, template, a);
    }
    let tpl_ref = unsafe { &*template };
    let [(min0, span0), ..] = tpl_ref.slot_bounds.get();
    if a.wrapping_sub(min0) > span0 {
        return materialize_live_virtual_object_1_refill(activation, template, a);
    }
    if tpl_ref.has_slot_shapes.get() {
        return materialize_live_virtual_object_1_shapes(activation, template, a);
    }
    finish_materialize_live_virtual_object_1(activation, template, a)
}

/// Fast leaf materializer for 2-field templates whose `SharedShape` slots are already
/// permanently widened to `SlotRep::Any` with verified exact 2-slot inline layout,
/// eliminating `slot_bounds`, `has_slot_shapes`, `Option`, and class checks.
pub(super) extern "C" fn materialize_live_virtual_object_2_any(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    if obj_idx >= MAX_ROOTS {
        return 0;
    }
    let max_ab = (a as i64).max(b as i64);
    if max_ab >= (JsValue::JIT_SYMBOL_TAG as i64) {
        return materialize_live_virtual_object_2_slow(activation, template, a, b);
    }
    let tpl_ref = unsafe { &*template };
    // SAFETY: Caller verified `inline_alloc` is `Some` with `matches_exact_slots::<2>()`
    // and both slots are permanently `SlotRep::Any`.
    let tpl = unsafe { tpl_ref.inline_alloc.as_ref().unwrap_unchecked() };
    if let Some((slot, payload)) =
        unsafe { tpl.try_allocate_exact_inline_verified::<2>(activation_ref.fast_gc) }
    {
        unsafe {
            if max_ab >= (JsValue::JIT_STRING_TAG as i64) {
                let Ok(ra) = retain_fast_str_try(a) else {
                    return retain_rc_overflow_u64();
                };
                let Ok(rb) = retain_fast_str_try(b) else {
                    return retain_rc_overflow_u64();
                };
                if ra | rb {
                    mark_object_storage_non_gc_owned(slot.as_ptr());
                }
            }
            let dst = payload.cast::<u64>();
            dst.write(a);
            dst.add(1).write(b);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return objects.push_object_bits_unrooted_at(obj_idx, obj_bits);
        }
    }
    materialize_live_virtual_object_2_refill(activation, template, a, b)
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_2_slow(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let template = unsafe { &*template };
    let inline_capacity = template
        .inline_alloc
        .as_ref()
        .map_or(2, JitInlineTemplate::inline_capacity);
    unsafe {
        alloc_owned_ordinary_bits(
            activation_ref,
            &template.final_shape,
            inline_capacity,
            [clone_field(a), clone_field(b)],
        )
    }
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_2_refill(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let tpl_ref = unsafe { &*template };
    let [(min0, span0), (min1, span1), ..] = tpl_ref.slot_bounds.get();
    if (a.wrapping_sub(min0) > span0) | (b.wrapping_sub(min1) > span1)
        || (tpl_ref.has_slot_shapes.get()
            && unsafe { slot_shapes_8_pair_mismatch_cold(&tpl_ref.slot_shapes.get(), a, b) })
    {
        tpl_ref.observe_bits_2_cold(a, b);
    }
    if let Some(tpl) = tpl_ref.inline_alloc.as_ref()
        && let Some((slot, payload)) = unsafe { tpl.try_allocate(activation_ref.fast_gc) }
    {
        let max_ab = (a as i64).max(b as i64);
        unsafe {
            if max_ab >= (JsValue::JIT_STRING_TAG as i64)
                && (retain_fast_str(a) | retain_fast_str(b))
            {
                mark_object_storage_non_gc_owned(slot.as_ptr());
            }
            let dst = payload.cast::<u64>();
            dst.write(a);
            dst.add(1).write(b);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return activation_ref.push_object_bits_unrooted_raw(obj_bits);
        }
    }
    materialize_live_virtual_object_2_slow(activation, template, a, b)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn finish_materialize_live_virtual_object_2<const INLINE_CAP: usize>(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    let max_ab = (a as i64).max(b as i64);
    let tpl_ref = unsafe { &*template };
    if let Some(tpl) = tpl_ref.inline_alloc.as_ref()
        && let Some((slot, payload)) =
            unsafe { tpl.try_allocate_exact_inline::<INLINE_CAP>(activation_ref.fast_gc) }
    {
        unsafe {
            if max_ab >= (JsValue::JIT_STRING_TAG as i64) {
                let Ok(ra) = retain_fast_str_try(a) else {
                    return retain_rc_overflow_u64();
                };
                let Ok(rb) = retain_fast_str_try(b) else {
                    return retain_rc_overflow_u64();
                };
                if ra | rb {
                    mark_object_storage_non_gc_owned(slot.as_ptr());
                }
            }
            let dst = payload.cast::<u64>();
            dst.write(a);
            dst.add(1).write(b);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return objects.push_object_bits_unrooted_at(obj_idx, obj_bits);
        }
    }
    materialize_live_virtual_object_2_refill(activation, template, a, b)
}

#[inline(never)]
extern "C" fn materialize_live_virtual_object_2_shapes<const INLINE_CAP: usize>(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
) -> u64 {
    let tpl_ref = unsafe { &*template };
    let shapes = tpl_ref.slot_shapes.get();
    if unsafe { slot_shape_mismatch(a, shapes[0]) || slot_shape_mismatch(b, shapes[1]) } {
        return materialize_live_virtual_object_2_refill(activation, template, a, b);
    }
    finish_materialize_live_virtual_object_2::<INLINE_CAP>(activation, template, a, b)
}

pub(super) extern "C" fn materialize_live_virtual_object_2(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    if obj_idx >= MAX_ROOTS {
        return 0;
    }
    let max_ab = (a as i64).max(b as i64);
    if max_ab >= (JsValue::JIT_SYMBOL_TAG as i64) {
        return materialize_live_virtual_object_2_slow(activation, template, a, b);
    }
    let tpl_ref = unsafe { &*template };
    let [(min0, span0), (min1, span1), ..] = tpl_ref.slot_bounds.get();
    if (a.wrapping_sub(min0) > span0) | (b.wrapping_sub(min1) > span1) {
        return materialize_live_virtual_object_2_refill(activation, template, a, b);
    }
    if tpl_ref.has_slot_shapes.get() {
        return materialize_live_virtual_object_2_shapes::<2>(activation, template, a, b);
    }
    finish_materialize_live_virtual_object_2::<2>(activation, template, a, b)
}

/// Fast inline nursery materializer for 2-field constructors carrying slack inline capacity
/// (`inline_capacity > 2`, e.g. `SplayTree.Node` with later property transitions).
pub(super) extern "C" fn materialize_live_virtual_object_2_slack(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    if obj_idx >= MAX_ROOTS {
        return 0;
    }
    let max_ab = (a as i64).max(b as i64);
    if max_ab >= (JsValue::JIT_SYMBOL_TAG as i64) {
        return materialize_live_virtual_object_2_slow(activation, template, a, b);
    }
    let tpl_ref = unsafe { &*template };
    let [(min0, span0), (min1, span1), ..] = tpl_ref.slot_bounds.get();
    if (a.wrapping_sub(min0) > span0) | (b.wrapping_sub(min1) > span1) {
        return materialize_live_virtual_object_2_refill(activation, template, a, b);
    }
    if tpl_ref.has_slot_shapes.get() {
        return materialize_live_virtual_object_2_shapes::<4>(activation, template, a, b);
    }
    finish_materialize_live_virtual_object_2::<4>(activation, template, a, b)
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_2_prim_slow(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let template = unsafe { &*template };
    let inline_capacity = template
        .inline_alloc
        .as_ref()
        .map_or(2, JitInlineTemplate::inline_capacity);
    unsafe {
        alloc_owned_ordinary_bits(
            activation_ref,
            &template.final_shape,
            inline_capacity,
            [
                JsValue::from_jit_primitive(a),
                JsValue::from_jit_primitive(b),
            ],
        )
    }
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_2_prim_refill(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let tpl_ref = unsafe { &*template };
    let [(min0, span0), (min1, span1), ..] = tpl_ref.slot_bounds.get();
    if (a.wrapping_sub(min0) > span0) | (b.wrapping_sub(min1) > span1)
        || (tpl_ref.has_slot_shapes.get()
            && unsafe { slot_shapes_8_pair_mismatch_cold(&tpl_ref.slot_shapes.get(), a, b) })
    {
        tpl_ref.observe_bits_2_cold(a, b);
    }
    if let Some(tpl) = tpl_ref.inline_alloc.as_ref()
        && let Some((slot, payload)) = unsafe { tpl.try_allocate(activation_ref.fast_gc) }
    {
        unsafe {
            let dst = payload.cast::<u64>();
            dst.write(a);
            dst.add(1).write(b);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return activation_ref.push_object_bits_unrooted_raw(obj_bits);
        }
    }
    materialize_live_virtual_object_2_prim_slow(activation, template, a, b)
}

pub(super) extern "C" fn materialize_live_virtual_object_2_prim(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    if obj_idx >= MAX_ROOTS {
        return 0;
    }
    let tpl_ref = unsafe { &*template };
    let [(min0, span0), (min1, span1), ..] = tpl_ref.slot_bounds.get();
    if (a.wrapping_sub(min0) > span0) | (b.wrapping_sub(min1) > span1) {
        return materialize_live_virtual_object_2_prim_refill(activation, template, a, b);
    }
    if let Some(tpl) = tpl_ref.inline_alloc.as_ref()
        && let Some((slot, payload)) =
            unsafe { tpl.try_allocate_exact_inline::<2>(activation_ref.fast_gc) }
    {
        unsafe {
            let dst = payload.cast::<u64>();
            dst.write(a);
            dst.add(1).write(b);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return objects.push_object_bits_unrooted_at(obj_idx, obj_bits);
        }
    }
    materialize_live_virtual_object_2_prim_refill(activation, template, a, b)
}

/// Primitive-only fast inline nursery materializer for 2-field constructors carrying slack inline
/// capacity (`inline_capacity > 2`).
pub(super) extern "C" fn materialize_live_virtual_object_2_prim_slack(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    if obj_idx >= MAX_ROOTS {
        return 0;
    }
    let tpl_ref = unsafe { &*template };
    let [(min0, span0), (min1, span1), ..] = tpl_ref.slot_bounds.get();
    if (a.wrapping_sub(min0) > span0) | (b.wrapping_sub(min1) > span1) {
        return materialize_live_virtual_object_2_prim_refill(activation, template, a, b);
    }
    if let Some(tpl) = tpl_ref.inline_alloc.as_ref()
        && let Some((slot, payload)) =
            unsafe { tpl.try_allocate_exact_inline::<4>(activation_ref.fast_gc) }
    {
        unsafe {
            let dst = payload.cast::<u64>();
            dst.write(a);
            dst.add(1).write(b);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return objects.push_object_bits_unrooted_at(obj_idx, obj_bits);
        }
    }
    materialize_live_virtual_object_2_prim_refill(activation, template, a, b)
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_3_slow(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
    c: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let template = unsafe { &*template };
    let inline_capacity = template
        .inline_alloc
        .as_ref()
        .map_or(3, JitInlineTemplate::inline_capacity);
    unsafe {
        alloc_owned_ordinary_bits(
            activation_ref,
            &template.final_shape,
            inline_capacity,
            [clone_field(a), clone_field(b), clone_field(c)],
        )
    }
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_3_refill(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
    c: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let tpl_ref = unsafe { &*template };
    let [(min0, span0), (min1, span1), (min2, span2), ..] = tpl_ref.slot_bounds.get();
    if (a.wrapping_sub(min0) > span0)
        | (b.wrapping_sub(min1) > span1)
        | (c.wrapping_sub(min2) > span2)
        || (tpl_ref.has_slot_shapes.get()
            && unsafe { slot_shapes_8_triple_mismatch_cold(&tpl_ref.slot_shapes.get(), a, b, c) })
    {
        tpl_ref.observe_bits_3_cold(a, b, c);
    }
    if let Some(tpl) = tpl_ref.inline_alloc.as_ref()
        && let Some((slot, payload)) = unsafe { tpl.try_allocate(activation_ref.fast_gc) }
    {
        let max_abc = (a as i64).max(b as i64).max(c as i64);
        unsafe {
            if max_abc >= (JsValue::JIT_STRING_TAG as i64)
                && (retain_fast_str(a) | retain_fast_str(b) | retain_fast_str(c))
            {
                mark_object_storage_non_gc_owned(slot.as_ptr());
            }
            let dst = payload.cast::<u64>();
            dst.write(a);
            dst.add(1).write(b);
            dst.add(2).write(c);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return activation_ref.push_object_bits_unrooted_raw(obj_bits);
        }
    }
    materialize_live_virtual_object_3_slow(activation, template, a, b, c)
}

#[allow(clippy::inline_always)]
#[inline(always)]
fn finish_materialize_live_virtual_object_3(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
    c: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    let max_abc = (a as i64).max(b as i64).max(c as i64);
    let tpl_ref = unsafe { &*template };
    if let Some(tpl) = tpl_ref.inline_alloc.as_ref()
        && let Some((slot, payload)) =
            unsafe { tpl.try_allocate_exact_inline::<3>(activation_ref.fast_gc) }
    {
        unsafe {
            if max_abc >= (JsValue::JIT_STRING_TAG as i64) {
                let Ok(ra) = retain_fast_str_try(a) else {
                    return retain_rc_overflow_u64();
                };
                let Ok(rb) = retain_fast_str_try(b) else {
                    return retain_rc_overflow_u64();
                };
                let Ok(rc) = retain_fast_str_try(c) else {
                    return retain_rc_overflow_u64();
                };
                if ra | rb | rc {
                    mark_object_storage_non_gc_owned(slot.as_ptr());
                }
            }
            let dst = payload.cast::<u64>();
            dst.write(a);
            dst.add(1).write(b);
            dst.add(2).write(c);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return objects.push_object_bits_unrooted_at(obj_idx, obj_bits);
        }
    }
    materialize_live_virtual_object_3_refill(activation, template, a, b, c)
}

#[inline(never)]
extern "C" fn materialize_live_virtual_object_3_shapes(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
    c: u64,
) -> u64 {
    let tpl_ref = unsafe { &*template };
    let shapes = tpl_ref.slot_shapes.get();
    if unsafe {
        slot_shape_mismatch(a, shapes[0])
            || slot_shape_mismatch(b, shapes[1])
            || slot_shape_mismatch(c, shapes[2])
    } {
        return materialize_live_virtual_object_3_refill(activation, template, a, b, c);
    }
    finish_materialize_live_virtual_object_3(activation, template, a, b, c)
}

pub(super) extern "C" fn materialize_live_virtual_object_3(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
    c: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    if obj_idx >= MAX_ROOTS {
        return 0;
    }
    let max_abc = (a as i64).max(b as i64).max(c as i64);
    if max_abc >= (JsValue::JIT_SYMBOL_TAG as i64) {
        return materialize_live_virtual_object_3_slow(activation, template, a, b, c);
    }
    let tpl_ref = unsafe { &*template };
    let [(min0, span0), (min1, span1), (min2, span2), ..] = tpl_ref.slot_bounds.get();
    if (a.wrapping_sub(min0) > span0)
        | (b.wrapping_sub(min1) > span1)
        | (c.wrapping_sub(min2) > span2)
    {
        return materialize_live_virtual_object_3_refill(activation, template, a, b, c);
    }
    if tpl_ref.has_slot_shapes.get() {
        return materialize_live_virtual_object_3_shapes(activation, template, a, b, c);
    }
    finish_materialize_live_virtual_object_3(activation, template, a, b, c)
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_3_prim_slow(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
    c: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let template = unsafe { &*template };
    let inline_capacity = template
        .inline_alloc
        .as_ref()
        .map_or(3, JitInlineTemplate::inline_capacity);
    unsafe {
        alloc_owned_ordinary_bits(
            activation_ref,
            &template.final_shape,
            inline_capacity,
            [
                JsValue::from_jit_primitive(a),
                JsValue::from_jit_primitive(b),
                JsValue::from_jit_primitive(c),
            ],
        )
    }
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_3_prim_refill(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
    c: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let tpl_ref = unsafe { &*template };
    let [(min0, span0), (min1, span1), (min2, span2), ..] = tpl_ref.slot_bounds.get();
    if (a.wrapping_sub(min0) > span0)
        | (b.wrapping_sub(min1) > span1)
        | (c.wrapping_sub(min2) > span2)
    {
        tpl_ref.observe_bits_3_cold(a, b, c);
    }
    if let Some(tpl) = tpl_ref.inline_alloc.as_ref()
        && let Some((slot, payload)) = unsafe { tpl.try_allocate(activation_ref.fast_gc) }
    {
        unsafe {
            let dst = payload.cast::<u64>();
            dst.write(a);
            dst.add(1).write(b);
            dst.add(2).write(c);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return activation_ref.push_object_bits_unrooted_raw(obj_bits);
        }
    }
    materialize_live_virtual_object_3_prim_slow(activation, template, a, b, c)
}

pub(super) extern "C" fn materialize_live_virtual_object_3_prim(
    activation: *mut Activation,
    template: *const MaterializeTemplate,
    a: u64,
    b: u64,
    c: u64,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    if obj_idx >= MAX_ROOTS {
        return 0;
    }
    let tpl_ref = unsafe { &*template };
    let [(min0, span0), (min1, span1), (min2, span2), ..] = tpl_ref.slot_bounds.get();
    if (a.wrapping_sub(min0) > span0)
        | (b.wrapping_sub(min1) > span1)
        | (c.wrapping_sub(min2) > span2)
    {
        return materialize_live_virtual_object_3_prim_refill(activation, template, a, b, c);
    }
    if let Some(tpl) = tpl_ref.inline_alloc.as_ref()
        && let Some((slot, payload)) =
            unsafe { tpl.try_allocate_exact_inline::<3>(activation_ref.fast_gc) }
    {
        unsafe {
            let dst = payload.cast::<u64>();
            dst.write(a);
            dst.add(1).write(b);
            dst.add(2).write(c);
            let obj_bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return objects.push_object_bits_unrooted_at(obj_idx, obj_bits);
        }
    }
    materialize_live_virtual_object_3_prim_refill(activation, template, a, b, c)
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_state_slow(
    activation: *mut Activation,
    table: *const VirtualStateTable,
    state_id: usize,
    values: *const JsValue,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let entry = unsafe { &(&*table).entries[state_id] };
    let obj = unsafe { entry.materialize(values) };
    activation_ref.push_object_bits(obj)
}

#[cold]
#[inline(never)]
extern "C" fn materialize_live_virtual_object_state_refill(
    activation: *mut Activation,
    table: *const VirtualStateTable,
    state_id: usize,
    values: *const JsValue,
) -> u64 {
    let activation_ref = unsafe { &*activation };
    let entry = unsafe { &(&*table).entries[state_id] };
    let count = entry.slot_order.len();
    if let Some(tpl) = entry.inline_alloc.as_ref()
        // SAFETY: The table pins `final_shape` and `values` stay live.
        && let Some((slot, payload)) = unsafe { tpl.try_allocate(activation_ref.fast_gc) }
    {
        // SAFETY: `tpl` reserves `slot_order.len()` inline slots and cloning into uncounted-object
        // slots cannot allocate or trigger GC.
        unsafe {
            let mut has_non_gc_owned = false;
            let dst = payload.cast::<std::mem::ManuallyDrop<JsValue>>();
            for (dst_idx, &src_idx) in entry.slot_order.iter().enumerate() {
                let value = &*values.add(src_idx);
                if value.is_non_gc_owned() {
                    has_non_gc_owned = true;
                }
                entry.final_shape.observe_slot_value(dst_idx as u32, value);
                dst.add(dst_idx).write(value.clone_uncounted_object_slot());
            }
            if count <= 8 {
                entry
                    .slot_bounds
                    .set(shape_slot_bounds::<8>(&entry.final_shape, entry.keys.len()));
                let shapes = shape_slot_shapes::<8>(&entry.final_shape, entry.keys.len());
                entry.has_slot_shapes.set(shapes.iter().any(|&s| s != 0));
                entry.slot_shapes.set(shapes);
            }
            if has_non_gc_owned {
                mark_object_storage_non_gc_owned(slot.as_ptr());
            }
            let bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return activation_ref.push_object_bits_unrooted_raw(bits);
        }
    }
    materialize_live_virtual_object_state_slow(activation, table, state_id, values)
}

/// Materializes a multi-state (growing) virtual object on a live execution
/// path, selecting the exact shape and property insertion order for `state_id`,
/// returning the tagged `JsObject` bits (`0` on failure).
pub(super) extern "C" fn materialize_live_virtual_object_state(
    activation: *mut Activation,
    table: *const VirtualStateTable,
    state_id: usize,
    values: *const JsValue,
) -> u64 {
    // SAFETY: activation, table, and spilled union field values stay live for
    // the duration of the call. Check root capacity before allocating.
    let activation_ref = unsafe { &*activation };
    let objects = unsafe { &*activation_ref.objects };
    let obj_idx = objects.len.get();
    if obj_idx >= MAX_ROOTS {
        return 0;
    }
    let entry = unsafe { &(&*table).entries[state_id] };
    let count = entry.slot_order.len();
    if count > 8 {
        return materialize_live_virtual_object_state_refill(activation, table, state_id, values);
    }
    // Read only the live fields. Copying all eight pairs here forces
    // the unused bounds into registers and spill slots even for small objects.
    let bounds: &Cell<[(u64, u64)]> = &entry.slot_bounds;
    let mut ordered = [0u64; 8];
    let mut max_word = i64::MIN;
    let mut widen = false;
    // SAFETY: `entry.slot_order` maps each property slot to a valid initialized union slot.
    let words_base = values.cast::<u64>();
    for (dst_idx, &src_idx) in entry.slot_order.iter().enumerate() {
        let w = unsafe { words_base.add(src_idx).read() };
        ordered[dst_idx] = w;
        max_word = max_word.max(w as i64);
        let (min, span) = bounds.as_slice_of_cells()[dst_idx].get();
        widen |= w.wrapping_sub(min) > span;
    }
    if max_word >= (JsValue::JIT_SYMBOL_TAG as i64) {
        return materialize_live_virtual_object_state_slow(activation, table, state_id, values);
    }
    if !widen
        && entry.has_slot_shapes.get()
        && unsafe { slot_shapes_slice_mismatch(&entry.slot_shapes.get(), &ordered[..count]) }
    {
        widen = true;
    }
    if widen {
        return materialize_live_virtual_object_state_refill(activation, table, state_id, values);
    }
    if let Some(tpl) = entry.inline_alloc.as_ref()
        && let Some((slot, payload)) = unsafe { tpl.try_allocate_inline(activation_ref.fast_gc) }
    {
        unsafe {
            if max_word >= (JsValue::JIT_STRING_TAG as i64) {
                let mut owned = false;
                for &w in &ordered[..count] {
                    let Ok(r) = retain_fast_str_try(w) else {
                        return retain_rc_overflow_u64();
                    };
                    owned |= r;
                }
                if owned {
                    mark_object_storage_non_gc_owned(slot.as_ptr());
                }
            }
            ptr::copy_nonoverlapping(ordered.as_ptr(), payload.cast::<u64>(), count);
            let bits = (slot.as_ptr() as u64) | JsValue::JIT_FIRST_POINTER_TAG;
            return objects.push_object_bits_unrooted_at(obj_idx, bits);
        }
    }
    materialize_live_virtual_object_state_refill(activation, table, state_id, values)
}

// Both exit and live materialization use the state's insertion order, which
// can differ from the order of the union slots in the native frame.
impl VirtualStateEntry {
    /// The caller must keep every referenced union slot initialized and live.
    unsafe fn materialize(&self, values: *const JsValue) -> JsObject {
        let inline_capacity = self
            .inline_alloc
            .as_ref()
            .map_or(self.slot_order.len(), JitInlineTemplate::inline_capacity);
        JsObject::from_shape_and_values_with_capacity(
            self.final_shape.clone(),
            self.slot_order.iter().map(|&i| {
                // SAFETY: The state layout maps each key to a valid union slot.
                unsafe { (&*values.add(i)).clone() }
            }),
            inline_capacity,
            OrdinaryObject,
        )
    }
}

/// Materializes a non-escaping virtual `arguments` object on a cold deopt
/// path, storing the rooted `JsValue` inside `activation.exit_virtuals`.
pub(super) extern "C" fn materialize_virtual_arguments(
    activation: *mut Activation,
    function: *const Function,
    inputs: *const Value,
    mapped: usize,
) -> *const JsValue {
    boa_gc::with_gc_deferred(|| {
        // SAFETY: called only on cold deopt exit; activation, function, and
        // spilled inputs stay live for the duration of the call.
        let function = unsafe { &*function };
        let ctx = unsafe { &mut *(*activation).context };
        let values: Vec<JsValue> = (0..function.key.arguments)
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
            MappedArguments::new(&func_obj, &[], &values, &env, ctx)
        } else {
            crate::builtins::function::arguments::UnmappedArguments::new(&values, ctx)
        };
        let boxed = Box::new(JsValue::from(obj));
        let ptr = ptr::from_ref(&*boxed);
        unsafe {
            (*activation).exit_virtuals.push(boxed);
        }
        ptr
    })
}

/// Materializes a LIFO scratch-backed `VirtualArray` on a cold deopt path,
/// storing the rooted `JsValue` inside `activation.exit_virtuals`.
pub(super) extern "C" fn materialize_virtual_array(
    activation: *mut Activation,
    function: *const Function,
    base_and_lane: usize,
    len: usize,
) -> *const JsValue {
    boa_gc::with_gc_deferred(|| {
        // SAFETY: called only on cold deopt exit; activation, function, and
        // `objects.scratch_slots[lane][base..base + len]` stay live and initialized.
        let activation_ref = unsafe { &*activation };
        let function = unsafe { &*function };
        let objects = unsafe { &*activation_ref.objects };
        let lane = base_and_lane >> 32;
        let base = base_and_lane & 0xFFFF_FFFF;
        debug_assert!(lane < super::SCRATCH_ARRAY_LANES);
        debug_assert!(base + len <= super::SCRATCH_ARRAY_CAP);
        let obj = if len == 0 {
            function
                .realm
                .intrinsics()
                .templates()
                .array()
                .create(Array, [JsValue::new(0)])
        } else {
            let mut dense = crate::object::DenseElementVec::with_capacity(len);
            for slot in &objects.scratch_slots[lane][base..base + len] {
                let value = unsafe { (&*slot.get()).assume_init_ref() };
                dense.push(value.clone());
            }
            function
                .realm
                .intrinsics()
                .templates()
                .array()
                .create_with_indexed_properties(
                    Array,
                    [JsValue::new(len as u32)],
                    IndexedProperties::dense_element(dense),
                )
        };
        let boxed = Box::new(JsValue::from(obj));
        let ptr = ptr::from_ref(&*boxed);
        unsafe {
            (*activation).exit_virtuals.push(boxed);
        }
        ptr
    })
}
