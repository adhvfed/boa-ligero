//! Cranelift lowering. VM registers and operand slots are SSA variables.

use std::{cell::Cell, mem::offset_of, rc::Rc};

use boa_gc::{Finalize, Gc, GcRefCell, Trace};
use cranelift_codegen::ir::{
    AbiParam, Block, FuncRef, InstBuilder, MemFlags, SigRef, StackSlot, StackSlotData,
    StackSlotKind, Type, Value,
    condcodes::{FloatCC, IntCC},
    types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Switch, Variable};
use cranelift_module::{Linkage, Module};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    Context, JsObject, JsValue,
    builtins::function::OrdinaryFunction,
    object::{
        ErasedObject, IndexedProperties, ObjectStorage, PropertyMap,
        internal_methods::{InternalObjectMethods, ordinary_get_prototype_of},
        shape::{Shape, SharedShape},
    },
    property::PropertyKey,
    vm::{
        NativeInheritedCache, NativeInheritedSlot, NativeNamedSlot, NativeOwnCache,
        NativeOwnSnapshot,
    },
};

use super::super::super::{
    primitive::{Binary, Primitive, checked_integer_arithmetic},
    property::{
        ReadReceiver, StorageCache, WriteReceiver, fixed_named_slot_cached, inherited_slot_cached,
        is_owning, verified_storage,
    },
};
use super::{
    super::{
        self as runtime, Activation, ActiveFrame, Artifact, Entry, Function, NativeTarget,
        ObjectRoots, RootSlots, SavedFrame, Tier, Value as NativeValue,
    },
    ACCUMULATOR_LOCATION, BindingRef, Call, ClassOrigin, ConstructKind, ConstructSite,
    DirectConstructMeta, DirectInitConstructMeta, Equality, InstanceOfCache, InstanceOfSlot,
    Intrinsic, KnownType, MAX_REGISTERS, ObjectLiteralMeta, Operation, OrdinaryConstructSite,
    RegUnboxedKind, Selected, Step, ValueClasses, ValueTypes, VirtualConstructGuard,
    VirtualConstructMeta, array_pop, array_push, binding_env_poison_flag, captured_slot,
    concat_strings, construct_initialized_direct, construct_ordinary_receiver, define_own_property,
    equal, float_rem, global, instance_of, length, materialize_virtual_object, math_pow,
    math_random, new_array, new_array_one, new_empty_object, new_i32_array, new_object_literal,
    push_array, read, read_indexed, string_char_at, string_char_code_at, to_string_primitive,
    truthy, type_of, write, write_captured, write_global, write_global_declarative, write_indexed,
    write_slot,
};
#[cfg(not(feature = "trace"))]
use super::{
    ApplyForwardConstructMeta, ApplyForwardInitConstructMeta, construct_apply_forward_receiver,
    construct_initialized_apply_forward,
};

const MAX_IR: usize = 49_152;
/// Receiver classes with remembered facts, per frame.
const MAX_RECEIVER_CLASSES: usize = 32;
const WORD: Type = types::I64;

#[derive(Default, Trace, Finalize)]
pub(in super::super) struct Dependencies {
    functions: Vec<Gc<Function>>,
    caches: Vec<Gc<NativeOwnCache>>,
    inherited_caches: Vec<Gc<NativeInheritedCache>>,
    inherited_slots: Vec<NativeInheritedSlot>,
    own_snapshots: Vec<NativeOwnSnapshot>,
    global_slots: Vec<NativeNamedSlot>,
    #[allow(
        clippy::vec_box,
        reason = "each cache address is embedded in generated code before the vec finishes growing"
    )]
    instanceof_caches: Vec<Box<InstanceOfCache>>,
    #[allow(
        clippy::vec_box,
        reason = "each metadata address is embedded in generated code before the vec finishes growing"
    )]
    direct_construct_caches: Vec<Box<DirectConstructMeta>>,
    #[allow(
        clippy::vec_box,
        reason = "each metadata address is embedded in generated code before the vec finishes growing"
    )]
    direct_init_construct_caches: Vec<Box<DirectInitConstructMeta>>,
    #[allow(
        clippy::vec_box,
        reason = "each metadata address is embedded in generated code before the vec finishes growing"
    )]
    object_literals: Vec<Box<ObjectLiteralMeta>>,
    #[cfg(not(feature = "trace"))]
    #[allow(
        clippy::vec_box,
        reason = "each metadata address is embedded in generated code before the vec finishes growing"
    )]
    apply_forward_metas: Vec<Box<ApplyForwardConstructMeta>>,
    #[cfg(not(feature = "trace"))]
    #[allow(
        clippy::vec_box,
        reason = "each metadata address is embedded in generated code before the vec finishes growing"
    )]
    apply_forward_init_metas: Vec<Box<ApplyForwardInitConstructMeta>>,
    #[allow(
        clippy::vec_box,
        reason = "each template address is embedded in generated code before the vec finishes growing"
    )]
    virtual_construct_metas: Vec<Box<VirtualConstructMeta>>,
    #[unsafe_ignore_trace]
    targets: Vec<Rc<NativeTarget>>,
    #[unsafe_ignore_trace]
    pure_targets: Vec<Rc<NativeTarget>>,
    #[unsafe_ignore_trace]
    inlined_callers: Vec<runtime::Key>,
    #[unsafe_ignore_trace]
    call_sites: Vec<(u64, u32, runtime::Key)>,
    #[unsafe_ignore_trace]
    intrinsic_sites: Vec<(u64, u32)>,
    #[unsafe_ignore_trace]
    construct_sites: Vec<(u64, u32)>,
}

impl Dependencies {
    pub(in super::super) fn has_retired_callee(&self) -> bool {
        self.targets.iter().any(|target| !target.is_active())
            || self
                .pure_targets
                .iter()
                .any(|target| !target.is_pure_active())
    }

    pub(in super::super) fn calls_target(&self, target: &Rc<NativeTarget>) -> bool {
        self.targets
            .iter()
            .any(|existing| Rc::ptr_eq(existing, target))
    }

    pub(in super::super) fn inlined_caller(&self, key: runtime::Key) -> bool {
        self.inlined_callers.contains(&key)
    }

    pub(in super::super) fn has_dynamic_target(&self) -> bool {
        !self.targets.is_empty()
    }

    pub(in super::super) fn has_materialized_pure_target(&self) -> bool {
        self.pure_targets
            .iter()
            .any(|target| target.materializes.get())
    }

    pub(in super::super) fn has_call_target(&self, code: u64, pc: u32, key: runtime::Key) -> bool {
        self.call_sites.contains(&(code, pc, key))
    }

    pub(in super::super) fn has_intrinsic(&self, code: u64, pc: u32) -> bool {
        self.intrinsic_sites.contains(&(code, pc))
    }

    pub(in super::super) fn has_construct_site(&self, code: u64, pc: u32) -> bool {
        self.construct_sites.contains(&(code, pc))
    }
}

pub(in super::super) fn compile(
    tier: &mut Tier,
    function: &Gc<Function>,
    target: &Rc<NativeTarget>,
    selected: &Selected,
    serial: usize,
    reclaims_roots: bool,
) -> Option<Gc<Artifact>> {
    let type_names = tier.type_names.as_ptr() as usize;
    let module = &mut *tier.module;
    let mut context = module.make_context();
    context.func.signature = module.make_signature();
    context
        .func
        .signature
        .params
        .extend([AbiParam::new(WORD); 7]);
    context
        .func
        .signature
        .returns
        .push(AbiParam::new(types::I8));
    let (predeclared_id, self_func) = if selected.has_self_recursion {
        let id = module
            .declare_function(
                &format!("optimized_{serial}"),
                Linkage::Local,
                &context.func.signature,
            )
            .ok()?;
        let func_ref = module.declare_func_in_func(id, &mut context.func);
        (Some(id), Some(func_ref))
    } else {
        (None, None)
    };
    let mut builder_context = FunctionBuilderContext::new();
    let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    let &[
        activation,
        input_ptr,
        receiver,
        first,
        second,
        result,
        depth,
    ] = builder.block_params(entry)
    else {
        unreachable!()
    };
    let context_ptr = builder.ins().load(
        WORD,
        MemFlags::trusted(),
        activation,
        offset_of!(Activation, context) as i32,
    );
    let returns = builder.create_block();
    builder.append_block_param(returns, WORD);
    builder.append_block_param(returns, WORD);
    let mut emitter = Emitter {
        signatures: Signatures::new(&mut builder, module),
        builder: &mut builder,
        activation,
        context: context_ptr,
        self_func,
        dependencies: Dependencies::default(),
        profiling: tier.profile.is_some(),
        // A loop that runs longer than the root areas have room for would
        // otherwise leave optimized code in its first call.
        reclaims_roots: true,
        self_recursive: selected.recursive,
        self_materializes: selected.materializes,
        type_names,
        facts: Vec::new(),
        holders: FxHashMap::default(),
        global_values: FxHashMap::default(),
        nonzero: Vec::new(),
        next_virtual_id: 0,
    };
    emitter.predeclare_global_values(function, selected);
    let inputs = emitter.inputs(
        input_ptr,
        &[receiver, first, second],
        function.key.arguments,
    );
    emitter.function(
        function,
        selected,
        FrameEntry {
            input_ptr: Some(input_ptr),
            inputs: &inputs,
            depth,
            returns,
            callers: &[],
            construct_miss: None,
            staged_init: None,
            input_facts: &[],
            input_types: &[],
            input_virtuals: &[],
            return_virtual: None,
            is_construct: false,
        },
    );
    let dependencies = emitter.dependencies;
    let nonzero = emitter.nonzero;
    builder.switch_to_block(returns);
    let value = Pair::block_params(&builder, returns);
    value.store(&mut builder, result, 0);
    let done = builder.ins().iconst(types::I8, 1);
    builder.ins().return_(&[done]);
    builder.seal_all_blocks();
    builder.finalize();
    fold_known_branches(&mut context.func, &nonzero);

    let work: usize = context
        .func
        .layout
        .blocks()
        .map(|block| context.func.layout.block_insts(block).count())
        .sum();
    tier.work = tier.work.saturating_add(work);
    if work > MAX_IR || tier.work > runtime::MAX_WORK {
        return None;
    }
    let result = (|| {
        let id = match predeclared_id {
            Some(id) => id,
            None => module
                .declare_function(
                    &format!("optimized_{serial}"),
                    Linkage::Local,
                    &context.func.signature,
                )
                .ok()?,
        };
        module.define_function(id, &mut context).ok()?;
        let code_bytes = context.compiled_code()?.code_buffer().len();
        module.finalize_definitions().ok()?;
        Some((module.get_finalized_function(id), code_bytes))
    })();
    let Some((address, code_bytes)) = result else {
        // Keep already published entries and shut off further definitions.
        tier.work = runtime::MAX_WORK;
        return None;
    };
    tier.code_bytes += code_bytes;
    // SAFETY: this address has the ABI declared above. Tier owns the module
    // and retains all referenced metadata and entries until it is dropped.
    let entry = unsafe { std::mem::transmute::<*const u8, Entry>(address) };
    Some(Gc::new(Artifact {
        entry,
        target: Rc::clone(target),
        depth: selected.depth,
        stack: selected.stack,
        frame_stack: selected.frame_stack,
        recursive: selected.recursive,
        materializes: selected.materializes,
        pure_constructor: selected.pure_constructor,
        reclaims_roots,
        retains_frame: selected.retains_frame(&function.plan),
        enabled: Cell::new(1),
        retry: Cell::new(false),
        ir_work: work,
        misses: Cell::new(0),
        samples: Cell::new(0),
        sampled_exits: Cell::new(0),
        dependencies,
    }))
}

struct Signatures {
    capture: SigRef,
    mark_construct: SigRef,
    clone: SigRef,
    release_call_roots: SigRef,
    compact_roots: SigRef,
    rollback_construct: SigRef,
    read: SigRef,
    length: SigRef,
    write: SigRef,
    write_slot: SigRef,
    write_global: SigRef,
    env_poison_flag: SigRef,
    global: SigRef,
    captured: SigRef,
    type_of: SigRef,
    instance_of: SigRef,
    float_rem: SigRef,
    read_indexed: SigRef,
    write_indexed: SigRef,
    truth: SigRef,
    equal: SigRef,
    call: SigRef,
    runtime_call: SigRef,
    event: SigRef,
    boundary: SigRef,
    preemption: SigRef,
    math_random: SigRef,
    math_pow: SigRef,
    array_push: SigRef,
    array_pop: SigRef,
    string_char_code_at: SigRef,
    string_char_at: SigRef,
    enter_loop: SigRef,
    fast_loop: SigRef,
}

impl Signatures {
    fn new(builder: &mut FunctionBuilder<'_>, module: &impl Module) -> Self {
        let mut signature = |params: &[Type], result: Option<Type>| {
            let mut sig = module.make_signature();
            sig.params.extend(params.iter().copied().map(AbiParam::new));
            sig.returns.extend(result.map(AbiParam::new));
            builder.import_signature(sig)
        };
        Self {
            capture: signature(&[WORD, WORD], None),
            mark_construct: signature(&[WORD], None),
            clone: signature(&[WORD; 2], Some(WORD)),
            release_call_roots: signature(&[WORD; 3], Some(WORD)),
            compact_roots: signature(&[WORD; 5], None),
            rollback_construct: signature(&[WORD; 3], None),
            read: signature(&[WORD; 4], Some(WORD)),
            length: signature(&[WORD], Some(WORD)),
            write: signature(&[WORD; 6], Some(types::I8)),
            write_slot: signature(&[WORD; 3], None),
            write_global: signature(&[WORD; 4], Some(types::I8)),
            env_poison_flag: signature(&[WORD; 2], Some(WORD)),
            global: signature(&[WORD; 5], Some(WORD)),
            captured: signature(&[WORD; 3], Some(WORD)),
            type_of: signature(&[WORD; 3], Some(WORD)),
            instance_of: signature(&[WORD; 3], Some(types::I8)),
            float_rem: signature(&[types::F64, types::F64], Some(types::F64)),
            read_indexed: signature(&[WORD, WORD, types::I32, WORD], Some(types::I8)),
            write_indexed: signature(&[WORD, types::I32, WORD, WORD], Some(types::I8)),
            truth: signature(&[WORD; 2], Some(types::I8)),
            equal: signature(&[WORD, WORD, WORD, WORD, types::I8], Some(types::I8)),
            call: signature(&[WORD; 7], Some(types::I8)),
            runtime_call: signature(&[WORD; 5], Some(types::I8)),
            event: signature(&[WORD, types::I8], None),
            boundary: signature(&[WORD, WORD], None),
            preemption: signature(&[WORD], Some(types::I8)),
            math_random: signature(&[], Some(types::F64)),
            math_pow: signature(&[types::F64, types::F64], Some(types::F64)),
            array_push: signature(&[WORD; 4], Some(WORD)),
            array_pop: signature(&[WORD; 4], Some(types::I8)),
            string_char_code_at: signature(&[WORD; 3], Some(WORD)),
            string_char_at: signature(&[WORD; 4], Some(WORD)),
            enter_loop: signature(&[WORD; 8], Some(types::I32)),
            fast_loop: signature(&[WORD; 6], Some(types::I32)),
        }
    }
}

#[derive(Clone, Copy)]
struct Pair {
    bits: Value,
    owner: Value,
}

impl Pair {
    fn block_params(builder: &FunctionBuilder<'_>, block: Block) -> Self {
        let arguments = builder.block_params(block);
        Self {
            bits: arguments[0],
            owner: arguments[1],
        }
    }

    fn block_params_with_primitive(builder: &mut FunctionBuilder<'_>, block: Block) -> Self {
        let bits = builder.block_params(block)[0];
        let owner = builder.ins().iconst(WORD, 0);
        Self { bits, owner }
    }

    fn store(self, builder: &mut FunctionBuilder<'_>, address: Value, index: usize) {
        let offset = (index * size_of::<NativeValue>()) as i32;
        builder.ins().store(
            MemFlags::trusted(),
            self.bits,
            address,
            offset + offset_of!(NativeValue, bits) as i32,
        );
        builder.ins().store(
            MemFlags::trusted(),
            self.owner,
            address,
            offset + offset_of!(NativeValue, owner) as i32,
        );
    }

    fn load(builder: &mut FunctionBuilder<'_>, address: Value, index: usize) -> Self {
        let offset = (index * size_of::<NativeValue>()) as i32;
        Self {
            bits: builder.ins().load(
                WORD,
                MemFlags::trusted(),
                address,
                offset + offset_of!(NativeValue, bits) as i32,
            ),
            owner: builder.ins().load(
                WORD,
                MemFlags::trusted(),
                address,
                offset + offset_of!(NativeValue, owner) as i32,
            ),
        }
    }
}

#[derive(Clone, Copy)]
struct Slot(Variable, Variable);

impl Slot {
    fn new(builder: &mut FunctionBuilder<'_>, value: Pair) -> Self {
        let slot = Self(builder.declare_var(WORD), builder.declare_var(WORD));
        slot.set(builder, value);
        slot
    }

    fn set(self, builder: &mut FunctionBuilder<'_>, value: Pair) {
        builder.def_var(self.0, value.bits);
        builder.def_var(self.1, value.owner);
    }

    fn get(self, builder: &mut FunctionBuilder<'_>) -> Pair {
        Pair {
            bits: builder.use_var(self.0),
            owner: builder.use_var(self.1),
        }
    }
}

/// SSA storage for a frame register: either a boxed `(bits, owner)` pair or an
/// unboxed primitive (`i32`, `f64`, or `i8` bool) that is lazily boxed only
/// when crossing a boxed boundary or deopt snapshot.
#[derive(Clone, Copy)]
enum RegSlot {
    Boxed(Slot),
    I32(Variable),
    F64(Variable),
    Bool(Variable),
}

impl RegSlot {
    fn new(
        builder: &mut FunctionBuilder<'_>,
        kind: Option<RegUnboxedKind>,
        undefined: Pair,
    ) -> Self {
        match kind {
            None => Self::Boxed(Slot::new(builder, undefined)),
            Some(RegUnboxedKind::I32) => {
                let var = builder.declare_var(types::I32);
                let zero = builder.ins().iconst(types::I32, 0);
                builder.def_var(var, zero);
                Self::I32(var)
            }
            Some(RegUnboxedKind::F64) => {
                let var = builder.declare_var(types::F64);
                let zero = builder.ins().f64const(0.0);
                builder.def_var(var, zero);
                Self::F64(var)
            }
            Some(RegUnboxedKind::Bool) => {
                let var = builder.declare_var(types::I8);
                let zero = builder.ins().iconst(types::I8, 0);
                builder.def_var(var, zero);
                Self::Bool(var)
            }
        }
    }

    fn get_pair(self, builder: &mut FunctionBuilder<'_>) -> Pair {
        match self {
            Self::Boxed(slot) => slot.get(builder),
            Self::I32(var) => {
                let value = builder.use_var(var);
                let payload = builder.ins().uextend(WORD, value);
                let bits = builder
                    .ins()
                    .bor_imm(payload, JsValue::JIT_INT32_TAG as i64);
                let owner = builder.ins().iconst(WORD, 0);
                Pair { bits, owner }
            }
            Self::F64(var) => {
                let value = builder.use_var(var);
                let nan = builder.ins().fcmp(FloatCC::Unordered, value, value);
                let raw = builder.ins().bitcast(WORD, MemFlags::new(), value);
                let canonical = builder.ins().iconst(WORD, JsValue::nan().jit_bits() as i64);
                let bits = builder.ins().select(nan, canonical, raw);
                let owner = builder.ins().iconst(WORD, 0);
                Pair { bits, owner }
            }
            Self::Bool(var) => {
                let value = builder.use_var(var);
                let ext = builder.ins().uextend(WORD, value);
                let bits = builder
                    .ins()
                    .bor_imm(ext, JsValue::from(false).jit_bits() as i64);
                let owner = builder.ins().iconst(WORD, 0);
                Pair { bits, owner }
            }
        }
    }

    fn set_pair(self, builder: &mut FunctionBuilder<'_>, value: Pair) {
        match self {
            Self::Boxed(slot) => slot.set(builder, value),
            Self::I32(var) => {
                let raw = builder.ins().ireduce(types::I32, value.bits);
                builder.def_var(var, raw);
            }
            Self::F64(var) => {
                let raw = builder
                    .ins()
                    .bitcast(types::F64, MemFlags::new(), value.bits);
                builder.def_var(var, raw);
            }
            Self::Bool(var) => {
                let raw = builder.ins().ireduce(types::I8, value.bits);
                builder.def_var(var, raw);
            }
        }
    }

    fn set_i32(self, builder: &mut FunctionBuilder<'_>, value: Value) {
        match self {
            Self::I32(var) => builder.def_var(var, value),
            Self::Boxed(slot) => {
                let payload = builder.ins().uextend(WORD, value);
                let bits = builder
                    .ins()
                    .bor_imm(payload, JsValue::JIT_INT32_TAG as i64);
                let owner = builder.ins().iconst(WORD, 0);
                slot.set(builder, Pair { bits, owner });
            }
            Self::F64(_) | Self::Bool(_) => unreachable!("set_i32 on non-i32 register"),
        }
    }

    fn set_f64(self, builder: &mut FunctionBuilder<'_>, value: Value) {
        match self {
            Self::F64(var) => builder.def_var(var, value),
            Self::Boxed(slot) => {
                let nan = builder.ins().fcmp(FloatCC::Unordered, value, value);
                let raw = builder.ins().bitcast(WORD, MemFlags::new(), value);
                let canonical = builder.ins().iconst(WORD, JsValue::nan().jit_bits() as i64);
                let bits = builder.ins().select(nan, canonical, raw);
                let owner = builder.ins().iconst(WORD, 0);
                slot.set(builder, Pair { bits, owner });
            }
            Self::I32(_) | Self::Bool(_) => unreachable!("set_f64 on non-f64 register"),
        }
    }

    fn set_bool(self, builder: &mut FunctionBuilder<'_>, value: Value) {
        match self {
            Self::Bool(var) => builder.def_var(var, value),
            Self::Boxed(slot) => {
                let ext = builder.ins().uextend(WORD, value);
                let bits = builder
                    .ins()
                    .bor_imm(ext, JsValue::from(false).jit_bits() as i64);
                let owner = builder.ins().iconst(WORD, 0);
                slot.set(builder, Pair { bits, owner });
            }
            Self::I32(_) | Self::F64(_) => unreachable!("set_bool on non-bool register"),
        }
    }

    fn set_const(self, builder: &mut FunctionBuilder<'_>, bits: u64) {
        match self {
            Self::Boxed(slot) => {
                let bits = builder.ins().iconst(WORD, bits as i64);
                let owner = builder.ins().iconst(WORD, 0);
                slot.set(builder, Pair { bits, owner });
            }
            Self::I32(var) => {
                let raw = builder
                    .ins()
                    .iconst(types::I32, i64::from(bits as u32 as i32));
                builder.def_var(var, raw);
            }
            Self::F64(var) => {
                let raw = builder.ins().f64const(f64::from_bits(bits));
                builder.def_var(var, raw);
            }
            Self::Bool(var) => {
                let raw = builder.ins().iconst(types::I8, (bits & 1) as i64);
                builder.def_var(var, raw);
            }
        }
    }

    fn move_from(self, builder: &mut FunctionBuilder<'_>, src: Self) {
        match (self, src) {
            (Self::I32(dst), Self::I32(src))
            | (Self::F64(dst), Self::F64(src))
            | (Self::Bool(dst), Self::Bool(src)) => {
                let value = builder.use_var(src);
                builder.def_var(dst, value);
            }
            (Self::Boxed(dst), Self::Boxed(src)) => {
                let value = src.get(builder);
                dst.set(builder, value);
            }
            _ => {
                let pair = src.get_pair(builder);
                self.set_pair(builder, pair);
            }
        }
    }
}

/// What a guard verified about the latest value of one value class, kept in
/// variables so it survives the joins after cold paths.
///
/// A zero `shape` means nothing is known. A zero `write_shape` means writes
/// were not verified. Every path that could change the object, and every new
/// value of the class, sets both to zero.
///
/// The facts hold only shapes. A guard that reuses them loads the storage
/// again, since two loads cost less than keeping more values alive.
#[derive(Clone, Copy)]
struct ReceiverFacts {
    /// The shared shape of an object that allows cached reads of own slots.
    shape: Variable,
    /// The same shape when the object also uses the ordinary internal
    /// methods, so cached writes of own slots are allowed. Only a class that
    /// is written has it.
    write_shape: Option<Variable>,
}

impl ReceiverFacts {
    fn new(builder: &mut FunctionBuilder<'_>, writes: bool) -> Self {
        Self {
            shape: builder.declare_var(WORD),
            write_shape: writes.then(|| builder.declare_var(WORD)),
        }
    }

    fn variables(self) -> impl Iterator<Item = Variable> {
        std::iter::once(self.shape).chain(self.write_shape)
    }
}

/// A fixed holder object with the layout that one guard expects.
type HolderKey = (usize, i64, usize, usize, u64);

/// A specific slot on a verified global object cached across reads.
type GlobalValueKey = (HolderKey, u32);

#[derive(Clone, Copy)]
struct GlobalValueCache {
    valid: Variable,
    bits: Variable,
    owner: Variable,
    shape_tag: i64,
}

fn holder_key(object: usize, field: &NativeNamedSlot) -> HolderKey {
    let (tag, identity) = field.shape.jit_identity();
    let version = field
        .shape
        .jit_layout_version_ptr()
        .map_or(0, |pointer| pointer as usize);
    (object, tag, identity, version, field.version)
}

/// Static description of a scalar-replaced `FinalShapeInit` object used during
/// escape analysis.
#[derive(Clone)]
struct VirtualSpec {
    final_shape_addr: usize,
    keys: Rc<[PropertyKey]>,
}

/// Live scalar-replaced object tracked during Cranelift lowering.
///
/// Cloning shares `fields`, so passing the same virtual object to multiple
/// parameters (`dst.dot(dst)`) or keeping it across an inlined call observes
/// mutations immediately and materializes to the exact same heap object on
/// deopt (`===` identity preserved).
#[derive(Clone)]
struct VirtualObject {
    id: u32,
    template_ptr: usize,
    final_shape_addr: usize,
    keys: Rc<[PropertyKey]>,
    fields: Rc<[Slot]>,
}

impl VirtualObject {
    fn spec(&self) -> VirtualSpec {
        VirtualSpec {
            final_shape_addr: self.final_shape_addr,
            keys: Rc::clone(&self.keys),
        }
    }

    fn slot_of(&self, name: &PropertyKey) -> Option<usize> {
        self.keys.iter().position(|key| key == name)
    }

    fn to_snapshot_value(&self) -> SnapshotValue {
        SnapshotValue::Virtual(Box::new(SnapshotVirtual {
            id: self.id,
            template_ptr: self.template_ptr,
            fields: Rc::clone(&self.fields),
        }))
    }
}

struct Frame<'a> {
    function: &'a Gc<Function>,
    selected: &'a Selected,
    inputs: &'a [Pair],
    input_ptr: Option<Value>,
    registers: Vec<RegSlot>,
    operands: Vec<Slot>,
    accumulator: Slot,
    loop_iterations: Option<Variable>,
    root_bases: Option<(Value, Value)>,
    poison_flag: Option<Value>,
    depth: Value,
    returns: Block,
    construct_miss: Option<Block>,
    staged_init: Option<(&'a FxHashMap<u32, usize>, &'a [Slot])>,
    blocks: FxHashMap<u32, Block>,
    misses: FxHashMap<u32, Block>,
    methods: FxHashMap<u32, MethodDispatch<'a>>,
    spill: StackSlot,
    loop_regs: Option<StackSlot>,
    loop_iters_slot: Option<StackSlot>,
    classes: ValueClasses,
    types: ValueTypes,
    input_types: &'a [KnownType],
    /// Scalar-replaced virtual objects mapped by `ValueClasses` id.
    virtuals: FxHashMap<u32, VirtualObject>,
    /// Index into `Dependencies::virtual_construct_metas` for each virtualized
    /// `Step::Construct` PC in this frame.
    virtual_constructs: FxHashMap<u32, usize>,
    /// Virtual inputs passed to this inlined frame (aligned with `inputs`).
    input_virtuals: &'a [Option<VirtualObject>],
    /// Caller-provided virtual object to populate for `Step::Return`, if any.
    return_virtual: Option<&'a VirtualObject>,
    /// Whether each operation index can reach a `Step::Return`.
    can_return: Vec<bool>,
    /// Facts for each value class that is a receiver often enough.
    class_facts: FxHashMap<u32, ReceiverFacts>,
    /// The receiver facts of each named load or store, by PC.
    receivers: FxHashMap<u32, ReceiverFacts>,
    /// Facts to forget when control enters the operation at a PC.
    merge_resets: FxHashMap<u32, Vec<ReceiverFacts>>,
    /// Facts to forget when the operation at a PC produces new results.
    result_resets: FxHashMap<u32, Vec<ReceiverFacts>>,
    /// Whether this frame was entered as a `[[Construct]]` call.
    is_construct: bool,
}

#[derive(Clone, Copy)]
struct FrameEntry<'a> {
    input_ptr: Option<Value>,
    inputs: &'a [Pair],
    depth: Value,
    returns: Block,
    callers: &'a [&'a Snapshot],
    construct_miss: Option<Block>,
    staged_init: Option<(&'a FxHashMap<u32, usize>, &'a [Slot])>,
    /// The caller's facts about each input, for an inlined call.
    input_facts: &'a [Option<ReceiverFacts>],
    /// Static value types known about each input, for an inlined call.
    input_types: &'a [KnownType],
    /// Scalar-replaced virtual objects passed as inputs to an inlined call.
    input_virtuals: &'a [Option<VirtualObject>],
    /// Caller-owned virtual object populated directly by a virtual-returning callee.
    return_virtual: Option<&'a VirtualObject>,
    /// Whether this frame was entered as a `[[Construct]]` call.
    is_construct: bool,
}

impl Frame<'_> {
    fn virtual_of(&self, class: u32) -> Option<&VirtualObject> {
        (class != 0).then(|| self.virtuals.get(&class)).flatten()
    }

    fn snapshot(
        &self,
        builder: &mut FunctionBuilder<'_>,
        op_index: usize,
        pc: u32,
        operands: usize,
    ) -> Snapshot {
        let live = self.function.plan.live_registers(pc);
        let class_state = self.classes.state(op_index);
        let mut state = Vec::with_capacity(self.registers.len() + operands + 1);
        state.extend(self.registers.iter().enumerate().map(|(index, slot)| {
            (live & (1_u64 << index) != 0).then(|| {
                self.virtual_of(class_state[index]).map_or_else(
                    || SnapshotValue::Concrete(slot.get_pair(builder)),
                    VirtualObject::to_snapshot_value,
                )
            })
        }));
        state.extend((0..operands).map(|slot| {
            Some(
                self.virtual_of(class_state[MAX_REGISTERS + slot])
                    .map_or_else(
                        || SnapshotValue::Concrete(self.operands[slot].get(builder)),
                        VirtualObject::to_snapshot_value,
                    ),
            )
        }));
        state.push(Some(
            self.virtual_of(class_state[ACCUMULATOR_LOCATION])
                .map_or_else(
                    || SnapshotValue::Concrete(self.accumulator.get(builder)),
                    VirtualObject::to_snapshot_value,
                ),
        ));
        let inputs = self.input_ptr.map_or_else(
            || {
                SnapshotInputs::Ssa(
                    self.inputs
                        .iter()
                        .enumerate()
                        .map(|(index, pair)| {
                            self.input_virtuals
                                .get(index)
                                .and_then(Option::as_ref)
                                .map_or_else(
                                    || SnapshotValue::Concrete(*pair),
                                    VirtualObject::to_snapshot_value,
                                )
                        })
                        .collect(),
                )
            },
            SnapshotInputs::Stack,
        );
        Snapshot {
            function: std::ptr::from_ref::<Function>(&**self.function),
            inputs,
            pc,
            operands,
            loop_iterations: self.loop_iterations.map(|count| builder.use_var(count)),
            live_registers: live,
            state,
            spill: self.spill,
            is_construct: self.is_construct,
        }
    }
}

#[derive(Clone, Copy)]
struct MethodDispatch<'a> {
    selector: Variable,
    targets: &'a [Call],
}

#[derive(Clone)]
struct SnapshotVirtual {
    id: u32,
    template_ptr: usize,
    fields: Rc<[Slot]>,
}

#[derive(Clone)]
enum SnapshotValue {
    Concrete(Pair),
    Virtual(Box<SnapshotVirtual>),
}

struct Snapshot {
    function: *const Function,
    inputs: SnapshotInputs,
    pc: u32,
    operands: usize,
    loop_iterations: Option<Value>,
    live_registers: u64,
    state: Vec<Option<SnapshotValue>>,
    spill: StackSlot,
    is_construct: bool,
}

enum SnapshotInputs {
    Stack(Value),
    Ssa(Vec<SnapshotValue>),
}

#[allow(
    clippy::struct_excessive_bools,
    reason = "emitter flags are independent compilation properties"
)]
struct Emitter<'a, 'b> {
    builder: &'a mut FunctionBuilder<'b>,
    signatures: Signatures,
    activation: Value,
    context: Value,
    self_func: Option<FuncRef>,
    dependencies: Dependencies,
    profiling: bool,
    reclaims_roots: bool,
    self_recursive: bool,
    self_materializes: bool,
    type_names: usize,
    /// Every receiver fact variable of the frames being emitted.
    facts: Vec<Variable>,
    /// The storage address of each verified fixed holder, or zero.
    holders: FxHashMap<HolderKey, Variable>,
    /// Cached values loaded from fixed global slots, invalidated on clobber/writes/compaction.
    global_values: FxHashMap<GlobalValueKey, GlobalValueCache>,
    /// Values that are never zero: verified shapes and storage addresses.
    nonzero: Vec<Value>,
    /// Monotonic identity counter for scalar-replaced virtual objects.
    next_virtual_id: u32,
}

/// Turns each conditional branch on a value that is known on every path into
/// a jump.
///
/// A call sets the fact variables to zero, and a guard sets them to a verified
/// shape or storage address. The variables reach later guards through block
/// parameters, and Cranelift keeps a branch on a block parameter. Without
/// this pass, a guard right after a call tests a fact that cannot hold, and a
/// second guard on the same object tests one that always holds.
///
/// `nonzero` lists values besides constants that are never zero.
fn fold_known_branches(func: &mut cranelift_codegen::ir::Function, nonzero: &[Value]) {
    use cranelift_codegen::ir::{BlockArg, InstructionData, Opcode, ValueDef};

    const ZERO: usize = 0;
    const NONZERO: usize = 1;

    let roots = nonzero
        .iter()
        .map(|&value| func.dfg.resolve_aliases(value))
        .collect::<FxHashSet<_>>();
    // Which of zero and nonzero `value` can be, unless it is a block parameter.
    let possible = |func: &cranelift_codegen::ir::Function, value: Value| {
        let constant = match func.dfg.value_def(value) {
            ValueDef::Result(inst, _) => match func.dfg.insts[inst] {
                InstructionData::UnaryImm {
                    opcode: Opcode::Iconst,
                    imm,
                } => Some(imm.bits()),
                _ => None,
            },
            _ => None,
        };
        match constant {
            Some(0) => [true, false],
            Some(_) => [false, true],
            None if roots.contains(&value) => [false, true],
            None => [true, true],
        }
    };
    // A block parameter can be neither until an edge passes it something,
    // which holds for a block no edge reaches. A parameter that receives
    // another parameter follows it.
    let mut followers: FxHashMap<Value, Vec<Value>> = FxHashMap::default();
    let mut can_be = [FxHashSet::default(), FxHashSet::default()];
    let mut pending = Vec::new();
    let mut allow = |can_be: &mut [FxHashSet<Value>; 2], kind: usize, param: Value| {
        if can_be[kind].insert(param) {
            pending.push((kind, param));
        }
    };
    if let Some(entry) = func.layout.entry_block() {
        for &param in func.dfg.block_params(entry) {
            allow(&mut can_be, ZERO, param);
            allow(&mut can_be, NONZERO, param);
        }
    }
    for block in func.layout.blocks() {
        let Some(inst) = func.layout.last_inst(block) else {
            continue;
        };
        let destinations = func.dfg.insts[inst]
            .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables);
        for call in destinations {
            let target = call.block(&func.dfg.value_lists);
            let params = func.dfg.block_params(target);
            for (arg, &param) in call.args(&func.dfg.value_lists).zip(params) {
                let kinds = match arg {
                    BlockArg::Value(value) => {
                        let source = func.dfg.resolve_aliases(value);
                        if matches!(func.dfg.value_def(source), ValueDef::Param(..)) {
                            followers.entry(source).or_default().push(param);
                            continue;
                        }
                        possible(func, source)
                    }
                    _ => [true, true],
                };
                for kind in [ZERO, NONZERO] {
                    if kinds[kind] {
                        allow(&mut can_be, kind, param);
                    }
                }
            }
        }
    }
    while let Some((kind, value)) = pending.pop() {
        for &param in followers.get(&value).into_iter().flatten() {
            if can_be[kind].insert(param) {
                pending.push((kind, param));
            }
        }
    }
    let blocks = func.layout.blocks().collect::<Vec<_>>();
    for block in blocks {
        let Some(inst) = func.layout.last_inst(block) else {
            continue;
        };
        let InstructionData::Brif {
            arg,
            blocks: [then, otherwise],
            ..
        } = func.dfg.insts[inst]
        else {
            continue;
        };
        let arg = func.dfg.resolve_aliases(arg);
        let kinds = match func.dfg.value_def(arg) {
            ValueDef::Param(..) => [can_be[ZERO].contains(&arg), can_be[NONZERO].contains(&arg)],
            _ => possible(func, arg),
        };
        let destination = match kinds {
            [_, false] => otherwise,
            [false, true] => then,
            [true, true] => continue,
        };
        func.dfg.insts[inst] = InstructionData::Jump {
            opcode: Opcode::Jump,
            destination,
        };
    }
}

/// Whether code after a call of `helper` must forget facts about objects.
///
/// Helpers that run no JavaScript and change no object keep them. So do the
/// helpers that record a frame for the interpreter, since generated code
/// leaves right after them.
fn forgets_facts(helper: usize) -> bool {
    if [
        truthy as *const () as usize,
        equal as *const () as usize,
        type_of as *const () as usize,
        float_rem as *const () as usize,
        math_pow as *const () as usize,
        math_random as *const () as usize,
        length as *const () as usize,
        string_char_code_at as *const () as usize,
        string_char_at as *const () as usize,
        concat_strings as *const () as usize,
        to_string_primitive as *const () as usize,
        write_slot as *const () as usize,
        read as *const () as usize,
        read_indexed as *const () as usize,
        global as *const () as usize,
        instance_of as *const () as usize,
        captured_slot as *const () as usize,
        binding_env_poison_flag as *const () as usize,
        new_empty_object as *const () as usize,
        new_object_literal as *const () as usize,
        new_array as *const () as usize,
        new_array_one as *const () as usize,
        new_i32_array as *const () as usize,
        push_array as *const () as usize,
        array_push as *const () as usize,
        array_pop as *const () as usize,
        construct_ordinary_receiver as *const () as usize,
        construct_initialized_direct as *const () as usize,
        materialize_virtual_object as *const () as usize,
        runtime::clone_root as *const () as usize,
        runtime::profile_event as *const () as usize,
        runtime::profile_boundary as *const () as usize,
        runtime::capture_exit_frame as *const () as usize,
        runtime::capture_exit_frame_construct as *const () as usize,
        runtime::capture_loop_deopt_frame as *const () as usize,
        runtime::capture_loop_deopt_frame_construct as *const () as usize,
        runtime::restore_boundary_registers as *const () as usize,
        runtime::rollback_pure_construct_exit as *const () as usize,
    ]
    .contains(&helper)
    {
        return false;
    }
    #[cfg(not(feature = "trace"))]
    if helper == construct_apply_forward_receiver as *const () as usize
        || helper == construct_initialized_apply_forward as *const () as usize
    {
        return false;
    }
    true
}

fn plan_opaque_pcs(function: &Function) -> FxHashSet<u32> {
    let ops = &function.plan.operations;
    let has_pc = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).is_ok();
    function
        .plan
        .loops
        .iter()
        .filter(|site| site.operation_pcs().chain(site.exit_pcs()).all(has_pc))
        .flat_map(|site| site.operation_pcs().chain(site.exit_pcs()))
        .collect()
}

/// Returns the set of candidate `ValueClasses` in `function` that escape and
/// therefore must remain heap-allocated.
#[allow(clippy::too_many_arguments)]
fn find_escaped_classes(
    function: &Function,
    selected: &Selected,
    classes: &ValueClasses,
    opaque: &FxHashSet<u32>,
    can_return: &[bool],
    candidates: &FxHashMap<u32, VirtualSpec>,
    allowed_return_class: Option<u32>,
    self_materializes: bool,
) -> FxHashSet<u32> {
    let mut escaped = FxHashSet::default();
    if candidates.is_empty() {
        return escaped;
    }
    let ops = &function.plan.operations;
    let register_count = function.code().register_count as usize;
    let index_of = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).ok();

    let escape = |escaped: &mut FxHashSet<u32>, class: u32| {
        if class != 0 && candidates.contains_key(&class) {
            escaped.insert(class);
        }
    };
    let escape_live_state =
        |escaped: &mut FxHashSet<u32>, state: &[u32], live_regs: u64, depth: usize| {
            for (r, &class) in state.iter().enumerate().take(register_count) {
                if live_regs & (1_u64 << r) != 0 {
                    escape(escaped, class);
                }
            }
            for slot in 0..depth {
                escape(escaped, state[MAX_REGISTERS + slot]);
            }
            escape(escaped, state[ACCUMULATOR_LOCATION]);
        };

    for (op_index, op) in ops.iter().enumerate() {
        let state = classes.state(op_index);

        // Loop kernels execute outside this frame's SSA tracking.
        if opaque.contains(&op.pc) {
            for &class in state {
                escape(&mut escaped, class);
            }
        }

        // No loop-carried virtuals: keeps loop compaction and loop phis simple and sound.
        if matches!(op.step, Step::LoopIteration) {
            escape_live_state(
                &mut escaped,
                state,
                function.plan.live_registers(op.pc),
                op.depth,
            );
        }

        let after = classes.transfer_copy(op_index, op);

        if let Some(target) = op.target
            && target <= op.pc
        {
            escape_live_state(
                &mut escaped,
                state,
                function.plan.live_registers(op.pc),
                op.depth,
            );
            if let Some(target_idx) = index_of(target) {
                let target_op = &ops[target_idx];
                let target_live = function.plan.live_registers(target);
                escape_live_state(&mut escaped, &after, target_live, target_op.depth);
                escape_live_state(
                    &mut escaped,
                    classes.state(target_idx),
                    target_live,
                    target_op.depth,
                );
            }
        }

        // Merge-loss check: if a live virtual loses its identity at a CFG join
        // (including into a `!can_return` block, where `emit_miss` would fail
        // to recognize it), it must escape.
        let fallthrough = op.step.falls_through().then_some(op.next);
        for succ_pc in op.target.into_iter().chain(fallthrough) {
            if let Some(succ_idx) = index_of(succ_pc) {
                let succ_op = &ops[succ_idx];
                let succ_live = function.plan.live_registers(succ_pc);
                let succ_state = classes.state(succ_idx);
                for r in 0..register_count {
                    let class = after[r];
                    if succ_live & (1_u64 << r) != 0
                        && candidates.contains_key(&class)
                        && succ_state[r] != class
                    {
                        escaped.insert(class);
                    }
                }
                for slot in 0..succ_op.depth {
                    let class = after[MAX_REGISTERS + slot];
                    if candidates.contains_key(&class) && succ_state[MAX_REGISTERS + slot] != class
                    {
                        escaped.insert(class);
                    }
                }
                let acc_class = after[ACCUMULATOR_LOCATION];
                if candidates.contains_key(&acc_class)
                    && succ_state[ACCUMULATOR_LOCATION] != acc_class
                {
                    escaped.insert(acc_class);
                }
            }
        }

        // Cold blocks that can never reach `Step::Return` (e.g. `throw` paths)
        // jump straight to `miss` during lowering, materializing any live virtuals.
        if !can_return[op_index] {
            continue;
        }

        match op.step {
            Step::This(_)
            | Step::Argument(_, _)
            | Step::Accumulator(_)
            | Step::FromAccumulator(_)
            | Step::Push(_)
            | Step::Pop(_)
            | Step::PopBinding
            | Step::CheckReturn
            | Step::Jump
            | Step::LoopIteration
            | Step::Not(_)
            | Step::Primitive(
                Primitive::Move(_, _)
                | Primitive::Constant(_, _)
                | Primitive::BooleanBranch(_, _)
                | Primitive::NullishBranch(_, _),
            ) => {}
            Step::Load(_, src, ic_index) => {
                let class = classes.register(op_index, src);
                if let Some(spec) = candidates.get(&class) {
                    let ic = &function.code().ic[ic_index];
                    let key: PropertyKey = ic.name.clone().into();
                    let own = spec.keys.contains(&key);
                    let inherited = !own
                        && ic
                            .native_inherited_slots()
                            .iter()
                            .any(|entry| entry.receiver_shape() == spec.final_shape_addr);
                    if !own && !inherited {
                        escaped.insert(class);
                    }
                }
            }
            Step::Store(target, src, ic_index) => {
                // Virtuals cannot be stored into another object's property (no nested virtuals).
                escape(&mut escaped, classes.register(op_index, src));
                let target_class = classes.register(op_index, target);
                if let Some(spec) = candidates.get(&target_class) {
                    let key: PropertyKey = function.code().ic[ic_index].name.clone().into();
                    if !spec.keys.contains(&key) {
                        escaped.insert(target_class);
                    }
                }
            }
            Step::Construct(argc) => {
                if selected.boundary_calls.contains(&op.pc) {
                    escape_live_state(
                        &mut escaped,
                        state,
                        function.plan.live_registers(op.pc),
                        op.depth,
                    );
                } else {
                    let first = op.depth - argc - 2;
                    for slot in first..op.depth {
                        escape(&mut escaped, classes.operand(op_index, slot));
                    }
                }
            }
            Step::Call(argc) => {
                let first = op.depth - argc - 2;
                if selected.boundary_calls.contains(&op.pc) {
                    escape_live_state(
                        &mut escaped,
                        state,
                        function.plan.live_registers(op.pc),
                        op.depth,
                    );
                } else if let Some(site) = selected.calls.get(&op.pc) {
                    let materializes = site.boundary
                        || site.targets.iter().any(|target| {
                            matches!(target, Call::Native(_, _, true))
                                || (matches!(target, Call::SelfRecursive(_)) && self_materializes)
                        });
                    if materializes {
                        escape_live_state(
                            &mut escaped,
                            state,
                            function.plan.live_registers(op.pc),
                            op.depth,
                        );
                    } else if site.fn_call.is_none()
                        && site.targets.len() == 1
                        && let Call::Inline(callee, callee_selected) = &site.targets[0]
                    {
                        // Callee function slot itself cannot be virtual.
                        escape(&mut escaped, classes.operand(op_index, first + 1));
                        for input_idx in 0..(argc + 2) {
                            if input_idx == 1 {
                                continue;
                            }
                            let class = classes.operand(op_index, first + input_idx);
                            if let Some(spec) = candidates.get(&class)
                                && !escaped.contains(&class)
                                && callee_input_escapes(
                                    callee,
                                    callee_selected,
                                    input_idx,
                                    spec,
                                    self_materializes,
                                )
                            {
                                escaped.insert(class);
                            }
                        }
                    } else {
                        for slot in first..op.depth {
                            escape(&mut escaped, classes.operand(op_index, slot));
                        }
                    }
                } else {
                    for slot in first..op.depth {
                        escape(&mut escaped, classes.operand(op_index, slot));
                    }
                }
            }
            Step::Return => {
                let ret_class = classes.accumulator(op_index);
                if Some(ret_class) != allowed_return_class {
                    escape(&mut escaped, ret_class);
                }
            }
            _ => {
                let mut reads = op.reads;
                while reads != 0 {
                    let reg = reads.trailing_zeros() as usize;
                    reads &= reads - 1;
                    escape(&mut escaped, state[reg]);
                }
            }
        }
    }

    escaped
}

/// Checks if a monomorphic inlined `callee` returns a freshly constructed
/// `FinalShapeInit` object on every `Step::Return` without letting it escape
/// inside `callee`. Returns the `VirtualConstructMeta` describing its shape.
fn callee_return_virtual(
    callee: &Function,
    callee_selected: &Selected,
    self_materializes: bool,
) -> Option<VirtualConstructMeta> {
    let opaque = plan_opaque_pcs(callee);
    let classes = callee.plan.value_classes(callee.key.arguments + 2, &opaque);
    let can_return = callee.plan.can_return_flags();

    let mut ret_class: Option<u32> = None;
    for (op_index, op) in callee.plan.operations.iter().enumerate() {
        if matches!(op.step, Step::Return) {
            let class = classes.accumulator(op_index);
            if class == 0 {
                return None;
            }
            match ret_class {
                None => ret_class = Some(class),
                Some(prev) if prev == class => {}
                Some(_) => return None,
            }
        }
    }
    let ret_class = ret_class?;
    let Some(ClassOrigin::Result(src_idx)) = classes.origin(ret_class) else {
        return None;
    };
    let src_op = &callee.plan.operations[src_idx];
    let meta = match src_op.step {
        Step::Construct(_) => {
            let ConstructSite::Ordinary(site) = callee_selected.constructs.get(&src_op.pc)? else {
                return None;
            };
            VirtualConstructMeta::prepare(site)?
        }
        Step::Call(_) => {
            let site = callee_selected.calls.get(&src_op.pc)?;
            if site.boundary || site.fn_call.is_some() || site.targets.len() != 1 {
                return None;
            }
            let Call::Inline(sub_callee, sub_selected) = &site.targets[0] else {
                return None;
            };
            callee_return_virtual(sub_callee, sub_selected, self_materializes)?
        }
        _ => return None,
    };
    let spec = VirtualSpec {
        final_shape_addr: meta.template.final_shape_addr,
        keys: Rc::clone(&meta.template.keys),
    };
    let mut candidates = FxHashMap::default();
    candidates.insert(ret_class, spec);
    let escaped = find_escaped_classes(
        callee,
        callee_selected,
        &classes,
        &opaque,
        &can_return,
        &candidates,
        Some(ret_class),
        self_materializes,
    );
    (!escaped.contains(&ret_class)).then_some(meta)
}

/// Returns `true` if passing a virtual object with `spec` as `input_idx` into
/// inlined `callee` causes it to escape.
fn callee_input_escapes(
    callee: &Function,
    callee_selected: &Selected,
    input_idx: usize,
    spec: &VirtualSpec,
    self_materializes: bool,
) -> bool {
    if callee_selected.materializes || input_idx >= callee.key.arguments + 2 {
        return true;
    }
    let opaque = plan_opaque_pcs(callee);
    let classes = callee.plan.value_classes(callee.key.arguments + 2, &opaque);
    let can_return = callee.plan.can_return_flags();
    let input_class = ValueClasses::input(input_idx);
    let mut candidates = FxHashMap::default();
    candidates.insert(input_class, spec.clone());
    let escaped = find_escaped_classes(
        callee,
        callee_selected,
        &classes,
        &opaque,
        &can_return,
        &candidates,
        None,
        self_materializes,
    );
    escaped.contains(&input_class)
}

impl Emitter<'_, '_> {
    /// Pre-declares cached global slot variables for globals loaded more than
    /// once or inside a loop body, so every `clobber()` / store / loop backedge
    /// sees and invalidates them uniformly.
    fn predeclare_global_values(&mut self, function: &Function, selected: &Selected) {
        const MAX_CACHED_GLOBALS: usize = 16;
        fn collect(
            function: &Function,
            selected: &Selected,
            in_loop: bool,
            counts: &mut FxHashMap<GlobalValueKey, (u32, bool)>,
        ) {
            let loops: Vec<_> = function
                .plan
                .operations
                .iter()
                .filter_map(|op| {
                    op.target
                        .filter(|&target| target <= op.pc)
                        .map(|t| t..=op.pc)
                })
                .collect();
            for op in &function.plan.operations {
                let op_in_loop = in_loop || loops.iter().any(|range| range.contains(&op.pc));
                match op.step {
                    Step::Global(_, _, Some(cache))
                    | Step::CaptureGlobalLocator(Some(_), _, Some(cache)) => {
                        if let Some(access) = function.global_slot(cache) {
                            let key =
                                (holder_key(access.object, &access.field), access.field.index);
                            let entry = counts.entry(key).or_insert((0, false));
                            entry.0 = entry.0.saturating_add(1);
                            entry.1 |= op_in_loop;
                        }
                    }
                    Step::Call(_) => {
                        if let Some(site) = selected.calls.get(&op.pc) {
                            for call in &site.targets {
                                if let Call::Inline(callee, callee_selected) = call {
                                    collect(callee, callee_selected, op_in_loop, counts);
                                }
                            }
                        }
                    }
                    Step::Construct(_) => {
                        if let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                            && let Call::Inline(callee, callee_selected) = &site.target
                        {
                            collect(callee, callee_selected, op_in_loop, counts);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut counts = FxHashMap::default();
        collect(function, selected, false, &mut counts);
        let mut chosen: Vec<_> = counts
            .into_iter()
            .filter(|&(_, (count, in_loop))| in_loop || count >= 2)
            .collect();
        chosen.sort_unstable_by_key(|&(key, (count, in_loop))| {
            (std::cmp::Reverse(in_loop), std::cmp::Reverse(count), key)
        });
        chosen.truncate(MAX_CACHED_GLOBALS);
        if chosen.is_empty() {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        for (key, _) in chosen {
            let (hkey, _) = key;
            let holder = *self.holders.entry(hkey).or_insert_with(|| {
                let var = self.builder.declare_var(WORD);
                self.builder.def_var(var, zero);
                var
            });
            let _ = holder;
            let valid = self.builder.declare_var(WORD);
            let bits = self.builder.declare_var(WORD);
            let owner = self.builder.declare_var(WORD);
            self.builder.def_var(valid, zero);
            self.builder.def_var(bits, zero);
            self.builder.def_var(owner, zero);
            self.global_values.insert(
                key,
                GlobalValueCache {
                    valid,
                    bits,
                    owner,
                    shape_tag: hkey.1,
                },
            );
        }
    }

    /// Forgets every fact about objects. Called after any code that can run
    /// JavaScript or change an object's layout.
    fn clobber(&mut self) {
        if self.facts.is_empty() && self.holders.is_empty() && self.global_values.is_empty() {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        for &variable in self.facts.iter().chain(self.holders.values()) {
            self.builder.def_var(variable, zero);
        }
        for cache in self.global_values.values() {
            self.builder.def_var(cache.valid, zero);
        }
    }

    fn clobber_global_values(&mut self) {
        if self.global_values.is_empty() {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        for cache in self.global_values.values() {
            self.builder.def_var(cache.valid, zero);
        }
    }

    fn clobber_shared_global_values(&mut self) {
        let mut zero = None;
        for cache in self.global_values.values() {
            if cache.shape_tag == Shape::JIT_SHARED_TAG {
                let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                self.builder.def_var(cache.valid, z);
            }
        }
    }

    fn forget(&mut self, facts: Option<&Vec<ReceiverFacts>>) {
        let Some(facts) = facts else {
            return;
        };
        let zero = self.builder.ins().iconst(WORD, 0);
        for fact in facts {
            for variable in fact.variables() {
                self.builder.def_var(variable, zero);
            }
        }
    }

    /// The variable holding the verified storage of a fixed holder object.
    fn holder(&mut self, object: usize, field: &NativeNamedSlot) -> Variable {
        let key = holder_key(object, field);
        *self
            .holders
            .entry(key)
            .or_insert_with(|| self.builder.declare_var(WORD))
    }

    /// Verifies that `bits` is an object that allows cached own-slot reads,
    /// or reuses the facts of an earlier guard.
    fn read_receiver(
        &mut self,
        miss: Block,
        bits: Value,
        facts: Option<ReceiverFacts>,
    ) -> ReadReceiver {
        let Some(facts) = facts else {
            return ReadReceiver::emit(self.builder, miss, bits);
        };
        let known = self.builder.use_var(facts.shape);
        let ready = self.reuse_storage(known, bits);
        let fresh = ReadReceiver::emit(self.builder, miss, bits);
        self.define_read_facts(facts, fresh);
        self.builder.ins().jump(
            ready,
            &[fresh.shape.into(), fresh.length.into(), fresh.data.into()],
        );
        self.builder.switch_to_block(ready);
        let &[shape, length, data] = self.builder.block_params(ready) else {
            unreachable!()
        };
        ReadReceiver::known(shape, length, data, shape)
    }

    fn define_read_facts(&mut self, facts: ReceiverFacts, fresh: ReadReceiver) {
        if let Some(variable) = facts.write_shape {
            let ordinary = fresh.ordinary_writes(self.builder);
            let zero = self.word(0);
            let write_shape = self.builder.ins().select(ordinary, fresh.shape, zero);
            self.builder.def_var(variable, write_shape);
        }
        self.nonzero.push(fresh.shape);
        self.builder.def_var(facts.shape, fresh.shape);
    }

    /// Branches on a remembered shape. A nonzero shape loads the storage of
    /// `bits` and jumps to the returned block with the shape, the storage
    /// length and the storage data. Otherwise code continues in a new block,
    /// which must verify `bits` and jump there with the same values.
    fn reuse_storage(&mut self, known: Value, bits: Value) -> Block {
        let reuse = self.builder.create_block();
        let verify = self.builder.create_block();
        let ready = self.builder.create_block();
        for _ in 0..3 {
            self.builder.append_block_param(ready, WORD);
        }
        self.builder.ins().brif(known, reuse, &[], verify, &[]);
        self.builder.switch_to_block(reuse);
        let (length, data) = verified_storage(self.builder, bits);
        self.builder
            .ins()
            .jump(ready, &[known.into(), length.into(), data.into()]);
        self.builder.switch_to_block(verify);
        ready
    }

    /// Verifies that `bits` is an object that allows cached own-slot writes,
    /// or reuses the facts of an earlier guard.
    fn write_receiver(
        &mut self,
        miss: Block,
        bits: Value,
        facts: Option<ReceiverFacts>,
    ) -> WriteReceiver {
        let Some((facts, write_shape)) = facts.and_then(|facts| Some((facts, facts.write_shape?)))
        else {
            return WriteReceiver::emit(self.builder, miss, bits);
        };
        let known = self.builder.use_var(write_shape);
        let ready = self.reuse_storage(known, bits);
        let fresh = WriteReceiver::emit(self.builder, miss, bits);
        self.define_write_facts(facts, write_shape, fresh);
        self.builder.ins().jump(
            ready,
            &[fresh.shape.into(), fresh.length.into(), fresh.data.into()],
        );
        self.builder.switch_to_block(ready);
        let &[shape, length, data] = self.builder.block_params(ready) else {
            unreachable!()
        };
        WriteReceiver::known(shape, length, data)
    }

    fn define_write_facts(
        &mut self,
        facts: ReceiverFacts,
        write_shape: Variable,
        fresh: WriteReceiver,
    ) {
        // The ordinary internal methods also allow cached reads.
        self.nonzero.push(fresh.shape);
        self.builder.def_var(facts.shape, fresh.shape);
        self.builder.def_var(write_shape, fresh.shape);
    }

    fn word(&mut self, value: usize) -> Value {
        self.builder.ins().iconst(WORD, value as i64)
    }

    fn emit_preemption_check(&mut self, miss: Block) {
        let countdown_offset = offset_of!(Context, preemption_countdown) as i32;
        let remaining = self.builder.ins().load(
            types::I32,
            MemFlags::trusted(),
            self.context,
            countdown_offset,
        );
        let decremented = self.builder.ins().iadd_imm(remaining, -1);
        self.builder.ins().store(
            MemFlags::trusted(),
            decremented,
            self.context,
            countdown_offset,
        );
        let expired = self
            .builder
            .ins()
            .icmp_imm(IntCC::SignedLessThanOrEqual, decremented, 0);
        let slow = self.builder.create_block();
        let passed = self.builder.create_block();
        self.builder.set_cold_block(slow);
        self.builder.ins().brif(expired, slow, &[], passed, &[]);

        self.builder.switch_to_block(slow);
        let preempted = self.helper(
            self.signatures.preemption,
            runtime::check_preemption as *const () as usize,
            &[self.activation],
        );
        self.builder.ins().brif(preempted, miss, &[], passed, &[]);

        self.builder.switch_to_block(passed);
    }

    fn immediate(&mut self, value: u64) -> Pair {
        Pair {
            bits: self.word(value as usize),
            owner: self.word(0),
        }
    }

    fn stack(&mut self, size: usize) -> StackSlot {
        self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            size as u32,
            3,
        ))
    }

    fn values(&mut self, count: usize) -> Value {
        let slot = self.stack(count * size_of::<NativeValue>());
        self.builder.ins().stack_addr(WORD, slot, 0)
    }

    fn spill_values(&mut self, values: &[Pair]) -> Value {
        let address = self.values(values.len());
        for (index, value) in values.iter().copied().enumerate() {
            value.store(self.builder, address, index);
        }
        address
    }

    fn inputs(&mut self, input: Value, fast: &[Value; 3], argc: usize) -> Vec<Pair> {
        (0..argc + 2)
            .map(|index| {
                let mut pair = Pair::load(self.builder, input, index);
                match index {
                    0 => pair.bits = fast[0],
                    2 => pair.bits = fast[1],
                    3 => pair.bits = fast[2],
                    _ => {}
                }
                pair
            })
            .collect()
    }

    fn function(&mut self, function: &Gc<Function>, selected: &Selected, entry: FrameEntry<'_>) {
        let FrameEntry {
            input_ptr,
            inputs,
            depth,
            returns,
            callers,
            construct_miss,
            staged_init,
            input_facts,
            input_types,
            input_virtuals,
            return_virtual,
            is_construct,
        } = entry;
        self.dependencies.functions.push(Gc::clone(function));
        let code = function.code();
        let undefined = self.immediate(JsValue::undefined().jit_bits());
        let operands = (0..function.plan.stack)
            .map(|_| Slot::new(self.builder, undefined))
            .collect();
        let accumulator = Slot::new(self.builder, undefined);
        let loop_iterations = function.plan.has_loop_count.then(|| {
            let count = self.builder.declare_var(WORD);
            self.builder.def_var(count, undefined.owner);
            count
        });
        let root_bases = (self.reclaims_roots && function.plan.has_loop_count)
            .then(|| (self.root_count::<true>(), self.root_count::<false>()));
        let poison_flag = function
            .plan
            .needs_binding_env_guard()
            .then(|| self.resolve_binding_env_poison_flag(function, inputs[1]));
        let blocks: FxHashMap<_, _> = function
            .plan
            .operations
            .iter()
            .map(|op| (op.pc, self.builder.create_block()))
            .collect();
        let misses: FxHashMap<_, _> = if construct_miss.is_none() {
            function
                .plan
                .operations
                .iter()
                .map(|op| {
                    let miss = self.builder.create_block();
                    self.builder.set_cold_block(miss);
                    (op.pc, miss)
                })
                .collect()
        } else {
            FxHashMap::default()
        };
        let loop_sites: FxHashMap<_, _> = if construct_miss.is_none() {
            function
                .plan
                .loops
                .iter()
                .filter(|site| site.all_pcs_in(&blocks))
                .map(|site| (site.header, site))
                .collect()
        } else {
            FxHashMap::default()
        };
        // A loop kernel resumes inside its loop with registers this
        // function's analysis does not see.
        let opaque = loop_sites
            .values()
            .flat_map(|site| site.operation_pcs().chain(site.exit_pcs()))
            .collect::<FxHashSet<u32>>();
        let loop_written_mask = loop_sites.values().fold(0_u64, |mask, site| {
            let extra = if site.has_calls() { u64::MAX } else { 0 };
            mask | site.written_registers() | extra
        });
        let classes = function.plan.value_classes(inputs.len(), &opaque);
        let can_return = function.plan.can_return_flags();
        let (virtuals, virtual_constructs) = if staged_init.is_some() {
            (FxHashMap::default(), FxHashMap::default())
        } else {
            self.analyze_frame_virtuals(
                function,
                selected,
                &classes,
                &opaque,
                &can_return,
                input_virtuals,
                return_virtual,
                undefined,
            )
        };
        let types = function.plan.value_types(selected, input_types, &opaque);
        let mut unboxed_kinds = types.unboxed_registers(
            &function.plan,
            code.register_count as usize,
            input_types,
            loop_written_mask,
        );
        if !virtuals.is_empty() {
            let reg_count = code.register_count as usize;
            for op_index in 0..function.plan.operations.len() {
                let state = classes.state(op_index);
                for (r, slot_kind) in unboxed_kinds.iter_mut().enumerate().take(reg_count) {
                    if virtuals.contains_key(&state[r]) {
                        *slot_kind = None;
                    }
                }
            }
        }
        let registers = unboxed_kinds
            .into_iter()
            .map(|kind| RegSlot::new(self.builder, kind, undefined))
            .collect();
        let spill = self.stack(
            (code.register_count as usize + function.plan.stack + 1) * size_of::<NativeValue>(),
        );
        let loop_regs = (!loop_sites.is_empty())
            .then(|| self.stack(code.register_count as usize * size_of::<NativeValue>()));
        let loop_iters_slot = (!loop_sites.is_empty() && loop_iterations.is_some())
            .then(|| self.stack(size_of::<u64>()));
        let methods = selected
            .calls
            .values()
            .filter_map(|site| {
                let load = site.method?;
                let variable = self.builder.declare_var(WORD);
                self.builder.def_var(variable, undefined.owner);
                Some((
                    load.pc,
                    MethodDispatch {
                        selector: variable,
                        targets: &site.targets,
                    },
                ))
            })
            .collect();
        let class_facts =
            self.receiver_classes(function, &classes, staged_init.is_some(), &virtuals);
        let facts_base = self.facts.len();
        let mut receivers = FxHashMap::default();
        let mut merge_resets: FxHashMap<u32, Vec<ReceiverFacts>> = FxHashMap::default();
        let mut result_resets: FxHashMap<u32, Vec<ReceiverFacts>> = FxHashMap::default();
        let zero = (!class_facts.is_empty()).then(|| self.word(0));
        for (&class, &facts) in &class_facts {
            self.facts.extend(facts.variables());
            let caller = match classes.origin(class) {
                Some(ClassOrigin::Input(input)) => input_facts.get(input).copied().flatten(),
                Some(ClassOrigin::Result(index)) => {
                    let pc = function.plan.operations[index].pc;
                    result_resets.entry(pc).or_default().push(facts);
                    None
                }
                Some(ClassOrigin::Merge(index)) => {
                    let pc = function.plan.operations[index].pc;
                    merge_resets.entry(pc).or_default().push(facts);
                    None
                }
                None => None,
            };
            // Every entry starts with the caller's facts about an input,
            // and with nothing for any other class.
            let zero = zero.expect("a frame with facts has a zero");
            let shared = caller.map(|caller| {
                std::iter::once((facts.shape, Some(caller.shape)))
                    .chain(facts.write_shape.map(|own| (own, caller.write_shape)))
                    .collect::<Vec<_>>()
            });
            let pairs =
                shared.unwrap_or_else(|| facts.variables().map(|own| (own, None)).collect());
            for (variable, source) in pairs {
                let value = source.map_or(zero, |source| self.builder.use_var(source));
                self.builder.def_var(variable, value);
            }
        }
        for (index, op) in function.plan.operations.iter().enumerate() {
            if let Some(class) = Self::receiver_class(&classes, index, op, staged_init.is_some())
                && let Some(&facts) = class_facts.get(&class)
            {
                receivers.insert(op.pc, facts);
            }
        }
        let frame = Frame {
            function,
            selected,
            inputs,
            input_ptr,
            registers,
            operands,
            accumulator,
            loop_iterations,
            root_bases,
            poison_flag,
            depth,
            returns,
            construct_miss,
            staged_init,
            blocks,
            misses,
            methods,
            spill,
            loop_regs,
            loop_iters_slot,
            classes,
            types,
            input_types,
            virtuals,
            virtual_constructs,
            input_virtuals,
            return_virtual,
            can_return,
            class_facts,
            receivers,
            merge_resets,
            result_resets,
            is_construct,
        };
        let backward_targets: FxHashSet<u32> = function
            .plan
            .operations
            .iter()
            .filter_map(|op| op.target.filter(|&target| target <= op.pc))
            .collect();
        self.builder.ins().jump(frame.blocks[&0], &[]);
        for (op_index, operation) in function.plan.operations.iter().enumerate() {
            self.builder.switch_to_block(frame.blocks[&operation.pc]);
            self.forget(frame.merge_resets.get(&operation.pc));
            let check_preemption =
                (callers.is_empty() && construct_miss.is_none() && operation.pc == 0)
                    || backward_targets.contains(&operation.pc);
            let loop_site = loop_sites.get(&operation.pc).copied();
            self.operation(
                &frame,
                op_index,
                operation,
                callers,
                check_preemption,
                loop_site,
            );
        }
        if construct_miss.is_none() {
            for (op_index, operation) in function.plan.operations.iter().enumerate() {
                self.emit_miss(&frame, op_index, operation, callers);
            }
        }
        self.facts.truncate(facts_base);
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_frame_virtuals(
        &mut self,
        function: &Function,
        selected: &Selected,
        classes: &ValueClasses,
        opaque: &FxHashSet<u32>,
        can_return: &[bool],
        input_virtuals: &[Option<VirtualObject>],
        return_virtual: Option<&VirtualObject>,
        undefined: Pair,
    ) -> (FxHashMap<u32, VirtualObject>, FxHashMap<u32, usize>) {
        let mut candidates: FxHashMap<u32, VirtualSpec> = FxHashMap::default();
        let mut local_metas: FxHashMap<u32, (u32, bool, VirtualConstructMeta)> =
            FxHashMap::default();

        for (index, opt) in input_virtuals.iter().enumerate() {
            if let Some(vobj) = opt {
                candidates.insert(ValueClasses::input(index), vobj.spec());
            }
        }

        let allowed_return_class = return_virtual.and_then(|_| {
            function
                .plan
                .operations
                .iter()
                .enumerate()
                .find_map(|(idx, op)| {
                    matches!(op.step, Step::Return).then(|| classes.accumulator(idx))
                })
        });

        for (op_index, op) in function.plan.operations.iter().enumerate() {
            if !can_return[op_index] {
                continue;
            }
            match op.step {
                Step::Construct(_) => {
                    if let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                        && let Some(meta) = VirtualConstructMeta::prepare(site)
                    {
                        let class = classes.result(op_index, 0);
                        let spec = VirtualSpec {
                            final_shape_addr: meta.template.final_shape_addr,
                            keys: Rc::clone(&meta.template.keys),
                        };
                        candidates.insert(class, spec);
                        local_metas.insert(class, (op.pc, true, meta));
                    }
                }
                Step::Call(_) => {
                    if let Some(site) = selected.calls.get(&op.pc)
                        && !site.boundary
                        && site.fn_call.is_none()
                        && site.targets.len() == 1
                        && let Call::Inline(callee, callee_selected) = &site.targets[0]
                        && let Some(meta) =
                            callee_return_virtual(callee, callee_selected, self.self_materializes)
                    {
                        let class = classes.result(op_index, 0);
                        let spec = VirtualSpec {
                            final_shape_addr: meta.template.final_shape_addr,
                            keys: Rc::clone(&meta.template.keys),
                        };
                        candidates.insert(class, spec);
                        local_metas.insert(class, (op.pc, false, meta));
                    }
                }
                _ => {}
            }
        }

        if candidates.is_empty() {
            return (FxHashMap::default(), FxHashMap::default());
        }

        let escaped = find_escaped_classes(
            function,
            selected,
            classes,
            opaque,
            can_return,
            &candidates,
            allowed_return_class,
            self.self_materializes,
        );

        let mut virtuals = FxHashMap::default();
        let mut virtual_constructs = FxHashMap::default();

        for (index, opt) in input_virtuals.iter().enumerate() {
            if let Some(vobj) = opt {
                let class = ValueClasses::input(index);
                debug_assert!(
                    !escaped.contains(&class),
                    "inlined callee input virtual must not escape"
                );
                virtuals.insert(class, vobj.clone());
            }
        }

        if let (Some(ret_vobj), Some(ret_class)) = (return_virtual, allowed_return_class) {
            debug_assert!(
                !escaped.contains(&ret_class),
                "inlined callee return virtual must not escape"
            );
            virtuals.insert(ret_class, ret_vobj.clone());
            if let Some((op_pc, true, meta)) = local_metas.remove(&ret_class) {
                let meta_idx = self.dependencies.virtual_construct_metas.len();
                self.dependencies
                    .virtual_construct_metas
                    .push(Box::new(meta));
                virtual_constructs.insert(op_pc, meta_idx);
            } else {
                local_metas.remove(&ret_class);
            }
        }

        let mut surviving: Vec<_> = local_metas
            .into_iter()
            .filter(|(class, _)| !escaped.contains(class))
            .collect();
        surviving.sort_unstable_by_key(|&(class, _)| class);

        for (class, (op_pc, is_construct, meta)) in surviving {
            let meta_idx = self.dependencies.virtual_construct_metas.len();
            let boxed = Box::new(meta);
            let template_ptr = std::ptr::from_ref(&boxed.template) as usize;
            let final_shape_addr = boxed.template.final_shape_addr;
            let keys = Rc::clone(&boxed.template.keys);
            self.dependencies.virtual_construct_metas.push(boxed);
            if is_construct {
                virtual_constructs.insert(op_pc, meta_idx);
            }
            let id = self.next_virtual_id;
            self.next_virtual_id += 1;
            let fields: Rc<[Slot]> = (0..keys.len())
                .map(|_| Slot::new(self.builder, undefined))
                .collect();
            virtuals.insert(
                class,
                VirtualObject {
                    id,
                    template_ptr,
                    final_shape_addr,
                    keys,
                    fields,
                },
            );
        }

        (virtuals, virtual_constructs)
    }

    /// The class of the object a named load or store uses, if facts about it
    /// can come from an earlier guard.
    fn receiver_class(
        classes: &ValueClasses,
        index: usize,
        op: &Operation,
        staged: bool,
    ) -> Option<u32> {
        let class = match op.step {
            Step::Load(_, src, _) => classes.register(index, src),
            Step::Store(target, _, _) if !staged => classes.register(index, target),
            _ => return None,
        };
        // An operation's own result is a new value when it runs again.
        (class != 0 && classes.origin(class) != Some(ClassOrigin::Result(index))).then_some(class)
    }

    /// Chooses the value classes whose facts are worth keeping: those used as
    /// a receiver more than once, or inside a loop.
    fn receiver_classes(
        &mut self,
        function: &Gc<Function>,
        classes: &ValueClasses,
        staged: bool,
        virtuals: &FxHashMap<u32, VirtualObject>,
    ) -> FxHashMap<u32, ReceiverFacts> {
        let operations = &function.plan.operations;
        let loops = operations
            .iter()
            .filter_map(|op| {
                op.target
                    .filter(|&target| target <= op.pc)
                    .map(|t| t..=op.pc)
            })
            .collect::<Vec<_>>();
        let mut uses: FxHashMap<u32, (usize, bool, bool)> = FxHashMap::default();
        for (index, op) in operations.iter().enumerate() {
            if let Some(class) = Self::receiver_class(classes, index, op, staged)
                && !virtuals.contains_key(&class)
            {
                let entry = uses.entry(class).or_default();
                entry.0 += 1;
                entry.1 |= loops.iter().any(|range| range.contains(&op.pc));
                entry.2 |= matches!(op.step, Step::Store(..));
            }
        }
        let mut chosen = uses
            .into_iter()
            .filter(|&(_, (count, in_loop, _))| count >= 2 || in_loop)
            .collect::<Vec<_>>();
        chosen.sort_unstable_by_key(|&(class, (count, ..))| (std::cmp::Reverse(count), class));
        chosen.truncate(MAX_RECEIVER_CLASSES);
        chosen
            .into_iter()
            .map(|(class, (_, _, writes))| (class, ReceiverFacts::new(self.builder, writes)))
            .collect()
    }

    fn emit_loop_site(
        &mut self,
        frame: &Frame<'_>,
        site: &runtime::loops::Site,
        callers: &[&Snapshot],
    ) {
        let interpret = self.builder.create_block();
        let fast_call = self.builder.create_block();
        let check_countdown = self.builder.create_block();
        let slow_attempt = self.builder.create_block();
        let slow_call = self.builder.create_block();
        let reloaded = self.builder.create_block();
        self.builder.append_block_param(reloaded, types::I32);
        self.builder.append_block_param(slow_call, WORD);
        self.builder.append_block_param(slow_call, WORD);

        let fast_slot = self.word(site.fast_entry_ptr() as usize);
        let fast_entry = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), fast_slot, 0);
        self.builder
            .ins()
            .brif(fast_entry, fast_call, &[], check_countdown, &[]);

        let regs_slot = frame
            .loop_regs
            .expect("loop_regs allocated whenever loop_sites is non-empty");
        let spill_mask = site.spill_registers();
        let receiver = frame.inputs[0];
        let callee = frame.inputs[1];

        // Hot path: direct Cranelift fast-entry when a compiled kernel is active.
        self.builder.switch_to_block(fast_call);
        let fast_regs_ptr = self.builder.ins().stack_addr(WORD, regs_slot, 0);
        for (index, slot) in frame.registers.iter().enumerate() {
            if spill_mask & (1_u64 << index) != 0 {
                slot.get_pair(self.builder)
                    .store(self.builder, fast_regs_ptr, index);
            }
        }
        let fast_iters_ptr = if let Some(loop_iterations) = frame.loop_iterations {
            let iters_slot = frame
                .loop_iters_slot
                .expect("loop_iters_slot allocated when loop_iterations exists");
            let ptr = self.builder.ins().stack_addr(WORD, iters_slot, 0);
            let current = self.builder.use_var(loop_iterations);
            self.builder
                .ins()
                .store(MemFlags::trusted(), current, ptr, 0);
            ptr
        } else {
            self.word(0)
        };
        let fast_call_inst = self.builder.ins().call_indirect(
            self.signatures.fast_loop,
            fast_entry,
            &[
                self.activation,
                fast_regs_ptr,
                receiver.bits,
                receiver.owner,
                callee.owner,
                fast_iters_ptr,
            ],
        );
        let fast_resume = self.builder.inst_results(fast_call_inst)[0];
        let fast_miss = self.builder.create_block();
        self.builder.set_cold_block(fast_miss);
        self.builder
            .ins()
            .brif(fast_resume, reloaded, &[fast_resume.into()], fast_miss, &[]);

        // Fast-entry guard miss: clear countdown and fall through to
        // `enter_optimized_loop` reusing the already-spilled `loop_regs`.
        self.builder.switch_to_block(fast_miss);
        let counter_miss = self.word(site.countdown_ptr() as usize);
        let zero_i32 = self.builder.ins().iconst(types::I32, 0);
        self.builder
            .ins()
            .store(MemFlags::trusted(), zero_i32, counter_miss, 0);
        self.builder
            .ins()
            .jump(slow_call, &[fast_regs_ptr.into(), fast_iters_ptr.into()]);

        // Initial/delayed path: countdown before attempting compilation or entry.
        self.builder.switch_to_block(check_countdown);
        let counter = self.word(site.countdown_ptr() as usize);
        let remaining = self
            .builder
            .ins()
            .load(types::I32, MemFlags::trusted(), counter, 0);
        let remaining = self.builder.ins().iadd_imm(remaining, -1);
        self.builder
            .ins()
            .store(MemFlags::trusted(), remaining, counter, 0);
        self.builder
            .ins()
            .brif(remaining, interpret, &[], slow_attempt, &[]);

        self.builder.switch_to_block(slow_attempt);
        let slow_regs_ptr = self.builder.ins().stack_addr(WORD, regs_slot, 0);
        for (index, slot) in frame.registers.iter().enumerate() {
            if spill_mask & (1_u64 << index) != 0 {
                slot.get_pair(self.builder)
                    .store(self.builder, slow_regs_ptr, index);
            }
        }
        let slow_iters_ptr = if let Some(loop_iterations) = frame.loop_iterations {
            let iters_slot = frame
                .loop_iters_slot
                .expect("loop_iters_slot allocated when loop_iterations exists");
            let ptr = self.builder.ins().stack_addr(WORD, iters_slot, 0);
            let current = self.builder.use_var(loop_iterations);
            self.builder
                .ins()
                .store(MemFlags::trusted(), current, ptr, 0);
            ptr
        } else {
            self.word(0)
        };
        self.builder
            .ins()
            .jump(slow_call, &[slow_regs_ptr.into(), slow_iters_ptr.into()]);

        self.builder.switch_to_block(slow_call);
        let slow_params = self.builder.block_params(slow_call);
        let regs_ptr = slow_params[0];
        let iters_ptr = slow_params[1];
        let site_ptr = self.word(std::ptr::from_ref(site) as usize);
        let function_ptr = self.word(std::ptr::from_ref(frame.function.as_ref()) as usize);
        let slow_resume = self.helper(
            self.signatures.enter_loop,
            runtime::loops::enter_optimized_loop as *const () as usize,
            &[
                self.activation,
                site_ptr,
                function_ptr,
                regs_ptr,
                receiver.bits,
                receiver.owner,
                callee.owner,
                iters_ptr,
            ],
        );
        self.builder
            .ins()
            .brif(slow_resume, reloaded, &[slow_resume.into()], interpret, &[]);

        self.builder.switch_to_block(reloaded);
        self.clobber_global_values();
        let resume = self.builder.block_params(reloaded)[0];
        let reload_regs_ptr = self.builder.ins().stack_addr(WORD, regs_slot, 0);
        if let Some(loop_iterations) = frame.loop_iterations {
            let iters_slot = frame
                .loop_iters_slot
                .expect("loop_iters_slot allocated when loop_iterations exists");
            let reload_iters_ptr = self.builder.ins().stack_addr(WORD, iters_slot, 0);
            let updated = self
                .builder
                .ins()
                .load(WORD, MemFlags::trusted(), reload_iters_ptr, 0);
            self.builder.def_var(loop_iterations, updated);
        }
        let written_mask = site.written_registers();
        let op_count = site.operation_pcs().count();
        let exit_count = site.exit_pcs().count();
        let mut dispatch = Switch::new();
        for (index, pc) in site.operation_pcs().enumerate().skip(1) {
            dispatch.set_entry((index + 1) as u128, frame.blocks[&pc]);
        }
        for (index, pc) in site.exit_pcs().enumerate() {
            dispatch.set_entry((op_count + index + 1) as u128, frame.blocks[&pc]);
        }
        let preempt_base = op_count + exit_count + 1;
        for (index, pc) in site.operation_pcs().chain(site.exit_pcs()).enumerate() {
            dispatch.set_entry((preempt_base + index) as u128, frame.misses[&pc]);
        }
        if let Some(first_exit) = site.exit_pcs().next()
            && let Some(normal_mask) = site.normal_exit_written_registers()
        {
            let fast_exit = self.builder.create_block();
            let slow_dispatch = self.builder.create_block();
            self.builder.set_cold_block(slow_dispatch);
            let normal_exit =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, resume, (op_count + 1) as i64);
            self.builder
                .ins()
                .brif(normal_exit, fast_exit, &[], slow_dispatch, &[]);

            self.builder.switch_to_block(fast_exit);
            for (index, slot) in frame.registers.iter().enumerate() {
                if normal_mask & (1_u64 << index) != 0 {
                    let value = Pair::load(self.builder, reload_regs_ptr, index);
                    slot.set_pair(self.builder, value);
                }
            }
            self.builder.ins().jump(frame.blocks[&first_exit], &[]);

            self.builder.switch_to_block(slow_dispatch);
        }
        for (index, slot) in frame.registers.iter().enumerate() {
            if written_mask & (1_u64 << index) != 0 {
                let value = Pair::load(self.builder, reload_regs_ptr, index);
                slot.set_pair(self.builder, value);
            }
        }
        if site.has_calls() {
            let deopt_block = self.builder.create_block();
            let switch_block = self.builder.create_block();
            self.builder.set_cold_block(deopt_block);
            let is_deopt = self.builder.ins().icmp_imm(
                IntCC::Equal,
                resume,
                i64::from(runtime::loops::DEOPT_RESUME_CODE.cast_signed()),
            );
            self.builder
                .ins()
                .brif(is_deopt, deopt_block, &[], switch_block, &[]);

            self.builder.switch_to_block(deopt_block);
            let mut state = Vec::with_capacity(frame.registers.len() + 1);
            state.extend(
                frame
                    .registers
                    .iter()
                    .map(|slot| Some(SnapshotValue::Concrete(slot.get_pair(self.builder)))),
            );
            state.push(Some(SnapshotValue::Concrete(
                frame.accumulator.get(self.builder),
            )));
            let snapshot = Snapshot {
                function: std::ptr::from_ref::<Function>(&**frame.function),
                inputs: frame.input_ptr.map_or_else(
                    || {
                        SnapshotInputs::Ssa(
                            frame
                                .inputs
                                .iter()
                                .copied()
                                .map(SnapshotValue::Concrete)
                                .collect(),
                        )
                    },
                    SnapshotInputs::Stack,
                ),
                pc: site.header,
                operands: 0,
                loop_iterations: frame
                    .loop_iterations
                    .map(|count| self.builder.use_var(count)),
                live_registers: u64::MAX,
                state,
                spill: frame.spill,
                is_construct: frame.is_construct,
            };
            let mut materialized = FxHashMap::default();
            let record = self.spill_frame(&snapshot, true, &mut materialized);
            let capture_helper = if snapshot.is_construct {
                runtime::capture_loop_deopt_frame_construct as *const () as usize
            } else {
                runtime::capture_loop_deopt_frame as *const () as usize
            };
            self.invoke(
                self.signatures.capture,
                capture_helper,
                &[self.activation, record],
            );
            for caller in callers.iter().rev().copied() {
                self.capture_frame(caller, &mut materialized);
            }
            self.failed();

            self.builder.switch_to_block(switch_block);
        }
        dispatch.emit(self.builder, resume, interpret);

        self.builder.switch_to_block(interpret);
    }

    fn operation(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
    ) {
        use Step as S;
        // The cold block owns the pre-bytecode register and operand map. All
        // guards precede their effects, so a successful write is never replayed.
        // Inside an inlined pure constructor, any guard miss rewinds directly
        // to the enclosing `Step::Construct` miss block.
        let miss = frame.construct_miss.unwrap_or_else(|| frame.misses[&op.pc]);
        if !frame.can_return[op_index] && !frame.virtuals.is_empty() {
            self.builder.ins().jump(miss, &[]);
            return;
        }
        if check_preemption {
            self.emit_preemption_check(miss);
        }
        if let Some(site) = loop_site {
            // The kernel runs arbitrary code before it resumes here.
            self.clobber();
            self.emit_loop_site(frame, site, callers);
        }
        let reg =
            |operand: crate::vm::opcode::RegisterOperand| frame.registers[usize::from(operand)];
        let reg_ty =
            |operand: crate::vm::opcode::RegisterOperand| frame.types.register(op_index, operand);
        let mut next = frame.blocks.get(&op.next).copied();
        match op.step {
            S::This(dst) => {
                let this = frame.inputs[0];
                let known_object = frame.input_types.first().is_some_and(|ty| ty.is_object())
                    || frame.input_virtuals.first().is_some_and(Option::is_some);
                if frame.staged_init.is_none() && !frame.function.code().strict() && !known_object {
                    let kind = self.kind(this.bits);
                    let invalid = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        kind,
                        JsValue::JIT_FIRST_POINTER_TAG as i64,
                    );
                    self.check(invalid, miss);
                }
                reg(dst).set_pair(self.builder, this);
            }
            S::Argument(dst, index) => {
                let value = frame
                    .inputs
                    .get(index + 2)
                    .copied()
                    .unwrap_or_else(|| self.immediate(JsValue::undefined().jit_bits()));
                reg(dst).set_pair(self.builder, value);
            }
            S::Accumulator(src) => {
                let value = reg(src).get_pair(self.builder);
                frame.accumulator.set(self.builder, value);
            }
            S::FromAccumulator(dst) => {
                let value = frame.accumulator.get(self.builder);
                reg(dst).set_pair(self.builder, value);
            }
            S::Push(src) => {
                let value = reg(src).get_pair(self.builder);
                frame.operands[op.depth].set(self.builder, value);
            }
            S::Pop(Some(dst)) => {
                let value = frame.operands[op.depth - 1].get(self.builder);
                reg(dst).set_pair(self.builder, value);
            }
            S::Pop(None) | S::PopBinding | S::CheckReturn => {}
            S::Load(dst, src, index) => {
                if let Some(vobj) = frame.virtual_of(frame.classes.register(op_index, src)) {
                    let key: PropertyKey = frame.function.code().ic[index].name.clone().into();
                    let value = if let Some(slot_idx) = vobj.slot_of(&key) {
                        vobj.fields[slot_idx].get(self.builder)
                    } else {
                        let method = frame.methods.get(&op.pc).copied();
                        self.load_virtual_inherited(frame.function, index, vobj, method, miss)
                    };
                    reg(dst).set_pair(self.builder, value);
                } else {
                    let receiver = reg(src).get_pair(self.builder);
                    let method = frame.methods.get(&op.pc).copied();
                    let facts = frame.receivers.get(&op.pc).copied();
                    let value = self.load(frame.function, index, receiver, method, facts, miss);
                    reg(dst).set_pair(self.builder, value);
                }
            }
            S::Length(dst, src, index) => {
                let receiver = reg(src).get_pair(self.builder);
                let value = self.load_length(
                    frame.function,
                    index,
                    receiver,
                    reg_ty(src).is_object(),
                    miss,
                );
                reg(dst).set_pair(self.builder, value);
            }
            S::Store(target, src, index) => {
                if let Some((pc_to_slot, slots)) = frame.staged_init {
                    let src = reg(src).get_pair(self.builder);
                    slots[pc_to_slot[&op.pc]].set(self.builder, src);
                } else if let Some(vobj) =
                    frame.virtual_of(frame.classes.register(op_index, target))
                {
                    let key: PropertyKey = frame.function.code().ic[index].name.clone().into();
                    let slot_idx = vobj
                        .slot_of(&key)
                        .expect("escape analysis verified virtual own-property store");
                    let src = reg(src).get_pair(self.builder);
                    vobj.fields[slot_idx].set(self.builder, src);
                } else {
                    let target = reg(target).get_pair(self.builder);
                    let src_non_owning = reg_ty(src).is_non_owning();
                    let src = reg(src).get_pair(self.builder);
                    let facts = frame.receivers.get(&op.pc).copied();
                    self.store(
                        frame.function,
                        index,
                        target,
                        src,
                        src_non_owning,
                        facts,
                        miss,
                    );
                }
            }
            S::EmptyObject(dst) => {
                let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                let owner = if let Some(keys) = frame.function.plan.literals.get(&op.pc) {
                    let meta = Box::new(ObjectLiteralMeta::new(keys.clone()));
                    let meta_ptr = self.word(std::ptr::from_ref(&*meta) as usize);
                    self.dependencies.object_literals.push(meta);
                    self.helper(
                        self.signatures.captured,
                        new_object_literal as *const () as usize,
                        &[self.activation, function, meta_ptr],
                    )
                } else {
                    self.helper(
                        self.signatures.clone,
                        new_empty_object as *const () as usize,
                        &[self.activation, function],
                    )
                };
                self.require_nonzero(owner, miss);
                let value = self.root_value(owner);
                reg(dst).set_pair(self.builder, value);
            }
            S::DefineOwnProperty(target, src, index) => {
                let target = reg(target).get_pair(self.builder);
                let src_non_owning = reg_ty(src).is_non_owning();
                let src = reg(src).get_pair(self.builder);
                if let Some(&slot) = frame.function.plan.literal_slots.get(&op.pc) {
                    // The literal's object has its final shape and no other
                    // code has seen it, so the slot exists and holds
                    // `undefined`.
                    let (_, data) = verified_storage(self.builder, target.bits);
                    let slot = self
                        .builder
                        .ins()
                        .iadd_imm(data, i64::from(slot) * size_of::<u64>() as i64);
                    if src_non_owning {
                        self.builder
                            .ins()
                            .store(MemFlags::trusted(), src.bits, slot, 0);
                    } else {
                        let done = self.builder.create_block();
                        self.emit_write_slot(slot, src, false, done);
                        self.builder.switch_to_block(done);
                    }
                } else {
                    let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                    let index = self.word(index);
                    let defined = self.helper(
                        self.signatures.write,
                        define_own_property as *const () as usize,
                        &[
                            self.activation,
                            function,
                            index,
                            target.owner,
                            src.bits,
                            src.owner,
                        ],
                    );
                    self.require_nonzero(defined, miss);
                }
            }
            S::NewArray(dst) => {
                let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                let owner = self.helper(
                    self.signatures.clone,
                    new_array as *const () as usize,
                    &[self.activation, function],
                );
                self.require_nonzero(owner, miss);
                let value = self.root_value(owner);
                reg(dst).set_pair(self.builder, value);
            }
            S::NewI32Array(dst, array_index, (tmp, last_val)) => {
                let slice = &frame.function.plan.i32_arrays[array_index];
                let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                let values_ptr = self.word(slice.as_ptr() as usize);
                let len = self.word(slice.len());
                let owner = self.helper(
                    self.signatures.read,
                    new_i32_array as *const () as usize,
                    &[self.activation, function, values_ptr, len],
                );
                self.require_nonzero(owner, miss);
                let value = self.root_value(owner);
                reg(dst).set_pair(self.builder, value);
                let last_bits = JsValue::new(last_val).jit_bits();
                reg(tmp).set_const(self.builder, last_bits);
            }
            S::PushArray(src, array) => {
                let array = reg(array).get_pair(self.builder);
                let src = reg(src).get_pair(self.builder);
                let pushed = self.helper(
                    self.signatures.instance_of,
                    push_array as *const () as usize,
                    &[array.owner, src.bits, src.owner],
                );
                self.require_nonzero(pushed, miss);
            }
            S::LoadIndexed(dst, object, index) => {
                let obj_ty = reg_ty(object);
                let idx_ty = reg_ty(index);
                let object = reg(object).get_pair(self.builder);
                let index = self.read_exact_index(reg(index), idx_ty, miss);
                let value = self.load_indexed(object, obj_ty.is_object(), index, miss);
                reg(dst).set_pair(self.builder, value);
            }
            S::StoreIndexed(object, index, src) => {
                let obj_ty = reg_ty(object);
                let idx_ty = reg_ty(index);
                let src_ty = reg_ty(src);
                let object = reg(object).get_pair(self.builder);
                let index = self.read_exact_index(reg(index), idx_ty, miss);
                self.store_indexed(object, obj_ty.is_object(), index, reg(src), src_ty, miss);
            }
            S::Global(dst, binding, cache) => {
                let value = self.load_global(
                    frame.function,
                    frame.inputs[1],
                    frame.poison_flag,
                    binding,
                    cache,
                    miss,
                );
                reg(dst).set_pair(self.builder, value);
            }
            S::StoreGlobal(src, binding, cache) => {
                let src_non_owning = reg_ty(src).is_non_owning();
                let value = reg(src).get_pair(self.builder);
                self.store_global(
                    frame.function,
                    frame.poison_flag,
                    binding,
                    cache,
                    value,
                    src_non_owning,
                    miss,
                );
            }
            S::CaptureGlobalLocator(dst, binding, cache) => {
                if let Some(dst) = dst {
                    let value = self.load_global(
                        frame.function,
                        frame.inputs[1],
                        frame.poison_flag,
                        binding,
                        cache,
                        miss,
                    );
                    reg(dst).set_pair(self.builder, value);
                } else {
                    self.guard_binding_env(
                        frame
                            .poison_flag
                            .expect("global locator requires poison flag"),
                        miss,
                    );
                }
            }
            S::StoreCapturedGlobal(src, binding) => {
                let src_non_owning = reg_ty(src).is_non_owning();
                let value = reg(src).get_pair(self.builder);
                match binding {
                    BindingRef::Global { ic_index } => {
                        self.store_global(
                            frame.function,
                            None,
                            0,
                            Some(ic_index as usize),
                            value,
                            src_non_owning,
                            miss,
                        );
                    }
                    BindingRef::Declarative { binding_index } => {
                        self.store_global(
                            frame.function,
                            None,
                            binding_index as usize,
                            None,
                            value,
                            src_non_owning,
                            miss,
                        );
                    }
                    BindingRef::Captured { binding_index } => {
                        self.store_captured(
                            frame.function,
                            frame.inputs[1],
                            binding_index as usize,
                            value,
                            miss,
                        );
                    }
                }
            }
            S::Captured(dst, binding) => {
                let value = self.load_captured(frame.function, frame.inputs[1], binding, miss);
                reg(dst).set_pair(self.builder, value);
            }
            S::StoreCaptured(src, binding) => {
                let value = reg(src).get_pair(self.builder);
                self.store_captured(frame.function, frame.inputs[1], binding, value, miss);
            }
            S::CaptureCapturedLocator(dst, binding) => {
                if let Some(dst) = dst {
                    let value = self.load_captured(frame.function, frame.inputs[1], binding, miss);
                    reg(dst).set_pair(self.builder, value);
                } else {
                    self.guard_binding_env(
                        frame
                            .poison_flag
                            .expect("captured locator requires poison flag"),
                        miss,
                    );
                }
            }
            S::Literal(dst, index) => {
                let literal = &frame.function.literals[&index];
                let bits = self.word(literal.jit_bits() as usize);
                let owner = self.word(std::ptr::from_ref(&**literal) as usize);
                reg(dst).set_pair(self.builder, Pair { bits, owner });
            }
            S::TypeOf(dst) => {
                let value = reg(dst).get_pair(self.builder);
                let names = self.word(self.type_names);
                let owner = self.helper(
                    self.signatures.type_of,
                    type_of as *const () as usize,
                    &[value.bits, value.owner, names],
                );
                let value = self.root_value(owner);
                reg(dst).set_pair(self.builder, value);
            }
            S::InstanceOf(dst, left, right) => {
                let left = reg(left).get_pair(self.builder);
                let right = reg(right).get_pair(self.builder);
                let result = self.emit_instance_of_bool(left, right, miss);
                reg(dst).set_bool(self.builder, result);
            }
            S::Remainder(dst, left, right) => {
                let value =
                    self.remainder_typed(reg(left), reg_ty(left), reg(right), reg_ty(right), miss);
                reg(dst).set_pair(self.builder, value);
            }
            S::Equal(dst, left, right, mode, invert) => {
                let result = self.equality_typed(
                    reg(left),
                    reg_ty(left),
                    reg(right),
                    reg_ty(right),
                    mode,
                    miss,
                );
                let result = if invert {
                    self.builder.ins().bxor_imm(result, 1)
                } else {
                    result
                };
                reg(dst).set_bool(self.builder, result);
            }
            S::Not(dst) => {
                if frame
                    .virtual_of(frame.classes.register(op_index, dst))
                    .is_some()
                {
                    let zero = self.builder.ins().iconst(types::I8, 0);
                    reg(dst).set_bool(self.builder, zero);
                } else {
                    let truth = self.read_bool_truth(reg(dst), reg_ty(dst));
                    let result = self.builder.ins().bxor_imm(truth, 1);
                    reg(dst).set_bool(self.builder, result);
                }
            }
            S::Negate(dst) => {
                self.negate_typed(reg(dst), reg_ty(dst), miss);
            }
            S::Int32(dst, src) => {
                let value = self.read_numeric_int32(reg(src), reg_ty(src), miss);
                reg(dst).set_i32(self.builder, value);
            }
            S::Primitive(primitive) => {
                if let Some(condition) = self.primitive(frame, op_index, primitive, miss) {
                    self.builder.ins().brif(
                        condition,
                        frame.blocks[&op.target.expect("branch target")],
                        &[],
                        next.expect("fallthrough"),
                        &[],
                    );
                    next = None;
                }
            }
            S::LoopIteration => {
                let count = frame.loop_iterations.expect("loop count variable");
                let previous = self.builder.use_var(count);
                let incremented = self.builder.ins().iadd_imm(previous, 1);
                self.builder.def_var(count, incremented);
            }
            S::Jump => {
                let target = op.target.expect("jump target");
                if target < op.pc
                    && let Some((objects, owned)) = frame.root_bases
                {
                    self.release_loop_roots(frame, target, op.depth, objects, owned);
                }
                next = Some(frame.blocks[&target]);
            }
            S::Call(argc) => {
                if self.call(frame, op_index, op, argc, callers, miss) {
                    let undefined = self.immediate(JsValue::undefined().jit_bits());
                    frame.accumulator.set(self.builder, undefined);
                } else if frame.selected.boundary_calls.contains(&op.pc) && callers.is_empty() {
                    self.runtime_call(
                        frame,
                        op_index,
                        op,
                        argc,
                        runtime::call_boundary::<false> as *const () as usize,
                        miss,
                    );
                } else {
                    next = Some(miss);
                }
            }
            S::Construct(argc) => {
                if self.construct(frame, op_index, op, argc, callers, miss) {
                    let undefined = self.immediate(JsValue::undefined().jit_bits());
                    frame.accumulator.set(self.builder, undefined);
                } else if frame.selected.boundary_calls.contains(&op.pc) && callers.is_empty() {
                    self.runtime_call(
                        frame,
                        op_index,
                        op,
                        argc,
                        runtime::call_boundary::<true> as *const () as usize,
                        miss,
                    );
                } else {
                    next = Some(miss);
                }
            }
            S::Return => {
                let value = if frame.return_virtual.is_some() {
                    self.immediate(JsValue::undefined().jit_bits())
                } else {
                    frame.accumulator.get(self.builder)
                };
                self.builder
                    .ins()
                    .jump(frame.returns, &[value.bits.into(), value.owner.into()]);
                next = None;
            }
            S::Interpret => next = Some(miss),
        }
        if let Some(next) = next {
            self.forget(frame.result_resets.get(&op.pc));
            self.builder.ins().jump(next, &[]);
        }
    }

    fn emit_miss(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        callers: &[&Snapshot],
    ) {
        use Step as S;
        let miss = frame.misses[&op.pc];
        self.builder.seal_block(miss);
        self.builder.switch_to_block(miss);
        if self.builder.is_unreachable() {
            return;
        }
        // Variables may already have been assigned on the hit path. Forward
        // guarded branches flow from the blocks before those assignments.
        let snapshot = frame.snapshot(self.builder, op_index, op.pc, op.depth);
        if self.profiling
            && let S::Call(argc) = op.step
        {
            let callee = frame.operands[op.depth - argc - 1].get(self.builder);
            self.invoke(
                self.signatures.boundary,
                runtime::profile_boundary as *const () as usize,
                &[self.activation, callee.owner],
            );
        }
        if !callers.is_empty() {
            self.event(3);
        }
        self.capture_exit(&snapshot, callers);
    }

    fn runtime_call(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        argc: usize,
        helper: usize,
        miss: Block,
    ) {
        let undefined = self.immediate(JsValue::undefined().jit_bits());
        let snapshot = frame.snapshot(self.builder, op_index, op.pc, op.depth);
        let mut materialized = FxHashMap::default();
        let record = self.spill_frame(&snapshot, false, &mut materialized);
        let first = op.depth - argc - 2;
        let callee = frame.operands[first + 1].get(self.builder);
        let argc = self.word(argc);
        let result = self.values(1);
        let status = self.helper(
            self.signatures.runtime_call,
            helper,
            &[self.activation, record, callee.owner, argc, result],
        );
        self.require_nonzero(status, miss);
        let returned = self.builder.create_block();
        let finished = self.builder.create_block();
        self.builder.set_cold_block(finished);
        let success = self.builder.ins().icmp_imm(
            IntCC::Equal,
            status,
            runtime::BoundaryStatus::Returned as i64,
        );
        self.builder
            .ins()
            .brif(success, returned, &[], finished, &[]);
        self.builder.switch_to_block(finished);
        let callee_exit = self.builder.create_block();
        let other_status = self.builder.create_block();
        let is_callee_exit = self.builder.ins().icmp_imm(
            IntCC::Equal,
            status,
            runtime::BoundaryStatus::CalleeExit as i64,
        );
        self.builder
            .ins()
            .brif(is_callee_exit, callee_exit, &[], other_status, &[]);
        self.builder.switch_to_block(callee_exit);
        let after = frame.snapshot(self.builder, op_index, op.next, first);
        self.capture_frame(&after, &mut materialized);
        self.failed();
        self.builder.switch_to_block(other_status);
        let restore = self.builder.create_block();
        let stop = self.builder.create_block();
        let changed_limits = self.builder.ins().icmp_imm(
            IntCC::Equal,
            status,
            runtime::BoundaryStatus::Resume as i64,
        );
        self.builder
            .ins()
            .brif(changed_limits, restore, &[], stop, &[]);
        self.builder.switch_to_block(restore);
        let record = self.spill_frame(&snapshot, true, &mut materialized);
        self.invoke(
            self.signatures.capture,
            runtime::restore_boundary_registers as *const () as usize,
            &[self.activation, record],
        );
        self.builder.ins().jump(stop, &[]);
        self.builder.switch_to_block(stop);
        self.failed();
        self.builder.switch_to_block(returned);
        let value = Pair::load(self.builder, result, 0);
        frame.operands[first].set(self.builder, value);
        frame.accumulator.set(self.builder, undefined);
    }

    fn capture_exit(&mut self, snapshot: &Snapshot, callers: &[&Snapshot]) {
        let mut materialized = FxHashMap::default();
        for snapshot in std::iter::once(snapshot).chain(callers.iter().rev().copied()) {
            self.capture_frame(snapshot, &mut materialized);
        }
        self.failed();
    }

    fn capture_frame(&mut self, snapshot: &Snapshot, materialized: &mut FxHashMap<u32, Pair>) {
        let record = self.spill_frame(snapshot, true, materialized);
        let helper = if snapshot.is_construct {
            runtime::capture_exit_frame_construct as *const () as usize
        } else {
            runtime::capture_exit_frame as *const () as usize
        };
        self.invoke(self.signatures.capture, helper, &[self.activation, record]);
    }

    fn materialize_snapshot_value(
        &mut self,
        value: &SnapshotValue,
        materialized: &mut FxHashMap<u32, Pair>,
    ) -> Pair {
        match value {
            SnapshotValue::Concrete(pair) => *pair,
            SnapshotValue::Virtual(v) => {
                if let Some(&pair) = materialized.get(&v.id) {
                    return pair;
                }
                let count = v.fields.len();
                let values_ptr = self.values(count);
                for (index, slot) in v.fields.iter().enumerate() {
                    let field_val = slot.get(self.builder);
                    field_val.store(self.builder, values_ptr, index);
                }
                let template_word = self.word(v.template_ptr);
                let count_word = self.word(count);
                let owner = self.helper(
                    self.signatures.read,
                    materialize_virtual_object as *const () as usize,
                    &[self.activation, template_word, values_ptr, count_word],
                );
                let pair = self.root_value(owner);
                materialized.insert(v.id, pair);
                pair
            }
        }
    }

    fn spill_frame(
        &mut self,
        snapshot: &Snapshot,
        include_registers: bool,
        materialized: &mut FxHashMap<u32, Pair>,
    ) -> Value {
        let inputs = match &snapshot.inputs {
            SnapshotInputs::Stack(address) => *address,
            SnapshotInputs::Ssa(values) => {
                let pairs: Vec<Pair> = values
                    .iter()
                    .map(|value| self.materialize_snapshot_value(value, materialized))
                    .collect();
                self.spill_values(&pairs)
            }
        };
        let state = self.builder.ins().stack_addr(WORD, snapshot.spill, 0);
        let first = if include_registers {
            0
        } else {
            snapshot.state.len() - snapshot.operands - 1
        };
        for (index, value) in snapshot.state.iter().enumerate().skip(first) {
            if let Some(value) = value {
                let pair = self.materialize_snapshot_value(value, materialized);
                pair.store(self.builder, state, index);
            }
        }
        let slot = self.stack(size_of::<SavedFrame>());
        let record = self.builder.ins().stack_addr(WORD, slot, 0);
        let function = self.word(snapshot.function as usize);
        let pc = self.word(snapshot.pc as usize);
        let operands = self.word(snapshot.operands);
        for (offset, value) in [
            (offset_of!(SavedFrame, function), function),
            (offset_of!(SavedFrame, inputs), inputs),
            (offset_of!(SavedFrame, pc), pc),
            (offset_of!(SavedFrame, state), state),
            (offset_of!(SavedFrame, operands), operands),
        ] {
            self.builder
                .ins()
                .store(MemFlags::trusted(), value, record, offset as i32);
        }
        let live = self.builder.ins().iconst(
            WORD,
            if include_registers {
                snapshot.live_registers as i64
            } else {
                0
            },
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            live,
            record,
            offset_of!(SavedFrame, live_registers) as i32,
        );
        if let Some(iterations) = snapshot.loop_iterations {
            self.builder.ins().store(
                MemFlags::trusted(),
                iterations,
                record,
                offset_of!(SavedFrame, loop_iterations) as i32,
            );
        }
        record
    }

    fn call(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        argc: usize,
        callers: &[&Snapshot],
        miss: Block,
    ) -> bool {
        if let Some(&(callee, kind)) = frame.selected.intrinsics.get(&op.pc) {
            self.intrinsic_call(frame, op_index, op, argc, callee, kind, miss);
            return true;
        }
        let Some(site) = frame.selected.calls.get(&op.pc) else {
            return false;
        };
        let targets = &site.targets;
        let caller_code = frame.function.code().debug_id;
        for target in targets {
            self.dependencies
                .call_sites
                .push((caller_code, op.pc, target.function().key));
        }
        let first = op.depth - argc - 2;
        let callee = frame.operands[first + 1].get(self.builder);
        let fallback =
            (site.boundary && frame.selected.materializes && callers.is_empty()).then(|| {
                let block = self.builder.create_block();
                self.builder.set_cold_block(block);
                block
            });
        let dispatch_miss = fallback.unwrap_or(miss);
        let can_virtual_call = !site.boundary
            && site.fn_call.is_none()
            && targets.len() == 1
            && matches!(targets[0], Call::Inline(..));
        let input_virtuals: Vec<Option<VirtualObject>> = if can_virtual_call {
            (first..op.depth)
                .map(|slot| {
                    frame
                        .virtual_of(frame.classes.operand(op_index, slot))
                        .cloned()
                })
                .collect()
        } else {
            Vec::new()
        };
        let return_virtual = can_virtual_call
            .then(|| frame.virtual_of(frame.classes.result(op_index, 0)).cloned())
            .flatten();
        let (function, inputs, input_facts, input_types) = if let Some(fn_call_bits) = site.fn_call
        {
            let wrong_fn_call =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, callee.bits, fn_call_bits as i64);
            self.check(wrong_fn_call, dispatch_miss);
            let actual_callee = frame.operands[first].get(self.builder);
            let cap = argc.saturating_sub(1) + 2;
            let mut inputs = Vec::with_capacity(cap);
            let mut input_facts = Vec::with_capacity(cap);
            let mut input_types = Vec::with_capacity(cap);
            if argc >= 1 {
                inputs.push(frame.operands[first + 2].get(self.builder));
                let class = frame.classes.operand(op_index, first + 2);
                input_facts.push(frame.class_facts.get(&class).copied());
                input_types.push(frame.types.operand(op_index, first + 2));
            } else {
                let undef = JsValue::undefined().jit_bits();
                inputs.push(self.immediate(undef));
                input_facts.push(None);
                input_types.push(KnownType::Const(undef));
            }
            inputs.push(actual_callee);
            input_facts.push(None);
            input_types.push(KnownType::Object);
            if argc >= 2 {
                for slot in (first + 3)..op.depth {
                    inputs.push(frame.operands[slot].get(self.builder));
                    let class = frame.classes.operand(op_index, slot);
                    input_facts.push(frame.class_facts.get(&class).copied());
                    input_types.push(frame.types.operand(op_index, slot));
                }
            }
            (actual_callee, inputs, input_facts, input_types)
        } else {
            // The callee guard is after method resolution, including a guarded
            // inherited lookup, and before any native call effects.
            let inputs = (first..op.depth)
                .map(|index| frame.operands[index].get(self.builder))
                .collect::<Vec<_>>();
            let input_facts = (first..op.depth)
                .map(|slot| {
                    let class = frame.classes.operand(op_index, slot);
                    frame.class_facts.get(&class).copied()
                })
                .collect::<Vec<_>>();
            let input_types = (first..op.depth)
                .map(|slot| {
                    if frame
                        .virtual_of(frame.classes.operand(op_index, slot))
                        .is_some()
                    {
                        KnownType::Object
                    } else {
                        frame.types.operand(op_index, slot)
                    }
                })
                .collect::<Vec<_>>();
            (callee, inputs, input_facts, input_types)
        };
        let saved = frame.snapshot(self.builder, op_index, op.next, first);
        let returned = self.builder.create_block();
        self.builder.append_block_param(returned, WORD);
        self.builder.append_block_param(returned, WORD);
        let entry = FrameEntry {
            input_ptr: None,
            inputs: &inputs,
            depth: frame.depth,
            returns: returned,
            callers,
            construct_miss: None,
            staged_init: None,
            input_facts: &input_facts,
            input_types: &input_types,
            input_virtuals: &input_virtuals,
            return_virtual: return_virtual.as_ref(),
            is_construct: false,
        };
        let arms = targets
            .iter()
            .map(|_| self.builder.create_block())
            .collect::<Vec<_>>();
        if let Some(method) = site.method {
            let selector = self.builder.use_var(frame.methods[&method.pc].selector);
            let by_identity = self.builder.create_block();
            let mut dispatch = Switch::new();
            for (index, &arm) in arms.iter().enumerate() {
                dispatch.set_entry((index + 1) as u128, arm);
            }
            dispatch.emit(self.builder, selector, by_identity);
            self.builder.switch_to_block(by_identity);
        }
        let primary_count = targets
            .iter()
            .filter(|target| target.function().primary_callee_bits.is_some())
            .count();
        let all_have_primary = primary_count == targets.len();
        let mut seen_primary = 0usize;
        for (&arm, target) in arms.iter().zip(targets) {
            if let Some(primary_bits) = target.function().primary_callee_bits {
                seen_primary += 1;
                let other = self.builder.create_block();
                if all_have_primary && seen_primary == primary_count {
                    self.builder.set_cold_block(other);
                }
                let matches =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::Equal, function.bits, primary_bits as i64);
                self.builder.ins().brif(matches, arm, &[], other, &[]);
                self.builder.switch_to_block(other);
            }
        }
        let kind = self.kind(function.bits);
        let not_object = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            kind,
            JsValue::JIT_FIRST_POINTER_TAG as i64,
        );
        self.check(not_object, dispatch_miss);
        let object = self
            .builder
            .ins()
            .band_imm(function.bits, JsValue::JIT_POINTER_MASK as i64);
        let borrow = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            object,
            JsObject::JIT_BORROW_OFFSET as i32,
        );
        let borrowed = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            borrow,
            GcRefCell::<ErasedObject>::UNBORROWED as i64,
        );
        self.check(borrowed, dispatch_miss);
        let vtable = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            object,
            JsObject::JIT_VTABLE_OFFSET as i32,
        );
        let first_vtable = targets[0].function().vtable;
        if targets
            .iter()
            .all(|target| target.function().vtable == first_vtable)
        {
            let wrong_vtable =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, vtable, first_vtable as i64);
            self.check(wrong_vtable, dispatch_miss);
        } else {
            let [fn_vtable, ctor_vtable] = OrdinaryFunction::jit_vtables();
            let is_fn =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, vtable, fn_vtable as usize as i64);
            let is_ctor =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, vtable, ctor_vtable as usize as i64);
            let is_ordinary = self.builder.ins().bor(is_fn, is_ctor);
            self.require_nonzero(is_ordinary, dispatch_miss);
        }
        let realm = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            object,
            JsObject::JIT_ORDINARY_REALM_OFFSET as i32,
        );
        let expected_realm = targets[0].function().realm_raw;
        debug_assert!(
            targets
                .iter()
                .all(|target| target.function().realm_raw == expected_realm)
        );
        let wrong_realm =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, realm, expected_realm as i64);
        self.check(wrong_realm, dispatch_miss);
        let code = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            object,
            JsObject::JIT_ORDINARY_CODE_OFFSET as i32,
        );
        for (&arm, target) in arms.iter().zip(targets) {
            let other = self.builder.create_block();
            let matches =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, code, target.function().code_raw as i64);
            self.builder.ins().brif(matches, arm, &[], other, &[]);
            self.builder.switch_to_block(other);
        }
        for (&arm, target) in arms.iter().zip(targets) {
            let lazy = target.function().lazy_code_raw;
            if lazy != 0 {
                let other = self.builder.create_block();
                let matches = self.builder.ins().icmp_imm(IntCC::Equal, code, lazy as i64);
                self.builder.ins().brif(matches, arm, &[], other, &[]);
                self.builder.switch_to_block(other);
            }
        }
        self.builder.ins().jump(dispatch_miss, &[]);
        for (arm, target) in arms.into_iter().zip(targets) {
            self.builder.switch_to_block(arm);
            if targets.len() > 1 {
                self.event(4);
            }
            self.one_call(target, entry, &saved, miss);
        }
        if let Some(fallback) = fallback {
            self.builder.switch_to_block(fallback);
            self.runtime_call(
                frame,
                op_index,
                op,
                argc,
                runtime::call_boundary::<false> as *const () as usize,
                miss,
            );
            let result = frame.operands[first].get(self.builder);
            self.builder
                .ins()
                .jump(returned, &[result.bits.into(), result.owner.into()]);
        }
        self.builder.switch_to_block(returned);
        let result = Pair::block_params(self.builder, returned);
        frame.operands[first].set(self.builder, result);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn construct(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        argc: usize,
        callers: &[&Snapshot],
        miss: Block,
    ) -> bool {
        let Some(site) = frame.selected.constructs.get(&op.pc) else {
            return false;
        };
        let caller_code = frame.function.code().debug_id;
        self.dependencies.construct_sites.push((caller_code, op.pc));
        let first = op.depth - argc - 2;
        let callee = frame.operands[first + 1].get(self.builder);
        let (kind, target, returns_result, pure) = match site {
            ConstructSite::Array { callee_bits } => {
                let wrong_callee =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, callee.bits, *callee_bits as i64);
                self.check(wrong_callee, miss);
                let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                let owner = if argc == 0 {
                    self.helper(
                        self.signatures.clone,
                        new_array as *const () as usize,
                        &[self.activation, function],
                    )
                } else {
                    debug_assert_eq!(argc, 1);
                    let first_arg = frame.operands[first + 2].get(self.builder);
                    self.helper(
                        self.signatures.read,
                        new_array_one as *const () as usize,
                        &[self.activation, function, first_arg.bits, first_arg.owner],
                    )
                };
                self.require_nonzero(owner, miss);
                self.event(12);
                let value = self.root_value(owner);
                frame.operands[first].set(self.builder, value);
                return true;
            }
            ConstructSite::Ordinary(site) => {
                let OrdinaryConstructSite {
                    kind,
                    target,
                    returns_result,
                    pure,
                } = &**site;
                (kind, target, *returns_result, *pure)
            }
        };
        let ctor_fn = target.function();

        // Allocation-elided scalar replacement for non-escaping `FinalShapeInit`
        // objects: validate constructor/prototype guards inline without any
        // helper call, then evaluate field initializers directly into the
        // virtual object's SSA slots.
        if let Some(&meta_idx) = frame.virtual_constructs.get(&op.pc)
            && let Some(vobj) = frame.virtual_of(frame.classes.result(op_index, 0))
            && let Call::Inline(ctor_fn, ctor_selected) = target
            && let Some(init) = ctor_fn.plan.final_shape_init.as_ref()
        {
            match &self.dependencies.virtual_construct_metas[meta_idx].guard {
                VirtualConstructGuard::Direct { ctor_bits, .. } => {
                    let expected = *ctor_bits;
                    let wrong_callee =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::NotEqual, callee.bits, expected as i64);
                    self.check(wrong_callee, miss);
                }
                #[cfg(not(feature = "trace"))]
                VirtualConstructGuard::ApplyForward { .. } => {
                    let ConstructKind::ApplyForward { wrapper, .. } = kind else {
                        unreachable!("mismatched virtual construct guard");
                    };
                    let wrapper_bits = JsValue::from(wrapper.clone()).jit_bits();
                    let wrong_wrapper = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        callee.bits,
                        wrapper_bits as i64,
                    );
                    self.check(wrong_wrapper, miss);
                }
            }
            self.emit_virtual_construct_guard(meta_idx, miss);
            let depth = self.builder.ins().iadd_imm(frame.depth, 1);
            let max_depth = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                self.activation,
                offset_of!(Activation, max_depth) as i32,
            );
            let overflow = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, depth, max_depth);
            self.check(overflow, miss);

            let undefined = self.immediate(JsValue::undefined().jit_bits());
            for slot in vobj.fields.iter() {
                slot.set(self.builder, undefined);
            }
            let mut inputs = Vec::with_capacity(argc + 2);
            inputs.push(undefined);
            inputs.push(callee);
            for index in 0..argc {
                inputs.push(frame.operands[first + 2 + index].get(self.builder));
            }
            let mut input_types = Vec::with_capacity(argc + 2);
            input_types.push(KnownType::Object);
            input_types.push(KnownType::Object);
            for index in 0..argc {
                input_types.push(frame.types.operand(op_index, first + 2 + index));
            }
            let ctor_returned = self.builder.create_block();
            self.builder.append_block_param(ctor_returned, WORD);
            self.builder.append_block_param(ctor_returned, WORD);
            self.dependencies.inlined_callers.push(ctor_fn.key);
            self.event(0);
            self.function(
                ctor_fn,
                ctor_selected,
                FrameEntry {
                    input_ptr: None,
                    inputs: &inputs,
                    depth,
                    returns: ctor_returned,
                    callers: &[],
                    construct_miss: Some(miss),
                    staged_init: Some((&init.pc_to_slot, &vobj.fields)),
                    input_facts: &[],
                    input_types: &input_types,
                    input_virtuals: &[],
                    return_virtual: None,
                    is_construct: false,
                },
            );
            self.builder.switch_to_block(ctor_returned);
            frame.operands[first].set(self.builder, undefined);
            return true;
        }

        // Guard callee identity/metadata before any allocation or side effect.
        match kind {
            ConstructKind::Direct => {
                let matched = self.builder.create_block();
                if let Some(primary_bits) = ctor_fn.primary_callee_bits {
                    let other = self.builder.create_block();
                    self.builder.set_cold_block(other);
                    let is_primary =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::Equal, callee.bits, primary_bits as i64);
                    self.builder
                        .ins()
                        .brif(is_primary, matched, &[], other, &[]);
                    self.builder.switch_to_block(other);
                }
                let kind = self.kind(callee.bits);
                let not_object = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    kind,
                    JsValue::JIT_FIRST_POINTER_TAG as i64,
                );
                self.check(not_object, miss);
                let object = self
                    .builder
                    .ins()
                    .band_imm(callee.bits, JsValue::JIT_POINTER_MASK as i64);
                let borrow = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    object,
                    JsObject::JIT_BORROW_OFFSET as i32,
                );
                let borrowed = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    borrow,
                    GcRefCell::<ErasedObject>::UNBORROWED as i64,
                );
                self.check(borrowed, miss);
                let vtable = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    object,
                    JsObject::JIT_VTABLE_OFFSET as i32,
                );
                let wrong_vtable =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, vtable, ctor_fn.vtable as i64);
                self.check(wrong_vtable, miss);
                let realm = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    object,
                    JsObject::JIT_ORDINARY_REALM_OFFSET as i32,
                );
                let wrong_realm =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, realm, ctor_fn.realm_raw as i64);
                self.check(wrong_realm, miss);
                let code = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    object,
                    JsObject::JIT_ORDINARY_CODE_OFFSET as i32,
                );
                let matches_code =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::Equal, code, ctor_fn.code_raw as i64);
                if ctor_fn.lazy_code_raw != 0 {
                    let check_lazy = self.builder.create_block();
                    self.builder
                        .ins()
                        .brif(matches_code, matched, &[], check_lazy, &[]);
                    self.builder.switch_to_block(check_lazy);
                    let matches_lazy = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        code,
                        ctor_fn.lazy_code_raw as i64,
                    );
                    self.builder
                        .ins()
                        .brif(matches_lazy, matched, &[], miss, &[]);
                } else {
                    self.builder
                        .ins()
                        .brif(matches_code, matched, &[], miss, &[]);
                }
                self.builder.switch_to_block(matched);
            }
            #[cfg(not(feature = "trace"))]
            ConstructKind::ApplyForward { wrapper, .. } => {
                let wrapper_bits = JsValue::from(wrapper.clone()).jit_bits();
                let wrong_wrapper =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, callee.bits, wrapper_bits as i64);
                self.check(wrong_wrapper, miss);
            }
        }

        let depth = self.builder.ins().iadd_imm(frame.depth, 1);
        let max_depth = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.activation,
            offset_of!(Activation, max_depth) as i32,
        );
        let overflow = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, depth, max_depth);
        self.check(overflow, miss);

        // Single-call final-shape construction for pure property initializers:
        // evaluate the staged property values inline in SSA registers first,
        // then allocate the object directly in its final shape with exact-size
        // storage in a single helper call.
        if pure
            && let Call::Inline(ctor_fn, ctor_selected) = target
            && let Some(init) = ctor_fn
                .plan
                .final_shape_init
                .as_ref()
                .filter(|init| !returns_result || init.returns_non_object)
        {
            let undefined = self.immediate(JsValue::undefined().jit_bits());
            let staged_slots: Vec<Slot> = (0..init.keys.len())
                .map(|_| Slot::new(self.builder, undefined))
                .collect();
            let mut inputs = Vec::with_capacity(argc + 2);
            inputs.push(undefined);
            inputs.push(callee);
            for index in 0..argc {
                inputs.push(frame.operands[first + 2 + index].get(self.builder));
            }
            let mut input_types = Vec::with_capacity(argc + 2);
            input_types.push(KnownType::Object);
            input_types.push(KnownType::Object);
            for index in 0..argc {
                input_types.push(frame.types.operand(op_index, first + 2 + index));
            }
            let ctor_returned = self.builder.create_block();
            self.builder.append_block_param(ctor_returned, WORD);
            self.builder.append_block_param(ctor_returned, WORD);
            self.dependencies.inlined_callers.push(ctor_fn.key);
            self.event(0);
            self.function(
                ctor_fn,
                ctor_selected,
                FrameEntry {
                    input_ptr: None,
                    inputs: &inputs,
                    depth,
                    returns: ctor_returned,
                    callers: &[],
                    construct_miss: Some(miss),
                    staged_init: Some((&init.pc_to_slot, &staged_slots)),
                    input_facts: &[],
                    input_types: &input_types,
                    input_virtuals: &[],
                    return_virtual: None,
                    is_construct: false,
                },
            );
            self.builder.switch_to_block(ctor_returned);
            let values_ptr = self.values(staged_slots.len());
            for (index, slot) in staged_slots.iter().enumerate() {
                let value = slot.get(self.builder);
                value.store(self.builder, values_ptr, index);
            }
            let this_owner = match kind {
                ConstructKind::Direct => {
                    let meta = Box::new(DirectInitConstructMeta::new(
                        init.keys.clone().into_boxed_slice(),
                    ));
                    let meta_ptr = self.word(std::ptr::from_ref(&*meta) as usize);
                    self.dependencies.direct_init_construct_caches.push(meta);
                    self.helper(
                        self.signatures.read,
                        construct_initialized_direct as *const () as usize,
                        &[self.activation, meta_ptr, callee.owner, values_ptr],
                    )
                }
                #[cfg(not(feature = "trace"))]
                ConstructKind::ApplyForward {
                    wrapper,
                    wrapper_code,
                    forward,
                } => {
                    let meta = Box::new(ApplyForwardInitConstructMeta::new(
                        wrapper.clone(),
                        wrapper_code.clone(),
                        *forward,
                        ctor_fn.key,
                        ctor_fn.primary_callee_bits,
                        init.keys.clone().into_boxed_slice(),
                    ));
                    let meta_ptr = self.word(std::ptr::from_ref(&*meta) as usize);
                    self.dependencies.apply_forward_init_metas.push(meta);
                    self.helper(
                        self.signatures.release_call_roots,
                        construct_initialized_apply_forward as *const () as usize,
                        &[self.activation, meta_ptr, values_ptr],
                    )
                }
            };
            self.require_nonzero(this_owner, miss);
            self.event(12);
            #[cfg(test)]
            {
                let marker = self.builder.ins().iconst(types::I8, 0);
                self.invoke(
                    self.signatures.event,
                    runtime::collect_at_call as *const () as usize,
                    &[self.activation, marker],
                );
            }
            let constructed = self.root_value(this_owner);
            frame.operands[first].set(self.builder, constructed);
            return true;
        }

        // For out-of-line native constructors, verify target availability and
        // machine stack headroom before allocating the receiver object.
        let native_dispatch = match target {
            Call::Native(ctor_fn, ctor_target, _) => {
                self.dependencies.functions.push(Gc::clone(ctor_fn));
                self.dependencies.targets.push(Rc::clone(ctor_target));
                self.dependencies.pure_targets.push(Rc::clone(ctor_target));
                let entry_slot = self.word(ctor_target.pure_entry_ptr() as usize);
                let callee_entry =
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), entry_slot, 0);
                self.require_nonzero(callee_entry, miss);
                let input_ptr = self.values(argc + 2);
                let limit = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    self.activation,
                    offset_of!(Activation, stack_floor) as i32,
                );
                let stack_overflow =
                    self.builder
                        .ins()
                        .icmp(IntCC::UnsignedLessThan, input_ptr, limit);
                self.check(stack_overflow, miss);
                Some((callee_entry, input_ptr))
            }
            Call::Inline(..) => None,
            Call::SelfRecursive(_) => unreachable!("constructors cannot self-recurse"),
        };

        let object_base = self.root_count::<true>();
        let owned_base = self.root_count::<false>();
        let (this_pair, target_pair) = match kind {
            ConstructKind::Direct => {
                let meta = Box::new(DirectConstructMeta::default());
                let meta_ptr = self.word(std::ptr::from_ref(&*meta) as usize);
                self.dependencies.direct_construct_caches.push(meta);
                let this_owner = self.helper(
                    self.signatures.release_call_roots,
                    construct_ordinary_receiver as *const () as usize,
                    &[self.activation, meta_ptr, callee.owner],
                );
                self.require_nonzero(this_owner, miss);
                (self.root_value(this_owner), callee)
            }
            #[cfg(not(feature = "trace"))]
            ConstructKind::ApplyForward {
                wrapper,
                wrapper_code,
                forward,
            } => {
                let meta = Box::new(ApplyForwardConstructMeta::new(
                    wrapper.clone(),
                    wrapper_code.clone(),
                    *forward,
                    ctor_fn.key,
                    ctor_fn.primary_callee_bits,
                ));
                let meta_ptr = self.word(std::ptr::from_ref(&*meta) as usize);
                self.dependencies.apply_forward_metas.push(meta);
                let target_slot = self.stack(size_of::<usize>());
                let target_slot_addr = self.builder.ins().stack_addr(WORD, target_slot, 0);
                let this_owner = self.helper(
                    self.signatures.release_call_roots,
                    construct_apply_forward_receiver as *const () as usize,
                    &[self.activation, meta_ptr, target_slot_addr],
                );
                self.require_nonzero(this_owner, miss);
                let this_pair = self.root_value(this_owner);
                let target_owner =
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), target_slot_addr, 0);
                (this_pair, self.root_value(target_owner))
            }
        };

        self.event(12);
        #[cfg(test)]
        {
            let marker = self.builder.ins().iconst(types::I8, 0);
            self.invoke(
                self.signatures.event,
                runtime::collect_at_call as *const () as usize,
                &[self.activation, marker],
            );
        }

        let mut inputs = Vec::with_capacity(argc + 2);
        inputs.push(this_pair);
        inputs.push(target_pair);
        for index in 0..argc {
            inputs.push(frame.operands[first + 2 + index].get(self.builder));
        }

        let saved = (!pure).then(|| frame.snapshot(self.builder, op_index, op.next, first));

        let ctor_returned = self.builder.create_block();
        self.builder.append_block_param(ctor_returned, WORD);
        self.builder.append_block_param(ctor_returned, WORD);
        match (target, native_dispatch) {
            (Call::Inline(ctor_fn, ctor_selected), None) => {
                let mut input_types = Vec::with_capacity(argc + 2);
                input_types.push(KnownType::Object);
                input_types.push(KnownType::Object);
                for index in 0..argc {
                    input_types.push(frame.types.operand(op_index, first + 2 + index));
                }
                self.dependencies.inlined_callers.push(ctor_fn.key);
                self.event(0);
                let mut next_callers;
                let (inline_callers, inline_construct_miss, inline_is_construct) = if pure {
                    (&[][..], Some(miss), false)
                } else {
                    debug_assert!(frame.construct_miss.is_none());
                    next_callers = callers.to_vec();
                    next_callers.push(saved.as_ref().expect("non-pure construct snapshot"));
                    (&next_callers[..], None, true)
                };
                self.function(
                    ctor_fn,
                    ctor_selected,
                    FrameEntry {
                        input_ptr: None,
                        inputs: &inputs,
                        depth,
                        returns: ctor_returned,
                        callers: inline_callers,
                        construct_miss: inline_construct_miss,
                        staged_init: None,
                        input_facts: &[],
                        input_types: &input_types,
                        input_virtuals: &[],
                        return_virtual: None,
                        is_construct: inline_is_construct,
                    },
                );
            }
            (Call::Native(..), Some((callee_entry, input_ptr))) => {
                for (index, value) in inputs.iter().copied().enumerate() {
                    value.store(self.builder, input_ptr, index);
                }
                let undefined = self.word(JsValue::undefined().jit_bits() as usize);
                let first_arg = inputs.get(2).map_or(undefined, |value| value.bits);
                let second_arg = inputs.get(3).map_or(undefined, |value| value.bits);
                let result = self.values(1);
                self.event(1);
                let call = self.builder.ins().call_indirect(
                    self.signatures.call,
                    callee_entry,
                    &[
                        self.activation,
                        input_ptr,
                        inputs[0].bits,
                        first_arg,
                        second_arg,
                        result,
                        depth,
                    ],
                );
                self.clobber();
                let status = self.builder.inst_results(call)[0];
                let failed = self.builder.create_block();
                self.builder.set_cold_block(failed);
                let complete = self.builder.create_block();
                self.builder.ins().brif(status, complete, &[], failed, &[]);
                self.builder.switch_to_block(failed);
                if pure {
                    self.invoke(
                        self.signatures.rollback_construct,
                        runtime::rollback_pure_construct_exit as *const () as usize,
                        &[self.activation, object_base, owned_base],
                    );
                    self.builder.ins().jump(miss, &[]);
                } else {
                    debug_assert!(frame.construct_miss.is_none());
                    self.invoke(
                        self.signatures.mark_construct,
                        runtime::mark_top_exit_frame_construct as *const () as usize,
                        &[self.activation],
                    );
                    self.capture_exit(
                        saved.as_ref().expect("non-pure construct snapshot"),
                        callers,
                    );
                }
                self.builder.switch_to_block(complete);
                let value = Pair::load(self.builder, result, 0);
                self.builder
                    .ins()
                    .jump(ctor_returned, &[value.bits.into(), value.owner.into()]);
            }
            _ => unreachable!("mismatched construct dispatch"),
        }

        self.builder.switch_to_block(ctor_returned);
        let returned = Pair::block_params(self.builder, ctor_returned);
        let constructed = if returns_result {
            let kind = self.kind(returned.bits);
            let is_object = self.builder.ins().icmp_imm(
                IntCC::Equal,
                kind,
                JsValue::JIT_FIRST_POINTER_TAG as i64,
            );
            Pair {
                bits: self
                    .builder
                    .ins()
                    .select(is_object, returned.bits, this_pair.bits),
                owner: self
                    .builder
                    .ins()
                    .select(is_object, returned.owner, this_pair.owner),
            }
        } else {
            this_pair
        };
        let constructed = if native_dispatch.is_some() {
            self.release_call_roots(constructed, object_base, owned_base)
        } else {
            constructed
        };
        frame.operands[first].set(self.builder, constructed);
        true
    }

    /// Compute a call of a built-in function. The guard on the function word
    /// comes first, so any other callee leaves with the call still pending.
    #[allow(clippy::too_many_arguments)]
    fn intrinsic_call(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        argc: usize,
        callee: u64,
        kind: Intrinsic,
        miss: Block,
    ) {
        let first = op.depth - argc - 2;
        let function = frame.operands[first + 1].get(self.builder);
        let other = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, function.bits, callee as i64);
        self.check(other, miss);
        self.dependencies
            .intrinsic_sites
            .push((frame.function.code().debug_id, op.pc));
        let result = match kind {
            Intrinsic::MathRandom => {
                let value = self.helper(
                    self.signatures.math_random,
                    math_random as *const () as usize,
                    &[],
                );
                self.number_value(value)
            }
            Intrinsic::MathPow => {
                let base = frame.operands[first + 2].get(self.builder);
                let exponent = frame.operands[first + 3].get(self.builder);
                let base_ty = frame.types.operand(op_index, first + 2);
                let exp_ty = frame.types.operand(op_index, first + 3);
                let base = self.number_typed(base, base_ty, miss);
                let value = if exp_ty == KnownType::Const(JsValue::new(0.5).jit_bits()) {
                    // A positive half exponent uses the principal square root.
                    // JavaScript maps both signed zeros to +0 and -∞ to +∞.
                    let zero = self.builder.ins().f64const(0.0);
                    let negative_infinity = self.builder.ins().f64const(f64::NEG_INFINITY);
                    let positive_infinity = self.builder.ins().f64const(f64::INFINITY);
                    let is_negative_infinity =
                        self.builder
                            .ins()
                            .fcmp(FloatCC::Equal, base, negative_infinity);
                    let unsigned_zero = self.builder.ins().fadd(base, zero);
                    let root = self.builder.ins().sqrt(unsigned_zero);
                    self.builder
                        .ins()
                        .select(is_negative_infinity, positive_infinity, root)
                } else {
                    let exponent = self.number_typed(exponent, exp_ty, miss);
                    self.helper(
                        self.signatures.math_pow,
                        math_pow as *const () as usize,
                        &[base, exponent],
                    )
                };
                self.number_value(value)
            }
            Intrinsic::ArrayPush => {
                let receiver = frame.operands[first].get(self.builder);
                let argument = frame.operands[first + 2].get(self.builder);
                let array_shape = self.word(
                    frame
                        .function
                        .realm
                        .intrinsics()
                        .templates()
                        .array()
                        .shape()
                        .to_addr_usize(),
                );
                let bits = self.helper(
                    self.signatures.array_push,
                    array_push as *const () as usize,
                    &[receiver.owner, argument.bits, argument.owner, array_shape],
                );
                let failed = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    bits,
                    JsValue::null().jit_bits() as i64,
                );
                self.check(failed, miss);
                Pair {
                    bits,
                    owner: self.word(0),
                }
            }
            Intrinsic::ArrayPop => {
                let receiver = frame.operands[first].get(self.builder);
                let array_shape = self.word(
                    frame
                        .function
                        .realm
                        .intrinsics()
                        .templates()
                        .array()
                        .shape()
                        .to_addr_usize(),
                );
                let slot = self.stack(size_of::<NativeValue>());
                let out = self.builder.ins().stack_addr(WORD, slot, 0);
                let ok = self.helper(
                    self.signatures.array_pop,
                    array_pop as *const () as usize,
                    &[self.activation, receiver.owner, array_shape, out],
                );
                self.require_nonzero(ok, miss);
                Pair::load(self.builder, out, 0)
            }
            Intrinsic::StringCharCodeAt => {
                let receiver = frame.operands[first].get(self.builder);
                let argument = frame.operands[first + 2].get(self.builder);
                let bits = self.helper(
                    self.signatures.string_char_code_at,
                    string_char_code_at as *const () as usize,
                    &[receiver.owner, argument.bits, argument.owner],
                );
                let failed = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    bits,
                    JsValue::null().jit_bits() as i64,
                );
                self.check(failed, miss);
                Pair {
                    bits,
                    owner: self.word(0),
                }
            }
            Intrinsic::StringCharAt => {
                let receiver = frame.operands[first].get(self.builder);
                let argument = frame.operands[first + 2].get(self.builder);
                let owner = self.helper(
                    self.signatures.string_char_at,
                    string_char_at as *const () as usize,
                    &[
                        self.activation,
                        receiver.owner,
                        argument.bits,
                        argument.owner,
                    ],
                );
                self.require_nonzero(owner, miss);
                self.root_value(owner)
            }
            Intrinsic::String => {
                let arg = frame.operands[first + 2].get(self.builder);
                let owner = self.helper(
                    self.signatures.type_of,
                    to_string_primitive as *const () as usize,
                    &[self.activation, arg.bits, arg.owner],
                );
                self.require_nonzero(owner, miss);
                self.root_value(owner)
            }
            Intrinsic::Sqrt
            | Intrinsic::Floor
            | Intrinsic::Ceil
            | Intrinsic::Trunc
            | Intrinsic::Abs
            | Intrinsic::Min
            | Intrinsic::Max => {
                let mut numbers = Vec::with_capacity(argc);
                for index in 0..argc {
                    let argument = frame.operands[first + 2 + index].get(self.builder);
                    let ty = frame.types.operand(op_index, first + 2 + index);
                    numbers.push(self.number_typed(argument, ty, miss));
                }
                let value = match kind {
                    Intrinsic::Sqrt => self.builder.ins().sqrt(numbers[0]),
                    Intrinsic::Floor => self.builder.ins().floor(numbers[0]),
                    Intrinsic::Ceil => self.builder.ins().ceil(numbers[0]),
                    Intrinsic::Trunc => self.builder.ins().trunc(numbers[0]),
                    Intrinsic::Abs => self.builder.ins().fabs(numbers[0]),
                    Intrinsic::Min => self.builder.ins().fmin(numbers[0], numbers[1]),
                    Intrinsic::Max => self.builder.ins().fmax(numbers[0], numbers[1]),
                    _ => unreachable!(),
                };
                self.number_value(value)
            }
        };
        frame.operands[first].set(self.builder, result);
    }

    /// Box a double. A value that is an int32 and not `-0` becomes an int32,
    /// so that an array index or a bitwise operation does not leave.
    fn number_value(&mut self, value: Value) -> Pair {
        let integer = self.builder.ins().fcvt_to_sint_sat(types::I32, value);
        let back = self.builder.ins().fcvt_from_sint(types::F64, integer);
        let exact = self.builder.ins().fcmp(FloatCC::Equal, back, value);
        let raw = self.builder.ins().bitcast(WORD, MemFlags::new(), value);
        let negative_zero = self.builder.ins().icmp_imm(IntCC::Equal, raw, i64::MIN);
        let not_negative_zero = self.builder.ins().bxor_imm(negative_zero, 1);
        let as_integer = self.builder.ins().band(exact, not_negative_zero);
        let integer = self.integer_value(integer).bits;
        let double = self.float_bits(value);
        let bits = self.builder.ins().select(as_integer, integer, double);
        Pair {
            bits,
            owner: self.word(0),
        }
    }

    fn one_call(&mut self, target: &Call, entry: FrameEntry<'_>, saved: &Snapshot, miss: Block) {
        let FrameEntry {
            inputs,
            depth: caller_depth,
            returns,
            callers,
            ..
        } = entry;
        let depth = self.builder.ins().iadd_imm(caller_depth, 1);
        let max_depth = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.activation,
            offset_of!(Activation, max_depth) as i32,
        );
        let overflow = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, depth, max_depth);
        self.check(overflow, miss);
        #[cfg(test)]
        {
            let marker = self.builder.ins().iconst(types::I8, 0);
            self.invoke(
                self.signatures.event,
                runtime::collect_at_call as *const () as usize,
                &[self.activation, marker],
            );
        }
        match target {
            Call::Inline(function, selected) => {
                self.dependencies.inlined_callers.push(function.key);
                self.event(0);
                let mut callers = callers.to_vec();
                callers.push(saved);
                self.function(
                    function,
                    selected,
                    FrameEntry {
                        depth,
                        callers: &callers,
                        ..entry
                    },
                );
            }
            Call::Native(function, target, callee_materializes) => {
                self.dependencies.functions.push(Gc::clone(function));
                self.dependencies.targets.push(Rc::clone(target));
                let entry_slot = if *callee_materializes {
                    self.word(target.entry_ptr() as usize)
                } else {
                    self.dependencies.pure_targets.push(Rc::clone(target));
                    self.word(target.pure_entry_ptr() as usize)
                };
                let callee_entry =
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), entry_slot, 0);
                self.require_nonzero(callee_entry, miss);
                let reclaim_roots = self.self_recursive
                    || self.reclaims_roots
                    || target.recursive.get()
                    || !target.is_active()
                    || saved.loop_iterations.is_some()
                    || function.plan.has_loop_count;
                self.emit_native_call(
                    Some(callee_entry),
                    *callee_materializes,
                    reclaim_roots,
                    inputs,
                    caller_depth,
                    depth,
                    returns,
                    saved,
                    callers,
                    miss,
                );
            }
            Call::SelfRecursive(function) => {
                self.dependencies.functions.push(Gc::clone(function));
                self.emit_native_call(
                    None,
                    self.self_materializes,
                    true,
                    inputs,
                    caller_depth,
                    depth,
                    returns,
                    saved,
                    callers,
                    miss,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_native_call(
        &mut self,
        indirect_entry: Option<Value>,
        push_active_frame: bool,
        reclaim_roots: bool,
        inputs: &[Pair],
        caller_depth: Value,
        depth: Value,
        returns: Block,
        saved: &Snapshot,
        callers: &[&Snapshot],
        miss: Block,
    ) {
        let input_ptr = self.spill_values(inputs);
        let limit = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.activation,
            offset_of!(Activation, stack_floor) as i32,
        );
        let overflow = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, input_ptr, limit);
        self.check(overflow, miss);
        let prev_active = push_active_frame.then(|| {
            let prev = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                self.activation,
                offset_of!(Activation, active_frame) as i32,
            );
            let mut current = prev;
            for (index, snapshot) in callers
                .iter()
                .copied()
                .chain(std::iter::once(saved))
                .enumerate()
            {
                let frame_inputs = match &snapshot.inputs {
                    SnapshotInputs::Stack(address) => *address,
                    SnapshotInputs::Ssa(values) => {
                        let pairs: Vec<Pair> = values
                            .iter()
                            .map(|value| match value {
                                SnapshotValue::Concrete(pair) => *pair,
                                SnapshotValue::Virtual(_) => {
                                    unreachable!(
                                        "escape analysis forbids virtual inputs across materializing calls"
                                    )
                                }
                            })
                            .collect();
                        self.spill_values(&pairs)
                    }
                };
                let slot = self.stack(size_of::<ActiveFrame>());
                let record = self.builder.ins().stack_addr(WORD, slot, 0);
                let function = self.word(snapshot.function as usize);
                let pc = self.word(snapshot.pc as usize);
                let frame_depth = if index == callers.len() {
                    caller_depth
                } else {
                    self.builder
                        .ins()
                        .iadd_imm(caller_depth, -((callers.len() - index) as i64))
                };
                for (offset, value) in [
                    (offset_of!(ActiveFrame, parent), current),
                    (offset_of!(ActiveFrame, function), function),
                    (offset_of!(ActiveFrame, inputs), frame_inputs),
                    (offset_of!(ActiveFrame, pc), pc),
                    (offset_of!(ActiveFrame, depth), frame_depth),
                ] {
                    self.builder
                        .ins()
                        .store(MemFlags::trusted(), value, record, offset as i32);
                }
                if let Some(iterations) = snapshot.loop_iterations {
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        iterations,
                        record,
                        offset_of!(ActiveFrame, loop_iterations) as i32,
                    );
                }
                current = record;
            }
            self.builder.ins().store(
                MemFlags::trusted(),
                current,
                self.activation,
                offset_of!(Activation, active_frame) as i32,
            );
            prev
        });
        let root_bases =
            reclaim_roots.then(|| (self.root_count::<true>(), self.root_count::<false>()));
        let undefined = self.word(JsValue::undefined().jit_bits() as usize);
        let first = inputs.get(2).map_or(undefined, |value| value.bits);
        let second = inputs.get(3).map_or(undefined, |value| value.bits);
        let result = self.values(1);
        self.event(1);
        let args = [
            self.activation,
            input_ptr,
            inputs[0].bits,
            first,
            second,
            result,
            depth,
        ];
        let call = if let Some(address) = indirect_entry {
            self.builder
                .ins()
                .call_indirect(self.signatures.call, address, &args)
        } else {
            let func_ref = self.self_func.expect("predeclared self-recursive FuncRef");
            self.builder.ins().call(func_ref, &args)
        };
        self.clobber();
        if let Some(prev) = prev_active {
            self.builder.ins().store(
                MemFlags::trusted(),
                prev,
                self.activation,
                offset_of!(Activation, active_frame) as i32,
            );
        }
        let status = self.builder.inst_results(call)[0];
        let failed = self.builder.create_block();
        self.builder.set_cold_block(failed);
        let complete = self.builder.create_block();
        self.builder.ins().brif(status, complete, &[], failed, &[]);
        self.builder.switch_to_block(failed);
        self.capture_exit(saved, callers);
        self.builder.switch_to_block(complete);
        let value = Pair::load(self.builder, result, 0);
        let value = if let Some((object_base, owned_base)) = root_bases {
            self.release_call_roots(value, object_base, owned_base)
        } else {
            value
        };
        self.builder
            .ins()
            .jump(returns, &[value.bits.into(), value.owner.into()]);
    }

    fn release_call_roots(&mut self, value: Pair, object_base: Value, owned_base: Value) -> Pair {
        let object_count = self.root_count::<true>();
        let objects_high = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            object_count,
            (runtime::MAX_ROOTS / 4) as i64,
        );
        let objects_grew =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, object_count, object_base);
        let should_reclaim_objects = self.builder.ins().band(objects_high, objects_grew);
        let after_objects = self.builder.create_block();
        self.builder.append_block_param(after_objects, WORD);
        let reclaim_objects = self.builder.create_block();
        self.builder.set_cold_block(reclaim_objects);
        self.builder.ins().brif(
            should_reclaim_objects,
            reclaim_objects,
            &[],
            after_objects,
            &[value.owner.into()],
        );

        self.builder.switch_to_block(reclaim_objects);
        let first = self.root_slot::<true>(object_base);
        let end = self.root_slot::<true>(object_count);
        let bytes = self.builder.ins().isub(end, first);
        let offset = self.builder.ins().isub(value.owner, first);
        let keep_object = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, offset, bytes);
        let preserve_object = self.builder.create_block();
        let drop_objects = self.builder.create_block();
        self.builder.set_cold_block(preserve_object);
        self.builder.set_cold_block(drop_objects);
        self.builder
            .ins()
            .brif(keep_object, preserve_object, &[], drop_objects, &[]);

        self.builder.switch_to_block(preserve_object);
        self.builder
            .ins()
            .store(MemFlags::trusted(), value.bits, first, 0);
        let kept_count = self.builder.ins().iadd_imm(object_base, 1);
        self.set_object_count(kept_count);
        self.builder.ins().jump(after_objects, &[first.into()]);

        self.builder.switch_to_block(drop_objects);
        self.set_object_count(object_base);
        self.builder
            .ins()
            .jump(after_objects, &[value.owner.into()]);

        self.builder.switch_to_block(after_objects);
        let owner = self.builder.block_params(after_objects)[0];

        let owned_count = self.root_count::<false>();
        let owned_high = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            owned_count,
            (runtime::MAX_ROOTS / 4) as i64,
        );
        let owned_grew =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, owned_count, owned_base);
        let should_reclaim_owned = self.builder.ins().band(owned_high, owned_grew);
        let done = self.builder.create_block();
        self.builder.append_block_param(done, WORD);
        let reclaim_owned = self.builder.create_block();
        self.builder.set_cold_block(reclaim_owned);
        self.builder.ins().brif(
            should_reclaim_owned,
            reclaim_owned,
            &[],
            done,
            &[owner.into()],
        );

        self.builder.switch_to_block(reclaim_owned);
        let new_owner = self.helper(
            self.signatures.release_call_roots,
            runtime::release_call_roots as *const () as usize,
            &[self.activation, owned_base, owner],
        );
        self.builder.ins().jump(done, &[new_owner.into()]);

        self.builder.switch_to_block(done);
        let final_owner = self.builder.block_params(done)[0];
        Pair {
            bits: value.bits,
            owner: final_owner,
        }
    }

    fn failed(&mut self) {
        let code = self.builder.ins().iconst(types::I8, 0);
        self.builder.ins().return_(&[code]);
    }

    fn event(&mut self, event: i64) {
        if self.profiling {
            let event = self.builder.ins().iconst(types::I8, event);
            self.invoke(
                self.signatures.event,
                runtime::profile_event as *const () as usize,
                &[self.activation, event],
            );
        }
    }

    fn invoke(
        &mut self,
        signature: SigRef,
        helper: usize,
        arguments: &[Value],
    ) -> cranelift_codegen::ir::Inst {
        let address = self.word(helper);
        let call = self
            .builder
            .ins()
            .call_indirect(signature, address, arguments);
        if forgets_facts(helper) {
            self.clobber();
        }
        call
    }

    fn helper(&mut self, signature: SigRef, helper: usize, arguments: &[Value]) -> Value {
        let call = self.invoke(signature, helper, arguments);
        self.builder.inst_results(call)[0]
    }

    fn check(&mut self, failed: Value, miss: Block) {
        let passed = self.builder.create_block();
        self.builder.ins().brif(failed, miss, &[], passed, &[]);
        self.builder.switch_to_block(passed);
    }

    fn require_nonzero(&mut self, value: Value, miss: Block) {
        let failed = self.builder.ins().icmp_imm(IntCC::Equal, value, 0);
        self.check(failed, miss);
    }

    fn load(
        &mut self,
        function: &Gc<Function>,
        index: usize,
        receiver: Pair,
        method: Option<MethodDispatch<'_>>,
        facts: Option<ReceiverFacts>,
        miss: Block,
    ) -> Pair {
        if let Some(method) = method {
            let no_target = self.word(0);
            self.builder.def_var(method.selector, no_target);
        }
        let fallback = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        self.builder.append_block_param(joined, WORD);
        let ic = &function.code().ic[index];
        let cache = ic.native_own_slot();
        let inherited = ic.native_inherited_slots();
        let slots = self.builder.create_block();
        self.builder.append_block_param(slots, WORD);
        if let Some(proto_slot) = function.string_prototype_slot(index) {
            let kind = self.kind(receiver.bits);
            let is_string =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, kind, JsValue::JIT_STRING_TAG as i64);
            let string_hit = self.builder.create_block();
            let object_path = self.builder.create_block();
            self.builder
                .ins()
                .brif(is_string, string_hit, &[], object_path, &[]);
            self.builder.switch_to_block(string_hit);
            let holder = self.holder(proto_slot.object, &proto_slot.field);
            let slot = fixed_named_slot_cached(
                self.builder,
                fallback,
                proto_slot.object,
                &proto_slot.field,
                Some(StorageCache {
                    variable: holder,
                    nonzero: &mut self.nonzero,
                }),
            );
            self.dependencies.global_slots.push(proto_slot.field);
            self.event(6);
            self.builder.ins().jump(slots, &[slot.into()]);
            self.builder.switch_to_block(object_path);
        }
        let own = ic.native_own_snapshots();
        let use_inherited_cache =
            !inherited.is_empty() || ic.has_observed_inherited() || method.is_some();
        let try_inherited_cache = use_inherited_cache.then(|| {
            let block = self.builder.create_block();
            self.builder.set_cold_block(block);
            block
        });
        let inherited_miss = try_inherited_cache.unwrap_or(fallback);
        let prepared = self.read_receiver(fallback, receiver.bits, facts);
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
            let holder = self.holder(entry.prototype, &entry.field);
            let slot = inherited_slot_cached(
                self.builder,
                inherited_miss,
                entry,
                Some(StorageCache {
                    variable: holder,
                    nonzero: &mut self.nonzero,
                }),
            );
            self.event(6);
            if let Some(method) = method
                && let Some((index, _)) = method.targets.iter().enumerate().find(|(_, target)| {
                    runtime::Key::from_value(&entry.value, target.function().key.arguments)
                        == Some(target.function().key)
                })
            {
                // Shapes fix the location of the method, while this guard
                // verifies its value. A replacement can keep both shapes.
                let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let changed =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, bits, entry.value_bits() as i64);
                let replaced = self.builder.create_block();
                self.check(changed, replaced);
                let selector = self.word(index + 1);
                self.builder.def_var(method.selector, selector);
                let owner = self.word(std::ptr::from_ref(&*entry.value) as usize);
                self.event(7);
                self.builder
                    .ins()
                    .jump(joined, &[bits.into(), owner.into()]);
                self.builder.switch_to_block(replaced);
            }
            self.builder.ins().jump(slots, &[slot.into()]);
            self.builder.switch_to_block(other);
        }
        // A site that read from several layouts keeps one slot guard for each.
        for entry in &own {
            let hit = self.builder.create_block();
            let other = self.builder.create_block();
            let matches =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, prepared.shape, entry.shape() as i64);
            self.builder.ins().brif(matches, hit, &[], other, &[]);
            self.builder.switch_to_block(hit);
            let slot = prepared.indexed_slot(self.builder, fallback, entry.index);
            self.event(10);
            self.builder.ins().jump(slots, &[slot.into()]);
            self.builder.switch_to_block(other);
        }
        if let Some(try_inherited_cache) = try_inherited_cache {
            let slot = prepared.slot(self.builder, try_inherited_cache, &cache);
            self.builder.ins().jump(slots, &[slot.into()]);
            self.builder.switch_to_block(try_inherited_cache);
            let inherited_cache = ic.native_inherited_cache();
            let slot = prepared.inherited_cache_slot(self.builder, fallback, &inherited_cache);
            self.event(6);
            self.builder.ins().jump(slots, &[slot.into()]);
            self.dependencies.inherited_caches.push(inherited_cache);
        } else {
            let slot = prepared.slot(self.builder, fallback, &cache);
            self.builder.ins().jump(slots, &[slot.into()]);
        }
        self.dependencies.caches.push(cache);
        self.dependencies.own_snapshots.extend(own);
        self.dependencies.inherited_slots.extend(inherited);
        self.builder.switch_to_block(slots);
        let slot = self.builder.block_params(slots)[0];
        self.retain_slot(slot, joined, miss);
        self.builder.switch_to_block(fallback);
        let function = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
        let index = self.word(index);
        let owner = self.helper(
            self.signatures.read,
            read as *const () as usize,
            &[self.activation, function, index, receiver.owner],
        );
        self.require_nonzero(owner, miss);
        let found = self.root_value(owner);
        self.builder
            .ins()
            .jump(joined, &[found.bits.into(), found.owner.into()]);
        self.builder.switch_to_block(joined);
        Pair::block_params(self.builder, joined)
    }

    fn emit_virtual_construct_guard(&mut self, meta_idx: usize, miss: Block) {
        let clone_field = |field: &NativeNamedSlot| NativeNamedSlot {
            shape: field.shape.clone(),
            index: field.index,
            version: field.version,
        };
        match &self.dependencies.virtual_construct_metas[meta_idx].guard {
            VirtualConstructGuard::Direct {
                ctor_obj_ptr,
                ctor_proto_field,
                expected_proto_bits,
                chain_cell,
                ..
            } => {
                let ctor_obj_ptr = *ctor_obj_ptr;
                let ctor_proto_field = clone_field(ctor_proto_field);
                let expected_proto_bits = *expected_proto_bits;
                let chain_valid_ptr = chain_cell.valid_ptr() as usize;

                let holder = self.holder(ctor_obj_ptr, &ctor_proto_field);
                let slot = fixed_named_slot_cached(
                    self.builder,
                    miss,
                    ctor_obj_ptr,
                    &ctor_proto_field,
                    Some(StorageCache {
                        variable: holder,
                        nonzero: &mut self.nonzero,
                    }),
                );
                let proto_bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let wrong_proto = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    proto_bits,
                    expected_proto_bits as i64,
                );
                self.check(wrong_proto, miss);
                let valid_ptr = self.word(chain_valid_ptr);
                let valid = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), valid_ptr, 0);
                self.require_nonzero(valid, miss);
            }
            #[cfg(not(feature = "trace"))]
            VirtualConstructGuard::ApplyForward {
                wrapper_obj_ptr,
                wrapper_proto_field,
                expected_proto_bits,
                proto_obj_ptr,
                proto_target_field,
                expected_target_bits,
                target_obj_ptr,
                target_shape_addr,
                fn_proto_obj_ptr,
                fn_proto_apply_field,
                expected_apply_bits,
                chain_cell,
                fn_proto_chain,
                ..
            } => {
                let wrapper_obj_ptr = *wrapper_obj_ptr;
                let wrapper_proto_field = clone_field(wrapper_proto_field);
                let expected_proto_bits = *expected_proto_bits;
                let proto_obj_ptr = *proto_obj_ptr;
                let proto_target_field = clone_field(proto_target_field);
                let expected_target_bits = *expected_target_bits;
                let target_obj_ptr = *target_obj_ptr;
                let target_shape_addr = *target_shape_addr;
                let fn_proto_obj_ptr = *fn_proto_obj_ptr;
                let fn_proto_apply_field = clone_field(fn_proto_apply_field);
                let expected_apply_bits = *expected_apply_bits;
                let chain_valid_ptr = chain_cell.valid_ptr() as usize;
                let fn_proto_chain_valid_ptr = fn_proto_chain.valid_ptr() as usize;

                let holder = self.holder(wrapper_obj_ptr, &wrapper_proto_field);
                let slot = fixed_named_slot_cached(
                    self.builder,
                    miss,
                    wrapper_obj_ptr,
                    &wrapper_proto_field,
                    Some(StorageCache {
                        variable: holder,
                        nonzero: &mut self.nonzero,
                    }),
                );
                let proto_bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let wrong_proto = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    proto_bits,
                    expected_proto_bits as i64,
                );
                self.check(wrong_proto, miss);

                let holder = self.holder(proto_obj_ptr, &proto_target_field);
                let slot = fixed_named_slot_cached(
                    self.builder,
                    miss,
                    proto_obj_ptr,
                    &proto_target_field,
                    Some(StorageCache {
                        variable: holder,
                        nonzero: &mut self.nonzero,
                    }),
                );
                let target_bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let wrong_target = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    target_bits,
                    expected_target_bits as i64,
                );
                self.check(wrong_target, miss);

                let shape_offset =
                    (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
                let target_obj = self.word(target_obj_ptr);
                let borrow = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    target_obj,
                    JsObject::JIT_BORROW_OFFSET as i32,
                );
                let borrowed = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    borrow,
                    GcRefCell::<ErasedObject>::UNBORROWED as i64,
                );
                self.check(borrowed, miss);
                let actual_tag = self.builder.ins().load(
                    types::I8,
                    MemFlags::trusted(),
                    target_obj,
                    shape_offset,
                );
                let wrong_tag =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, actual_tag, Shape::JIT_SHARED_TAG);
                self.check(wrong_tag, miss);
                let actual_shape = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    target_obj,
                    shape_offset + Shape::JIT_SHARED_POINTER_OFFSET as i32,
                );
                let wrong_shape = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    actual_shape,
                    target_shape_addr as i64,
                );
                self.check(wrong_shape, miss);

                let holder = self.holder(fn_proto_obj_ptr, &fn_proto_apply_field);
                let slot = fixed_named_slot_cached(
                    self.builder,
                    miss,
                    fn_proto_obj_ptr,
                    &fn_proto_apply_field,
                    Some(StorageCache {
                        variable: holder,
                        nonzero: &mut self.nonzero,
                    }),
                );
                let apply_bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let wrong_apply = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    apply_bits,
                    expected_apply_bits as i64,
                );
                self.check(wrong_apply, miss);

                let valid_ptr = self.word(chain_valid_ptr);
                let valid = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), valid_ptr, 0);
                self.require_nonzero(valid, miss);
                let fn_valid_ptr = self.word(fn_proto_chain_valid_ptr);
                let fn_valid =
                    self.builder
                        .ins()
                        .load(types::I8, MemFlags::trusted(), fn_valid_ptr, 0);
                self.require_nonzero(fn_valid, miss);
            }
        }
    }

    fn load_virtual_inherited(
        &mut self,
        function: &Gc<Function>,
        index: usize,
        vobj: &VirtualObject,
        method: Option<MethodDispatch<'_>>,
        miss: Block,
    ) -> Pair {
        let ic = &function.code().ic[index];
        let entry = ic
            .native_inherited_slots()
            .into_iter()
            .find(|entry| entry.receiver_shape() == vobj.final_shape_addr)
            .expect("escape analysis verified inherited slot for virtual receiver");
        let holder = self.holder(entry.prototype, &entry.field);
        let slot = inherited_slot_cached(
            self.builder,
            miss,
            &entry,
            Some(StorageCache {
                variable: holder,
                nonzero: &mut self.nonzero,
            }),
        );
        self.event(6);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        self.builder.append_block_param(joined, WORD);
        if let Some(method) = method
            && let Some((target_index, _)) =
                method.targets.iter().enumerate().find(|(_, target)| {
                    runtime::Key::from_value(&entry.value, target.function().key.arguments)
                        == Some(target.function().key)
                })
        {
            let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
            let changed =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, bits, entry.value_bits() as i64);
            let replaced = self.builder.create_block();
            self.builder.set_cold_block(replaced);
            self.check(changed, replaced);
            let selector = self.word(target_index + 1);
            self.builder.def_var(method.selector, selector);
            let owner = self.word(std::ptr::from_ref(&*entry.value) as usize);
            self.event(7);
            self.builder
                .ins()
                .jump(joined, &[bits.into(), owner.into()]);
            self.builder.switch_to_block(replaced);
        }
        self.retain_slot(slot, joined, miss);
        self.dependencies.inherited_slots.push(entry);
        self.builder.switch_to_block(joined);
        Pair::block_params(self.builder, joined)
    }

    fn emit_write_slot(&mut self, slot: Value, src: Pair, src_non_owning: bool, done: Block) {
        let previous = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
        let changed = self.builder.ins().icmp(IntCC::NotEqual, src.bits, previous);
        let replace = self.builder.create_block();
        self.builder.ins().brif(changed, replace, &[], done, &[]);
        self.builder.switch_to_block(replace);
        let may_own = if src_non_owning {
            is_owning(self.builder, previous)
        } else {
            let combined = self.builder.ins().bor(src.bits, previous);
            is_owning(self.builder, combined)
        };
        let owned = self.builder.create_block();
        let primitive = self.builder.create_block();
        self.builder.ins().brif(may_own, owned, &[], primitive, &[]);
        self.builder.switch_to_block(primitive);
        self.builder
            .ins()
            .store(MemFlags::trusted(), src.bits, slot, 0);
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(owned);
        let prev_kind = self.kind(previous);
        let prev_fast = self.builder.ins().icmp_imm(
            IntCC::UnsignedLessThanOrEqual,
            prev_kind,
            JsValue::JIT_FIRST_POINTER_TAG as i64,
        );
        let (src_kind, both_fast) = if src_non_owning {
            (None, prev_fast)
        } else {
            let src_kind = self.kind(src.bits);
            let src_fast = self.builder.ins().icmp_imm(
                IntCC::UnsignedLessThanOrEqual,
                src_kind,
                JsValue::JIT_FIRST_POINTER_TAG as i64,
            );
            (Some(src_kind), self.builder.ins().band(src_fast, prev_fast))
        };
        let fast_object = self.builder.create_block();
        let slow_owned = self.builder.create_block();
        self.builder.set_cold_block(slow_owned);
        self.builder
            .ins()
            .brif(both_fast, fast_object, &[], slow_owned, &[]);

        self.builder.switch_to_block(fast_object);
        if let Some(src_kind) = src_kind {
            let src_is_obj = self.builder.ins().icmp_imm(
                IntCC::Equal,
                src_kind,
                JsValue::JIT_FIRST_POINTER_TAG as i64,
            );
            let inc_src = self.builder.create_block();
            let do_store = self.builder.create_block();
            self.builder
                .ins()
                .brif(src_is_obj, inc_src, &[], do_store, &[]);

            self.builder.switch_to_block(inc_src);
            let src_ptr = self
                .builder
                .ins()
                .band_imm(src.bits, JsValue::JIT_POINTER_MASK as i64);
            let rc = self.builder.ins().load(
                types::I32,
                MemFlags::trusted(),
                src_ptr,
                JsObject::JIT_REF_COUNT_OFFSET as i32,
            );
            let new_rc = self.builder.ins().iadd_imm(rc, 1);
            let overflow = self
                .builder
                .ins()
                .icmp_imm(IntCC::SignedLessThanOrEqual, new_rc, 0);
            let store_rc = self.builder.create_block();
            self.builder
                .ins()
                .brif(overflow, slow_owned, &[], store_rc, &[]);

            self.builder.switch_to_block(store_rc);
            self.builder.ins().store(
                MemFlags::trusted(),
                new_rc,
                src_ptr,
                JsObject::JIT_REF_COUNT_OFFSET as i32,
            );
            self.builder.ins().jump(do_store, &[]);

            self.builder.switch_to_block(do_store);
        }
        self.builder
            .ins()
            .store(MemFlags::trusted(), src.bits, slot, 0);
        let prev_is_obj = self.builder.ins().icmp_imm(
            IntCC::Equal,
            prev_kind,
            JsValue::JIT_FIRST_POINTER_TAG as i64,
        );
        let dec_prev = self.builder.create_block();
        self.builder
            .ins()
            .brif(prev_is_obj, dec_prev, &[], done, &[]);

        self.builder.switch_to_block(dec_prev);
        let prev_ptr = self
            .builder
            .ins()
            .band_imm(previous, JsValue::JIT_POINTER_MASK as i64);
        let prev_rc = self.builder.ins().load(
            types::I32,
            MemFlags::trusted(),
            prev_ptr,
            JsObject::JIT_REF_COUNT_OFFSET as i32,
        );
        let dec_rc = self.builder.ins().iadd_imm(prev_rc, -1);
        self.builder.ins().store(
            MemFlags::trusted(),
            dec_rc,
            prev_ptr,
            JsObject::JIT_REF_COUNT_OFFSET as i32,
        );
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(slow_owned);
        self.invoke(
            self.signatures.write_slot,
            write_slot as *const () as usize,
            &[slot, src.bits, src.owner],
        );
        self.builder.ins().jump(done, &[]);
    }

    #[allow(clippy::too_many_arguments)]
    fn store(
        &mut self,
        function: &Gc<Function>,
        index: usize,
        target: Pair,
        src: Pair,
        src_non_owning: bool,
        facts: Option<ReceiverFacts>,
        miss: Block,
    ) {
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let done = self.builder.create_block();
        let ic = &function.code().ic[index];
        let cache = ic.native_own_slot();
        let own: Vec<_> = ic
            .native_own_snapshots()
            .into_iter()
            .filter(|entry| entry.writable)
            .collect();
        let slots = self.builder.create_block();
        self.builder.append_block_param(slots, WORD);
        let prepared = self.write_receiver(fallback, target.bits, facts);
        for entry in &own {
            let hit = self.builder.create_block();
            let other = self.builder.create_block();
            let matches =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, prepared.shape, entry.shape() as i64);
            self.builder.ins().brif(matches, hit, &[], other, &[]);
            self.builder.switch_to_block(hit);
            let slot = prepared.indexed_slot(self.builder, fallback, entry.index);
            self.builder.ins().jump(slots, &[slot.into()]);
            self.builder.switch_to_block(other);
        }
        let slot = prepared.slot(self.builder, fallback, &cache);
        self.builder.ins().jump(slots, &[slot.into()]);
        self.dependencies.caches.push(cache);
        self.dependencies.own_snapshots.extend(own);
        self.builder.switch_to_block(slots);
        let slot = self.builder.block_params(slots)[0];
        self.event(9);
        self.clobber_shared_global_values();
        self.emit_write_slot(slot, src, src_non_owning, done);
        self.builder.switch_to_block(fallback);
        let function = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
        let index = self.word(index);
        let wrote = self.helper(
            self.signatures.write,
            write as *const () as usize,
            &[
                self.activation,
                function,
                index,
                target.owner,
                src.bits,
                src.owner,
            ],
        );
        self.require_nonzero(wrote, miss);
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
    }

    fn resolve_binding_env_poison_flag(&mut self, function: &Gc<Function>, callee: Pair) -> Value {
        if let Some(primary_bits) = function.primary_callee_bits {
            let global_flag = self.word(function.realm.environment().jit_poison_flag() as usize);
            let is_primary =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, callee.bits, primary_bits as i64);
            let slow = self.builder.create_block();
            let done = self.builder.create_block();
            self.builder.set_cold_block(slow);
            self.builder.append_block_param(done, WORD);
            self.builder
                .ins()
                .brif(is_primary, done, &[global_flag.into()], slow, &[]);
            self.builder.switch_to_block(slow);
            let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            let flag = self.helper(
                self.signatures.env_poison_flag,
                binding_env_poison_flag as *const () as usize,
                &[func_ptr, callee.owner],
            );
            self.builder.ins().jump(done, &[flag.into()]);
            self.builder.switch_to_block(done);
            self.builder.block_params(done)[0]
        } else {
            let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            self.helper(
                self.signatures.env_poison_flag,
                binding_env_poison_flag as *const () as usize,
                &[func_ptr, callee.owner],
            )
        }
    }

    fn guard_binding_env(&mut self, poison_flag: Value, miss: Block) {
        let poisoned = self
            .builder
            .ins()
            .load(types::I8, MemFlags::trusted(), poison_flag, 0);
        self.check(poisoned, miss);
    }

    fn load_global(
        &mut self,
        function: &Gc<Function>,
        callee: Pair,
        poison_flag: Option<Value>,
        binding: usize,
        cache: Option<usize>,
        miss: Block,
    ) -> Pair {
        if let Some(access) = cache.and_then(|index| function.global_slot(index)) {
            self.guard_binding_env(
                poison_flag.expect("cached global load requires poison flag"),
                miss,
            );
            let hkey = holder_key(access.object, &access.field);
            let cached = self.global_values.get(&(hkey, access.field.index)).copied();
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, WORD);
            self.builder.append_block_param(joined, WORD);
            if let Some(cached) = cached {
                let hit = self.builder.create_block();
                let miss_cache = self.builder.create_block();
                let valid = self.builder.use_var(cached.valid);
                self.builder.ins().brif(valid, hit, &[], miss_cache, &[]);
                self.builder.switch_to_block(hit);
                let bits = self.builder.use_var(cached.bits);
                let owner = self.builder.use_var(cached.owner);
                self.builder
                    .ins()
                    .jump(joined, &[bits.into(), owner.into()]);
                self.builder.switch_to_block(miss_cache);
            }
            let fallback = self.builder.create_block();
            self.builder.set_cold_block(fallback);
            let holder = self.holder(access.object, &access.field);
            let slot = fixed_named_slot_cached(
                self.builder,
                fallback,
                access.object,
                &access.field,
                Some(StorageCache {
                    variable: holder,
                    nonzero: &mut self.nonzero,
                }),
            );
            self.dependencies.global_slots.push(access.field);
            self.event(8);
            if let Some(cached) = cached {
                let fast_loaded = self.builder.create_block();
                self.builder.append_block_param(fast_loaded, WORD);
                self.builder.append_block_param(fast_loaded, WORD);
                self.retain_slot(slot, fast_loaded, miss);
                self.builder.switch_to_block(fast_loaded);
                let value = Pair::block_params(self.builder, fast_loaded);
                let one = self.word(1);
                self.builder.def_var(cached.valid, one);
                self.builder.def_var(cached.bits, value.bits);
                self.builder.def_var(cached.owner, value.owner);
                self.builder
                    .ins()
                    .jump(joined, &[value.bits.into(), value.owner.into()]);
            } else {
                self.retain_slot(slot, joined, miss);
            }
            self.builder.switch_to_block(fallback);
            let value = self.load_global_slow(function, callee, binding, cache, miss);
            self.builder
                .ins()
                .jump(joined, &[value.bits.into(), value.owner.into()]);
            self.builder.switch_to_block(joined);
            Pair::block_params(self.builder, joined)
        } else {
            self.load_global_slow(function, callee, binding, cache, miss)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn store_global(
        &mut self,
        function: &Gc<Function>,
        poison_flag: Option<Value>,
        binding: usize,
        cache: Option<usize>,
        src: Pair,
        src_non_owning: bool,
        miss: Block,
    ) {
        if let Some(poison_flag) = poison_flag {
            self.guard_binding_env(poison_flag, miss);
        }
        if let Some(cache) = cache {
            if let Some(access) = function.global_writable_slot(cache) {
                let fallback = self.builder.create_block();
                self.builder.set_cold_block(fallback);
                let done = self.builder.create_block();
                let holder = self.holder(access.object, &access.field);
                let slot = fixed_named_slot_cached(
                    self.builder,
                    fallback,
                    access.object,
                    &access.field,
                    Some(StorageCache {
                        variable: holder,
                        nonzero: &mut self.nonzero,
                    }),
                );
                let field_index = access.field.index;
                self.dependencies.global_slots.push(access.field);
                let mut zero = None;
                for (&(hkey, slot_index), cached) in &self.global_values {
                    if hkey.0 == access.object && slot_index == field_index {
                        let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                        self.builder.def_var(cached.valid, z);
                    }
                }
                self.emit_write_slot(slot, src, src_non_owning, done);
                self.builder.switch_to_block(fallback);
                let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
                let index = self.word(cache);
                let wrote = self.helper(
                    self.signatures.write_global,
                    write_global as *const () as usize,
                    &[func_ptr, index, src.bits, src.owner],
                );
                self.require_nonzero(wrote, miss);
                self.builder.ins().jump(done, &[]);
                self.builder.switch_to_block(done);
                return;
            }
            let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            let index = self.word(cache);
            let wrote = self.helper(
                self.signatures.write_global,
                write_global as *const () as usize,
                &[func_ptr, index, src.bits, src.owner],
            );
            self.require_nonzero(wrote, miss);
        } else {
            let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            let index = self.word(binding);
            let wrote = self.helper(
                self.signatures.write_global,
                write_global_declarative as *const () as usize,
                &[func_ptr, index, src.bits, src.owner],
            );
            self.require_nonzero(wrote, miss);
        }
    }

    fn emit_instance_of_bool(&mut self, lhs: Pair, rhs: Pair, miss: Block) -> Value {
        const SHAPE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
        const STORAGE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage)) as i32;

        let cache = Box::new(InstanceOfCache::default());
        let cache_ptr = std::ptr::from_ref(&*cache) as usize;
        let slot_ptr = cache.slot_ptr() as usize;
        self.dependencies.instanceof_caches.push(cache);

        let fallback = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.append_block_param(done, types::I8);

        let slot_addr = self.word(slot_ptr);
        let cached_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, shape) as i32,
        );
        let uncached = self.builder.ins().icmp_imm(IntCC::Equal, cached_shape, 0);
        self.check(uncached, fallback);

        let rhs_kind = self.kind(rhs.bits);
        let rhs_not_obj = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            rhs_kind,
            JsValue::JIT_FIRST_POINTER_TAG as i64,
        );
        self.check(rhs_not_obj, fallback);
        let rhs_obj = self
            .builder
            .ins()
            .band_imm(rhs.bits, JsValue::JIT_POINTER_MASK as i64);
        let rhs_borrow = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            rhs_obj,
            JsObject::JIT_BORROW_OFFSET as i32,
        );
        let rhs_borrowed = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            rhs_borrow,
            GcRefCell::<ErasedObject>::UNBORROWED as i64,
        );
        self.check(rhs_borrowed, fallback);
        let rhs_vtable = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            rhs_obj,
            JsObject::JIT_VTABLE_OFFSET as i32,
        );
        let cached_vtable = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, vtable) as i32,
        );
        let wrong_vtable = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, rhs_vtable, cached_vtable);
        self.check(wrong_vtable, fallback);
        let rhs_shape_tag =
            self.builder
                .ins()
                .load(types::I8, MemFlags::trusted(), rhs_obj, SHAPE_OFFSET);
        let rhs_not_shared =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, rhs_shape_tag, Shape::JIT_SHARED_TAG);
        self.check(rhs_not_shared, fallback);
        let rhs_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            rhs_obj,
            SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
        );
        let wrong_shape = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, rhs_shape, cached_shape);
        self.check(wrong_shape, fallback);

        let lhs_kind = self.kind(lhs.bits);
        let lhs_is_obj = self.builder.ins().icmp_imm(
            IntCC::Equal,
            lhs_kind,
            JsValue::JIT_FIRST_POINTER_TAG as i64,
        );
        let check_proto = self.builder.create_block();
        let zero = self.builder.ins().iconst(types::I8, 0);
        self.builder
            .ins()
            .brif(lhs_is_obj, check_proto, &[], done, &[zero.into()]);
        self.builder.switch_to_block(check_proto);

        let proto_index = self.builder.ins().load(
            types::I32,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, proto_index) as i32,
        );
        let proto_index = self.builder.ins().uextend(WORD, proto_index);
        let rhs_len = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            rhs_obj,
            STORAGE_OFFSET + ObjectStorage::LENGTH_OFFSET as i32,
        );
        let out_of_bounds =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, proto_index, rhs_len);
        self.check(out_of_bounds, fallback);
        let rhs_data = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            rhs_obj,
            STORAGE_OFFSET + ObjectStorage::DATA_OFFSET as i32,
        );
        let proto_offset = self
            .builder
            .ins()
            .imul_imm(proto_index, size_of::<JsValue>() as i64);
        let proto_addr = self.builder.ins().iadd(rhs_data, proto_offset);
        let proto_bits = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), proto_addr, 0);
        let proto_kind = self.kind(proto_bits);
        let proto_not_obj = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            proto_kind,
            JsValue::JIT_FIRST_POINTER_TAG as i64,
        );
        self.check(proto_not_obj, fallback);
        let expected_proto = self
            .builder
            .ins()
            .band_imm(proto_bits, JsValue::JIT_POINTER_MASK as i64);

        let lhs_obj = self
            .builder
            .ins()
            .band_imm(lhs.bits, JsValue::JIT_POINTER_MASK as i64);
        let loop_head = self.builder.create_block();
        self.builder.append_block_param(loop_head, WORD);
        self.builder.ins().jump(loop_head, &[lhs_obj.into()]);

        self.builder.switch_to_block(loop_head);
        let cursor = self.builder.block_params(loop_head)[0];
        let cursor_borrow = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cursor,
            JsObject::JIT_BORROW_OFFSET as i32,
        );
        let cursor_borrowed = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            cursor_borrow,
            GcRefCell::<ErasedObject>::UNBORROWED as i64,
        );
        self.check(cursor_borrowed, fallback);
        let cursor_vtable = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cursor,
            JsObject::JIT_VTABLE_OFFSET as i32,
        );
        let get_proto = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cursor_vtable,
            offset_of!(InternalObjectMethods, __get_prototype_of__) as i32,
        );
        let non_ordinary_proto = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            get_proto,
            ordinary_get_prototype_of as *const () as usize as i64,
        );
        self.check(non_ordinary_proto, fallback);
        let cursor_shape_tag =
            self.builder
                .ins()
                .load(types::I8, MemFlags::trusted(), cursor, SHAPE_OFFSET);
        let cursor_not_shared =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, cursor_shape_tag, Shape::JIT_SHARED_TAG);
        self.check(cursor_not_shared, fallback);
        let cursor_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cursor,
            SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
        );
        let parent = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cursor_shape,
            SharedShape::JIT_PROTOTYPE_OFFSET as i32,
        );
        let matched = self
            .builder
            .ins()
            .icmp(IntCC::Equal, parent, expected_proto);
        let one = self.builder.ins().iconst(types::I8, 1);
        let not_matched = self.builder.create_block();
        self.builder
            .ins()
            .brif(matched, done, &[one.into()], not_matched, &[]);
        self.builder.switch_to_block(not_matched);
        let is_null = self.builder.ins().icmp_imm(IntCC::Equal, parent, 0);
        let zero = self.builder.ins().iconst(types::I8, 0);
        self.builder
            .ins()
            .brif(is_null, done, &[zero.into()], loop_head, &[parent.into()]);

        self.builder.switch_to_block(fallback);
        let cache_word = self.word(cache_ptr);
        let status = self.helper(
            self.signatures.instance_of,
            instance_of as *const () as usize,
            &[cache_word, lhs.owner, rhs.owner],
        );
        let deopt = self.builder.ins().icmp_imm(IntCC::Equal, status, 2);
        let ok = self.builder.create_block();
        self.builder.ins().brif(deopt, miss, &[], ok, &[]);
        self.builder.switch_to_block(ok);
        self.builder.ins().jump(done, &[status.into()]);

        self.builder.switch_to_block(done);
        self.builder.block_params(done)[0]
    }

    fn load_length(
        &mut self,
        function: &Gc<Function>,
        index: usize,
        receiver: Pair,
        known_object: bool,
        miss: Block,
    ) -> Pair {
        const STORAGE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage)) as i32;

        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        self.builder.append_block_param(joined, WORD);

        if !known_object {
            let kind = self.kind(receiver.bits);
            let not_object = self.builder.ins().icmp_imm(
                IntCC::NotEqual,
                kind,
                JsValue::JIT_FIRST_POINTER_TAG as i64,
            );
            self.check(not_object, slow);
        }
        let object = self
            .builder
            .ins()
            .band_imm(receiver.bits, JsValue::JIT_POINTER_MASK as i64);
        let borrow = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            object,
            JsObject::JIT_BORROW_OFFSET as i32,
        );
        let borrowed = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            borrow,
            GcRefCell::<ErasedObject>::UNBORROWED as i64,
        );
        self.check(borrowed, slow);
        let vtable = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            object,
            JsObject::JIT_VTABLE_OFFSET as i32,
        );
        let not_array = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            vtable,
            JsObject::jit_array_vtable() as usize as i64,
        );
        self.check(not_array, slow);
        let len = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            object,
            STORAGE_OFFSET + ObjectStorage::LENGTH_OFFSET as i32,
        );
        let empty = self.builder.ins().icmp_imm(IntCC::Equal, len, 0);
        self.check(empty, slow);
        let data = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            object,
            STORAGE_OFFSET + ObjectStorage::DATA_OFFSET as i32,
        );
        let bits = self.builder.ins().load(WORD, MemFlags::trusted(), data, 0);
        let no_owner = self.word(0);
        self.builder
            .ins()
            .jump(joined, &[bits.into(), no_owner.into()]);

        self.builder.switch_to_block(slow);
        let bits = self.helper(
            self.signatures.length,
            length as *const () as usize,
            &[receiver.owner],
        );
        let missing =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, bits, JsValue::null().jit_bits() as i64);
        let no_owner = self.word(0);
        self.builder.ins().brif(
            missing,
            fallback,
            &[],
            joined,
            &[bits.into(), no_owner.into()],
        );
        self.builder.switch_to_block(fallback);
        let value = self.load(function, index, receiver, None, None, miss);
        self.builder
            .ins()
            .jump(joined, &[value.bits.into(), value.owner.into()]);
        self.builder.switch_to_block(joined);
        Pair::block_params(self.builder, joined)
    }

    fn load_indexed(
        &mut self,
        object: Pair,
        known_object: bool,
        index: Value,
        miss: Block,
    ) -> Pair {
        const INDEXED_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, indexed_properties)) as i32;

        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        self.builder.append_block_param(joined, WORD);

        let negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, index, 0);
        self.check(negative, fallback);
        if !known_object {
            let kind = self.kind(object.bits);
            let not_object = self.builder.ins().icmp_imm(
                IntCC::NotEqual,
                kind,
                JsValue::JIT_FIRST_POINTER_TAG as i64,
            );
            self.check(not_object, fallback);
        }
        let obj_ptr = self
            .builder
            .ins()
            .band_imm(object.bits, JsValue::JIT_POINTER_MASK as i64);
        let borrow = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            JsObject::JIT_BORROW_OFFSET as i32,
        );
        let borrowed = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            borrow,
            GcRefCell::<ErasedObject>::UNBORROWED as i64,
        );
        self.check(borrowed, fallback);
        let vtable = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            JsObject::JIT_VTABLE_OFFSET as i32,
        );
        let not_array = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            vtable,
            JsObject::jit_array_vtable() as usize as i64,
        );
        self.check(not_array, fallback);
        let tag = self
            .builder
            .ins()
            .load(types::I8, MemFlags::trusted(), obj_ptr, INDEXED_OFFSET);
        let not_dense = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThan,
            tag,
            IndexedProperties::JIT_DENSE_ELEMENT_TAG,
        );
        self.check(not_dense, fallback);
        let hdr = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            INDEXED_OFFSET + IndexedProperties::JIT_THIN_VEC_OFFSET as i32,
        );
        let len = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        let idx64 = self.builder.ins().uextend(WORD, index);
        let oob = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, idx64, len);
        self.check(oob, fallback);

        let is_i32 =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, tag, IndexedProperties::JIT_DENSE_I32_TAG);
        let dense_i32 = self.builder.create_block();
        let not_i32 = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_i32, dense_i32, &[], not_i32, &[]);

        self.builder.switch_to_block(dense_i32);
        let offset = self.builder.ins().ishl_imm(idx64, 2);
        let addr = self.builder.ins().iadd(hdr, offset);
        let value = self.builder.ins().load(
            types::I32,
            MemFlags::trusted(),
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        let boxed = self.integer_value(value);
        self.builder
            .ins()
            .jump(joined, &[boxed.bits.into(), boxed.owner.into()]);

        self.builder.switch_to_block(not_i32);
        let is_el = self.builder.ins().icmp_imm(
            IntCC::Equal,
            tag,
            IndexedProperties::JIT_DENSE_ELEMENT_TAG,
        );
        let dense_el = self.builder.create_block();
        let dense_f64 = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_el, dense_el, &[], dense_f64, &[]);

        self.builder.switch_to_block(dense_el);
        let offset = self.builder.ins().ishl_imm(idx64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        let slot = self
            .builder
            .ins()
            .iadd_imm(addr, IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i64);
        self.retain_slot(slot, joined, miss);

        self.builder.switch_to_block(dense_f64);
        let offset = self.builder.ins().ishl_imm(idx64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        let value = self.builder.ins().load(
            types::F64,
            MemFlags::trusted(),
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        let bits = self.float_bits(value);
        let no_owner = self.word(0);
        self.builder
            .ins()
            .jump(joined, &[bits.into(), no_owner.into()]);

        self.builder.switch_to_block(fallback);
        let slot = self.stack(size_of::<NativeValue>());
        let out = self.builder.ins().stack_addr(WORD, slot, 0);
        let ok = self.helper(
            self.signatures.read_indexed,
            read_indexed as *const () as usize,
            &[self.activation, object.owner, index, out],
        );
        self.require_nonzero(ok, miss);
        let value = Pair::load(self.builder, out, 0);
        self.builder
            .ins()
            .jump(joined, &[value.bits.into(), value.owner.into()]);

        self.builder.switch_to_block(joined);
        Pair::block_params(self.builder, joined)
    }

    fn store_indexed(
        &mut self,
        object: Pair,
        known_object: bool,
        index: Value,
        src_slot: RegSlot,
        src_ty: KnownType,
        miss: Block,
    ) {
        const INDEXED_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, indexed_properties)) as i32;

        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let done = self.builder.create_block();

        let negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, index, 0);
        self.check(negative, fallback);
        if !known_object {
            let kind = self.kind(object.bits);
            let not_object = self.builder.ins().icmp_imm(
                IntCC::NotEqual,
                kind,
                JsValue::JIT_FIRST_POINTER_TAG as i64,
            );
            self.check(not_object, fallback);
        }
        let obj_ptr = self
            .builder
            .ins()
            .band_imm(object.bits, JsValue::JIT_POINTER_MASK as i64);
        let borrow = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            JsObject::JIT_BORROW_OFFSET as i32,
        );
        let borrowed = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            borrow,
            GcRefCell::<ErasedObject>::UNBORROWED as i64,
        );
        self.check(borrowed, fallback);
        let vtable = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            JsObject::JIT_VTABLE_OFFSET as i32,
        );
        let not_array = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            vtable,
            JsObject::jit_array_vtable() as usize as i64,
        );
        self.check(not_array, fallback);
        let tag = self
            .builder
            .ins()
            .load(types::I8, MemFlags::trusted(), obj_ptr, INDEXED_OFFSET);
        let not_dense = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThan,
            tag,
            IndexedProperties::JIT_DENSE_ELEMENT_TAG,
        );
        self.check(not_dense, fallback);
        let hdr = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            INDEXED_OFFSET + IndexedProperties::JIT_THIN_VEC_OFFSET as i32,
        );
        let len = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        let idx64 = self.builder.ins().uextend(WORD, index);
        let oob = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, idx64, len);
        self.check(oob, fallback);

        let is_i32 =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, tag, IndexedProperties::JIT_DENSE_I32_TAG);
        let dense_i32 = self.builder.create_block();
        let not_i32 = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_i32, dense_i32, &[], not_i32, &[]);

        self.builder.switch_to_block(dense_i32);
        let val = self.read_i32(src_slot, src_ty, fallback);
        let offset = self.builder.ins().ishl_imm(idx64, 2);
        let addr = self.builder.ins().iadd(hdr, offset);
        self.builder.ins().store(
            MemFlags::trusted(),
            val,
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(not_i32);
        let is_el = self.builder.ins().icmp_imm(
            IntCC::Equal,
            tag,
            IndexedProperties::JIT_DENSE_ELEMENT_TAG,
        );
        let dense_el = self.builder.create_block();
        let dense_f64 = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_el, dense_el, &[], dense_f64, &[]);

        self.builder.switch_to_block(dense_el);
        let src_pair = src_slot.get_pair(self.builder);
        let offset = self.builder.ins().ishl_imm(idx64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        let slot = self
            .builder
            .ins()
            .iadd_imm(addr, IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i64);
        self.emit_write_slot(slot, src_pair, src_ty.is_non_owning(), done);

        self.builder.switch_to_block(dense_f64);
        let val = self.read_f64(src_slot, src_ty, fallback);
        let offset = self.builder.ins().ishl_imm(idx64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        self.builder.ins().store(
            MemFlags::trusted(),
            val,
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(fallback);
        let src_fallback = src_slot.get_pair(self.builder);
        let wrote = self.helper(
            self.signatures.write_indexed,
            write_indexed as *const () as usize,
            &[object.owner, index, src_fallback.bits, src_fallback.owner],
        );
        self.require_nonzero(wrote, miss);
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
    }

    fn load_captured(
        &mut self,
        function: &Gc<Function>,
        callee: Pair,
        binding: usize,
        miss: Block,
    ) -> Pair {
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        self.builder.append_block_param(joined, WORD);
        let function = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
        let binding = self.word(binding);
        let slot = self.helper(
            self.signatures.captured,
            captured_slot as *const () as usize,
            &[function, callee.owner, binding],
        );
        self.require_nonzero(slot, miss);
        self.event(11);
        self.retain_slot(slot, joined, miss);
        self.builder.switch_to_block(joined);
        Pair::block_params(self.builder, joined)
    }

    fn store_captured(
        &mut self,
        function: &Gc<Function>,
        callee: Pair,
        binding: usize,
        src: Pair,
        miss: Block,
    ) {
        let function = self.word(std::ptr::from_ref(&**function) as usize);
        let binding = self.word(binding);
        let wrote = self.helper(
            self.signatures.runtime_call,
            write_captured as *const () as usize,
            &[function, callee.owner, binding, src.bits, src.owner],
        );
        self.require_nonzero(wrote, miss);
    }

    fn load_global_slow(
        &mut self,
        function: &Gc<Function>,
        callee: Pair,
        binding: usize,
        cache: Option<usize>,
        miss: Block,
    ) -> Pair {
        let function = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
        let binding = self.word(binding);
        let cache = self.word(cache.unwrap_or(usize::MAX));
        let owner = self.helper(
            self.signatures.global,
            global as *const () as usize,
            &[self.activation, function, callee.owner, binding, cache],
        );
        self.require_nonzero(owner, miss);
        self.root_value(owner)
    }

    fn retain_slot(&mut self, slot: Value, joined: Block, miss: Block) {
        let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
        let owns = is_owning(self.builder, bits);
        let root = self.builder.create_block();
        let none = self.word(0);
        self.builder
            .ins()
            .brif(owns, root, &[], joined, &[bits.into(), none.into()]);
        self.builder.switch_to_block(root);
        let kind = self.kind(bits);
        let is_object =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, kind, JsValue::JIT_FIRST_POINTER_TAG as i64);
        let borrowed = self.builder.create_block();
        let clone = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_object, borrowed, &[], clone, &[]);
        self.builder.switch_to_block(borrowed);
        let owner = self.borrow_object(bits, miss);
        self.event(5);
        self.builder
            .ins()
            .jump(joined, &[bits.into(), owner.into()]);
        self.builder.switch_to_block(clone);
        let owner = self.helper(
            self.signatures.clone,
            runtime::clone_root as *const () as usize,
            &[self.activation, slot],
        );
        self.require_nonzero(owner, miss);
        self.builder
            .ins()
            .jump(joined, &[bits.into(), owner.into()]);
    }

    fn root_count<const OBJECTS: bool>(&mut self) -> Value {
        self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.activation,
            if OBJECTS {
                offset_of!(Activation, objects) + offset_of!(ObjectRoots, len)
            } else {
                offset_of!(Activation, roots) + offset_of!(RootSlots, len)
            } as i32,
        )
    }

    fn root_slot<const OBJECTS: bool>(&mut self, index: Value) -> Value {
        let offset = self
            .builder
            .ins()
            .imul_imm(index, size_of::<JsValue>() as i64);
        let slots = self.builder.ins().iadd_imm(
            self.activation,
            if OBJECTS {
                offset_of!(Activation, objects) + offset_of!(ObjectRoots, slots)
            } else {
                offset_of!(Activation, roots) + offset_of!(RootSlots, slots)
            } as i64,
        );
        self.builder.ins().iadd(slots, offset)
    }

    fn set_object_count(&mut self, count: Value) {
        self.builder.ins().store(
            MemFlags::trusted(),
            count,
            self.activation,
            (offset_of!(Activation, objects) + offset_of!(ObjectRoots, len)) as i32,
        );
    }

    fn release_loop_roots(
        &mut self,
        frame: &Frame<'_>,
        target: u32,
        depth: usize,
        object_base: Value,
        owned_base: Value,
    ) {
        let threshold = (runtime::MAX_ROOTS / 2) as i64;
        let obj_count = self.root_count::<true>();
        let owned_count = self.root_count::<false>();
        let obj_full =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, obj_count, threshold);
        let obj_grew = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, obj_count, object_base);
        let obj_need = self.builder.ins().band(obj_full, obj_grew);
        let owned_full =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, owned_count, threshold);
        let owned_grew =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, owned_count, owned_base);
        let owned_need = self.builder.ins().band(owned_full, owned_grew);
        let needs_compact = self.builder.ins().bor(obj_need, owned_need);
        let done = self.builder.create_block();
        let compact = self.builder.create_block();
        self.builder.set_cold_block(compact);
        self.builder
            .ins()
            .brif(needs_compact, compact, &[], done, &[]);

        // Callers and the frame's inputs own only slots below the bases. Compact
        // any live owners in `[base..count)` down to `[base..base + k)` and
        // update their owner variables in place.
        self.builder.switch_to_block(compact);
        let live = frame.function.plan.live_registers(target);
        let mut slots = Vec::with_capacity(frame.registers.len() + depth + 1);
        for (index, slot) in frame.registers.iter().enumerate() {
            if live & (1_u64 << index) != 0
                && let RegSlot::Boxed(slot) = *slot
            {
                slots.push(slot);
            }
        }
        slots.extend_from_slice(&frame.operands[..depth]);
        slots.push(frame.accumulator);
        let buf = self.builder.ins().stack_addr(WORD, frame.spill, 0);
        for (index, slot) in slots.iter().enumerate() {
            let owner = self.builder.use_var(slot.1);
            self.builder.ins().store(
                MemFlags::trusted(),
                owner,
                buf,
                (index * size_of::<*const JsValue>()) as i32,
            );
        }
        let len = self.word(slots.len());
        self.invoke(
            self.signatures.compact_roots,
            runtime::compact_loop_roots as *const () as usize,
            &[self.activation, object_base, owned_base, buf, len],
        );
        for (index, slot) in slots.iter().enumerate() {
            let updated = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                buf,
                (index * size_of::<*const JsValue>()) as i32,
            );
            self.builder.def_var(slot.1, updated);
        }
        self.clobber_global_values();
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
    }

    fn borrow_object(&mut self, bits: Value, miss: Block) -> Value {
        let index = self.root_count::<true>();
        let full = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            index,
            runtime::MAX_ROOTS as i64,
        );
        self.check(full, miss);
        let owner = self.root_slot::<true>(index);
        self.builder
            .ins()
            .store(MemFlags::trusted(), bits, owner, 0);
        let count = self.builder.ins().iadd_imm(index, 1);
        self.set_object_count(count);
        owner
    }

    fn root_value(&mut self, owner: Value) -> Pair {
        Pair {
            bits: self.builder.ins().load(WORD, MemFlags::trusted(), owner, 0),
            owner,
        }
    }

    fn kind(&mut self, bits: Value) -> Value {
        self.builder
            .ins()
            .band_imm(bits, JsValue::JIT_KIND_MASK as i64)
    }

    fn read_i32(&mut self, slot: RegSlot, ty: KnownType, miss: Block) -> Value {
        if let Some(value) = ty.as_const_i32() {
            return self.builder.ins().iconst(types::I32, i64::from(value));
        }
        if let RegSlot::I32(var) = slot {
            return self.builder.use_var(var);
        }
        let pair = slot.get_pair(self.builder);
        if ty.is_int32() {
            return self.builder.ins().ireduce(types::I32, pair.bits);
        }
        self.integer(pair, miss)
    }

    fn read_exact_index(&mut self, slot: RegSlot, ty: KnownType, miss: Block) -> Value {
        if let Some(value) = ty.as_const_i32() {
            return self.builder.ins().iconst(types::I32, i64::from(value));
        }
        if let RegSlot::I32(var) = slot {
            return self.builder.use_var(var);
        }
        let pair = slot.get_pair(self.builder);
        if ty.is_int32() {
            return self.builder.ins().ireduce(types::I32, pair.bits);
        }
        self.exact_index(pair, miss)
    }

    fn read_numeric_int32(&mut self, slot: RegSlot, ty: KnownType, miss: Block) -> Value {
        if let Some(value) = ty.as_const_i32() {
            return self.builder.ins().iconst(types::I32, i64::from(value));
        }
        if let RegSlot::I32(var) = slot {
            return self.builder.use_var(var);
        }
        if ty.is_int32() {
            let pair = slot.get_pair(self.builder);
            return self.builder.ins().ireduce(types::I32, pair.bits);
        }
        if ty.is_float() {
            let number = self.read_f64(slot, ty, miss);
            let wide = self.builder.ins().fcvt_to_sint_sat(WORD, number);
            let low = self.builder.ins().icmp_imm(IntCC::Equal, wide, i64::MIN);
            let high = self.builder.ins().icmp_imm(IntCC::Equal, wide, i64::MAX);
            let saturated = self.builder.ins().bor(low, high);
            self.check(saturated, miss);
            return self.builder.ins().ireduce(types::I32, wide);
        }
        let pair = slot.get_pair(self.builder);
        self.numeric_int32(pair, miss)
    }

    fn read_f64(&mut self, slot: RegSlot, ty: KnownType, miss: Block) -> Value {
        if let Some(value) = ty.as_const_f64() {
            return self.builder.ins().f64const(value);
        }
        if let Some(value) = ty.as_const_i32() {
            return self.builder.ins().f64const(f64::from(value));
        }
        match slot {
            RegSlot::F64(var) => return self.builder.use_var(var),
            RegSlot::I32(var) => {
                let value = self.builder.use_var(var);
                return self.builder.ins().fcvt_from_sint(types::F64, value);
            }
            RegSlot::Boxed(_) | RegSlot::Bool(_) => {}
        }
        let pair = slot.get_pair(self.builder);
        self.number_typed(pair, ty, miss)
    }

    fn number_typed(&mut self, value: Pair, ty: KnownType, miss: Block) -> Value {
        if let Some(v) = ty.as_const_f64() {
            return self.builder.ins().f64const(v);
        }
        if let Some(v) = ty.as_const_i32() {
            return self.builder.ins().f64const(f64::from(v));
        }
        if ty.is_float() {
            return self
                .builder
                .ins()
                .bitcast(types::F64, MemFlags::new(), value.bits);
        }
        if ty.is_int32() {
            let low = self.builder.ins().ireduce(types::I32, value.bits);
            return self.builder.ins().fcvt_from_sint(types::F64, low);
        }
        if ty.is_number() {
            return self.number_unchecked(value);
        }
        self.number(value, miss)
    }

    fn number_unchecked(&mut self, value: Pair) -> Value {
        let kind = self.kind(value.bits);
        let int = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, kind, JsValue::JIT_INT32_TAG as i64);
        let low = self.builder.ins().ireduce(types::I32, value.bits);
        let converted = self.builder.ins().fcvt_from_sint(types::F64, low);
        let original = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), value.bits);
        self.builder.ins().select(int, converted, original)
    }

    fn read_bool_truth(&mut self, slot: RegSlot, ty: KnownType) -> Value {
        if let Some(bits) = ty.as_const_bits() {
            if ty.is_bool() {
                return self.builder.ins().iconst(types::I8, (bits & 1) as i64);
            }
            if let Some(v) = ty.as_const_i32() {
                return self.builder.ins().iconst(types::I8, i64::from(v != 0));
            }
            if let Some(v) = ty.as_const_f64() {
                return self
                    .builder
                    .ins()
                    .iconst(types::I8, i64::from(v != 0.0 && !v.is_nan()));
            }
        }
        if ty.is_nullish() {
            return self.builder.ins().iconst(types::I8, 0);
        }
        if ty.is_object() && !cfg!(feature = "annex-b") {
            return self.builder.ins().iconst(types::I8, 1);
        }
        match slot {
            RegSlot::Bool(var) => self.builder.use_var(var),
            RegSlot::I32(var) => {
                let value = self.builder.use_var(var);
                self.builder.ins().icmp_imm(IntCC::NotEqual, value, 0)
            }
            RegSlot::F64(var) => {
                let number = self.builder.use_var(var);
                let abs = self.builder.ins().fabs(number);
                let zero = self.builder.ins().f64const(0.0);
                self.builder.ins().fcmp(FloatCC::GreaterThan, abs, zero)
            }
            RegSlot::Boxed(boxed) => {
                let pair = boxed.get(self.builder);
                if ty.is_bool() {
                    let low = self.builder.ins().ireduce(types::I8, pair.bits);
                    return self.builder.ins().band_imm(low, 1);
                }
                if ty.is_int32() {
                    let low = self.builder.ins().ireduce(types::I32, pair.bits);
                    return self.builder.ins().icmp_imm(IntCC::NotEqual, low, 0);
                }
                if ty.is_float() {
                    let number = self
                        .builder
                        .ins()
                        .bitcast(types::F64, MemFlags::new(), pair.bits);
                    let abs = self.builder.ins().fabs(number);
                    let zero = self.builder.ins().f64const(0.0);
                    return self.builder.ins().fcmp(FloatCC::GreaterThan, abs, zero);
                }
                self.truth(pair)
            }
        }
    }

    fn integer(&mut self, value: Pair, miss: Block) -> Value {
        let kind = self.kind(value.bits);
        let failed =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, kind, JsValue::JIT_INT32_TAG as i64);
        self.check(failed, miss);
        self.builder.ins().ireduce(types::I32, value.bits)
    }

    fn exact_index(&mut self, value: Pair, miss: Block) -> Value {
        let kind = self.kind(value.bits);
        let integer = self.builder.ins().ireduce(types::I32, value.bits);
        let is_integer =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, kind, JsValue::JIT_INT32_TAG as i64);
        let double = self.builder.create_block();
        self.builder.set_cold_block(double);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I32);
        self.builder
            .ins()
            .brif(is_integer, joined, &[integer.into()], double, &[]);

        self.builder.switch_to_block(double);
        let non_number = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThan,
            kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        self.check(non_number, miss);
        let number = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), value.bits);
        let converted = self.builder.ins().fcvt_to_sint_sat(types::I32, number);
        let negative = self
            .builder
            .ins()
            .icmp_imm(IntCC::SignedLessThan, converted, 0);
        self.check(negative, miss);
        let back = self.builder.ins().fcvt_from_sint(types::F64, converted);
        let exact = self.builder.ins().fcmp(FloatCC::Equal, back, number);
        self.builder
            .ins()
            .brif(exact, joined, &[converted.into()], miss, &[]);

        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    fn numeric_int32(&mut self, value: Pair, miss: Block) -> Value {
        let kind = self.kind(value.bits);
        let integer = self.builder.ins().ireduce(types::I32, value.bits);
        let is_integer =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, kind, JsValue::JIT_INT32_TAG as i64);
        let double = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I32);
        self.builder
            .ins()
            .brif(is_integer, joined, &[integer.into()], double, &[]);
        self.builder.switch_to_block(double);
        let non_number = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThan,
            kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        self.check(non_number, miss);
        let number = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), value.bits);
        // Truncate first, then keep the low 32 bits. Leave numbers outside
        // the signed 64-bit range to the interpreter's modulo conversion.
        let wide = self.builder.ins().fcvt_to_sint_sat(WORD, number);
        let low = self.builder.ins().icmp_imm(IntCC::Equal, wide, i64::MIN);
        let high = self.builder.ins().icmp_imm(IntCC::Equal, wide, i64::MAX);
        let saturated = self.builder.ins().bor(low, high);
        self.check(saturated, miss);
        let integer = self.builder.ins().ireduce(types::I32, wide);
        self.builder.ins().jump(joined, &[integer.into()]);
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    fn number(&mut self, value: Pair, miss: Block) -> Value {
        let kind = self.kind(value.bits);
        let invalid = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThan,
            kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        self.check(invalid, miss);
        let int = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, kind, JsValue::JIT_INT32_TAG as i64);
        let low = self.builder.ins().ireduce(types::I32, value.bits);
        let converted = self.builder.ins().fcvt_from_sint(types::F64, low);
        let original = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), value.bits);
        self.builder.ins().select(int, converted, original)
    }

    fn float_bits(&mut self, value: Value) -> Value {
        let nan = self.builder.ins().fcmp(FloatCC::Unordered, value, value);
        let bits = self.builder.ins().bitcast(WORD, MemFlags::new(), value);
        let canonical = self.word(JsValue::nan().jit_bits() as usize);
        self.builder.ins().select(nan, canonical, bits)
    }

    fn negate_typed(&mut self, dst: RegSlot, ty: KnownType, miss: Block) {
        if ty.is_float() {
            let input = self.read_f64(dst, ty, miss);
            let negated = self.builder.ins().fneg(input);
            dst.set_f64(self.builder, negated);
            return;
        }
        if ty.is_int32() {
            let float = self.builder.create_block();
            self.builder.set_cold_block(float);
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, WORD);
            let integer = self.read_i32(dst, ty, miss);
            let min = self
                .builder
                .ins()
                .icmp_imm(IntCC::Equal, integer, i64::from(i32::MIN));
            self.check(min, miss);
            let zero = self.builder.ins().icmp_imm(IntCC::Equal, integer, 0);
            self.check(zero, float);
            let negated = self.builder.ins().ineg(integer);
            let bits = self.integer_value(negated).bits;
            self.builder.ins().jump(joined, &[bits.into()]);
            self.builder.switch_to_block(float);
            let neg_zero = self.builder.ins().f64const(-0.0);
            let bits = self.builder.ins().bitcast(WORD, MemFlags::new(), neg_zero);
            self.builder.ins().jump(joined, &[bits.into()]);
            self.builder.switch_to_block(joined);
            let pair = Pair::block_params_with_primitive(self.builder, joined);
            dst.set_pair(self.builder, pair);
            return;
        }
        let value = dst.get_pair(self.builder);
        let negated = self.negate(value, miss);
        dst.set_pair(self.builder, negated);
    }

    fn negate(&mut self, value: Pair, miss: Block) -> Pair {
        let float = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        let integer = self.integer(value, float);
        let min = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, integer, i64::from(i32::MIN));
        self.check(min, miss);
        let zero = self.builder.ins().icmp_imm(IntCC::Equal, integer, 0);
        self.check(zero, float);
        let negated = self.builder.ins().ineg(integer);
        let bits = self.integer_value(negated).bits;
        self.builder.ins().jump(joined, &[bits.into()]);
        self.builder.switch_to_block(float);
        let input = self.number(value, miss);
        let negated = self.builder.ins().fneg(input);
        let bits = self.float_bits(negated);
        self.builder.ins().jump(joined, &[bits.into()]);
        self.builder.switch_to_block(joined);
        Pair::block_params_with_primitive(self.builder, joined)
    }

    fn integer_value(&mut self, value: Value) -> Pair {
        let payload = self.builder.ins().uextend(WORD, value);
        let bits = self
            .builder
            .ins()
            .bor_imm(payload, JsValue::JIT_INT32_TAG as i64);
        Pair {
            bits,
            owner: self.word(0),
        }
    }

    fn truth(&mut self, value: Pair) -> Value {
        let kind = self.kind(value.bits);
        let null = JsValue::null().jit_bits();
        let object = JsValue::JIT_FIRST_POINTER_TAG;
        let last = if cfg!(feature = "annex-b") {
            null
        } else {
            object
        };
        let fast = self.kind_range(kind, JsValue::JIT_INT32_TAG, last);
        let payload = self.builder.ins().ireduce(types::I32, value.bits);
        let nonzero = self.builder.ins().icmp_imm(IntCC::NotEqual, payload, 0);
        let nonnull = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, kind, null as i64);
        let mut truth = self.builder.ins().band(nonzero, nonnull);
        if !cfg!(feature = "annex-b") {
            let is_object = self
                .builder
                .ins()
                .icmp_imm(IntCC::Equal, kind, object as i64);
            truth = self.builder.ins().bor(truth, is_object);
        }
        let fallback = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);
        self.builder
            .ins()
            .brif(fast, joined, &[truth.into()], fallback, &[]);
        self.builder.switch_to_block(fallback);
        let is_float = self.builder.ins().icmp_imm(
            IntCC::UnsignedLessThan,
            kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        let float_block = self.builder.create_block();
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        self.builder
            .ins()
            .brif(is_float, float_block, &[], slow, &[]);
        self.builder.switch_to_block(float_block);
        let number = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), value.bits);
        let abs = self.builder.ins().fabs(number);
        let zero = self.builder.ins().f64const(0.0);
        let float_truth = self.builder.ins().fcmp(FloatCC::GreaterThan, abs, zero);
        self.builder.ins().jump(joined, &[float_truth.into()]);
        self.builder.switch_to_block(slow);
        let value = self.helper(
            self.signatures.truth,
            truthy as *const () as usize,
            &[value.bits, value.owner],
        );
        self.builder.ins().jump(joined, &[value.into()]);
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    fn kind_range(&mut self, kind: Value, first: u64, last: u64) -> Value {
        let offset = self.builder.ins().iadd_imm(kind, -(first as i64));
        self.builder.ins().icmp_imm(
            IntCC::UnsignedLessThanOrEqual,
            offset,
            (last - first) as i64,
        )
    }

    fn equality_typed(
        &mut self,
        left_slot: RegSlot,
        left_ty: KnownType,
        right_slot: RegSlot,
        right_ty: KnownType,
        mode: Equality,
        miss: Block,
    ) -> Value {
        if left_ty.is_int32() && right_ty.is_int32() {
            let left = self.read_i32(left_slot, left_ty, miss);
            let right = self.read_i32(right_slot, right_ty, miss);
            return self.builder.ins().icmp(IntCC::Equal, left, right);
        }
        if left_ty.is_bool() && right_ty.is_bool() {
            let left = self.read_bool_truth(left_slot, left_ty);
            let right = self.read_bool_truth(right_slot, right_ty);
            return self.builder.ins().icmp(IntCC::Equal, left, right);
        }
        if !matches!(mode, Equality::Value)
            && left_ty.is_number()
            && right_ty.is_number()
            && (left_ty.is_float() || right_ty.is_float())
        {
            let left = self.read_f64(left_slot, left_ty, miss);
            let right = self.read_f64(right_slot, right_ty, miss);
            return self.builder.ins().fcmp(FloatCC::Equal, left, right);
        }
        if matches!(mode, Equality::Strict | Equality::Value)
            && (left_ty.is_word_eq() || right_ty.is_word_eq())
        {
            let left = left_slot.get_pair(self.builder);
            let right = right_slot.get_pair(self.builder);
            return self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
        }
        if matches!(mode, Equality::Loose) && !cfg!(feature = "annex-b") {
            let non_nullish = |ty: KnownType| {
                ty.is_number()
                    || ty.is_bool()
                    || ty.is_object()
                    || matches!(ty.kind(), KnownType::String)
            };
            if left_ty.is_nullish() {
                if right_ty.is_nullish() {
                    return self.builder.ins().iconst(types::I8, 1);
                }
                if non_nullish(right_ty) {
                    return self.builder.ins().iconst(types::I8, 0);
                }
                let right = right_slot.get_pair(self.builder);
                let kind = self.kind(right.bits);
                return self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    kind,
                    JsValue::null().jit_bits() as i64,
                );
            }
            if right_ty.is_nullish() {
                if non_nullish(left_ty) {
                    return self.builder.ins().iconst(types::I8, 0);
                }
                let left = left_slot.get_pair(self.builder);
                let kind = self.kind(left.bits);
                return self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    kind,
                    JsValue::null().jit_bits() as i64,
                );
            }
        }
        let left = left_slot.get_pair(self.builder);
        let right = right_slot.get_pair(self.builder);
        self.equality(left, right, mode, miss)
    }

    fn equality(&mut self, left: Pair, right: Pair, mode: Equality, miss: Block) -> Value {
        if !matches!(mode, Equality::Loose) {
            return self.word_equality(left, right, mode, miss);
        }
        let left_kind = self.kind(left.bits);
        let right_kind = self.kind(right.bits);
        let null_tag = JsValue::null().jit_bits() as i64;
        let left_nullish = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, left_kind, null_tag);
        let right_nullish = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, right_kind, null_tag);
        let both_nullish = self.builder.ins().band(left_nullish, right_nullish);
        let same_kind = self.builder.ins().icmp(IntCC::Equal, left_kind, right_kind);
        let word_kind = self.kind_range(
            left_kind,
            JsValue::JIT_INT32_TAG,
            JsValue::JIT_FIRST_POINTER_TAG,
        );
        let mut fast = self.builder.ins().band(same_kind, word_kind);
        if !cfg!(feature = "annex-b") {
            let nullish = self.builder.ins().bor(left_nullish, right_nullish);
            fast = self.builder.ins().bor(fast, nullish);
        }
        let same_word = self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
        let non_float = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            left_kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        let identical_non_float = self.builder.ins().band(same_word, non_float);
        fast = self.builder.ins().bor(fast, identical_non_float);
        let result = self.builder.ins().bor(same_word, both_nullish);
        self.guarded_equality(left, right, mode, miss, fast, result)
    }

    fn word_equality(&mut self, left: Pair, right: Pair, mode: Equality, miss: Block) -> Value {
        let left_kind = self.kind(left.bits);
        let right_kind = self.kind(right.bits);
        // Either boolean, nullish or object operand determines equality by
        // its exact word. Numbers can use that test when both are int32.
        let boolean = JsValue::from(false).jit_bits();
        let object = JsValue::JIT_FIRST_POINTER_TAG;
        let left_word = self.kind_range(left_kind, boolean, object);
        let right_word = self.kind_range(right_kind, boolean, object);
        let word = self.builder.ins().bor(left_word, right_word);
        let left_int =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, left_kind, JsValue::JIT_INT32_TAG as i64);
        let right_int =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, right_kind, JsValue::JIT_INT32_TAG as i64);
        let both_int = self.builder.ins().band(left_int, right_int);
        let fast = self.builder.ins().bor(word, both_int);
        let result = self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
        let non_float = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            left_kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        let identical_non_float = self.builder.ins().band(result, non_float);
        let fast = self.builder.ins().bor(fast, identical_non_float);
        self.guarded_equality(left, right, mode, miss, fast, result)
    }

    fn guarded_equality(
        &mut self,
        left: Pair,
        right: Pair,
        mode: Equality,
        miss: Block,
        fast: Value,
        result: Value,
    ) -> Value {
        let fallback = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);
        self.builder
            .ins()
            .brif(fast, joined, &[result.into()], fallback, &[]);
        self.builder.switch_to_block(fallback);
        let result = self.equality_helper(left, right, mode, miss);
        self.builder.ins().jump(joined, &[result.into()]);
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    fn equality_helper(&mut self, left: Pair, right: Pair, mode: Equality, miss: Block) -> Value {
        let mode = self.builder.ins().iconst(types::I8, mode as i64);
        let result = self.helper(
            self.signatures.equal,
            equal as *const () as usize,
            &[left.bits, left.owner, right.bits, right.owner, mode],
        );
        let coercion = self.builder.ins().icmp_imm(IntCC::Equal, result, 2);
        self.check(coercion, miss);
        result
    }

    fn primitive(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        primitive: Primitive,
        miss: Block,
    ) -> Option<Value> {
        let reg =
            |operand: crate::vm::opcode::RegisterOperand| frame.registers[usize::from(operand)];
        let reg_ty =
            |operand: crate::vm::opcode::RegisterOperand| frame.types.register(op_index, operand);
        match primitive {
            Primitive::Constant(dst, bits) => {
                reg(dst).set_const(self.builder, bits);
            }
            Primitive::Move(dst, src) => {
                reg(dst).move_from(self.builder, reg(src));
            }
            Primitive::Update(dst, src, delta) => {
                let src = self.read_i32(reg(src), reg_ty(src), miss);
                let delta = self.builder.ins().iconst(types::I32, i64::from(delta));
                let (result, failed) = self.builder.ins().sadd_overflow(src, delta);
                self.check(failed, miss);
                reg(dst).set_i32(self.builder, result);
            }
            Primitive::Binary(dst, lhs, rhs, operation) => {
                let lhs_slot = reg(lhs);
                let rhs_slot = reg(rhs);
                let lhs_ty = reg_ty(lhs);
                let rhs_ty = reg_ty(rhs);
                match operation {
                    Binary::And
                    | Binary::Or
                    | Binary::Xor
                    | Binary::ShiftLeft
                    | Binary::ShiftRight
                    | Binary::UnsignedShiftRight => {
                        let lhs = self.read_numeric_int32(lhs_slot, lhs_ty, miss);
                        let rhs = self.read_numeric_int32(rhs_slot, rhs_ty, miss);
                        let result = self.bitwise_i32(operation, lhs, rhs, miss);
                        reg(dst).set_i32(self.builder, result);
                    }
                    Binary::Compare(condition) => {
                        let result = self.compare_numbers_typed(
                            lhs_slot, lhs_ty, rhs_slot, rhs_ty, condition, false, miss,
                        );
                        reg(dst).set_bool(self.builder, result);
                    }
                    Binary::Add => {
                        self.add_typed(reg(dst), lhs_slot, lhs_ty, rhs_slot, rhs_ty, miss);
                    }
                    _ => {
                        self.arithmetic_typed(
                            operation,
                            reg(dst),
                            lhs_slot,
                            lhs_ty,
                            rhs_slot,
                            rhs_ty,
                            miss,
                        );
                    }
                }
            }
            Primitive::IntegerBranch(lhs, rhs, condition) => {
                if condition == IntCC::NotEqual {
                    let equal = self.equality_typed(
                        reg(lhs),
                        reg_ty(lhs),
                        reg(rhs),
                        reg_ty(rhs),
                        Equality::Value,
                        miss,
                    );
                    return Some(self.builder.ins().bxor_imm(equal, 1));
                }
                return Some(self.compare_numbers_typed(
                    reg(lhs),
                    reg_ty(lhs),
                    reg(rhs),
                    reg_ty(rhs),
                    condition,
                    true,
                    miss,
                ));
            }
            Primitive::BooleanBranch(src, sense) => {
                if frame
                    .virtual_of(frame.classes.register(op_index, src))
                    .is_some()
                {
                    return Some(self.builder.ins().iconst(types::I8, i64::from(sense)));
                }
                let truth = self.read_bool_truth(reg(src), reg_ty(src));
                return Some(if sense {
                    truth
                } else {
                    self.builder.ins().bxor_imm(truth, 1)
                });
            }
            Primitive::NullishBranch(src, include_null) => {
                if frame
                    .virtual_of(frame.classes.register(op_index, src))
                    .is_some()
                {
                    return Some(
                        self.builder
                            .ins()
                            .iconst(types::I8, i64::from(!include_null)),
                    );
                }
                let ty = reg_ty(src);
                if ty.is_nullish() {
                    if include_null {
                        return Some(self.builder.ins().iconst(types::I8, 1));
                    }
                    if let Some(bits) = ty.as_const_bits() {
                        return Some(self.builder.ins().iconst(
                            types::I8,
                            i64::from(bits != JsValue::undefined().jit_bits()),
                        ));
                    }
                } else if ty.is_number()
                    || ty.is_bool()
                    || ty.is_object()
                    || matches!(ty.kind(), KnownType::String)
                {
                    return Some(
                        self.builder
                            .ins()
                            .iconst(types::I8, i64::from(!include_null)),
                    );
                }
                let value = reg(src).get_pair(self.builder);
                if include_null {
                    let kind = self.kind(value.bits);
                    return Some(self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        kind,
                        JsValue::null().jit_bits() as i64,
                    ));
                }
                return Some(self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    value.bits,
                    JsValue::undefined().jit_bits() as i64,
                ));
            }
        }
        None
    }

    fn bitwise_i32(&mut self, operation: Binary, lhs: Value, rhs: Value, miss: Block) -> Value {
        match operation {
            Binary::And => self.builder.ins().band(lhs, rhs),
            Binary::Or => self.builder.ins().bor(lhs, rhs),
            Binary::Xor => self.builder.ins().bxor(lhs, rhs),
            Binary::ShiftLeft => self.builder.ins().ishl(lhs, rhs),
            Binary::ShiftRight => self.builder.ins().sshr(lhs, rhs),
            Binary::UnsignedShiftRight => {
                let result = self.builder.ins().ushr(lhs, rhs);
                let wide = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::SignedLessThan, result, 0);
                self.check(wide, miss);
                result
            }
            _ => unreachable!("bitwise operation"),
        }
    }

    fn add_typed(
        &mut self,
        dst: RegSlot,
        lhs_slot: RegSlot,
        lhs_ty: KnownType,
        rhs_slot: RegSlot,
        rhs_ty: KnownType,
        miss: Block,
    ) {
        if lhs_ty.is_number() && rhs_ty.is_number() && (lhs_ty.is_float() || rhs_ty.is_float()) {
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            let result = self.builder.ins().fadd(left, right);
            dst.set_f64(self.builder, result);
            return;
        }
        if lhs_ty.is_int32() && rhs_ty.is_int32() {
            let float = self.builder.create_block();
            self.builder.set_cold_block(float);
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, WORD);

            let left = self.read_i32(lhs_slot, lhs_ty, miss);
            let right = self.read_i32(rhs_slot, rhs_ty, miss);
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, Binary::Add, left, right);
            self.check(needs_float, float);
            let bits = self.integer_value(result).bits;
            self.builder.ins().jump(joined, &[bits.into()]);

            self.builder.switch_to_block(float);
            let left = self.builder.ins().fcvt_from_sint(types::F64, left);
            let right = self.builder.ins().fcvt_from_sint(types::F64, right);
            let sum = self.builder.ins().fadd(left, right);
            let bits = self.float_bits(sum);
            self.builder.ins().jump(joined, &[bits.into()]);

            self.builder.switch_to_block(joined);
            let pair = Pair::block_params_with_primitive(self.builder, joined);
            dst.set_pair(self.builder, pair);
            return;
        }
        if lhs_ty.is_number() && rhs_ty.is_number() {
            let float = self.builder.create_block();
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, WORD);

            let left = self.read_i32(lhs_slot, lhs_ty, float);
            let right = self.read_i32(rhs_slot, rhs_ty, float);
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, Binary::Add, left, right);
            self.check(needs_float, float);
            let bits = self.integer_value(result).bits;
            self.builder.ins().jump(joined, &[bits.into()]);

            self.builder.switch_to_block(float);
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            let sum = self.builder.ins().fadd(left, right);
            let bits = self.float_bits(sum);
            self.builder.ins().jump(joined, &[bits.into()]);

            self.builder.switch_to_block(joined);
            let pair = Pair::block_params_with_primitive(self.builder, joined);
            dst.set_pair(self.builder, pair);
            return;
        }
        let float = self.builder.create_block();
        let string = self.builder.create_block();
        self.builder.set_cold_block(string);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        self.builder.append_block_param(joined, WORD);
        let zero = self.word(0);

        let left = self.read_i32(lhs_slot, lhs_ty, float);
        let right = self.read_i32(rhs_slot, rhs_ty, float);
        let (result, needs_float) =
            checked_integer_arithmetic(self.builder, Binary::Add, left, right);
        self.check(needs_float, float);
        let bits = self.integer_value(result).bits;
        self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

        self.builder.switch_to_block(float);
        let left = self.read_f64(lhs_slot, lhs_ty, string);
        let right = self.read_f64(rhs_slot, rhs_ty, string);
        let result = self.builder.ins().fadd(left, right);
        let bits = self.float_bits(result);
        self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

        self.builder.switch_to_block(string);
        let lhs = lhs_slot.get_pair(self.builder);
        let rhs = rhs_slot.get_pair(self.builder);
        let owner = self.helper(
            self.signatures.global,
            concat_strings as *const () as usize,
            &[self.activation, lhs.bits, lhs.owner, rhs.bits, rhs.owner],
        );
        self.require_nonzero(owner, miss);
        let value = self.root_value(owner);
        self.builder
            .ins()
            .jump(joined, &[value.bits.into(), value.owner.into()]);

        self.builder.switch_to_block(joined);
        let pair = Pair::block_params(self.builder, joined);
        dst.set_pair(self.builder, pair);
    }

    #[allow(clippy::too_many_arguments)]
    fn arithmetic_typed(
        &mut self,
        operation: Binary,
        dst: RegSlot,
        lhs_slot: RegSlot,
        lhs_ty: KnownType,
        rhs_slot: RegSlot,
        rhs_ty: KnownType,
        miss: Block,
    ) {
        if lhs_ty.is_float() || rhs_ty.is_float() {
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            let result = match operation {
                Binary::Sub => self.builder.ins().fsub(left, right),
                Binary::Mul => self.builder.ins().fmul(left, right),
                Binary::Div => self.builder.ins().fdiv(left, right),
                _ => unreachable!("arithmetic operation"),
            };
            dst.set_f64(self.builder, result);
            return;
        }
        let float = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        let left = self.read_i32(lhs_slot, lhs_ty, float);
        let right = self.read_i32(rhs_slot, rhs_ty, float);
        if matches!(operation, Binary::Div) {
            // An exact int32 quotient stays an int32, as in the VM. A zero
            // dividend with a negative divisor gives `-0`, so it divides as
            // doubles with every other inexact pair. The hardware division
            // is skipped for the pairs that trap, a zero divisor and
            // `i32::MIN / -1`.
            let divisor_zero = self.builder.ins().icmp_imm(IntCC::Equal, right, 0);
            let minimum = self
                .builder
                .ins()
                .icmp_imm(IntCC::Equal, left, i64::from(i32::MIN));
            let negative_one = self.builder.ins().icmp_imm(IntCC::Equal, right, -1);
            let overflow = self.builder.ins().band(minimum, negative_one);
            let dividend_zero = self.builder.ins().icmp_imm(IntCC::Equal, left, 0);
            let divisor_negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, right, 0);
            let negative_zero = self.builder.ins().band(dividend_zero, divisor_negative);
            let traps = self.builder.ins().bor(divisor_zero, overflow);
            let traps = self.builder.ins().bor(traps, negative_zero);
            self.check(traps, float);
            let quotient = self.builder.ins().sdiv(left, right);
            let product = self.builder.ins().imul(quotient, right);
            let inexact = self.builder.ins().icmp(IntCC::NotEqual, product, left);
            self.check(inexact, float);
            let bits = self.integer_value(quotient).bits;
            self.builder.ins().jump(joined, &[bits.into()]);
        } else {
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, operation, left, right);
            self.check(needs_float, float);
            let bits = self.integer_value(result).bits;
            self.builder.ins().jump(joined, &[bits.into()]);
        }
        self.builder.switch_to_block(float);
        let left = self.read_f64(lhs_slot, lhs_ty, miss);
        let right = self.read_f64(rhs_slot, rhs_ty, miss);
        let result = match operation {
            Binary::Sub => self.builder.ins().fsub(left, right),
            Binary::Mul => self.builder.ins().fmul(left, right),
            Binary::Div => self.builder.ins().fdiv(left, right),
            _ => unreachable!("arithmetic operation"),
        };
        let bits = self.float_bits(result);
        self.builder.ins().jump(joined, &[bits.into()]);
        self.builder.switch_to_block(joined);
        let pair = Pair::block_params_with_primitive(self.builder, joined);
        dst.set_pair(self.builder, pair);
    }

    fn remainder_typed(
        &mut self,
        lhs_slot: RegSlot,
        lhs_ty: KnownType,
        rhs_slot: RegSlot,
        rhs_ty: KnownType,
        miss: Block,
    ) -> Pair {
        if lhs_ty.is_float() || rhs_ty.is_float() {
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            let result = self.helper(
                self.signatures.float_rem,
                float_rem as *const () as usize,
                &[left, right],
            );
            return self.number_value(result);
        }
        let float = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        let left = self.read_i32(lhs_slot, lhs_ty, float);
        let right = self.read_i32(rhs_slot, rhs_ty, float);
        // A divisor of zero or below gives `NaN`, can trap on `i32::MIN % -1`,
        // or is handled uniformly by the `f64` fallback. A negative dividend
        // with a zero remainder produces `-0`.
        let divisor = self
            .builder
            .ins()
            .icmp_imm(IntCC::SignedLessThanOrEqual, right, 0);
        self.check(divisor, float);
        let result = self.builder.ins().srem(left, right);
        let zero = self.builder.ins().icmp_imm(IntCC::Equal, result, 0);
        let negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, left, 0);
        let negative_zero = self.builder.ins().band(zero, negative);
        self.check(negative_zero, float);
        let bits = self.integer_value(result).bits;
        self.builder.ins().jump(joined, &[bits.into()]);

        self.builder.switch_to_block(float);
        let left = self.read_f64(lhs_slot, lhs_ty, miss);
        let right = self.read_f64(rhs_slot, rhs_ty, miss);
        let result = self.helper(
            self.signatures.float_rem,
            float_rem as *const () as usize,
            &[left, right],
        );
        let bits = self.number_value(result).bits;
        self.builder.ins().jump(joined, &[bits.into()]);

        self.builder.switch_to_block(joined);
        Pair::block_params_with_primitive(self.builder, joined)
    }

    #[allow(clippy::too_many_arguments)]
    fn compare_numbers_typed(
        &mut self,
        lhs_slot: RegSlot,
        lhs_ty: KnownType,
        rhs_slot: RegSlot,
        rhs_ty: KnownType,
        condition: IntCC,
        unordered: bool,
        miss: Block,
    ) -> Value {
        if lhs_ty.is_int32() && rhs_ty.is_int32() {
            let left = self.read_i32(lhs_slot, lhs_ty, miss);
            let right = self.read_i32(rhs_slot, rhs_ty, miss);
            return self.builder.ins().icmp(condition, left, right);
        }
        let float_cc = match (condition, unordered) {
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
        if lhs_ty.is_float() || rhs_ty.is_float() {
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            return self.builder.ins().fcmp(float_cc, left, right);
        }
        let float = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);
        let left = self.read_i32(lhs_slot, lhs_ty, float);
        let right = self.read_i32(rhs_slot, rhs_ty, float);
        let result = self.builder.ins().icmp(condition, left, right);
        self.builder.ins().jump(joined, &[result.into()]);
        self.builder.switch_to_block(float);
        let left = self.read_f64(lhs_slot, lhs_ty, miss);
        let right = self.read_f64(rhs_slot, rhs_ty, miss);
        let result = self.builder.ins().fcmp(float_cc, left, right);
        self.builder.ins().jump(joined, &[result.into()]);
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }
}
