//! Cranelift lowering. VM registers and operand slots are SSA variables.

use std::{
    cell::{Cell, OnceCell},
    mem::offset_of,
    rc::Rc,
};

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
    Context, JsObject, JsString, JsValue,
    builtins::function::OrdinaryFunction,
    object::{
        ErasedObject, IndexedProperties, ObjectStorage, PROTOTYPE, PropertyMap,
        internal_methods::{
            InternalObjectMethods, ORDINARY_INTERNAL_METHODS, ordinary_get_prototype_of,
        },
        shape::{Shape, SharedShape},
    },
    property::PropertyKey,
    string::StaticJsStrings,
    vm::{
        NativeInheritedCache, NativeInheritedSlot, NativeNamedSlot, NativeOwnCache,
        NativeOwnSnapshot,
    },
};

use super::super::super::{
    primitive::{Binary, Primitive, checked_integer_arithmetic},
    property::{
        ReadReceiver, StorageCache, WriteReceiver, fixed_named_slot_cached, fixed_named_slot_cold,
        inherited_slot_cached, inherited_slot_cold, is_owning, unique_own_slot,
        verified_storage_data,
    },
};
use super::{
    super::{
        self as runtime, Activation, ActiveFrame, Artifact, ConstSlotValue, Entry, FastCallCache,
        Function, GlobalSlot, NativeTarget, ObjectRoots, RootSlots, SavedFrame, ShapeTarget, Tier,
        Value as NativeValue, WrittenGlobals, WrittenProperties,
    },
    ACCUMULATOR_LOCATION, ArrayProtoMeta, BindingRef, Call, CapturedSlotsCache, ClassOrigin,
    ConcatThird, ConstructKind, ConstructSite, DirectConstructMeta, DirectInitConstructMeta,
    Equality, FRAME_BINDING_INIT_DEF_VAR, FRAME_BINDING_INIT_WANT_SLOT, FrameBindingInit,
    InstanceOfCache, InstanceOfSlot, Intrinsic, KnownType, LazyEnvArgs, LazyVmEnv, MAX_LIVE_OWNERS,
    MAX_REGISTERS, ObjectLiteralMeta, Operation, OrdinaryConstructSite, RegUnboxedKind, Selected,
    Step, StoreCache, UniqueOwnCache, UniqueOwnSlot, ValueClasses, ValueTypes,
    VirtualConstructGuard, VirtualConstructMeta, VirtualStateTable, array_pop, array_push,
    array_push_dense_grow, binding_env_poison_flag, captured_slot, concat_strings,
    concat_strings_3, concat_strings_3_into_slot, construct_initialized_direct,
    construct_initialized_direct_2, construct_ordinary_receiver, def_var_binding,
    define_own_property, drop_lazy_vm_env, equal, fetch_captured_slots_batch_cached, float_rem,
    frame_binding_env_poison_flag,
    frame_captured_slot, frame_write_captured, get_function, global, init_frame_binding,
    init_frame_bindings_batch, instance_of, is_speculative_store_ic, length,
    materialize_lazy_vm_env, materialize_live_virtual_object, materialize_live_virtual_object_2,
    materialize_live_virtual_object_3, materialize_live_virtual_object_state,
    materialize_virtual_arguments,
    materialize_virtual_object, materialize_virtual_object_state, math_pow, math_random, new_array,
    new_array_one, new_empty_object, new_i32_array, new_i32_array_into_slot, new_object_literal,
    push_array, read, read_indexed, read_unique, string_char_at, string_char_code_at,
    to_string_primitive, truthy, type_name_index, type_of, write, write_captured, write_global,
    write_global_declarative, write_indexed, write_slot,
};
#[cfg(not(feature = "trace"))]
use super::{
    ApplyForwardConstructMeta, ApplyForwardInitConstructMeta, construct_apply_forward_receiver,
    construct_initialized_apply_forward,
};

const MAX_IR: usize = 131_072;
/// Receiver classes with remembered facts, per frame.
const MAX_RECEIVER_CLASSES: usize = 32;
const WORD: Type = types::I64;

/// Per-artifact cache of verified constant-global, inherited-prototype, and
/// `instanceof` validity bitmasks keyed by `Tier::const_gen`.
#[repr(C)]
#[derive(Default)]
struct ConstMaskCache {
    generation: u64,
    const_global_mask: u64,
    inherited_mask: u64,
    instanceof_mask: u64,
    primary_holder_data: u64,
}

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
        reason = "each snapshot address is embedded in generated code before the vec finishes growing"
    )]
    global_values: Vec<Box<JsValue>>,
    #[allow(
        clippy::vec_box,
        reason = "each cache address is embedded in generated code before the vec finishes growing"
    )]
    instanceof_caches: Vec<Box<InstanceOfCache>>,
    #[allow(
        clippy::vec_box,
        reason = "each cache address is embedded in generated code before the vec finishes growing"
    )]
    unique_own_caches: Vec<Box<UniqueOwnCache>>,
    #[allow(
        clippy::vec_box,
        reason = "each cache address is embedded in generated code before the vec finishes growing"
    )]
    store_caches: Vec<Box<StoreCache>>,
    #[allow(
        clippy::vec_box,
        reason = "each cache address is embedded in generated code before the vec finishes growing"
    )]
    captured_slots_caches: Vec<Box<CapturedSlotsCache>>,
    #[allow(
        clippy::vec_box,
        reason = "each metadata address is embedded in generated code before the vec finishes growing"
    )]
    array_proto_metas: Vec<Box<ArrayProtoMeta>>,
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
    #[allow(
        clippy::vec_box,
        reason = "each state table address is embedded in generated code before the vec finishes growing"
    )]
    virtual_state_tables: Vec<Box<VirtualStateTable>>,
    #[allow(
        clippy::vec_box,
        reason = "each cache address is embedded in generated code before the vec finishes growing"
    )]
    fast_call_caches: Vec<Box<FastCallCache>>,
    #[unsafe_ignore_trace]
    targets: Vec<Rc<NativeTarget>>,
    #[unsafe_ignore_trace]
    pure_targets: Vec<Rc<NativeTarget>>,
    #[unsafe_ignore_trace]
    shape_targets: Vec<Rc<ShapeTarget>>,
    #[unsafe_ignore_trace]
    inlined_callers: Vec<runtime::Key>,
    #[unsafe_ignore_trace]
    call_sites: Vec<(u64, u32, runtime::Key)>,
    #[unsafe_ignore_trace]
    intrinsic_sites: Vec<(u64, u32)>,
    #[unsafe_ignore_trace]
    construct_sites: Vec<(u64, u32)>,
    #[unsafe_ignore_trace]
    boundary_sites: Vec<(u64, u32)>,
    #[unsafe_ignore_trace]
    captured_binding_lists: Vec<Box<[u32]>>,
    #[unsafe_ignore_trace]
    speculative_ic_sites: Vec<(u64, u32, bool)>,
    #[unsafe_ignore_trace]
    const_globals: Vec<(usize, u32)>,
    #[unsafe_ignore_trace]
    const_mask_cache: Option<Box<ConstMaskCache>>,
}

impl Dependencies {
    pub(in super::super) fn functions(&self) -> &[Gc<Function>] {
        &self.functions
    }

    pub(in super::super) fn has_speculative_ic(&self, site: (u64, u32)) -> bool {
        self.speculative_ic_sites
            .iter()
            .any(|&(code_id, pc, _)| (code_id, pc) == site)
    }

    pub(in super::super) fn speculative_ic_sites(&self) -> &[(u64, u32, bool)] {
        &self.speculative_ic_sites
    }

    pub(in super::super) fn has_const_global(&self, global: (usize, u32)) -> bool {
        self.const_globals.contains(&global)
    }

    pub(in super::super) fn has_retired_callee(&self) -> bool {
        self.targets.iter().any(|target| !target.is_active())
            || self
                .pure_targets
                .iter()
                .any(|target| !target.is_pure_active())
            || self.shape_targets.iter().any(|target| !target.is_active())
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

    pub(in super::super) fn has_retired_shape_target(&self) -> bool {
        self.shape_targets.iter().any(|target| target.retired.get())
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

    pub(in super::super) fn has_boundary_site(&self, code: u64, pc: u32) -> bool {
        self.boundary_sites.contains(&(code, pc))
    }
}

fn max_inline_depth(selected: &Selected) -> usize {
    let mut depth = 1usize;
    for site in selected.calls.values() {
        for target in &site.targets {
            if let Call::Inline(_, callee_selected) = target {
                depth = depth.max(1 + max_inline_depth(callee_selected));
            }
        }
    }
    for site in selected.constructs.values() {
        if let ConstructSite::Ordinary(ord) = site
            && let Call::Inline(_, callee_selected) = &ord.target
        {
            depth = depth.max(1 + max_inline_depth(callee_selected));
        }
    }
    depth
}

fn max_inline_stack(function: &Function, selected: &Selected) -> usize {
    let base = function.frame_stack();
    let mut stack = base;
    for site in selected.calls.values() {
        for target in &site.targets {
            if let Call::Inline(callee, callee_selected) = target {
                stack = stack.max(base + max_inline_stack(callee, callee_selected));
            }
        }
    }
    for site in selected.constructs.values() {
        if let ConstructSite::Ordinary(ord) = site
            && let Call::Inline(callee, callee_selected) = &ord.target
        {
            stack = stack.max(base + max_inline_stack(callee, callee_selected));
        }
    }
    stack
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
    let const_gen_addr = tier.const_gen_ptr() as usize;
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
    let objects_ptr = builder.ins().load(
        WORD,
        MemFlags::trusted(),
        activation,
        offset_of!(Activation, objects) as i32,
    );
    let root_global_poison_addr = if !selected.materializes
        && !has_calling_loop_site_recursive(function, selected)
        && needs_binding_env_guard_recursive(function, selected)
    {
        function.realm.environment().jit_poison_flag() as usize
    } else {
        0
    };
    let returns = builder.create_block();
    builder.append_block_param(returns, WORD);
    builder.append_block_param(returns, WORD);
    let mut emitter = Emitter {
        signatures: Signatures::new(&mut builder, module),
        builder: &mut builder,
        activation,
        context: context_ptr,
        objects: objects_ptr,
        self_func,
        const_gen_addr,
        const_mask_cache_addr: 0,
        const_global_cacheable_mask: 0,
        inherited_cacheable_mask: 0,
        const_mask_dirty: None,
        const_mask_entry_gen: None,
        const_shared_shapes: FxHashSet::default(),
        spec_written_shapes: Vec::new(),
        const_global_slots: FxHashSet::default(),
        spec_written_global_slots: Vec::new(),
        cold: false,
        dependencies: Dependencies::default(),
        profiling: tier.profile.is_some(),
        // A loop that runs longer than the root areas have room for would
        // otherwise leave optimized code in its first call.
        reclaims_roots: true,
        self_recursive: selected.recursive,
        self_materializes: selected.materializes,
        self_preserves_shapes: selected.preserves_shapes,
        self_written_globals: selected.written_globals.clone(),
        self_written_properties: selected.written_properties.clone(),
        self_written_captured: selected.written_captured.clone(),
        self_return_type: KnownType::Any,
        ic_fallback_sites: tier.ic_fallback_sites.clone(),
        allow_speculate_ic: !tier.no_speculate_ic_hosts.contains(&function.key),
        clobber_epoch: 0,
        type_names,
        facts: Vec::new(),
        captured_slots: Vec::new(),
        captured_batch_vars: Vec::new(),
        root_global_poison_addr,
        holders: FxHashMap::default(),
        primary_holder: None,
        global_values: FxHashMap::default(),
        const_global_valid_mask: None,
        const_global_bits: FxHashMap::default(),
        const_global_shared_mask: 0,
        const_global_shared_by_slot: FxHashMap::default(),
        const_global_by_object_slot: FxHashMap::default(),
        inherited_valid_mask: None,
        inherited_values: FxHashMap::default(),
        inherited_shared_mask: 0,
        inherited_shared_by_slot: FxHashMap::default(),
        inherited_by_object_slot: FxHashMap::default(),
        inherited_by_name: FxHashMap::default(),
        array_proto_clean: None,
        instanceof_valid_mask: None,
        next_instanceof_bit: 0,
        const_instanceof_caches: FxHashMap::default(),
        skip_const_globals: tier.mutated_globals.clone(),
        self_stored_names: FxHashSet::default(),
        pinned_const_objects: FxHashSet::default(),
        nonzero: Vec::new(),
        next_virtual_id: 0,
        next_alias: 1,
        saved_frame_slot: None,
        exit_inputs_slot: None,
        exit_virtual_slots: FxHashMap::default(),
        slot_cache: FxHashMap::default(),
        return_slot_cache: ReturnMerge::Disabled,
        collect_next_return_slot_cache: false,
        last_return_slot_cache: None,
        slot_cache_mutated: SlotCacheMutation::None,
        slot_cache_allocated: false,
        known_valid_masks: KnownValidMasks::default(),
        return_known_masks: ReturnMerge::Disabled,
        last_return_known_masks: None,
    };
    emitter.predeclare_global_values(function, selected);
    let self_return_type = {
        let root_opaque = plan_opaque_pcs(function, selected);
        if selected.has_self_recursion {
            let mut current = KnownType::Bottom;
            let mut converged = false;
            for _ in 0..3 {
                let next = function
                    .plan
                    .value_types(
                        function,
                        selected,
                        &[],
                        &root_opaque,
                        function.key.arguments,
                        &emitter.skip_const_globals,
                        current,
                    )
                    .return_type()
                    .kind();
                if next == current {
                    converged = true;
                    break;
                }
                if next == KnownType::Any {
                    current = KnownType::Any;
                    converged = true;
                    break;
                }
                current = next;
            }
            if converged && current != KnownType::Bottom {
                current
            } else {
                KnownType::Any
            }
        } else {
            let rt = function
                .plan
                .value_types(
                    function,
                    selected,
                    &[],
                    &root_opaque,
                    function.key.arguments,
                    &emitter.skip_const_globals,
                    KnownType::Any,
                )
                .return_type()
                .kind();
            if rt == KnownType::Bottom {
                KnownType::Any
            } else {
                rt
            }
        }
    };
    emitter.self_return_type = self_return_type;
    emitter.predeclare_inherited_values(function, selected);
    emitter.predeclare_array_proto_clean(function, selected);
    emitter.predeclare_instanceof_valid(function, selected);
    emitter.predeclare_primary_holder(function, selected);

    let mut const_global_cacheable_mask = 0u64;
    let mut inherited_cacheable_mask = 0u64;
    let mut new_const_shared_shapes: Vec<usize> = Vec::new();
    let mut new_const_global_slots: Vec<(usize, u32)> = Vec::new();
    for (&(hkey, slot_index), &bit_mask) in &emitter.const_global_bits {
        if (hkey.1 != Shape::JIT_SHARED_TAG || !tier.written_shared_shapes.contains(&hkey.2))
            && !tier.written_global_slots.contains(&(hkey.0, slot_index))
        {
            const_global_cacheable_mask |= bit_mask;
            new_const_global_slots.push((hkey.0, slot_index));
            if hkey.1 == Shape::JIT_SHARED_TAG {
                new_const_shared_shapes.push(hkey.2);
            }
        }
    }
    for (&(hkey, slot_index, _), &bit_mask) in &emitter.inherited_values {
        if (hkey.1 != Shape::JIT_SHARED_TAG || !tier.written_shared_shapes.contains(&hkey.2))
            && !tier.written_global_slots.contains(&(hkey.0, slot_index))
        {
            inherited_cacheable_mask |= bit_mask;
            new_const_global_slots.push((hkey.0, slot_index));
            if hkey.1 == Shape::JIT_SHARED_TAG {
                new_const_shared_shapes.push(hkey.2);
            }
        }
    }
    emitter.const_global_cacheable_mask = const_global_cacheable_mask;
    emitter.inherited_cacheable_mask = inherited_cacheable_mask;
    let mut const_shared_shapes = tier.const_shared_shapes.clone();
    const_shared_shapes.extend(new_const_shared_shapes.iter().copied());
    emitter.const_shared_shapes = const_shared_shapes;
    let mut const_global_slots = tier.const_global_slots.clone();
    const_global_slots.extend(new_const_global_slots.iter().copied());
    emitter.const_global_slots = const_global_slots;

    if const_global_cacheable_mask != 0
        || inherited_cacheable_mask != 0
        || emitter.instanceof_valid_mask.is_some()
        || emitter.primary_holder.is_some()
    {
        let cache = Box::new(ConstMaskCache::default());
        let cache_addr = std::ptr::from_ref(&*cache) as usize;
        emitter.dependencies.const_mask_cache = Some(cache);
        emitter.const_mask_cache_addr = cache_addr;
        let dirty = emitter.builder.declare_var(WORD);
        let entry_gen = emitter.builder.declare_var(WORD);
        emitter.const_mask_dirty = Some(dirty);
        emitter.const_mask_entry_gen = Some(entry_gen);
        emitter.load_const_masks_from_cache();
    }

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
            caller_exit: None,
            construct_miss: None,
            staged_init: None,
            staged_deferred: None,
            input_facts: &[],
            input_types: &[],
            input_virtuals: &[],
            input_const_objects: &[],
            input_aliases: &[],
            return_virtual: None,
            return_transient: None,
            is_construct: false,
        },
    );
    emitter.builder.switch_to_block(returns);
    emitter.flush_const_mask_cache();
    let dependencies = emitter.dependencies;
    let nonzero = emitter.nonzero;
    let spec_written_shapes = emitter.spec_written_shapes;
    let spec_written_global_slots = emitter.spec_written_global_slots;
    let primary_holder_key = emitter.primary_holder.map(|(hkey, _)| hkey);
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
    let mut watch_shapes = new_const_shared_shapes.clone();
    let mut watch_globals = new_const_global_slots.clone();
    if let Some(hkey) = primary_holder_key {
        watch_globals.push((hkey.0, 0));
        if hkey.1 == Shape::JIT_SHARED_TAG {
            watch_shapes.push(hkey.2);
        }
    }
    tier.record_const_watch(&watch_shapes, &watch_globals);
    tier.const_shared_shapes.extend(new_const_shared_shapes);
    tier.written_shared_shapes.extend(spec_written_shapes);
    tier.const_global_slots.extend(new_const_global_slots);
    tier.written_global_slots.extend(spec_written_global_slots);
    // SAFETY: this address has the ABI declared above. Tier owns the module
    // and retains all referenced metadata and entries until it is dropped.
    let entry = unsafe { std::mem::transmute::<*const u8, Entry>(address) };
    Some(Gc::new(Artifact {
        entry,
        target: Rc::clone(target),
        shape_target: OnceCell::new(),
        depth: selected.depth,
        stack: selected.stack,
        frame_stack: selected.frame_stack,
        inline_stack: max_inline_stack(function, selected),
        recursive: selected.recursive,
        materializes: selected.materializes,
        needs_vm_frame: function.plan.needs_vm_frame,
        lazy_vm_env: function.plan.lazy_vm_env,
        pure_constructor: selected.pure_constructor,
        preserves_shapes: selected.preserves_shapes,
        stable_shape_preservation: selected.stable_shape_preservation,
        written_globals: selected.written_globals.clone(),
        written_properties: selected.written_properties.clone(),
        written_captured: selected.written_captured.clone(),
        return_type: self_return_type,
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
    fetch_captured_batch: SigRef,
    materialize_lazy_vm_env: SigRef,
    drop_lazy_vm_env: SigRef,
    type_of: SigRef,
    instance_of: SigRef,
    float_rem: SigRef,
    read_indexed: SigRef,
    write_indexed: SigRef,
    truth: SigRef,
    equal: SigRef,
    call: SigRef,
    call_native_vm_frame: SigRef,
    construct_init_2: SigRef,
    materialize_live_2: SigRef,
    materialize_live_3: SigRef,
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
            fetch_captured_batch: signature(&[WORD; 7], Some(WORD)),
            materialize_lazy_vm_env: signature(&[WORD; 4], None),
            drop_lazy_vm_env: signature(&[WORD; 2], None),
            type_of: signature(&[WORD; 3], Some(WORD)),
            instance_of: signature(&[WORD; 3], Some(types::I8)),
            float_rem: signature(&[types::F64, types::F64], Some(types::F64)),
            read_indexed: signature(&[WORD, WORD, types::I32, WORD], Some(types::I8)),
            write_indexed: signature(
                &[WORD, WORD, types::I32, WORD, WORD, WORD],
                Some(types::I8),
            ),
            truth: signature(&[WORD; 2], Some(types::I8)),
            equal: signature(&[WORD, WORD, WORD, WORD, types::I8], Some(types::I8)),
            call: signature(&[WORD; 7], Some(types::I8)),
            call_native_vm_frame: signature(&[WORD; 6], Some(types::I8)),
            construct_init_2: signature(&[WORD; 7], Some(WORD)),
            materialize_live_2: signature(&[WORD; 6], Some(WORD)),
            materialize_live_3: signature(&[WORD; 8], Some(WORD)),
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

    fn reset(self, builder: &mut FunctionBuilder<'_>, undefined: Pair) {
        match self {
            Self::Boxed(slot) => slot.set(builder, undefined),
            Self::I32(var) => {
                let zero = builder.ins().iconst(types::I32, 0);
                builder.def_var(var, zero);
            }
            Self::F64(var) => {
                let zero = builder.ins().f64const(0.0);
                builder.def_var(var, zero);
            }
            Self::Bool(var) => {
                let zero = builder.ins().iconst(types::I8, 0);
                builder.def_var(var, zero);
            }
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
/// value of the class, sets both variables to zero.
#[derive(Clone, Copy)]
struct ReceiverFacts {
    /// The shared shape of an object that allows cached reads of own slots.
    shape: Variable,
    /// The storage `data` pointer of the verified object (nonzero when cached).
    data: Variable,
    /// The same shape when the object also uses the ordinary internal
    /// methods, so cached writes of own slots are allowed. Only a class that
    /// is written has it.
    write_shape: Option<Variable>,
}

impl ReceiverFacts {
    fn new(builder: &mut FunctionBuilder<'_>, writes: bool) -> Self {
        Self {
            shape: builder.declare_var(WORD),
            data: builder.declare_var(WORD),
            write_shape: writes.then(|| builder.declare_var(WORD)),
        }
    }

    fn variables(self) -> impl Iterator<Item = Variable> {
        [self.shape, self.data].into_iter().chain(self.write_shape)
    }
}

/// A fixed holder object with the layout (and optional prototype-chain cell)
/// that one guard expects.
type HolderKey = (usize, i64, usize, usize, u64, usize);

/// A specific slot on a verified global object cached across reads.
type GlobalValueKey = (HolderKey, u32);

/// A specific inherited prototype slot and expected value snapshot cached in
/// `Emitter::inherited_valid_mask` (up to 64 entries per compilation).
type InheritedValueKey = (HolderKey, u32, u64);

#[derive(Clone, Copy)]
struct GlobalValueCache {
    valid: Variable,
    bits: Variable,
    owner: Variable,
    shape_tag: i64,
}

fn holder_key(object: usize, field: &NativeNamedSlot, chain_valid_ptr: usize) -> HolderKey {
    let (tag, identity) = field.shape.jit_identity();
    let version = field
        .shape
        .jit_layout_version_ptr()
        .map_or(0, |pointer| pointer as usize);
    (
        object,
        tag,
        identity,
        version,
        field.version,
        chain_valid_ptr,
    )
}

const MAX_VIRTUAL_STATES: usize = 24;
const MAX_VIRTUAL_FIELDS: usize = 10;

/// Static description of a deferred nested `FinalShapeInit` child constructed
/// inside a pure constructor (e.g. `this.color = new Color(0, 0, 0)`).
struct DeferredChildSpec {
    key: PropertyKey,
    ctor_field_idx: usize,
    child_pc: u32,
    child_meta: VirtualConstructMeta,
}

/// Live deferred nested virtual child stored inside a parent `VirtualObject`.
#[derive(Clone)]
struct DeferredField {
    key: PropertyKey,
    field_idx: usize,
    /// `I8` SSA variable: `1` while the field holds the unmaterialized child,
    /// `0` once overwritten or materialized into `parent.fields[field_idx]`.
    active: Variable,
    template_ptr: usize,
    child_shape_addr: usize,
    fields: Rc<[Slot]>,
}

/// Multi-state layout for a growing virtual object that accepts post-construction
/// own-property additions with exact per-path shapes and insertion orders.
#[derive(Clone)]
struct VirtualStateLayout {
    state_var: Variable,
    table_ptr: usize,
    state_keys: Rc<[Rc<[PropertyKey]>]>,
    state_shape_addrs: Rc<[usize]>,
}

type DeferredKey = Option<(PropertyKey, usize)>;

struct AllocVirtualSpec {
    class: u32,
    template_ptr: usize,
    base_shape_addr: usize,
    final_shape_addr: usize,
    keys: Rc<[PropertyKey]>,
    deferred_key: DeferredKey,
    growing_table_ptr: Option<usize>,
    group_key: (usize, DeferredKey),
}

impl AllocVirtualSpec {
    fn coalescable_with(&self, other: &Self) -> bool {
        self.growing_table_ptr == other.growing_table_ptr
            && self.deferred_key == other.deferred_key
            && if self.growing_table_ptr.is_some() {
                self.base_shape_addr == other.base_shape_addr
            } else {
                self.final_shape_addr == other.final_shape_addr
            }
    }
}

/// Static description of a scalar-replaced `FinalShapeInit` object used during
/// escape analysis and growing-state discovery.
#[derive(Clone)]
struct VirtualSpec {
    base_shape_addr: usize,
    final_shape_addr: usize,
    keys: Rc<[PropertyKey]>,
    /// Optional `(property_key, child_final_shape_addr)` so merges only combine compatible deferreds.
    deferred_key: DeferredKey,
    /// Number of extra GC root slots needed for a deferred child during loop compaction.
    deferred_field_count: usize,
    /// Whether this virtual participates in multi-state growing shape tracking.
    growing: bool,
}

impl VirtualSpec {
    fn group_key(&self) -> (usize, DeferredKey) {
        (self.base_shape_addr, self.deferred_key.clone())
    }

    fn compatible_with(&self, other: &Self) -> bool {
        if self.growing || other.growing {
            self.base_shape_addr == other.base_shape_addr && self.deferred_key == other.deferred_key
        } else {
            self.final_shape_addr == other.final_shape_addr
                && self.deferred_key == other.deferred_key
        }
    }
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
    base_shape_addr: usize,
    final_shape_addr: usize,
    keys: Rc<[PropertyKey]>,
    fields: Rc<[Slot]>,
    deferred: Option<DeferredField>,
    states: Option<VirtualStateLayout>,
}

impl VirtualObject {
    fn spec(&self) -> VirtualSpec {
        VirtualSpec {
            base_shape_addr: self.base_shape_addr,
            final_shape_addr: self.final_shape_addr,
            keys: Rc::clone(&self.keys),
            deferred_key: self
                .deferred
                .as_ref()
                .map(|d| (d.key.clone(), d.child_shape_addr)),
            deferred_field_count: self.deferred.as_ref().map_or(0, |d| d.fields.len()),
            growing: self.states.is_some(),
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
            deferred: self.deferred.clone(),
            states: self
                .states
                .as_ref()
                .map(|layout| (layout.state_var, layout.table_ptr)),
        }))
    }
}

#[derive(Clone, Copy)]
enum VirtualEdgeAction {
    /// Copy all scalar-replaced field slots from virtual class `src` to `dst`.
    Copy { src: u32, dst: u32 },
    /// Lazily materialize virtual class `src` on a cold merge-loss edge and
    /// store the boxed `Pair` into frame location `loc`.
    Materialize { src: u32, loc: usize },
}

#[derive(Default)]
struct FrameVirtualPlan {
    virtuals: FxHashMap<u32, VirtualObject>,
    virtual_constructs: FxHashMap<u32, usize>,
    virtual_deferred_constructs: FxHashMap<u32, (u32, usize, usize)>,
    virtual_op_states: FxHashMap<(usize, u32), u32>,
    virtual_edges: FxHashMap<(usize, u32), Vec<VirtualEdgeAction>>,
    max_compact_owners: usize,
}

#[derive(Clone, Copy)]
struct VirtualArguments {
    id: u32,
    mapped: bool,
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
    root_bases: Option<RootBases>,
    poison_flag: Option<Value>,
    depth: Value,
    returns: Block,
    construct_miss: Option<Block>,
    staged_init: Option<(&'a FxHashMap<u32, usize>, &'a [Slot])>,
    /// Deferred child staged inside a pure `FinalShapeInit` constructor:
    /// `(child_construct_pc, child_meta_idx, ctor_field_idx, deferred_field)`.
    staged_deferred: Option<(u32, usize, usize, &'a DeferredField)>,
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
    /// Non-escaping virtual `arguments` objects mapped by `ValueClasses` id.
    virtual_args: FxHashMap<u32, VirtualArguments>,
    /// Index into `Dependencies::virtual_construct_metas` for each virtualized
    /// `Step::Construct` PC in this frame.
    virtual_constructs: FxHashMap<u32, usize>,
    /// Deferred nested child construct metadata for a virtualized `Step::Construct` PC:
    /// `(child_construct_pc, child_meta_idx, ctor_field_idx)`.
    virtual_deferred_constructs: FxHashMap<u32, (u32, usize, usize)>,
    /// Reachable state bitmask before `(op_index, class)` for growing virtuals.
    virtual_op_states: FxHashMap<(usize, u32), u32>,
    /// Virtual-object CFG edge transitions indexed by `(pred_op_index, succ_pc)`.
    virtual_edges: FxHashMap<(usize, u32), Vec<VirtualEdgeAction>>,
    /// Virtual inputs passed to this inlined frame (aligned with `inputs`).
    input_virtuals: &'a [Option<VirtualObject>],
    /// Caller-provided virtual object to populate for `Step::Return`, if any.
    return_virtual: Option<&'a VirtualObject>,
    /// Whether each operation index can reach a `Step::Return`.
    can_return: &'a [bool],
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
    /// Shared cold block that captures the enclosing caller chain on deopt.
    caller_exit: Option<&'a CallerExit>,
    /// Tracks whether sloppy-mode `this` has already been verified as an object.
    this_checked: Option<Variable>,
    /// Cached declarative environment slot pointers by binding index, cleared on clobber.
    captured_slots: FxHashMap<usize, Variable>,
    /// Lazy single-pointer batch cache for outer captured declarative bindings.
    captured_batch: Option<CapturedBatch>,
    /// `Step::Load` / `Step::LoadIndexed` / `Step::Captured` PCs whose slot pointer
    /// stays valid across shape-preserving calls and pure constructs until its last use.
    transient_shared_loads: FxHashSet<u32>,
    /// Inlined `Step::Call` PCs whose return value dies without GC allocations or
    /// backedges, mapped to the set of properties mutated while the return value is live.
    return_transient_calls: FxHashMap<u32, WrittenProperties>,
    /// Value classes known to hold a constant object (from speculative global or
    /// constant-receiver own-property snapshots), used to specialize chained loads.
    const_objects: std::cell::RefCell<FxHashMap<u32, JsObject>>,
    /// Value classes whose emit-time constant-folded value has a refined static
    /// [`KnownType`] (e.g. a primitive constant loaded from a constant global object
    /// like `Direction.FORWARD`), used when `frame.types` only sees `Any`.
    const_types: std::cell::RefCell<FxHashMap<u32, KnownType>>,
    /// Canonical cross-frame alias IDs keyed by local `ValueClasses` ID.
    class_aliases: std::cell::RefCell<FxHashMap<u32, u32>>,
    /// Lazy `FunctionEnvironment` state for `has_function_scope()` functions
    /// whose own bindings stay in SSA registers until materialization is needed.
    lazy_vm_env: Option<LazyVmEnvState>,
    /// Root-frame self-tail-call optimization state (mutable inputs/depth/compaction).
    self_tail_call: Option<SelfTailCallState>,
}

#[derive(Clone, Copy)]
enum RootBases {
    Static(Value, Value),
    Dynamic(Variable, Variable),
}

struct SelfTailCallState {
    pcs: FxHashSet<u32>,
    /// Mutable `inputs[0..argc+2]` (`input_slots[1]` stays invariant `callee`).
    input_slots: Vec<Slot>,
    /// Stack buffer `[NativeValue; argc + 2]` kept in sync for `SnapshotInputs::Stack`.
    input_buf: StackSlot,
    /// Mutable recursion depth (initialized from entry `depth`).
    depth_var: Variable,
    /// Root counts captured once before `blocks[&0]` for tail-call root compaction.
    entry_root_bases: Option<(Value, Value)>,
    /// Stack buffer of `argc + 1` owner pointers for `compact_loop_roots`.
    compact_buf: StackSlot,
}

struct CapturedBatch {
    /// Holds `slots_addr` or `stack_addr(local_slots)` when validated for
    /// `frame.inputs[1]` and current `const_gen`, or `0` before first use /
    /// after invalidation.
    base_var: Variable,
    cache_addr: usize,
    slots_addr: usize,
    local_slots: Option<StackSlot>,
    list_ptr: usize,
    function_word: usize,
    count: usize,
    indices: FxHashMap<usize, usize>,
}

struct LazyVmEnvState {
    env_slot: StackSlot,
    active: Variable,
    init_mask: Variable,
    own_count: usize,
    args_slot: StackSlot,
    values_slot: StackSlot,
    out_slots_slot: StackSlot,
    may_be_materialized: Vec<bool>,
}

impl Frame<'_> {
    fn input(&self, builder: &mut FunctionBuilder<'_>, index: usize) -> Option<Pair> {
        if let Some(ref tco) = self.self_tail_call {
            tco.input_slots.get(index).map(|slot| slot.get(builder))
        } else {
            self.inputs.get(index).copied()
        }
    }

    fn current_depth(&self, builder: &mut FunctionBuilder<'_>) -> Value {
        if let Some(ref tco) = self.self_tail_call {
            builder.use_var(tco.depth_var)
        } else {
            self.depth
        }
    }

    fn root_bases_values(&self, builder: &mut FunctionBuilder<'_>) -> Option<(Value, Value)> {
        self.root_bases.map(|bases| match bases {
            RootBases::Static(objects, owned) => (objects, owned),
            RootBases::Dynamic(objects, owned) => (builder.use_var(objects), builder.use_var(owned)),
        })
    }

    fn lookup_alias(&self, class: u32) -> u32 {
        if class == 0 {
            return 0;
        }
        self.class_aliases
            .borrow()
            .get(&class)
            .copied()
            .unwrap_or(0)
    }

    fn reg_type(&self, op_index: usize, operand: crate::vm::opcode::RegisterOperand) -> KnownType {
        let ty = self.types.register(op_index, operand);
        if ty == KnownType::Any {
            let class = self.classes.register(op_index, operand);
            if class != 0
                && let Some(&const_ty) = self.const_types.borrow().get(&class)
            {
                return const_ty;
            }
        }
        ty
    }
}

struct CallerExit {
    block: Block,
    /// Unique virtual objects passed into the callee as inputs; `block` takes
    /// a `(bits, owner)` pair of parameters for each entry in order.
    shared_virtuals: Vec<(u32, VirtualObject)>,
}

#[derive(Clone, Copy)]
struct FrameEntry<'a> {
    input_ptr: Option<Value>,
    inputs: &'a [Pair],
    depth: Value,
    returns: Block,
    callers: &'a [&'a Snapshot],
    caller_exit: Option<&'a CallerExit>,
    construct_miss: Option<Block>,
    staged_init: Option<(&'a FxHashMap<u32, usize>, &'a [Slot])>,
    staged_deferred: Option<(u32, usize, usize, &'a DeferredField)>,
    /// The caller's facts about each input, for an inlined call.
    input_facts: &'a [Option<ReceiverFacts>],
    /// Static value types known about each input, for an inlined call.
    input_types: &'a [KnownType],
    /// Scalar-replaced virtual objects passed as inputs to an inlined call.
    input_virtuals: &'a [Option<VirtualObject>],
    /// Constant objects passed as inputs to an inlined call.
    input_const_objects: &'a [Option<JsObject>],
    /// Canonical alias IDs passed from the caller for each input (0 if none).
    input_aliases: &'a [u32],
    /// Caller-owned virtual object populated directly by a virtual-returning callee.
    return_virtual: Option<&'a VirtualObject>,
    /// When `Some(mutated)`, the caller allows this inlined frame to return an
    /// unrooted transient shared/indexed load for any property not in `mutated`.
    return_transient: Option<&'a WrittenProperties>,
    /// Whether this frame was entered as a `[[Construct]]` call.
    is_construct: bool,
}

impl Frame<'_> {
    fn virtual_of(&self, class: u32) -> Option<&VirtualObject> {
        (class != 0).then(|| self.virtuals.get(&class)).flatten()
    }

    fn virtual_args_of(&self, class: u32) -> Option<VirtualArguments> {
        (class != 0)
            .then(|| self.virtual_args.get(&class).copied())
            .flatten()
    }

    fn snapshot_location(&self, class: u32, concrete: impl FnOnce() -> Pair) -> SnapshotValue {
        if let Some(vobj) = self.virtual_of(class) {
            vobj.to_snapshot_value()
        } else if let Some(vargs) = self.virtual_args_of(class) {
            SnapshotValue::VirtualArguments(vargs.id, vargs.mapped)
        } else {
            SnapshotValue::Concrete(concrete())
        }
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
            (live & (1_u64 << index) != 0)
                .then(|| self.snapshot_location(class_state[index], || slot.get_pair(builder)))
        }));
        state.extend((0..operands).map(|slot| {
            Some(
                self.snapshot_location(class_state[MAX_REGISTERS + slot], || {
                    self.operands[slot].get(builder)
                }),
            )
        }));
        state.push(Some(
            self.snapshot_location(class_state[ACCUMULATOR_LOCATION], || {
                self.accumulator.get(builder)
            }),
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

struct MethodDispatch<'a> {
    selector: Variable,
    targets: &'a [Call],
    elided: Vec<Option<(u64, usize)>>,
    all_paths_selected: Cell<bool>,
    arm_shapes: Vec<Option<usize>>,
    load_epoch: Cell<Option<u32>>,
    verified_ordinary_writes: Cell<bool>,
}

impl MethodDispatch<'_> {
    fn has_elided(&self) -> bool {
        self.elided.iter().any(Option::is_some)
    }

    fn elided_target(&self, index: usize, entry_bits: u64) -> bool {
        self.elided
            .get(index)
            .copied()
            .flatten()
            .is_some_and(|(bits, _)| bits == entry_bits)
    }
}

#[derive(Clone)]
struct SnapshotVirtual {
    id: u32,
    template_ptr: usize,
    fields: Rc<[Slot]>,
    deferred: Option<DeferredField>,
    states: Option<(Variable, usize)>,
}

#[derive(Clone)]
enum SnapshotValue {
    Concrete(Pair),
    Virtual(Box<SnapshotVirtual>),
    VirtualArguments(u32, bool),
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

#[derive(Clone, Copy)]
#[allow(variant_size_differences)]
enum CallClobber<'a> {
    Full,
    SelfShapePreserving,
    TargetShapePreserving(&'a ShapeTarget),
}

type ConstInstanceOfCacheEntry = (usize, usize, Option<(Variable, u64)>);

#[allow(
    clippy::struct_excessive_bools,
    reason = "emitter flags are independent compilation properties"
)]
struct Emitter<'a, 'b> {
    builder: &'a mut FunctionBuilder<'b>,
    signatures: Signatures,
    activation: Value,
    context: Value,
    objects: Value,
    self_func: Option<FuncRef>,
    /// Heap-pinned address of `Tier::const_gen` for cross-call cache validation.
    const_gen_addr: usize,
    /// Heap-pinned address of `Dependencies::const_mask_cache`, or `0` if unused.
    const_mask_cache_addr: usize,
    /// Subset of `const_global_valid_mask` bits safe to persist in `ConstMaskCache`.
    const_global_cacheable_mask: u64,
    /// Subset of `inherited_valid_mask` bits safe to persist in `ConstMaskCache`.
    inherited_cacheable_mask: u64,
    /// Non-zero once any const-global, inherited, or `instanceof` mask bit was
    /// verified during this call and should be flushed into `ConstMaskCache`.
    const_mask_dirty: Option<Variable>,
    /// `Tier::const_gen` observed when the current local masks were loaded.
    const_mask_entry_gen: Option<Variable>,
    /// `SharedShape` pointers read by any `ConstMaskCache` in this tier (including
    /// this artifact); speculative stores to these shapes bump `const_gen`.
    const_shared_shapes: FxHashSet<usize>,
    /// Disjoint `SharedShape` pointers written by speculative stores in this
    /// artifact without bumping `const_gen`.
    spec_written_shapes: Vec<usize>,
    /// `(object_addr, slot_index)` pairs depended on by any `ConstMaskCache` in
    /// this tier; fast-path `store_global` to these slots bumps `const_gen`.
    const_global_slots: FxHashSet<(usize, u32)>,
    /// Disjoint `(object_addr, slot_index)` pairs written by fast-path `store_global`
    /// in this artifact without bumping `const_gen`.
    spec_written_global_slots: Vec<(usize, u32)>,
    /// True while emitting blocks inside a cold path so helper-created blocks stay cold.
    cold: bool,
    dependencies: Dependencies,
    profiling: bool,
    reclaims_roots: bool,
    self_recursive: bool,
    self_materializes: bool,
    self_preserves_shapes: bool,
    self_written_globals: WrittenGlobals,
    self_written_properties: WrittenProperties,
    self_written_captured: WrittenProperties,
    self_return_type: KnownType,
    /// `(code_debug_id, pc)` IC sites that repeatedly missed speculative
    /// fast paths and should emit full slow-path fallbacks instead of deopting.
    ic_fallback_sites: FxHashSet<(u64, u32)>,
    /// False once a large host has experienced an IC deopt and disabled
    /// speculative IC deopts across both itself and its inlined callees.
    allow_speculate_ic: bool,
    /// Incremented on every `clobber()` call so method dispatch can verify
    /// no shape-changing operation occurred between property load and call.
    clobber_epoch: u32,
    type_names: usize,
    /// Every receiver fact variable of the frames being emitted.
    facts: Vec<Variable>,
    /// Every cached captured-slot pointer variable of the frames being emitted.
    captured_slots: Vec<Variable>,
    /// Active lazy outer captured batch base variables `(base_var, cache_addr, slots_addr, callee_bits)`.
    captured_batch_vars: Vec<(Variable, usize, usize, Value)>,
    /// Root realm global poison flag address already checked in the prologue
    /// (nonzero only when `!self_materializes` and at least one frame needs a
    /// binding-environment guard).
    root_global_poison_addr: usize,
    /// The storage address of each verified fixed holder, or zero.
    holders: FxHashMap<HolderKey, Variable>,
    /// Primary mutable global holder whose verified storage address is cached
    /// across calls in `ConstMaskCache::primary_holder_data`.
    primary_holder: Option<(HolderKey, Variable)>,
    /// Cached values loaded from fixed global slots, invalidated on clobber/writes/compaction.
    global_values: FxHashMap<GlobalValueKey, GlobalValueCache>,
    /// Single 64-bit SSA bitmask tracking verified constant global and constant-object
    /// slots, replacing 3 per-global SSA variables (`valid`, `bits`, `owner`) with 1 bit.
    const_global_valid_mask: Option<Variable>,
    /// Maps `(holder_key, slot_index)` to its single-bit mask in `const_global_valid_mask`.
    const_global_bits: FxHashMap<GlobalValueKey, u64>,
    /// Bitmask of all `const_global_bits` entries whose holder uses `Shape::JIT_SHARED_TAG`.
    const_global_shared_mask: u64,
    /// Bitmask of shared-shape `const_global_bits` entries keyed by `(shape_identity, slot_index)`.
    const_global_shared_by_slot: FxHashMap<(usize, u32), u64>,
    /// Bitmask of `const_global_bits` entries keyed by `(holder_object_addr, slot_index)`.
    const_global_by_object_slot: FxHashMap<(usize, u32), u64>,
    /// Single 64-bit SSA bitmask tracking verified inherited prototype slots
    /// (chain + holder shape + slot value match), invalidated on clobber/writes.
    inherited_valid_mask: Option<Variable>,
    /// Maps `(holder_key, slot_index, expected_bits)` to its single-bit mask in `inherited_valid_mask`.
    inherited_values: FxHashMap<InheritedValueKey, u64>,
    /// Bitmask of all `inherited_values` entries whose holder uses `Shape::JIT_SHARED_TAG`.
    inherited_shared_mask: u64,
    /// Bitmask of shared-shape `inherited_values` entries keyed by `(shape_identity, slot_index)`.
    inherited_shared_by_slot: FxHashMap<(usize, u32), u64>,
    /// Bitmask of `inherited_values` entries keyed by `(holder_object_addr, slot_index)`.
    inherited_by_object_slot: FxHashMap<(usize, u32), u64>,
    /// Bitmask of `inherited_values` entries keyed by property name.
    inherited_by_name: FxHashMap<JsString, u64>,
    /// Cached SSA flag indicating `Array.prototype` and `Object.prototype` have valid
    /// prototype chains and empty indexed properties for `(chain_valid_ptr, array_proto_ptr, object_proto_ptr)`.
    array_proto_clean: Option<((usize, usize, usize), Variable)>,
    /// Cached SSA 64-bit validity mask for `InstanceOf` RHS constructor shape,
    /// layout version, and `prototype` slot verification.
    instanceof_valid_mask: Option<Variable>,
    /// Next bit index (0..64) in `instanceof_valid_mask`.
    next_instanceof_bit: u8,
    /// Shared `InstanceOfCache` pointers and `instanceof_valid_mask` bits keyed by compile-time
    /// constant RHS constructor `JsValue` bits.
    const_instanceof_caches: FxHashMap<u64, ConstInstanceOfCacheEntry>,
    /// Global or constant-object `(object, slot_index)` pairs known to be mutated.
    skip_const_globals: FxHashSet<(usize, u32)>,
    /// Named properties directly written by `Step::Store` in this function or inlined callees.
    self_stored_names: FxHashSet<JsString>,
    /// Constant non-global object addresses already pinned in `dependencies.global_values`.
    pinned_const_objects: FxHashSet<usize>,
    /// Values that are never zero: verified shapes and storage addresses.
    nonzero: Vec<Value>,
    /// Monotonic identity counter for scalar-replaced virtual objects.
    next_virtual_id: u32,
    /// Monotonic canonical alias ID counter shared across inlined frames for `slot_cache`.
    next_alias: u32,
    /// Single reusable stack slot for `SavedFrame` records during exit capture.
    saved_frame_slot: Option<StackSlot>,
    /// Single reusable stack slot for spilling inlined frame inputs on exit.
    exit_inputs_slot: Option<StackSlot>,
    /// Reusable scratch stack slots for materializing virtual objects on cold deopt exits,
    /// keyed by field count.
    exit_virtual_slots: FxHashMap<usize, StackSlot>,
    /// Straight-line / single-predecessor property value cache for the current
    /// frame, keyed by `(receiver_alias, property_name)`.
    slot_cache: FxHashMap<(u32, JsString), CachedSlot>,
    /// Intersected `slot_cache` entries (keyed by `(receiver_alias, property_name)`)
    /// observed across all `Step::Return` paths of a single-arm inlined callee.
    return_slot_cache: ReturnMerge<FxHashMap<(u32, JsString), CachedSlot>>,
    /// Requests the next `Emitter::function` invocation to collect `return_slot_cache`.
    collect_next_return_slot_cache: bool,
    /// Exported `return_slot_cache` from the most recent `Emitter::function` call.
    last_return_slot_cache: Option<FxHashMap<(u32, JsString), CachedSlot>>,
    /// Tracks which property keys / indexed slots may have been mutated in the
    /// current frame or an inlined callee.
    slot_cache_mutated: SlotCacheMutation,
    /// Whether any operation in the current frame (or an inlined callee) may
    /// have allocated on the GC heap.
    slot_cache_allocated: bool,
    /// Compile-time bits known to already be set in `const_global_valid_mask` /
    /// `inherited_valid_mask` on the current CFG path.
    known_valid_masks: KnownValidMasks,
    /// Intersected `known_valid_masks` observed across all `Step::Return` paths
    /// of the current `Emitter::function` invocation.
    return_known_masks: ReturnMerge<KnownValidMasks>,
    /// Exported `return_known_masks` from the most recent `Emitter::function` call.
    last_return_known_masks: Option<KnownValidMasks>,
}

/// Tracks merged return-path state across all `Step::Return` exits of a frame.
#[derive(Default)]
enum ReturnMerge<T> {
    #[default]
    Disabled,
    Unvisited,
    Value(T),
}

impl<T> ReturnMerge<T> {
    fn into_value(self) -> Option<T> {
        match self {
            Self::Value(value) => Some(value),
            Self::Disabled | Self::Unvisited => None,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct KnownValidMasks {
    const_global: u64,
    inherited: u64,
    instanceof: u64,
}

impl KnownValidMasks {
    const ALL: Self = Self {
        const_global: u64::MAX,
        inherited: u64::MAX,
        instanceof: u64::MAX,
    };

    fn intersect(self, other: Self) -> Self {
        Self {
            const_global: self.const_global & other.const_global,
            inherited: self.inherited & other.inherited,
            instanceof: self.instanceof & other.instanceof,
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            const_global: self.const_global | other.const_global,
            inherited: self.inherited | other.inherited,
            instanceof: self.instanceof | other.instanceof,
        }
    }

    fn subtract(self, clobbered: Self) -> Self {
        Self {
            const_global: self.const_global & !clobbered.const_global,
            inherited: self.inherited & !clobbered.inherited,
            instanceof: self.instanceof & !clobbered.instanceof,
        }
    }
}

#[derive(Default)]
enum SlotCacheMutation {
    #[default]
    None,
    Partial {
        keys: FxHashSet<JsString>,
        index_or_length: bool,
    },
    All,
}

impl SlotCacheMutation {
    const MAX_TRACKED_KEYS: usize = 16;

    fn record_all(&mut self) {
        *self = Self::All;
    }

    fn record_key(&mut self, key: &JsString) {
        let is_len = *key == StaticJsStrings::LENGTH;
        match self {
            Self::All => {}
            Self::None => {
                let mut keys = FxHashSet::default();
                keys.insert(key.clone());
                *self = Self::Partial {
                    keys,
                    index_or_length: is_len,
                };
            }
            Self::Partial {
                keys,
                index_or_length,
            } => {
                *index_or_length |= is_len;
                keys.insert(key.clone());
                if keys.len() > Self::MAX_TRACKED_KEYS {
                    *self = Self::All;
                }
            }
        }
    }

    fn record_index_or_length(&mut self) {
        match self {
            Self::All => {}
            Self::None => {
                *self = Self::Partial {
                    keys: FxHashSet::default(),
                    index_or_length: true,
                };
            }
            Self::Partial {
                index_or_length, ..
            } => {
                *index_or_length = true;
            }
        }
    }

    fn record_written_properties(&mut self, written: &WrittenProperties) {
        match written {
            WrittenProperties::All => self.record_all(),
            WrittenProperties::Names(names) => {
                for name in names {
                    self.record_key(name);
                }
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        match other {
            Self::None => {}
            Self::All => *self = Self::All,
            Self::Partial {
                keys: other_keys,
                index_or_length: other_idx,
            } => match self {
                Self::All => {}
                Self::None => {
                    *self = Self::Partial {
                        keys: other_keys.clone(),
                        index_or_length: *other_idx,
                    };
                }
                Self::Partial {
                    keys,
                    index_or_length,
                } => {
                    *index_or_length |= *other_idx;
                    keys.extend(other_keys.iter().cloned());
                    if keys.len() > Self::MAX_TRACKED_KEYS {
                        *self = Self::All;
                    }
                }
            },
        }
    }

    fn apply_to(&self, cache: &mut FxHashMap<(u32, JsString), CachedSlot>, allocated: bool) {
        match self {
            Self::All => cache.clear(),
            Self::None => {
                if allocated {
                    cache.retain(|_, entry| entry.kind == SlotCacheKind::Rooted || entry.non_owning);
                }
            }
            Self::Partial {
                keys,
                index_or_length,
            } => {
                cache.retain(|(_, entry_name), entry| {
                    (entry.kind == SlotCacheKind::Rooted || entry.non_owning)
                        && !keys.contains(entry_name)
                        && (!*index_or_length || !entry.is_index_or_length)
                });
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotCacheKind {
    /// Fully rooted `Pair` (or non-owning primitive): valid for any load and across GC allocations.
    Rooted,
    /// Transient pointer into a shared-shape object's storage: valid for `transient || transient_shared` loads.
    TransientShared,
    /// Transient pointer into any object's storage: valid only for `transient` loads.
    Transient,
}

impl SlotCacheKind {
    fn weaken(self, other: Self) -> Self {
        match (self, other) {
            (Self::Rooted, Self::Rooted) => Self::Rooted,
            (Self::Transient, _) | (_, Self::Transient) => Self::Transient,
            _ => Self::TransientShared,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WriteSrcKind {
    Any,
    NonOwning,
    Object,
}

impl WriteSrcKind {
    fn from_reg_type(ty: KnownType) -> Self {
        if ty.is_non_owning() {
            Self::NonOwning
        } else if ty.is_object() {
            Self::Object
        } else {
            Self::Any
        }
    }
}

#[derive(Clone, Copy)]
struct CachedSlot {
    value: Pair,
    kind: SlotCacheKind,
    is_index_or_length: bool,
    source_facts: Option<ReceiverFacts>,
    /// True if the slot currently holds a non-owning primitive (int32/f64/bool/null/undefined).
    non_owning: bool,
    /// Canonical cross-frame alias ID of the loaded/stored value (or 0).
    dst_alias: u32,
}

fn transient_check_name<'a>(name: &'a JsString, length_name: &'a JsString) -> &'a JsString {
    if matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_)) {
        length_name
    } else {
        name
    }
}

/// Identifies inlined `Step::Call` sites in `function` whose return value dies
/// without crossing any GC allocation, loop backedge, or shape-changing op,
/// returning for each eligible call PC the set of properties mutated while its
/// return value is live. An inlined callee may then elide `retain_slot` on a
/// returned shared/indexed load whose property is not in that mutated set.
#[allow(clippy::too_many_arguments)]
fn compute_frame_return_transient_calls(
    function: &Function,
    selected: &Selected,
    classes: &ValueClasses,
    virtuals: &FxHashMap<u32, VirtualObject>,
    return_transient: Option<&WrittenProperties>,
    ic_fallback_sites: &FxHashSet<(u64, u32)>,
    allow_speculate_ic: bool,
) -> FxHashMap<u32, WrittenProperties> {
    let ops = &function.plan.operations;
    let len = ops.len();
    let mut result = FxHashMap::default();
    if len == 0 {
        return result;
    }
    let ic_table = &function.code().ic;
    let length_name = StaticJsStrings::LENGTH;
    let mut seen = vec![(0_u64, 0_u64, false); len];
    let mut worklist = Vec::new();
    for start_idx in 0..len {
        let Step::Call(argc) = ops[start_idx].step else {
            continue;
        };
        let start_op = &ops[start_idx];
        if start_op.depth >= 64 || start_op.depth < argc + 2 {
            continue;
        }
        if selected.intrinsics.contains_key(&start_op.pc)
            || virtuals.contains_key(&classes.result(start_idx, 0))
        {
            continue;
        }
        let Some(site) = selected.calls.get(&start_op.pc) else {
            continue;
        };
        if site.boundary
            || site.targets.is_empty()
            || !site.targets.iter().all(|target| {
                matches!(
                    target,
                    Call::Inline(_, sub) if sub.preserves_shapes && !sub.materializes
                )
            })
        {
            continue;
        }
        let Ok(next_idx) = ops.binary_search_by_key(&start_op.next, |o| o.pc) else {
            continue;
        };
        let first = start_op.depth - argc - 2;
        let next_depth = ops[next_idx].depth;
        let initial_stack = if next_depth >= 64 {
            1_u64 << first
        } else {
            (1_u64 << first) & ((1_u64 << next_depth) - 1)
        };
        seen.fill((0, 0, false));
        worklist.clear();
        if initial_stack != 0 {
            seen[next_idx] = (0, initial_stack, false);
            worklist.push((next_idx, 0_u64, initial_stack, false));
        }
        let mut mutated = WrittenProperties::empty();
        let mut ok = true;
        while let Some((idx, mut reg_mask, mut stack_mask, mut acc)) = worklist.pop() {
            let op = &ops[idx];
            match op.step {
                Step::Primitive(Primitive::Move(move_dst, move_src)) => {
                    let dst_m = 1_u64 << u32::from(move_dst);
                    let src_m = 1_u64 << u32::from(move_src);
                    if reg_mask & src_m != 0 {
                        reg_mask |= dst_m;
                    } else {
                        reg_mask &= !dst_m;
                    }
                }
                Step::Push(src) => {
                    if op.depth >= 64 {
                        ok = false;
                        break;
                    }
                    let bit = 1_u64 << op.depth;
                    if reg_mask & (1_u64 << u32::from(src)) != 0 {
                        stack_mask |= bit;
                    } else {
                        stack_mask &= !bit;
                    }
                }
                Step::Pop(maybe_dst) => {
                    let Some(top) = op.depth.checked_sub(1) else {
                        ok = false;
                        break;
                    };
                    if top >= 64 {
                        ok = false;
                        break;
                    }
                    let bit = 1_u64 << top;
                    let popped = stack_mask & bit != 0;
                    stack_mask &= !bit;
                    if let Some(dst) = maybe_dst {
                        let dst_m = 1_u64 << u32::from(dst);
                        if popped {
                            reg_mask |= dst_m;
                        } else {
                            reg_mask &= !dst_m;
                        }
                    }
                }
                Step::Accumulator(src) => {
                    acc = reg_mask & (1_u64 << u32::from(src)) != 0;
                }
                Step::FromAccumulator(dst) => {
                    let dst_m = 1_u64 << u32::from(dst);
                    if acc {
                        reg_mask |= dst_m;
                    } else {
                        reg_mask &= !dst_m;
                    }
                }
                Step::Call(c_argc) => {
                    if op.depth >= 64 || op.depth < c_argc + 2 {
                        ok = false;
                        break;
                    }
                    let c_first = op.depth - c_argc - 2;
                    let pop_mask = ((1_u64 << (c_argc + 2)) - 1) << c_first;
                    let arg_tracked = stack_mask & pop_mask != 0;
                    if let Some((_, kind)) = selected.intrinsics.get(&op.pc) {
                        if matches!(kind, Intrinsic::ArrayPush | Intrinsic::ArrayPop) {
                            let next_live = ops
                                .binary_search_by_key(&op.next, |o| o.pc)
                                .ok()
                                .map_or(u64::MAX, |n| ops[n].live);
                            if !acc && (stack_mask & !pop_mask) == 0 && (reg_mask & next_live) == 0
                            {
                                continue;
                            }
                            mutated.insert(&length_name);
                            stack_mask &= !pop_mask;
                            acc = false;
                        } else if !matches!(kind, Intrinsic::String) {
                            stack_mask &= !pop_mask;
                            acc = false;
                        } else {
                            ok = false;
                            break;
                        }
                    } else if let Some(inner) = selected.calls.get(&op.pc)
                        && !inner.boundary
                        && !inner.targets.is_empty()
                        && inner.targets.iter().all(|target| {
                            matches!(
                                target,
                                Call::Inline(_, sub)
                                    if sub.preserves_shapes
                                        && !sub.materializes
                                        && !sub.may_allocate_gc
                            )
                        })
                    {
                        for target in &inner.targets {
                            if let Call::Inline(_, sub) = target {
                                mutated.union_with(&sub.written_properties);
                            }
                        }
                        stack_mask &= !pop_mask;
                        if arg_tracked {
                            stack_mask |= 1_u64 << c_first;
                        }
                        acc = false;
                    } else {
                        ok = false;
                        break;
                    }
                }
                Step::Store(obj, val, store_index) => {
                    if virtuals.contains_key(&classes.register(idx, obj)) {
                        if (reg_mask & (1_u64 << u32::from(val))) != 0 {
                            ok = false;
                            break;
                        }
                        reg_mask &= !op.writes;
                    } else {
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if !acc && stack_mask == 0 && (reg_mask & next_live) == 0 {
                            continue;
                        }
                        if allow_speculate_ic
                            && is_speculative_store_ic(
                                ic_fallback_sites,
                                function,
                                op.pc,
                                store_index,
                            )
                        {
                            mutated.insert(&ic_table[store_index].name);
                            reg_mask &= !op.writes;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                Step::StoreIndexed(..) => {
                    let next_live = ops
                        .binary_search_by_key(&op.next, |o| o.pc)
                        .ok()
                        .map_or(u64::MAX, |n| ops[n].live);
                    if !acc && stack_mask == 0 && (reg_mask & next_live) == 0 {
                        continue;
                    }
                    mutated.insert(&length_name);
                    reg_mask &= !op.writes;
                }
                Step::Return => {
                    if acc {
                        if let Some(parent_mutated) = return_transient {
                            mutated.union_with(parent_mutated);
                            continue;
                        }
                        ok = false;
                        break;
                    }
                    continue;
                }
                Step::StoreGlobal(..)
                | Step::StoreCaptured(..)
                | Step::StoreCapturedGlobal(..)
                | Step::CaptureGlobalLocator(..)
                | Step::CaptureCapturedLocator(..)
                | Step::Load(_, _, _)
                | Step::Length(_, _, _)
                | Step::LoadIndexed(_, _, _)
                | Step::Global(_, _, _)
                | Step::Captured(_, _)
                | Step::Literal(_, _)
                | Step::This(_)
                | Step::Argument(_, _)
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
                | Step::Jump => {
                    reg_mask &= !op.writes;
                }
                _ => {
                    ok = false;
                    break;
                }
            }
            if reg_mask == 0 && stack_mask == 0 && !acc {
                continue;
            }
            if let Some(target_pc) = op.target {
                if target_pc <= op.pc {
                    ok = false;
                    break;
                }
                if let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc) {
                    let t_depth = ops[t_idx].depth;
                    let t_stack_mask = if t_depth >= 64 {
                        stack_mask
                    } else {
                        stack_mask & ((1_u64 << t_depth) - 1)
                    };
                    let next_reg = reg_mask & ops[t_idx].live;
                    let (sr, ss, sa) = &mut seen[t_idx];
                    if (next_reg & !*sr) != 0 || (t_stack_mask & !*ss) != 0 || (acc && !*sa) {
                        *sr |= next_reg;
                        *ss |= t_stack_mask;
                        *sa |= acc;
                        worklist.push((t_idx, *sr, *ss, *sa));
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if op.step.falls_through() {
                if let Ok(n_idx) = ops.binary_search_by_key(&op.next, |o| o.pc) {
                    let n_depth = ops[n_idx].depth;
                    let n_stack_mask = if n_depth >= 64 {
                        stack_mask
                    } else {
                        stack_mask & ((1_u64 << n_depth) - 1)
                    };
                    let next_reg = reg_mask & ops[n_idx].live;
                    let (sr, ss, sa) = &mut seen[n_idx];
                    if (next_reg & !*sr) != 0 || (n_stack_mask & !*ss) != 0 || (acc && !*sa) {
                        *sr |= next_reg;
                        *ss |= n_stack_mask;
                        *sa |= acc;
                        worklist.push((n_idx, *sr, *ss, *sa));
                    }
                } else {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            result.insert(start_op.pc, mutated);
        }
    }
    result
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
            Step::Return => return loc == Loc::Acc,
            _ => return false,
        }
    }
    false
}

/// Identifies `Step::Load` / `Step::LoadIndexed` / outer `Step::Captured` PCs
/// in `function` whose slot pointer stays valid across pure constructs,
/// disjoint speculative stores, array mutations, and shape-preserving calls.
#[allow(clippy::too_many_arguments)]
fn compute_frame_transient_shared_loads(
    function: &Function,
    selected: &Selected,
    classes: &ValueClasses,
    types: &ValueTypes,
    virtuals: &FxHashMap<u32, VirtualObject>,
    virtual_constructs: &FxHashMap<u32, usize>,
    virtual_edges: &FxHashMap<(usize, u32), Vec<VirtualEdgeAction>>,
    input_virtuals: &[Option<VirtualObject>],
    return_virtual: Option<&VirtualObject>,
    return_transient: Option<&WrittenProperties>,
    return_transient_calls: &FxHashMap<u32, WrittenProperties>,
    self_preserves_shapes: bool,
    self_materializes: bool,
    self_written_globals: &WrittenGlobals,
    self_written_properties: &WrittenProperties,
    self_written_captured: &WrittenProperties,
    self_tail_call_pcs: &FxHashSet<u32>,
    ic_fallback_sites: &FxHashSet<(u64, u32)>,
    allow_speculate_ic: bool,
    skip_const_globals: &FxHashSet<(usize, u32)>,
) -> FxHashSet<u32> {
    #[derive(Clone, Copy)]
    enum TransientKind<'a> {
        Property(&'a JsString),
        Captured(&'a JsString),
        Global((usize, u32), &'a JsString),
    }

    let ops = &function.plan.operations;
    let len = ops.len();
    if len == 0 {
        return FxHashSet::default();
    }
    let code = function.code();
    let frame_preserves_shapes = selected.preserves_shapes;
    let length_name = StaticJsStrings::LENGTH;
    let is_const_global = |cache: usize| -> bool {
        let is_self_written = |obj: usize, idx: u32| {
            matches!(
                self_written_globals,
                WrittenGlobals::Slots(slots) if slots.contains(&(obj, idx))
            )
        };
        if let Some((access, _)) = function.global_primitive_const(cache)
            && !skip_const_globals.contains(&(access.object, access.field.index))
            && !is_self_written(access.object, access.field.index)
        {
            return true;
        }
        if let Some((access, Some(_))) = function.global_slot_with_snapshot(cache)
            && !skip_const_globals.contains(&(access.object, access.field.index))
            && !is_self_written(access.object, access.field.index)
        {
            return true;
        }
        false
    };
    // Collect virtual object IDs whose fields may be read back without first
    // materializing (via `Step::Load`, passing as a virtual input to an inlined
    // call, returning via `return_virtual`, or copying into another read virtual
    // on a CFG edge). A transient shared load may only be stored into a non-read
    // virtual when `can_cross_backedge` holds, ensuring its owner stays alive
    // and unmutated until any later materialization clones every field.
    let mut virtual_read_ids: FxHashSet<u32> = FxHashSet::default();
    for vobj in input_virtuals.iter().flatten() {
        virtual_read_ids.insert(vobj.id);
    }
    if let Some(vobj) = return_virtual {
        virtual_read_ids.insert(vobj.id);
    }
    if !virtuals.is_empty() {
        for (idx, op) in ops.iter().enumerate() {
            match op.step {
                Step::Load(_, src, _) => {
                    if let Some(vobj) = virtuals.get(&classes.register(idx, src)) {
                        virtual_read_ids.insert(vobj.id);
                    }
                }
                Step::Call(argc) => {
                    let can_virtual_input_call = selected.calls.get(&op.pc).is_some_and(|site| {
                        !site.boundary
                            && site.fn_call.is_none()
                            && !site.targets.is_empty()
                            && site.targets.iter().all(|t| matches!(t, Call::Inline(..)))
                    });
                    if can_virtual_input_call && op.depth >= argc + 2 {
                        let first = op.depth - argc - 2;
                        for slot in first..op.depth {
                            if let Some(vobj) = virtuals.get(&classes.operand(idx, slot)) {
                                virtual_read_ids.insert(vobj.id);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for actions in virtual_edges.values() {
                for action in actions {
                    if let &VirtualEdgeAction::Copy { src, dst } = action
                        && let Some(dst_vobj) = virtuals.get(&dst)
                        && virtual_read_ids.contains(&dst_vobj.id)
                        && let Some(src_vobj) = virtuals.get(&src)
                        && virtual_read_ids.insert(src_vobj.id)
                    {
                        changed = true;
                    }
                }
            }
        }
    }
    let ic_table = &code.ic;
    let mut seen = vec![(0_u64, 0_u64, false); len];
    let mut worklist = Vec::new();
    let mut check_transient = |start_idx: usize,
                               dst: u32,
                               kind: TransientKind<'_>,
                               can_cross_gc: bool,
                               rooted_across_backedge: bool,
                               stable_across_frame: bool,
                               can_cross_backedge: bool|
     -> bool {
        let Ok(next_idx) = ops.binary_search_by_key(&ops[start_idx].next, |o| o.pc) else {
            return false;
        };
        seen.fill((0, 0, false));
        worklist.clear();
        let initial_reg = (1_u64 << dst) & ops[next_idx].live;
        if initial_reg != 0 {
            seen[next_idx] = (initial_reg, 0, false);
            worklist.push((next_idx, initial_reg, 0_u64, false));
        }
        let mut transient = true;
        while let Some((idx, mut reg_mask, mut stack_mask, mut acc)) = worklist.pop() {
            let op = &ops[idx];
            match op.step {
                Step::Primitive(Primitive::Move(move_dst, move_src)) => {
                    let dst_m = 1_u64 << u32::from(move_dst);
                    let src_m = 1_u64 << u32::from(move_src);
                    if reg_mask & src_m != 0 {
                        reg_mask |= dst_m;
                    } else {
                        reg_mask &= !dst_m;
                    }
                }
                Step::Push(src) => {
                    if op.depth >= 64 {
                        transient = false;
                        break;
                    }
                    let bit = 1_u64 << op.depth;
                    if reg_mask & (1_u64 << u32::from(src)) != 0 {
                        stack_mask |= bit;
                    } else {
                        stack_mask &= !bit;
                    }
                }
                Step::Pop(maybe_dst) => {
                    let Some(top) = op.depth.checked_sub(1) else {
                        transient = false;
                        break;
                    };
                    if top >= 64 {
                        transient = false;
                        break;
                    }
                    let bit = 1_u64 << top;
                    let popped = stack_mask & bit != 0;
                    stack_mask &= !bit;
                    if let Some(dst) = maybe_dst {
                        let dst_m = 1_u64 << u32::from(dst);
                        if popped {
                            reg_mask |= dst_m;
                        } else {
                            reg_mask &= !dst_m;
                        }
                    }
                }
                Step::Accumulator(src) => {
                    acc = reg_mask & (1_u64 << u32::from(src)) != 0;
                }
                Step::FromAccumulator(dst) => {
                    let dst_m = 1_u64 << u32::from(dst);
                    if acc {
                        reg_mask |= dst_m;
                    } else {
                        reg_mask &= !dst_m;
                    }
                }
                Step::Call(argc) => {
                    if !selected.intrinsics.contains_key(&op.pc)
                        && !selected.calls.contains_key(&op.pc)
                        && !selected.boundary_calls.contains(&op.pc)
                    {
                        // Unreached call site always deopts directly to `miss`.
                        continue;
                    }
                    if op.depth >= 64 || op.depth < argc + 2 {
                        transient = false;
                        break;
                    }
                    let first = op.depth - argc - 2;
                    let pop_mask = ((1_u64 << (argc + 2)) - 1) << first;
                    let result_may_alias = if let Some((_, intr)) = selected.intrinsics.get(&op.pc)
                    {
                        if matches!(intr, Intrinsic::ArrayPush | Intrinsic::ArrayPop) {
                            if matches!(kind, TransientKind::Property(n) if n == &length_name) {
                                let next_live = ops
                                    .binary_search_by_key(&op.next, |o| o.pc)
                                    .ok()
                                    .map_or(u64::MAX, |n| ops[n].live);
                                if !acc
                                    && (stack_mask & !pop_mask) == 0
                                    && (reg_mask & next_live) == 0
                                {
                                    continue;
                                }
                                transient = false;
                                break;
                            }
                            false
                        } else if matches!(intr, Intrinsic::String) {
                            if !can_cross_gc {
                                transient = false;
                                break;
                            }
                            true
                        } else {
                            false
                        }
                    } else if let Some(site) = selected.calls.get(&op.pc)
                        && !site.boundary
                        && !site.targets.is_empty()
                        && site.targets.iter().all(|target| match target {
                            Call::Inline(_, sub) => {
                                sub.preserves_shapes
                                    && !sub.materializes
                                    && (can_cross_gc || !sub.may_allocate_gc)
                                    && match kind {
                                        TransientKind::Captured(name) => {
                                            !sub.written_captured.contains(name)
                                        }
                                        TransientKind::Property(name) => {
                                            !sub.written_properties.contains(name)
                                        }
                                        TransientKind::Global(slot, name) => {
                                            !sub.written_globals.contains(slot)
                                                && !sub.written_properties.contains(name)
                                        }
                                    }
                            }
                            Call::SelfRecursive(_) => {
                                can_cross_gc
                                    && self_preserves_shapes
                                    && !self_materializes
                                    && match kind {
                                        TransientKind::Captured(name) => {
                                            !self_written_captured.contains(name)
                                        }
                                        TransientKind::Property(name) => {
                                            !self_written_properties.contains(name)
                                        }
                                        TransientKind::Global(slot, name) => {
                                            !self_written_globals.contains(slot)
                                                && !self_written_properties.contains(name)
                                        }
                                    }
                            }
                            Call::Native(_, _, materializes, shape_target) => {
                                can_cross_gc
                                    && !materializes
                                    && shape_target.as_ref().is_some_and(|st| match kind {
                                        TransientKind::Captured(name) => {
                                            !st.written_captured.contains(name)
                                        }
                                        TransientKind::Property(name) => {
                                            !st.written_properties.contains(name)
                                        }
                                        TransientKind::Global(slot, name) => {
                                            !st.written_globals.contains(slot)
                                                && !st.written_properties.contains(name)
                                        }
                                    })
                            }
                            Call::NativeVmFrame(..) => false,
                        })
                    {
                        !types.call_result(op.pc).is_non_owning()
                    } else {
                        transient = false;
                        break;
                    };
                    let arg_mask = if selected
                        .calls
                        .get(&op.pc)
                        .is_some_and(|site| site.fn_call.is_some())
                    {
                        pop_mask & !((1_u64 << first) | (1_u64 << (first + 1)))
                    } else {
                        pop_mask & !(1_u64 << (first + 1))
                    };
                    let arg_tracked = stack_mask & arg_mask != 0;
                    if arg_tracked && self_tail_call_pcs.contains(&op.pc) {
                        transient = false;
                        break;
                    }
                    stack_mask &= !pop_mask;
                    if arg_tracked && result_may_alias {
                        stack_mask |= 1_u64 << first;
                    }
                    acc = false;
                }
                Step::Construct(argc) => {
                    if !selected.constructs.contains_key(&op.pc)
                        && !selected.boundary_calls.contains(&op.pc)
                    {
                        // Unreached construct site always deopts directly to `miss`.
                        continue;
                    }
                    if !can_cross_gc
                        || op.depth >= 64
                        || op.depth < argc + 2
                        || selected.boundary_calls.contains(&op.pc)
                    {
                        transient = false;
                        break;
                    }
                    let pure = match selected.constructs.get(&op.pc) {
                        Some(ConstructSite::Array { .. }) => true,
                        Some(ConstructSite::Ordinary(site)) => {
                            let returns_non_object = match &site.target {
                                Call::Inline(ctor_fn, _) | Call::Native(ctor_fn, ..) => ctor_fn
                                    .plan
                                    .final_shape_init
                                    .as_ref()
                                    .is_some_and(|init| init.returns_non_object),
                                _ => false,
                            };
                            site.pure
                                && (!site.returns_result || returns_non_object)
                                && match kind {
                                    TransientKind::Property(_) => true,
                                    TransientKind::Captured(name) => match &site.target {
                                        Call::Inline(_, ctor_sel) => {
                                            !ctor_sel.written_captured.contains(name)
                                        }
                                        Call::Native(_, _, _, Some(st)) => {
                                            !st.written_captured.contains(name)
                                        }
                                        Call::SelfRecursive(_) => {
                                            !self_written_captured.contains(name)
                                        }
                                        _ => false,
                                    },
                                    TransientKind::Global(slot, name) => match &site.target {
                                        Call::Inline(_, ctor_sel) => {
                                            !ctor_sel.written_globals.contains(slot)
                                                && !ctor_sel.written_properties_as_staged_ctor
                                                    .contains(name)
                                        }
                                        Call::Native(_, _, _, Some(st)) => {
                                            !st.written_globals.contains(slot)
                                                && !st.written_properties.contains(name)
                                        }
                                        Call::SelfRecursive(_) => {
                                            !self_written_globals.contains(slot)
                                                && !self_written_properties.contains(name)
                                        }
                                        _ => false,
                                    },
                                }
                        }
                        None => false,
                    };
                    if !pure {
                        transient = false;
                        break;
                    }
                    let first = op.depth - argc - 2;
                    let pop_mask = ((1_u64 << (argc + 2)) - 1) << first;
                    let arg_mask = pop_mask & !((1_u64 << first) | (1_u64 << (first + 1)));
                    if virtual_constructs.contains_key(&op.pc) && (stack_mask & arg_mask) != 0 {
                        let vclass = classes.result(idx, 0);
                        if !stable_across_frame
                            || virtuals
                                .get(&vclass)
                                .is_none_or(|vobj| virtual_read_ids.contains(&vobj.id))
                        {
                            transient = false;
                            break;
                        }
                    }
                    stack_mask &= !pop_mask;
                    acc = false;
                }
                Step::Store(obj, val, store_index) => {
                    if let Some(vobj) = virtuals.get(&classes.register(idx, obj)) {
                        if (reg_mask & (1_u64 << u32::from(val))) != 0
                            && (!stable_across_frame || virtual_read_ids.contains(&vobj.id))
                        {
                            transient = false;
                            break;
                        }
                        reg_mask &= !op.writes;
                    } else if allow_speculate_ic
                        && is_speculative_store_ic(ic_fallback_sites, function, op.pc, store_index)
                        && match kind {
                            TransientKind::Captured(_) => true,
                            TransientKind::Property(check_name) => {
                                transient_check_name(&ic_table[store_index].name, &length_name)
                                    != check_name
                            }
                            TransientKind::Global(_, global_name) => {
                                &ic_table[store_index].name != global_name
                            }
                        }
                    {
                        // A speculative own-slot store cannot change shapes,
                        // reallocate storage, invoke setters, or overwrite a
                        // captured binding or different property/global slot.
                        reg_mask &= !op.writes;
                    } else {
                        if acc || stack_mask != 0 {
                            transient = false;
                            break;
                        }
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if reg_mask & next_live != 0 {
                            transient = false;
                            break;
                        }
                        continue;
                    }
                }
                Step::StoreIndexed(..) => {
                    if matches!(kind, TransientKind::Property(n) if n == &length_name) {
                        if acc || stack_mask != 0 {
                            transient = false;
                            break;
                        }
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if reg_mask & next_live != 0 {
                            transient = false;
                            break;
                        }
                        continue;
                    }
                    reg_mask &= !op.writes;
                }
                Step::StoreCaptured(_, write_binding) => {
                    if matches!(kind, TransientKind::Captured(name) if code.bindings[write_binding].name() == name)
                    {
                        if acc || stack_mask != 0 {
                            transient = false;
                            break;
                        }
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if reg_mask & next_live != 0 {
                            transient = false;
                            break;
                        }
                        continue;
                    }
                    reg_mask &= !op.writes;
                }
                Step::StoreCapturedGlobal(_, BindingRef::Captured { binding_index }) => {
                    if matches!(kind, TransientKind::Captured(name) if code.bindings[binding_index as usize].name() == name)
                    {
                        if acc || stack_mask != 0 {
                            transient = false;
                            break;
                        }
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if reg_mask & next_live != 0 {
                            transient = false;
                            break;
                        }
                        continue;
                    }
                    reg_mask &= !op.writes;
                }
                Step::StoreGlobal(_, _, cache) => {
                    let may_clobber = match kind {
                        TransientKind::Property(_) => false,
                        TransientKind::Captured(_) => {
                            cache.is_none_or(|c| function.global_writable_slot(c).is_none())
                        }
                        TransientKind::Global(target_slot, _) => {
                            let spec_disjoint = allow_speculate_ic
                                && !ic_fallback_sites.contains(&(code.debug_id, op.pc))
                                && cache
                                    .and_then(|c| function.global_writable_slot(c))
                                    .is_some_and(|a| (a.object, a.field.index) != target_slot);
                            !spec_disjoint
                        }
                    };
                    if may_clobber {
                        if acc || stack_mask != 0 {
                            transient = false;
                            break;
                        }
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if reg_mask & next_live != 0 {
                            transient = false;
                            break;
                        }
                        continue;
                    }
                    reg_mask &= !op.writes;
                }
                Step::StoreCapturedGlobal(_, BindingRef::Global { ic_index }) => {
                    let may_clobber = match kind {
                        TransientKind::Property(_) => false,
                        TransientKind::Captured(_) => {
                            function.global_writable_slot(ic_index as usize).is_none()
                        }
                        TransientKind::Global(target_slot, _) => {
                            let spec_disjoint = allow_speculate_ic
                                && !ic_fallback_sites.contains(&(code.debug_id, op.pc))
                                && function
                                    .global_writable_slot(ic_index as usize)
                                    .is_some_and(|a| (a.object, a.field.index) != target_slot);
                            !spec_disjoint
                        }
                    };
                    if may_clobber {
                        if acc || stack_mask != 0 {
                            transient = false;
                            break;
                        }
                        let next_live = ops
                            .binary_search_by_key(&op.next, |o| o.pc)
                            .ok()
                            .map_or(u64::MAX, |n| ops[n].live);
                        if reg_mask & next_live != 0 {
                            transient = false;
                            break;
                        }
                        continue;
                    }
                    reg_mask &= !op.writes;
                }
                Step::EmptyObject(_)
                | Step::NewArray(_)
                | Step::NewI32Array(..)
                | Step::Concat3(..) => {
                    if !can_cross_gc {
                        transient = false;
                        break;
                    }
                    reg_mask &= !op.writes;
                }
                Step::LoopIteration => {
                    if !can_cross_backedge {
                        transient = false;
                        break;
                    }
                }
                Step::Return => {
                    if acc {
                        if let TransientKind::Property(check_name) = kind
                            && rooted_across_backedge
                            && return_transient.is_some_and(|mutated| !mutated.contains(check_name))
                        {
                            continue;
                        }
                        transient = false;
                        break;
                    }
                    continue;
                }
                Step::CaptureGlobalLocator(..)
                | Step::CaptureCapturedLocator(..)
                | Step::Load(_, _, _)
                | Step::Length(_, _, _)
                | Step::LoadIndexed(_, _, _)
                | Step::Global(_, _, _)
                | Step::Captured(_, _)
                | Step::Literal(_, _)
                | Step::This(_)
                | Step::Argument(_, _)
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
                | Step::Jump => {
                    reg_mask &= !op.writes;
                }
                _ => {
                    transient = false;
                    break;
                }
            }
            if reg_mask == 0 && stack_mask == 0 && !acc {
                continue;
            }
            if let Some(target_pc) = op.target {
                if target_pc <= op.pc && (!can_cross_backedge || stack_mask != 0 || acc) {
                    transient = false;
                    break;
                }
                if let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc) {
                    let t_depth = ops[t_idx].depth;
                    let t_stack_mask = if t_depth >= 64 {
                        stack_mask
                    } else {
                        stack_mask & ((1_u64 << t_depth) - 1)
                    };
                    let next_reg = reg_mask & ops[t_idx].live;
                    let (sr, ss, sa) = &mut seen[t_idx];
                    if (next_reg & !*sr) != 0 || (t_stack_mask & !*ss) != 0 || (acc && !*sa) {
                        *sr |= next_reg;
                        *ss |= t_stack_mask;
                        *sa |= acc;
                        worklist.push((t_idx, *sr, *ss, *sa));
                    }
                } else {
                    transient = false;
                    break;
                }
            }
            if op.step.falls_through() {
                if let Ok(n_idx) = ops.binary_search_by_key(&op.next, |o| o.pc) {
                    let n_depth = ops[n_idx].depth;
                    let n_stack_mask = if n_depth >= 64 {
                        stack_mask
                    } else {
                        stack_mask & ((1_u64 << n_depth) - 1)
                    };
                    let next_reg = reg_mask & ops[n_idx].live;
                    let (sr, ss, sa) = &mut seen[n_idx];
                    if (next_reg & !*sr) != 0 || (n_stack_mask & !*ss) != 0 || (acc && !*sa) {
                        *sr |= next_reg;
                        *ss |= n_stack_mask;
                        *sa |= acc;
                        worklist.push((n_idx, *sr, *ss, *sa));
                    }
                } else {
                    transient = false;
                    break;
                }
            }
        }
        transient
    };

    // Pass 1: Identify transient mutable global loads before `unstable`
    // propagation so any downstream property loads treat transient globals as
    // unrooted receivers.
    let mut result = FxHashSet::default();
    for (start_idx, start_op) in ops.iter().enumerate() {
        let (Step::Global(dst, _, Some(cache))
        | Step::CaptureGlobalLocator(Some(dst), _, Some(cache))) = start_op.step
        else {
            continue;
        };
        let pc = start_op.pc;
        if function.plan.transient_loads.contains(&pc) || is_const_global(cache) {
            continue;
        }
        let Some(access) = function.global_slot(cache) else {
            continue;
        };
        let global_slot = (access.object, access.field.index);
        let global_name = &ic_table[cache].name;
        let stable_across_frame = frame_preserves_shapes
            && !selected.written_globals.contains(global_slot)
            && !selected.written_properties.contains(global_name);
        if check_transient(
            start_idx,
            u32::from(dst),
            TransientKind::Global(global_slot, global_name),
            true,
            true,
            stable_across_frame,
            frame_preserves_shapes,
        ) {
            result.insert(pc);
        }
    }

    // Pass 2: Forward dataflow:
    // - `unstable`: values that may hold an unrooted transient pointer into a
    //   mutable global/captured/unique slot or virtual object (cannot be used as
    //   a receiver for a transient shared load).
    // - `unrooted_mutable`: values that may be an unrooted transient pointer into
    //   a shared-shape or dense-array slot whose property is mutated in this
    //   frame (or returned transiently from an inlined callee). Loads from such
    //   a receiver are sound only while no GC allocation or backedge runs.
    // - `loop_local`: values allocated/rooted in the current function frame
    //   (cannot stay transient across a loop backedge because
    //   `compact_loop_roots` may drop any root pushed since function entry).
    let mut unstable = vec![(0_u64, 0_u64, false); len];
    let mut unrooted_mutable = vec![(0_u64, 0_u64, false); len];
    let mut loop_local = vec![(0_u64, 0_u64, false); len];
    let mut visited = vec![false; len];
    visited[0] = true;
    let mut uwork = vec![0usize];
    while let Some(idx) = uwork.pop() {
        let op = &ops[idx];
        let (mut ureg, mut ustack, mut uacc) = unstable[idx];
        let (mut mreg, mut mstack, mut macc) = unrooted_mutable[idx];
        let (mut lreg, mut lstack_m, mut lacc) = loop_local[idx];
        match op.step {
            Step::This(dst) => {
                let dst_m = 1_u64 << u32::from(dst);
                if input_virtuals.first().is_some_and(Option::is_some) {
                    ureg |= dst_m;
                    mreg |= dst_m;
                    lreg |= dst_m;
                } else {
                    ureg &= !dst_m;
                    mreg &= !dst_m;
                    lreg &= !dst_m;
                }
            }
            Step::Argument(dst, arg) => {
                let dst_m = 1_u64 << u32::from(dst);
                if input_virtuals.get(arg + 2).is_some_and(Option::is_some) {
                    ureg |= dst_m;
                    mreg |= dst_m;
                    lreg |= dst_m;
                } else {
                    ureg &= !dst_m;
                    mreg &= !dst_m;
                    lreg &= !dst_m;
                }
            }
            Step::Global(dst, _, cache) | Step::CaptureGlobalLocator(Some(dst), _, cache) => {
                let dst_m = 1_u64 << u32::from(dst);
                if cache.is_some_and(&is_const_global) {
                    // Const-snapshot globals are permanently rooted in `dependencies.global_values`
                    // (or immediate primitives) and never use transient unrooted pointers.
                    ureg &= !dst_m;
                    mreg &= !dst_m;
                    lreg &= !dst_m;
                } else if function.plan.transient_loads.contains(&op.pc) || result.contains(&op.pc) {
                    ureg |= dst_m;
                    mreg |= dst_m;
                    lreg &= !dst_m;
                } else {
                    ureg &= !dst_m;
                    mreg &= !dst_m;
                    lreg |= dst_m;
                }
            }
            Step::Captured(dst, binding) => {
                let dst_m = 1_u64 << u32::from(dst);
                if function.plan.is_outer_captured(code, binding) {
                    if frame_preserves_shapes
                        && !selected
                            .written_captured
                            .contains(code.bindings[binding].name())
                    {
                        // Outer captured slot is rooted by `frame.inputs[1]` and never
                        // overwritten anywhere in this frame.
                        ureg &= !dst_m;
                        mreg &= !dst_m;
                        lreg &= !dst_m;
                    } else {
                        // May be emitted transiently while also mutated later in the frame.
                        ureg |= dst_m;
                        mreg |= dst_m;
                        lreg |= dst_m;
                    }
                } else {
                    let is_transient = function.plan.transient_loads.contains(&op.pc)
                        || function.plan.store_transient_loads.contains(&op.pc);
                    if is_transient {
                        ureg |= dst_m;
                        mreg |= dst_m;
                        lreg &= !dst_m;
                    } else {
                        ureg &= !dst_m;
                        mreg &= !dst_m;
                        lreg |= dst_m;
                    }
                }
            }
            Step::LoadIndexed(dst, arr, _) => {
                let dst_m = 1_u64 << u32::from(dst);
                let arr_m = 1_u64 << u32::from(arr);
                let is_transient = function.plan.transient_loads.contains(&op.pc)
                    || function.plan.store_transient_loads.contains(&op.pc);
                if is_transient || !frame_preserves_shapes || (ureg & arr_m) != 0 {
                    ureg |= dst_m;
                    mreg |= dst_m;
                    lreg |= dst_m;
                } else {
                    ureg &= !dst_m;
                    if (mreg & arr_m) != 0 || selected.written_properties.contains(&length_name) {
                        mreg |= dst_m;
                    } else {
                        mreg &= !dst_m;
                    }
                    if (lreg & arr_m) != 0 || selected.written_properties.contains(&length_name) {
                        lreg |= dst_m;
                    } else {
                        lreg &= !dst_m;
                    }
                }
            }
            Step::Load(dst, src, index) => {
                let dst_m = 1_u64 << u32::from(dst);
                let src_m = 1_u64 << u32::from(src);
                let src_virtual = virtuals.contains_key(&classes.register(idx, src));
                let maybe_unique_transient = (function.plan.transient_loads.contains(&op.pc)
                    || function.plan.store_transient_loads.contains(&op.pc))
                    && {
                        let ic = &ic_table[index];
                        ic.native_own_snapshots().is_empty()
                            && ic.native_inherited_slots().is_empty()
                    };
                let check = transient_check_name(&ic_table[index].name, &length_name);
                let prop_written = selected.written_properties.contains(check);
                if src_virtual || maybe_unique_transient || (ureg & src_m) != 0 {
                    ureg |= dst_m;
                    mreg |= dst_m;
                } else {
                    ureg &= !dst_m;
                    if (mreg & src_m) != 0 || prop_written {
                        mreg |= dst_m;
                    } else {
                        mreg &= !dst_m;
                    }
                }
                if !src_virtual && ((lreg & src_m) != 0 || prop_written) {
                    lreg |= dst_m;
                } else {
                    lreg &= !dst_m;
                }
            }
            Step::Primitive(Primitive::Move(dst, src)) => {
                let dst_m = 1_u64 << u32::from(dst);
                let src_m = 1_u64 << u32::from(src);
                if ureg & src_m != 0 {
                    ureg |= dst_m;
                } else {
                    ureg &= !dst_m;
                }
                if mreg & src_m != 0 {
                    mreg |= dst_m;
                } else {
                    mreg &= !dst_m;
                }
                if lreg & src_m != 0 {
                    lreg |= dst_m;
                } else {
                    lreg &= !dst_m;
                }
            }
            Step::Push(src) => {
                if op.depth < 64 {
                    let bit = 1_u64 << op.depth;
                    let src_m = 1_u64 << u32::from(src);
                    if ureg & src_m != 0 {
                        ustack |= bit;
                    } else {
                        ustack &= !bit;
                    }
                    if mreg & src_m != 0 {
                        mstack |= bit;
                    } else {
                        mstack &= !bit;
                    }
                    if lreg & src_m != 0 {
                        lstack_m |= bit;
                    } else {
                        lstack_m &= !bit;
                    }
                }
            }
            Step::Pop(maybe_dst) => {
                let popped_u = op
                    .depth
                    .checked_sub(1)
                    .is_none_or(|top| top >= 64 || (ustack & (1_u64 << top)) != 0);
                let popped_m = op
                    .depth
                    .checked_sub(1)
                    .is_none_or(|top| top >= 64 || (mstack & (1_u64 << top)) != 0);
                let popped_l = op
                    .depth
                    .checked_sub(1)
                    .is_none_or(|top| top >= 64 || (lstack_m & (1_u64 << top)) != 0);
                if let Some(top) = op.depth.checked_sub(1)
                    && top < 64
                {
                    let bit = 1_u64 << top;
                    ustack &= !bit;
                    mstack &= !bit;
                    lstack_m &= !bit;
                }
                if let Some(dst) = maybe_dst {
                    let dst_m = 1_u64 << u32::from(dst);
                    if popped_u {
                        ureg |= dst_m;
                    } else {
                        ureg &= !dst_m;
                    }
                    if popped_m {
                        mreg |= dst_m;
                    } else {
                        mreg &= !dst_m;
                    }
                    if popped_l {
                        lreg |= dst_m;
                    } else {
                        lreg &= !dst_m;
                    }
                }
            }
            Step::Accumulator(src) => {
                let src_m = 1_u64 << u32::from(src);
                uacc = ureg & src_m != 0;
                macc = mreg & src_m != 0;
                lacc = lreg & src_m != 0;
            }
            Step::FromAccumulator(dst) => {
                let dst_m = 1_u64 << u32::from(dst);
                if uacc {
                    ureg |= dst_m;
                } else {
                    ureg &= !dst_m;
                }
                if macc {
                    mreg |= dst_m;
                } else {
                    mreg &= !dst_m;
                }
                if lacc {
                    lreg |= dst_m;
                } else {
                    lreg &= !dst_m;
                }
            }
            Step::Call(argc) => {
                if op.depth < 64 && op.depth >= argc + 2 {
                    let first = op.depth - argc - 2;
                    let pop_mask = ((1_u64 << (argc + 2)) - 1) << first;
                    let is_fn_call = selected
                        .calls
                        .get(&op.pc)
                        .is_some_and(|site| site.fn_call.is_some());
                    let mut arg_mask = pop_mask & !(1_u64 << (first + 1));
                    if is_fn_call {
                        arg_mask &= !(1_u64 << first);
                    }
                    let non_owning = types.call_result(op.pc).is_non_owning();
                    let any_unstable = !non_owning
                        && (ustack & arg_mask != 0
                            || virtuals.contains_key(&classes.result(idx, 0)));
                    let any_mutable = !non_owning
                        && (any_unstable
                            || mstack & arg_mask != 0
                            || return_transient_calls.contains_key(&op.pc));
                    ustack &= !pop_mask;
                    mstack &= !pop_mask;
                    lstack_m &= !pop_mask;
                    if any_unstable {
                        ustack |= 1_u64 << first;
                    }
                    if any_mutable {
                        mstack |= 1_u64 << first;
                    }
                    if !non_owning {
                        lstack_m |= 1_u64 << first;
                    }
                } else {
                    ustack = u64::MAX;
                    mstack = u64::MAX;
                    lstack_m = u64::MAX;
                }
                uacc = false;
                macc = false;
                lacc = false;
            }
            Step::Construct(argc) => {
                if op.depth < 64 && op.depth >= argc + 2 {
                    let first = op.depth - argc - 2;
                    let pop_mask = ((1_u64 << (argc + 2)) - 1) << first;
                    let is_virtual = virtual_constructs.contains_key(&op.pc)
                        || virtuals.contains_key(&classes.result(idx, 0));
                    ustack &= !pop_mask;
                    mstack &= !pop_mask;
                    lstack_m &= !pop_mask;
                    if is_virtual {
                        ustack |= 1_u64 << first;
                        mstack |= 1_u64 << first;
                    }
                    lstack_m |= 1_u64 << first;
                } else {
                    ustack = u64::MAX;
                    mstack = u64::MAX;
                    lstack_m = u64::MAX;
                }
                uacc = false;
                macc = false;
                lacc = false;
            }
            Step::EmptyObject(dst) | Step::NewArray(dst) | Step::NewI32Array(dst, _, _) => {
                let dst_m = 1_u64 << u32::from(dst);
                if virtuals.contains_key(&classes.result(idx, 0)) {
                    ureg |= dst_m;
                    mreg |= dst_m;
                } else {
                    ureg &= !dst_m;
                    mreg &= !dst_m;
                }
                lreg |= dst_m;
            }
            Step::Concat3(..) => {
                ureg &= !op.writes;
                mreg &= !op.writes;
                lreg |= op.writes;
            }
            _ => {
                ureg &= !op.writes;
                mreg &= !op.writes;
                lreg &= !op.writes;
            }
        }
        let mut push_succ = |succ_pc: u32| {
            if let Ok(s_idx) = ops.binary_search_by_key(&succ_pc, |o| o.pc) {
                let s_depth = ops[s_idx].depth;
                let s_mask = if s_depth >= 64 {
                    u64::MAX
                } else {
                    (1_u64 << s_depth) - 1
                };
                let next_ustack = ustack & s_mask;
                let next_mutable_stack = mstack & s_mask;
                let next_loop_stack = lstack_m & s_mask;
                let next_ureg = ureg & ops[s_idx].live;
                let next_mutable_reg = mreg & ops[s_idx].live;
                let next_loop_reg = lreg & ops[s_idx].live;
                let (ur, us, ua) = &mut unstable[s_idx];
                let (mr, ms, ma) = &mut unrooted_mutable[s_idx];
                let (lr, ls, la) = &mut loop_local[s_idx];
                if !visited[s_idx]
                    || (next_ureg & !*ur) != 0
                    || (next_ustack & !*us) != 0
                    || (uacc && !*ua)
                    || (next_mutable_reg & !*mr) != 0
                    || (next_mutable_stack & !*ms) != 0
                    || (macc && !*ma)
                    || (next_loop_reg & !*lr) != 0
                    || (next_loop_stack & !*ls) != 0
                    || (lacc && !*la)
                {
                    visited[s_idx] = true;
                    *ur |= next_ureg;
                    *us |= next_ustack;
                    *ua |= uacc;
                    *mr |= next_mutable_reg;
                    *ms |= next_mutable_stack;
                    *ma |= macc;
                    *lr |= next_loop_reg;
                    *ls |= next_loop_stack;
                    *la |= lacc;
                    uwork.push(s_idx);
                }
            }
        };
        if let Some(target_pc) = op.target {
            push_succ(target_pc);
        }
        if op.step.falls_through() {
            push_succ(op.next);
        }
    }

    // Pass 3: Check property, indexed, and outer-captured loads.
    for start_idx in 0..len {
        let (
            dst,
            kind,
            can_cross_gc,
            rooted_across_backedge,
            stable_across_frame,
            can_cross_backedge,
        ) = match ops[start_idx].step {
            Step::Load(dst, src, load_index) => {
                if virtuals.contains_key(&classes.register(start_idx, src)) {
                    continue;
                }
                let src_m = 1_u64 << u32::from(src);
                if !visited[start_idx] || (unstable[start_idx].0 & src_m) != 0 {
                    continue;
                }
                let check_name = transient_check_name(&ic_table[load_index].name, &length_name);
                let can_cross_gc = (unrooted_mutable[start_idx].0 & src_m) == 0;
                let rooted_across_backedge =
                    can_cross_gc && (loop_local[start_idx].0 & src_m) == 0;
                let stable_across_frame = frame_preserves_shapes
                    && rooted_across_backedge
                    && !selected.written_properties.contains(check_name);
                let can_cross_backedge = frame_preserves_shapes
                    && (rooted_across_backedge || !selected.may_allocate_gc);
                (
                    dst,
                    TransientKind::Property(check_name),
                    can_cross_gc,
                    rooted_across_backedge,
                    stable_across_frame,
                    can_cross_backedge,
                )
            }
            Step::LoadIndexed(dst, arr, _) => {
                let src_m = 1_u64 << u32::from(arr);
                if !visited[start_idx] || (unstable[start_idx].0 & src_m) != 0 {
                    continue;
                }
                let can_cross_gc = (unrooted_mutable[start_idx].0 & src_m) == 0;
                let rooted_across_backedge =
                    can_cross_gc && (loop_local[start_idx].0 & src_m) == 0;
                let stable_across_frame = frame_preserves_shapes
                    && rooted_across_backedge
                    && !selected.written_properties.contains(&length_name);
                let can_cross_backedge = frame_preserves_shapes
                    && (rooted_across_backedge || !selected.may_allocate_gc);
                (
                    dst,
                    TransientKind::Property(&length_name),
                    can_cross_gc,
                    rooted_across_backedge,
                    stable_across_frame,
                    can_cross_backedge,
                )
            }
            Step::Captured(dst, binding) => {
                if !visited[start_idx] || !function.plan.is_outer_captured(code, binding) {
                    continue;
                }
                let check_name = code.bindings[binding].name();
                let stable_across_frame =
                    frame_preserves_shapes && !selected.written_captured.contains(check_name);
                (
                    dst,
                    TransientKind::Captured(check_name),
                    true,
                    true,
                    stable_across_frame,
                    frame_preserves_shapes,
                )
            }
            _ => continue,
        };
        let pc = ops[start_idx].pc;
        if function.plan.transient_loads.contains(&pc) {
            continue;
        }
        if check_transient(
            start_idx,
            u32::from(dst),
            kind,
            can_cross_gc,
            rooted_across_backedge,
            stable_across_frame,
            can_cross_backedge,
        ) {
            result.insert(pc);
        }
    }
    result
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
    use cranelift_codegen::ir::{BlockArg, InstructionData, Opcode};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Lattice {
        Top,
        Const(i64),
        NonZero,
        Bottom,
    }

    fn mask_u64(v: i64, bits: u32) -> u64 {
        match bits {
            8 => u64::from(v as u8),
            16 => u64::from(v as u16),
            32 => u64::from(v as u32),
            _ => v as u64,
        }
    }

    fn sext_i64(v: i64, bits: u32) -> i64 {
        match bits {
            8 => i64::from(v as i8),
            16 => i64::from(v as i16),
            32 => i64::from(v as i32),
            _ => v,
        }
    }

    fn eval_intcc(cond: IntCC, lhs: i64, rhs: i64, bits: u32) -> bool {
        match cond {
            IntCC::Equal => mask_u64(lhs, bits) == mask_u64(rhs, bits),
            IntCC::NotEqual => mask_u64(lhs, bits) != mask_u64(rhs, bits),
            IntCC::SignedLessThan => sext_i64(lhs, bits) < sext_i64(rhs, bits),
            IntCC::SignedGreaterThanOrEqual => sext_i64(lhs, bits) >= sext_i64(rhs, bits),
            IntCC::SignedGreaterThan => sext_i64(lhs, bits) > sext_i64(rhs, bits),
            IntCC::SignedLessThanOrEqual => sext_i64(lhs, bits) <= sext_i64(rhs, bits),
            IntCC::UnsignedLessThan => mask_u64(lhs, bits) < mask_u64(rhs, bits),
            IntCC::UnsignedGreaterThanOrEqual => mask_u64(lhs, bits) >= mask_u64(rhs, bits),
            IntCC::UnsignedGreaterThan => mask_u64(lhs, bits) > mask_u64(rhs, bits),
            IntCC::UnsignedLessThanOrEqual => mask_u64(lhs, bits) <= mask_u64(rhs, bits),
        }
    }

    fn join(a: Lattice, b: Lattice, bits: u32) -> Lattice {
        match (a, b) {
            (Lattice::Top, x) | (x, Lattice::Top) => x,
            (Lattice::Bottom, _) | (_, Lattice::Bottom) => Lattice::Bottom,
            (Lattice::Const(x), Lattice::Const(y)) => {
                let mx = mask_u64(x, bits);
                let my = mask_u64(y, bits);
                if mx == my {
                    Lattice::Const(x)
                } else if mx != 0 && my != 0 {
                    Lattice::NonZero
                } else {
                    Lattice::Bottom
                }
            }
            (Lattice::Const(x), Lattice::NonZero) | (Lattice::NonZero, Lattice::Const(x)) => {
                if mask_u64(x, bits) != 0 {
                    Lattice::NonZero
                } else {
                    Lattice::Bottom
                }
            }
            (Lattice::NonZero, Lattice::NonZero) => Lattice::NonZero,
        }
    }

    fn truthy(lat: Lattice, bits: u32) -> [bool; 2] {
        match lat {
            Lattice::Top => [false, false],
            Lattice::Const(c) => {
                if mask_u64(c, bits) == 0 {
                    [true, false]
                } else {
                    [false, true]
                }
            }
            Lattice::NonZero => [false, true],
            Lattice::Bottom => [true, true],
        }
    }

    let Some(entry) = func.layout.entry_block() else {
        return;
    };

    let num_values = func.dfg.num_values();
    let num_blocks = func.dfg.num_blocks();

    let mut roots = vec![false; num_values];
    for &value in nonzero {
        let idx = func.dfg.resolve_aliases(value).as_u32() as usize;
        if idx < num_values {
            roots[idx] = true;
        }
    }

    // Build flat CSR use lists for instructions we can evaluate and all terminators.
    let mut raw_uses: Vec<(u32, Block, cranelift_codegen::ir::Inst)> = Vec::new();
    let mut use_counts = vec![0u32; num_values];
    for block in func.layout.blocks() {
        let last = func.layout.last_inst(block);
        for inst in func.layout.block_insts(block) {
            let is_term = Some(inst) == last;
            let track = is_term
                || matches!(
                    func.dfg.insts[inst],
                    InstructionData::BinaryImm64 {
                        opcode: Opcode::BandImm | Opcode::BorImm,
                        ..
                    } | InstructionData::IntCompareImm {
                        opcode: Opcode::IcmpImm,
                        ..
                    } | InstructionData::IntCompare {
                        opcode: Opcode::Icmp,
                        ..
                    } | InstructionData::Ternary {
                        opcode: Opcode::Select,
                        ..
                    }
                );
            if !track {
                continue;
            }
            for &arg in func.dfg.inst_args(inst) {
                let idx = func.dfg.resolve_aliases(arg).as_u32();
                use_counts[idx as usize] += 1;
                raw_uses.push((idx, block, inst));
            }
            if is_term {
                for call in func.dfg.insts[inst]
                    .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
                {
                    for arg in call.args(&func.dfg.value_lists) {
                        if let BlockArg::Value(v) = arg {
                            let idx = func.dfg.resolve_aliases(v).as_u32();
                            use_counts[idx as usize] += 1;
                            raw_uses.push((idx, block, inst));
                        }
                    }
                }
            }
        }
    }
    let mut use_offsets = vec![0u32; num_values + 1];
    let mut total_uses = 0u32;
    for i in 0..num_values {
        use_offsets[i] = total_uses;
        total_uses += use_counts[i];
    }
    use_offsets[num_values] = total_uses;
    let mut use_cursor = use_offsets[..num_values].to_vec();
    let mut use_entries =
        vec![(entry, cranelift_codegen::ir::Inst::from_u32(0)); total_uses as usize];
    for (v_idx, block, inst) in raw_uses {
        let pos = use_cursor[v_idx as usize] as usize;
        use_cursor[v_idx as usize] += 1;
        use_entries[pos] = (block, inst);
    }

    let mut vals = vec![Lattice::Top; num_values];
    let mut reachable_blocks = vec![false; num_blocks];
    let mut block_worklist: Vec<Block> = Vec::new();
    let mut ssa_worklist: Vec<Value> = Vec::new();

    let get_val = |vals: &[Lattice], v: Value| -> Lattice { vals[v.as_u32() as usize] };

    let set_val = |vals: &mut [Lattice], ssa_worklist: &mut Vec<Value>, v: Value, lat: Lattice| {
        let slot = &mut vals[v.as_u32() as usize];
        if *slot != lat {
            *slot = lat;
            ssa_worklist.push(v);
        }
    };

    let eval_inst = |func: &cranelift_codegen::ir::Function,
                     inst: cranelift_codegen::ir::Inst,
                     vals: &mut [Lattice],
                     ssa_worklist: &mut Vec<Value>| {
        let results = func.dfg.inst_results(inst);
        if results.is_empty() {
            return;
        }
        if results.len() == 1 {
            let res = results[0];
            let res_ty = func.dfg.value_type(res);
            let mut lat = match func.dfg.insts[inst] {
                InstructionData::UnaryImm {
                    opcode: Opcode::Iconst,
                    imm,
                } if res_ty.is_int() => Lattice::Const(imm.bits()),
                InstructionData::BinaryImm64 {
                    opcode: Opcode::BandImm,
                    arg,
                    imm,
                } if res_ty.is_int() => {
                    let bits = res_ty.bits();
                    let imm_val = imm.bits();
                    if mask_u64(imm_val, bits) == 0 {
                        Lattice::Const(0)
                    } else {
                        match get_val(vals, func.dfg.resolve_aliases(arg)) {
                            Lattice::Top => Lattice::Top,
                            Lattice::Const(c) => {
                                Lattice::Const((mask_u64(c, bits) & mask_u64(imm_val, bits)) as i64)
                            }
                            Lattice::NonZero | Lattice::Bottom => Lattice::Bottom,
                        }
                    }
                }
                InstructionData::BinaryImm64 {
                    opcode: Opcode::BorImm,
                    arg,
                    imm,
                } if res_ty.is_int() => {
                    let bits = res_ty.bits();
                    let imm_val = imm.bits();
                    match get_val(vals, func.dfg.resolve_aliases(arg)) {
                        Lattice::Top => Lattice::Top,
                        Lattice::Const(c) => {
                            Lattice::Const((mask_u64(c, bits) | mask_u64(imm_val, bits)) as i64)
                        }
                        other => {
                            if mask_u64(imm_val, bits) != 0 {
                                Lattice::NonZero
                            } else {
                                other
                            }
                        }
                    }
                }
                InstructionData::IntCompareImm {
                    opcode: Opcode::IcmpImm,
                    cond,
                    arg,
                    imm,
                } => {
                    let arg_v = func.dfg.resolve_aliases(arg);
                    let arg_bits = func.dfg.value_type(arg_v).bits();
                    let imm_val = imm.bits();
                    match get_val(vals, arg_v) {
                        Lattice::Top => Lattice::Top,
                        Lattice::Const(c) => {
                            Lattice::Const(i64::from(eval_intcc(cond, c, imm_val, arg_bits)))
                        }
                        _ => Lattice::Bottom,
                    }
                }
                InstructionData::IntCompare {
                    opcode: Opcode::Icmp,
                    cond,
                    args: [a, b],
                } => {
                    let a_v = func.dfg.resolve_aliases(a);
                    let b_v = func.dfg.resolve_aliases(b);
                    let arg_bits = func.dfg.value_type(a_v).bits();
                    match (get_val(vals, a_v), get_val(vals, b_v)) {
                        (Lattice::Top, _) | (_, Lattice::Top) => Lattice::Top,
                        (Lattice::Const(ca), Lattice::Const(cb)) => {
                            Lattice::Const(i64::from(eval_intcc(cond, ca, cb, arg_bits)))
                        }
                        _ => Lattice::Bottom,
                    }
                }
                InstructionData::Ternary {
                    opcode: Opcode::Select,
                    args: [cond, t, f],
                } => {
                    let cond_v = func.dfg.resolve_aliases(cond);
                    let cond_bits = func.dfg.value_type(cond_v).bits();
                    let tv = func.dfg.resolve_aliases(t);
                    let fv = func.dfg.resolve_aliases(f);
                    match truthy(get_val(vals, cond_v), cond_bits) {
                        [false, false] => Lattice::Top,
                        [true, false] => get_val(vals, fv),
                        [false, true] => get_val(vals, tv),
                        [true, true] => {
                            let bits = if res_ty.is_int() { res_ty.bits() } else { 64 };
                            join(get_val(vals, tv), get_val(vals, fv), bits)
                        }
                    }
                }
                _ => Lattice::Bottom,
            };
            if matches!(lat, Lattice::Bottom) && roots[res.as_u32() as usize] {
                lat = Lattice::NonZero;
            }
            set_val(vals, ssa_worklist, res, lat);
        } else {
            for &res in results {
                let lat = if roots[res.as_u32() as usize] {
                    Lattice::NonZero
                } else {
                    Lattice::Bottom
                };
                set_val(vals, ssa_worklist, res, lat);
            }
        }
    };

    let visit_edge = |func: &cranelift_codegen::ir::Function,
                      call: cranelift_codegen::ir::BlockCall,
                      reachable_blocks: &mut [bool],
                      block_worklist: &mut Vec<Block>,
                      vals: &mut [Lattice],
                      ssa_worklist: &mut Vec<Value>| {
        let target = call.block(&func.dfg.value_lists);
        let t_idx = target.as_u32() as usize;
        if !reachable_blocks[t_idx] {
            reachable_blocks[t_idx] = true;
            block_worklist.push(target);
        }
        let params = func.dfg.block_params(target);
        for (arg, &param) in call.args(&func.dfg.value_lists).zip(params) {
            let arg_lat = match arg {
                BlockArg::Value(v) => get_val(vals, func.dfg.resolve_aliases(v)),
                _ => Lattice::Bottom,
            };
            let param_ty = func.dfg.value_type(param);
            let bits = if param_ty.is_int() {
                param_ty.bits()
            } else {
                64
            };
            let mut merged = join(get_val(vals, param), arg_lat, bits);
            if matches!(merged, Lattice::Bottom) && roots[param.as_u32() as usize] {
                merged = Lattice::NonZero;
            }
            set_val(vals, ssa_worklist, param, merged);
        }
    };

    let visit_term = |func: &cranelift_codegen::ir::Function,
                      block: Block,
                      reachable_blocks: &mut [bool],
                      block_worklist: &mut Vec<Block>,
                      vals: &mut [Lattice],
                      ssa_worklist: &mut Vec<Value>| {
        let Some(inst) = func.layout.last_inst(block) else {
            return;
        };
        if let InstructionData::Brif {
            arg,
            blocks: [then, otherwise],
            ..
        } = func.dfg.insts[inst]
        {
            let arg_v = func.dfg.resolve_aliases(arg);
            let bits = func.dfg.value_type(arg_v).bits();
            let [can_zero, can_nonzero] = truthy(get_val(vals, arg_v), bits);
            if can_nonzero {
                visit_edge(
                    func,
                    then,
                    reachable_blocks,
                    block_worklist,
                    vals,
                    ssa_worklist,
                );
            }
            if can_zero {
                visit_edge(
                    func,
                    otherwise,
                    reachable_blocks,
                    block_worklist,
                    vals,
                    ssa_worklist,
                );
            }
        } else {
            for call in func.dfg.insts[inst]
                .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
            {
                visit_edge(
                    func,
                    *call,
                    reachable_blocks,
                    block_worklist,
                    vals,
                    ssa_worklist,
                );
            }
        }
    };

    reachable_blocks[entry.as_u32() as usize] = true;
    for &param in func.dfg.block_params(entry) {
        let lat = if roots[param.as_u32() as usize] {
            Lattice::NonZero
        } else {
            Lattice::Bottom
        };
        set_val(&mut vals, &mut ssa_worklist, param, lat);
    }
    block_worklist.push(entry);

    while !block_worklist.is_empty() || !ssa_worklist.is_empty() {
        while let Some(block) = block_worklist.pop() {
            for inst in func.layout.block_insts(block) {
                eval_inst(func, inst, &mut vals, &mut ssa_worklist);
            }
            visit_term(
                func,
                block,
                &mut reachable_blocks,
                &mut block_worklist,
                &mut vals,
                &mut ssa_worklist,
            );
        }
        while let Some(value) = ssa_worklist.pop() {
            let v_idx = value.as_u32() as usize;
            let start = use_offsets[v_idx] as usize;
            let end = use_offsets[v_idx + 1] as usize;
            for &(use_block, use_inst) in &use_entries[start..end] {
                if !reachable_blocks[use_block.as_u32() as usize] {
                    continue;
                }
                if func.layout.last_inst(use_block) == Some(use_inst) {
                    visit_term(
                        func,
                        use_block,
                        &mut reachable_blocks,
                        &mut block_worklist,
                        &mut vals,
                        &mut ssa_worklist,
                    );
                } else {
                    eval_inst(func, use_inst, &mut vals, &mut ssa_worklist);
                }
            }
        }
    }

    let blocks = func.layout.blocks().collect::<Vec<_>>();
    for &block in &blocks {
        if !reachable_blocks[block.as_u32() as usize] {
            continue;
        }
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
        let arg_v = func.dfg.resolve_aliases(arg);
        let bits = func.dfg.value_type(arg_v).bits();
        let destination = match truthy(get_val(&vals, arg_v), bits) {
            [true, false] => otherwise,
            [false, true] => then,
            _ => continue,
        };
        func.dfg.insts[inst] = InstructionData::Jump {
            opcode: Opcode::Jump,
            destination,
        };
    }

    // Prune blocks unreachable after folding so dead guards do not inflate
    // IR work budgets or compiled machine code size.
    let mut live_blocks = vec![false; num_blocks];
    let mut dfs = vec![entry];
    live_blocks[entry.as_u32() as usize] = true;
    while let Some(block) = dfs.pop() {
        let Some(inst) = func.layout.last_inst(block) else {
            continue;
        };
        for call in func.dfg.insts[inst]
            .branch_destination(&func.dfg.jump_tables, &func.dfg.exception_tables)
        {
            let target = call.block(&func.dfg.value_lists);
            let t_idx = target.as_u32() as usize;
            if !live_blocks[t_idx] {
                live_blocks[t_idx] = true;
                dfs.push(target);
            }
        }
    }
    for block in blocks {
        if !live_blocks[block.as_u32() as usize] {
            while let Some(inst) = func.layout.first_inst(block) {
                func.layout.remove_inst(inst);
            }
            func.layout.remove_block(block);
        }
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
        concat_strings_3 as *const () as usize,
        concat_strings_3_into_slot as *const () as usize,
        to_string_primitive as *const () as usize,
        write as *const () as usize,
        write_slot as *const () as usize,
        read as *const () as usize,
        read_unique as *const () as usize,
        read_indexed as *const () as usize,
        write_indexed as *const () as usize,
        global as *const () as usize,
        instance_of as *const () as usize,
        captured_slot as *const () as usize,
        frame_captured_slot as *const () as usize,
        fetch_captured_slots_batch_cached as *const () as usize,
        binding_env_poison_flag as *const () as usize,
        frame_binding_env_poison_flag as *const () as usize,
        def_var_binding as *const () as usize,
        init_frame_binding as *const () as usize,
        init_frame_bindings_batch as *const () as usize,
        materialize_lazy_vm_env as *const () as usize,
        drop_lazy_vm_env as *const () as usize,
        get_function as *const () as usize,
        new_empty_object as *const () as usize,
        new_object_literal as *const () as usize,
        new_array as *const () as usize,
        new_array_one as *const () as usize,
        new_i32_array as *const () as usize,
        new_i32_array_into_slot as *const () as usize,
        push_array as *const () as usize,
        array_push as *const () as usize,
        array_push_dense_grow as *const () as usize,
        array_pop as *const () as usize,
        construct_ordinary_receiver as *const () as usize,
        construct_initialized_direct as *const () as usize,
        construct_initialized_direct_2 as *const () as usize,
        materialize_virtual_object as *const () as usize,
        materialize_virtual_object_state as *const () as usize,
        materialize_live_virtual_object as *const () as usize,
        materialize_live_virtual_object_2 as *const () as usize,
        materialize_live_virtual_object_3 as *const () as usize,
        materialize_live_virtual_object_state as *const () as usize,
        materialize_virtual_arguments as *const () as usize,
        write_global as *const () as usize,
        write_global_declarative as *const () as usize,
        write_captured as *const () as usize,
        frame_write_captured as *const () as usize,
        runtime::check_preemption as *const () as usize,
        runtime::compact_loop_roots as *const () as usize,
        runtime::release_call_roots as *const () as usize,
        runtime::mark_top_exit_frame_construct as *const () as usize,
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
    #[cfg(test)]
    if helper == runtime::collect_at_call as *const () as usize {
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

/// Whether `function` or any transitively inlined callee needs a binding-env
/// poison guard for global/captured accesses.
fn needs_binding_env_guard_recursive(function: &Function, selected: &Selected) -> bool {
    if function.plan.needs_binding_env_guard() {
        return true;
    }
    for site in selected.calls.values() {
        for target in &site.targets {
            if let Call::Inline(callee, callee_selected) = target
                && needs_binding_env_guard_recursive(callee, callee_selected)
            {
                return true;
            }
        }
    }
    for site in selected.constructs.values() {
        if let ConstructSite::Ordinary(site) = site
            && let Call::Inline(callee, callee_selected) = &site.target
            && needs_binding_env_guard_recursive(callee, callee_selected)
        {
            return true;
        }
    }
    false
}

/// Whether `function` or any transitively inlined callee can enter a loop
/// kernel that makes JS calls (which could poison binding environments).
fn has_calling_loop_site_recursive(function: &Function, selected: &Selected) -> bool {
    if !function.plan.has_virtual_arguments {
        let ops = &function.plan.operations;
        let has_pc = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).is_ok();
        if function.plan.loops.iter().any(|site| {
            site.has_js_calls()
                && site.operation_pcs().chain(site.exit_pcs()).all(has_pc)
                && !super::site_skipped_for_calls(site, selected)
        }) {
            return true;
        }
    }
    for site in selected.calls.values() {
        for target in &site.targets {
            if let Call::Inline(callee, callee_selected) = target
                && has_calling_loop_site_recursive(callee, callee_selected)
            {
                return true;
            }
        }
    }
    for site in selected.constructs.values() {
        if let ConstructSite::Ordinary(site) = site
            && let Call::Inline(callee, callee_selected) = &site.target
            && has_calling_loop_site_recursive(callee, callee_selected)
        {
            return true;
        }
    }
    false
}

fn plan_opaque_pcs(function: &Function, selected: &Selected) -> FxHashSet<u32> {
    if function.plan.has_virtual_arguments {
        return FxHashSet::default();
    }
    let ops = &function.plan.operations;
    let has_pc = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).is_ok();
    function
        .plan
        .loops
        .iter()
        .filter(|site| {
            site.operation_pcs().chain(site.exit_pcs()).all(has_pc)
                && !super::site_skipped_for_calls(site, selected)
        })
        .flat_map(|site| site.operation_pcs().chain(site.exit_pcs()))
        .collect()
}

fn compute_reachable_ops(ops: &[Operation], opaque: &FxHashSet<u32>) -> Vec<bool> {
    let mut reachable = vec![false; ops.len()];
    if ops.is_empty() {
        return reachable;
    }
    let index_of = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).ok();
    let mut worklist = Vec::with_capacity(ops.len());
    reachable[0] = true;
    worklist.push(0);
    for (idx, op) in ops.iter().enumerate() {
        if opaque.contains(&op.pc) && !reachable[idx] {
            reachable[idx] = true;
            worklist.push(idx);
        }
    }
    while let Some(idx) = worklist.pop() {
        let op = &ops[idx];
        let fallthrough = op.step.falls_through().then_some(op.next);
        for succ_pc in op.target.into_iter().chain(fallthrough) {
            if let Some(succ_idx) = index_of(succ_pc)
                && !reachable[succ_idx]
            {
                reachable[succ_idx] = true;
                worklist.push(succ_idx);
            }
        }
    }
    reachable
}

/// Returns true when the edge `op -> succ_pc` is a forward, pure control-flow
/// transition with zero writes or side effects, so lazy materialization can
/// safely deopt to `frame.misses[&op.pc]` if the root table is full.
fn is_pure_control_edge(op: &Operation, succ_pc: u32) -> bool {
    succ_pc > op.pc
        && match op.step {
            Step::Jump
            | Step::Primitive(Primitive::BooleanBranch(_, _) | Primitive::NullishBranch(_, _)) => {
                true
            }
            Step::Primitive(Primitive::IntegerBranch(_, _, cc)) => cc != IntCC::NotEqual,
            _ => false,
        }
}

/// Detects a single deferred nested `FinalShapeInit` child constructed inside
/// a pure `FinalShapeInit` constructor and stored directly into `this.<key>`
/// (e.g. `this.color = new Color(0, 0, 0)` inside `IntersectionInfo`).
fn detect_staged_deferred_child(site: &OrdinaryConstructSite) -> Option<DeferredChildSpec> {
    if !site.pure {
        return None;
    }
    let Call::Inline(ctor_fn, ctor_selected) = &site.target else {
        return None;
    };
    let init = ctor_fn.plan.final_shape_init.as_ref()?;
    let ops = &ctor_fn.plan.operations;
    let empty_opaque = FxHashSet::default();
    let ctor_classes = ctor_fn
        .plan
        .value_classes(ctor_fn.key.arguments + 2, &empty_opaque);

    for (store_idx, store_op) in ops.iter().enumerate() {
        let Step::Store(_, src, _) = store_op.step else {
            continue;
        };
        let Some(&ctor_field_idx) = init.pc_to_slot.get(&store_op.pc) else {
            continue;
        };
        let src_class = ctor_classes.register(store_idx, src);
        let Some(ClassOrigin::Result(child_idx)) = ctor_classes.origin(src_class) else {
            continue;
        };
        if child_idx >= store_idx {
            continue;
        }
        // Require straight-line flow from child construction to its staged store.
        if ops[child_idx..store_idx]
            .iter()
            .any(|op| op.target.is_some() || matches!(op.step, Step::Return))
        {
            continue;
        }
        let child_op = &ops[child_idx];
        if !matches!(child_op.step, Step::Construct(_)) {
            continue;
        }
        let Some(ConstructSite::Ordinary(child_site)) = ctor_selected.constructs.get(&child_op.pc)
        else {
            continue;
        };
        let Some(child_meta) = VirtualConstructMeta::prepare(child_site) else {
            continue;
        };
        // Ensure `src_class` is not observed anywhere else inside `ctor_fn`.
        let mut safe = true;
        for (idx, op) in ops.iter().enumerate() {
            if idx == child_idx {
                continue;
            }
            if idx == store_idx {
                if let Step::Store(target, _, _) = op.step
                    && ctor_classes.register(idx, target) == src_class
                {
                    safe = false;
                    break;
                }
                continue;
            }
            match op.step {
                Step::Push(_)
                | Step::Pop(_)
                | Step::Accumulator(_)
                | Step::FromAccumulator(_)
                | Step::Primitive(Primitive::Move(_, _)) => {}
                Step::Return => {
                    if ctor_classes.accumulator(idx) == src_class {
                        safe = false;
                        break;
                    }
                }
                _ => {
                    let state = ctor_classes.state(idx);
                    let mut reads = op.reads;
                    while reads != 0 {
                        let reg = reads.trailing_zeros() as usize;
                        reads &= reads - 1;
                        if state[reg] == src_class {
                            safe = false;
                            break;
                        }
                    }
                    if !safe {
                        break;
                    }
                    if matches!(op.step, Step::Call(_) | Step::Construct(_))
                        && (0..op.depth).any(|s| ctor_classes.operand(idx, s) == src_class)
                    {
                        safe = false;
                        break;
                    }
                }
            }
        }
        if safe {
            return Some(DeferredChildSpec {
                key: init.keys[ctor_field_idx].clone(),
                ctor_field_idx,
                child_pc: child_op.pc,
                child_meta,
            });
        }
    }
    None
}

/// Registry of ordered own-property key sequences (states) for a growing virtual
/// object group sharing a `(base_shape_addr, deferred_key)`.
struct StateRegistry {
    state_lists: Vec<Vec<PropertyKey>>,
    union_keys: Vec<PropertyKey>,
    locked: bool,
}

impl StateRegistry {
    fn new() -> Self {
        Self {
            state_lists: Vec::new(),
            union_keys: Vec::new(),
            locked: false,
        }
    }

    fn from_layout(layout: &VirtualStateLayout, union_keys: &[PropertyKey]) -> Self {
        Self {
            state_lists: layout.state_keys.iter().map(|ks| ks.to_vec()).collect(),
            union_keys: union_keys.to_vec(),
            locked: true,
        }
    }

    fn find(&self, keys: &[PropertyKey]) -> Option<usize> {
        self.state_lists.iter().position(|ks| ks.as_slice() == keys)
    }

    fn intern(&mut self, keys: Vec<PropertyKey>) -> Option<usize> {
        if let Some(idx) = self.find(&keys) {
            return Some(idx);
        }
        if self.locked || self.state_lists.len() >= MAX_VIRTUAL_STATES {
            return None;
        }
        for key in &keys {
            if !self.union_keys.contains(key) {
                if self.union_keys.len() >= MAX_VIRTUAL_FIELDS {
                    return None;
                }
                self.union_keys.push(key.clone());
            }
        }
        let idx = self.state_lists.len();
        self.state_lists.push(keys);
        Some(idx)
    }

    fn transition(&mut self, state_id: usize, key: &PropertyKey) -> Option<usize> {
        if self.state_lists[state_id].contains(key) {
            return Some(state_id);
        }
        let mut next = self.state_lists[state_id].clone();
        next.push(key.clone());
        self.intern(next)
    }
}

/// Discovered multi-state layout metadata for a growing virtual group before
/// Cranelift SSA variables are allocated.
struct GrowingGroupInfo {
    state_keys: Rc<[Rc<[PropertyKey]>]>,
    state_shape_addrs: Rc<[usize]>,
    union_keys: Rc<[PropertyKey]>,
    table: Option<Box<VirtualStateTable>>,
    existing_table_ptr: Option<usize>,
}

/// Result of analyzing a callee that returns a freshly constructed virtual
/// object (possibly growing with post-construction stores and/or a deferred child).
struct CalleeReturnVirtual {
    meta: VirtualConstructMeta,
    deferred: Option<DeferredChildSpec>,
    exit_key_lists: Vec<Vec<PropertyKey>>,
    all_key_lists: Vec<Vec<PropertyKey>>,
}

/// Optimistically propagates `VirtualSpec` across `ClassOrigin::Merge` classes
/// whose reachable incoming classes all agree on the same `(base_shape_addr, deferred_key)`.
fn propagate_merge_virtuals(
    function: &Function,
    classes: &ValueClasses,
    opaque: &FxHashSet<u32>,
    reachable: &[bool],
    can_return: &[bool],
    afters: &[[u32; super::VALUE_LOCATIONS]],
    candidates: &mut FxHashMap<u32, VirtualSpec>,
) {
    #[derive(Clone)]
    enum MergeState {
        Unknown,
        Known(VirtualSpec),
        Invalid,
    }

    let ops = &function.plan.operations;
    let register_count = function.code().register_count as usize;
    let index_of = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).ok();

    let mut merge_locs: FxHashMap<u32, (usize, usize)> = FxHashMap::default();
    for (succ_idx, op) in ops.iter().enumerate() {
        if succ_idx == 0 || !reachable[succ_idx] || !can_return[succ_idx] || opaque.contains(&op.pc)
        {
            continue;
        }
        let succ_live = function.plan.live_registers(op.pc);
        let state = classes.state(succ_idx);
        let mut consider = |loc: usize| {
            let cls = state[loc];
            if cls != 0
                && !candidates.contains_key(&cls)
                && classes.origin(cls) == Some(ClassOrigin::Merge(succ_idx))
            {
                merge_locs.insert(cls, (succ_idx, loc));
            }
        };
        for r in 0..register_count {
            if succ_live & (1_u64 << r) != 0 {
                consider(r);
            }
        }
        for slot in 0..op.depth {
            consider(MAX_REGISTERS + slot);
        }
        consider(ACCUMULATOR_LOCATION);
    }

    if merge_locs.is_empty() {
        return;
    }

    let mut preds_of: Vec<Vec<usize>> = vec![Vec::new(); ops.len()];
    for (pred_idx, op) in ops.iter().enumerate() {
        if !reachable[pred_idx] || !can_return[pred_idx] {
            continue;
        }
        let fallthrough = op.step.falls_through().then_some(op.next);
        for succ_pc in op.target.into_iter().chain(fallthrough) {
            if let Some(succ_idx) = index_of(succ_pc) {
                preds_of[succ_idx].push(pred_idx);
            }
        }
    }

    let mut merge_classes: Vec<u32> = merge_locs.keys().copied().collect();
    merge_classes.sort_unstable();
    let mut incoming: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
    let mut states: FxHashMap<u32, MergeState> = FxHashMap::default();
    for &cls in &merge_classes {
        let (succ_idx, loc) = merge_locs[&cls];
        let mut in_list = Vec::with_capacity(preds_of[succ_idx].len());
        for &pred_idx in &preds_of[succ_idx] {
            in_list.push(afters[pred_idx][loc]);
        }
        incoming.insert(cls, in_list);
        states.insert(cls, MergeState::Unknown);
    }

    let merge_spec = |prev: &mut Option<VirtualSpec>, spec: &VirtualSpec| -> bool {
        match prev {
            None => {
                *prev = Some(spec.clone());
                true
            }
            Some(existing)
                if existing.base_shape_addr == spec.base_shape_addr
                    && existing.deferred_key == spec.deferred_key =>
            {
                if existing.final_shape_addr != spec.final_shape_addr || spec.growing {
                    existing.growing = true;
                }
                true
            }
            Some(_) => false,
        }
    };

    loop {
        let mut changed = false;
        for &cls in &merge_classes {
            let cur = states[&cls].clone();
            if matches!(cur, MergeState::Invalid) {
                continue;
            }
            let ins = &incoming[&cls];
            if ins.is_empty() {
                states.insert(cls, MergeState::Invalid);
                changed = true;
                continue;
            }
            let mut resolved = match cur {
                MergeState::Known(spec) => Some(spec),
                MergeState::Unknown => None,
                MergeState::Invalid => unreachable!(),
            };
            let mut invalid = false;
            for &in_cls in ins {
                if in_cls == cls {
                    continue;
                }
                if let Some(spec) = candidates.get(&in_cls) {
                    if !merge_spec(&mut resolved, spec) {
                        invalid = true;
                        break;
                    }
                } else if let Some(in_state) = states.get(&in_cls) {
                    match in_state {
                        MergeState::Invalid => {
                            invalid = true;
                            break;
                        }
                        MergeState::Known(spec) => {
                            if !merge_spec(&mut resolved, spec) {
                                invalid = true;
                                break;
                            }
                        }
                        MergeState::Unknown => {}
                    }
                } else {
                    invalid = true;
                    break;
                }
            }
            if invalid {
                states.insert(cls, MergeState::Invalid);
                changed = true;
            } else if let Some(spec) = resolved {
                let was_different = match &states[&cls] {
                    MergeState::Unknown => true,
                    MergeState::Known(prev) => prev.growing != spec.growing,
                    MergeState::Invalid => false,
                };
                if was_different {
                    states.insert(cls, MergeState::Known(spec));
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    for &cls in &merge_classes {
        if let MergeState::Known(spec) = &states[&cls] {
            candidates.insert(cls, spec.clone());
        }
    }
}

/// Discovers exact per-path property-addition state machines for any virtual
/// candidate group `(base_shape_addr, deferred_key)` that grows after construction
/// or merges differing shapes from the same base shape.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn discover_growing_states(
    function: &Function,
    classes: &ValueClasses,
    reachable: &[bool],
    can_return: &[bool],
    afters: &[[u32; super::VALUE_LOCATIONS]],
    candidates: &mut FxHashMap<u32, VirtualSpec>,
    init_state_lists: &FxHashMap<u32, Vec<Vec<PropertyKey>>>,
    extra_state_lists: &FxHashMap<u32, Vec<Vec<PropertyKey>>>,
    local_metas: &mut FxHashMap<u32, (u32, bool, VirtualConstructMeta, Option<DeferredChildSpec>)>,
    return_virtual: Option<(u32, &VirtualObject)>,
) -> (
    FxHashMap<(usize, DeferredKey), GrowingGroupInfo>,
    FxHashMap<(usize, u32), u32>,
) {
    let ops = &function.plan.operations;
    let register_count = function.code().register_count as usize;
    let index_of = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).ok();

    let mut group_classes: FxHashMap<(usize, DeferredKey), Vec<u32>> = FxHashMap::default();
    let mut group_needs_growing: FxHashSet<(usize, DeferredKey)> = FxHashSet::default();
    let mut group_first_shape: FxHashMap<(usize, DeferredKey), usize> = FxHashMap::default();

    for (&cls, spec) in candidates.iter() {
        if matches!(classes.origin(cls), Some(ClassOrigin::Input(_))) {
            continue;
        }
        let gkey = spec.group_key();
        group_classes.entry(gkey.clone()).or_default().push(cls);
        if spec.growing {
            group_needs_growing.insert(gkey.clone());
        }
        if init_state_lists.get(&cls).is_some_and(|ls| ls.len() > 1)
            || extra_state_lists.get(&cls).is_some_and(|ls| ls.len() > 1)
        {
            group_needs_growing.insert(gkey.clone());
        }
        match group_first_shape.entry(gkey.clone()) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(spec.final_shape_addr);
            }
            std::collections::hash_map::Entry::Occupied(e) => {
                if *e.get() != spec.final_shape_addr {
                    group_needs_growing.insert(gkey);
                }
            }
        }
    }

    if let Some((_, ret_vobj)) = return_virtual
        && ret_vobj.states.is_some()
    {
        group_needs_growing.insert(ret_vobj.spec().group_key());
    }

    // Check for any post-construction own-property addition on a candidate class.
    for (op_index, op) in ops.iter().enumerate() {
        if !reachable[op_index] || !can_return[op_index] {
            continue;
        }
        if let Step::Store(target, _, ic_index) = op.step {
            let cls = classes.register(op_index, target);
            if matches!(classes.origin(cls), Some(ClassOrigin::Input(_))) {
                continue;
            }
            if let Some(spec) = candidates.get(&cls) {
                let key: PropertyKey = function.code().ic[ic_index].name.clone().into();
                if !spec.keys.contains(&key) {
                    group_needs_growing.insert(spec.group_key());
                }
            }
        }
    }

    if group_needs_growing.is_empty() {
        return (FxHashMap::default(), FxHashMap::default());
    }

    let mut growing_groups: FxHashMap<(usize, DeferredKey), GrowingGroupInfo> =
        FxHashMap::default();
    let mut op_states: FxHashMap<(usize, u32), u32> = FxHashMap::default();

    for gkey in group_needs_growing {
        let Some(mut members) = group_classes.remove(&gkey) else {
            continue;
        };
        members.sort_unstable();
        let member_set: FxHashSet<u32> = members.iter().copied().collect();

        let inherited_layout = return_virtual.and_then(|(_, rv)| {
            (rv.spec().group_key() == gkey)
                .then(|| rv.states.as_ref().map(|l| (l, rv.keys.as_ref())))
                .flatten()
        });

        let mut registry = if let Some((layout, union_keys)) = inherited_layout {
            StateRegistry::from_layout(layout, union_keys)
        } else {
            StateRegistry::new()
        };

        let mut ok = true;
        for &cls in &members {
            if let Some(lists) = init_state_lists.get(&cls) {
                for ks in lists {
                    if registry.intern(ks.clone()).is_none() {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                break;
            }
            if let Some(lists) = extra_state_lists.get(&cls) {
                for ks in lists {
                    if registry.intern(ks.clone()).is_none() {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }

        let mut in_masks: Vec<FxHashMap<u32, u32>> = vec![FxHashMap::default(); ops.len()];
        let mut worklist: Vec<usize> = Vec::new();
        for (op_index, op) in ops.iter().enumerate() {
            if !reachable[op_index] || !can_return[op_index] {
                continue;
            }
            if matches!(op.step, Step::Construct(_) | Step::Call(_)) {
                let res = classes.result(op_index, 0);
                if member_set.contains(&res) && init_state_lists.contains_key(&res) {
                    worklist.push(op_index);
                }
            }
        }

        while let Some(op_index) = worklist.pop() {
            let op = &ops[op_index];
            let mut out = in_masks[op_index].clone();
            match op.step {
                Step::Construct(_) | Step::Call(_) => {
                    let res = classes.result(op_index, 0);
                    if member_set.contains(&res)
                        && let Some(lists) = init_state_lists.get(&res)
                    {
                        let mut mask = 0u32;
                        for ks in lists {
                            let Some(id) = registry.find(ks) else {
                                ok = false;
                                break;
                            };
                            mask |= 1u32 << id;
                        }
                        if !ok {
                            break;
                        }
                        out.insert(res, mask);
                    }
                }
                Step::Store(target, _, ic_index) => {
                    let cls = classes.register(op_index, target);
                    if let Some(&cur_mask) = out.get(&cls) {
                        let key: PropertyKey = function.code().ic[ic_index].name.clone().into();
                        let mut new_mask = 0u32;
                        let mut bits = cur_mask;
                        while bits != 0 {
                            let s = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let Some(next_s) = registry.transition(s, &key) else {
                                ok = false;
                                break;
                            };
                            new_mask |= 1u32 << next_s;
                        }
                        if !ok {
                            break;
                        }
                        out.insert(cls, new_mask);
                    }
                }
                _ => {}
            }
            if out.is_empty() {
                continue;
            }
            let after = &afters[op_index];
            let fallthrough = op.step.falls_through().then_some(op.next);
            for succ_pc in op.target.into_iter().chain(fallthrough) {
                let Some(succ_idx) = index_of(succ_pc) else {
                    continue;
                };
                if !reachable[succ_idx] || !can_return[succ_idx] {
                    continue;
                }
                let succ_op = &ops[succ_idx];
                let succ_live = function.plan.live_registers(succ_pc);
                let succ_state = classes.state(succ_idx);
                let mut changed = false;
                let mut propagate = |loc: usize| {
                    let src = after[loc];
                    let dst = succ_state[loc];
                    if let Some(&mask) = out.get(&src)
                        && member_set.contains(&dst)
                    {
                        let entry = in_masks[succ_idx].entry(dst).or_insert(0);
                        if (*entry | mask) != *entry {
                            *entry |= mask;
                            changed = true;
                        }
                    }
                };
                for r in 0..register_count {
                    if succ_live & (1_u64 << r) != 0 {
                        propagate(r);
                    }
                }
                for slot in 0..succ_op.depth {
                    propagate(MAX_REGISTERS + slot);
                }
                propagate(ACCUMULATOR_LOCATION);
                if changed {
                    worklist.push(succ_idx);
                }
            }
        }
        if !ok || registry.state_lists.is_empty() {
            continue;
        }

        // Build or reuse the `VirtualStateTable` and widen every construct meta guard
        // in this group so prototype setter checks cover all union keys.
        let group_info = if let Some((layout, _)) = inherited_layout {
            let mut guards_ok = true;
            for &cls in &members {
                if let Some((_, true, meta, _)) = local_metas.get_mut(&cls)
                    && meta.widen_guard_keys(&registry.union_keys).is_none()
                {
                    guards_ok = false;
                    break;
                }
            }
            if !guards_ok {
                continue;
            }
            GrowingGroupInfo {
                state_keys: Rc::clone(&layout.state_keys),
                state_shape_addrs: Rc::clone(&layout.state_shape_addrs),
                union_keys: Rc::from(registry.union_keys.as_slice()),
                table: None,
                existing_table_ptr: Some(layout.table_ptr),
            }
        } else {
            let Some(&rep_cls) = members.iter().find(|cls| local_metas.contains_key(*cls)) else {
                continue;
            };
            let Some((_, _, rep_meta, _)) = local_metas.get_mut(&rep_cls) else {
                continue;
            };
            let Some(table) =
                rep_meta.extend_with_states(&registry.state_lists, &registry.union_keys)
            else {
                continue;
            };
            let mut guards_ok = true;
            for &cls in &members {
                if cls == rep_cls {
                    continue;
                }
                if let Some((_, true, meta, _)) = local_metas.get_mut(&cls)
                    && meta.widen_guard_keys(&registry.union_keys).is_none()
                {
                    guards_ok = false;
                    break;
                }
            }
            if !guards_ok {
                continue;
            }
            let state_keys: Rc<[Rc<[PropertyKey]>]> =
                table.entries.iter().map(|e| Rc::clone(&e.keys)).collect();
            let state_shape_addrs: Rc<[usize]> =
                table.entries.iter().map(|e| e.final_shape_addr).collect();
            GrowingGroupInfo {
                state_keys,
                state_shape_addrs,
                union_keys: Rc::from(registry.union_keys.as_slice()),
                table: Some(Box::new(table)),
                existing_table_ptr: None,
            }
        };

        for &cls in &members {
            if let Some(spec) = candidates.get_mut(&cls) {
                spec.keys = Rc::clone(&group_info.union_keys);
                spec.growing = true;
            }
        }
        for (op_index, map) in in_masks.into_iter().enumerate() {
            for (cls, mask) in map {
                if mask != 0 {
                    op_states.insert((op_index, cls), mask);
                }
            }
        }
        growing_groups.insert(gkey, group_info);
    }

    (growing_groups, op_states)
}

/// Returns the set of candidate `ValueClasses` in `function` that escape and
/// therefore must remain heap-allocated.
#[allow(clippy::too_many_arguments)]
fn find_escaped_classes(
    function: &Function,
    selected: &Selected,
    classes: &ValueClasses,
    opaque: &FxHashSet<u32>,
    reachable: &[bool],
    can_return: &[bool],
    afters: &[[u32; super::VALUE_LOCATIONS]],
    candidates: &FxHashMap<u32, VirtualSpec>,
    growing_groups: &FxHashMap<(usize, DeferredKey), GrowingGroupInfo>,
    op_states: &FxHashMap<(usize, u32), u32>,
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
    if function.plan.has_virtual_arguments {
        for index in 2..=function.key.arguments + 1 {
            escape(&mut escaped, ValueClasses::input(index));
        }
    }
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

    // Collect loop intervals `(header_idx, header_pc, latch_pc)` so lazy
    // materialization never fires for a virtual live across an enclosing loop.
    let loops: Vec<(usize, u32, u32)> = ops
        .iter()
        .filter_map(|op| {
            let target = op.target?;
            (target <= op.pc)
                .then(|| index_of(target).map(|header_idx| (header_idx, target, op.pc)))
                .flatten()
        })
        .collect();

    // Pass 1: operation-level escape checks.
    for (op_index, op) in ops.iter().enumerate() {
        if !reachable[op_index] {
            continue;
        }
        let state = classes.state(op_index);

        // Loop kernels execute outside this frame's SSA tracking.
        if opaque.contains(&op.pc) {
            for &class in state {
                escape(&mut escaped, class);
            }
        }

        // Cold blocks that can never reach `Step::Return` (e.g. `throw` paths)
        // jump straight to `miss` during lowering, materializing any live virtuals.
        if !can_return[op_index] {
            continue;
        }

        // Guard against self-clobbering: if an op produces a virtual class `res`
        // that is still live in `state` before the op runs, escape it.
        if matches!(op.step, Step::Construct(_) | Step::Call(_)) {
            let res = classes.result(op_index, 0);
            if candidates.contains_key(&res) {
                let live_regs = function.plan.live_registers(op.pc);
                let live_before = (0..register_count)
                    .any(|r| live_regs & (1_u64 << r) != 0 && state[r] == res)
                    || (0..op.depth).any(|slot| state[MAX_REGISTERS + slot] == res)
                    || state[ACCUMULATOR_LOCATION] == res;
                if live_before {
                    escaped.insert(res);
                }
            }
        }

        match op.step {
            Step::This(_)
            | Step::Argument(_, _)
            | Step::Accumulator(_)
            | Step::FromAccumulator(_)
            | Step::Push(_)
            | Step::Pop(_)
            | Step::PopBinding
            | Step::DefVar(_)
            | Step::VirtualArguments(..)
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
                    if spec.growing
                        && let Some(group) = growing_groups.get(&spec.group_key())
                        && let Some(&mask) = op_states.get(&(op_index, class))
                    {
                        let inherited_slots = ic.native_inherited_slots();
                        let mut any_supported = false;
                        let mut bits = mask;
                        while bits != 0 {
                            let s = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            if group.state_keys[s].contains(&key)
                                || inherited_slots.iter().any(|entry| {
                                    entry.receiver_shape() == group.state_shape_addrs[s]
                                })
                            {
                                any_supported = true;
                                break;
                            }
                        }
                        if !any_supported {
                            escaped.insert(class);
                        }
                    } else if spec.growing {
                        escaped.insert(class);
                    } else {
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
            }
            Step::Store(target, src, ic_index) => {
                // Virtuals cannot be stored into another object's property (no nested virtuals).
                escape(&mut escaped, classes.register(op_index, src));
                let target_class = classes.register(op_index, target);
                if let Some(spec) = candidates.get(&target_class) {
                    let key: PropertyKey = function.code().ic[ic_index].name.clone().into();
                    if spec.growing {
                        if !growing_groups.contains_key(&spec.group_key())
                            || !op_states.contains_key(&(op_index, target_class))
                            || !spec.keys.contains(&key)
                        {
                            escaped.insert(target_class);
                        }
                    } else if !spec.keys.contains(&key) {
                        escaped.insert(target_class);
                    }
                }
            }
            Step::Construct(argc) => {
                let materializes = selected.boundary_calls.contains(&op.pc)
                    || matches!(
                        selected.constructs.get(&op.pc),
                        Some(ConstructSite::Ordinary(site))
                            if matches!(site.target, Call::Native(_, _, true, _))
                    );
                if materializes {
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
                            matches!(
                                target,
                                Call::Native(_, _, true, _) | Call::NativeVmFrame(..)
                            ) || (matches!(target, Call::SelfRecursive(_)) && self_materializes)
                        });
                    if materializes {
                        escape_live_state(
                            &mut escaped,
                            state,
                            function.plan.live_registers(op.pc),
                            op.depth,
                        );
                    } else if site.fn_call.is_none()
                        && !site.targets.is_empty()
                        && site
                            .targets
                            .iter()
                            .all(|target| matches!(target, Call::Inline(..)))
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
                                && (spec.growing
                                    || site.targets.iter().any(|target| {
                                        let Call::Inline(callee, callee_selected) = target else {
                                            return true;
                                        };
                                        callee_input_escapes(
                                            callee,
                                            callee_selected,
                                            input_idx,
                                            spec,
                                            self_materializes,
                                        )
                                    }))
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
                if let Some(allowed) = allowed_return_class {
                    if ret_class != allowed {
                        escape(&mut escaped, ret_class);
                    }
                } else if matches!(classes.origin(ret_class), Some(ClassOrigin::Input(_))) {
                    // Input virtuals must keep caller identity, so never live-materialize on return.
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

    // Pass 2: fixed-point CFG edge validation (virtual-to-virtual copies,
    // cold merge-loss lazy materialization, and loop root compaction limits).
    let mut live_locs: Vec<usize> = Vec::with_capacity(register_count + super::MAX_OPERANDS + 1);
    loop {
        let prev_len = escaped.len();

        for (pred_idx, pred_op) in ops.iter().enumerate() {
            if !reachable[pred_idx] || !can_return[pred_idx] {
                continue;
            }
            let after = &afters[pred_idx];
            let fallthrough = pred_op.step.falls_through().then_some(pred_op.next);
            for succ_pc in pred_op.target.into_iter().chain(fallthrough) {
                let Some(succ_idx) = index_of(succ_pc) else {
                    continue;
                };
                let succ_op = &ops[succ_idx];
                let succ_live = function.plan.live_registers(succ_pc);
                let succ_state = classes.state(succ_idx);
                live_locs.clear();
                for r in 0..register_count {
                    if succ_live & (1_u64 << r) != 0 {
                        live_locs.push(r);
                    }
                }
                for slot in 0..succ_op.depth {
                    live_locs.push(MAX_REGISTERS + slot);
                }
                live_locs.push(ACCUMULATOR_LOCATION);

                let pure_edge = is_pure_control_edge(pred_op, succ_pc);
                for &loc in &live_locs {
                    let src = after[loc];
                    let dst = succ_state[loc];
                    let src_ok =
                        src != 0 && candidates.contains_key(&src) && !escaped.contains(&src);
                    let dst_ok =
                        dst != 0 && candidates.contains_key(&dst) && !escaped.contains(&dst);
                    if dst_ok && src == dst {
                        continue;
                    }
                    if dst_ok && src_ok {
                        let compatible = candidates[&src].compatible_with(&candidates[&dst]);
                        let is_input = matches!(classes.origin(src), Some(ClassOrigin::Input(_)));
                        let aliased = live_locs
                            .iter()
                            .any(|&loc2| loc2 != loc && after[loc2] == src);
                        if !compatible || is_input || aliased {
                            escaped.insert(dst);
                        }
                    } else if dst_ok && !src_ok {
                        escaped.insert(dst);
                    } else if !dst_ok && src_ok {
                        let is_input = matches!(classes.origin(src), Some(ClassOrigin::Input(_)));
                        let identity_split = live_locs.iter().any(|&loc2| {
                            after[loc2] == src && {
                                let d2 = succ_state[loc2];
                                d2 != 0 && candidates.contains_key(&d2) && !escaped.contains(&d2)
                            }
                        });
                        let live_across_enclosing_loop =
                            loops.iter().any(|&(h_idx, h_pc, l_pc)| {
                                h_pc <= pred_op.pc
                                    && pred_op.pc <= l_pc
                                    && classes.state(h_idx).contains(&src)
                            });
                        if !pure_edge || is_input || identity_split || live_across_enclosing_loop {
                            escaped.insert(src);
                        }
                    }
                }
            }

            // Ensure `compact_loop_roots` never exceeds `MAX_LIVE_OWNERS`.
            if matches!(pred_op.step, Step::Jump)
                && let Some(target) = pred_op.target
                && target < pred_op.pc
                && let Some(target_idx) = index_of(target)
            {
                let target_live = function.plan.live_registers(target);
                let target_state = classes.state(target_idx);
                let mut total_slots = 0usize;
                let mut seen_virtuals: FxHashSet<u32> = FxHashSet::default();
                let mut count_loc = |loc: usize| {
                    let cls = target_state[loc];
                    if cls != 0 && candidates.contains_key(&cls) && !escaped.contains(&cls) {
                        if seen_virtuals.insert(cls) {
                            let spec = &candidates[&cls];
                            total_slots += spec.keys.len() + spec.deferred_field_count;
                        }
                    } else {
                        total_slots += 1;
                    }
                };
                for r in 0..register_count {
                    if target_live & (1_u64 << r) != 0 {
                        count_loc(r);
                    }
                }
                for slot in 0..pred_op.depth {
                    count_loc(MAX_REGISTERS + slot);
                }
                count_loc(ACCUMULATOR_LOCATION);
                if function.plan.lazy_vm_env {
                    total_slots += function.plan.own_scope_bindings as usize;
                }
                if total_slots > MAX_LIVE_OWNERS {
                    for cls in seen_virtuals {
                        escaped.insert(cls);
                    }
                }
            }
        }

        if escaped.len() == prev_len {
            break;
        }
    }

    escaped
}

/// Checks if an inlined `callee` returns a freshly constructed `FinalShapeInit`
/// object (possibly growing with post-construction stores and/or a deferred child)
/// on every `Step::Return` without letting it escape inside `callee`.
fn callee_return_virtual(
    callee: &Function,
    callee_selected: &Selected,
    self_materializes: bool,
) -> Option<CalleeReturnVirtual> {
    let opaque = plan_opaque_pcs(callee, callee_selected);
    let classes = callee.plan.value_classes(callee.key.arguments + 2, &opaque);
    let can_return = &callee.plan.can_return;

    let mut ret_class: Option<u32> = None;
    let mut return_indices: Vec<usize> = Vec::new();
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
            return_indices.push(op_index);
        }
    }
    let ret_class = ret_class?;
    let mut candidates = FxHashMap::default();
    let mut init_state_lists = FxHashMap::default();
    let mut extra_state_lists = FxHashMap::default();
    let mut local_metas = FxHashMap::default();
    let reachable = compute_reachable_ops(&callee.plan.operations, &opaque);
    let afters: Vec<_> = callee
        .plan
        .operations
        .iter()
        .enumerate()
        .map(|(idx, op)| classes.transfer_copy(idx, op))
        .collect();

    let gkey = match classes.origin(ret_class) {
        Some(ClassOrigin::Result(src_idx)) => {
            let src_op = &callee.plan.operations[src_idx];
            let (meta, deferred, init_lists, extra_lists, is_construct) = match src_op.step {
                Step::Construct(_) => {
                    let ConstructSite::Ordinary(site) =
                        callee_selected.constructs.get(&src_op.pc)?
                    else {
                        return None;
                    };
                    let meta = VirtualConstructMeta::prepare(site)?;
                    let deferred = detect_staged_deferred_child(site);
                    let init_keys = meta.template.keys.to_vec();
                    (meta, deferred, vec![init_keys], Vec::new(), true)
                }
                Step::Call(_) => {
                    let site = callee_selected.calls.get(&src_op.pc)?;
                    if site.boundary
                        || site.fn_call.is_some()
                        || site.targets.is_empty()
                        || !site.targets.iter().all(|t| matches!(t, Call::Inline(..)))
                    {
                        return None;
                    }
                    let mut combined: Option<CalleeReturnVirtual> = None;
                    for target in &site.targets {
                        let Call::Inline(sub_callee, sub_selected) = target else {
                            return None;
                        };
                        let crv =
                            callee_return_virtual(sub_callee, sub_selected, self_materializes)?;
                        match &mut combined {
                            None => combined = Some(crv),
                            Some(prev) => {
                                let prev_def = prev
                                    .deferred
                                    .as_ref()
                                    .map(|d| (&d.key, d.child_meta.template.final_shape_addr));
                                let cur_def = crv
                                    .deferred
                                    .as_ref()
                                    .map(|d| (&d.key, d.child_meta.template.final_shape_addr));
                                if prev.meta.base_shape_addr != crv.meta.base_shape_addr
                                    || prev_def != cur_def
                                {
                                    return None;
                                }
                                for ks in crv.exit_key_lists {
                                    if !prev.exit_key_lists.contains(&ks) {
                                        prev.exit_key_lists.push(ks);
                                    }
                                }
                                for ks in crv.all_key_lists {
                                    if !prev.all_key_lists.contains(&ks) {
                                        prev.all_key_lists.push(ks);
                                    }
                                }
                            }
                        }
                    }
                    let combined = combined?;
                    (
                        combined.meta,
                        combined.deferred,
                        combined.exit_key_lists,
                        combined.all_key_lists,
                        false,
                    )
                }
                _ => return None,
            };

            let deferred_key = deferred
                .as_ref()
                .map(|d| (d.key.clone(), d.child_meta.template.final_shape_addr));
            let deferred_field_count = deferred
                .as_ref()
                .map_or(0, |d| d.child_meta.template.keys.len());
            let spec = VirtualSpec {
                base_shape_addr: meta.base_shape_addr,
                final_shape_addr: meta.template.final_shape_addr,
                keys: Rc::clone(&meta.template.keys),
                deferred_key,
                deferred_field_count,
                growing: init_lists.len() > 1 || extra_lists.len() > 1,
            };
            let gkey = spec.group_key();
            candidates.insert(ret_class, spec);
            init_state_lists.insert(ret_class, init_lists);
            if !extra_lists.is_empty() {
                extra_state_lists.insert(ret_class, extra_lists);
            }
            local_metas.insert(ret_class, (src_op.pc, is_construct, meta, deferred));
            gkey
        }
        Some(ClassOrigin::Merge(_)) => {
            for (op_index, op) in callee.plan.operations.iter().enumerate() {
                if !can_return[op_index] {
                    continue;
                }
                match op.step {
                    Step::Construct(_) => {
                        if let Some(ConstructSite::Ordinary(site)) =
                            callee_selected.constructs.get(&op.pc)
                            && let Some(meta) = VirtualConstructMeta::prepare(site)
                        {
                            let deferred = detect_staged_deferred_child(site);
                            let deferred_key = deferred
                                .as_ref()
                                .map(|d| (d.key.clone(), d.child_meta.template.final_shape_addr));
                            let deferred_field_count = deferred
                                .as_ref()
                                .map_or(0, |d| d.child_meta.template.keys.len());
                            let class = classes.result(op_index, 0);
                            let spec = VirtualSpec {
                                base_shape_addr: meta.base_shape_addr,
                                final_shape_addr: meta.template.final_shape_addr,
                                keys: Rc::clone(&meta.template.keys),
                                deferred_key,
                                deferred_field_count,
                                growing: false,
                            };
                            init_state_lists.insert(class, vec![meta.template.keys.to_vec()]);
                            candidates.insert(class, spec);
                            local_metas.insert(class, (op.pc, true, meta, deferred));
                        }
                    }
                    Step::Call(_) => {
                        if let Some(site) = callee_selected.calls.get(&op.pc)
                            && !site.boundary
                            && site.fn_call.is_none()
                            && !site.targets.is_empty()
                            && site.targets.iter().all(|t| matches!(t, Call::Inline(..)))
                        {
                            let mut combined: Option<CalleeReturnVirtual> = None;
                            let mut all_ok = true;
                            for target in &site.targets {
                                let Call::Inline(sub_callee, sub_selected) = target else {
                                    all_ok = false;
                                    break;
                                };
                                let Some(crv) = callee_return_virtual(
                                    sub_callee,
                                    sub_selected,
                                    self_materializes,
                                ) else {
                                    all_ok = false;
                                    break;
                                };
                                match &mut combined {
                                    None => combined = Some(crv),
                                    Some(prev) => {
                                        let prev_def = prev.deferred.as_ref().map(|d| {
                                            (&d.key, d.child_meta.template.final_shape_addr)
                                        });
                                        let cur_def = crv.deferred.as_ref().map(|d| {
                                            (&d.key, d.child_meta.template.final_shape_addr)
                                        });
                                        if prev.meta.base_shape_addr != crv.meta.base_shape_addr
                                            || prev_def != cur_def
                                        {
                                            all_ok = false;
                                            break;
                                        }
                                        for ks in crv.exit_key_lists {
                                            if !prev.exit_key_lists.contains(&ks) {
                                                prev.exit_key_lists.push(ks);
                                            }
                                        }
                                        for ks in crv.all_key_lists {
                                            if !prev.all_key_lists.contains(&ks) {
                                                prev.all_key_lists.push(ks);
                                            }
                                        }
                                    }
                                }
                            }
                            if all_ok
                                && let Some(crv) = combined
                                && crv.all_key_lists.len() <= MAX_VIRTUAL_STATES
                            {
                                let deferred_key = crv.deferred.as_ref().map(|d| {
                                    (d.key.clone(), d.child_meta.template.final_shape_addr)
                                });
                                let deferred_field_count = crv
                                    .deferred
                                    .as_ref()
                                    .map_or(0, |d| d.child_meta.template.keys.len());
                                let growing =
                                    crv.exit_key_lists.len() > 1 || crv.all_key_lists.len() > 1;
                                let class = classes.result(op_index, 0);
                                let spec = VirtualSpec {
                                    base_shape_addr: crv.meta.base_shape_addr,
                                    final_shape_addr: crv.meta.template.final_shape_addr,
                                    keys: Rc::clone(&crv.meta.template.keys),
                                    deferred_key,
                                    deferred_field_count,
                                    growing,
                                };
                                init_state_lists.insert(class, crv.exit_key_lists);
                                if crv.all_key_lists.len() > 1 {
                                    extra_state_lists.insert(class, crv.all_key_lists);
                                }
                                candidates.insert(class, spec);
                                local_metas.insert(class, (op.pc, false, crv.meta, crv.deferred));
                            }
                        }
                    }
                    _ => {}
                }
            }
            if candidates.is_empty() {
                return None;
            }
            propagate_merge_virtuals(
                callee,
                &classes,
                &opaque,
                &reachable,
                can_return,
                &afters,
                &mut candidates,
            );
            candidates.get(&ret_class)?.group_key()
        }
        _ => return None,
    };

    let (growing_groups, op_states) = discover_growing_states(
        callee,
        &classes,
        &reachable,
        can_return,
        &afters,
        &mut candidates,
        &init_state_lists,
        &extra_state_lists,
        &mut local_metas,
        None,
    );

    let escaped = find_escaped_classes(
        callee,
        callee_selected,
        &classes,
        &opaque,
        &reachable,
        can_return,
        &afters,
        &candidates,
        &growing_groups,
        &op_states,
        Some(ret_class),
        self_materializes,
    );
    if escaped.contains(&ret_class) {
        return None;
    }

    let (meta, deferred) = if let Some((_, _, meta, deferred)) = local_metas.remove(&ret_class) {
        (meta, deferred)
    } else {
        local_metas
            .into_iter()
            .find_map(|(cls, (_, _, meta, deferred))| {
                candidates
                    .get(&cls)
                    .is_some_and(|spec| spec.group_key() == gkey)
                    .then_some((meta, deferred))
            })?
    };
    if let Some(group) = growing_groups.get(&gkey) {
        let mut exit_mask = 0u32;
        for &ret_idx in &return_indices {
            if let Some(&m) = op_states.get(&(ret_idx, ret_class)) {
                exit_mask |= m;
            }
        }
        let mut exit_key_lists = Vec::new();
        let mut bits = exit_mask;
        while bits != 0 {
            let s = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            exit_key_lists.push(group.state_keys[s].to_vec());
        }
        if exit_key_lists.is_empty() {
            return None;
        }
        let all_key_lists = group.state_keys.iter().map(|ks| ks.to_vec()).collect();
        Some(CalleeReturnVirtual {
            meta,
            deferred,
            exit_key_lists,
            all_key_lists,
        })
    } else {
        let keys = meta.template.keys.to_vec();
        Some(CalleeReturnVirtual {
            meta,
            deferred,
            exit_key_lists: vec![keys.clone()],
            all_key_lists: vec![keys],
        })
    }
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
    if callee_selected.materializes || input_idx >= callee.key.arguments + 2 || spec.growing {
        return true;
    }
    let opaque = plan_opaque_pcs(callee, callee_selected);
    let classes = callee.plan.value_classes(callee.key.arguments + 2, &opaque);
    let can_return = &callee.plan.can_return;
    let input_class = ValueClasses::input(input_idx);
    let mut candidates = FxHashMap::default();
    candidates.insert(input_class, spec.clone());
    let reachable = compute_reachable_ops(&callee.plan.operations, &opaque);
    let afters: Vec<_> = callee
        .plan
        .operations
        .iter()
        .enumerate()
        .map(|(idx, op)| classes.transfer_copy(idx, op))
        .collect();
    let empty_groups = FxHashMap::default();
    let empty_states = FxHashMap::default();
    let escaped = find_escaped_classes(
        callee,
        callee_selected,
        &classes,
        &opaque,
        &reachable,
        can_return,
        &afters,
        &candidates,
        &empty_groups,
        &empty_states,
        None,
        self_materializes,
    );
    escaped.contains(&input_class)
}

impl Emitter<'_, '_> {
    /// Pre-declares cached global and constant-object slot variables for slots
    /// loaded more than once or inside a loop body, so every `clobber()` /
    /// store / loop backedge sees and invalidates them uniformly.
    fn predeclare_global_values(&mut self, function: &Function, selected: &Selected) {
        const MAX_CACHED_GLOBALS: usize = 48;
        const MAX_CACHED_CONST_GLOBALS: usize = 64;
        fn collect_writes(
            function: &Function,
            selected: &Selected,
            written_globals: &mut FxHashSet<(usize, u32)>,
            stored_names: &mut FxHashSet<JsString>,
        ) {
            for op in &function.plan.operations {
                match op.step {
                    Step::Store(_, _, index) => {
                        stored_names.insert(function.code().ic[index].name.clone());
                    }
                    Step::StoreGlobal(_, _, Some(cache)) => {
                        if let Some(access) = function.global_slot(cache) {
                            written_globals.insert((access.object, access.field.index));
                        }
                    }
                    Step::StoreCapturedGlobal(_, BindingRef::Global { ic_index }) => {
                        if let Some(access) = function.global_slot(ic_index as usize) {
                            written_globals.insert((access.object, access.field.index));
                        }
                    }
                    Step::Call(_) => {
                        if let Some(site) = selected.calls.get(&op.pc) {
                            for call in &site.targets {
                                if let Call::Inline(callee, callee_selected) = call {
                                    collect_writes(
                                        callee,
                                        callee_selected,
                                        written_globals,
                                        stored_names,
                                    );
                                }
                            }
                        }
                    }
                    Step::Construct(_) => {
                        if let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                            && let Call::Inline(callee, callee_selected) = &site.target
                        {
                            collect_writes(callee, callee_selected, written_globals, stored_names);
                        }
                    }
                    _ => {}
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn collect_reads(
            function: &Function,
            selected: &Selected,
            in_loop: bool,
            skip_const_globals: &FxHashSet<(usize, u32)>,
            self_written_globals: &WrittenGlobals,
            stored_names: &FxHashSet<JsString>,
            input_const_objects: &[Option<JsObject>],
            counts: &mut FxHashMap<GlobalValueKey, (u32, bool, bool)>,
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
            let empty_opaque = FxHashSet::default();
            let classes = function
                .plan
                .value_classes(function.key.arguments + 2, &empty_opaque);
            let mut const_objs: FxHashMap<u32, JsObject> = FxHashMap::default();
            for (idx, opt) in input_const_objects.iter().enumerate() {
                if let Some(obj) = opt {
                    const_objs.insert(ValueClasses::input(idx), obj.clone());
                }
            }
            let is_self_written = |obj: usize, idx: u32| {
                matches!(
                    self_written_globals,
                    WrittenGlobals::Slots(slots) if slots.contains(&(obj, idx))
                )
            };
            for (op_index, op) in function.plan.operations.iter().enumerate() {
                let op_in_loop = in_loop || loops.iter().any(|range| range.contains(&op.pc));
                match op.step {
                    Step::Global(_, _, Some(cache)) => {
                        if let Some((access, snapshot)) = function.global_slot_with_snapshot(cache)
                        {
                            let key = (
                                holder_key(access.object, &access.field, 0),
                                access.field.index,
                            );
                            let not_written = !skip_const_globals
                                .contains(&(access.object, access.field.index))
                                && !is_self_written(access.object, access.field.index);
                            let is_const = not_written
                                && (function.global_primitive_const(cache).is_some()
                                    || snapshot.is_some());
                            let entry = counts.entry(key).or_insert((0, false, true));
                            entry.0 = entry.0.saturating_add(1);
                            entry.1 |= op_in_loop;
                            entry.2 &= is_const;
                            if not_written
                                && let Some(val) = snapshot
                                && let Some(obj) = val.as_object()
                            {
                                let dst_class = classes.result(op_index, 0);
                                if dst_class != 0 {
                                    const_objs.insert(dst_class, obj);
                                }
                            }
                        }
                    }
                    Step::CaptureGlobalLocator(Some(_), _, Some(cache)) => {
                        if let Some(access) = function.global_slot(cache) {
                            let key = (
                                holder_key(access.object, &access.field, 0),
                                access.field.index,
                            );
                            let entry = counts.entry(key).or_insert((0, false, true));
                            entry.0 = entry.0.saturating_add(1);
                            entry.1 |= op_in_loop;
                            entry.2 = false;
                        }
                    }
                    Step::Load(_, src, index) => {
                        let src_class = classes.register(op_index, src);
                        if let Some(recv_obj) = const_objs.get(&src_class).cloned() {
                            let name = &function.code().ic[index].name;
                            let prop_key: PropertyKey = name.clone().into();
                            if !stored_names.contains(name)
                                && let Some((access, const_val)) =
                                    function.const_object_slot(&recv_obj, &prop_key)
                                && !skip_const_globals
                                    .contains(&(access.object, access.field.index))
                                && !is_self_written(access.object, access.field.index)
                            {
                                let key = (
                                    holder_key(access.object, &access.field, 0),
                                    access.field.index,
                                );
                                let entry = counts.entry(key).or_insert((0, false, true));
                                entry.0 = entry.0.saturating_add(1);
                                entry.1 |= op_in_loop;
                                if let ConstSlotValue::Snapshot(val) = const_val
                                    && let Some(val_obj) = val.as_object()
                                {
                                    let dst_class = classes.result(op_index, 0);
                                    if dst_class != 0 {
                                        const_objs.insert(dst_class, val_obj);
                                    }
                                }
                            }
                        }
                    }
                    Step::Call(argc) => {
                        if let Some(site) = selected.calls.get(&op.pc) {
                            let first = op.depth - argc - 2;
                            let callee_inputs: Vec<Option<JsObject>> = if site.fn_call.is_some() {
                                let mut v = Vec::with_capacity(argc.saturating_sub(1) + 2);
                                if argc >= 1 {
                                    let c = classes.operand(op_index, first + 2);
                                    v.push(const_objs.get(&c).cloned());
                                } else {
                                    v.push(None);
                                }
                                v.push(None);
                                if argc >= 2 {
                                    for slot in (first + 3)..op.depth {
                                        let c = classes.operand(op_index, slot);
                                        v.push(const_objs.get(&c).cloned());
                                    }
                                }
                                v
                            } else {
                                (first..op.depth)
                                    .map(|slot| {
                                        let c = classes.operand(op_index, slot);
                                        const_objs.get(&c).cloned()
                                    })
                                    .collect()
                            };
                            for call in &site.targets {
                                if let Call::Inline(callee, callee_selected) = call {
                                    collect_reads(
                                        callee,
                                        callee_selected,
                                        op_in_loop,
                                        skip_const_globals,
                                        self_written_globals,
                                        stored_names,
                                        &callee_inputs,
                                        counts,
                                    );
                                }
                            }
                        }
                    }
                    Step::Construct(_) => {
                        if let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                            && let Call::Inline(callee, callee_selected) = &site.target
                        {
                            collect_reads(
                                callee,
                                callee_selected,
                                op_in_loop,
                                skip_const_globals,
                                self_written_globals,
                                stored_names,
                                &[],
                                counts,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }

        collect_writes(
            function,
            selected,
            &mut self.skip_const_globals,
            &mut self.self_stored_names,
        );
        let mut counts = FxHashMap::default();
        collect_reads(
            function,
            selected,
            false,
            &self.skip_const_globals,
            &self.self_written_globals,
            &self.self_stored_names,
            &[],
            &mut counts,
        );
        let mut const_chosen: Vec<_> = Vec::new();
        let mut mut_chosen: Vec<_> = Vec::new();
        for (key, (count, in_loop, always_const)) in counts {
            if !(in_loop || count >= 2 || always_const) {
                continue;
            }
            if always_const {
                const_chosen.push((key, count, in_loop));
            } else {
                mut_chosen.push((key, count, in_loop));
            }
        }
        const_chosen.sort_unstable_by_key(|&(key, count, in_loop)| {
            (std::cmp::Reverse(in_loop), std::cmp::Reverse(count), key)
        });
        const_chosen.truncate(MAX_CACHED_CONST_GLOBALS);
        mut_chosen.sort_unstable_by_key(|&(key, count, in_loop)| {
            (std::cmp::Reverse(in_loop), std::cmp::Reverse(count), key)
        });
        mut_chosen.truncate(MAX_CACHED_GLOBALS);
        if const_chosen.is_empty() && mut_chosen.is_empty() {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        if !const_chosen.is_empty() {
            let mask_var = self.builder.declare_var(WORD);
            self.builder.def_var(mask_var, zero);
            self.const_global_valid_mask = Some(mask_var);
            for (bit_idx, (key, _, _)) in const_chosen.into_iter().enumerate() {
                let (hkey, slot_index) = key;
                let bit_mask = 1u64 << bit_idx;
                self.const_global_bits.insert(key, bit_mask);
                if hkey.1 == Shape::JIT_SHARED_TAG {
                    self.const_global_shared_mask |= bit_mask;
                    *self
                        .const_global_shared_by_slot
                        .entry((hkey.2, slot_index))
                        .or_default() |= bit_mask;
                }
                *self
                    .const_global_by_object_slot
                    .entry((hkey.0, slot_index))
                    .or_default() |= bit_mask;
            }
        }
        for (key, _, _) in mut_chosen {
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

    /// Pre-declares a single 64-bit validity bitmask for inherited prototype
    /// slots loaded inside loops or multiple times, so repeated method lookups
    /// skip prototype holder checks and slot value loads/comparisons once verified.
    fn predeclare_inherited_values(&mut self, function: &Function, selected: &Selected) {
        const MAX_CACHED_INHERITED: usize = 64;
        fn collect(
            function: &Function,
            selected: &Selected,
            in_loop: bool,
            counts: &mut FxHashMap<InheritedValueKey, (u32, bool, JsString)>,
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
            let ic_table = &function.code().ic;
            for op in &function.plan.operations {
                let op_in_loop = in_loop || loops.iter().any(|range| range.contains(&op.pc));
                match op.step {
                    Step::Load(_, _, index) => {
                        let prop_name = &ic_table[index].name;
                        for entry in ic_table[index].native_inherited_slots() {
                            let entry_bits = entry.value_bits();
                            let entry_owning = (entry_bits & JsValue::JIT_KIND_MASK)
                                >= JsValue::JIT_FIRST_POINTER_TAG;
                            if !entry_owning {
                                continue;
                            }
                            let chain = entry
                                .chain_cell
                                .as_ref()
                                .map_or(0, |cell| cell.valid_ptr() as usize);
                            let hkey = holder_key(entry.prototype, &entry.field, chain);
                            let key = (hkey, entry.field.index, entry_bits);
                            let slot = counts
                                .entry(key)
                                .or_insert_with(|| (0, false, prop_name.clone()));
                            slot.0 = slot.0.saturating_add(1);
                            slot.1 |= op_in_loop;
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
        let mut chosen: Vec<_> = counts.into_iter().collect();
        chosen.sort_unstable_by_key(|(key, (count, in_loop, _))| {
            (std::cmp::Reverse(*in_loop), std::cmp::Reverse(*count), *key)
        });
        chosen.truncate(MAX_CACHED_INHERITED);
        if chosen.is_empty() {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        let mask_var = self.builder.declare_var(WORD);
        self.builder.def_var(mask_var, zero);
        self.inherited_valid_mask = Some(mask_var);
        for (bit_idx, (key, (_, _, name))) in chosen.into_iter().enumerate() {
            let bit_mask = 1u64 << bit_idx;
            let (hkey, slot_index, _) = key;
            self.inherited_values.insert(key, bit_mask);
            if hkey.1 == Shape::JIT_SHARED_TAG {
                self.inherited_shared_mask |= bit_mask;
                *self
                    .inherited_shared_by_slot
                    .entry((hkey.2, slot_index))
                    .or_default() |= bit_mask;
            }
            *self
                .inherited_by_object_slot
                .entry((hkey.0, slot_index))
                .or_default() |= bit_mask;
            *self.inherited_by_name.entry(name).or_default() |= bit_mask;
        }
    }

    fn create_block(&mut self) -> Block {
        let block = self.builder.create_block();
        if self.cold {
            self.builder.set_cold_block(block);
        }
        block
    }

    fn bump_const_gen(&mut self) {
        let gen_ptr = self.word(self.const_gen_addr);
        let cur_gen = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), gen_ptr, 0);
        let next_gen = self.builder.ins().iadd_imm(cur_gen, 1);
        self.builder
            .ins()
            .store(MemFlags::trusted(), next_gen, gen_ptr, 0);
    }

    /// Loads cached validity bitmasks from `ConstMaskCache` if `Tier::const_gen`
    /// matches `cache.generation`, otherwise zeroes them branchlessly.
    /// Returns the loaded `Tier::const_gen` value when `const_mask_cache_addr != 0`.
    fn load_const_masks_from_cache(&mut self) -> Option<Value> {
        self.known_valid_masks = KnownValidMasks::default();
        let zero = self.word(0);
        if let Some(dirty) = self.const_mask_dirty {
            self.builder.def_var(dirty, zero);
        }
        if self.const_mask_cache_addr == 0 {
            for mask_var in [
                self.const_global_valid_mask,
                self.inherited_valid_mask,
                self.instanceof_valid_mask,
            ]
            .into_iter()
            .flatten()
            {
                self.builder.def_var(mask_var, zero);
            }
            return None;
        }
        let gen_ptr = self.word(self.const_gen_addr);
        let act_gen = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), gen_ptr, 0);
        if let Some(entry_gen) = self.const_mask_entry_gen {
            self.builder.def_var(entry_gen, act_gen);
        }
        let cache_ptr = self.word(self.const_mask_cache_addr);
        let cache_gen = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cache_ptr,
            offset_of!(ConstMaskCache, generation) as i32,
        );
        let same = self.builder.ins().icmp(IntCC::Equal, act_gen, cache_gen);
        if let Some(mask_var) = self.const_global_valid_mask {
            if self.const_global_cacheable_mask != 0 {
                let cached = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    cache_ptr,
                    offset_of!(ConstMaskCache, const_global_mask) as i32,
                );
                let mask = self.builder.ins().select(same, cached, zero);
                self.builder.def_var(mask_var, mask);
            } else {
                self.builder.def_var(mask_var, zero);
            }
        }
        if let Some(mask_var) = self.inherited_valid_mask {
            if self.inherited_cacheable_mask != 0 {
                let cached = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    cache_ptr,
                    offset_of!(ConstMaskCache, inherited_mask) as i32,
                );
                let mask = self.builder.ins().select(same, cached, zero);
                self.builder.def_var(mask_var, mask);
            } else {
                self.builder.def_var(mask_var, zero);
            }
        }
        if let Some(mask_var) = self.instanceof_valid_mask {
            let cached = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(ConstMaskCache, instanceof_mask) as i32,
            );
            let mask = self.builder.ins().select(same, cached, zero);
            self.builder.def_var(mask_var, mask);
        }
        if let Some((_, holder_var)) = self.primary_holder {
            let cached = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(ConstMaskCache, primary_holder_data) as i32,
            );
            let data = self.builder.ins().select(same, cached, zero);
            self.builder.def_var(holder_var, data);
        }
        Some(act_gen)
    }

    fn mark_const_mask_dirty(&mut self) {
        if let Some(dirty) = self.const_mask_dirty {
            let one = self.word(1);
            self.builder.def_var(dirty, one);
        }
    }

    fn masked_const_var(
        &mut self,
        mask_var: Option<Variable>,
        cacheable_mask: u64,
        zero: Value,
    ) -> Value {
        let Some(var) = mask_var else {
            return zero;
        };
        if cacheable_mask == 0 {
            return zero;
        }
        let val = self.builder.use_var(var);
        if cacheable_mask == u64::MAX {
            val
        } else {
            self.builder.ins().band_imm(val, cacheable_mask as i64)
        }
    }

    /// Flushes newly verified local mask bits into `ConstMaskCache` once (at
    /// return or before self-recursion) if `dirty != 0` and `Tier::const_gen`
    /// has not changed since `const_mask_entry_gen`.
    fn flush_const_mask_cache(&mut self) {
        let (Some(dirty_var), Some(entry_gen_var)) =
            (self.const_mask_dirty, self.const_mask_entry_gen)
        else {
            return;
        };
        let dirty = self.builder.use_var(dirty_var);
        let flush = self.builder.create_block();
        self.builder.set_cold_block(flush);
        let done = self.create_block();
        self.builder.ins().brif(dirty, flush, &[], done, &[]);

        self.builder.switch_to_block(flush);
        let gen_ptr = self.word(self.const_gen_addr);
        let act_gen = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), gen_ptr, 0);
        let entry_gen = self.builder.use_var(entry_gen_var);
        let unchanged = self.builder.ins().icmp(IntCC::Equal, act_gen, entry_gen);
        let do_flush = self.builder.create_block();
        self.builder.set_cold_block(do_flush);
        self.builder.ins().brif(unchanged, do_flush, &[], done, &[]);

        self.builder.switch_to_block(do_flush);
        let zero = self.word(0);
        let cache_ptr = self.word(self.const_mask_cache_addr);
        let cache_gen = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cache_ptr,
            offset_of!(ConstMaskCache, generation) as i32,
        );
        let same = self.builder.ins().icmp(IntCC::Equal, act_gen, cache_gen);
        let merge = self.builder.create_block();
        self.builder.set_cold_block(merge);
        let reset = self.builder.create_block();
        self.builder.set_cold_block(reset);
        self.builder.ins().brif(same, merge, &[], reset, &[]);

        self.builder.switch_to_block(reset);
        self.builder.ins().store(
            MemFlags::trusted(),
            act_gen,
            cache_ptr,
            offset_of!(ConstMaskCache, generation) as i32,
        );
        let cg = self.masked_const_var(
            self.const_global_valid_mask,
            self.const_global_cacheable_mask,
            zero,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            cg,
            cache_ptr,
            offset_of!(ConstMaskCache, const_global_mask) as i32,
        );
        let inh = self.masked_const_var(
            self.inherited_valid_mask,
            self.inherited_cacheable_mask,
            zero,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            inh,
            cache_ptr,
            offset_of!(ConstMaskCache, inherited_mask) as i32,
        );
        let io = self.masked_const_var(self.instanceof_valid_mask, u64::MAX, zero);
        self.builder.ins().store(
            MemFlags::trusted(),
            io,
            cache_ptr,
            offset_of!(ConstMaskCache, instanceof_mask) as i32,
        );
        let ph = self
            .primary_holder
            .map_or(zero, |(_, var)| self.builder.use_var(var));
        self.builder.ins().store(
            MemFlags::trusted(),
            ph,
            cache_ptr,
            offset_of!(ConstMaskCache, primary_holder_data) as i32,
        );
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(merge);
        if let Some(mask_var) = self.const_global_valid_mask
            && self.const_global_cacheable_mask != 0
        {
            let prev = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(ConstMaskCache, const_global_mask) as i32,
            );
            let cur = self.masked_const_var(Some(mask_var), self.const_global_cacheable_mask, zero);
            let merged = self.builder.ins().bor(prev, cur);
            self.builder.ins().store(
                MemFlags::trusted(),
                merged,
                cache_ptr,
                offset_of!(ConstMaskCache, const_global_mask) as i32,
            );
        }
        if let Some(mask_var) = self.inherited_valid_mask
            && self.inherited_cacheable_mask != 0
        {
            let prev = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(ConstMaskCache, inherited_mask) as i32,
            );
            let cur = self.masked_const_var(Some(mask_var), self.inherited_cacheable_mask, zero);
            let merged = self.builder.ins().bor(prev, cur);
            self.builder.ins().store(
                MemFlags::trusted(),
                merged,
                cache_ptr,
                offset_of!(ConstMaskCache, inherited_mask) as i32,
            );
        }
        if let Some(mask_var) = self.instanceof_valid_mask {
            let prev = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(ConstMaskCache, instanceof_mask) as i32,
            );
            let cur = self.builder.use_var(mask_var);
            let merged = self.builder.ins().bor(prev, cur);
            self.builder.ins().store(
                MemFlags::trusted(),
                merged,
                cache_ptr,
                offset_of!(ConstMaskCache, instanceof_mask) as i32,
            );
        }
        if let Some((_, holder_var)) = self.primary_holder {
            let prev = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(ConstMaskCache, primary_holder_data) as i32,
            );
            let cur = self.builder.use_var(holder_var);
            let has_cur = self.builder.ins().icmp_imm(IntCC::NotEqual, cur, 0);
            let merged = self.builder.ins().select(has_cur, cur, prev);
            self.builder.ins().store(
                MemFlags::trusted(),
                merged,
                cache_ptr,
                offset_of!(ConstMaskCache, primary_holder_data) as i32,
            );
        }
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
        let zero_dirty = self.word(0);
        self.builder.def_var(dirty_var, zero_dirty);
    }

    fn predeclare_array_proto_clean(&mut self, function: &Function, selected: &Selected) {
        fn find_push_key(
            function: &Function,
            selected: &Selected,
        ) -> Option<(usize, usize, usize)> {
            if selected
                .intrinsics
                .values()
                .any(|&(_, kind)| kind == Intrinsic::ArrayPush)
                && let Some((_, chain, array_proto, object_proto)) =
                    ArrayProtoMeta::new(&function.realm).inline_fast_ptrs()
            {
                return Some((chain, array_proto, object_proto));
            }
            for site in selected.calls.values() {
                for call in &site.targets {
                    if let Call::Inline(callee, callee_selected) = call
                        && let Some(key) = find_push_key(callee, callee_selected)
                    {
                        return Some(key);
                    }
                }
            }
            for site in selected.constructs.values() {
                if let ConstructSite::Ordinary(site) = site
                    && let Call::Inline(callee, callee_selected) = &site.target
                    && let Some(key) = find_push_key(callee, callee_selected)
                {
                    return Some(key);
                }
            }
            None
        }
        let Some(key) = find_push_key(function, selected) else {
            return;
        };
        let zero = self.builder.ins().iconst(WORD, 0);
        let flag = self.builder.declare_var(WORD);
        self.builder.def_var(flag, zero);
        self.array_proto_clean = Some((key, flag));
    }

    fn predeclare_instanceof_valid(&mut self, function: &Function, selected: &Selected) {
        fn has_instanceof(function: &Function, selected: &Selected) -> bool {
            if function
                .plan
                .operations
                .iter()
                .any(|op| matches!(op.step, Step::InstanceOf(..)))
            {
                return true;
            }
            for site in selected.calls.values() {
                for call in &site.targets {
                    if let Call::Inline(callee, callee_selected) = call
                        && has_instanceof(callee, callee_selected)
                    {
                        return true;
                    }
                }
            }
            for site in selected.constructs.values() {
                if let ConstructSite::Ordinary(site) = site
                    && let Call::Inline(callee, callee_selected) = &site.target
                    && has_instanceof(callee, callee_selected)
                {
                    return true;
                }
            }
            false
        }
        if !has_instanceof(function, selected) {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        let mask_var = self.builder.declare_var(WORD);
        self.builder.def_var(mask_var, zero);
        self.instanceof_valid_mask = Some(mask_var);
    }

    fn predeclare_primary_holder(&mut self, function: &Function, selected: &Selected) {
        fn find_primary_holder(
            function: &Function,
            selected: &Selected,
            const_global_bits: &FxHashMap<GlobalValueKey, u64>,
        ) -> Option<HolderKey> {
            for op in &function.plan.operations {
                match op.step {
                    Step::Global(_, _, Some(cache))
                    | Step::CaptureGlobalLocator(Some(_), _, Some(cache)) => {
                        if let Some(access) = function.global_slot(cache) {
                            let hkey = holder_key(access.object, &access.field, 0);
                            if !const_global_bits.contains_key(&(hkey, access.field.index)) {
                                return Some(hkey);
                            }
                        }
                    }
                    Step::StoreGlobal(_, _, Some(cache)) => {
                        if let Some(access) = function.global_writable_slot(cache) {
                            return Some(holder_key(access.object, &access.field, 0));
                        }
                    }
                    Step::StoreCapturedGlobal(_, BindingRef::Global { ic_index }) => {
                        if let Some(access) = function.global_writable_slot(ic_index as usize) {
                            return Some(holder_key(access.object, &access.field, 0));
                        }
                    }
                    _ => {}
                }
            }
            for site in selected.calls.values() {
                for call in &site.targets {
                    if let Call::Inline(callee, callee_selected) = call
                        && let Some(hkey) =
                            find_primary_holder(callee, callee_selected, const_global_bits)
                    {
                        return Some(hkey);
                    }
                }
            }
            for site in selected.constructs.values() {
                if let ConstructSite::Ordinary(site) = site
                    && let Call::Inline(callee, callee_selected) = &site.target
                    && let Some(hkey) =
                        find_primary_holder(callee, callee_selected, const_global_bits)
                {
                    return Some(hkey);
                }
            }
            None
        }
        let Some(hkey) = find_primary_holder(function, selected, &self.const_global_bits) else {
            return;
        };
        let zero = self.builder.ins().iconst(WORD, 0);
        let var = *self.holders.entry(hkey).or_insert_with(|| {
            let var = self.builder.declare_var(WORD);
            self.builder.def_var(var, zero);
            var
        });
        self.primary_holder = Some((hkey, var));
    }

    fn clobber_local_instanceof_valid(&mut self) {
        self.known_valid_masks.instanceof = 0;
        if let Some(mask_var) = self.instanceof_valid_mask {
            let zero = self.builder.ins().iconst(WORD, 0);
            self.builder.def_var(mask_var, zero);
        }
    }

    fn clobbered_masks_for_written(
        &self,
        written_globals: &WrittenGlobals,
        written_properties: &WrittenProperties,
    ) -> KnownValidMasks {
        let mut const_global = match written_globals {
            WrittenGlobals::All => u64::MAX,
            WrittenGlobals::Slots(slots) => {
                let mut mask = 0u64;
                for slot in slots {
                    if let Some(&bits) = self.const_global_by_object_slot.get(slot) {
                        mask |= bits;
                    }
                }
                mask
            }
        };
        if !written_properties.is_empty() {
            const_global |= self.const_global_shared_mask;
        }
        let mut inherited = match written_properties {
            WrittenProperties::All => u64::MAX,
            WrittenProperties::Names(names) => {
                let mut mask = 0u64;
                for name in names {
                    if let Some(&bits) = self.inherited_by_name.get(name) {
                        mask |= bits;
                    }
                }
                mask
            }
        };
        if !written_properties.is_empty() {
            inherited |= self.inherited_shared_mask;
        }
        match written_globals {
            WrittenGlobals::All => inherited = u64::MAX,
            WrittenGlobals::Slots(slots) => {
                for slot in slots {
                    if let Some(&bits) = self.inherited_by_object_slot.get(slot) {
                        inherited |= bits;
                    }
                }
            }
        }
        let instanceof = if written_properties.contains(&PROTOTYPE) {
            u64::MAX
        } else {
            0
        };
        KnownValidMasks {
            const_global,
            inherited,
            instanceof,
        }
    }

    fn step_clobbered_masks(
        &self,
        function: &Gc<Function>,
        selected: &Selected,
        op: &Operation,
        loop_sites: &FxHashMap<u32, &super::super::loops::Site>,
    ) -> KnownValidMasks {
        if loop_sites.contains_key(&op.pc) {
            return KnownValidMasks::ALL;
        }
        match op.step {
            Step::This(_)
            | Step::Argument(..)
            | Step::Accumulator(_)
            | Step::FromAccumulator(_)
            | Step::Push(_)
            | Step::Pop(_)
            | Step::Load(..)
            | Step::Length(..)
            | Step::EmptyObject(_)
            | Step::NewArray(_)
            | Step::NewI32Array(..)
            | Step::Concat3(..)
            | Step::LoadIndexed(..)
            | Step::Global(..)
            | Step::CaptureGlobalLocator(..)
            | Step::PopBinding
            | Step::Captured(..)
            | Step::StoreCaptured(..)
            | Step::CaptureCapturedLocator(..)
            | Step::GetFunction(..)
            | Step::VirtualArguments(..)
            | Step::Literal(..)
            | Step::TypeOf(_)
            | Step::Remainder(..)
            | Step::Equal(..)
            | Step::Not(_)
            | Step::Negate(_)
            | Step::Int32(..)
            | Step::CaseBranch(..)
            | Step::Primitive(_)
            | Step::Jump
            | Step::LoopIteration
            | Step::CheckReturn
            | Step::Return
            | Step::StoreCapturedGlobal(_, BindingRef::Captured { .. }) => {
                KnownValidMasks::default()
            }
            Step::InstanceOf(..) => KnownValidMasks {
                const_global: 0,
                inherited: 0,
                instanceof: u64::MAX,
            },
            Step::StoreGlobal(_, _, Some(cache)) => {
                let const_global = if let Some(access) = function.global_writable_slot(cache) {
                    self.const_global_by_object_slot
                        .get(&(access.object, access.field.index))
                        .copied()
                        .unwrap_or(0)
                } else {
                    u64::MAX
                };
                KnownValidMasks {
                    const_global,
                    inherited: 0,
                    instanceof: 0,
                }
            }
            Step::StoreGlobal(_, _, None) => KnownValidMasks {
                const_global: u64::MAX,
                inherited: 0,
                instanceof: 0,
            },
            Step::StoreCapturedGlobal(_, BindingRef::Global { ic_index }) => {
                let const_global =
                    if let Some(access) = function.global_writable_slot(ic_index as usize) {
                        self.const_global_by_object_slot
                            .get(&(access.object, access.field.index))
                            .copied()
                            .unwrap_or(0)
                    } else {
                        u64::MAX
                    };
                KnownValidMasks {
                    const_global,
                    inherited: 0,
                    instanceof: 0,
                }
            }
            Step::Store(_, _, index) => {
                if self.allow_speculate_ic
                    && is_speculative_store_ic(&self.ic_fallback_sites, function, op.pc, index)
                {
                    let name = &function.code().ic[index].name;
                    KnownValidMasks {
                        const_global: self.const_global_shared_mask,
                        inherited: self.inherited_by_name.get(name).copied().unwrap_or(0),
                        instanceof: if *name == PROTOTYPE { u64::MAX } else { 0 },
                    }
                } else {
                    KnownValidMasks::ALL
                }
            }
            Step::StoreIndexed(..) => KnownValidMasks {
                const_global: self.const_global_shared_mask,
                inherited: self
                    .inherited_by_name
                    .get(&StaticJsStrings::LENGTH)
                    .copied()
                    .unwrap_or(0),
                instanceof: 0,
            },
            Step::Call(_) => {
                if let Some(site) = selected.calls.get(&op.pc) {
                    if site.boundary {
                        return KnownValidMasks::ALL;
                    }
                    let mut clobbered = KnownValidMasks::default();
                    for target in &site.targets {
                        let target_clobber = match target {
                            Call::Inline(_, callee_sel) => {
                                if callee_sel.preserves_shapes {
                                    self.clobbered_masks_for_written(
                                        &callee_sel.written_globals,
                                        &callee_sel.written_properties,
                                    )
                                } else {
                                    KnownValidMasks::ALL
                                }
                            }
                            Call::SelfRecursive(..) => {
                                if self.self_preserves_shapes {
                                    self.clobbered_masks_for_written(
                                        &self.self_written_globals,
                                        &self.self_written_properties,
                                    )
                                } else {
                                    KnownValidMasks::ALL
                                }
                            }
                            Call::Native(_, _, _, shape_target) => {
                                if let Some(st) = shape_target {
                                    self.clobbered_masks_for_written(
                                        &st.written_globals,
                                        &st.written_properties,
                                    )
                                } else {
                                    KnownValidMasks::ALL
                                }
                            }
                            Call::NativeVmFrame(..) => KnownValidMasks::ALL,
                        };
                        clobbered = clobbered.union(target_clobber);
                    }
                    clobbered
                } else if let Some((_, kind)) = selected.intrinsics.get(&op.pc) {
                    if matches!(kind, Intrinsic::ArrayPush | Intrinsic::ArrayPop) {
                        KnownValidMasks {
                            const_global: self.const_global_shared_mask,
                            inherited: self
                                .inherited_by_name
                                .get(&StaticJsStrings::LENGTH)
                                .copied()
                                .unwrap_or(0),
                            instanceof: 0,
                        }
                    } else {
                        KnownValidMasks::default()
                    }
                } else {
                    KnownValidMasks::ALL
                }
            }
            Step::Construct(_) => {
                if let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                    && let Call::Inline(_, callee_sel) = &site.target
                    && callee_sel.preserves_shapes
                {
                    self.clobbered_masks_for_written(
                        &callee_sel.written_globals,
                        &callee_sel.written_properties,
                    )
                } else {
                    KnownValidMasks::ALL
                }
            }
            Step::StoreCapturedGlobal(_, BindingRef::Declarative { .. })
            | Step::DefineOwnProperty(..)
            | Step::PushArray(..)
            | Step::PutLexical(..)
            | Step::DefInitVar(..)
            | Step::DefVar(_)
            | Step::Interpret => KnownValidMasks::ALL,
        }
    }

    fn step_loop_slot_mutation(
        &self,
        function: &Gc<Function>,
        selected: &Selected,
        op: &Operation,
        loop_sites: &FxHashMap<u32, &super::super::loops::Site>,
        mutated: &mut SlotCacheMutation,
        clobbers_shapes: &mut bool,
    ) {
        if matches!(mutated, SlotCacheMutation::All) {
            *clobbers_shapes = true;
            return;
        }
        if loop_sites.contains_key(&op.pc) {
            mutated.record_all();
            *clobbers_shapes = true;
            return;
        }
        match op.step {
            Step::This(_)
            | Step::Argument(..)
            | Step::Accumulator(_)
            | Step::FromAccumulator(_)
            | Step::Push(_)
            | Step::Pop(_)
            | Step::Load(..)
            | Step::Length(..)
            | Step::EmptyObject(_)
            | Step::NewArray(_)
            | Step::NewI32Array(..)
            | Step::Concat3(..)
            | Step::LoadIndexed(..)
            | Step::Global(..)
            | Step::CaptureGlobalLocator(..)
            | Step::PopBinding
            | Step::Captured(..)
            | Step::StoreCaptured(..)
            | Step::CaptureCapturedLocator(..)
            | Step::GetFunction(..)
            | Step::VirtualArguments(..)
            | Step::Literal(..)
            | Step::TypeOf(_)
            | Step::InstanceOf(..)
            | Step::Remainder(..)
            | Step::Equal(..)
            | Step::Not(_)
            | Step::Negate(_)
            | Step::Int32(..)
            | Step::CaseBranch(..)
            | Step::Primitive(_)
            | Step::Jump
            | Step::LoopIteration
            | Step::CheckReturn
            | Step::Return
            | Step::StoreCapturedGlobal(_, BindingRef::Captured { .. }) => {}
            Step::Store(_, _, index) => {
                if self.allow_speculate_ic
                    && is_speculative_store_ic(&self.ic_fallback_sites, function, op.pc, index)
                {
                    mutated.record_key(&function.code().ic[index].name);
                } else {
                    mutated.record_all();
                    *clobbers_shapes = true;
                }
            }
            Step::StoreIndexed(..) => {
                mutated.record_index_or_length();
            }
            Step::StoreGlobal(_, _, Some(cache)) => {
                if self.allow_speculate_ic
                    && !self
                        .ic_fallback_sites
                        .contains(&(function.code().debug_id, op.pc))
                    && function.global_writable_slot(cache).is_some()
                {
                    mutated.record_key(&function.code().ic[cache].name);
                } else {
                    mutated.record_all();
                    *clobbers_shapes = true;
                }
            }
            Step::StoreCapturedGlobal(_, BindingRef::Global { ic_index }) => {
                let ic_index = ic_index as usize;
                if self.allow_speculate_ic
                    && !self
                        .ic_fallback_sites
                        .contains(&(function.code().debug_id, op.pc))
                    && function.global_writable_slot(ic_index).is_some()
                {
                    mutated.record_key(&function.code().ic[ic_index].name);
                } else {
                    mutated.record_all();
                    *clobbers_shapes = true;
                }
            }
            Step::Call(_) => {
                if let Some(site) = selected.calls.get(&op.pc) {
                    if site.boundary || site.targets.is_empty() {
                        mutated.record_all();
                        *clobbers_shapes = true;
                        return;
                    }
                    for target in &site.targets {
                        match target {
                            Call::Inline(_, callee_sel)
                                if callee_sel.preserves_shapes
                                    && callee_sel.written_globals.is_empty() =>
                            {
                                mutated.record_written_properties(&callee_sel.written_properties);
                            }
                            Call::SelfRecursive(..)
                                if !self.self_materializes
                                    && self.self_preserves_shapes
                                    && self.self_written_globals.is_empty() =>
                            {
                                mutated.record_written_properties(&self.self_written_properties);
                            }
                            Call::Native(_, _, _, Some(st)) if st.written_globals.is_empty() => {
                                mutated.record_written_properties(&st.written_properties);
                            }
                            _ => {
                                mutated.record_all();
                                *clobbers_shapes = true;
                                return;
                            }
                        }
                    }
                } else if let Some((_, kind)) = selected.intrinsics.get(&op.pc) {
                    if matches!(kind, Intrinsic::ArrayPush | Intrinsic::ArrayPop) {
                        mutated.record_index_or_length();
                    }
                } else {
                    mutated.record_all();
                    *clobbers_shapes = true;
                }
            }
            Step::Construct(_) => {
                if let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                    && let Call::Inline(_, callee_sel) = &site.target
                    && callee_sel.preserves_shapes
                    && callee_sel.written_globals.is_empty()
                {
                    mutated.record_written_properties(&callee_sel.written_properties);
                } else {
                    mutated.record_all();
                    *clobbers_shapes = true;
                }
            }
            Step::StoreGlobal(_, _, None)
            | Step::StoreCapturedGlobal(_, BindingRef::Declarative { .. })
            | Step::DefineOwnProperty(..)
            | Step::PushArray(..)
            | Step::PutLexical(..)
            | Step::DefInitVar(..)
            | Step::DefVar(_)
            | Step::Interpret => {
                mutated.record_all();
                *clobbers_shapes = true;
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn compute_loop_effects(
        &self,
        function: &Gc<Function>,
        selected: &Selected,
        backward_targets: &FxHashSet<u32>,
        opaque: &FxHashSet<u32>,
        loop_sites: &FxHashMap<u32, &super::super::loops::Site>,
        has_self_tail_call: bool,
    ) -> (
        FxHashMap<u32, KnownValidMasks>,
        FxHashMap<u32, (SlotCacheMutation, bool)>,
    ) {
        let mut masks_result = FxHashMap::default();
        let mut slots_result = FxHashMap::default();
        if backward_targets.is_empty() {
            return (masks_result, slots_result);
        }
        let ops = &function.plan.operations;
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); ops.len()];
        for (idx, op) in ops.iter().enumerate() {
            if let Some(target_pc) = op.target
                && let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc)
            {
                preds[t_idx].push(idx);
            }
            if op.step.falls_through()
                && let Ok(n_idx) = ops.binary_search_by_key(&op.next, |o| o.pc)
            {
                preds[n_idx].push(idx);
            }
        }
        for &header_pc in backward_targets {
            if opaque.contains(&header_pc) {
                continue;
            }
            let Ok(header_idx) = ops.binary_search_by_key(&header_pc, |o| o.pc) else {
                continue;
            };
            if header_pc == 0 && has_self_tail_call {
                let mut clobbered = KnownValidMasks::default();
                for op in ops {
                    clobbered =
                        clobbered.union(self.step_clobbered_masks(function, selected, op, loop_sites));
                }
                masks_result.insert(header_pc, clobbered);
                slots_result.insert(header_pc, (SlotCacheMutation::All, true));
                continue;
            }
            let mut visited = vec![false; ops.len()];
            let mut work = Vec::new();
            visited[header_idx] = true;
            for &pred in &preds[header_idx] {
                if ops[pred].pc >= header_pc && !visited[pred] {
                    visited[pred] = true;
                    work.push(pred);
                }
            }
            let mut irreducible = false;
            while let Some(idx) = work.pop() {
                if ops[idx].pc < header_pc {
                    irreducible = true;
                    break;
                }
                for &pred in &preds[idx] {
                    if !visited[pred] {
                        visited[pred] = true;
                        work.push(pred);
                    }
                }
            }
            if irreducible {
                masks_result.insert(header_pc, KnownValidMasks::ALL);
                slots_result.insert(header_pc, (SlotCacheMutation::All, true));
                continue;
            }
            let mut clobbered = KnownValidMasks::default();
            let mut slot_mutated = SlotCacheMutation::None;
            let mut clobbers_shapes = false;
            for (idx, &in_loop) in visited.iter().enumerate() {
                if in_loop {
                    clobbered = clobbered.union(self.step_clobbered_masks(
                        function,
                        selected,
                        &ops[idx],
                        loop_sites,
                    ));
                    self.step_loop_slot_mutation(
                        function,
                        selected,
                        &ops[idx],
                        loop_sites,
                        &mut slot_mutated,
                        &mut clobbers_shapes,
                    );
                }
            }
            masks_result.insert(header_pc, clobbered);
            slots_result.insert(header_pc, (slot_mutated, clobbers_shapes));
        }
        (masks_result, slots_result)
    }

    fn copy_receiver_facts(&mut self, src: ReceiverFacts, dst: ReceiverFacts) {
        let shape = self.builder.use_var(src.shape);
        let data = self.builder.use_var(src.data);
        self.builder.def_var(dst.shape, shape);
        self.builder.def_var(dst.data, data);
        if let (Some(src_write), Some(dst_write)) = (src.write_shape, dst.write_shape) {
            let write = self.builder.use_var(src_write);
            self.builder.def_var(dst_write, write);
        }
    }

    fn clobber_array_proto_clean(&mut self) {
        if let Some((_, flag)) = self.array_proto_clean {
            let zero = self.builder.ins().iconst(WORD, 0);
            self.builder.def_var(flag, zero);
        }
    }

    fn clobber_local_inherited_values(&mut self) {
        self.known_valid_masks.inherited = 0;
        if let Some(mask_var) = self.inherited_valid_mask {
            let zero = self.builder.ins().iconst(WORD, 0);
            self.builder.def_var(mask_var, zero);
        }
    }

    fn clear_inherited_bits(&mut self, clear_mask: u64) {
        if clear_mask == 0 {
            return;
        }
        self.known_valid_masks.inherited &= !clear_mask;
        if let Some(mask_var) = self.inherited_valid_mask {
            let cur = self.builder.use_var(mask_var);
            let cleared = self.builder.ins().band_imm(cur, (!clear_mask) as i64);
            self.builder.def_var(mask_var, cleared);
        }
    }

    fn clobber_local_inherited_values_for(&mut self, written: &WrittenProperties) {
        if self.inherited_valid_mask.is_none() || written.is_empty() {
            return;
        }
        match written {
            WrittenProperties::All => self.clobber_local_inherited_values(),
            WrittenProperties::Names(names) => {
                if names.contains(&StaticJsStrings::LENGTH) {
                    self.clobber_local_inherited_values();
                    return;
                }
                let mut clear_mask = 0u64;
                for name in names {
                    if let Some(&bits) = self.inherited_by_name.get(name) {
                        clear_mask |= bits;
                    }
                }
                self.clear_inherited_bits(clear_mask);
            }
        }
    }

    fn const_global_bit(&self, hkey: HolderKey, slot_index: u32) -> Option<(Variable, u64)> {
        let mask_var = self.const_global_valid_mask?;
        let &bit_mask = self.const_global_bits.get(&(hkey, slot_index))?;
        Some((mask_var, bit_mask))
    }

    fn clear_const_global_bits(&mut self, clear_mask: u64) {
        if clear_mask == 0 {
            return;
        }
        self.known_valid_masks.const_global &= !clear_mask;
        if let Some(mask_var) = self.const_global_valid_mask {
            let cur = self.builder.use_var(mask_var);
            let cleared = self.builder.ins().band_imm(cur, (!clear_mask) as i64);
            self.builder.def_var(mask_var, cleared);
        }
    }

    fn fresh_alias(&mut self) -> u32 {
        let id = self.next_alias;
        self.next_alias = self.next_alias.wrapping_add(1).max(1);
        id
    }

    fn alias_for_class(&mut self, frame: &Frame<'_>, class: u32) -> u32 {
        if class == 0 {
            return 0;
        }
        if let Some(&alias) = frame.class_aliases.borrow().get(&class) {
            return alias;
        }
        let alias = self.fresh_alias();
        frame.class_aliases.borrow_mut().insert(class, alias);
        alias
    }

    fn mark_slot_cache_non_owning(&mut self, frame: &Frame<'_>, class: u32) {
        if class == 0 || self.slot_cache.is_empty() {
            return;
        }
        let alias = frame.lookup_alias(class);
        if alias == 0 {
            return;
        }
        for entry in self.slot_cache.values_mut() {
            if entry.dst_alias == alias {
                entry.non_owning = true;
            }
        }
    }

    fn invalidate_slot_cache_all(&mut self) {
        self.slot_cache.clear();
        self.slot_cache_mutated.record_all();
        self.slot_cache_allocated = true;
    }

    fn invalidate_slot_cache_gc(&mut self) {
        self.slot_cache
            .retain(|_, entry| entry.kind == SlotCacheKind::Rooted || entry.non_owning);
        self.slot_cache_allocated = true;
    }

    fn record_return_known_masks(&mut self) {
        let current = self.known_valid_masks;
        match &mut self.return_known_masks {
            ReturnMerge::Disabled => {}
            ReturnMerge::Unvisited => self.return_known_masks = ReturnMerge::Value(current),
            ReturnMerge::Value(existing) => *existing = existing.intersect(current),
        }
    }

    fn intersect_slot_caches(
        existing: &mut FxHashMap<(u32, JsString), CachedSlot>,
        current: &FxHashMap<(u32, JsString), CachedSlot>,
    ) {
        existing.retain(|key, prev| {
            let Some(cur) = current.get(key) else {
                return false;
            };
            let both_non_owning = prev.non_owning && cur.non_owning;
            if cur.value.bits != prev.value.bits
                || (!both_non_owning && cur.value.owner != prev.value.owner)
            {
                return false;
            }
            prev.kind = prev.kind.weaken(cur.kind);
            prev.non_owning = both_non_owning;
            if prev.dst_alias != cur.dst_alias {
                prev.dst_alias = 0;
            }
            prev.source_facts = match (prev.source_facts, cur.source_facts) {
                (Some(a), Some(b))
                    if a.shape == b.shape && a.data == b.data && a.write_shape == b.write_shape =>
                {
                    Some(a)
                }
                _ => None,
            };
            true
        });
    }

    fn record_return_slot_cache(&mut self) {
        match &mut self.return_slot_cache {
            ReturnMerge::Disabled => {}
            ReturnMerge::Unvisited => {
                self.return_slot_cache = ReturnMerge::Value(self.slot_cache.clone());
            }
            ReturnMerge::Value(existing) => Self::intersect_slot_caches(existing, &self.slot_cache),
        }
    }

    fn is_statically_rooted(
        frame: &Frame<'_>,
        op_index: usize,
        src: crate::vm::opcode::RegisterOperand,
        is_top_level: bool,
    ) -> bool {
        let src_class = frame.classes.register(op_index, src);
        if src_class == 0 {
            return false;
        }
        match frame.classes.origin(src_class) {
            Some(ClassOrigin::Input(_)) => is_top_level,
            Some(ClassOrigin::Result(def_idx)) => {
                let def_op = &frame.function.plan.operations[def_idx];
                match def_op.step {
                    Step::Literal(..)
                    | Step::EmptyObject(..)
                    | Step::NewArray(..)
                    | Step::NewI32Array(..)
                    | Step::Concat3(..)
                    | Step::GetFunction(..)
                    | Step::Construct(..)
                    | Step::CaptureCapturedLocator(Some(_), ..)
                    | Step::TypeOf(..)
                    | Step::Length(..) => true,
                    Step::Call(..) => !frame.return_transient_calls.contains_key(&def_op.pc),
                    Step::Load(_, load_src, _) => {
                        let pc = def_op.pc;
                        frame.virtuals.is_empty()
                            && !frame.function.plan.transient_loads.contains(&pc)
                            && !frame.function.plan.store_transient_loads.contains(&pc)
                            && !frame.transient_shared_loads.contains(&pc)
                            && frame
                                .virtual_args_of(frame.classes.register(def_idx, load_src))
                                .is_none()
                    }
                    Step::LoadIndexed(..)
                    | Step::Captured(..)
                    | Step::Global(..)
                    | Step::CaptureGlobalLocator(Some(_), ..) => {
                        let pc = def_op.pc;
                        !frame.function.plan.transient_loads.contains(&pc)
                            && !frame.function.plan.store_transient_loads.contains(&pc)
                            && !frame.transient_shared_loads.contains(&pc)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Forgets every fact about objects. Called after any code that can run
    /// JavaScript or change an object's layout.
    fn clobber(&mut self) {
        self.bump_const_gen();
        self.clobber_epoch = self.clobber_epoch.wrapping_add(1);
        self.invalidate_slot_cache_all();
        self.known_valid_masks = KnownValidMasks::default();
        if self.facts.is_empty()
            && self.captured_slots.is_empty()
            && self.captured_batch_vars.is_empty()
            && self.holders.is_empty()
            && self.global_values.is_empty()
            && self.const_global_valid_mask.is_none()
            && self.inherited_valid_mask.is_none()
            && self.array_proto_clean.is_none()
            && self.instanceof_valid_mask.is_none()
        {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        for &variable in self
            .facts
            .iter()
            .chain(self.captured_slots.iter())
            .chain(self.holders.values())
        {
            self.builder.def_var(variable, zero);
        }
        for &(base_var, _, _, _) in &self.captured_batch_vars {
            self.builder.def_var(base_var, zero);
        }
        for cache in self.global_values.values() {
            self.builder.def_var(cache.valid, zero);
        }
        if let Some(mask_var) = self.const_global_valid_mask {
            self.builder.def_var(mask_var, zero);
        }
        if let Some(mask_var) = self.inherited_valid_mask {
            self.builder.def_var(mask_var, zero);
        }
        if let Some((_, flag)) = self.array_proto_clean {
            self.builder.def_var(flag, zero);
        }
        if let Some(mask_var) = self.instanceof_valid_mask {
            self.builder.def_var(mask_var, zero);
        }
        if let Some(dirty) = self.const_mask_dirty {
            self.builder.def_var(dirty, zero);
        }
    }

    /// Revalidates every active lazy outer captured-slots batch pointer against
    /// its shared `CapturedSlotsCache::callee_bits`, clearing it branchlessly
    /// ONLY if it points to the shared cache (`cur == slots_addr`) and a
    /// re-entrant call to a different closure overwrote the cache slots.
    /// Frame-local stack buffers (`cur != slots_addr`) are immune to re-entrancy.
    fn refresh_captured_batch_after_call(&mut self) {
        if self.captured_batch_vars.is_empty() {
            return;
        }
        let z = self.builder.ins().iconst(WORD, 0);
        for &(base_var, cache_addr, slots_addr, callee_bits) in &self.captured_batch_vars {
            let cur = self.builder.use_var(base_var);
            let not_shared = self
                .builder
                .ins()
                .icmp_imm(IntCC::NotEqual, cur, slots_addr as i64);
            let cache_ptr = self.builder.ins().iconst(WORD, cache_addr as i64);
            let cached_callee = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache_ptr,
                offset_of!(CapturedSlotsCache, callee_bits) as i32,
            );
            let same = self
                .builder
                .ins()
                .icmp(IntCC::Equal, cached_callee, callee_bits);
            let valid = self.builder.ins().bor(not_shared, same);
            let kept = self.builder.ins().select(valid, cur, z);
            self.builder.def_var(base_var, kept);
        }
    }

    /// Clobbers local object facts after a `Call::Native` / `Call::SelfRecursive`
    /// with `CallClobber::Full`, preserving `const_global_valid_mask`,
    /// `inherited_valid_mask`, `instanceof_valid_mask`, and cached captured
    /// slot addresses (`self.captured_slots` / `self.captured_batch_vars`) if
    /// the callee did not bump `Tier::const_gen`.
    fn clobber_after_native_call_full(&mut self, pre_call_gen: Option<Value>) {
        self.clobber_epoch = self.clobber_epoch.wrapping_add(1);
        self.invalidate_slot_cache_all();
        self.known_valid_masks = KnownValidMasks::default();
        let preserve_const_cache = pre_call_gen.is_some() && self.const_mask_cache_addr != 0;
        let primary_holder_key = self.primary_holder.map(|(key, _)| key);
        let mut zero = None;
        for &variable in &self.facts {
            let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
            self.builder.def_var(variable, z);
        }
        for (&key, &variable) in &self.holders {
            if preserve_const_cache && Some(key) == primary_holder_key {
                continue;
            }
            let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
            self.builder.def_var(variable, z);
        }
        for cache in self.global_values.values() {
            let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
            self.builder.def_var(cache.valid, z);
        }
        if let Some((_, flag)) = self.array_proto_clean {
            let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
            self.builder.def_var(flag, z);
        }
        if preserve_const_cache && let Some(pre_gen) = pre_call_gen {
            let all_cg_cacheable = self
                .const_global_bits
                .values()
                .fold(0u64, |acc, &b| acc | b)
                == self.const_global_cacheable_mask;
            let all_inh_cacheable = self
                .inherited_values
                .values()
                .fold(0u64, |acc, &b| acc | b)
                == self.inherited_cacheable_mask;
            if !all_cg_cacheable {
                self.clear_const_global_bits(!self.const_global_cacheable_mask);
            }
            if !all_inh_cacheable {
                self.clear_inherited_bits(!self.inherited_cacheable_mask);
            }
            let gen_ptr = self.word(self.const_gen_addr);
            let post_gen = self
                .builder
                .ins()
                .load(WORD, MemFlags::trusted(), gen_ptr, 0);
            let changed = self.builder.ins().icmp(IntCC::NotEqual, post_gen, pre_gen);
            let reload = self.builder.create_block();
            self.builder.set_cold_block(reload);
            let done = self.builder.create_block();
            self.builder.ins().brif(changed, reload, &[], done, &[]);
            self.builder.switch_to_block(reload);
            self.load_const_masks_from_cache();
            if !self.captured_slots.is_empty() || !self.captured_batch_vars.is_empty() {
                let z = self.builder.ins().iconst(WORD, 0);
                for &variable in &self.captured_slots {
                    self.builder.def_var(variable, z);
                }
                for &(base_var, _, _, _) in &self.captured_batch_vars {
                    self.builder.def_var(base_var, z);
                }
            }
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
            self.refresh_captured_batch_after_call();
            return;
        }
        let post_gen = self.load_const_masks_from_cache();
        if !self.captured_slots.is_empty() || !self.captured_batch_vars.is_empty() {
            let z = zero.unwrap_or_else(|| self.builder.ins().iconst(WORD, 0));
            if let Some(pre_gen) = pre_call_gen {
                let post_gen = post_gen.unwrap_or_else(|| {
                    let gen_ptr = self.word(self.const_gen_addr);
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), gen_ptr, 0)
                });
                let same_gen = self.builder.ins().icmp(IntCC::Equal, post_gen, pre_gen);
                for &variable in &self.captured_slots {
                    let cur = self.builder.use_var(variable);
                    let kept = self.builder.ins().select(same_gen, cur, z);
                    self.builder.def_var(variable, kept);
                }
                for &(base_var, cache_addr, slots_addr, callee_bits) in &self.captured_batch_vars {
                    let cur = self.builder.use_var(base_var);
                    let not_shared =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::NotEqual, cur, slots_addr as i64);
                    let cache_ptr = self.builder.ins().iconst(WORD, cache_addr as i64);
                    let cached_callee = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        cache_ptr,
                        offset_of!(CapturedSlotsCache, callee_bits) as i32,
                    );
                    let same_callee =
                        self.builder
                            .ins()
                            .icmp(IntCC::Equal, cached_callee, callee_bits);
                    let valid_buf = self.builder.ins().bor(not_shared, same_callee);
                    let keep = self.builder.ins().band(same_gen, valid_buf);
                    let kept = self.builder.ins().select(keep, cur, z);
                    self.builder.def_var(base_var, kept);
                }
            } else {
                for &variable in &self.captured_slots {
                    self.builder.def_var(variable, z);
                }
                for &(base_var, _, _, _) in &self.captured_batch_vars {
                    self.builder.def_var(base_var, z);
                }
            }
        }
    }

    fn clobber_local_global_values(&mut self) {
        self.known_valid_masks = KnownValidMasks::default();
        if self.global_values.is_empty()
            && self.const_global_valid_mask.is_none()
            && self.inherited_valid_mask.is_none()
            && self.array_proto_clean.is_none()
            && self.instanceof_valid_mask.is_none()
        {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        for cache in self.global_values.values() {
            self.builder.def_var(cache.valid, zero);
        }
        if let Some(mask_var) = self.const_global_valid_mask {
            self.builder.def_var(mask_var, zero);
        }
        if let Some(mask_var) = self.inherited_valid_mask {
            self.builder.def_var(mask_var, zero);
        }
        if let Some((_, flag)) = self.array_proto_clean {
            self.builder.def_var(flag, zero);
        }
        if let Some(mask_var) = self.instanceof_valid_mask {
            self.builder.def_var(mask_var, zero);
        }
    }

    fn clobber_global_values(&mut self) {
        self.bump_const_gen();
        self.clobber_local_global_values();
        if !self.holders.is_empty() {
            let zero = self.builder.ins().iconst(WORD, 0);
            for &variable in self.holders.values() {
                self.builder.def_var(variable, zero);
            }
        }
    }

    /// Clobbers per-receiver shape/storage facts and non-cacheable shared slots
    /// after a clean `graph::write` on an ordinary shared-shape object that is
    /// not watched by `ConstWatch` and not `"prototype"`. Leaves `const_gen`,
    /// `ConstMaskCache` cacheable bits, `holders`, and `captured_slots` intact.
    fn clobber_after_clean_shared_write(&mut self) {
        let mut zero = None;
        for &variable in &self.facts {
            let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
            self.builder.def_var(variable, z);
        }
        for cache in self.global_values.values() {
            if cache.shape_tag == Shape::JIT_SHARED_TAG {
                let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                self.builder.def_var(cache.valid, z);
            }
        }
        self.clear_const_global_bits(
            self.const_global_shared_mask & !self.const_global_cacheable_mask,
        );
        self.clear_inherited_bits(self.inherited_shared_mask & !self.inherited_cacheable_mask);
    }

    /// Clobbers local facts, holders, and global/inherited/instanceof masks
    /// after a const-invalidating `graph::write` (which already bumped `const_gen`).
    fn clobber_after_dirty_write(&mut self) {
        self.clobber_local_global_values();
        if !self.facts.is_empty() || !self.holders.is_empty() {
            let zero = self.builder.ins().iconst(WORD, 0);
            for &variable in self.facts.iter().chain(self.holders.values()) {
                self.builder.def_var(variable, zero);
            }
        }
    }

    fn clobber_global_value_slots(&mut self) {
        self.known_valid_masks.const_global = 0;
        if self.global_values.is_empty() && self.const_global_valid_mask.is_none() {
            return;
        }
        let zero = self.builder.ins().iconst(WORD, 0);
        for cache in self.global_values.values() {
            self.builder.def_var(cache.valid, zero);
        }
        if let Some(mask_var) = self.const_global_valid_mask {
            self.builder.def_var(mask_var, zero);
        }
    }

    fn clobber_written_globals(&mut self, written: &WrittenGlobals) {
        self.clobber_array_proto_clean();
        if self.global_values.is_empty()
            && self.const_global_valid_mask.is_none()
            && self.inherited_valid_mask.is_none()
        {
            return;
        }
        match written {
            WrittenGlobals::All => self.clobber_local_global_values(),
            WrittenGlobals::Slots(slots) => {
                if slots.is_empty() {
                    return;
                }
                let mut zero = None;
                for (&(hkey, slot_index), cache) in &self.global_values {
                    if slots.contains(&(hkey.0, slot_index)) {
                        let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                        self.builder.def_var(cache.valid, z);
                    }
                }
                if !self.const_global_by_object_slot.is_empty() {
                    let mut clear_mask = 0u64;
                    for slot in slots {
                        if let Some(&bits) = self.const_global_by_object_slot.get(slot) {
                            clear_mask |= bits;
                        }
                    }
                    self.clear_const_global_bits(clear_mask);
                }
                if !self.inherited_by_object_slot.is_empty() {
                    let mut clear_mask = 0u64;
                    for slot in slots {
                        if let Some(&bits) = self.inherited_by_object_slot.get(slot) {
                            clear_mask |= bits;
                        }
                    }
                    self.clear_inherited_bits(clear_mask);
                }
            }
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
        self.clear_const_global_bits(self.const_global_shared_mask);
        self.clear_inherited_bits(self.inherited_shared_mask);
    }

    fn clobber_shared_global_values_for(&mut self, shape: usize, index: u32) {
        let mut zero = None;
        for (&(hkey, slot_index), cache) in &self.global_values {
            if cache.shape_tag == Shape::JIT_SHARED_TAG && hkey.2 == shape && slot_index == index {
                let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                self.builder.def_var(cache.valid, z);
            }
        }
        if let Some(&clear_mask) = self.const_global_shared_by_slot.get(&(shape, index)) {
            self.clear_const_global_bits(clear_mask);
        }
        if let Some(&clear_mask) = self.inherited_shared_by_slot.get(&(shape, index)) {
            self.clear_inherited_bits(clear_mask);
        }
    }

    /// Records the speculative IC site that missed into `Activation` and exits
    /// to `miss` without merging a slow-path fallback back into hot SSA flow.
    fn emit_ic_deopt(&mut self, function: &Gc<Function>, pc: u32, allow_retry: bool, miss: Block) {
        let code_id = function.code().debug_id;
        if !self
            .dependencies
            .speculative_ic_sites
            .iter()
            .any(|&(c, p, _)| (c, p) == (code_id, pc))
        {
            self.dependencies
                .speculative_ic_sites
                .push((code_id, pc, allow_retry));
        }
        let code_id_val = self.builder.ins().iconst(WORD, code_id as i64);
        let pc_val = self.word(pc as usize);
        let retry_val = self.builder.ins().iconst(types::I8, i64::from(allow_retry));
        self.builder.ins().store(
            MemFlags::trusted(),
            code_id_val,
            self.activation,
            offset_of!(Activation, deopted_ic_code) as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            pc_val,
            self.activation,
            offset_of!(Activation, deopted_ic_pc) as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            retry_val,
            self.activation,
            offset_of!(Activation, deopted_ic_allow_retry) as i32,
        );
        self.builder.ins().jump(miss, &[]);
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
        let key = holder_key(object, field, 0);
        *self
            .holders
            .entry(key)
            .or_insert_with(|| self.builder.declare_var(WORD))
    }

    /// Returns the `ConstMaskCache` dirty variable if `(object, field)` is the
    /// cached primary mutable global holder.
    fn holder_dirty(&self, object: usize, field: &NativeNamedSlot) -> Option<Variable> {
        let key = holder_key(object, field, 0);
        self.primary_holder
            .filter(|(k, _)| *k == key)
            .and(self.const_mask_dirty)
    }

    /// The variable holding the verified storage of an inherited prototype
    /// holder, including its prototype-chain validity cell.
    fn inherited_holder(&mut self, entry: &NativeInheritedSlot) -> Variable {
        let chain = entry
            .chain_cell
            .as_ref()
            .map_or(0, |cell| cell.valid_ptr() as usize);
        let key = holder_key(entry.prototype, &entry.field, chain);
        *self
            .holders
            .entry(key)
            .or_insert_with(|| self.builder.declare_var(WORD))
    }

    /// Verifies that `bits` is an object that allows cached own-slot reads,
    /// or reuses the facts of an earlier guard.
    #[allow(clippy::too_many_arguments)]
    fn read_receiver(
        &mut self,
        miss: Block,
        bits: Value,
        facts: Option<ReceiverFacts>,
        ordinary_writes: bool,
        known_object: bool,
        check_tag: bool,
    ) -> ReadReceiver {
        let Some(facts) = facts else {
            return if ordinary_writes {
                ReadReceiver::emit_ordinary_writes(
                    self.builder,
                    miss,
                    bits,
                    known_object,
                    check_tag,
                )
            } else {
                ReadReceiver::emit_checked(self.builder, miss, bits, known_object, check_tag)
            };
        };
        if ordinary_writes && let Some(write_shape) = facts.write_shape {
            let known = self.builder.use_var(write_shape);
            let ready = self.reuse_storage(known, facts.data, bits);
            let fresh = ReadReceiver::emit_ordinary_writes(
                self.builder,
                miss,
                bits,
                known_object,
                check_tag,
            );
            self.nonzero.push(fresh.shape);
            self.nonzero.push(fresh.data);
            self.builder.def_var(facts.shape, fresh.shape);
            self.builder.def_var(write_shape, fresh.shape);
            self.builder.def_var(facts.data, fresh.data);
            self.builder
                .ins()
                .jump(ready, &[fresh.shape.into(), fresh.data.into()]);
            self.builder.switch_to_block(ready);
            let &[shape, data] = self.builder.block_params(ready) else {
                unreachable!()
            };
            self.nonzero.push(shape);
            self.nonzero.push(data);
            self.builder.def_var(facts.shape, shape);
            self.builder.def_var(write_shape, shape);
            self.builder.def_var(facts.data, data);
            return ReadReceiver::known(shape, data, shape);
        }
        let known = self.builder.use_var(facts.shape);
        let ready = self.reuse_storage(known, facts.data, bits);
        let fresh = ReadReceiver::emit_checked(self.builder, miss, bits, known_object, check_tag);
        self.define_read_facts(facts, fresh);
        self.builder
            .ins()
            .jump(ready, &[fresh.shape.into(), fresh.data.into()]);
        self.builder.switch_to_block(ready);
        let &[shape, data] = self.builder.block_params(ready) else {
            unreachable!()
        };
        self.nonzero.push(shape);
        self.nonzero.push(data);
        self.builder.def_var(facts.shape, shape);
        self.builder.def_var(facts.data, data);
        ReadReceiver::known(shape, data, shape)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_receiver_shape(
        &mut self,
        miss: Block,
        bits: Value,
        facts: Option<ReceiverFacts>,
        ordinary_writes: bool,
        known_object: bool,
        check_tag: bool,
    ) -> Value {
        let Some(facts) = facts else {
            return if ordinary_writes {
                ReadReceiver::emit_shape_only_ordinary_writes(
                    self.builder,
                    miss,
                    bits,
                    known_object,
                    check_tag,
                )
            } else {
                ReadReceiver::emit_shape_only(self.builder, miss, bits, known_object, check_tag).0
            };
        };
        if ordinary_writes && let Some(write_shape) = facts.write_shape {
            let known = self.builder.use_var(write_shape);
            let verify = self.builder.create_block();
            let ready = self.builder.create_block();
            self.builder.append_block_param(ready, WORD);
            self.builder
                .ins()
                .brif(known, ready, &[known.into()], verify, &[]);
            self.builder.switch_to_block(verify);
            let shape = ReadReceiver::emit_shape_only_ordinary_writes(
                self.builder,
                miss,
                bits,
                known_object,
                check_tag,
            );
            self.nonzero.push(shape);
            self.builder.def_var(facts.shape, shape);
            self.builder.def_var(write_shape, shape);
            self.builder.ins().jump(ready, &[shape.into()]);
            self.builder.switch_to_block(ready);
            let shape = self.builder.block_params(ready)[0];
            self.nonzero.push(shape);
            self.builder.def_var(facts.shape, shape);
            self.builder.def_var(write_shape, shape);
            return shape;
        }
        let known = self.builder.use_var(facts.shape);
        let verify = self.builder.create_block();
        let ready = self.builder.create_block();
        self.builder.append_block_param(ready, WORD);
        self.builder
            .ins()
            .brif(known, ready, &[known.into()], verify, &[]);
        self.builder.switch_to_block(verify);
        let (shape, vtable) =
            ReadReceiver::emit_shape_only(self.builder, miss, bits, known_object, check_tag);
        if let Some(variable) = facts.write_shape {
            let ordinary = ReadReceiver::known(shape, shape, vtable).ordinary_writes(self.builder);
            let zero = self.word(0);
            let write_shape = self.builder.ins().select(ordinary, shape, zero);
            self.builder.def_var(variable, write_shape);
        }
        self.nonzero.push(shape);
        self.builder.def_var(facts.shape, shape);
        self.builder.ins().jump(ready, &[shape.into()]);
        self.builder.switch_to_block(ready);
        let shape = self.builder.block_params(ready)[0];
        self.nonzero.push(shape);
        self.builder.def_var(facts.shape, shape);
        shape
    }

    fn define_read_facts(&mut self, facts: ReceiverFacts, fresh: ReadReceiver) {
        if let Some(variable) = facts.write_shape {
            let ordinary = fresh.ordinary_writes(self.builder);
            let zero = self.word(0);
            let write_shape = self.builder.ins().select(ordinary, fresh.shape, zero);
            self.builder.def_var(variable, write_shape);
        }
        self.nonzero.push(fresh.shape);
        self.nonzero.push(fresh.data);
        self.builder.def_var(facts.shape, fresh.shape);
        self.builder.def_var(facts.data, fresh.data);
    }

    /// Branches on a remembered shape. A nonzero shape reuses cached storage
    /// data (or loads it once if only shape was verified) and jumps to `ready`.
    /// Otherwise code continues in a new block, which must verify `bits` and
    /// jump there with `(shape, data)`.
    fn reuse_storage(&mut self, known: Value, facts_data: Variable, bits: Value) -> Block {
        let reuse = self.builder.create_block();
        let load_data = self.builder.create_block();
        self.builder.set_cold_block(load_data);
        let verify = self.builder.create_block();
        let ready = self.builder.create_block();
        for _ in 0..2 {
            self.builder.append_block_param(ready, WORD);
        }
        self.builder.ins().brif(known, reuse, &[], verify, &[]);
        self.builder.switch_to_block(reuse);
        let known_data = self.builder.use_var(facts_data);
        self.builder.ins().brif(
            known_data,
            ready,
            &[known.into(), known_data.into()],
            load_data,
            &[],
        );
        self.builder.switch_to_block(load_data);
        let data = verified_storage_data(self.builder, bits);
        self.nonzero.push(data);
        self.builder.def_var(facts_data, data);
        self.builder.ins().jump(ready, &[known.into(), data.into()]);
        self.builder.switch_to_block(verify);
        ready
    }

    /// Reuses cached storage `data` for an already-verified receiver, or loads
    /// and caches it once.
    fn verified_data(&mut self, bits: Value, facts: Option<ReceiverFacts>) -> Value {
        let Some(facts) = facts else {
            return verified_storage_data(self.builder, bits);
        };
        let known_data = self.builder.use_var(facts.data);
        let load_data = self.builder.create_block();
        self.builder.set_cold_block(load_data);
        let ready = self.builder.create_block();
        self.builder.append_block_param(ready, WORD);
        self.builder
            .ins()
            .brif(known_data, ready, &[known_data.into()], load_data, &[]);
        self.builder.switch_to_block(load_data);
        let data = verified_storage_data(self.builder, bits);
        self.nonzero.push(data);
        self.builder.def_var(facts.data, data);
        self.builder.ins().jump(ready, &[data.into()]);
        self.builder.switch_to_block(ready);
        let data = self.builder.block_params(ready)[0];
        self.nonzero.push(data);
        self.builder.def_var(facts.data, data);
        data
    }

    /// Verifies that `bits` is an object that allows cached own-slot writes,
    /// or reuses the facts of an earlier guard.
    fn write_receiver(
        &mut self,
        miss: Block,
        bits: Value,
        facts: Option<ReceiverFacts>,
        known_object: bool,
        check_tag: bool,
    ) -> WriteReceiver {
        let Some((facts, write_shape)) = facts.and_then(|facts| Some((facts, facts.write_shape?)))
        else {
            return WriteReceiver::emit(self.builder, miss, bits, known_object, check_tag);
        };
        let known = self.builder.use_var(write_shape);
        let ready = self.reuse_storage(known, facts.data, bits);
        let fresh = WriteReceiver::emit(self.builder, miss, bits, known_object, check_tag);
        self.define_write_facts(facts, write_shape, fresh);
        self.builder
            .ins()
            .jump(ready, &[fresh.shape.into(), fresh.data.into()]);
        self.builder.switch_to_block(ready);
        let &[shape, data] = self.builder.block_params(ready) else {
            unreachable!()
        };
        self.nonzero.push(shape);
        self.nonzero.push(data);
        self.builder.def_var(facts.shape, shape);
        self.builder.def_var(facts.data, data);
        self.builder.def_var(write_shape, shape);
        WriteReceiver::known(shape, data)
    }

    fn define_write_facts(
        &mut self,
        facts: ReceiverFacts,
        write_shape: Variable,
        fresh: WriteReceiver,
    ) {
        // The ordinary internal methods also allow cached reads.
        self.nonzero.push(fresh.shape);
        self.nonzero.push(fresh.data);
        self.builder.def_var(facts.shape, fresh.shape);
        self.builder.def_var(facts.data, fresh.data);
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

    fn exit_virtual_values_ptr(&mut self, count: usize) -> Value {
        let slot = if let Some(&slot) = self.exit_virtual_slots.get(&count) {
            slot
        } else {
            let slot = self.stack(count * size_of::<NativeValue>());
            self.exit_virtual_slots.insert(count, slot);
            slot
        };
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
                let fast_bits = match index {
                    0 => Some(fast[0]),
                    2 => Some(fast[1]),
                    3 => Some(fast[2]),
                    _ => None,
                };
                if let Some(bits) = fast_bits {
                    let offset = (index * size_of::<NativeValue>()) as i32;
                    let owner = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        input,
                        offset + offset_of!(NativeValue, owner) as i32,
                    );
                    Pair { bits, owner }
                } else {
                    Pair::load(self.builder, input, index)
                }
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
            caller_exit,
            construct_miss,
            staged_init,
            staged_deferred,
            input_facts,
            input_types,
            input_virtuals,
            input_const_objects,
            input_aliases,
            return_virtual,
            return_transient,
            is_construct,
        } = entry;
        let collect_return = std::mem::take(&mut self.collect_next_return_slot_cache);
        let outer_return_cache = std::mem::replace(
            &mut self.return_slot_cache,
            if collect_return {
                ReturnMerge::Unvisited
            } else {
                ReturnMerge::Disabled
            },
        );
        let outer_return_known_masks =
            std::mem::replace(&mut self.return_known_masks, ReturnMerge::Unvisited);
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
        let self_tail_call_pcs: FxHashSet<u32> = if callers.is_empty()
            && construct_miss.is_none()
            && !is_construct
            && !code.has_function_scope()
            && !function.plan.lazy_vm_env
            && !function.plan.has_virtual_arguments
            && staged_init.is_none()
            && return_virtual.is_none()
            && inputs.len() == function.key.arguments + 2
            && function.plan.operations.first().is_some_and(|op| op.pc == 0)
        {
            let ops = &function.plan.operations;
            ops.iter()
                .enumerate()
                .filter_map(|(idx, op)| {
                    let Step::Call(argc) = op.step else {
                        return None;
                    };
                    if argc != function.key.arguments {
                        return None;
                    }
                    let site = selected.calls.get(&op.pc)?;
                    if site.boundary
                        || !site
                            .targets
                            .iter()
                            .any(|t| matches!(t, Call::SelfRecursive(_)))
                    {
                        return None;
                    }
                    is_tail_return_after_call(ops, idx).then_some(op.pc)
                })
                .collect()
        } else {
            FxHashSet::default()
        };
        let (input_ptr, self_tail_call, root_bases) = if self_tail_call_pcs.is_empty() {
            let root_bases = (self.reclaims_roots && function.plan.has_loop_count).then(|| {
                RootBases::Static(self.root_count::<true>(), self.root_count::<false>())
            });
            (input_ptr, None, root_bases)
        } else {
            let input_slots: Vec<Slot> = inputs
                .iter()
                .map(|&pair| Slot::new(self.builder, pair))
                .collect();
            let input_buf = self.stack(inputs.len() * size_of::<NativeValue>());
            let buf_addr = self.builder.ins().stack_addr(WORD, input_buf, 0);
            for (index, &pair) in inputs.iter().enumerate() {
                pair.store(self.builder, buf_addr, index);
            }
            let depth_var = self.builder.declare_var(WORD);
            self.builder.def_var(depth_var, depth);
            let entry_root_bases = self
                .reclaims_roots
                .then(|| (self.root_count::<true>(), self.root_count::<false>()));
            let compact_buf =
                self.stack(inputs.len().saturating_sub(1) * size_of::<*const JsValue>());
            let root_bases = (self.reclaims_roots && function.plan.has_loop_count).then(|| {
                let obj_var = self.builder.declare_var(WORD);
                let own_var = self.builder.declare_var(WORD);
                let zero = self.word(0);
                self.builder.def_var(obj_var, zero);
                self.builder.def_var(own_var, zero);
                RootBases::Dynamic(obj_var, own_var)
            });
            (
                Some(buf_addr),
                Some(SelfTailCallState {
                    pcs: self_tail_call_pcs,
                    input_slots,
                    input_buf,
                    depth_var,
                    entry_root_bases,
                    compact_buf,
                }),
                root_bases,
            )
        };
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
        let loop_sites: FxHashMap<_, _> = if construct_miss.is_none()
            && !function.plan.has_virtual_arguments
        {
            function
                .plan
                .loops
                .iter()
                .filter(|site| {
                    site.all_pcs_in(&blocks)
                        && !super::site_skipped_for_calls(site, selected)
                })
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
        let can_return = &function.plan.can_return;
        let FrameVirtualPlan {
            virtuals,
            virtual_constructs,
            virtual_deferred_constructs,
            virtual_op_states,
            virtual_edges,
            max_compact_owners,
        } = if staged_init.is_some() {
            FrameVirtualPlan::default()
        } else {
            self.analyze_frame_virtuals(
                function,
                selected,
                &classes,
                &opaque,
                can_return,
                input_virtuals,
                return_virtual,
                undefined,
            )
        };
        let mut virtual_args = FxHashMap::default();
        if function.plan.has_virtual_arguments {
            for (op_index, op) in function.plan.operations.iter().enumerate() {
                if let Step::VirtualArguments(_, mapped) = op.step {
                    let class = classes.result(op_index, 0);
                    let id = self.next_virtual_id;
                    self.next_virtual_id += 1;
                    virtual_args.insert(class, VirtualArguments { id, mapped });
                }
            }
        }
        let types = function.plan.value_types(
            function,
            selected,
            input_types,
            &opaque,
            function.key.arguments,
            &self.skip_const_globals,
            self.self_return_type,
        );
        let mut unboxed_kinds = types.unboxed_registers(
            &function.plan,
            code.register_count as usize,
            input_types,
            loop_written_mask,
        );
        if !virtuals.is_empty() || !virtual_args.is_empty() {
            let reg_count = code.register_count as usize;
            for op_index in 0..function.plan.operations.len() {
                let state = classes.state(op_index);
                for (r, slot_kind) in unboxed_kinds.iter_mut().enumerate().take(reg_count) {
                    if virtuals.contains_key(&state[r]) || virtual_args.contains_key(&state[r]) {
                        *slot_kind = None;
                    }
                }
            }
            for actions in virtual_edges.values() {
                for action in actions {
                    if let &VirtualEdgeAction::Materialize { loc, .. } = action
                        && loc < reg_count
                    {
                        unboxed_kinds[loc] = None;
                    }
                }
            }
        }
        let registers = unboxed_kinds
            .into_iter()
            .map(|kind| RegSlot::new(self.builder, kind, undefined))
            .collect();
        let lazy_own_slots = if function.plan.lazy_vm_env {
            function.plan.own_scope_bindings as usize
        } else {
            0
        };
        let spill_bytes = ((code.register_count as usize + function.plan.stack + 1)
            * size_of::<NativeValue>())
        .max((max_compact_owners + lazy_own_slots) * size_of::<*const JsValue>());
        let spill = self.stack(spill_bytes);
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
                let inherited = function.code().ic[load.index].native_inherited_slots();
                let arm_shapes = site
                    .targets
                    .iter()
                    .map(|target| {
                        let mut unique_shape: Option<usize> = None;
                        for entry in &inherited {
                            if runtime::Key::from_value(
                                &entry.value,
                                target.function().key.arguments,
                            ) == Some(target.function().key)
                            {
                                let shape = entry.receiver_shape();
                                match unique_shape {
                                    None => unique_shape = Some(shape),
                                    Some(prev) if prev == shape => {}
                                    Some(_) => return None,
                                }
                            }
                        }
                        unique_shape
                    })
                    .collect();
                let elided = if load.elidable {
                    site.targets
                        .iter()
                        .map(|target| {
                            if !matches!(target, Call::Inline(..)) {
                                return None;
                            }
                            let primary_bits = target.function().primary_callee_bits?;
                            let mut matched: Option<(u64, Box<JsValue>)> = None;
                            for entry in &inherited {
                                if runtime::Key::from_value(
                                    &entry.value,
                                    target.function().key.arguments,
                                ) == Some(target.function().key)
                                {
                                    let bits = entry.value_bits();
                                    let owning = (bits & JsValue::JIT_KIND_MASK)
                                        >= JsValue::JIT_FIRST_POINTER_TAG;
                                    if !owning || bits != primary_bits {
                                        return None;
                                    }
                                    if matched.is_none() {
                                        matched = Some((bits, Box::new((*entry.value).clone())));
                                    }
                                }
                            }
                            let (bits, snapshot) = matched?;
                            let owner_ptr = std::ptr::from_ref(&*snapshot) as usize;
                            self.dependencies.global_values.push(snapshot);
                            Some((bits, owner_ptr))
                        })
                        .collect()
                } else {
                    vec![None; site.targets.len()]
                };
                Some((
                    load.pc,
                    MethodDispatch {
                        selector: variable,
                        targets: &site.targets,
                        elided,
                        all_paths_selected: Cell::new(false),
                        arm_shapes,
                        load_epoch: Cell::new(None),
                        verified_ordinary_writes: Cell::new(false),
                    },
                ))
            })
            .collect();
        let facts_base = self.facts.len();
        let class_facts = self.receiver_classes(
            function,
            selected,
            &classes,
            staged_init.is_some(),
            &virtuals,
            input_facts,
        );
        let mut receivers = FxHashMap::default();
        let mut merge_resets: FxHashMap<u32, Vec<ReceiverFacts>> = FxHashMap::default();
        let mut result_resets: FxHashMap<u32, Vec<ReceiverFacts>> = FxHashMap::default();
        for (&class, &facts) in &class_facts {
            match classes.origin(class) {
                Some(ClassOrigin::Input(_)) | None => {}
                Some(ClassOrigin::Result(index)) => {
                    let pc = function.plan.operations[index].pc;
                    result_resets.entry(pc).or_default().push(facts);
                }
                Some(ClassOrigin::Merge(index)) => {
                    let pc = function.plan.operations[index].pc;
                    merge_resets.entry(pc).or_default().push(facts);
                }
            }
        }
        for (index, op) in function.plan.operations.iter().enumerate() {
            if let Some(class) = Self::receiver_class(&classes, index, op, staged_init.is_some())
                && let Some(&facts) = class_facts.get(&class)
            {
                receivers.insert(op.pc, facts);
            }
        }
        let this_known_from_caller = input_types.first().is_some_and(|ty| ty.is_object())
            || input_virtuals.first().is_some_and(Option::is_some);
        let this_checked =
            if staged_init.is_none() && !function.code().strict() && !this_known_from_caller {
                let this_ops = function
                    .plan
                    .operations
                    .iter()
                    .filter(|op| matches!(op.step, Step::This(_)))
                    .count();
                if this_ops >= 2 || (this_ops == 1 && function.plan.has_loop_count) {
                    let var = self.builder.declare_var(WORD);
                    let zero = self.word(0);
                    self.builder.def_var(var, zero);
                    Some(var)
                } else {
                    None
                }
            } else {
                None
            };
        let lazy_vm_env = if function.plan.lazy_vm_env {
            debug_assert!(callers.is_empty() && construct_miss.is_none() && caller_exit.is_none());
            let ops = &function.plan.operations;
            let mut may_be_materialized = vec![false; ops.len()];
            let mut mat_pending = Vec::new();
            let mark_mat = |idx: usize, flags: &mut [bool], work: &mut Vec<usize>| {
                if !flags[idx] {
                    flags[idx] = true;
                    work.push(idx);
                }
            };
            for (idx, op) in ops.iter().enumerate() {
                let is_loop_site = loop_sites.contains_key(&op.pc);
                let materializes_here = is_loop_site
                    || matches!(op.step, Step::GetFunction(..))
                    || (matches!(op.step, Step::Call(_))
                        && (selected.boundary_calls.contains(&op.pc)
                            || selected.calls.get(&op.pc).is_some_and(|s| s.boundary)))
                    || (matches!(op.step, Step::Construct(_))
                        && selected.boundary_calls.contains(&op.pc));
                if is_loop_site {
                    mark_mat(idx, &mut may_be_materialized, &mut mat_pending);
                }
                if materializes_here {
                    if let Some(target_pc) = op.target
                        && let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc)
                    {
                        mark_mat(t_idx, &mut may_be_materialized, &mut mat_pending);
                    }
                    if op.step.falls_through()
                        && let Ok(n_idx) = ops.binary_search_by_key(&op.next, |o| o.pc)
                    {
                        mark_mat(n_idx, &mut may_be_materialized, &mut mat_pending);
                    }
                }
            }
            while let Some(idx) = mat_pending.pop() {
                let op = &ops[idx];
                if let Some(target_pc) = op.target
                    && let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc)
                {
                    mark_mat(t_idx, &mut may_be_materialized, &mut mat_pending);
                }
                if op.step.falls_through()
                    && let Ok(n_idx) = ops.binary_search_by_key(&op.next, |o| o.pc)
                {
                    mark_mat(n_idx, &mut may_be_materialized, &mut mat_pending);
                }
            }
            let env_slot = self.stack(size_of::<LazyVmEnv>());
            let active = self.builder.declare_var(types::I8);
            let zero_i8 = self.builder.ins().iconst(types::I8, 0);
            self.builder.def_var(active, zero_i8);
            self.builder
                .ins()
                .stack_store(zero_i8, env_slot, offset_of!(LazyVmEnv, active) as i32);
            let init_mask = self.builder.declare_var(WORD);
            let zero_word = self.word(0);
            self.builder.def_var(init_mask, zero_word);
            let count = function.plan.own_scope_bindings as usize;
            let args_slot = self.stack(size_of::<LazyEnvArgs>());
            let values_slot = self.stack(count.max(1) * size_of::<NativeValue>());
            let out_slots_slot = self.stack(count.max(1) * size_of::<*const JsValue>());
            if !function.code().strict() {
                let this_bits = inputs[0].bits;
                let kind = self.kind(this_bits);
                let is_obj = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    kind,
                    JsValue::JIT_FIRST_POINTER_TAG as i64,
                );
                let is_undef = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    this_bits,
                    JsValue::undefined().jit_bits() as i64,
                );
                let is_null = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    this_bits,
                    JsValue::null().jit_bits() as i64,
                );
                let ok = self.builder.ins().bor(is_obj, is_undef);
                let ok = self.builder.ins().bor(ok, is_null);
                self.require_nonzero(ok, misses[&0]);
            }
            let values_ptr = self.builder.ins().stack_addr(WORD, values_slot, 0);
            for idx in 0..count {
                undefined.store(self.builder, values_ptr, idx);
            }
            let out_slots_ptr = self.builder.ins().stack_addr(WORD, out_slots_slot, 0);
            let args_ptr = self.builder.ins().stack_addr(WORD, args_slot, 0);
            inputs[0].store(self.builder, args_ptr, 0);
            inputs[1].store(self.builder, args_ptr, 1);
            self.builder.ins().store(
                MemFlags::trusted(),
                values_ptr,
                args_ptr,
                offset_of!(LazyEnvArgs, values) as i32,
            );
            self.builder.ins().store(
                MemFlags::trusted(),
                out_slots_ptr,
                args_ptr,
                offset_of!(LazyEnvArgs, out_slots) as i32,
            );
            Some(LazyVmEnvState {
                env_slot,
                active,
                init_mask,
                own_count: count,
                args_slot,
                values_slot,
                out_slots_slot,
                may_be_materialized,
            })
        } else {
            None
        };
        if callers.is_empty() && construct_miss.is_none() && caller_exit.is_none() {
            if self.root_global_poison_addr != 0 {
                let flag = self.word(self.root_global_poison_addr);
                let poisoned = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), flag, 0);
                self.check(poisoned, misses[&0]);
            }
            let inline_stack = max_inline_stack(function, selected);
            let remaining_stack = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                self.activation,
                offset_of!(Activation, remaining_stack) as i32,
            );
            let stack_overflow = self.builder.ins().icmp_imm(
                IntCC::UnsignedLessThan,
                remaining_stack,
                inline_stack as i64,
            );
            self.check(stack_overflow, misses[&0]);
            let inline_depth = max_inline_depth(selected);
            if inline_depth > 1 {
                let deepest = self
                    .builder
                    .ins()
                    .iadd_imm(depth, (inline_depth - 1) as i64);
                let max_depth = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    self.activation,
                    offset_of!(Activation, max_depth) as i32,
                );
                let overflow =
                    self.builder
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThan, deepest, max_depth);
                self.check(overflow, misses[&0]);
            }
        }
        let mut backward_targets: FxHashSet<u32> = function
            .plan
            .operations
            .iter()
            .filter_map(|op| op.target.filter(|&target| target <= op.pc))
            .collect();
        if self_tail_call.is_some() {
            backward_targets.insert(0);
        }
        let captured_slots_base = self.captured_slots.len();
        let captured_batch_base = self.captured_batch_vars.len();
        let mut captured_counts: FxHashMap<usize, usize> = FxHashMap::default();
        let mut locally_init_bindings: FxHashSet<usize> = FxHashSet::default();
        for op in &function.plan.operations {
            let binding = match op.step {
                Step::Captured(_, binding)
                | Step::StoreCaptured(_, binding)
                | Step::CaptureCapturedLocator(Some(_), binding) => Some(binding),
                Step::PutLexical(_, binding)
                | Step::DefInitVar(_, binding)
                | Step::DefVar(binding) => {
                    locally_init_bindings.insert(binding);
                    Some(binding)
                }
                Step::StoreCapturedGlobal(_, BindingRef::Captured { binding_index }) => {
                    Some(binding_index as usize)
                }
                _ => None,
            };
            if let Some(binding) = binding {
                *captured_counts.entry(binding).or_default() += 1;
            }
        }
        let mut outer_candidates: Vec<(usize, usize)> = captured_counts
            .iter()
            .filter(|&(&binding, _)| {
                !locally_init_bindings.contains(&binding)
                    && function.plan.is_outer_captured(code, binding)
            })
            .map(|(&binding, &count)| (binding, count))
            .collect();
        outer_candidates
            .sort_unstable_by_key(|&(binding, count)| (std::cmp::Reverse(count), binding));
        outer_candidates.truncate(32);
        let code_bindings = &function.code().bindings;
        outer_candidates.sort_unstable_by_key(|&(binding, _)| {
            let scope = match code_bindings[binding].scope() {
                boa_ast::scope::BindingLocatorScope::Stack(index) => index as usize,
                _ => usize::MAX,
            };
            (scope, binding)
        });
        let mut captured_batch = None;
        let mut zero_slot = None;
        if !outer_candidates.is_empty() {
            let binding_list: Box<[u32]> = outer_candidates
                .iter()
                .map(|&(b, _)| u32::try_from(b).expect("binding index fits in u32"))
                .collect();
            let count = binding_list.len();
            let list_ptr = binding_list.as_ptr() as usize;
            self.dependencies.captured_binding_lists.push(binding_list);
            let promote_immediately = selected.recursive || selected.has_self_recursion;
            let cache = Box::new(CapturedSlotsCache::new(count, promote_immediately));
            let cache_addr = std::ptr::from_ref(&*cache) as usize;
            let slots_addr = cache.slots_ptr() as usize;
            self.dependencies.captured_slots_caches.push(cache);
            let frame_has_calls = function
                .plan
                .operations
                .iter()
                .any(|op| matches!(op.step, Step::Call(_) | Step::Construct(_)));
            let local_slots =
                frame_has_calls.then(|| self.stack((count + 1) * size_of::<*const JsValue>()));
            let z = *zero_slot.get_or_insert_with(|| self.word(0));
            let base_var = self.builder.declare_var(WORD);
            self.builder.def_var(base_var, z);
            self.captured_batch_vars
                .push((base_var, cache_addr, slots_addr, inputs[1].bits));
            let indices = outer_candidates
                .iter()
                .enumerate()
                .map(|(idx, &(binding, _))| (binding, idx))
                .collect();
            captured_batch = Some(CapturedBatch {
                base_var,
                cache_addr,
                slots_addr,
                local_slots,
                list_ptr,
                function_word: std::ptr::from_ref(&**function) as usize,
                count,
                indices,
            });
        }
        let poison_flag = if function.plan.needs_binding_env_guard() {
            let entry_miss = construct_miss.unwrap_or_else(|| misses[&0]);
            self.resolve_binding_env_guard(function, inputs[1], captured_batch.as_ref(), entry_miss)
        } else {
            None
        };
        let mut captured_slots = FxHashMap::default();
        if !captured_counts.is_empty() {
            let has_loop = !backward_targets.is_empty() || function.plan.has_loop_count;
            for (binding, count) in captured_counts {
                if captured_batch
                    .as_ref()
                    .is_some_and(|batch| batch.indices.contains_key(&binding))
                {
                    continue;
                }
                if count >= 2 || has_loop {
                    let z = *zero_slot.get_or_insert_with(|| self.word(0));
                    let var = self.builder.declare_var(WORD);
                    self.builder.def_var(var, z);
                    captured_slots.insert(binding, var);
                    self.captured_slots.push(var);
                }
            }
        }
        let empty_tco_pcs = FxHashSet::default();
        let tco_pcs_ref = self_tail_call
            .as_ref()
            .map_or(&empty_tco_pcs, |tco| &tco.pcs);
        let (return_transient_calls, transient_shared_loads) = if staged_init.is_none()
            && !function.plan.lazy_vm_env
            && function.realm.global_object().borrow().shape().is_unique()
        {
            let return_transient_calls = compute_frame_return_transient_calls(
                function,
                selected,
                &classes,
                &virtuals,
                return_transient,
                &self.ic_fallback_sites,
                self.allow_speculate_ic,
            );
            let transient_shared_loads = compute_frame_transient_shared_loads(
                function,
                selected,
                &classes,
                &types,
                &virtuals,
                &virtual_constructs,
                &virtual_edges,
                input_virtuals,
                return_virtual,
                return_transient,
                &return_transient_calls,
                self.self_preserves_shapes,
                self.self_materializes,
                &self.self_written_globals,
                &self.self_written_properties,
                &self.self_written_captured,
                tco_pcs_ref,
                &self.ic_fallback_sites,
                self.allow_speculate_ic,
                &self.skip_const_globals,
            );
            (return_transient_calls, transient_shared_loads)
        } else {
            (FxHashMap::default(), FxHashSet::default())
        };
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
            staged_deferred,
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
            virtual_args,
            virtual_constructs,
            virtual_deferred_constructs,
            virtual_op_states,
            virtual_edges,
            input_virtuals,
            return_virtual,
            can_return,
            class_facts,
            receivers,
            merge_resets,
            result_resets,
            is_construct,
            caller_exit,
            this_checked,
            captured_slots,
            captured_batch,
            transient_shared_loads,
            return_transient_calls,
            const_objects: {
                let mut map = FxHashMap::default();
                for (index, opt) in input_const_objects.iter().enumerate() {
                    if let Some(obj) = opt {
                        map.insert(ValueClasses::input(index), obj.clone());
                    }
                }
                std::cell::RefCell::new(map)
            },
            const_types: std::cell::RefCell::new(FxHashMap::default()),
            class_aliases: {
                let mut map = FxHashMap::default();
                for (index, &alias) in input_aliases.iter().enumerate() {
                    if alias != 0 {
                        map.insert(ValueClasses::input(index), alias);
                    }
                }
                std::cell::RefCell::new(map)
            },
            lazy_vm_env,
            self_tail_call,
        };
        let ops = &function.plan.operations;
        let mut pred_count = vec![0u32; ops.len()];
        if !ops.is_empty() {
            pred_count[0] = if frame.self_tail_call.is_some() { 2 } else { 1 };
        }
        for op in ops {
            if let Some(target_pc) = op.target
                && let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc)
            {
                pred_count[t_idx] = pred_count[t_idx].saturating_add(1);
            }
            if op.step.falls_through()
                && let Ok(n_idx) = ops.binary_search_by_key(&op.next, |o| o.pc)
            {
                pred_count[n_idx] = pred_count[n_idx].saturating_add(1);
            }
        }
        for &pc in &opaque {
            if let Ok(idx) = ops.binary_search_by_key(&pc, |o| o.pc) {
                pred_count[idx] = pred_count[idx].saturating_add(2);
            }
        }
        let mut saved_caches: FxHashMap<u32, FxHashMap<(u32, JsString), CachedSlot>> =
            FxHashMap::default();
        if opaque.contains(&0) {
            self.slot_cache.clear();
        } else {
            saved_caches.insert(0, std::mem::take(&mut self.slot_cache));
        }
        let (loop_clobbered_masks, loop_slot_effects) = self.compute_loop_effects(
            function,
            selected,
            &backward_targets,
            &opaque,
            &loop_sites,
            frame.self_tail_call.is_some(),
        );
        let mut saved_masks: FxHashMap<u32, KnownValidMasks> = FxHashMap::default();
        if !opaque.contains(&0) {
            saved_masks.insert(0, self.known_valid_masks);
        }
        self.known_valid_masks = KnownValidMasks::default();
        self.builder.ins().jump(frame.blocks[&0], &[]);
        let mut skip_until = 0usize;
        for (op_index, operation) in ops.iter().enumerate() {
            if op_index < skip_until {
                continue;
            }
            self.builder.switch_to_block(frame.blocks[&operation.pc]);
            if operation.pc == 0
                && let Some(RootBases::Dynamic(obj_var, own_var)) = frame.root_bases
            {
                let obj = self.root_count::<true>();
                let own = self.root_count::<false>();
                self.builder.def_var(obj_var, obj);
                self.builder.def_var(own_var, own);
            }
            self.forget(frame.merge_resets.get(&operation.pc));
            self.slot_cache = if opaque.contains(&operation.pc) {
                FxHashMap::default()
            } else if backward_targets.contains(&operation.pc) {
                let mut incoming = saved_caches.remove(&operation.pc).unwrap_or_default();
                if !incoming.is_empty() {
                    if let Some((mutated, clobbers_shapes)) = loop_slot_effects.get(&operation.pc) {
                        mutated.apply_to(&mut incoming, true);
                        if frame.root_bases.is_some() {
                            incoming.retain(|_, entry| entry.non_owning);
                            for entry in incoming.values_mut() {
                                entry.source_facts = None;
                            }
                        } else if *clobbers_shapes {
                            for entry in incoming.values_mut() {
                                entry.source_facts = None;
                            }
                        }
                    } else {
                        incoming.clear();
                    }
                }
                incoming
            } else {
                saved_caches.remove(&operation.pc).unwrap_or_default()
            };
            self.known_valid_masks = if opaque.contains(&operation.pc) {
                KnownValidMasks::default()
            } else if backward_targets.contains(&operation.pc) {
                let incoming = saved_masks.remove(&operation.pc).unwrap_or_default();
                let clobbered = loop_clobbered_masks
                    .get(&operation.pc)
                    .copied()
                    .unwrap_or(KnownValidMasks::ALL);
                incoming.subtract(clobbered)
            } else {
                saved_masks.remove(&operation.pc).unwrap_or_default()
            };
            let check_preemption =
                (callers.is_empty() && construct_miss.is_none() && operation.pc == 0)
                    || backward_targets.contains(&operation.pc);
            let loop_site = loop_sites.get(&operation.pc).copied();
            let is_init_step = |step: &Step| {
                matches!(
                    step,
                    Step::PutLexical(..) | Step::DefInitVar(..) | Step::DefVar(_)
                )
            };
            let is_pure_setup_step = |step: &Step| match *step {
                Step::Argument(dst, _) | Step::Primitive(Primitive::Constant(dst, _)) => {
                    matches!(frame.registers[usize::from(dst)], RegSlot::Boxed(..))
                }
                Step::Primitive(Primitive::Move(dst, src)) => {
                    matches!(frame.registers[usize::from(dst)], RegSlot::Boxed(..))
                        && matches!(frame.registers[usize::from(src)], RegSlot::Boxed(..))
                }
                _ => false,
            };
            let mut batch_end = op_index + 1;
            let mut init_count = usize::from(
                frame.lazy_vm_env.is_none()
                    && frame.can_return[op_index]
                    && is_init_step(&operation.step),
            );
            if init_count == 1 {
                let mut scan = op_index + 1;
                while scan < ops.len() && init_count < 32 && scan - op_index < 64 {
                    let prev = &ops[scan - 1];
                    let curr = &ops[scan];
                    let is_init = is_init_step(&curr.step);
                    if !frame.can_return[scan]
                        || (!is_init && !is_pure_setup_step(&curr.step))
                        || pred_count[scan] != 1
                        || prev.next != curr.pc
                        || backward_targets.contains(&curr.pc)
                        || loop_sites.contains_key(&curr.pc)
                        || frame.virtual_edges.contains_key(&(scan - 1, curr.pc))
                        || frame.merge_resets.contains_key(&curr.pc)
                    {
                        break;
                    }
                    scan += 1;
                    if is_init {
                        init_count += 1;
                        batch_end = scan;
                    }
                }
            }
            let literal_slot_fusion = if init_count < 2
                && frame.can_return[op_index]
                && operation.target.is_none()
                && op_index + 1 < ops.len()
            {
                let next_op = &ops[op_index + 1];
                if frame.can_return[op_index + 1]
                    && operation.next == next_op.pc
                    && next_op.target.is_none()
                    && pred_count[op_index + 1] == 1
                    && !backward_targets.contains(&next_op.pc)
                    && !opaque.contains(&next_op.pc)
                    && !loop_sites.contains_key(&next_op.pc)
                    && !frame.virtual_edges.contains_key(&(op_index, next_op.pc))
                    && !frame.merge_resets.contains_key(&next_op.pc)
                    && frame.blocks.contains_key(&next_op.next)
                    && let Step::DefineOwnProperty(target, src, _) = next_op.step
                    && let Some(&slot_index) = frame.function.plan.literal_slots.get(&next_op.pc)
                {
                    let dead_after = (frame.function.plan.live_registers(next_op.next)
                        & (1_u64 << u32::from(src)))
                        == 0;
                    let matches_producer = match operation.step {
                        Step::NewI32Array(dst, _, (tmp, _)) => {
                            dead_after
                                && u32::from(dst) == u32::from(src)
                                && u32::from(target) != u32::from(dst)
                                && u32::from(tmp) != u32::from(target)
                        }
                        Step::Concat3(dst, _, _, third) => {
                            let c_ok = match third {
                                ConcatThird::Register(_) => true,
                                ConcatThird::Literal(c, _) => u32::from(c) != u32::from(target),
                            };
                            dead_after
                                && c_ok
                                && u32::from(dst) == u32::from(src)
                                && u32::from(target) != u32::from(dst)
                        }
                        _ => false,
                    };
                    matches_producer.then_some((target, slot_index))
                } else {
                    None
                }
            } else {
                None
            };
            let (end_index, end_op, jumped_target, fell_through) = if init_count >= 2 {
                skip_until = batch_end;
                let fell = self.emit_frame_binding_init_batch(
                    &frame,
                    op_index,
                    batch_end,
                    init_count,
                    callers,
                    check_preemption,
                    loop_site,
                );
                (batch_end - 1, &ops[batch_end - 1], false, fell)
            } else if let Some((target, slot_index)) = literal_slot_fusion {
                skip_until = op_index + 2;
                let fell = self.emit_literal_slot_fusion(
                    &frame,
                    op_index,
                    target,
                    slot_index,
                    callers,
                    check_preemption,
                    loop_site,
                );
                (op_index + 1, &ops[op_index + 1], false, fell)
            } else {
                let (jt, ft) = self.operation(
                    &frame,
                    op_index,
                    operation,
                    callers,
                    check_preemption,
                    loop_site,
                );
                (op_index, operation, jt, ft)
            };
            let mut push_masks = |succ_pc: u32, masks: KnownValidMasks| {
                if succ_pc > end_op.pc && !opaque.contains(&succ_pc) {
                    let edge_masks = if frame.virtual_edges.contains_key(&(end_index, succ_pc)) {
                        KnownValidMasks::default()
                    } else {
                        masks
                    };
                    saved_masks
                        .entry(succ_pc)
                        .and_modify(|existing| *existing = existing.intersect(edge_masks))
                        .or_insert(edge_masks);
                }
            };
            if jumped_target && let Some(target_pc) = end_op.target {
                push_masks(target_pc, self.known_valid_masks);
            }
            if fell_through {
                push_masks(end_op.next, self.known_valid_masks);
            }
            let target_pc = jumped_target
                .then_some(end_op.target)
                .flatten()
                .filter(|&succ_pc| succ_pc > end_op.pc && !opaque.contains(&succ_pc));
            let next_pc = fell_through
                .then_some(end_op.next)
                .filter(|&succ_pc| succ_pc > end_op.pc && !opaque.contains(&succ_pc));
            let push_cache =
                |saved_caches: &mut FxHashMap<u32, FxHashMap<(u32, JsString), CachedSlot>>,
                 succ_pc: u32,
                 owned: Option<FxHashMap<(u32, JsString), CachedSlot>>,
                 cache_ref: Option<&FxHashMap<(u32, JsString), CachedSlot>>| {
                    let clear = frame.virtual_edges.contains_key(&(end_index, succ_pc));
                    match saved_caches.entry(succ_pc) {
                        std::collections::hash_map::Entry::Vacant(slot) => {
                            slot.insert(if clear {
                                FxHashMap::default()
                            } else if let Some(owned) = owned {
                                owned
                            } else {
                                cache_ref.cloned().unwrap_or_default()
                            });
                        }
                        std::collections::hash_map::Entry::Occupied(mut slot) => {
                            let cache = owned.as_ref().or(cache_ref);
                            if clear || cache.is_none_or(FxHashMap::is_empty) {
                                slot.get_mut().clear();
                            } else if let Some(cache) = cache {
                                Self::intersect_slot_caches(slot.get_mut(), cache);
                            }
                        }
                    }
                };
            match (target_pc, next_pc) {
                (Some(t_pc), Some(n_pc)) => {
                    push_cache(&mut saved_caches, t_pc, None, Some(&self.slot_cache));
                    let owned = std::mem::take(&mut self.slot_cache);
                    push_cache(&mut saved_caches, n_pc, Some(owned), None);
                }
                (Some(t_pc), None) => {
                    let owned = std::mem::take(&mut self.slot_cache);
                    push_cache(&mut saved_caches, t_pc, Some(owned), None);
                }
                (None, Some(n_pc)) => {
                    let owned = std::mem::take(&mut self.slot_cache);
                    push_cache(&mut saved_caches, n_pc, Some(owned), None);
                }
                (None, None) => {
                    self.slot_cache.clear();
                }
            }
        }
        self.slot_cache.clear();
        self.known_valid_masks = KnownValidMasks::default();
        if construct_miss.is_none() {
            for (op_index, operation) in ops.iter().enumerate() {
                self.emit_miss(&frame, op_index, operation, callers);
            }
        }
        self.captured_slots.truncate(captured_slots_base);
        self.captured_batch_vars.truncate(captured_batch_base);
        self.facts.truncate(facts_base);
        self.last_return_slot_cache =
            std::mem::replace(&mut self.return_slot_cache, outer_return_cache).into_value();
        self.last_return_known_masks =
            std::mem::replace(&mut self.return_known_masks, outer_return_known_masks).into_value();
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_literal_slot_fusion(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        target: crate::vm::opcode::RegisterOperand,
        slot_index: u32,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
    ) -> bool {
        let ops = &frame.function.plan.operations;
        let op = &ops[op_index];
        let next_index = op_index + 1;
        let next_op = &ops[next_index];
        let miss = frame.construct_miss.unwrap_or_else(|| frame.misses[&op.pc]);
        if check_preemption {
            self.emit_preemption_check(miss);
        }
        if let Some(site) = loop_site {
            self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
            self.clobber();
            self.emit_loop_site(frame, site, callers);
        }
        let target_pair = frame.registers[usize::from(target)].get_pair(self.builder);
        let data = verified_storage_data(self.builder, target_pair.bits);
        let slot_ptr = self
            .builder
            .ins()
            .iadd_imm(data, i64::from(slot_index) * size_of::<u64>() as i64);
        match op.step {
            Step::NewI32Array(_, array_index, (tmp, last_val)) => {
                let slice = &frame.function.plan.i32_arrays[array_index];
                let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                let values_ptr = self.word(slice.as_ptr() as usize);
                let len = self.word(slice.len());
                self.invoke(
                    self.signatures.materialize_lazy_vm_env,
                    new_i32_array_into_slot as *const () as usize,
                    &[function, slot_ptr, values_ptr, len],
                );
                self.invalidate_slot_cache_gc();
                let last_bits = JsValue::new(last_val).jit_bits();
                frame.registers[usize::from(tmp)].set_const(self.builder, last_bits);
            }
            Step::Concat3(dst, a, b, third) => {
                let first = frame.registers[usize::from(a)].get_pair(self.builder);
                let second = frame.registers[usize::from(b)].get_pair(self.builder);
                let (third_pair, lit_dst) = match third {
                    ConcatThird::Register(c) => {
                        (frame.registers[usize::from(c)].get_pair(self.builder), None)
                    }
                    ConcatThird::Literal(c, lit_idx) => {
                        let literal = &frame.function.literals[&lit_idx];
                        let (bits, owner) = if let Some(name_idx) = type_name_index(literal) {
                            let owner_ptr = self.type_names + name_idx * size_of::<JsValue>();
                            // SAFETY: `self.type_names` points into `Tier::type_names: Box<[JsValue; 8]>`,
                            // which remains pinned and GC-traced for the tier's lifetime.
                            let bits =
                                unsafe { (*(owner_ptr as *const JsValue)).jit_bits() } as usize;
                            (self.word(bits), self.word(owner_ptr))
                        } else {
                            (
                                self.word(literal.jit_bits() as usize),
                                self.word(std::ptr::from_ref(&**literal) as usize),
                            )
                        };
                        (Pair { bits, owner }, Some(c))
                    }
                };
                let ok = self.helper(
                    self.signatures.call,
                    concat_strings_3_into_slot as *const () as usize,
                    &[
                        slot_ptr,
                        first.bits,
                        first.owner,
                        second.bits,
                        second.owner,
                        third_pair.bits,
                        third_pair.owner,
                    ],
                );
                self.require_nonzero(ok, miss);
                self.invalidate_slot_cache_gc();
                if let Some(c) = lit_dst
                    && u32::from(c) != u32::from(dst)
                {
                    frame.registers[usize::from(c)].set_pair(self.builder, third_pair);
                }
            }
            _ => unreachable!("literal slot fusion only handles NewI32Array and Concat3"),
        }
        self.forget(frame.result_resets.get(&op.pc));
        self.forget(frame.result_resets.get(&next_op.pc));
        let next = frame.blocks[&next_op.next];
        self.emit_edge_actions(frame, next_index, next_op.next, miss);
        self.builder.ins().jump(next, &[]);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_frame_binding_init_batch(
        &mut self,
        frame: &Frame<'_>,
        start_index: usize,
        end_index: usize,
        init_count: usize,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
    ) -> bool {
        let ops = &frame.function.plan.operations;
        let first_op = &ops[start_index];
        let last_index = end_index - 1;
        let last_op = &ops[last_index];
        let miss = frame
            .construct_miss
            .unwrap_or_else(|| frame.misses[&first_op.pc]);
        if check_preemption {
            self.emit_preemption_check(miss);
        }
        if let Some(site) = loop_site {
            self.clobber();
            self.emit_loop_site(frame, site, callers);
        }
        let items_slot = self.stack(init_count * size_of::<FrameBindingInit>());
        let items_ptr = self.builder.ins().stack_addr(WORD, items_slot, 0);
        let mut has_def_var = false;
        let zero = self.word(0);
        let mut pending_regs: Vec<(usize, Pair)> = Vec::new();
        let mut init_bindings: Vec<(usize, usize)> = Vec::with_capacity(init_count);
        let mut item_idx = 0usize;
        for op in &ops[start_index..end_index] {
            match op.step {
                Step::Argument(dst, index) => {
                    let value = frame
                        .input(self.builder, index + 2)
                        .unwrap_or_else(|| self.immediate(JsValue::undefined().jit_bits()));
                    let dst_idx = usize::from(dst);
                    if let Some((_, pair)) = pending_regs.iter_mut().find(|(r, _)| *r == dst_idx) {
                        *pair = value;
                    } else {
                        pending_regs.push((dst_idx, value));
                    }
                }
                Step::Primitive(Primitive::Constant(dst, bits)) => {
                    let value = self.immediate(bits);
                    let dst_idx = usize::from(dst);
                    if let Some((_, pair)) = pending_regs.iter_mut().find(|(r, _)| *r == dst_idx) {
                        *pair = value;
                    } else {
                        pending_regs.push((dst_idx, value));
                    }
                }
                Step::Primitive(Primitive::Move(dst, src)) => {
                    let src_idx = usize::from(src);
                    let value = pending_regs
                        .iter()
                        .find(|(r, _)| *r == src_idx)
                        .map_or_else(
                            || frame.registers[src_idx].get_pair(self.builder),
                            |&(_, pair)| pair,
                        );
                    let dst_idx = usize::from(dst);
                    if let Some((_, pair)) = pending_regs.iter_mut().find(|(r, _)| *r == dst_idx) {
                        *pair = value;
                    } else {
                        pending_regs.push((dst_idx, value));
                    }
                }
                Step::PutLexical(src, binding) | Step::DefInitVar(src, binding) => {
                    let src_idx = usize::from(src);
                    let value = pending_regs
                        .iter()
                        .find(|(r, _)| *r == src_idx)
                        .map_or_else(
                            || frame.registers[src_idx].get_pair(self.builder),
                            |&(_, pair)| pair,
                        );
                    let base_off = (item_idx * size_of::<FrameBindingInit>()) as i32;
                    let flags = if frame.captured_slots.contains_key(&binding) {
                        FRAME_BINDING_INIT_WANT_SLOT
                    } else {
                        0
                    };
                    let binding_word = self.word(binding | flags);
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        binding_word,
                        items_ptr,
                        base_off + offset_of!(FrameBindingInit, binding) as i32,
                    );
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        value.bits,
                        items_ptr,
                        base_off + offset_of!(FrameBindingInit, bits) as i32,
                    );
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        value.owner,
                        items_ptr,
                        base_off + offset_of!(FrameBindingInit, owner) as i32,
                    );
                    init_bindings.push((item_idx, binding));
                    item_idx += 1;
                }
                Step::DefVar(binding) => {
                    has_def_var = true;
                    let base_off = (item_idx * size_of::<FrameBindingInit>()) as i32;
                    let flags = FRAME_BINDING_INIT_DEF_VAR
                        | if frame.captured_slots.contains_key(&binding) {
                            FRAME_BINDING_INIT_WANT_SLOT
                        } else {
                            0
                        };
                    let binding_word = self.word(binding | flags);
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        binding_word,
                        items_ptr,
                        base_off + offset_of!(FrameBindingInit, binding) as i32,
                    );
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        zero,
                        items_ptr,
                        base_off + offset_of!(FrameBindingInit, bits) as i32,
                    );
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        zero,
                        items_ptr,
                        base_off + offset_of!(FrameBindingInit, owner) as i32,
                    );
                    init_bindings.push((item_idx, binding));
                    item_idx += 1;
                }
                _ => unreachable!("batch contains only frame binding init and pure setup ops"),
            }
        }
        debug_assert_eq!(item_idx, init_count);
        let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
        let count_word = self.word(init_count);
        let wrote = self.helper(
            self.signatures.write_global,
            init_frame_bindings_batch as *const () as usize,
            &[self.activation, function, items_ptr, count_word],
        );
        self.require_nonzero(wrote, miss);
        for (dst_idx, value) in pending_regs {
            frame.registers[dst_idx].set_pair(self.builder, value);
        }
        for (i, binding) in init_bindings {
            if let Some(&var) = frame.captured_slots.get(&binding) {
                let base_off = (i * size_of::<FrameBindingInit>()) as i32;
                let slot = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    items_ptr,
                    base_off + offset_of!(FrameBindingInit, owner) as i32,
                );
                self.builder.def_var(var, slot);
                self.nonzero.push(slot);
            }
        }
        if has_def_var {
            self.invalidate_slot_cache_all();
        }
        let next = frame.blocks.get(&last_op.next).copied().unwrap_or(miss);
        if next != miss {
            self.emit_edge_actions(frame, last_index, last_op.next, miss);
        }
        self.builder.ins().jump(next, &[]);
        next != miss
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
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
    ) -> FrameVirtualPlan {
        let mut candidates: FxHashMap<u32, VirtualSpec> = FxHashMap::default();
        let mut local_metas: FxHashMap<
            u32,
            (u32, bool, VirtualConstructMeta, Option<DeferredChildSpec>),
        > = FxHashMap::default();
        let mut init_state_lists: FxHashMap<u32, Vec<Vec<PropertyKey>>> = FxHashMap::default();
        let mut extra_state_lists: FxHashMap<u32, Vec<Vec<PropertyKey>>> = FxHashMap::default();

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
                        let deferred = detect_staged_deferred_child(site);
                        let deferred_key = deferred
                            .as_ref()
                            .map(|d| (d.key.clone(), d.child_meta.template.final_shape_addr));
                        let deferred_field_count = deferred
                            .as_ref()
                            .map_or(0, |d| d.child_meta.template.keys.len());
                        let class = classes.result(op_index, 0);
                        let spec = VirtualSpec {
                            base_shape_addr: meta.base_shape_addr,
                            final_shape_addr: meta.template.final_shape_addr,
                            keys: Rc::clone(&meta.template.keys),
                            deferred_key,
                            deferred_field_count,
                            growing: false,
                        };
                        init_state_lists.insert(class, vec![meta.template.keys.to_vec()]);
                        candidates.insert(class, spec);
                        local_metas.insert(class, (op.pc, true, meta, deferred));
                    }
                }
                Step::Call(_) => {
                    if let Some(site) = selected.calls.get(&op.pc)
                        && !site.boundary
                        && site.fn_call.is_none()
                        && !site.targets.is_empty()
                        && site.targets.iter().all(|t| matches!(t, Call::Inline(..)))
                    {
                        let mut combined: Option<CalleeReturnVirtual> = None;
                        let mut all_ok = true;
                        for target in &site.targets {
                            let Call::Inline(callee, callee_selected) = target else {
                                all_ok = false;
                                break;
                            };
                            let Some(crv) = callee_return_virtual(
                                callee,
                                callee_selected,
                                self.self_materializes,
                            ) else {
                                all_ok = false;
                                break;
                            };
                            match &mut combined {
                                None => combined = Some(crv),
                                Some(prev) => {
                                    let prev_def = prev
                                        .deferred
                                        .as_ref()
                                        .map(|d| (&d.key, d.child_meta.template.final_shape_addr));
                                    let cur_def = crv
                                        .deferred
                                        .as_ref()
                                        .map(|d| (&d.key, d.child_meta.template.final_shape_addr));
                                    if prev.meta.base_shape_addr != crv.meta.base_shape_addr
                                        || prev_def != cur_def
                                    {
                                        all_ok = false;
                                        break;
                                    }
                                    for ks in crv.exit_key_lists {
                                        if !prev.exit_key_lists.contains(&ks) {
                                            prev.exit_key_lists.push(ks);
                                        }
                                    }
                                    for ks in crv.all_key_lists {
                                        if !prev.all_key_lists.contains(&ks) {
                                            prev.all_key_lists.push(ks);
                                        }
                                    }
                                }
                            }
                        }
                        if all_ok
                            && let Some(crv) = combined
                            && crv.all_key_lists.len() <= MAX_VIRTUAL_STATES
                        {
                            let deferred_key = crv
                                .deferred
                                .as_ref()
                                .map(|d| (d.key.clone(), d.child_meta.template.final_shape_addr));
                            let deferred_field_count = crv
                                .deferred
                                .as_ref()
                                .map_or(0, |d| d.child_meta.template.keys.len());
                            let growing =
                                crv.exit_key_lists.len() > 1 || crv.all_key_lists.len() > 1;
                            let class = classes.result(op_index, 0);
                            let spec = VirtualSpec {
                                base_shape_addr: crv.meta.base_shape_addr,
                                final_shape_addr: crv.meta.template.final_shape_addr,
                                keys: Rc::clone(&crv.meta.template.keys),
                                deferred_key,
                                deferred_field_count,
                                growing,
                            };
                            init_state_lists.insert(class, crv.exit_key_lists);
                            if crv.all_key_lists.len() > 1 {
                                extra_state_lists.insert(class, crv.all_key_lists);
                            }
                            candidates.insert(class, spec);
                            local_metas.insert(class, (op.pc, false, crv.meta, crv.deferred));
                        }
                    }
                }
                _ => {}
            }
        }

        if candidates.is_empty() {
            return FrameVirtualPlan::default();
        }

        let ops = &function.plan.operations;
        let reachable = compute_reachable_ops(ops, opaque);
        let afters: Vec<_> = ops
            .iter()
            .enumerate()
            .map(|(idx, op)| classes.transfer_copy(idx, op))
            .collect();

        propagate_merge_virtuals(
            function,
            classes,
            opaque,
            &reachable,
            can_return,
            &afters,
            &mut candidates,
        );

        let (mut growing_groups, virtual_op_states) = discover_growing_states(
            function,
            classes,
            &reachable,
            can_return,
            &afters,
            &mut candidates,
            &init_state_lists,
            &extra_state_lists,
            &mut local_metas,
            allowed_return_class.zip(return_virtual),
        );

        let escaped = find_escaped_classes(
            function,
            selected,
            classes,
            opaque,
            &reachable,
            can_return,
            &afters,
            &candidates,
            &growing_groups,
            &virtual_op_states,
            allowed_return_class,
            self.self_materializes,
        );

        // Materialize `VirtualStateTable` dependencies only for growing groups with
        // at least one non-escaped class.
        let mut group_tables: FxHashMap<
            (usize, DeferredKey),
            (
                usize,
                Rc<[Rc<[PropertyKey]>]>,
                Rc<[usize]>,
                Rc<[PropertyKey]>,
            ),
        > = FxHashMap::default();
        for (cls, spec) in &candidates {
            if escaped.contains(cls) || !spec.growing {
                continue;
            }
            let gkey = spec.group_key();
            if group_tables.contains_key(&gkey) {
                continue;
            }
            if let Some(group) = growing_groups.remove(&gkey) {
                let table_ptr = if let Some(table) = group.table {
                    let ptr = std::ptr::from_ref(&*table) as usize;
                    self.dependencies.virtual_state_tables.push(table);
                    ptr
                } else {
                    group
                        .existing_table_ptr
                        .expect("reused growing group must carry table_ptr")
                };
                group_tables.insert(
                    gkey,
                    (
                        table_ptr,
                        group.state_keys,
                        group.state_shape_addrs,
                        group.union_keys,
                    ),
                );
            }
        }

        let mut virtuals = FxHashMap::default();
        let mut virtual_constructs = FxHashMap::default();
        let mut virtual_deferred_constructs = FxHashMap::default();
        let mut shape_templates: FxHashMap<usize, usize> = FxHashMap::default();
        let mut deferred_templates: FxHashMap<(PropertyKey, usize), (usize, usize)> =
            FxHashMap::default();

        for (index, opt) in input_virtuals.iter().enumerate() {
            if let Some(vobj) = opt {
                let class = ValueClasses::input(index);
                debug_assert!(
                    !escaped.contains(&class),
                    "inlined callee input virtual must not escape"
                );
                shape_templates.insert(vobj.final_shape_addr, vobj.template_ptr);
                if let Some(ref d) = vobj.deferred {
                    deferred_templates.insert(
                        (d.key.clone(), d.child_shape_addr),
                        (d.template_ptr, d.fields.len()),
                    );
                }
                virtuals.insert(class, vobj.clone());
            }
        }

        if let (Some(ret_vobj), Some(ret_class)) = (return_virtual, allowed_return_class) {
            debug_assert!(
                !escaped.contains(&ret_class),
                "inlined callee return virtual must not escape"
            );
            shape_templates.insert(ret_vobj.final_shape_addr, ret_vobj.template_ptr);
            if let Some(ref d) = ret_vobj.deferred {
                deferred_templates.insert(
                    (d.key.clone(), d.child_shape_addr),
                    (d.template_ptr, d.fields.len()),
                );
            }
            virtuals.insert(ret_class, ret_vobj.clone());
            if let Some((op_pc, true, meta, deferred)) = local_metas.remove(&ret_class) {
                let meta_idx = self.dependencies.virtual_construct_metas.len();
                self.dependencies
                    .virtual_construct_metas
                    .push(Box::new(meta));
                virtual_constructs.insert(op_pc, meta_idx);
                if let Some(def_spec) = deferred {
                    let child_meta_idx = self.dependencies.virtual_construct_metas.len();
                    let child_box = Box::new(def_spec.child_meta);
                    let child_tpl = std::ptr::from_ref(&child_box.template) as usize;
                    let child_shape = child_box.template.final_shape_addr;
                    let child_len = child_box.template.keys.len();
                    self.dependencies.virtual_construct_metas.push(child_box);
                    deferred_templates.insert((def_spec.key, child_shape), (child_tpl, child_len));
                    virtual_deferred_constructs.insert(
                        op_pc,
                        (def_spec.child_pc, child_meta_idx, def_spec.ctor_field_idx),
                    );
                }
            } else {
                local_metas.remove(&ret_class);
            }
        }

        let mut surviving: Vec<_> = local_metas
            .into_iter()
            .filter(|(class, _)| !escaped.contains(class))
            .collect();
        surviving.sort_unstable_by_key(|&(class, _)| class);

        // Collect all local + merge virtual specs so non-interfering Copy-connected
        // classes can share a single VirtualObject (avoiding redundant SSA vars and
        // edge-copy trampoline blocks across CFG joins).
        let mut alloc_specs: Vec<AllocVirtualSpec> = Vec::new();
        for (class, (op_pc, is_construct, meta, deferred)) in surviving {
            let meta_idx = self.dependencies.virtual_construct_metas.len();
            let boxed = Box::new(meta);
            let template_ptr = std::ptr::from_ref(&boxed.template) as usize;
            let base_shape_addr = boxed.base_shape_addr;
            let final_shape_addr = boxed.template.final_shape_addr;
            let default_keys = Rc::clone(&boxed.template.keys);
            self.dependencies.virtual_construct_metas.push(boxed);
            shape_templates.insert(final_shape_addr, template_ptr);
            if is_construct {
                virtual_constructs.insert(op_pc, meta_idx);
            }
            let deferred_key = if let Some(def_spec) = deferred {
                let child_meta_idx = self.dependencies.virtual_construct_metas.len();
                let child_box = Box::new(def_spec.child_meta);
                let child_tpl = std::ptr::from_ref(&child_box.template) as usize;
                let child_shape = child_box.template.final_shape_addr;
                let child_len = child_box.template.keys.len();
                self.dependencies.virtual_construct_metas.push(child_box);
                deferred_templates
                    .insert((def_spec.key.clone(), child_shape), (child_tpl, child_len));
                if is_construct {
                    virtual_deferred_constructs.insert(
                        op_pc,
                        (def_spec.child_pc, child_meta_idx, def_spec.ctor_field_idx),
                    );
                }
                Some((def_spec.key, child_shape))
            } else {
                None
            };
            let group_key = (base_shape_addr, deferred_key.clone());
            let (growing_table_ptr, keys) = if candidates.get(&class).is_some_and(|s| s.growing)
                && let Some((table_ptr, _, _, union_keys)) = group_tables.get(&group_key)
            {
                (Some(*table_ptr), Rc::clone(union_keys))
            } else {
                (None, default_keys)
            };
            alloc_specs.push(AllocVirtualSpec {
                class,
                template_ptr,
                base_shape_addr,
                final_shape_addr,
                keys,
                deferred_key,
                growing_table_ptr,
                group_key,
            });
        }

        let mut surviving_merges: Vec<(u32, VirtualSpec)> = candidates
            .into_iter()
            .filter(|(class, _)| {
                !escaped.contains(class)
                    && !virtuals.contains_key(class)
                    && !alloc_specs.iter().any(|s| s.class == *class)
            })
            .collect();
        surviving_merges.sort_unstable_by_key(|&(class, _)| class);
        for (class, spec) in surviving_merges {
            let group_key = spec.group_key();
            let (growing_table_ptr, keys, template_ptr) = if spec.growing {
                let Some((table_ptr, _, _, union_keys)) = group_tables.get(&group_key) else {
                    continue;
                };
                let tpl = shape_templates
                    .get(&spec.final_shape_addr)
                    .copied()
                    .unwrap_or(0);
                (Some(*table_ptr), Rc::clone(union_keys), tpl)
            } else {
                let Some(&tpl) = shape_templates.get(&spec.final_shape_addr) else {
                    continue;
                };
                (None, spec.keys, tpl)
            };
            alloc_specs.push(AllocVirtualSpec {
                class,
                template_ptr,
                base_shape_addr: spec.base_shape_addr,
                final_shape_addr: spec.final_shape_addr,
                keys,
                deferred_key: spec.deferred_key,
                growing_table_ptr,
                group_key,
            });
        }

        let register_count = function.code().register_count as usize;
        let index_of = |pc: u32| ops.binary_search_by_key(&pc, |op| op.pc).ok();

        if !alloc_specs.is_empty() {
            let spec_idx: FxHashMap<u32, usize> = alloc_specs
                .iter()
                .enumerate()
                .map(|(i, s)| (s.class, i))
                .collect();
            let n = alloc_specs.len();
            let mut interferes: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); n];
            let mut copy_pairs: Vec<(usize, usize)> = Vec::new();
            let mut before_set: Vec<usize> = Vec::new();
            let mut after_set: Vec<usize> = Vec::new();

            let mark_clique = |set: &[usize], interferes: &mut [FxHashSet<usize>]| {
                for i in 0..set.len() {
                    let a = set[i];
                    for &b in &set[i + 1..] {
                        if a != b {
                            interferes[a].insert(b);
                            interferes[b].insert(a);
                        }
                    }
                }
            };

            for (op_idx, op) in ops.iter().enumerate() {
                if !reachable[op_idx] || !can_return[op_idx] {
                    continue;
                }
                let state = classes.state(op_idx);
                let live_regs = function.plan.live_registers(op.pc);
                before_set.clear();
                for (r, &cls) in state.iter().enumerate().take(register_count) {
                    if live_regs & (1_u64 << r) != 0
                        && let Some(&idx) = spec_idx.get(&cls)
                    {
                        before_set.push(idx);
                    }
                }
                for slot in 0..op.depth {
                    if let Some(&idx) = spec_idx.get(&state[MAX_REGISTERS + slot]) {
                        before_set.push(idx);
                    }
                }
                if let Some(&idx) = spec_idx.get(&state[ACCUMULATOR_LOCATION]) {
                    before_set.push(idx);
                }
                mark_clique(&before_set, &mut interferes);

                let after = &afters[op_idx];
                // Any virtual produced by this op (e.g. Call/Construct) executes while
                // live-before virtuals are active and thus interferes with all of them.
                if matches!(op.step, Step::Call(_) | Step::Construct(_)) {
                    let res = classes.result(op_idx, 0);
                    if let Some(&res_idx) = spec_idx.get(&res) {
                        for &b in &before_set {
                            if b != res_idx {
                                interferes[res_idx].insert(b);
                                interferes[b].insert(res_idx);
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
                    let succ_live = function.plan.live_registers(succ_pc);
                    let succ_state = classes.state(succ_idx);
                    after_set.clear();
                    let mut visit_loc = |loc: usize| {
                        let src = after[loc];
                        let dst = succ_state[loc];
                        if let Some(&s_idx) = spec_idx.get(&src) {
                            after_set.push(s_idx);
                            if src != dst
                                && let Some(&d_idx) = spec_idx.get(&dst)
                                && alloc_specs[s_idx].coalescable_with(&alloc_specs[d_idx])
                            {
                                copy_pairs.push((s_idx, d_idx));
                            }
                        }
                    };
                    for r in 0..register_count {
                        if succ_live & (1_u64 << r) != 0 {
                            visit_loc(r);
                        }
                    }
                    for slot in 0..succ_op.depth {
                        visit_loc(MAX_REGISTERS + slot);
                    }
                    visit_loc(ACCUMULATOR_LOCATION);
                    mark_clique(&after_set, &mut interferes);
                }
            }

            let mut group_of: Vec<usize> = (0..n).collect();
            let mut groups: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
            for (a, b) in copy_pairs {
                let ga = group_of[a];
                let gb = group_of[b];
                if ga == gb || !alloc_specs[a].coalescable_with(&alloc_specs[b]) {
                    continue;
                }
                let conflicts = groups[ga]
                    .iter()
                    .any(|&x| groups[gb].iter().any(|&y| interferes[x].contains(&y)));
                if !conflicts {
                    let moved = std::mem::take(&mut groups[gb]);
                    for &member in &moved {
                        group_of[member] = ga;
                    }
                    groups[ga].extend(moved);
                }
            }

            let zero_i8 = self.builder.ins().iconst(types::I8, 0);
            let zero_i32 = self.builder.ins().iconst(types::I32, 0);
            for members in groups {
                let Some(&rep_idx) = members.first() else {
                    continue;
                };
                let rep = &alloc_specs[rep_idx];
                let id = self.next_virtual_id;
                self.next_virtual_id += 1;
                let fields: Rc<[Slot]> = (0..rep.keys.len())
                    .map(|_| Slot::new(self.builder, undefined))
                    .collect();
                let deferred = rep
                    .deferred_key
                    .as_ref()
                    .and_then(|(def_key, child_shape)| {
                        let &(child_tpl, child_len) =
                            deferred_templates.get(&(def_key.clone(), *child_shape))?;
                        let field_idx = rep.keys.iter().position(|k| k == def_key)?;
                        let active = self.builder.declare_var(types::I8);
                        self.builder.def_var(active, zero_i8);
                        let def_fields: Rc<[Slot]> = (0..child_len)
                            .map(|_| Slot::new(self.builder, undefined))
                            .collect();
                        Some(DeferredField {
                            key: def_key.clone(),
                            field_idx,
                            active,
                            template_ptr: child_tpl,
                            child_shape_addr: *child_shape,
                            fields: def_fields,
                        })
                    });
                let states = rep.growing_table_ptr.map(|table_ptr| {
                    let (_, ref state_keys, ref state_shape_addrs, _) =
                        group_tables[&rep.group_key];
                    let state_var = self.builder.declare_var(types::I32);
                    self.builder.def_var(state_var, zero_i32);
                    VirtualStateLayout {
                        state_var,
                        table_ptr,
                        state_keys: Rc::clone(state_keys),
                        state_shape_addrs: Rc::clone(state_shape_addrs),
                    }
                });
                let vobj = VirtualObject {
                    id,
                    template_ptr: rep.template_ptr,
                    base_shape_addr: rep.base_shape_addr,
                    final_shape_addr: rep.final_shape_addr,
                    keys: Rc::clone(&rep.keys),
                    fields,
                    deferred,
                    states,
                };
                for idx in members {
                    virtuals.insert(alloc_specs[idx].class, vobj.clone());
                }
            }
        }

        // Collect virtual edge transitions and max loop root compaction slot count.
        let mut virtual_edges: FxHashMap<(usize, u32), Vec<VirtualEdgeAction>> =
            FxHashMap::default();
        let mut max_compact_owners = 0usize;

        if !virtuals.is_empty() {
            for (pred_idx, pred_op) in ops.iter().enumerate() {
                if !reachable[pred_idx] || !can_return[pred_idx] {
                    continue;
                }
                let after = &afters[pred_idx];
                let fallthrough = pred_op.step.falls_through().then_some(pred_op.next);
                for succ_pc in pred_op.target.into_iter().chain(fallthrough) {
                    let Some(succ_idx) = index_of(succ_pc) else {
                        continue;
                    };
                    let succ_op = &ops[succ_idx];
                    let succ_live = function.plan.live_registers(succ_pc);
                    let succ_state = classes.state(succ_idx);
                    let mut actions = Vec::new();
                    let mut check_loc = |loc: usize| {
                        let src = after[loc];
                        let dst = succ_state[loc];
                        let src_vobj = virtuals.get(&src);
                        let dst_vobj = virtuals.get(&dst);
                        if let (Some(sv), Some(dv)) = (src_vobj, dst_vobj) {
                            if sv.id != dv.id {
                                actions.push(VirtualEdgeAction::Copy { src, dst });
                            }
                        } else if dst_vobj.is_none() && src_vobj.is_some() {
                            actions.push(VirtualEdgeAction::Materialize { src, loc });
                        }
                    };
                    for r in 0..register_count {
                        if succ_live & (1_u64 << r) != 0 {
                            check_loc(r);
                        }
                    }
                    for slot in 0..succ_op.depth {
                        check_loc(MAX_REGISTERS + slot);
                    }
                    check_loc(ACCUMULATOR_LOCATION);
                    if !actions.is_empty() {
                        virtual_edges.insert((pred_idx, succ_pc), actions);
                    }
                }

                if matches!(pred_op.step, Step::Jump)
                    && let Some(target) = pred_op.target
                    && target < pred_op.pc
                    && let Some(target_idx) = index_of(target)
                {
                    let target_live = function.plan.live_registers(target);
                    let target_state = classes.state(target_idx);
                    let mut total_slots = 0usize;
                    let mut seen_ids: FxHashSet<u32> = FxHashSet::default();
                    let mut count_loc = |loc: usize| {
                        if let Some(vobj) = virtuals.get(&target_state[loc]) {
                            if seen_ids.insert(vobj.id) {
                                total_slots += vobj.fields.len()
                                    + vobj.deferred.as_ref().map_or(0, |d| d.fields.len());
                            }
                        } else {
                            total_slots += 1;
                        }
                    };
                    for r in 0..register_count {
                        if target_live & (1_u64 << r) != 0 {
                            count_loc(r);
                        }
                    }
                    for slot in 0..pred_op.depth {
                        count_loc(MAX_REGISTERS + slot);
                    }
                    count_loc(ACCUMULATOR_LOCATION);
                    max_compact_owners = max_compact_owners.max(total_slots);
                }
            }
        }

        FrameVirtualPlan {
            virtuals,
            virtual_constructs,
            virtual_deferred_constructs,
            virtual_op_states,
            virtual_edges,
            max_compact_owners,
        }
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
            Step::InstanceOf(_, left, _) => classes.register(index, left),
            _ => return None,
        };
        // An operation's own result is a new value when it runs again.
        (class != 0 && classes.origin(class) != Some(ClassOrigin::Result(index))).then_some(class)
    }

    /// Chooses the value classes whose facts are worth keeping: those used as
    /// a receiver more than once, inside a loop, or already carrying caller facts.
    fn receiver_classes(
        &mut self,
        function: &Gc<Function>,
        selected: &Selected,
        classes: &ValueClasses,
        staged: bool,
        virtuals: &FxHashMap<u32, VirtualObject>,
        input_facts: &[Option<ReceiverFacts>],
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
            let in_loop = loops.iter().any(|range| range.contains(&op.pc));
            if let Some(class) = Self::receiver_class(classes, index, op, staged)
                && !virtuals.contains_key(&class)
            {
                let entry = uses.entry(class).or_default();
                entry.0 += 1;
                entry.1 |= in_loop;
                entry.2 |= matches!(op.step, Step::Store(..));
            } else if let Step::Call(argc) = op.step
                && let Some(site) = selected.calls.get(&op.pc)
            {
                let mut reads_this = false;
                let mut writes_this = false;
                let mut reads_args = 0u8;
                let mut writes_args = 0u8;
                for target in &site.targets {
                    if let Call::Inline(callee, _) = target {
                        reads_this |= callee.plan.reads_this;
                        writes_this |= callee.plan.writes_this;
                        reads_args |= callee.plan.reads_args;
                        writes_args |= callee.plan.writes_args;
                    }
                }
                let first = op.depth - argc - 2;
                if reads_this || writes_this {
                    let receiver_slot = if site.fn_call.is_some() {
                        (argc >= 1).then_some(first + 2)
                    } else {
                        Some(first)
                    };
                    if let Some(slot) = receiver_slot {
                        let class = classes.operand(index, slot);
                        if class != 0 && !virtuals.contains_key(&class) {
                            let entry = uses.entry(class).or_default();
                            entry.0 += 1;
                            entry.1 |= in_loop;
                            entry.2 |= writes_this;
                        }
                    }
                }
                let used_args = reads_args | writes_args;
                if used_args != 0 {
                    let (arg_base, arg_count) = if site.fn_call.is_some() {
                        (first + 3, argc.saturating_sub(1))
                    } else {
                        (first + 2, argc)
                    };
                    for arg_idx in 0..arg_count.min(8) {
                        let bit = 1_u8 << arg_idx;
                        if used_args & bit != 0 {
                            let class = classes.operand(index, arg_base + arg_idx);
                            if class != 0 && !virtuals.contains_key(&class) {
                                let entry = uses.entry(class).or_default();
                                entry.0 += 1;
                                entry.1 |= in_loop;
                                entry.2 |= writes_args & bit != 0;
                            }
                        }
                    }
                }
            }
        }
        let caller_of = |class: u32| -> Option<ReceiverFacts> {
            match classes.origin(class) {
                Some(ClassOrigin::Input(input)) => input_facts.get(input).copied().flatten(),
                _ => None,
            }
        };
        let mut chosen = uses
            .into_iter()
            .filter(|&(class, (count, in_loop, _))| {
                count >= 2 || in_loop || caller_of(class).is_some()
            })
            .collect::<Vec<_>>();
        chosen.sort_unstable_by_key(|&(class, (count, ..))| (std::cmp::Reverse(count), class));
        chosen.truncate(MAX_RECEIVER_CLASSES);
        let mut zero = None;
        let mut result: FxHashMap<u32, ReceiverFacts> = chosen
            .into_iter()
            .map(|(class, (_, _, writes))| {
                let facts = if let Some(caller) = caller_of(class) {
                    let write_shape = if writes {
                        caller.write_shape.or_else(|| {
                            let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                            let var = self.builder.declare_var(WORD);
                            self.builder.def_var(var, z);
                            self.facts.push(var);
                            Some(var)
                        })
                    } else {
                        caller.write_shape
                    };
                    ReceiverFacts {
                        shape: caller.shape,
                        data: caller.data,
                        write_shape,
                    }
                } else {
                    let z = *zero.get_or_insert_with(|| self.builder.ins().iconst(WORD, 0));
                    let facts = ReceiverFacts::new(self.builder, writes);
                    for var in facts.variables() {
                        self.builder.def_var(var, z);
                        self.facts.push(var);
                    }
                    facts
                };
                (class, facts)
            })
            .collect();
        for (input, &facts) in input_facts.iter().enumerate() {
            if let Some(caller) = facts {
                let class = ValueClasses::input(input);
                if !virtuals.contains_key(&class) {
                    result.entry(class).or_insert(caller);
                }
            }
        }
        result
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
        let receiver = frame.input(self.builder, 0).expect("receiver input");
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
        self.clobber();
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
            let record = self.spill_frame(&snapshot, true, &mut materialized, 0);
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
            self.emit_drop_lazy_vm_env_if_active(frame, true);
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
    ) -> (bool, bool) {
        use Step as S;
        // The cold block owns the pre-bytecode register and operand map. All
        // guards precede their effects, so a successful write is never replayed.
        // Inside an inlined pure constructor, any guard miss rewinds directly
        // to the enclosing `Step::Construct` miss block.
        let miss = frame.construct_miss.unwrap_or_else(|| frame.misses[&op.pc]);
        if !frame.can_return[op_index] {
            self.builder.ins().jump(miss, &[]);
            return (false, false);
        }
        if check_preemption {
            self.emit_preemption_check(miss);
        }
        if let Some(site) = loop_site {
            // The kernel runs arbitrary code before it resumes here.
            self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
            self.clobber();
            self.emit_loop_site(frame, site, callers);
        }
        let reg =
            |operand: crate::vm::opcode::RegisterOperand| frame.registers[usize::from(operand)];
        let reg_ty =
            |operand: crate::vm::opcode::RegisterOperand| frame.reg_type(op_index, operand);
        let mut next = frame.blocks.get(&op.next).copied();
        match op.step {
            S::This(dst) => {
                let this = frame.input(self.builder, 0).expect("this input");
                let known_object = frame.input_types.first().is_some_and(|ty| ty.is_object())
                    || frame.input_virtuals.first().is_some_and(Option::is_some);
                if frame.staged_init.is_none() && !frame.function.code().strict() && !known_object {
                    if let Some(checked_var) = frame.this_checked {
                        let checked = self.builder.use_var(checked_var);
                        let ok = self.builder.create_block();
                        let verify = self.builder.create_block();
                        self.builder.set_cold_block(verify);
                        self.builder.ins().brif(checked, ok, &[], verify, &[]);
                        self.builder.switch_to_block(verify);
                        let kind = self.kind(this.bits);
                        let invalid = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            kind,
                            JsValue::JIT_FIRST_POINTER_TAG as i64,
                        );
                        let pass = self.builder.create_block();
                        self.builder.set_cold_block(pass);
                        self.builder.ins().brif(invalid, miss, &[], pass, &[]);
                        self.builder.switch_to_block(pass);
                        let one = self.word(1);
                        self.builder.def_var(checked_var, one);
                        self.builder.ins().jump(ok, &[]);
                        self.builder.switch_to_block(ok);
                    } else {
                        let kind = self.kind(this.bits);
                        let invalid = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            kind,
                            JsValue::JIT_FIRST_POINTER_TAG as i64,
                        );
                        self.check(invalid, miss);
                    }
                }
                reg(dst).set_pair(self.builder, this);
            }
            S::Argument(dst, index) => {
                let value = frame
                    .input(self.builder, index + 2)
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
                let src_class = frame.classes.register(op_index, src);
                if frame.virtual_args_of(src_class).is_some() {
                    debug_assert_eq!(
                        frame.function.code().ic[index].name,
                        StaticJsStrings::LENGTH
                    );
                    let argc = frame.inputs.len().saturating_sub(2) as i32;
                    reg(dst).set_const(self.builder, JsValue::new(argc).jit_bits());
                } else if let Some(vobj) = frame.virtual_of(src_class) {
                    let key: PropertyKey = frame.function.code().ic[index].name.clone().into();
                    let value = if let Some(layout) = &vobj.states {
                        self.load_growing_virtual(
                            frame, op_index, op.pc, index, src_class, vobj, layout, &key, miss,
                        )
                    } else if let Some(slot_idx) = vobj.slot_of(&key) {
                        if vobj
                            .deferred
                            .as_ref()
                            .is_some_and(|d| d.field_idx == slot_idx)
                        {
                            self.ensure_deferred_materialized(vobj, miss);
                        }
                        vobj.fields[slot_idx].get(self.builder)
                    } else {
                        let method = frame.methods.get(&op.pc);
                        self.load_virtual_inherited_for_shape(
                            frame.function,
                            index,
                            vobj.final_shape_addr,
                            method,
                            miss,
                        )
                    };
                    reg(dst).set_pair(self.builder, value);
                } else if let Some((const_obj, access, const_val)) = {
                    let const_obj = (src_class != 0)
                        .then(|| frame.const_objects.borrow().get(&src_class).cloned())
                        .flatten();
                    const_obj.and_then(|obj| {
                        let name = &frame.function.code().ic[index].name;
                        if self.self_stored_names.contains(name) {
                            return None;
                        }
                        let key: PropertyKey = name.clone().into();
                        let (access, const_val) = frame.function.const_object_slot(&obj, &key)?;
                        if self
                            .skip_const_globals
                            .contains(&(access.object, access.field.index))
                            || matches!(
                                &self.self_written_globals,
                                WrittenGlobals::Slots(slots)
                                    if slots.contains(&(access.object, access.field.index))
                            )
                        {
                            return None;
                        }
                        Some((obj, access, const_val))
                    })
                } {
                    let receiver = reg(src).get_pair(self.builder);
                    let method = frame.methods.get(&op.pc);
                    let const_ty = match &const_val {
                        ConstSlotValue::Primitive(bits) => Some(KnownType::Const(*bits)),
                        ConstSlotValue::Snapshot(val) => {
                            if val.is_object() {
                                Some(KnownType::Object)
                            } else if val.is_string() {
                                Some(KnownType::String)
                            } else {
                                None
                            }
                        }
                    };
                    let (value, next_const_obj) = self.load_const_property(
                        frame.function,
                        op.pc,
                        index,
                        receiver,
                        &const_obj,
                        access,
                        const_val,
                        method,
                        miss,
                    );
                    reg(dst).set_pair(self.builder, value);
                    let dst_class = frame.classes.result(op_index, 0);
                    if dst_class != 0 {
                        if let Some(next_obj) = next_const_obj {
                            frame.const_objects.borrow_mut().insert(dst_class, next_obj);
                        }
                        if let Some(const_ty) = const_ty {
                            frame.const_types.borrow_mut().insert(dst_class, const_ty);
                        }
                    }
                } else {
                    let method = frame.methods.get(&op.pc);
                    let transient = frame.function.plan.transient_loads.contains(&op.pc)
                        || (frame.staged_init.is_none()
                            && frame.virtuals.is_empty()
                            && frame.function.plan.store_transient_loads.contains(&op.pc));
                    let transient_shared =
                        transient || frame.transient_shared_loads.contains(&op.pc);
                    let name = &frame.function.code().ic[index].name;
                    let src_alias = self.alias_for_class(frame, src_class);
                    let cached_hit =
                        if method.is_none() && src_alias != 0 && !self.slot_cache.is_empty() {
                            self.slot_cache.get(&(src_alias, name.clone())).copied()
                        } else {
                            None
                        };
                    let is_unboxed_primitive = matches!(
                        reg(dst),
                        RegSlot::I32(_) | RegSlot::F64(_) | RegSlot::Bool(_)
                    );
                    let dst_class = frame.classes.result(op_index, 0);
                    let dst_facts = frame.class_facts.get(&dst_class).copied();
                    if let Some(cached) = cached_hit {
                        let direct_ok = is_unboxed_primitive
                            || cached.non_owning
                            || match cached.kind {
                                SlotCacheKind::Rooted => true,
                                SlotCacheKind::TransientShared => transient || transient_shared,
                                SlotCacheKind::Transient => transient,
                            };
                        let dst_alias = if cached.dst_alias != 0 {
                            if dst_class != 0 {
                                frame
                                    .class_aliases
                                    .borrow_mut()
                                    .insert(dst_class, cached.dst_alias);
                            }
                            cached.dst_alias
                        } else {
                            self.alias_for_class(frame, dst_class)
                        };
                        let next_source_facts = match (cached.source_facts, dst_facts) {
                            (Some(src_f), Some(dst_f)) => {
                                self.copy_receiver_facts(src_f, dst_f);
                                Some(src_f)
                            }
                            (None, Some(dst_f)) => Some(dst_f),
                            (existing, None) => existing,
                        };
                        if direct_ok {
                            let cached_pair = if cached.non_owning || is_unboxed_primitive {
                                Pair {
                                    bits: cached.value.bits,
                                    owner: self.word(0),
                                }
                            } else {
                                cached.value
                            };
                            reg(dst).set_pair(self.builder, cached_pair);
                            if ((cached.source_facts.is_none() && next_source_facts.is_some())
                                || (cached.dst_alias == 0 && dst_alias != 0))
                                && let Some(entry) =
                                    self.slot_cache.get_mut(&(src_alias, name.clone()))
                            {
                                if entry.source_facts.is_none() {
                                    entry.source_facts = next_source_facts;
                                }
                                if entry.dst_alias == 0 {
                                    entry.dst_alias = dst_alias;
                                }
                            }
                        } else {
                            let upgraded = self.retain_cached_pair(cached.value, miss);
                            reg(dst).set_pair(self.builder, upgraded);
                            let upgraded_entry = CachedSlot {
                                value: upgraded,
                                kind: SlotCacheKind::Rooted,
                                is_index_or_length: cached.is_index_or_length,
                                source_facts: next_source_facts,
                                non_owning: cached.non_owning || is_unboxed_primitive,
                                dst_alias,
                            };
                            self.slot_cache
                                .insert((src_alias, name.clone()), upgraded_entry);
                        }
                    } else {
                        let receiver = reg(src).get_pair(self.builder);
                        let facts = frame.receivers.get(&op.pc).copied();
                        let value = self.load(
                            frame.function,
                            Some(op.pc),
                            index,
                            receiver,
                            reg_ty(src).is_object(),
                            method,
                            facts,
                            transient || is_unboxed_primitive,
                            transient_shared,
                            miss,
                        );
                        reg(dst).set_pair(self.builder, value);
                        if src_alias != 0 && method.is_none_or(|m| !m.has_elided()) {
                            let (cached_value, kind) = if is_unboxed_primitive {
                                (
                                    Pair {
                                        bits: value.bits,
                                        owner: self.word(0),
                                    },
                                    SlotCacheKind::Rooted,
                                )
                            } else if !transient && !transient_shared {
                                (value, SlotCacheKind::Rooted)
                            } else if !transient && transient_shared {
                                (value, SlotCacheKind::TransientShared)
                            } else {
                                let ic = &frame.function.code().ic[index];
                                let own_only_shared = method.is_none()
                                    && frame.function.string_prototype_slot(index).is_none()
                                    && !ic.has_observed_inherited()
                                    && ic.native_inherited_slots().is_empty()
                                    && !ic.native_own_snapshots().is_empty();
                                (
                                    value,
                                    if own_only_shared {
                                        SlotCacheKind::TransientShared
                                    } else {
                                        SlotCacheKind::Transient
                                    },
                                )
                            };
                            let is_index_or_length = *name == StaticJsStrings::LENGTH
                                || matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_));
                            let dst_alias = self.alias_for_class(frame, dst_class);
                            self.slot_cache.insert(
                                (src_alias, name.clone()),
                                CachedSlot {
                                    value: cached_value,
                                    kind,
                                    is_index_or_length,
                                    source_facts: dst_facts,
                                    non_owning: is_unboxed_primitive,
                                    dst_alias,
                                },
                            );
                        }
                    }
                }
            }
            S::Length(dst, src, index) => {
                let src_class = frame.classes.register(op_index, src);
                if frame.virtual_args_of(src_class).is_some() {
                    let argc = frame.inputs.len().saturating_sub(2) as i32;
                    reg(dst).set_const(self.builder, JsValue::new(argc).jit_bits());
                } else {
                    let src_alias = self.alias_for_class(frame, src_class);
                    let cached_len = if src_alias != 0 && !self.slot_cache.is_empty() {
                        self.slot_cache
                            .get(&(src_alias, StaticJsStrings::LENGTH))
                            .copied()
                            .filter(|entry| entry.kind == SlotCacheKind::Rooted || entry.non_owning)
                    } else {
                        None
                    };
                    if let Some(cached) = cached_len {
                        let cached_pair = if cached.non_owning {
                            Pair {
                                bits: cached.value.bits,
                                owner: self.word(0),
                            }
                        } else {
                            cached.value
                        };
                        reg(dst).set_pair(self.builder, cached_pair);
                    } else {
                        let receiver = reg(src).get_pair(self.builder);
                        let value = self.load_length(
                            frame.function,
                            index,
                            receiver,
                            reg_ty(src).is_object(),
                            miss,
                        );
                        reg(dst).set_pair(self.builder, value);
                        if src_alias != 0 {
                            let dst_class = frame.classes.result(op_index, 0);
                            let dst_alias = self.alias_for_class(frame, dst_class);
                            self.slot_cache.insert(
                                (src_alias, StaticJsStrings::LENGTH),
                                CachedSlot {
                                    value,
                                    kind: SlotCacheKind::Rooted,
                                    is_index_or_length: true,
                                    source_facts: None,
                                    non_owning: true,
                                    dst_alias,
                                },
                            );
                        }
                    }
                }
            }
            S::Store(target, src, index) => {
                if let Some((pc_to_slot, slots)) = frame.staged_init {
                    let ctor_slot = pc_to_slot[&op.pc];
                    if frame
                        .staged_deferred
                        .is_some_and(|(_, _, def_ctor_slot, _)| def_ctor_slot == ctor_slot)
                    {
                        // Deferred child was staged directly into `def.fields` with `active = 1`.
                    } else {
                        let src = reg(src).get_pair(self.builder);
                        slots[ctor_slot].set(self.builder, src);
                    }
                } else if let Some(vobj) = {
                    let target_class = frame.classes.register(op_index, target);
                    frame.virtual_of(target_class).map(|v| (target_class, v))
                } {
                    let (target_class, vobj) = vobj;
                    let key: PropertyKey = frame.function.code().ic[index].name.clone().into();
                    let slot_idx = vobj
                        .slot_of(&key)
                        .expect("escape analysis verified virtual own-property store");
                    let src = reg(src).get_pair(self.builder);
                    if let Some(ref def) = vobj.deferred
                        && def.field_idx == slot_idx
                    {
                        let zero = self.builder.ins().iconst(types::I8, 0);
                        self.builder.def_var(def.active, zero);
                        let undef = self.immediate(JsValue::undefined().jit_bits());
                        for slot in def.fields.iter() {
                            slot.set(self.builder, undef);
                        }
                    }
                    vobj.fields[slot_idx].set(self.builder, src);
                    if let Some(layout) = &vobj.states {
                        let mask = frame
                            .virtual_op_states
                            .get(&(op_index, target_class))
                            .copied()
                            .expect("growing virtual store must have state mask");
                        let mut transitions: Vec<(usize, usize)> = Vec::new();
                        let mut bits = mask;
                        while bits != 0 {
                            let old_s = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let new_s = if layout.state_keys[old_s].contains(&key) {
                                old_s
                            } else {
                                let mut next_keys = layout.state_keys[old_s].to_vec();
                                next_keys.push(key.clone());
                                layout
                                    .state_keys
                                    .iter()
                                    .position(|ks| ks.as_ref() == next_keys.as_slice())
                                    .expect("growing virtual transition state must exist")
                            };
                            transitions.push((old_s, new_s));
                        }
                        if transitions.iter().any(|&(old_s, new_s)| old_s != new_s) {
                            let first_new = transitions[0].1;
                            if transitions.iter().all(|&(_, new_s)| new_s == first_new) {
                                let c = self.builder.ins().iconst(types::I32, first_new as i64);
                                self.builder.def_var(layout.state_var, c);
                            } else {
                                let cur = self.builder.use_var(layout.state_var);
                                let mut next_state = cur;
                                for (old_s, new_s) in transitions {
                                    if old_s != new_s {
                                        let is_old = self.builder.ins().icmp_imm(
                                            IntCC::Equal,
                                            cur,
                                            old_s as i64,
                                        );
                                        let new_val =
                                            self.builder.ins().iconst(types::I32, new_s as i64);
                                        next_state =
                                            self.builder.ins().select(is_old, new_val, next_state);
                                    }
                                }
                                self.builder.def_var(layout.state_var, next_state);
                            }
                        }
                    }
                } else {
                    let target_class = frame.classes.register(op_index, target);
                    let target_alias = self.alias_for_class(frame, target_class);
                    let target_known_object = reg_ty(target).is_object();
                    let target = reg(target).get_pair(self.builder);
                    let src_ty = reg_ty(src);
                    let src_non_owning = src_ty.is_non_owning();
                    let src_kind = WriteSrcKind::from_reg_type(src_ty);
                    let src_rooted = src_non_owning
                        || Self::is_statically_rooted(frame, op_index, src, callers.is_empty());
                    let src_pair = reg(src).get_pair(self.builder);
                    let facts = frame.receivers.get(&op.pc).copied();
                    let speculate_ic = self.allow_speculate_ic
                        && is_speculative_store_ic(
                            &self.ic_fallback_sites,
                            frame.function,
                            op.pc,
                            index,
                        );
                    let name = &frame.function.code().ic[index].name;
                    let prev_non_owning = target_alias != 0
                        && self
                            .slot_cache
                            .get(&(target_alias, name.clone()))
                            .is_some_and(|entry| entry.non_owning);
                    self.store(
                        frame.function,
                        op.pc,
                        index,
                        target,
                        target_known_object,
                        src_pair,
                        src_kind,
                        prev_non_owning,
                        facts,
                        miss,
                    );
                    self.slot_cache_mutated.record_key(name);
                    if !speculate_ic {
                        self.slot_cache_allocated = true;
                    }
                    if *name == PROTOTYPE {
                        self.clobber_local_instanceof_valid();
                    }
                    let is_len = *name == StaticJsStrings::LENGTH;
                    self.slot_cache.retain(|(_, entry_name), entry| {
                        entry_name != name
                            && (entry.kind == SlotCacheKind::Rooted
                                || (speculate_ic && entry.kind == SlotCacheKind::TransientShared))
                            && (!is_len || !entry.is_index_or_length)
                    });
                    if src_rooted && target_alias != 0 {
                        let forwarded = if src_non_owning {
                            Pair {
                                bits: src_pair.bits,
                                owner: self.word(0),
                            }
                        } else {
                            src_pair
                        };
                        let is_index_or_length = is_len
                            || matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_));
                        let src_class = frame.classes.register(op_index, src);
                        let source_facts = frame.class_facts.get(&src_class).copied();
                        let dst_alias = self.alias_for_class(frame, src_class);
                        self.slot_cache.insert(
                            (target_alias, name.clone()),
                            CachedSlot {
                                value: forwarded,
                                kind: SlotCacheKind::Rooted,
                                is_index_or_length,
                                source_facts,
                                non_owning: src_non_owning,
                                dst_alias,
                            },
                        );
                    }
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
                self.invalidate_slot_cache_gc();
                let value = self.root_value(owner);
                reg(dst).set_pair(self.builder, value);
            }
            S::DefineOwnProperty(target, src, index) => {
                let target = reg(target).get_pair(self.builder);
                let src_ty = reg_ty(src);
                let src_non_owning = src_ty.is_non_owning();
                let src_kind = WriteSrcKind::from_reg_type(src_ty);
                let src = reg(src).get_pair(self.builder);
                if let Some(&slot) = frame.function.plan.literal_slots.get(&op.pc) {
                    // The literal's object has its final shape and no other
                    // code has seen it, so the slot exists and holds
                    // `undefined`.
                    let data = verified_storage_data(self.builder, target.bits);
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
                        self.emit_write_slot(slot, src, src_kind, true, done);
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
                    self.clobber_global_values();
                    self.invalidate_slot_cache_all();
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
                self.invalidate_slot_cache_gc();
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
                self.invalidate_slot_cache_gc();
                let value = self.root_value(owner);
                reg(dst).set_pair(self.builder, value);
                let last_bits = JsValue::new(last_val).jit_bits();
                reg(tmp).set_const(self.builder, last_bits);
            }
            S::Concat3(dst, a, b, third) => {
                let first = reg(a).get_pair(self.builder);
                let second = reg(b).get_pair(self.builder);
                let (third_pair, lit_dst) = match third {
                    ConcatThird::Register(c) => (reg(c).get_pair(self.builder), None),
                    ConcatThird::Literal(c, lit_idx) => {
                        let literal = &frame.function.literals[&lit_idx];
                        let (bits, owner) = if let Some(name_idx) = type_name_index(literal) {
                            let owner_ptr = self.type_names + name_idx * size_of::<JsValue>();
                            // SAFETY: `self.type_names` points into `Tier::type_names: Box<[JsValue; 8]>`,
                            // which remains pinned and GC-traced for the tier's lifetime.
                            let bits =
                                unsafe { (*(owner_ptr as *const JsValue)).jit_bits() } as usize;
                            (self.word(bits), self.word(owner_ptr))
                        } else {
                            (
                                self.word(literal.jit_bits() as usize),
                                self.word(std::ptr::from_ref(&**literal) as usize),
                            )
                        };
                        (Pair { bits, owner }, Some(c))
                    }
                };
                let owner = self.helper(
                    self.signatures.construct_init_2,
                    concat_strings_3 as *const () as usize,
                    &[
                        self.activation,
                        first.bits,
                        first.owner,
                        second.bits,
                        second.owner,
                        third_pair.bits,
                        third_pair.owner,
                    ],
                );
                self.require_nonzero(owner, miss);
                self.invalidate_slot_cache_gc();
                let value = self.root_value(owner);
                reg(dst).set_pair(self.builder, value);
                if let Some(c) = lit_dst
                    && u32::from(c) != u32::from(dst)
                {
                    reg(c).set_pair(self.builder, third_pair);
                }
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
                self.slot_cache_mutated.record_index_or_length();
                self.slot_cache_allocated = true;
                self.slot_cache.retain(|_, entry| {
                    entry.kind == SlotCacheKind::Rooted && !entry.is_index_or_length
                });
            }
            S::LoadIndexed(dst, object, index) => {
                if frame
                    .virtual_args_of(frame.classes.register(op_index, object))
                    .is_some()
                {
                    let idx_ty = reg_ty(index);
                    let index = self.read_exact_index(reg(index), idx_ty, miss);
                    let value = self.load_virtual_argument(frame, index, miss);
                    reg(dst).set_pair(self.builder, value);
                } else {
                    let obj_ty = reg_ty(object);
                    let idx_ty = reg_ty(index);
                    let object = reg(object).get_pair(self.builder);
                    let index = self.read_exact_index(reg(index), idx_ty, miss);
                    let transient = frame.function.plan.transient_loads.contains(&op.pc)
                        || frame.transient_shared_loads.contains(&op.pc)
                        || (frame.staged_init.is_none()
                            && frame.virtuals.is_empty()
                            && frame.function.plan.store_transient_loads.contains(&op.pc));
                    let value =
                        self.load_indexed(object, obj_ty.is_object(), index, transient, miss);
                    reg(dst).set_pair(self.builder, value);
                }
            }
            S::StoreIndexed(object, index, src) => {
                let obj_ty = reg_ty(object);
                let idx_ty = reg_ty(index);
                let src_ty = reg_ty(src);
                let object = reg(object).get_pair(self.builder);
                let index = self.read_exact_index(reg(index), idx_ty, miss);
                self.store_indexed(
                    &frame.function.realm,
                    object,
                    obj_ty.is_object(),
                    index,
                    reg(src),
                    src_ty,
                    miss,
                );
                self.slot_cache_mutated.record_index_or_length();
                self.slot_cache_allocated = true;
                self.slot_cache.retain(|_, entry| {
                    entry.kind == SlotCacheKind::Rooted && !entry.is_index_or_length
                });
            }
            S::Global(dst, binding, cache) => {
                let transient = frame.function.plan.transient_loads.contains(&op.pc)
                    || frame.transient_shared_loads.contains(&op.pc);
                let (value, const_obj) = self.load_global(
                    frame.function,
                    op.pc,
                    frame.inputs[1],
                    frame.poison_flag,
                    binding,
                    cache,
                    transient,
                    miss,
                );
                reg(dst).set_pair(self.builder, value);
                if let Some(obj) = const_obj {
                    let dst_class = frame.classes.result(op_index, 0);
                    if dst_class != 0 {
                        frame.const_objects.borrow_mut().insert(dst_class, obj);
                    }
                }
            }
            S::StoreGlobal(src, binding, cache) => {
                let src_kind = WriteSrcKind::from_reg_type(reg_ty(src));
                let prev_non_owning =
                    cache.is_some_and(|c| self.global_slot_prev_non_owning(frame, op_index, c));
                let value = reg(src).get_pair(self.builder);
                self.store_global(
                    frame.function,
                    op.pc,
                    frame.poison_flag,
                    binding,
                    cache,
                    value,
                    src_kind,
                    prev_non_owning,
                    miss,
                );
                let spec_global_name = cache.and_then(|c| {
                    (self.allow_speculate_ic
                        && !self
                            .ic_fallback_sites
                            .contains(&(frame.function.code().debug_id, op.pc))
                        && frame.function.global_writable_slot(c).is_some())
                    .then(|| &frame.function.code().ic[c].name)
                });
                if let Some(name) = spec_global_name {
                    self.slot_cache_mutated.record_key(name);
                    if *name == PROTOTYPE {
                        self.clobber_local_instanceof_valid();
                    }
                    let is_len = *name == StaticJsStrings::LENGTH;
                    self.slot_cache.retain(|(_, entry_name), entry| {
                        entry_name != name
                            && (entry.kind == SlotCacheKind::Rooted
                                || entry.kind == SlotCacheKind::TransientShared)
                            && (!is_len || !entry.is_index_or_length)
                    });
                } else {
                    self.invalidate_slot_cache_all();
                }
            }
            S::CaptureGlobalLocator(dst, binding, cache) => {
                if let Some(dst) = dst {
                    let transient = frame.function.plan.transient_loads.contains(&op.pc)
                        || frame.transient_shared_loads.contains(&op.pc);
                    let (value, const_obj) = self.load_global(
                        frame.function,
                        op.pc,
                        frame.inputs[1],
                        frame.poison_flag,
                        binding,
                        cache,
                        transient,
                        miss,
                    );
                    reg(dst).set_pair(self.builder, value);
                    if let Some(obj) = const_obj {
                        let dst_class = frame.classes.result(op_index, 0);
                        if dst_class != 0 {
                            frame.const_objects.borrow_mut().insert(dst_class, obj);
                        }
                    }
                } else if let Some(poison_flag) = frame.poison_flag {
                    self.guard_binding_env(poison_flag, miss);
                }
            }
            S::StoreCapturedGlobal(src, binding) => {
                let src_kind = WriteSrcKind::from_reg_type(reg_ty(src));
                let value = reg(src).get_pair(self.builder);
                match binding {
                    BindingRef::Global { ic_index } => {
                        let ic_index = ic_index as usize;
                        let prev_non_owning =
                            self.global_slot_prev_non_owning(frame, op_index, ic_index);
                        self.store_global(
                            frame.function,
                            op.pc,
                            None,
                            0,
                            Some(ic_index),
                            value,
                            src_kind,
                            prev_non_owning,
                            miss,
                        );
                        if self.allow_speculate_ic
                            && !self
                                .ic_fallback_sites
                                .contains(&(frame.function.code().debug_id, op.pc))
                            && frame.function.global_writable_slot(ic_index).is_some()
                        {
                            let name = &frame.function.code().ic[ic_index].name;
                            self.slot_cache_mutated.record_key(name);
                            if *name == PROTOTYPE {
                                self.clobber_local_instanceof_valid();
                            }
                            let is_len = *name == StaticJsStrings::LENGTH;
                            self.slot_cache.retain(|(_, entry_name), entry| {
                                entry_name != name
                                    && (entry.kind == SlotCacheKind::Rooted
                                        || entry.kind == SlotCacheKind::TransientShared)
                                    && (!is_len || !entry.is_index_or_length)
                            });
                        } else {
                            self.invalidate_slot_cache_all();
                        }
                    }
                    BindingRef::Declarative { binding_index } => {
                        self.store_global(
                            frame.function,
                            op.pc,
                            None,
                            binding_index as usize,
                            None,
                            value,
                            src_kind,
                            false,
                            miss,
                        );
                        self.invalidate_slot_cache_all();
                    }
                    BindingRef::Captured { binding_index } => {
                        self.store_captured_at(
                            frame,
                            op_index,
                            binding_index as usize,
                            value,
                            src_kind,
                            miss,
                        );
                    }
                }
            }
            S::Captured(dst, binding) => {
                let transient = frame.function.plan.transient_loads.contains(&op.pc)
                    || frame.transient_shared_loads.contains(&op.pc)
                    || (frame.staged_init.is_none()
                        && frame.virtuals.is_empty()
                        && frame.function.plan.store_transient_loads.contains(&op.pc));
                let value = self.load_captured_at(frame, op_index, binding, transient, miss);
                reg(dst).set_pair(self.builder, value);
            }
            S::StoreCaptured(src, binding) => {
                let src_kind = WriteSrcKind::from_reg_type(reg_ty(src));
                let value = reg(src).get_pair(self.builder);
                self.store_captured_at(frame, op_index, binding, value, src_kind, miss);
            }
            S::CaptureCapturedLocator(dst, binding) => {
                if let Some(dst) = dst {
                    let value = self.load_captured_at(frame, op_index, binding, false, miss);
                    reg(dst).set_pair(self.builder, value);
                } else if let Some(poison_flag) = frame.poison_flag {
                    self.guard_binding_env(poison_flag, miss);
                }
            }
            S::PutLexical(src, binding) | S::DefInitVar(src, binding) => {
                let value = reg(src).get_pair(self.builder);
                self.init_own_binding_at(frame, op_index, binding, value, miss);
            }
            S::DefVar(binding) => {
                self.def_var_own_binding_at(frame, op_index, binding, miss);
            }
            S::GetFunction(dst, index) => {
                if let Some(ref lazy) = frame.lazy_vm_env {
                    self.emit_ensure_lazy_vm_env_materialized(
                        frame,
                        lazy.may_be_materialized[op_index],
                        true,
                    );
                }
                let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                let index = self.word(index);
                let owner = self.helper(
                    self.signatures.captured,
                    get_function as *const () as usize,
                    &[self.activation, function, index],
                );
                self.require_nonzero(owner, miss);
                self.invalidate_slot_cache_gc();
                let value = self.root_value(owner);
                reg(dst).set_pair(self.builder, value);
            }
            S::VirtualArguments(dst, _) => {
                let placeholder = self.immediate(JsValue::undefined().jit_bits());
                reg(dst).set_pair(self.builder, placeholder);
            }
            S::Literal(dst, index) => {
                let literal = &frame.function.literals[&index];
                let (bits, owner) = if let Some(name_idx) = type_name_index(literal) {
                    let owner_ptr = self.type_names + name_idx * size_of::<JsValue>();
                    // SAFETY: `self.type_names` points into `Tier::type_names: Box<[JsValue; 8]>`,
                    // which remains pinned and GC-traced for the tier's lifetime.
                    let bits = unsafe { (*(owner_ptr as *const JsValue)).jit_bits() } as usize;
                    (self.word(bits), self.word(owner_ptr))
                } else {
                    (
                        self.word(literal.jit_bits() as usize),
                        self.word(std::ptr::from_ref(&**literal) as usize),
                    )
                };
                reg(dst).set_pair(self.builder, Pair { bits, owner });
            }
            S::TypeOf(dst) => {
                const _: () = assert!(size_of::<JsValue>() == 8);
                let src_ty = reg_ty(dst);
                let fixed_idx = match src_ty.kind() {
                    KnownType::Int32 | KnownType::Float | KnownType::Number => Some(3),
                    KnownType::Bool => Some(2),
                    KnownType::String | KnownType::TypeName => Some(4),
                    _ => match src_ty.as_const_bits() {
                        Some(b) if b == JsValue::undefined().jit_bits() => Some(0),
                        Some(b) if b == JsValue::null().jit_bits() => Some(1),
                        _ => None,
                    },
                };
                if let Some(name_idx) = fixed_idx {
                    let owner_ptr = self.type_names + name_idx * size_of::<JsValue>();
                    let bits = unsafe { (*(owner_ptr as *const JsValue)).jit_bits() } as usize;
                    let bits = self.word(bits);
                    let owner = self.word(owner_ptr);
                    reg(dst).set_pair(self.builder, Pair { bits, owner });
                } else if src_ty.is_object() {
                    let value = reg(dst).get_pair(self.builder);
                    let names = self.word(self.type_names);
                    let owner = self.helper(
                        self.signatures.type_of,
                        type_of as *const () as usize,
                        &[value.bits, value.owner, names],
                    );
                    let value = self.root_value(owner);
                    reg(dst).set_pair(self.builder, value);
                } else {
                    let value = reg(dst).get_pair(self.builder);
                    let kind = self.kind(value.bits);
                    let is_object = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        kind,
                        JsValue::JIT_FIRST_POINTER_TAG as i64,
                    );
                    let obj_block = self.builder.create_block();
                    let non_obj_block = self.builder.create_block();
                    let done = self.builder.create_block();
                    self.builder.append_block_param(done, WORD);
                    self.builder
                        .ins()
                        .brif(is_object, obj_block, &[], non_obj_block, &[]);

                    self.builder.switch_to_block(non_obj_block);
                    let tag_step = JsValue::JIT_STRING_TAG - JsValue::JIT_FIRST_POINTER_TAG;
                    let symbol_tag = JsValue::JIT_STRING_TAG + tag_step;
                    let bigint_tag = JsValue::JIT_STRING_TAG + tag_step * 2;
                    let is_str = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        kind,
                        JsValue::JIT_STRING_TAG as i64,
                    );
                    let is_bool = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        kind,
                        JsValue::from(false).jit_bits() as i64,
                    );
                    let is_nullish = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        kind,
                        JsValue::null().jit_bits() as i64,
                    );
                    let is_undef = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        value.bits,
                        JsValue::undefined().jit_bits() as i64,
                    );
                    let is_sym = self
                        .builder
                        .ins()
                        .icmp_imm(IntCC::Equal, kind, symbol_tag as i64);
                    let is_bigint =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::Equal, kind, bigint_tag as i64);
                    let idx_undef = self.word(0);
                    let idx_null = self.word(1);
                    let idx_bool = self.word(2);
                    let idx_num = self.word(3);
                    let idx_str = self.word(4);
                    let idx_sym = self.word(5);
                    let idx_bigint = self.word(7);
                    let nullish_idx = self.builder.ins().select(is_undef, idx_undef, idx_null);
                    let idx = self.builder.ins().select(is_bigint, idx_bigint, idx_num);
                    let idx = self.builder.ins().select(is_sym, idx_sym, idx);
                    let idx = self.builder.ins().select(is_nullish, nullish_idx, idx);
                    let idx = self.builder.ins().select(is_bool, idx_bool, idx);
                    let idx = self.builder.ins().select(is_str, idx_str, idx);
                    let byte_off = self.builder.ins().ishl_imm(idx, 3);
                    let names = self.word(self.type_names);
                    let fast_owner = self.builder.ins().iadd(names, byte_off);
                    self.builder.ins().jump(done, &[fast_owner.into()]);

                    self.builder.switch_to_block(obj_block);
                    let names = self.word(self.type_names);
                    let slow_owner = self.helper(
                        self.signatures.type_of,
                        type_of as *const () as usize,
                        &[value.bits, value.owner, names],
                    );
                    self.builder.ins().jump(done, &[slow_owner.into()]);

                    self.builder.switch_to_block(done);
                    let owner = self.builder.block_params(done)[0];
                    let value = self.root_value(owner);
                    reg(dst).set_pair(self.builder, value);
                }
            }
            S::InstanceOf(dst, left, right) => {
                let lhs_facts = frame.receivers.get(&op.pc).copied();
                let lhs_known_object = reg_ty(left).is_object();
                let rhs_class = frame.classes.register(op_index, right);
                let rhs_const_bits = (rhs_class != 0)
                    .then(|| {
                        frame
                            .const_objects
                            .borrow()
                            .get(&rhs_class)
                            .map(|obj| JsValue::from(obj.clone()).jit_bits())
                    })
                    .flatten();
                let left = reg(left).get_pair(self.builder);
                let right = reg(right).get_pair(self.builder);
                let result = self.emit_instance_of_bool(
                    left,
                    lhs_known_object,
                    right,
                    rhs_const_bits,
                    lhs_facts,
                    miss,
                );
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
            S::CaseBranch(value, condition) => {
                let matched = self.equality_typed(
                    reg(value),
                    reg_ty(value),
                    reg(condition),
                    reg_ty(condition),
                    Equality::Strict,
                    miss,
                );
                self.emit_branch_with_edges(
                    frame,
                    op_index,
                    matched,
                    op.target.expect("case target"),
                    op.next,
                    miss,
                );
                next = None;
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
                if let Some((condition, jump_if_true)) =
                    self.primitive(frame, op_index, primitive, miss)
                {
                    let target_pc = op.target.expect("branch target");
                    let (then_pc, else_pc) = if jump_if_true {
                        (target_pc, op.next)
                    } else {
                        (op.next, target_pc)
                    };
                    self.emit_branch_with_edges(frame, op_index, condition, then_pc, else_pc, miss);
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
                self.emit_edge_actions(frame, op_index, target, miss);
                if target < op.pc
                    && let Some((objects, owned)) = frame.root_bases_values(self.builder)
                {
                    self.release_loop_roots(frame, target, op.depth, objects, owned);
                }
                self.builder.ins().jump(frame.blocks[&target], &[]);
                next = None;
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
                } else if let Some(vobj) = frame.virtual_of(frame.classes.accumulator(op_index)) {
                    self.emit_materialize_live_virtual(vobj, miss)
                } else {
                    frame.accumulator.get(self.builder)
                };
                if frame
                    .lazy_vm_env
                    .as_ref()
                    .is_some_and(|lazy| lazy.may_be_materialized[op_index])
                {
                    self.emit_drop_lazy_vm_env_if_active(frame, false);
                }
                self.record_return_slot_cache();
                self.record_return_known_masks();
                self.builder
                    .ins()
                    .jump(frame.returns, &[value.bits.into(), value.owner.into()]);
                next = None;
            }
            S::Interpret => next = Some(miss),
        }
        if let Some(next) = next {
            self.forget(frame.result_resets.get(&op.pc));
            if next != miss {
                self.emit_edge_actions(frame, op_index, op.next, miss);
            }
            self.builder.ins().jump(next, &[]);
            return (false, next != miss);
        }
        match op.step {
            S::CaseBranch(..) | S::Primitive(_) if op.target.is_some() => (true, true),
            S::Jump => (true, false),
            _ => (false, false),
        }
    }

    fn ensure_deferred_materialized(&mut self, vobj: &VirtualObject, miss: Block) {
        let Some(ref def) = vobj.deferred else {
            return;
        };
        let active = self.builder.use_var(def.active);
        let mat_block = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.set_cold_block(mat_block);
        self.builder.ins().brif(active, mat_block, &[], done, &[]);
        self.builder.switch_to_block(mat_block);
        let count = def.fields.len();
        let values_ptr = self.values(count);
        for (index, slot) in def.fields.iter().enumerate() {
            let field_val = slot.get(self.builder);
            field_val.store(self.builder, values_ptr, index);
        }
        let template_word = self.word(def.template_ptr);
        let count_word = self.word(count);
        let owner = self.helper(
            self.signatures.read,
            materialize_live_virtual_object as *const () as usize,
            &[self.activation, template_word, values_ptr, count_word],
        );
        self.require_nonzero(owner, miss);
        let child_pair = self.root_value(owner);
        vobj.fields[def.field_idx].set(self.builder, child_pair);
        let zero = self.builder.ins().iconst(types::I8, 0);
        self.builder.def_var(def.active, zero);
        let undef = self.immediate(JsValue::undefined().jit_bits());
        for slot in def.fields.iter() {
            slot.set(self.builder, undef);
        }
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
    }

    #[allow(clippy::too_many_arguments)]
    fn load_growing_virtual(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        pc: u32,
        index: usize,
        src_class: u32,
        vobj: &VirtualObject,
        layout: &VirtualStateLayout,
        key: &PropertyKey,
        miss: Block,
    ) -> Pair {
        let mask = frame
            .virtual_op_states
            .get(&(op_index, src_class))
            .copied()
            .expect("growing virtual load must have state mask");
        let own_slot = vobj.slot_of(key);
        let mut own_states: Vec<usize> = Vec::new();
        let mut missing_states: Vec<usize> = Vec::new();
        let mut bits = mask;
        while bits != 0 {
            let s = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if own_slot.is_some() && layout.state_keys[s].contains(key) {
                own_states.push(s);
            } else {
                missing_states.push(s);
            }
        }
        let method = frame.methods.get(&pc);
        if missing_states.is_empty() {
            let slot_idx = own_slot.expect("own states require union slot");
            if let Some(method) = method {
                let no_target = self.word(0);
                self.builder.def_var(method.selector, no_target);
            }
            if vobj
                .deferred
                .as_ref()
                .is_some_and(|d| d.field_idx == slot_idx)
            {
                self.ensure_deferred_materialized(vobj, miss);
            }
            return vobj.fields[slot_idx].get(self.builder);
        }

        let ic = &frame.function.code().ic[index];
        let inherited_slots = ic.native_inherited_slots();
        let mut cached_missing: Vec<usize> = Vec::new();
        let mut has_uncached_missing = false;
        for &s in &missing_states {
            let shape_addr = layout.state_shape_addrs[s];
            if inherited_slots
                .iter()
                .any(|entry| entry.receiver_shape() == shape_addr)
            {
                cached_missing.push(s);
            } else {
                has_uncached_missing = true;
            }
        }

        if own_states.is_empty() {
            if cached_missing.len() == 1 && !has_uncached_missing {
                return self.load_virtual_inherited_for_shape(
                    frame.function,
                    index,
                    layout.state_shape_addrs[cached_missing[0]],
                    method,
                    miss,
                );
            }
            let cur_state = self.builder.use_var(layout.state_var);
            let done = self.builder.create_block();
            self.builder.append_block_param(done, WORD);
            self.builder.append_block_param(done, WORD);
            for &s in &cached_missing {
                let hit = self.builder.create_block();
                let next = self.builder.create_block();
                let matches = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::Equal, cur_state, s as i64);
                self.builder.ins().brif(matches, hit, &[], next, &[]);
                self.builder.switch_to_block(hit);
                let val = self.load_virtual_inherited_for_shape(
                    frame.function,
                    index,
                    layout.state_shape_addrs[s],
                    method,
                    miss,
                );
                self.builder
                    .ins()
                    .jump(done, &[val.bits.into(), val.owner.into()]);
                self.builder.switch_to_block(next);
            }
            self.builder.ins().jump(miss, &[]);
            self.builder.switch_to_block(done);
            return Pair::block_params(self.builder, done);
        }

        // Mixed own and missing states.
        if let Some(method) = method {
            let no_target = self.word(0);
            self.builder.def_var(method.selector, no_target);
        }
        let slot_idx = own_slot.expect("own states require union slot");
        let cur_state = self.builder.use_var(layout.state_var);
        let own_block = self.builder.create_block();
        let missing_block = self.builder.create_block();
        if cached_missing.is_empty() {
            self.builder.set_cold_block(missing_block);
        }
        let done = self.builder.create_block();
        self.builder.append_block_param(done, WORD);
        self.builder.append_block_param(done, WORD);

        if missing_states.len() == 1 {
            let is_missing =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, cur_state, missing_states[0] as i64);
            self.builder
                .ins()
                .brif(is_missing, missing_block, &[], own_block, &[]);
        } else if own_states.len() == 1 {
            let is_own = self
                .builder
                .ins()
                .icmp_imm(IntCC::Equal, cur_state, own_states[0] as i64);
            self.builder
                .ins()
                .brif(is_own, own_block, &[], missing_block, &[]);
        } else {
            let own_mask = own_states.iter().fold(0u32, |m, &s| m | (1u32 << s));
            let one = self.builder.ins().iconst(types::I32, 1);
            let bit = self.builder.ins().ishl(one, cur_state);
            let is_own = self.builder.ins().band_imm(bit, i64::from(own_mask));
            self.builder
                .ins()
                .brif(is_own, own_block, &[], missing_block, &[]);
        }

        self.builder.switch_to_block(own_block);
        if vobj
            .deferred
            .as_ref()
            .is_some_and(|d| d.field_idx == slot_idx)
        {
            self.ensure_deferred_materialized(vobj, miss);
        }
        let own_val = vobj.fields[slot_idx].get(self.builder);
        self.builder
            .ins()
            .jump(done, &[own_val.bits.into(), own_val.owner.into()]);

        self.builder.switch_to_block(missing_block);
        if cached_missing.len() == 1 && !has_uncached_missing {
            let val = self.load_virtual_inherited_for_shape(
                frame.function,
                index,
                layout.state_shape_addrs[cached_missing[0]],
                method,
                miss,
            );
            self.builder
                .ins()
                .jump(done, &[val.bits.into(), val.owner.into()]);
        } else {
            for &s in &cached_missing {
                let hit = self.builder.create_block();
                let next = self.builder.create_block();
                let matches = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::Equal, cur_state, s as i64);
                self.builder.ins().brif(matches, hit, &[], next, &[]);
                self.builder.switch_to_block(hit);
                let val = self.load_virtual_inherited_for_shape(
                    frame.function,
                    index,
                    layout.state_shape_addrs[s],
                    method,
                    miss,
                );
                self.builder
                    .ins()
                    .jump(done, &[val.bits.into(), val.owner.into()]);
                self.builder.switch_to_block(next);
            }
            self.builder.ins().jump(miss, &[]);
        }

        self.builder.switch_to_block(done);
        Pair::block_params(self.builder, done)
    }

    fn emit_materialize_live_virtual(&mut self, vobj: &VirtualObject, miss: Block) -> Pair {
        self.ensure_deferred_materialized(vobj, miss);
        let count = vobj.fields.len();
        let owner = if let Some(ref layout) = vobj.states {
            let values_ptr = self.values(count);
            for (index, slot) in vobj.fields.iter().enumerate() {
                let field_val = slot.get(self.builder);
                field_val.store(self.builder, values_ptr, index);
            }
            let table_word = self.word(layout.table_ptr);
            let state_val = self.builder.use_var(layout.state_var);
            let state_word = self.builder.ins().uextend(WORD, state_val);
            self.helper(
                self.signatures.read,
                materialize_live_virtual_object_state as *const () as usize,
                &[self.activation, table_word, state_word, values_ptr],
            )
        } else if count == 2 {
            let template_word = self.word(vobj.template_ptr);
            let v0 = vobj.fields[0].get(self.builder);
            let v1 = vobj.fields[1].get(self.builder);
            self.helper(
                self.signatures.materialize_live_2,
                materialize_live_virtual_object_2 as *const () as usize,
                &[
                    self.activation,
                    template_word,
                    v0.bits,
                    v0.owner,
                    v1.bits,
                    v1.owner,
                ],
            )
        } else if count == 3 {
            let template_word = self.word(vobj.template_ptr);
            let v0 = vobj.fields[0].get(self.builder);
            let v1 = vobj.fields[1].get(self.builder);
            let v2 = vobj.fields[2].get(self.builder);
            self.helper(
                self.signatures.materialize_live_3,
                materialize_live_virtual_object_3 as *const () as usize,
                &[
                    self.activation,
                    template_word,
                    v0.bits,
                    v0.owner,
                    v1.bits,
                    v1.owner,
                    v2.bits,
                    v2.owner,
                ],
            )
        } else {
            let values_ptr = self.values(count);
            for (index, slot) in vobj.fields.iter().enumerate() {
                let field_val = slot.get(self.builder);
                field_val.store(self.builder, values_ptr, index);
            }
            let template_word = self.word(vobj.template_ptr);
            let count_word = self.word(count);
            self.helper(
                self.signatures.read,
                materialize_live_virtual_object as *const () as usize,
                &[self.activation, template_word, values_ptr, count_word],
            )
        };
        self.require_nonzero(owner, miss);
        self.event(12);
        self.root_value(owner)
    }

    fn emit_edge_actions(&mut self, frame: &Frame<'_>, op_index: usize, succ_pc: u32, miss: Block) {
        let Some(actions) = frame.virtual_edges.get(&(op_index, succ_pc)) else {
            return;
        };
        // 1. Materialize all merge-loss virtuals before mutating any slots or
        //    virtual fields, deduplicating by `vobj.id` to preserve `===`.
        let mut materialized_ids: FxHashMap<u32, Pair> = FxHashMap::default();
        let mut mat_writes: Vec<(usize, Pair)> = Vec::new();
        for action in actions {
            if let &VirtualEdgeAction::Materialize { src, loc } = action {
                let vobj = frame
                    .virtual_of(src)
                    .expect("materialized edge source must be virtual");
                let pair = if let Some(&existing) = materialized_ids.get(&vobj.id) {
                    existing
                } else {
                    let pair = self.emit_materialize_live_virtual(vobj, miss);
                    materialized_ids.insert(vobj.id, pair);
                    pair
                };
                mat_writes.push((loc, pair));
            }
        }
        // 2. Read all `Copy` source fields, deferred children, and state vars
        //    before writing destinations (parallel-copy semantics).
        let mut copy_reads = Vec::new();
        for action in actions {
            if let &VirtualEdgeAction::Copy { src, dst } = action {
                let src_vobj = frame
                    .virtual_of(src)
                    .expect("copy edge source must be virtual");
                let dst_vobj = frame
                    .virtual_of(dst)
                    .expect("copy edge destination must be virtual");
                debug_assert_eq!(src_vobj.fields.len(), dst_vobj.fields.len());
                let values: Vec<Pair> = src_vobj
                    .fields
                    .iter()
                    .map(|slot| slot.get(self.builder))
                    .collect();
                let deferred_read = match (&src_vobj.deferred, &dst_vobj.deferred) {
                    (Some(sdef), Some(ddef)) => {
                        debug_assert_eq!(sdef.fields.len(), ddef.fields.len());
                        let active = self.builder.use_var(sdef.active);
                        let def_vals: Vec<Pair> = sdef
                            .fields
                            .iter()
                            .map(|slot| slot.get(self.builder))
                            .collect();
                        Some((active, def_vals))
                    }
                    _ => None,
                };
                let state_read = match (&src_vobj.states, &dst_vobj.states) {
                    (Some(sl), Some(_)) => Some(self.builder.use_var(sl.state_var)),
                    _ => None,
                };
                copy_reads.push((dst_vobj, values, deferred_read, state_read));
            }
        }
        // 3. Store materialized boxed values into destination locations.
        let reg_count = frame.registers.len();
        for (loc, pair) in mat_writes {
            if loc < reg_count {
                frame.registers[loc].set_pair(self.builder, pair);
            } else if loc == ACCUMULATOR_LOCATION {
                frame.accumulator.set(self.builder, pair);
            } else {
                frame.operands[loc - MAX_REGISTERS].set(self.builder, pair);
            }
        }
        // 4. Write all parallel virtual copies.
        for (dst_vobj, values, deferred_read, state_read) in copy_reads {
            for (slot, pair) in dst_vobj.fields.iter().zip(values) {
                slot.set(self.builder, pair);
            }
            if let (Some(ddef), Some((active, def_vals))) = (&dst_vobj.deferred, deferred_read) {
                self.builder.def_var(ddef.active, active);
                for (slot, pair) in ddef.fields.iter().zip(def_vals) {
                    slot.set(self.builder, pair);
                }
            }
            if let (Some(dl), Some(state_val)) = (&dst_vobj.states, state_read) {
                self.builder.def_var(dl.state_var, state_val);
            }
        }
    }

    fn emit_branch_with_edges(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        condition: Value,
        target_pc: u32,
        fallthrough_pc: u32,
        miss: Block,
    ) {
        let target_block = frame.blocks[&target_pc];
        let fallthrough_block = frame.blocks[&fallthrough_pc];
        let has_target_edge = frame.virtual_edges.contains_key(&(op_index, target_pc));
        let has_fall_edge = frame
            .virtual_edges
            .contains_key(&(op_index, fallthrough_pc));
        if !has_target_edge && !has_fall_edge {
            self.builder
                .ins()
                .brif(condition, target_block, &[], fallthrough_block, &[]);
            return;
        }
        let then_dst = if has_target_edge {
            self.builder.create_block()
        } else {
            target_block
        };
        let else_dst = if has_fall_edge {
            self.builder.create_block()
        } else {
            fallthrough_block
        };
        self.builder
            .ins()
            .brif(condition, then_dst, &[], else_dst, &[]);
        if has_target_edge {
            self.builder.switch_to_block(then_dst);
            self.emit_edge_actions(frame, op_index, target_pc, miss);
            self.builder.ins().jump(target_block, &[]);
        }
        if has_fall_edge {
            self.builder.switch_to_block(else_dst);
            self.emit_edge_actions(frame, op_index, fallthrough_pc, miss);
            self.builder.ins().jump(fallthrough_block, &[]);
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
        self.capture_exit_for_frame(frame, op.pc, &snapshot);
    }

    fn saved_frame_slot(&mut self) -> StackSlot {
        if let Some(slot) = self.saved_frame_slot {
            return slot;
        }
        let slot = self.stack(size_of::<SavedFrame>());
        self.saved_frame_slot = Some(slot);
        slot
    }

    fn exit_inputs_slot(&mut self) -> StackSlot {
        if let Some(slot) = self.exit_inputs_slot {
            return slot;
        }
        let slot = self.stack((runtime::MAX_ARGUMENTS + 2) * size_of::<NativeValue>());
        self.exit_inputs_slot = Some(slot);
        slot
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
        self.emit_ensure_lazy_vm_env_materialized(frame, true, true);
        self.dependencies
            .boundary_sites
            .push((frame.function.code().debug_id, op.pc));
        let undefined = self.immediate(JsValue::undefined().jit_bits());
        let snapshot = frame.snapshot(self.builder, op_index, op.pc, op.depth);
        let mut materialized = FxHashMap::default();
        let fast_cache = if helper == runtime::call_boundary::<false> as *const () as usize {
            let cache = Box::new(FastCallCache::default());
            let ptr = std::ptr::from_ref(cache.as_ref()) as usize;
            self.dependencies.fast_call_caches.push(cache);
            ptr
        } else {
            0
        };
        let record = self.spill_frame(&snapshot, false, &mut materialized, fast_cache);
        let next_pc = self.word(op.next as usize);
        self.builder.ins().store(
            MemFlags::trusted(),
            next_pc,
            record,
            offset_of!(SavedFrame, next_pc) as i32,
        );
        let first = op.depth - argc - 2;
        let callee = frame.operands[first + 1].get(self.builder);
        let argc = self.word(argc);
        let result = self.values(1);
        let saved_remaining = self.subtract_remaining_stack(frame.function.frame_stack());
        let status = self.helper(
            self.signatures.runtime_call,
            helper,
            &[self.activation, record, callee.owner, argc, result],
        );
        self.restore_remaining_stack(saved_remaining);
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
        self.emit_drop_lazy_vm_env_if_active(frame, true);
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
        let record = self.spill_frame(&snapshot, true, &mut materialized, 0);
        self.invoke(
            self.signatures.capture,
            runtime::restore_boundary_registers as *const () as usize,
            &[self.activation, record],
        );
        self.builder.ins().jump(stop, &[]);
        self.builder.switch_to_block(stop);
        self.emit_drop_lazy_vm_env_if_active(frame, true);
        self.failed();
        self.builder.switch_to_block(returned);
        let value = Pair::load(self.builder, result, 0);
        frame.operands[first].set(self.builder, value);
        frame.accumulator.set(self.builder, undefined);
    }

    fn capture_exit_for_frame(&mut self, frame: &Frame<'_>, pc: u32, snapshot: &Snapshot) {
        if frame.lazy_vm_env.is_some() {
            if pc != 0 {
                self.emit_ensure_lazy_vm_env_materialized(frame, false, false);
            }
            let mut materialized = FxHashMap::default();
            self.capture_frame(snapshot, &mut materialized);
            if pc != 0 {
                self.emit_drop_lazy_vm_env_if_active(frame, true);
            }
            self.finish_exit(frame.caller_exit, &mut materialized);
        } else {
            self.capture_exit(snapshot, frame.caller_exit);
        }
    }

    fn capture_exit(&mut self, snapshot: &Snapshot, caller_exit: Option<&CallerExit>) {
        let mut materialized = FxHashMap::default();
        self.capture_frame(snapshot, &mut materialized);
        self.finish_exit(caller_exit, &mut materialized);
    }

    fn finish_exit(
        &mut self,
        caller_exit: Option<&CallerExit>,
        materialized: &mut FxHashMap<u32, Pair>,
    ) {
        let Some(exit) = caller_exit else {
            self.failed();
            return;
        };
        let mut args = Vec::with_capacity(exit.shared_virtuals.len() * 2);
        for (id, vobj) in &exit.shared_virtuals {
            let pair = if let Some(&pair) = materialized.get(id) {
                pair
            } else {
                self.materialize_snapshot_value(&vobj.to_snapshot_value(), materialized, None)
            };
            args.push(pair.bits.into());
            args.push(pair.owner.into());
        }
        self.builder.ins().jump(exit.block, &args);
    }

    fn emit_caller_exit_block(
        &mut self,
        frame: &Frame<'_>,
        exit: &CallerExit,
        saved: &Snapshot,
        outer_exit: Option<&CallerExit>,
    ) {
        self.builder.seal_block(exit.block);
        self.builder.switch_to_block(exit.block);
        if self.builder.is_unreachable() {
            return;
        }
        let params: Vec<Value> = self.builder.block_params(exit.block).to_vec();
        let mut materialized = FxHashMap::default();
        for (index, (id, _)) in exit.shared_virtuals.iter().enumerate() {
            materialized.insert(
                *id,
                Pair {
                    bits: params[index * 2],
                    owner: params[index * 2 + 1],
                },
            );
        }
        if frame.lazy_vm_env.is_some() {
            self.emit_ensure_lazy_vm_env_materialized(frame, false, false);
            self.capture_frame(saved, &mut materialized);
            self.emit_drop_lazy_vm_env_if_active(frame, true);
        } else {
            self.capture_frame(saved, &mut materialized);
        }
        self.finish_exit(outer_exit, &mut materialized);
    }

    fn capture_frame(&mut self, snapshot: &Snapshot, materialized: &mut FxHashMap<u32, Pair>) {
        let record = self.spill_frame(snapshot, true, materialized, 0);
        let helper = if snapshot.is_construct {
            runtime::capture_exit_frame_construct as *const () as usize
        } else {
            runtime::capture_exit_frame as *const () as usize
        };
        self.invoke(self.signatures.capture, helper, &[self.activation, record]);
    }

    fn load_virtual_argument(&mut self, frame: &Frame<'_>, index: Value, miss: Block) -> Pair {
        let args = frame.inputs.get(2..).unwrap_or(&[]);
        let arg_count = args.len();
        let oob =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, index, arg_count as i64);
        self.check(oob, miss);
        match arg_count {
            0 => self.immediate(JsValue::undefined().jit_bits()),
            1 => args[0],
            2 => {
                let is_zero = self.builder.ins().icmp_imm(IntCC::Equal, index, 0);
                Pair {
                    bits: self
                        .builder
                        .ins()
                        .select(is_zero, args[0].bits, args[1].bits),
                    owner: self
                        .builder
                        .ins()
                        .select(is_zero, args[0].owner, args[1].owner),
                }
            }
            _ => {
                if let Some(input_ptr) = frame.input_ptr {
                    let wide = self.builder.ins().uextend(WORD, index);
                    let slot = self.builder.ins().iadd_imm(wide, 2);
                    let offset = self
                        .builder
                        .ins()
                        .imul_imm(slot, size_of::<NativeValue>() as i64);
                    let address = self.builder.ins().iadd(input_ptr, offset);
                    Pair::load(self.builder, address, 0)
                } else {
                    let mut acc = args[arg_count - 1];
                    for i in (0..arg_count - 1).rev() {
                        let matches = self.builder.ins().icmp_imm(IntCC::Equal, index, i as i64);
                        acc = Pair {
                            bits: self.builder.ins().select(matches, args[i].bits, acc.bits),
                            owner: self.builder.ins().select(matches, args[i].owner, acc.owner),
                        };
                    }
                    acc
                }
            }
        }
    }

    fn materialize_snapshot_value(
        &mut self,
        value: &SnapshotValue,
        materialized: &mut FxHashMap<u32, Pair>,
        varg_context: Option<(*const Function, Value, usize)>,
    ) -> Pair {
        match value {
            SnapshotValue::Concrete(pair) => *pair,
            SnapshotValue::Virtual(v) => {
                if let Some(&pair) = materialized.get(&v.id) {
                    return pair;
                }
                let deferred_override = v.deferred.as_ref().map(|def| {
                    let is_active = self.builder.use_var(def.active);
                    let mat_block = self.builder.create_block();
                    self.builder.set_cold_block(mat_block);
                    let keep_block = self.builder.create_block();
                    self.builder.set_cold_block(keep_block);
                    let merge_block = self.builder.create_block();
                    self.builder.set_cold_block(merge_block);
                    self.builder.append_block_param(merge_block, WORD);
                    self.builder.append_block_param(merge_block, WORD);
                    self.builder
                        .ins()
                        .brif(is_active, mat_block, &[], keep_block, &[]);

                    self.builder.switch_to_block(mat_block);
                    let child_count = def.fields.len();
                    let child_values_ptr = self.exit_virtual_values_ptr(child_count);
                    for (idx, slot) in def.fields.iter().enumerate() {
                        let fv = slot.get(self.builder);
                        fv.store(self.builder, child_values_ptr, idx);
                    }
                    let child_template_word = self.word(def.template_ptr);
                    let child_count_word = self.word(child_count);
                    let child_owner = self.helper(
                        self.signatures.read,
                        materialize_virtual_object as *const () as usize,
                        &[
                            self.activation,
                            child_template_word,
                            child_values_ptr,
                            child_count_word,
                        ],
                    );
                    let child_pair = self.root_value(child_owner);
                    self.builder.ins().jump(
                        merge_block,
                        &[child_pair.bits.into(), child_pair.owner.into()],
                    );

                    self.builder.switch_to_block(keep_block);
                    let existing = v.fields[def.field_idx].get(self.builder);
                    self.builder
                        .ins()
                        .jump(merge_block, &[existing.bits.into(), existing.owner.into()]);

                    self.builder.switch_to_block(merge_block);
                    (def.field_idx, Pair::block_params(self.builder, merge_block))
                });
                let count = v.fields.len();
                let values_ptr = self.exit_virtual_values_ptr(count);
                for (index, slot) in v.fields.iter().enumerate() {
                    let field_val = if let Some((def_idx, pair)) = deferred_override
                        && index == def_idx
                    {
                        pair
                    } else {
                        slot.get(self.builder)
                    };
                    field_val.store(self.builder, values_ptr, index);
                }
                let owner = if let Some((state_var, table_ptr)) = v.states {
                    let table_word = self.word(table_ptr);
                    let state_val = self.builder.use_var(state_var);
                    let state_word = self.builder.ins().uextend(WORD, state_val);
                    self.helper(
                        self.signatures.read,
                        materialize_virtual_object_state as *const () as usize,
                        &[self.activation, table_word, state_word, values_ptr],
                    )
                } else {
                    let template_word = self.word(v.template_ptr);
                    let count_word = self.word(count);
                    self.helper(
                        self.signatures.read,
                        materialize_virtual_object as *const () as usize,
                        &[self.activation, template_word, values_ptr, count_word],
                    )
                };
                let pair = self.root_value(owner);
                materialized.insert(v.id, pair);
                pair
            }
            &SnapshotValue::VirtualArguments(id, mapped) => {
                if let Some(&pair) = materialized.get(&id) {
                    return pair;
                }
                let (function, inputs_ptr, argc) = varg_context
                    .expect("virtual arguments can only appear in frame state, not inputs");
                let fn_word = self.word(function as usize);
                let argc_word = self.word(argc);
                let mapped_word = self.word(usize::from(mapped));
                let owner = self.helper(
                    self.signatures.global,
                    materialize_virtual_arguments as *const () as usize,
                    &[self.activation, fn_word, inputs_ptr, argc_word, mapped_word],
                );
                let pair = self.root_value(owner);
                materialized.insert(id, pair);
                pair
            }
        }
    }

    fn spill_frame(
        &mut self,
        snapshot: &Snapshot,
        include_registers: bool,
        materialized: &mut FxHashMap<u32, Pair>,
        fast_cache: usize,
    ) -> Value {
        let inputs = match &snapshot.inputs {
            SnapshotInputs::Stack(address) => *address,
            SnapshotInputs::Ssa(values) => {
                let pairs: Vec<Pair> = values
                    .iter()
                    .map(|value| self.materialize_snapshot_value(value, materialized, None))
                    .collect();
                if pairs.len() <= runtime::MAX_ARGUMENTS + 2 {
                    let slot = self.exit_inputs_slot();
                    let ptr = self.builder.ins().stack_addr(WORD, slot, 0);
                    for (index, value) in pairs.iter().copied().enumerate() {
                        value.store(self.builder, ptr, index);
                    }
                    ptr
                } else {
                    self.spill_values(&pairs)
                }
            }
        };
        let state = self.builder.ins().stack_addr(WORD, snapshot.spill, 0);
        let first = if include_registers {
            0
        } else {
            snapshot.state.len() - snapshot.operands - 1
        };
        // SAFETY: `snapshot.function` stays live for the duration of compilation.
        let argc = unsafe { &*snapshot.function }.key.arguments;
        let varg_ctx = Some((snapshot.function, inputs, argc));
        for (index, value) in snapshot.state.iter().enumerate().skip(first) {
            if let Some(value) = value {
                let pair = self.materialize_snapshot_value(value, materialized, varg_ctx);
                pair.store(self.builder, state, index);
            }
        }
        let slot = self.saved_frame_slot();
        let record = self.builder.ins().stack_addr(WORD, slot, 0);
        let function = self.word(snapshot.function as usize);
        let pc = self.word(snapshot.pc as usize);
        let next_pc = self.word(0);
        let operands = self.word(snapshot.operands);
        let fast_cache = self.word(fast_cache);
        for (offset, value) in [
            (offset_of!(SavedFrame, function), function),
            (offset_of!(SavedFrame, inputs), inputs),
            (offset_of!(SavedFrame, pc), pc),
            (offset_of!(SavedFrame, next_pc), next_pc),
            (offset_of!(SavedFrame, state), state),
            (offset_of!(SavedFrame, operands), operands),
            (offset_of!(SavedFrame, fast_cache), fast_cache),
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
        let can_virtual_return_call = !site.boundary
            && site.fn_call.is_none()
            && !targets.is_empty()
            && targets
                .iter()
                .all(|target| matches!(target, Call::Inline(..)));
        let can_virtual_input_call = can_virtual_return_call;
        let input_virtuals: Vec<Option<VirtualObject>> = if can_virtual_input_call {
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
        let return_virtual = can_virtual_return_call
            .then(|| frame.virtual_of(frame.classes.result(op_index, 0)).cloned())
            .flatten();
        let (function, inputs, input_facts, input_types, input_const_objects, input_aliases) =
            if let Some(fn_call_bits) = site.fn_call {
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
                let mut input_const_objects = Vec::with_capacity(cap);
                let mut input_aliases = Vec::with_capacity(cap);
                if argc >= 1 {
                    inputs.push(frame.operands[first + 2].get(self.builder));
                    let class = frame.classes.operand(op_index, first + 2);
                    input_facts.push(frame.class_facts.get(&class).copied());
                    input_types.push(frame.types.operand(op_index, first + 2));
                    input_const_objects.push(
                        (class != 0)
                            .then(|| frame.const_objects.borrow().get(&class).cloned())
                            .flatten(),
                    );
                    input_aliases.push(self.alias_for_class(frame, class));
                } else {
                    let undef = JsValue::undefined().jit_bits();
                    inputs.push(self.immediate(undef));
                    input_facts.push(None);
                    input_types.push(KnownType::Const(undef));
                    input_const_objects.push(None);
                    input_aliases.push(0);
                }
                inputs.push(actual_callee);
                input_facts.push(None);
                input_types.push(KnownType::Object);
                input_const_objects.push(None);
                input_aliases.push(0);
                if argc >= 2 {
                    for slot in (first + 3)..op.depth {
                        inputs.push(frame.operands[slot].get(self.builder));
                        let class = frame.classes.operand(op_index, slot);
                        input_facts.push(frame.class_facts.get(&class).copied());
                        input_types.push(frame.types.operand(op_index, slot));
                        input_const_objects.push(
                            (class != 0)
                                .then(|| frame.const_objects.borrow().get(&class).cloned())
                                .flatten(),
                        );
                        input_aliases.push(self.alias_for_class(frame, class));
                    }
                }
                (
                    actual_callee,
                    inputs,
                    input_facts,
                    input_types,
                    input_const_objects,
                    input_aliases,
                )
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
                let input_const_objects = (first..op.depth)
                    .map(|slot| {
                        let class = frame.classes.operand(op_index, slot);
                        (class != 0)
                            .then(|| frame.const_objects.borrow().get(&class).cloned())
                            .flatten()
                    })
                    .collect::<Vec<_>>();
                let input_aliases = (first..op.depth)
                    .map(|slot| {
                        let class = frame.classes.operand(op_index, slot);
                        self.alias_for_class(frame, class)
                    })
                    .collect::<Vec<_>>();
                (
                    callee,
                    inputs,
                    input_facts,
                    input_types,
                    input_const_objects,
                    input_aliases,
                )
            };
        let saved = frame.snapshot(self.builder, op_index, op.next, first);
        let returned = self.builder.create_block();
        self.builder.append_block_param(returned, WORD);
        self.builder.append_block_param(returned, WORD);
        let exit_block = self.builder.create_block();
        self.builder.set_cold_block(exit_block);
        let mut shared_virtuals: Vec<(u32, VirtualObject)> = Vec::new();
        for vobj in input_virtuals.iter().flatten() {
            if !shared_virtuals.iter().any(|(id, _)| *id == vobj.id) {
                shared_virtuals.push((vobj.id, vobj.clone()));
                self.builder.append_block_param(exit_block, WORD);
                self.builder.append_block_param(exit_block, WORD);
            }
        }
        let call_exit = CallerExit {
            block: exit_block,
            shared_virtuals,
        };
        let call_depth = frame.current_depth(self.builder);
        let entry = FrameEntry {
            input_ptr: None,
            inputs: &inputs,
            depth: call_depth,
            returns: returned,
            callers,
            caller_exit: Some(&call_exit),
            construct_miss: None,
            staged_init: None,
            staged_deferred: None,
            input_facts: &input_facts,
            input_types: &input_types,
            input_virtuals: &input_virtuals,
            input_const_objects: &input_const_objects,
            input_aliases: &input_aliases,
            return_virtual: return_virtual.as_ref(),
            return_transient: frame.return_transient_calls.get(&op.pc),
            is_construct: false,
        };
        let method_dispatch = site.method.map(|method| &frame.methods[&method.pc]);
        let all_paths_selected =
            !site.boundary && method_dispatch.is_some_and(|m| m.all_paths_selected.get());
        let arms = targets
            .iter()
            .map(|_| self.builder.create_block())
            .collect::<Vec<_>>();
        if let Some(method) = method_dispatch {
            let selector = self.builder.use_var(method.selector);
            if all_paths_selected {
                if arms.len() == 1 {
                    self.builder.ins().jump(arms[0], &[]);
                } else {
                    for index in 0..(arms.len() - 1) {
                        let next = if index + 2 == arms.len() {
                            arms[arms.len() - 1]
                        } else {
                            self.builder.create_block()
                        };
                        let matches =
                            self.builder
                                .ins()
                                .icmp_imm(IntCC::Equal, selector, (index + 1) as i64);
                        self.builder
                            .ins()
                            .brif(matches, arms[index], &[], next, &[]);
                        if index + 2 < arms.len() {
                            self.builder.switch_to_block(next);
                        }
                    }
                }
            } else {
                let by_identity = self.builder.create_block();
                self.builder.set_cold_block(by_identity);
                if arms.len() == 1 {
                    self.builder
                        .ins()
                        .brif(selector, arms[0], &[], by_identity, &[]);
                } else {
                    for (index, &arm) in arms.iter().enumerate() {
                        let next = if index + 1 == arms.len() {
                            by_identity
                        } else {
                            self.builder.create_block()
                        };
                        let matches =
                            self.builder
                                .ins()
                                .icmp_imm(IntCC::Equal, selector, (index + 1) as i64);
                        self.builder.ins().brif(matches, arm, &[], next, &[]);
                        if index + 1 < arms.len() {
                            self.builder.switch_to_block(next);
                        }
                    }
                }
                self.builder.switch_to_block(by_identity);
            }
        }
        if !all_paths_selected {
            let is_fast_self = |target: &Call| {
                callers.is_empty() && matches!(target, Call::SelfRecursive(..))
            };
            let primary_count = targets
                .iter()
                .filter(|target| {
                    target.function().primary_callee_bits.is_some() || is_fast_self(target)
                })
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
                    let matches = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        function.bits,
                        primary_bits as i64,
                    );
                    self.builder.ins().brif(matches, arm, &[], other, &[]);
                    self.builder.switch_to_block(other);
                } else if is_fast_self(target) {
                    seen_primary += 1;
                    let other = self.builder.create_block();
                    if all_have_primary && seen_primary == primary_count {
                        self.builder.set_cold_block(other);
                    }
                    let matches = self.builder.ins().icmp(
                        IntCC::Equal,
                        function.bits,
                        frame.inputs[1].bits,
                    );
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
            for (index, (&arm, target)) in arms.iter().zip(targets).enumerate() {
                if method_dispatch.is_some_and(|m| m.elided[index].is_some()) {
                    continue;
                }
                let other = self.builder.create_block();
                let matches = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    code,
                    target.function().code_raw as i64,
                );
                self.builder.ins().brif(matches, arm, &[], other, &[]);
                self.builder.switch_to_block(other);
            }
            for (index, (&arm, target)) in arms.iter().zip(targets).enumerate() {
                if method_dispatch.is_some_and(|m| m.elided[index].is_some()) {
                    continue;
                }
                let lazy = target.function().lazy_code_raw;
                if lazy != 0 {
                    let other = self.builder.create_block();
                    let matches = self.builder.ins().icmp_imm(IntCC::Equal, code, lazy as i64);
                    self.builder.ins().brif(matches, arm, &[], other, &[]);
                    self.builder.switch_to_block(other);
                }
            }
            self.builder.ins().jump(dispatch_miss, &[]);
        }
        let preserve_state = !site.boundary
            && fallback.is_none()
            && !targets.is_empty()
            && targets.iter().all(|target| match target {
                Call::Inline(..) | Call::Native(_, _, _, Some(_)) => true,
                Call::SelfRecursive(_) => !self.self_materializes && self.self_preserves_shapes,
                _ => false,
            });
        let preserve_inline_cache = preserve_state;
        let preserve_known_masks = preserve_state;
        let export_inline_cache =
            preserve_known_masks && targets.len() == 1 && matches!(targets[0], Call::Inline(..));
        let entry_known_masks = self.known_valid_masks;
        let mut merged_known_masks: Option<KnownValidMasks> = None;
        let mut saved_cache = if preserve_inline_cache {
            std::mem::take(&mut self.slot_cache)
        } else {
            self.slot_cache.clear();
            FxHashMap::default()
        };
        let mut exported_cache: Option<FxHashMap<(u32, JsString), CachedSlot>> = None;
        let mut saved_mutated = std::mem::take(&mut self.slot_cache_mutated);
        let saved_allocated = self.slot_cache_allocated;
        let mut any_mutated = if preserve_inline_cache {
            SlotCacheMutation::None
        } else {
            SlotCacheMutation::All
        };
        let mut any_allocated = !preserve_inline_cache;
        let call_epoch = self.clobber_epoch;
        for (index, (arm, target)) in arms.into_iter().zip(targets).enumerate() {
            self.builder.switch_to_block(arm);
            if targets.len() > 1 {
                self.event(4);
            }
            let arm_facts_base = self.facts.len();
            let mut arm_input_facts_override = None;
            let mut arm_input_types_override = None;
            if all_paths_selected
                && let Some(method) = method_dispatch
                && method.load_epoch.get() == Some(call_epoch)
                && let Some(arm_shape) = method.arm_shapes[index]
            {
                let shape_const = self.word(arm_shape);
                self.nonzero.push(shape_const);
                let ordinary_writes = method.verified_ordinary_writes.get();
                if let Some(this_facts) = input_facts.first().copied().flatten() {
                    self.builder.def_var(this_facts.shape, shape_const);
                    if ordinary_writes && let Some(ws) = this_facts.write_shape {
                        self.builder.def_var(ws, shape_const);
                    }
                } else if !input_facts.is_empty() && matches!(target, Call::Inline(..)) {
                    let synth = ReceiverFacts::new(self.builder, ordinary_writes);
                    let zero = self.word(0);
                    self.builder.def_var(synth.shape, shape_const);
                    self.builder.def_var(synth.data, zero);
                    if let Some(ws) = synth.write_shape {
                        self.builder.def_var(ws, shape_const);
                    }
                    for var in synth.variables() {
                        self.facts.push(var);
                    }
                    let mut facts = input_facts.clone();
                    facts[0] = Some(synth);
                    arm_input_facts_override = Some(facts);
                }
                if !input_types.is_empty() && input_types[0] != KnownType::Object {
                    let mut types = input_types.clone();
                    types[0] = KnownType::Object;
                    arm_input_types_override = Some(types);
                }
            }
            if preserve_inline_cache && matches!(target, Call::Inline(..)) && !saved_cache.is_empty()
            {
                self.slot_cache = saved_cache.clone();
            } else {
                self.slot_cache.clear();
            }
            self.known_valid_masks = entry_known_masks;
            self.collect_next_return_slot_cache = export_inline_cache;
            self.last_return_slot_cache = None;
            self.last_return_known_masks = None;
            self.slot_cache_mutated = SlotCacheMutation::None;
            self.slot_cache_allocated = false;
            let arm_base_entry = FrameEntry {
                input_facts: arm_input_facts_override.as_deref().unwrap_or(&input_facts),
                input_types: arm_input_types_override.as_deref().unwrap_or(&input_types),
                ..entry
            };
            if let Some((entry_bits, owner_ptr)) = method_dispatch.and_then(|m| m.elided[index]) {
                let mut arm_inputs = inputs.clone();
                arm_inputs[1] = Pair {
                    bits: self.word(entry_bits as usize),
                    owner: self.word(owner_ptr),
                };
                let arm_miss = self.builder.create_block();
                self.builder.set_cold_block(arm_miss);
                let arm_entry = FrameEntry {
                    inputs: &arm_inputs,
                    ..arm_base_entry
                };
                self.one_call(target, arm_entry, &saved, arm_miss);
                self.builder.switch_to_block(arm_miss);
                let mut arm_miss_snap = frame.snapshot(self.builder, op_index, op.pc, op.depth);
                arm_miss_snap.state[frame.registers.len() + first + 1] =
                    Some(SnapshotValue::Concrete(Pair {
                        bits: self.word(entry_bits as usize),
                        owner: self.word(owner_ptr),
                    }));
                self.capture_exit_for_frame(frame, op.pc, &arm_miss_snap);
            } else if matches!(target, Call::SelfRecursive(_))
                && let Some(ref tco) = frame.self_tail_call
                && tco.pcs.contains(&op.pc)
            {
                let tail_jump = self.builder.create_block();
                let slow_self = self.builder.create_block();
                self.builder.set_cold_block(slow_self);
                let same_callee = self.builder.ins().icmp(
                    IntCC::Equal,
                    arm_base_entry.inputs[1].bits,
                    frame.inputs[1].bits,
                );
                self.builder
                    .ins()
                    .brif(same_callee, tail_jump, &[], slow_self, &[]);
                self.builder.switch_to_block(tail_jump);
                self.emit_self_tail_call(frame, tco, arm_base_entry.inputs, miss);
                self.builder.switch_to_block(slow_self);
                self.one_call(target, arm_base_entry, &saved, miss);
            } else {
                self.one_call(target, arm_base_entry, &saved, miss);
            }
            self.collect_next_return_slot_cache = false;
            if export_inline_cache {
                exported_cache = self.last_return_slot_cache.take();
            } else {
                self.last_return_slot_cache = None;
            }
            if preserve_known_masks {
                let arm_masks = self.last_return_known_masks.take().unwrap_or_default();
                merged_known_masks =
                    Some(merged_known_masks.map_or(arm_masks, |prev| prev.intersect(arm_masks)));
            } else {
                self.last_return_known_masks = None;
            }
            self.facts.truncate(arm_facts_base);
            any_mutated.merge(&self.slot_cache_mutated);
            any_allocated |= self.slot_cache_allocated;
        }
        self.emit_caller_exit_block(frame, &call_exit, &saved, frame.caller_exit);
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
        saved_mutated.merge(&any_mutated);
        self.slot_cache_mutated = saved_mutated;
        self.slot_cache_allocated = saved_allocated || any_allocated;
        self.known_valid_masks = if preserve_known_masks {
            merged_known_masks.unwrap_or_default()
        } else {
            KnownValidMasks::default()
        };
        if preserve_inline_cache {
            any_mutated.apply_to(&mut saved_cache, any_allocated);
            if let Some(exported) = exported_cache {
                for ((alias, name), entry) in exported {
                    if let Some(facts) = entry.source_facts {
                        for var in facts.variables() {
                            if !self.facts.contains(&var) {
                                self.facts.push(var);
                            }
                        }
                    }
                    saved_cache
                        .entry((alias, name))
                        .and_modify(|prev| {
                            if prev.kind != SlotCacheKind::Rooted
                                && entry.kind == SlotCacheKind::Rooted
                            {
                                *prev = entry;
                            } else {
                                if prev.source_facts.is_none() {
                                    prev.source_facts = entry.source_facts;
                                }
                                if prev.dst_alias == 0 {
                                    prev.dst_alias = entry.dst_alias;
                                }
                            }
                        })
                        .or_insert(entry);
                }
            }
            self.slot_cache = saved_cache;
        } else {
            self.slot_cache.clear();
        }
        let result = Pair::block_params(self.builder, returned);
        frame.operands[first].set(self.builder, result);
        true
    }

    fn emit_self_tail_call(
        &mut self,
        frame: &Frame<'_>,
        tco: &SelfTailCallState,
        new_inputs: &[Pair],
        miss: Block,
    ) {
        const HIGH_WATER: i64 = (runtime::MAX_ROOTS / 2) as i64;
        const URGENT_WATER: i64 = (runtime::MAX_ROOTS - 128) as i64;
        const MIN_GROWTH: i64 = 128;

        let cur_depth = self.builder.use_var(tco.depth_var);
        let next_depth = self.builder.ins().iadd_imm(cur_depth, 1);
        let inline_depth = max_inline_depth(frame.selected);
        let check_depth = if inline_depth > 1 {
            self.builder
                .ins()
                .iadd_imm(next_depth, (inline_depth - 1) as i64)
        } else {
            next_depth
        };
        let max_depth = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.activation,
            offset_of!(Activation, max_depth) as i32,
        );
        let overflow =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, check_depth, max_depth);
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

        tco.input_slots[0].set(self.builder, new_inputs[0]);
        for (slot, &pair) in tco.input_slots[2..].iter().zip(&new_inputs[2..]) {
            slot.set(self.builder, pair);
        }

        if let Some((object_base, owned_base)) = tco.entry_root_bases {
            let obj_count = self.root_count::<true>();
            let owned_count = self.root_count::<false>();
            let combined = self.builder.ins().bor(obj_count, owned_count);
            let any_high = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                combined,
                HIGH_WATER,
            );
            let done = self.builder.create_block();
            let check_compact = self.builder.create_block();
            self.builder.set_cold_block(check_compact);
            self.builder
                .ins()
                .brif(any_high, check_compact, &[], done, &[]);

            self.builder.switch_to_block(check_compact);
            let obj_high = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                obj_count,
                HIGH_WATER,
            );
            let obj_grew = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, obj_count, object_base);
            let obj_diff = self.builder.ins().isub(obj_count, object_base);
            let obj_batch = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                obj_diff,
                MIN_GROWTH,
            );
            let obj_urgent = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                obj_count,
                URGENT_WATER,
            );
            let obj_trigger = self.builder.ins().bor(obj_batch, obj_urgent);
            let obj_need = self.builder.ins().band(obj_high, obj_grew);
            let obj_need = self.builder.ins().band(obj_need, obj_trigger);

            let owned_high = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                owned_count,
                HIGH_WATER,
            );
            let owned_grew =
                self.builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, owned_count, owned_base);
            let owned_diff = self.builder.ins().isub(owned_count, owned_base);
            let owned_batch = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                owned_diff,
                MIN_GROWTH,
            );
            let owned_urgent = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                owned_count,
                URGENT_WATER,
            );
            let owned_trigger = self.builder.ins().bor(owned_batch, owned_urgent);
            let owned_need = self.builder.ins().band(owned_high, owned_grew);
            let owned_need = self.builder.ins().band(owned_need, owned_trigger);

            let needs_compact = self.builder.ins().bor(obj_need, owned_need);
            let compact = self.builder.create_block();
            self.builder.set_cold_block(compact);
            self.builder
                .ins()
                .brif(needs_compact, compact, &[], done, &[]);

            self.builder.switch_to_block(compact);
            let buf = self.builder.ins().stack_addr(WORD, tco.compact_buf, 0);
            let this_owner = self.builder.use_var(tco.input_slots[0].1);
            self.builder
                .ins()
                .store(MemFlags::trusted(), this_owner, buf, 0);
            for (idx, slot) in tco.input_slots[2..].iter().enumerate() {
                let owner = self.builder.use_var(slot.1);
                self.builder.ins().store(
                    MemFlags::trusted(),
                    owner,
                    buf,
                    ((idx + 1) * size_of::<*const JsValue>()) as i32,
                );
            }
            let len = self.word(tco.input_slots.len() - 1);
            self.invoke(
                self.signatures.compact_roots,
                runtime::compact_loop_roots as *const () as usize,
                &[self.activation, object_base, owned_base, buf, len],
            );
            let new_this_owner = self.builder.ins().load(WORD, MemFlags::trusted(), buf, 0);
            self.builder.def_var(tco.input_slots[0].1, new_this_owner);
            for (idx, slot) in tco.input_slots[2..].iter().enumerate() {
                let updated = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    buf,
                    ((idx + 1) * size_of::<*const JsValue>()) as i32,
                );
                self.builder.def_var(slot.1, updated);
            }
            self.clobber_global_value_slots();
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
        }

        let buf_addr = self.builder.ins().stack_addr(WORD, tco.input_buf, 0);
        tco.input_slots[0]
            .get(self.builder)
            .store(self.builder, buf_addr, 0);
        for (idx, slot) in tco.input_slots[2..].iter().enumerate() {
            slot.get(self.builder)
                .store(self.builder, buf_addr, idx + 2);
        }

        self.builder.def_var(tco.depth_var, next_depth);
        let zero = self.word(0);
        if let Some(loop_var) = frame.loop_iterations {
            self.builder.def_var(loop_var, zero);
        }
        if let Some(checked_var) = frame.this_checked {
            self.builder.def_var(checked_var, zero);
        }
        for &var in &self.facts {
            self.builder.def_var(var, zero);
        }
        let undefined = self.immediate(JsValue::undefined().jit_bits());
        for &reg in &frame.registers {
            reg.reset(self.builder, undefined);
        }
        for &op_slot in &frame.operands {
            op_slot.set(self.builder, undefined);
        }
        frame.accumulator.set(self.builder, undefined);

        self.builder.ins().jump(frame.blocks[&0], &[]);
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
        let (ordinary_site, kind, target, returns_result, pure) = match site {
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
                self.invalidate_slot_cache_gc();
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
                (&**site, kind, target, *returns_result, *pure)
            }
        };
        let ctor_fn = target.function();

        // Deferred nested `FinalShapeInit` child inside a staged virtual
        // constructor (e.g. `this.color = new Color(0, 0, 0)`): validate child
        // constructor/prototype guards and stage directly into `def.fields`.
        if let Some((child_pc, child_meta_idx, _def_ctor_slot, def)) = frame.staged_deferred
            && op.pc == child_pc
            && let Call::Inline(ctor_fn, ctor_selected) = target
            && let Some(init) = ctor_fn.plan.final_shape_init.as_ref()
        {
            match &self.dependencies.virtual_construct_metas[child_meta_idx].guard {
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
            self.emit_virtual_construct_guard(child_meta_idx, miss);
            let cur_depth = frame.current_depth(self.builder);
            let depth = self.builder.ins().iadd_imm(cur_depth, 1);

            let undefined = self.immediate(JsValue::undefined().jit_bits());
            for slot in def.fields.iter() {
                slot.set(self.builder, undefined);
            }
            let ctor_callee = match kind {
                #[cfg(not(feature = "trace"))]
                ConstructKind::ApplyForward { .. } => ctor_fn
                    .primary_callee_bits
                    .map_or(callee, |bits| self.immediate(bits)),
                ConstructKind::Direct => callee,
            };
            let mut inputs = Vec::with_capacity(argc + 2);
            inputs.push(undefined);
            inputs.push(ctor_callee);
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
            let mut saved_cache = std::mem::take(&mut self.slot_cache);
            let mut saved_mutated = std::mem::take(&mut self.slot_cache_mutated);
            let saved_allocated = self.slot_cache_allocated;
            self.slot_cache_mutated = SlotCacheMutation::None;
            self.slot_cache_allocated = false;
            self.function(
                ctor_fn,
                ctor_selected,
                FrameEntry {
                    input_ptr: None,
                    inputs: &inputs,
                    depth,
                    returns: ctor_returned,
                    callers: &[],
                    caller_exit: None,
                    construct_miss: Some(miss),
                    staged_init: Some((&init.pc_to_slot, &def.fields)),
                    staged_deferred: None,
                    input_facts: &[],
                    input_types: &input_types,
                    input_virtuals: &[],
                    input_const_objects: &[],
                    input_aliases: &[],
                    return_virtual: None,
                    return_transient: None,
                    is_construct: false,
                },
            );
            let ctor_mutated = std::mem::take(&mut self.slot_cache_mutated);
            let ctor_allocated = self.slot_cache_allocated;
            saved_mutated.merge(&ctor_mutated);
            self.slot_cache_mutated = saved_mutated;
            self.slot_cache_allocated = saved_allocated || ctor_allocated;
            ctor_mutated.apply_to(&mut saved_cache, ctor_allocated);
            self.slot_cache = saved_cache;
            self.known_valid_masks = self.last_return_known_masks.take().unwrap_or_default();
            self.builder.switch_to_block(ctor_returned);
            let one = self.builder.ins().iconst(types::I8, 1);
            self.builder.def_var(def.active, one);
            frame.operands[first].set(self.builder, undefined);
            return true;
        }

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
            let cur_depth = frame.current_depth(self.builder);
            let depth = self.builder.ins().iadd_imm(cur_depth, 1);

            let undefined = self.immediate(JsValue::undefined().jit_bits());
            for slot in vobj.fields.iter() {
                slot.set(self.builder, undefined);
            }
            let staged_slots: Vec<Slot> = init
                .keys
                .iter()
                .map(|key| {
                    let slot_idx = vobj
                        .slot_of(key)
                        .expect("virtual object must contain all constructor init keys");
                    vobj.fields[slot_idx]
                })
                .collect();
            let staged_deferred = if let Some(ref def) = vobj.deferred {
                let zero = self.builder.ins().iconst(types::I8, 0);
                self.builder.def_var(def.active, zero);
                for slot in def.fields.iter() {
                    slot.set(self.builder, undefined);
                }
                frame.virtual_deferred_constructs.get(&op.pc).map(
                    |&(child_pc, child_meta_idx, def_ctor_slot)| {
                        (child_pc, child_meta_idx, def_ctor_slot, def)
                    },
                )
            } else {
                None
            };
            let ctor_callee = match kind {
                #[cfg(not(feature = "trace"))]
                ConstructKind::ApplyForward { .. } => ctor_fn
                    .primary_callee_bits
                    .map_or(callee, |bits| self.immediate(bits)),
                ConstructKind::Direct => callee,
            };
            let mut inputs = Vec::with_capacity(argc + 2);
            inputs.push(undefined);
            inputs.push(ctor_callee);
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
            let mut saved_cache = std::mem::take(&mut self.slot_cache);
            let mut saved_mutated = std::mem::take(&mut self.slot_cache_mutated);
            let saved_allocated = self.slot_cache_allocated;
            self.slot_cache_mutated = SlotCacheMutation::None;
            self.slot_cache_allocated = false;
            self.function(
                ctor_fn,
                ctor_selected,
                FrameEntry {
                    input_ptr: None,
                    inputs: &inputs,
                    depth,
                    returns: ctor_returned,
                    callers: &[],
                    caller_exit: None,
                    construct_miss: Some(miss),
                    staged_init: Some((&init.pc_to_slot, &staged_slots)),
                    staged_deferred,
                    input_facts: &[],
                    input_types: &input_types,
                    input_virtuals: &[],
                    input_const_objects: &[],
                    input_aliases: &[],
                    return_virtual: None,
                    return_transient: None,
                    is_construct: false,
                },
            );
            let ctor_mutated = std::mem::take(&mut self.slot_cache_mutated);
            let ctor_allocated = self.slot_cache_allocated;
            saved_mutated.merge(&ctor_mutated);
            self.slot_cache_mutated = saved_mutated;
            self.slot_cache_allocated = saved_allocated || ctor_allocated;
            ctor_mutated.apply_to(&mut saved_cache, ctor_allocated);
            self.slot_cache = saved_cache;
            self.known_valid_masks = self.last_return_known_masks.take().unwrap_or_default();
            self.builder.switch_to_block(ctor_returned);
            if let Some(ref layout) = vobj.states {
                let init_state_id = layout
                    .state_keys
                    .iter()
                    .position(|ks| ks.as_ref() == init.keys.as_slice())
                    .expect("growing virtual state layout must contain constructor init state");
                let state_val = self.builder.ins().iconst(types::I32, init_state_id as i64);
                self.builder.def_var(layout.state_var, state_val);
            }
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

        let cur_depth = frame.current_depth(self.builder);
        let depth = self.builder.ins().iadd_imm(cur_depth, 1);
        if !matches!(target, Call::Inline(..)) {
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
        }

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
            let ctor_callee = match kind {
                #[cfg(not(feature = "trace"))]
                ConstructKind::ApplyForward { .. } => ctor_fn
                    .primary_callee_bits
                    .map_or(callee, |bits| self.immediate(bits)),
                ConstructKind::Direct => callee,
            };
            let mut inputs = Vec::with_capacity(argc + 2);
            inputs.push(undefined);
            inputs.push(ctor_callee);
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
            let mut saved_cache = std::mem::take(&mut self.slot_cache);
            let mut saved_mutated = std::mem::take(&mut self.slot_cache_mutated);
            self.slot_cache_mutated = SlotCacheMutation::None;
            self.slot_cache_allocated = false;
            self.function(
                ctor_fn,
                ctor_selected,
                FrameEntry {
                    input_ptr: None,
                    inputs: &inputs,
                    depth,
                    returns: ctor_returned,
                    callers: &[],
                    caller_exit: None,
                    construct_miss: Some(miss),
                    staged_init: Some((&init.pc_to_slot, &staged_slots)),
                    staged_deferred: None,
                    input_facts: &[],
                    input_types: &input_types,
                    input_virtuals: &[],
                    input_const_objects: &[],
                    input_aliases: &[],
                    return_virtual: None,
                    return_transient: None,
                    is_construct: false,
                },
            );
            let ctor_mutated = std::mem::take(&mut self.slot_cache_mutated);
            saved_mutated.merge(&ctor_mutated);
            self.slot_cache_mutated = saved_mutated;
            self.slot_cache_allocated = true;
            ctor_mutated.apply_to(&mut saved_cache, true);
            self.slot_cache = saved_cache;
            self.known_valid_masks = self.last_return_known_masks.take().unwrap_or_default();
            self.builder.switch_to_block(ctor_returned);
            let this_owner = if let Some(vmeta) = VirtualConstructMeta::prepare(ordinary_site) {
                let meta_idx = self.dependencies.virtual_construct_metas.len();
                let boxed = Box::new(vmeta);
                let template_ptr = std::ptr::from_ref(&boxed.template) as usize;
                let expected_ctor_bits = match &boxed.guard {
                    VirtualConstructGuard::Direct { ctor_bits, .. } => Some(*ctor_bits),
                    #[cfg(not(feature = "trace"))]
                    VirtualConstructGuard::ApplyForward { .. } => None,
                };
                self.dependencies.virtual_construct_metas.push(boxed);
                let emit_fast_materialize = |this: &mut Self| {
                    this.emit_virtual_construct_guard(meta_idx, miss);
                    let tpl = this.word(template_ptr);
                    if staged_slots.len() == 2 {
                        let v0 = staged_slots[0].get(this.builder);
                        let v1 = staged_slots[1].get(this.builder);
                        this.helper(
                            this.signatures.materialize_live_2,
                            materialize_live_virtual_object_2 as *const () as usize,
                            &[this.activation, tpl, v0.bits, v0.owner, v1.bits, v1.owner],
                        )
                    } else if staged_slots.len() == 3 {
                        let v0 = staged_slots[0].get(this.builder);
                        let v1 = staged_slots[1].get(this.builder);
                        let v2 = staged_slots[2].get(this.builder);
                        this.helper(
                            this.signatures.materialize_live_3,
                            materialize_live_virtual_object_3 as *const () as usize,
                            &[
                                this.activation,
                                tpl,
                                v0.bits,
                                v0.owner,
                                v1.bits,
                                v1.owner,
                                v2.bits,
                                v2.owner,
                            ],
                        )
                    } else {
                        let values_ptr = this.values(staged_slots.len());
                        for (index, slot) in staged_slots.iter().enumerate() {
                            let value = slot.get(this.builder);
                            value.store(this.builder, values_ptr, index);
                        }
                        let count = this.word(staged_slots.len());
                        this.helper(
                            this.signatures.read,
                            materialize_live_virtual_object as *const () as usize,
                            &[this.activation, tpl, values_ptr, count],
                        )
                    }
                };
                if let Some(ctor_bits) = expected_ctor_bits {
                    let same_ctor = self.builder.create_block();
                    let other_ctor = self.builder.create_block();
                    self.builder.set_cold_block(other_ctor);
                    let done = self.builder.create_block();
                    self.builder.append_block_param(done, WORD);
                    let is_primary =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::Equal, callee.bits, ctor_bits as i64);
                    self.builder
                        .ins()
                        .brif(is_primary, same_ctor, &[], other_ctor, &[]);

                    self.builder.switch_to_block(same_ctor);
                    let fast_owner = emit_fast_materialize(self);
                    self.builder.ins().jump(done, &[fast_owner.into()]);

                    self.builder.switch_to_block(other_ctor);
                    let meta = Box::new(DirectInitConstructMeta::new(
                        init.keys.clone().into_boxed_slice(),
                    ));
                    let meta_ptr = self.word(std::ptr::from_ref(&*meta) as usize);
                    self.dependencies.direct_init_construct_caches.push(meta);
                    let slow_owner = if staged_slots.len() == 2 {
                        let v0 = staged_slots[0].get(self.builder);
                        let v1 = staged_slots[1].get(self.builder);
                        self.helper(
                            self.signatures.construct_init_2,
                            construct_initialized_direct_2 as *const () as usize,
                            &[
                                self.activation,
                                meta_ptr,
                                callee.owner,
                                v0.bits,
                                v0.owner,
                                v1.bits,
                                v1.owner,
                            ],
                        )
                    } else {
                        let values_ptr = self.values(staged_slots.len());
                        for (index, slot) in staged_slots.iter().enumerate() {
                            let value = slot.get(self.builder);
                            value.store(self.builder, values_ptr, index);
                        }
                        self.helper(
                            self.signatures.read,
                            construct_initialized_direct as *const () as usize,
                            &[self.activation, meta_ptr, callee.owner, values_ptr],
                        )
                    };
                    self.builder.ins().jump(done, &[slow_owner.into()]);

                    self.builder.switch_to_block(done);
                    self.builder.block_params(done)[0]
                } else {
                    emit_fast_materialize(self)
                }
            } else {
                match kind {
                    ConstructKind::Direct => {
                        let meta = Box::new(DirectInitConstructMeta::new(
                            init.keys.clone().into_boxed_slice(),
                        ));
                        let meta_ptr = self.word(std::ptr::from_ref(&*meta) as usize);
                        self.dependencies.direct_init_construct_caches.push(meta);
                        if staged_slots.len() == 2 {
                            let v0 = staged_slots[0].get(self.builder);
                            let v1 = staged_slots[1].get(self.builder);
                            self.helper(
                                self.signatures.construct_init_2,
                                construct_initialized_direct_2 as *const () as usize,
                                &[
                                    self.activation,
                                    meta_ptr,
                                    callee.owner,
                                    v0.bits,
                                    v0.owner,
                                    v1.bits,
                                    v1.owner,
                                ],
                            )
                        } else {
                            let values_ptr = self.values(staged_slots.len());
                            for (index, slot) in staged_slots.iter().enumerate() {
                                let value = slot.get(self.builder);
                                value.store(self.builder, values_ptr, index);
                            }
                            self.helper(
                                self.signatures.read,
                                construct_initialized_direct as *const () as usize,
                                &[self.activation, meta_ptr, callee.owner, values_ptr],
                            )
                        }
                    }
                    #[cfg(not(feature = "trace"))]
                    ConstructKind::ApplyForward {
                        wrapper,
                        wrapper_code,
                        forward,
                    } => {
                        let values_ptr = self.values(staged_slots.len());
                        for (index, slot) in staged_slots.iter().enumerate() {
                            let value = slot.get(self.builder);
                            value.store(self.builder, values_ptr, index);
                        }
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

        self.invalidate_slot_cache_all();

        // For out-of-line native constructors, verify target availability and
        // machine stack headroom before allocating the receiver object.
        let native_dispatch = match target {
            Call::Native(ctor_fn, ctor_target, callee_materializes, _) => {
                self.dependencies.functions.push(Gc::clone(ctor_fn));
                self.dependencies.targets.push(Rc::clone(ctor_target));
                let entry_slot = if *callee_materializes {
                    self.word(ctor_target.entry_ptr() as usize)
                } else {
                    self.dependencies.pure_targets.push(Rc::clone(ctor_target));
                    self.word(ctor_target.pure_entry_ptr() as usize)
                };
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
                Some((callee_entry, input_ptr, *callee_materializes))
            }
            Call::Inline(..) => None,
            Call::SelfRecursive(_) | Call::NativeVmFrame(..) => {
                unreachable!("constructors cannot self-recurse or require vm frame")
            }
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
        let ctor_exit = (!pure).then(|| {
            let block = self.builder.create_block();
            self.builder.set_cold_block(block);
            CallerExit {
                block,
                shared_virtuals: Vec::new(),
            }
        });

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
                self.slot_cache.clear();
                self.function(
                    ctor_fn,
                    ctor_selected,
                    FrameEntry {
                        input_ptr: None,
                        inputs: &inputs,
                        depth,
                        returns: ctor_returned,
                        callers: inline_callers,
                        caller_exit: ctor_exit.as_ref(),
                        construct_miss: inline_construct_miss,
                        staged_init: None,
                        staged_deferred: None,
                        input_facts: &[],
                        input_types: &input_types,
                        input_virtuals: &[],
                        input_const_objects: &[],
                        input_aliases: &[],
                        return_virtual: None,
                        return_transient: None,
                        is_construct: inline_is_construct,
                    },
                );
                self.known_valid_masks = self.last_return_known_masks.take().unwrap_or_default();
            }
            (Call::Native(..), Some((callee_entry, input_ptr, callee_materializes))) => {
                for (index, value) in inputs.iter().copied().enumerate() {
                    value.store(self.builder, input_ptr, index);
                }
                let prev_active = callee_materializes.then(|| {
                    let cur_depth = frame.current_depth(self.builder);
                    self.push_active_frames(
                        callers,
                        saved.as_ref().expect("materializing construct snapshot"),
                        cur_depth,
                        true,
                    )
                });
                let undefined = self.word(JsValue::undefined().jit_bits() as usize);
                let first_arg = inputs.get(2).map_or(undefined, |value| value.bits);
                let second_arg = inputs.get(3).map_or(undefined, |value| value.bits);
                let result = self.values(1);
                let caller_stack = callers
                    .iter()
                    .map(|s| unsafe { (*s.function).frame_stack() })
                    .sum::<usize>()
                    + frame.function.frame_stack();
                let pre_call_gen = (self.const_mask_cache_addr != 0
                    || !self.captured_slots.is_empty()
                    || !self.captured_batch_vars.is_empty())
                .then(|| {
                    let gen_ptr = self.word(self.const_gen_addr);
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), gen_ptr, 0)
                });
                let saved_remaining = self.subtract_remaining_stack(caller_stack);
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
                self.restore_remaining_stack(saved_remaining);
                self.clobber_after_native_call_full(pre_call_gen);
                if let Some((prev, prev_env)) = prev_active {
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        prev,
                        self.activation,
                        offset_of!(Activation, active_frame) as i32,
                    );
                    if let Some(prev_env) = prev_env {
                        self.builder.ins().store(
                            MemFlags::trusted(),
                            prev_env,
                            self.activation,
                            offset_of!(Activation, active_environments) as i32,
                        );
                    }
                }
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
                    self.finish_exit(ctor_exit.as_ref(), &mut FxHashMap::default());
                }
                self.builder.switch_to_block(complete);
                let value = Pair::load(self.builder, result, 0);
                self.builder
                    .ins()
                    .jump(ctor_returned, &[value.bits.into(), value.owner.into()]);
            }
            _ => unreachable!("mismatched construct dispatch"),
        }
        if let (Some(ctor_exit), Some(saved)) = (ctor_exit.as_ref(), saved.as_ref()) {
            self.emit_caller_exit_block(frame, ctor_exit, saved, frame.caller_exit);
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
                Pair {
                    bits: self.float_bits(value),
                    owner: self.word(0),
                }
            }
            Intrinsic::MathPow => {
                let base = frame.operands[first + 2].get(self.builder);
                let exponent = frame.operands[first + 3].get(self.builder);
                let base_ty = frame.types.operand(op_index, first + 2);
                let exp_ty = frame.types.operand(op_index, first + 3);
                let base = self.number_typed(base, base_ty, miss);
                let const_exp = match exp_ty {
                    KnownType::Const(bits) => {
                        let kind = bits & JsValue::JIT_KIND_MASK;
                        match kind.cmp(&JsValue::JIT_INT32_TAG) {
                            std::cmp::Ordering::Equal => Some(f64::from(bits as i32)),
                            std::cmp::Ordering::Less => Some(f64::from_bits(bits)),
                            std::cmp::Ordering::Greater => None,
                        }
                    }
                    _ => None,
                };
                let value = match const_exp {
                    Some(0.0) => self.builder.ins().f64const(1.0),
                    Some(1.0) => base,
                    Some(2.0) => self.builder.ins().fmul(base, base),
                    Some(3.0) => {
                        let sq = self.builder.ins().fmul(base, base);
                        self.builder.ins().fmul(sq, base)
                    }
                    Some(0.5) => {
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
                    }
                    _ => {
                        let exponent = self.number_typed(exponent, exp_ty, miss);
                        let zero = self.builder.ins().f64const(0.0);
                        let two = self.builder.ins().f64const(2.0);
                        let done_block = self.builder.create_block();
                        self.builder.append_block_param(done_block, types::F64);

                        // Fast path 1: `(+0.0) ** y === +0.0` for every ordered `y > 0`.
                        let base_bits = self.builder.ins().bitcast(WORD, MemFlags::new(), base);
                        let base_is_pos_zero =
                            self.builder.ins().icmp_imm(IntCC::Equal, base_bits, 0);
                        let exp_pos =
                            self.builder
                                .ins()
                                .fcmp(FloatCC::GreaterThan, exponent, zero);
                        let fast_pos_zero = self.builder.ins().band(base_is_pos_zero, exp_pos);
                        let check_exp = self.builder.create_block();
                        self.builder.ins().brif(
                            fast_pos_zero,
                            done_block,
                            &[zero.into()],
                            check_exp,
                            &[],
                        );

                        // Fast path 2: `x ** 2 === x * x`.
                        self.builder.switch_to_block(check_exp);
                        let is_two = self.builder.ins().fcmp(FloatCC::Equal, exponent, two);
                        let sq_block = self.builder.create_block();
                        let check_int = self.builder.create_block();
                        self.builder
                            .ins()
                            .brif(is_two, sq_block, &[], check_int, &[]);

                        self.builder.switch_to_block(sq_block);
                        let squared = self.builder.ins().fmul(base, base);
                        self.builder.ins().jump(done_block, &[squared.into()]);

                        // Fast path 3: positive integer exponents in 1..=65536 via
                        // exponentiation by squaring (at most 16 iterations).
                        self.builder.switch_to_block(check_int);
                        let one = self.builder.ins().f64const(1.0);
                        let max_fast = self.builder.ins().f64const(65536.0);
                        let trunc_exp = self.builder.ins().trunc(exponent);
                        let is_int = self.builder.ins().fcmp(FloatCC::Equal, trunc_exp, exponent);
                        let ge_one =
                            self.builder
                                .ins()
                                .fcmp(FloatCC::GreaterThanOrEqual, exponent, one);
                        let le_max =
                            self.builder
                                .ins()
                                .fcmp(FloatCC::LessThanOrEqual, exponent, max_fast);
                        let in_range = self.builder.ins().band(ge_one, le_max);
                        let is_fast_int = self.builder.ins().band(is_int, in_range);
                        let int_pow_entry = self.builder.create_block();
                        let slow_block = self.builder.create_block();
                        self.builder.set_cold_block(slow_block);
                        self.builder
                            .ins()
                            .brif(is_fast_int, int_pow_entry, &[], slow_block, &[]);

                        self.builder.switch_to_block(int_pow_entry);
                        let n_init = self.builder.ins().fcvt_to_uint_sat(types::I32, exponent);
                        let loop_head = self.builder.create_block();
                        self.builder.append_block_param(loop_head, types::F64);
                        self.builder.append_block_param(loop_head, types::F64);
                        self.builder.append_block_param(loop_head, types::I32);
                        self.builder.ins().jump(
                            loop_head,
                            &[one.into(), base.into(), n_init.into()],
                        );

                        self.builder.switch_to_block(loop_head);
                        let acc = self.builder.block_params(loop_head)[0];
                        let cur = self.builder.block_params(loop_head)[1];
                        let n = self.builder.block_params(loop_head)[2];
                        let odd_bit = self.builder.ins().band_imm(n, 1);
                        let is_odd = self.builder.ins().icmp_imm(IntCC::NotEqual, odd_bit, 0);
                        let acc_mul = self.builder.ins().fmul(acc, cur);
                        let next_acc = self.builder.ins().select(is_odd, acc_mul, acc);
                        let next_n = self.builder.ins().ushr_imm(n, 1);
                        let cont = self.builder.create_block();
                        self.builder.ins().brif(
                            next_n,
                            cont,
                            &[],
                            done_block,
                            &[next_acc.into()],
                        );

                        self.builder.switch_to_block(cont);
                        let next_cur = self.builder.ins().fmul(cur, cur);
                        self.builder.ins().jump(
                            loop_head,
                            &[next_acc.into(), next_cur.into(), next_n.into()],
                        );

                        self.builder.switch_to_block(slow_block);
                        let slow_val = self.helper(
                            self.signatures.math_pow,
                            math_pow as *const () as usize,
                            &[base, exponent],
                        );
                        self.builder.ins().jump(done_block, &[slow_val.into()]);
                        self.builder.switch_to_block(done_block);
                        self.builder.block_params(done_block)[0]
                    }
                };
                self.number_value(value)
            }
            Intrinsic::ArrayPush => {
                let receiver = frame.operands[first].get(self.builder);
                let argument = frame.operands[first + 2].get(self.builder);
                let receiver_ty = frame.types.operand(op_index, first);
                let arg_ty = frame.types.operand(op_index, first + 2);
                let meta = Box::new(ArrayProtoMeta::new(&frame.function.realm));
                let fast_ptrs = meta.inline_fast_ptrs();
                let meta_addr = std::ptr::from_ref(&*meta) as usize;
                self.dependencies.array_proto_metas.push(meta);
                let out = self.emit_array_push(
                    receiver,
                    receiver_ty,
                    argument,
                    arg_ty,
                    fast_ptrs,
                    meta_addr,
                    miss,
                );
                self.slot_cache_mutated.record_index_or_length();
                self.slot_cache_allocated = true;
                self.slot_cache.retain(|_, entry| {
                    entry.kind == SlotCacheKind::Rooted && !entry.is_index_or_length
                });
                out
            }
            Intrinsic::ArrayPop => {
                let receiver = frame.operands[first].get(self.builder);
                let receiver_ty = frame.types.operand(op_index, first);
                let array_shape_addr = frame
                    .function
                    .realm
                    .intrinsics()
                    .templates()
                    .array()
                    .shape()
                    .to_addr_usize();
                let out = self.emit_array_pop(receiver, receiver_ty, array_shape_addr, miss);
                self.slot_cache_mutated.record_index_or_length();
                self.slot_cache_allocated = true;
                self.slot_cache.retain(|_, entry| {
                    entry.kind == SlotCacheKind::Rooted && !entry.is_index_or_length
                });
                out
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
                self.invalidate_slot_cache_gc();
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
                self.invalidate_slot_cache_gc();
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
                if kind == Intrinsic::Sqrt {
                    Pair {
                        bits: self.float_bits(value),
                        owner: self.word(0),
                    }
                } else {
                    self.number_value(value)
                }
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
            caller_exit,
            ..
        } = entry;
        let depth = self.builder.ins().iadd_imm(caller_depth, 1);
        if !matches!(target, Call::Inline(..)) {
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
        }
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
            Call::Native(function, target, callee_materializes, shape_target) => {
                self.dependencies.functions.push(Gc::clone(function));
                self.dependencies.targets.push(Rc::clone(target));
                let (entry_slot, clobber) = if let Some(st) = shape_target {
                    self.dependencies.shape_targets.push(Rc::clone(st));
                    (
                        self.word(st.entry_ptr() as usize),
                        CallClobber::TargetShapePreserving(st.as_ref()),
                    )
                } else if *callee_materializes {
                    (self.word(target.entry_ptr() as usize), CallClobber::Full)
                } else {
                    self.dependencies.pure_targets.push(Rc::clone(target));
                    (
                        self.word(target.pure_entry_ptr() as usize),
                        CallClobber::Full,
                    )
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
                    clobber,
                    inputs,
                    caller_depth,
                    depth,
                    returns,
                    saved,
                    callers,
                    caller_exit,
                    miss,
                );
            }
            Call::SelfRecursive(function) => {
                self.dependencies.functions.push(Gc::clone(function));
                let clobber = if !self.self_materializes && self.self_preserves_shapes {
                    CallClobber::SelfShapePreserving
                } else {
                    CallClobber::Full
                };
                self.emit_native_call(
                    None,
                    self.self_materializes,
                    true,
                    clobber,
                    inputs,
                    caller_depth,
                    depth,
                    returns,
                    saved,
                    callers,
                    caller_exit,
                    miss,
                );
            }
            Call::NativeVmFrame(function, target) => {
                self.dependencies.functions.push(Gc::clone(function));
                self.dependencies.targets.push(Rc::clone(target));
                let entry_slot = self.word(target.entry_ptr() as usize);
                let callee_entry =
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), entry_slot, 0);
                self.require_nonzero(callee_entry, miss);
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
                let (prev, prev_env) = self.push_active_frames(callers, saved, caller_depth, false);
                let object_base = self.root_count::<true>();
                let owned_base = self.root_count::<false>();
                let result = self.values(1);
                let argc_word = self.word(inputs.len().saturating_sub(2));
                self.event(1);
                let pre_call_gen = (self.const_mask_cache_addr != 0
                    || !self.captured_slots.is_empty()
                    || !self.captured_batch_vars.is_empty())
                .then(|| {
                    let gen_ptr = self.word(self.const_gen_addr);
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), gen_ptr, 0)
                });
                let helper = self.word(runtime::call_native_vm_frame as *const () as usize);
                let caller_stack = callers
                    .iter()
                    .map(|s| unsafe { (*s.function).frame_stack() })
                    .sum::<usize>()
                    + unsafe { (*saved.function).frame_stack() };
                let saved_remaining = self.subtract_remaining_stack(caller_stack);
                let call = self.builder.ins().call_indirect(
                    self.signatures.call_native_vm_frame,
                    helper,
                    &[
                        self.activation,
                        input_ptr,
                        argc_word,
                        callee_entry,
                        depth,
                        result,
                    ],
                );
                self.restore_remaining_stack(saved_remaining);
                self.builder.ins().store(
                    MemFlags::trusted(),
                    prev,
                    self.activation,
                    offset_of!(Activation, active_frame) as i32,
                );
                if let Some(prev_env) = prev_env {
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        prev_env,
                        self.activation,
                        offset_of!(Activation, active_environments) as i32,
                    );
                }
                let status = self.builder.inst_results(call)[0];
                let ok = self.builder.ins().icmp_imm(IntCC::Equal, status, 1);
                let complete = self.builder.create_block();
                let not_ok = self.builder.create_block();
                self.builder.set_cold_block(not_ok);
                self.builder.ins().brif(ok, complete, &[], not_ok, &[]);

                self.builder.switch_to_block(not_ok);
                let zero_side_effects = self.builder.ins().icmp_imm(IntCC::Equal, status, 2);
                let failed = self.builder.create_block();
                self.builder.set_cold_block(failed);
                self.builder
                    .ins()
                    .brif(zero_side_effects, miss, &[], failed, &[]);

                self.builder.switch_to_block(failed);
                self.finish_exit(caller_exit, &mut FxHashMap::default());

                self.builder.switch_to_block(complete);
                self.clobber_after_native_call_full(pre_call_gen);
                let value = Pair::load(self.builder, result, 0);
                let value = self.release_call_roots(value, object_base, owned_base);
                self.builder
                    .ins()
                    .jump(returns, &[value.bits.into(), value.owner.into()]);
            }
        }
    }

    fn push_active_frames(
        &mut self,
        callers: &[&Snapshot],
        saved: &Snapshot,
        caller_depth: Value,
        child_is_construct: bool,
    ) -> (Value, Option<Value>) {
        let prev = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.activation,
            offset_of!(Activation, active_frame) as i32,
        );
        let zero = self.word(0);
        let mut prev_env = None;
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
                            SnapshotValue::Virtual(_) | SnapshotValue::VirtualArguments(..) => {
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
            let env_ptr = if index == 0 && unsafe { &*snapshot.function }.plan.needs_vm_frame {
                let loaded = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    self.activation,
                    offset_of!(Activation, active_environments) as i32,
                );
                self.builder.ins().store(
                    MemFlags::trusted(),
                    zero,
                    self.activation,
                    offset_of!(Activation, active_environments) as i32,
                );
                prev_env = Some(loaded);
                loaded
            } else {
                zero
            };
            for (offset, value) in [
                (offset_of!(ActiveFrame, parent), current),
                (offset_of!(ActiveFrame, function), function),
                (offset_of!(ActiveFrame, inputs), frame_inputs),
                (offset_of!(ActiveFrame, pc), pc),
                (offset_of!(ActiveFrame, depth), frame_depth),
                (offset_of!(ActiveFrame, environments), env_ptr),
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
            let is_construct = self
                .builder
                .ins()
                .iconst(types::I8, i64::from(snapshot.is_construct));
            self.builder.ins().store(
                MemFlags::trusted(),
                is_construct,
                record,
                offset_of!(ActiveFrame, is_construct) as i32,
            );
            let child_construct = self.builder.ins().iconst(
                types::I8,
                i64::from(child_is_construct && index == callers.len()),
            );
            self.builder.ins().store(
                MemFlags::trusted(),
                child_construct,
                record,
                offset_of!(ActiveFrame, child_is_construct) as i32,
            );
            current = record;
        }
        self.builder.ins().store(
            MemFlags::trusted(),
            current,
            self.activation,
            offset_of!(Activation, active_frame) as i32,
        );
        (prev, prev_env)
    }

    fn subtract_remaining_stack(&mut self, amount: usize) -> Value {
        let saved = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            self.activation,
            offset_of!(Activation, remaining_stack) as i32,
        );
        let reduced = self.builder.ins().iadd_imm(saved, -(amount as i64));
        self.builder.ins().store(
            MemFlags::trusted(),
            reduced,
            self.activation,
            offset_of!(Activation, remaining_stack) as i32,
        );
        saved
    }

    fn restore_remaining_stack(&mut self, saved: Value) {
        self.builder.ins().store(
            MemFlags::trusted(),
            saved,
            self.activation,
            offset_of!(Activation, remaining_stack) as i32,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_native_call(
        &mut self,
        indirect_entry: Option<Value>,
        push_active_frame: bool,
        reclaim_roots: bool,
        clobber: CallClobber<'_>,
        inputs: &[Pair],
        caller_depth: Value,
        depth: Value,
        returns: Block,
        saved: &Snapshot,
        callers: &[&Snapshot],
        caller_exit: Option<&CallerExit>,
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
        let prev_active =
            push_active_frame.then(|| self.push_active_frames(callers, saved, caller_depth, false));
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
        if indirect_entry.is_none() {
            self.flush_const_mask_cache();
        }
        let pre_call_gen = (matches!(clobber, CallClobber::Full)
            && (self.const_mask_cache_addr != 0
                || !self.captured_slots.is_empty()
                || !self.captured_batch_vars.is_empty()))
        .then(|| {
            let gen_ptr = self.word(self.const_gen_addr);
            self.builder
                .ins()
                .load(WORD, MemFlags::trusted(), gen_ptr, 0)
        });
        let caller_stack = callers
            .iter()
            .map(|s| unsafe { (*s.function).frame_stack() })
            .sum::<usize>()
            + unsafe { (*saved.function).frame_stack() };
        let saved_remaining = self.subtract_remaining_stack(caller_stack);
        let call = if let Some(address) = indirect_entry {
            self.builder
                .ins()
                .call_indirect(self.signatures.call, address, &args)
        } else {
            let func_ref = self.self_func.expect("predeclared self-recursive FuncRef");
            self.builder.ins().call(func_ref, &args)
        };
        self.restore_remaining_stack(saved_remaining);
        match clobber {
            CallClobber::Full => {
                self.clobber_after_native_call_full(pre_call_gen);
                self.last_return_known_masks = None;
                self.slot_cache_mutated.record_all();
                self.slot_cache_allocated = true;
            }
            CallClobber::SelfShapePreserving => {
                self.clobber_array_proto_clean();
                let written = self.self_written_globals.clone();
                self.clobber_written_globals(&written);
                let written_props = self.self_written_properties.clone();
                if !written_props.is_empty() {
                    self.clobber_shared_global_values();
                    if written_props.contains(&PROTOTYPE) {
                        self.clobber_local_instanceof_valid();
                    }
                    self.clobber_local_inherited_values_for(&written_props);
                }
                self.refresh_captured_batch_after_call();
                self.last_return_known_masks = Some(self.known_valid_masks);
                if written.is_empty() {
                    self.slot_cache_mutated
                        .record_written_properties(&written_props);
                } else {
                    self.slot_cache_mutated.record_all();
                }
                self.slot_cache_allocated = true;
            }
            CallClobber::TargetShapePreserving(shape_target) => {
                self.clobber_written_globals(&shape_target.written_globals);
                if !shape_target.written_properties.is_empty() {
                    self.clobber_shared_global_values();
                    if shape_target.written_properties.contains(&PROTOTYPE) {
                        self.clobber_local_instanceof_valid();
                    }
                    self.clobber_local_inherited_values_for(&shape_target.written_properties);
                }
                self.refresh_captured_batch_after_call();
                self.last_return_known_masks = Some(self.known_valid_masks);
                if shape_target.written_globals.is_empty() {
                    self.slot_cache_mutated
                        .record_written_properties(&shape_target.written_properties);
                } else {
                    self.slot_cache_mutated.record_all();
                }
                self.slot_cache_allocated = true;
            }
        }
        if let Some((prev, prev_env)) = prev_active {
            self.builder.ins().store(
                MemFlags::trusted(),
                prev,
                self.activation,
                offset_of!(Activation, active_frame) as i32,
            );
            if let Some(prev_env) = prev_env {
                self.builder.ins().store(
                    MemFlags::trusted(),
                    prev_env,
                    self.activation,
                    offset_of!(Activation, active_environments) as i32,
                );
            }
        }
        let status = self.builder.inst_results(call)[0];
        let failed = self.builder.create_block();
        self.builder.set_cold_block(failed);
        let complete = self.builder.create_block();
        self.builder.ins().brif(status, complete, &[], failed, &[]);
        self.builder.switch_to_block(failed);
        self.finish_exit(caller_exit, &mut FxHashMap::default());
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
        const OBJECT_THRESHOLD: i64 = 256;
        const OWNED_THRESHOLD: i64 = 512;
        const OWNED_MIN_BATCH: i64 = 16;
        const OWNED_URGENT_THRESHOLD: i64 = 1536;
        const _: () = assert!((OBJECT_THRESHOLD as usize).is_power_of_two());
        const _: () = assert!(OWNED_THRESHOLD == OBJECT_THRESHOLD * 2);

        let object_count = self.root_count::<true>();
        let owned_count = self.root_count::<false>();
        // Fast check: `object_count >= 256 || owned_count >= 512`.
        let owned_shifted = self.builder.ins().ushr_imm(owned_count, 1);
        let max_count = self.builder.ins().bor(object_count, owned_shifted);
        let any_high = self
            .builder
            .ins()
            .band_imm(max_count, !(OBJECT_THRESHOLD - 1));
        let done = self.builder.create_block();
        self.builder.append_block_param(done, WORD);
        let check_reclaim = self.builder.create_block();
        self.builder.set_cold_block(check_reclaim);
        self.builder
            .ins()
            .brif(any_high, check_reclaim, &[], done, &[value.owner.into()]);

        self.builder.switch_to_block(check_reclaim);
        let obj_high = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            object_count,
            OBJECT_THRESHOLD,
        );
        let obj_grew =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, object_count, object_base);
        let should_reclaim_objects = self.builder.ins().band(obj_high, obj_grew);
        let after_objects = self.builder.create_block();
        self.builder.set_cold_block(after_objects);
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

        // `owned_roots` holds only non-GC `JsString`/`BigInt`/`Symbol` values
        // (never traced by GC). Batch C-ABI reclamation to avoid calling
        // `release_call_roots` to drop 1-2 strings per recursive return.
        let owned_high = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            owned_count,
            OWNED_THRESHOLD,
        );
        let owned_grew =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, owned_count, owned_base);
        let owned_delta = self.builder.ins().isub(owned_count, owned_base);
        let owned_batch = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            owned_delta,
            OWNED_MIN_BATCH,
        );
        let owned_urgent = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            owned_count,
            OWNED_URGENT_THRESHOLD,
        );
        let owned_want = self.builder.ins().bor(owned_batch, owned_urgent);
        let owned_high_grew = self.builder.ins().band(owned_high, owned_grew);
        let should_reclaim_owned = self.builder.ins().band(owned_high_grew, owned_want);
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
        // Fast-skip when the callee pushed exactly one owned root and returned
        // it (`owned_count == owned_base + 1 && owner == &roots.slots[owned_base]`):
        // `release_call_roots` would be a complete no-op.
        let owned_plus_one = self.builder.ins().iadd_imm(owned_base, 1);
        let single_root = self
            .builder
            .ins()
            .icmp(IntCC::Equal, owned_count, owned_plus_one);
        let first_owned = self.root_slot::<false>(owned_base);
        let is_first_owner = self.builder.ins().icmp(IntCC::Equal, owner, first_owned);
        let noop_reclaim = self.builder.ins().band(single_root, is_first_owner);
        let call_reclaim = self.builder.create_block();
        self.builder.set_cold_block(call_reclaim);
        self.builder
            .ins()
            .brif(noop_reclaim, done, &[owner.into()], call_reclaim, &[]);

        self.builder.switch_to_block(call_reclaim);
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
        let passed = self.create_block();
        self.builder.ins().brif(failed, miss, &[], passed, &[]);
        self.builder.switch_to_block(passed);
    }

    fn require_nonzero(&mut self, value: Value, miss: Block) {
        let failed = self.builder.ins().icmp_imm(IntCC::Equal, value, 0);
        self.check(failed, miss);
    }

    #[allow(clippy::too_many_arguments)]
    fn load_const_property(
        &mut self,
        function: &Gc<Function>,
        pc: u32,
        index: usize,
        receiver: Pair,
        const_obj: &JsObject,
        access: GlobalSlot,
        const_val: ConstSlotValue,
        method: Option<&MethodDispatch<'_>>,
        miss: Block,
    ) -> (Pair, Option<JsObject>) {
        let speculate_ic = (method.is_some() || self.allow_speculate_ic)
            && !self
                .ic_fallback_sites
                .contains(&(function.code().debug_id, pc));
        let obj_addr = access.object;
        let slot_idx = access.field.index;
        if self.pinned_const_objects.insert(obj_addr) {
            self.dependencies
                .global_values
                .push(Box::new(JsValue::from(const_obj.clone())));
        }
        let (expected_bits, owner_ptr, next_const_obj, method_index) = match const_val {
            ConstSlotValue::Primitive(bits) => (bits, 0, None, None),
            ConstSlotValue::Snapshot(snapshot) => {
                let bits = snapshot.jit_bits();
                let owner = std::ptr::from_ref(&*snapshot) as usize;
                let next_obj = snapshot.as_object();
                let m_idx = method.and_then(|method| {
                    method.targets.iter().enumerate().find_map(|(idx, target)| {
                        let matches_key =
                            runtime::Key::from_value(&snapshot, target.function().key.arguments)
                                == Some(target.function().key);
                        let elided_ok = method
                            .elided
                            .get(idx)
                            .copied()
                            .flatten()
                            .is_none_or(|(elided_bits, _)| elided_bits == bits);
                        (matches_key && elided_ok).then_some(idx)
                    })
                });
                self.dependencies.global_values.push(snapshot);
                (bits, owner, next_obj, m_idx)
            }
        };
        let hkey = holder_key(obj_addr, &access.field, 0);
        let const_bit = self.const_global_bit(hkey, slot_idx);
        if let Some((_, bit_mask)) = const_bit
            && (self.known_valid_masks.const_global & bit_mask) != 0
        {
            if let Some(method) = method {
                if let Some(idx) = method_index {
                    let selector = self.word(idx + 1);
                    self.builder.def_var(method.selector, selector);
                    self.event(7);
                    method.all_paths_selected.set(true);
                } else {
                    let no_target = self.word(0);
                    self.builder.def_var(method.selector, no_target);
                    method.all_paths_selected.set(false);
                }
                method.verified_ordinary_writes.set(false);
            }
            return (
                Pair {
                    bits: self.word(expected_bits as usize),
                    owner: self.word(owner_ptr),
                },
                next_const_obj,
            );
        }
        let cached = if const_bit.is_none() {
            self.global_values.get(&(hkey, slot_idx)).copied()
        } else {
            None
        };
        let done = self.builder.create_block();
        if let Some((mask_var, bit_mask)) = const_bit {
            let miss_cache = self.builder.create_block();
            self.builder.set_cold_block(miss_cache);
            let cur_mask = self.builder.use_var(mask_var);
            let valid = self.builder.ins().band_imm(cur_mask, bit_mask as i64);
            self.builder.ins().brif(valid, done, &[], miss_cache, &[]);
            self.builder.switch_to_block(miss_cache);
        } else if let Some(cached) = cached {
            let miss_cache = self.builder.create_block();
            self.builder.set_cold_block(miss_cache);
            let valid = self.builder.use_var(cached.valid);
            self.builder.ins().brif(valid, done, &[], miss_cache, &[]);
            self.builder.switch_to_block(miss_cache);
        }
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let mutated = self.builder.create_block();
        self.builder.set_cold_block(mutated);
        let slot = if const_bit.is_some() {
            fixed_named_slot_cold(self.builder, fallback, obj_addr, &access.field)
        } else {
            let holder = self.holder(obj_addr, &access.field);
            fixed_named_slot_cached(
                self.builder,
                fallback,
                obj_addr,
                &access.field,
                Some(StorageCache {
                    variable: holder,
                    nonzero: &mut self.nonzero,
                    dirty: None,
                }),
            )
        };
        self.dependencies.global_slots.push(access.field);
        self.dependencies.const_globals.push((obj_addr, slot_idx));
        self.event(8);
        let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
        let changed = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, bits, expected_bits as i64);
        let ok = self.builder.create_block();
        if const_bit.is_some() || cached.is_some() {
            self.builder.set_cold_block(ok);
        }
        self.builder.ins().brif(changed, mutated, &[], ok, &[]);

        self.builder.switch_to_block(fallback);
        if speculate_ic {
            self.emit_ic_deopt(function, pc, method.is_some(), miss);
        } else {
            let prev_cold = std::mem::replace(&mut self.cold, true);
            let slow_val = self.load(
                function, None, index, receiver, false, None, None, false, false, miss,
            );
            self.cold = prev_cold;
            let slow_changed =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, slow_val.bits, expected_bits as i64);
            self.builder
                .ins()
                .brif(slow_changed, mutated, &[], done, &[]);
        }

        self.builder.switch_to_block(mutated);
        let obj_val = self.word(obj_addr);
        let idx_val = self.word(slot_idx as usize);
        self.builder.ins().store(
            MemFlags::trusted(),
            obj_val,
            self.activation,
            offset_of!(Activation, mutated_global_object) as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            idx_val,
            self.activation,
            offset_of!(Activation, mutated_global_index) as i32,
        );
        self.builder.ins().jump(miss, &[]);

        self.builder.switch_to_block(ok);
        if let Some((mask_var, bit_mask)) = const_bit {
            let cur_mask = self.builder.use_var(mask_var);
            let next_mask = self.builder.ins().bor_imm(cur_mask, bit_mask as i64);
            self.builder.def_var(mask_var, next_mask);
            self.mark_const_mask_dirty();
        } else if let Some(cached) = cached {
            let one = self.word(1);
            let bits_const = self.word(expected_bits as usize);
            let owner_const = self.word(owner_ptr);
            self.builder.def_var(cached.valid, one);
            self.builder.def_var(cached.bits, bits_const);
            self.builder.def_var(cached.owner, owner_const);
        }
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
        if speculate_ic && let Some((_, bit_mask)) = const_bit {
            self.known_valid_masks.const_global |= bit_mask;
        }
        if let Some(method) = method {
            if let Some(idx) = method_index {
                let selector = self.word(idx + 1);
                self.builder.def_var(method.selector, selector);
                self.event(7);
                method.all_paths_selected.set(true);
            } else {
                let no_target = self.word(0);
                self.builder.def_var(method.selector, no_target);
                method.all_paths_selected.set(false);
            }
            method.verified_ordinary_writes.set(false);
        }
        (
            Pair {
                bits: self.word(expected_bits as usize),
                owner: self.word(owner_ptr),
            },
            next_const_obj,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        &mut self,
        function: &Gc<Function>,
        pc: Option<u32>,
        index: usize,
        receiver: Pair,
        known_object: bool,
        method: Option<&MethodDispatch<'_>>,
        facts: Option<ReceiverFacts>,
        transient: bool,
        transient_shared: bool,
        miss: Block,
    ) -> Pair {
        if let Some(method) = method {
            let no_target = self.word(0);
            self.builder.def_var(method.selector, no_target);
        }
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let joined = self.create_block();
        self.builder.append_block_param(joined, WORD);
        self.builder.append_block_param(joined, WORD);
        let ic = &function.code().ic[index];
        let cache = ic.native_own_slot();
        let inherited = ic.native_inherited_slots();
        let slots = self.create_block();
        self.builder.append_block_param(slots, WORD);
        let own_slots = if transient_shared && !transient {
            let block = self.create_block();
            self.builder.append_block_param(block, WORD);
            block
        } else {
            slots
        };
        let own = ic.native_own_snapshots();
        let has_ic_snapshot = !own.is_empty() || !inherited.is_empty();
        let inherited_ready = !inherited.is_empty() || !ic.has_observed_inherited();
        let allow_ic_retry = method.is_some();
        let speculate_ic = (method.is_some()
            || (self.allow_speculate_ic
                && (own.len() + inherited.len() == 1
                    || (!own.is_empty() && !own.is_full() && inherited.is_empty())
                    || (!inherited.is_empty() && !inherited.is_full() && own.is_empty()))))
            && pc.is_some_and(|pc| {
                has_ic_snapshot
                    && !ic.megamorphic.get()
                    && inherited_ready
                    && !self
                        .ic_fallback_sites
                        .contains(&(function.code().debug_id, pc))
            });
        let string_proto = (!known_object && !speculate_ic)
            .then(|| function.string_prototype_slot(index))
            .flatten();
        let has_string_proto = string_proto.is_some();
        if let Some((proto_slot, snapshot)) = string_proto {
            let kind = self.kind(receiver.bits);
            let is_string =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, kind, JsValue::JIT_STRING_TAG as i64);
            let string_hit = self.create_block();
            let string_cold = has_ic_snapshot;
            if string_cold {
                self.builder.set_cold_block(string_hit);
            }
            let object_path = self.create_block();
            self.builder
                .ins()
                .brif(is_string, string_hit, &[], object_path, &[]);
            self.builder.switch_to_block(string_hit);
            let slot = if string_cold {
                fixed_named_slot_cold(self.builder, fallback, proto_slot.object, &proto_slot.field)
            } else {
                let holder = self.holder(proto_slot.object, &proto_slot.field);
                fixed_named_slot_cached(
                    self.builder,
                    fallback,
                    proto_slot.object,
                    &proto_slot.field,
                    Some(StorageCache {
                        variable: holder,
                        nonzero: &mut self.nonzero,
                        dirty: None,
                    }),
                )
            };
            self.dependencies.global_slots.push(proto_slot.field);
            self.event(6);
            if let Some(snapshot) = snapshot {
                let expected_bits = snapshot.jit_bits();
                let owner_ptr = std::ptr::from_ref(&*snapshot) as usize;
                self.dependencies.global_values.push(snapshot);
                let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let changed =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, bits, expected_bits as i64);
                let replaced = self.builder.create_block();
                self.builder.set_cold_block(replaced);
                let owner = self.word(owner_ptr);
                self.builder.ins().brif(
                    changed,
                    replaced,
                    &[],
                    joined,
                    &[bits.into(), owner.into()],
                );
                self.builder.switch_to_block(replaced);
            }
            self.builder.ins().jump(slots, &[slot.into()]);
            self.builder.switch_to_block(object_path);
        }
        let method_all_selected = method.is_some_and(|method| {
            speculate_ic
                && own.is_empty()
                && !inherited.is_empty()
                && !has_string_proto
                && inherited.iter().all(|entry| {
                    method.targets.iter().any(|target| {
                        runtime::Key::from_value(&entry.value, target.function().key.arguments)
                            == Some(target.function().key)
                    })
                })
        });
        let mono_shape = if speculate_ic && !has_string_proto {
            if own.len() == 1 && inherited.is_empty() {
                Some(own[0].shape())
            } else if inherited.len() == 1 && own.is_empty() {
                Some(inherited[0].receiver_shape())
            } else {
                None
            }
        } else {
            None
        };
        let ordinary_writes = facts.is_some_and(|f| f.write_shape.is_some())
            && speculate_ic
            && !has_string_proto;
        let use_inherited_cache = !speculate_ic
            && (!inherited.is_empty() || ic.has_observed_inherited() || method.is_some());
        let try_inherited_cache = use_inherited_cache.then(|| {
            let block = self.builder.create_block();
            self.builder.set_cold_block(block);
            block
        });
        let inherited_miss = try_inherited_cache.unwrap_or(fallback);
        let unique_cache = (own.is_empty() && inherited.is_empty()).then(|| {
            let cache = Box::new(UniqueOwnCache::default());
            let cache_ptr = std::ptr::from_ref(&*cache) as usize;
            let slot_ptr = cache.slot_ptr() as usize;
            self.dependencies.unique_own_caches.push(cache);
            let block = self.create_block();
            (cache_ptr, slot_ptr, block)
        });
        let check_tag = unique_cache.is_some();
        let receiver_miss = unique_cache.map_or(fallback, |(_, _, block)| block);
        let inherited_only = own.is_empty() && !inherited.is_empty();
        let (shape, prepared_opt) = if inherited_only {
            (
                self.read_receiver_shape(
                    receiver_miss,
                    receiver.bits,
                    facts,
                    ordinary_writes,
                    known_object,
                    check_tag,
                ),
                None,
            )
        } else {
            let prepared = self.read_receiver(
                receiver_miss,
                receiver.bits,
                facts,
                ordinary_writes,
                known_object,
                check_tag,
            );
            (prepared.shape, Some(prepared))
        };
        let mut single_inherited_bit = None;
        for entry in &inherited {
            let hit = self.create_block();
            let other = self.create_block();
            let matches =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, shape, entry.receiver_shape() as i64);
            self.builder.ins().brif(matches, hit, &[], other, &[]);
            self.builder.switch_to_block(hit);
            let method_index = method.and_then(|method| {
                method.targets.iter().position(|target| {
                    runtime::Key::from_value(&entry.value, target.function().key.arguments)
                        == Some(target.function().key)
                })
            });
            let entry_bits = entry.value_bits();
            let entry_owning =
                (entry_bits & JsValue::JIT_KIND_MASK) >= JsValue::JIT_FIRST_POINTER_TAG;
            let elide_callee = method
                .is_some_and(|m| method_index.is_some_and(|idx| m.elided_target(idx, entry_bits)));
            let cached_bit = if method_index.is_some() || entry_owning {
                let chain = entry
                    .chain_cell
                    .as_ref()
                    .map_or(0, |cell| cell.valid_ptr() as usize);
                let hkey = holder_key(entry.prototype, &entry.field, chain);
                self.inherited_values
                    .get(&(hkey, entry.field.index, entry_bits))
                    .copied()
            } else {
                None
            };
            if let (Some(mask_var), Some(bit_mask)) = (self.inherited_valid_mask, cached_bit) {
                if (self.known_valid_masks.inherited & bit_mask) != 0 {
                    if let (Some(method), Some(index)) = (method, method_index) {
                        let selector = self.word(index + 1);
                        self.builder.def_var(method.selector, selector);
                        self.event(7);
                    }
                    if elide_callee {
                        let zero = self.word(0);
                        self.builder.ins().jump(joined, &[zero.into(), zero.into()]);
                    } else {
                        let expected = self.word(entry_bits as usize);
                        let owner = if entry_owning {
                            self.word(std::ptr::from_ref(&*entry.value) as usize)
                        } else {
                            self.word(0)
                        };
                        self.builder
                            .ins()
                            .jump(joined, &[expected.into(), owner.into()]);
                    }
                } else {
                    if inherited_only
                        && inherited.len() == 1
                        && speculate_ic
                        && !has_string_proto
                        && method_all_selected
                    {
                        single_inherited_bit = Some(bit_mask);
                    }
                    let verified = self.create_block();
                    let verify = self.builder.create_block();
                    self.builder.set_cold_block(verify);
                    let mask = self.builder.use_var(mask_var);
                    let valid = self.builder.ins().band_imm(mask, bit_mask as i64);
                    self.builder.ins().brif(valid, verified, &[], verify, &[]);

                    self.builder.switch_to_block(verify);
                    let slot = inherited_slot_cold(self.builder, inherited_miss, entry);
                    self.event(6);
                    let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                    let changed =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::NotEqual, bits, entry_bits as i64);
                    let replaced = self.builder.create_block();
                    self.builder.set_cold_block(replaced);
                    let ok = self.builder.create_block();
                    self.builder.set_cold_block(ok);
                    self.builder.ins().brif(changed, replaced, &[], ok, &[]);
                    self.builder.switch_to_block(ok);
                    let cur_mask = self.builder.use_var(mask_var);
                    let updated_mask = self.builder.ins().bor_imm(cur_mask, bit_mask as i64);
                    self.builder.def_var(mask_var, updated_mask);
                    self.mark_const_mask_dirty();
                    self.builder.ins().jump(verified, &[]);

                    self.builder.switch_to_block(replaced);
                    if method_all_selected {
                        self.builder.ins().jump(fallback, &[]);
                    } else {
                        self.builder.ins().jump(slots, &[slot.into()]);
                    }

                    self.builder.switch_to_block(verified);
                    if let (Some(method), Some(index)) = (method, method_index) {
                        let selector = self.word(index + 1);
                        self.builder.def_var(method.selector, selector);
                        self.event(7);
                    }
                    if elide_callee {
                        let zero = self.word(0);
                        self.builder.ins().jump(joined, &[zero.into(), zero.into()]);
                    } else {
                        let expected = self.word(entry_bits as usize);
                        let owner = if entry_owning {
                            self.word(std::ptr::from_ref(&*entry.value) as usize)
                        } else {
                            self.word(0)
                        };
                        self.builder
                            .ins()
                            .jump(joined, &[expected.into(), owner.into()]);
                    }
                }
            } else {
                let holder = self.inherited_holder(entry);
                let slot = inherited_slot_cached(
                    self.builder,
                    inherited_miss,
                    entry,
                    Some(StorageCache {
                        variable: holder,
                        nonzero: &mut self.nonzero,
                        dirty: None,
                    }),
                );
                self.event(6);
                if method_index.is_some() || entry_owning {
                    // Shapes fix the location of the property, while this guard
                    // verifies its value. Using the GC-rooted snapshot skips
                    // pushing the object into `Activation.objects`.
                    let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                    let changed =
                        self.builder
                            .ins()
                            .icmp_imm(IntCC::NotEqual, bits, entry_bits as i64);
                    let replaced = self.builder.create_block();
                    self.builder.set_cold_block(replaced);
                    self.check(changed, replaced);
                    if let (Some(method), Some(index)) = (method, method_index) {
                        let selector = self.word(index + 1);
                        self.builder.def_var(method.selector, selector);
                        self.event(7);
                    }
                    if elide_callee {
                        let zero = self.word(0);
                        self.builder.ins().jump(joined, &[zero.into(), zero.into()]);
                    } else {
                        let owner = if entry_owning {
                            self.word(std::ptr::from_ref(&*entry.value) as usize)
                        } else {
                            self.word(0)
                        };
                        self.builder
                            .ins()
                            .jump(joined, &[bits.into(), owner.into()]);
                    }
                    self.builder.switch_to_block(replaced);
                    if method_all_selected {
                        self.builder.ins().jump(fallback, &[]);
                    } else {
                        self.builder.ins().jump(slots, &[slot.into()]);
                    }
                } else {
                    self.builder.ins().jump(slots, &[slot.into()]);
                }
            }
            self.builder.switch_to_block(other);
        }
        if speculate_ic && own.is_empty() {
            self.builder.ins().jump(fallback, &[]);
        } else {
            let prepared = prepared_opt.unwrap_or_else(|| {
                let data = self.verified_data(receiver.bits, facts);
                ReadReceiver::known(shape, data, shape)
            });
            // A site that read from several layouts keeps one slot guard for each.
            for (idx, entry) in own.iter().enumerate() {
                let hit = self.create_block();
                let other = self.create_block();
                if idx + 1 == own.len() {
                    self.builder.set_cold_block(other);
                }
                let matches =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::Equal, prepared.shape, entry.shape() as i64);
                self.builder.ins().brif(matches, hit, &[], other, &[]);
                self.builder.switch_to_block(hit);
                let slot = prepared.indexed_slot(self.builder, fallback, entry.index);
                self.event(10);
                self.builder.ins().jump(own_slots, &[slot.into()]);
                self.builder.switch_to_block(other);
            }
            if speculate_ic {
                self.builder.ins().jump(fallback, &[]);
            } else if let Some(try_inherited_cache) = try_inherited_cache {
                let slot = prepared.slot(self.builder, try_inherited_cache, &cache);
                self.builder.ins().jump(own_slots, &[slot.into()]);
                self.builder.switch_to_block(try_inherited_cache);
                let inherited_cache = ic.native_inherited_cache();
                let slot = prepared.inherited_cache_slot(self.builder, fallback, &inherited_cache);
                self.event(6);
                self.builder.ins().jump(slots, &[slot.into()]);
                self.dependencies.inherited_caches.push(inherited_cache);
                self.dependencies.caches.push(cache);
            } else {
                let slot = prepared.slot(self.builder, fallback, &cache);
                self.builder.ins().jump(own_slots, &[slot.into()]);
                self.dependencies.caches.push(cache);
            }
        }
        if let Some((_, slot_ptr, try_unique)) = unique_cache {
            self.builder.switch_to_block(try_unique);
            let slot = unique_own_slot(
                self.builder,
                fallback,
                receiver.bits,
                slot_ptr,
                offset_of!(UniqueOwnSlot, shape),
                offset_of!(UniqueOwnSlot, version_ptr),
                offset_of!(UniqueOwnSlot, version),
                offset_of!(UniqueOwnSlot, index),
            );
            self.event(10);
            self.builder.ins().jump(slots, &[slot.into()]);
        }
        self.dependencies.own_snapshots.extend(own);
        self.dependencies.inherited_slots.extend(inherited);
        self.builder.switch_to_block(slots);
        let slot = self.builder.block_params(slots)[0];
        if transient {
            let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
            self.builder.ins().jump(joined, &[bits.into(), slot.into()]);
        } else {
            self.retain_slot(slot, joined, miss);
        }
        if own_slots != slots {
            self.builder.switch_to_block(own_slots);
            let slot = self.builder.block_params(own_slots)[0];
            let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
            self.builder.ins().jump(joined, &[bits.into(), slot.into()]);
        }
        self.builder.switch_to_block(fallback);
        if speculate_ic {
            self.emit_ic_deopt(
                function,
                pc.expect("speculate_ic requires pc"),
                allow_ic_retry,
                miss,
            );
        } else {
            if !check_tag && let Some(facts) = facts {
                let zero = self.word(0);
                self.builder.def_var(facts.shape, zero);
                if let Some(ws) = facts.write_shape {
                    self.builder.def_var(ws, zero);
                }
            }
            let function = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            let index = self.word(index);
            let owner = if let Some((cache_ptr, _, _)) = unique_cache {
                let unique_cache_word = self.word(cache_ptr);
                self.helper(
                    self.signatures.global,
                    read_unique as *const () as usize,
                    &[
                        self.activation,
                        function,
                        index,
                        receiver.owner,
                        unique_cache_word,
                    ],
                )
            } else {
                self.helper(
                    self.signatures.read,
                    read as *const () as usize,
                    &[self.activation, function, index, receiver.owner],
                )
            };
            self.require_nonzero(owner, miss);
            let found = self.root_value(owner);
            self.builder
                .ins()
                .jump(joined, &[found.bits.into(), found.owner.into()]);
        }
        self.builder.switch_to_block(joined);
        if let Some(bit_mask) = single_inherited_bit {
            self.known_valid_masks.inherited |= bit_mask;
        }
        if let Some(method) = method {
            method.all_paths_selected.set(method_all_selected);
            method.verified_ordinary_writes.set(ordinary_writes);
            if method_all_selected {
                method.load_epoch.set(Some(self.clobber_epoch));
            }
        }
        if let (Some(shape_addr), Some(facts)) = (mono_shape, facts) {
            let shape_const = self.word(shape_addr);
            self.nonzero.push(shape_const);
            self.builder.def_var(facts.shape, shape_const);
            if ordinary_writes && let Some(ws) = facts.write_shape {
                self.builder.def_var(ws, shape_const);
            }
        }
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
                        dirty: None,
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
                        dirty: None,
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
                        dirty: None,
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
                        dirty: None,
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

    fn load_virtual_inherited_for_shape(
        &mut self,
        function: &Gc<Function>,
        index: usize,
        receiver_shape: usize,
        method: Option<&MethodDispatch<'_>>,
        miss: Block,
    ) -> Pair {
        if let Some(method) = method {
            let no_target = self.word(0);
            self.builder.def_var(method.selector, no_target);
        }
        let ic = &function.code().ic[index];
        let entry = ic
            .native_inherited_slots()
            .into_iter()
            .find(|entry| entry.receiver_shape() == receiver_shape)
            .expect("escape analysis verified inherited slot for virtual receiver");
        let method_index = method.and_then(|method| {
            method.targets.iter().position(|target| {
                runtime::Key::from_value(&entry.value, target.function().key.arguments)
                    == Some(target.function().key)
            })
        });
        let entry_bits = entry.value_bits();
        let entry_owning = (entry_bits & JsValue::JIT_KIND_MASK) >= JsValue::JIT_FIRST_POINTER_TAG;
        let elide_callee = method
            .is_some_and(|m| method_index.is_some_and(|idx| m.elided_target(idx, entry_bits)));
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        self.builder.append_block_param(joined, WORD);
        let cached_bit = if method_index.is_some() || entry_owning {
            let chain = entry
                .chain_cell
                .as_ref()
                .map_or(0, |cell| cell.valid_ptr() as usize);
            let hkey = holder_key(entry.prototype, &entry.field, chain);
            self.inherited_values
                .get(&(hkey, entry.field.index, entry_bits))
                .copied()
        } else {
            None
        };
        if let (Some(mask_var), Some(bit_mask)) = (self.inherited_valid_mask, cached_bit) {
            if (self.known_valid_masks.inherited & bit_mask) != 0 {
                if let (Some(method), Some(target_index)) = (method, method_index) {
                    let selector = self.word(target_index + 1);
                    self.builder.def_var(method.selector, selector);
                    self.event(7);
                }
                if elide_callee {
                    let zero = self.word(0);
                    self.builder.ins().jump(joined, &[zero.into(), zero.into()]);
                } else {
                    let expected = self.word(entry_bits as usize);
                    let owner = if entry_owning {
                        self.word(std::ptr::from_ref(&*entry.value) as usize)
                    } else {
                        self.word(0)
                    };
                    self.builder
                        .ins()
                        .jump(joined, &[expected.into(), owner.into()]);
                }
            } else {
                let verified = self.builder.create_block();
                let verify = self.builder.create_block();
                self.builder.set_cold_block(verify);
                let mask = self.builder.use_var(mask_var);
                let valid = self.builder.ins().band_imm(mask, bit_mask as i64);
                self.builder.ins().brif(valid, verified, &[], verify, &[]);

                self.builder.switch_to_block(verify);
                let slot = inherited_slot_cold(self.builder, miss, &entry);
                self.event(6);
                let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let changed = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, bits, entry_bits as i64);
                let replaced = self.builder.create_block();
                self.builder.set_cold_block(replaced);
                let ok = self.builder.create_block();
                self.builder.set_cold_block(ok);
                self.builder.ins().brif(changed, replaced, &[], ok, &[]);
                self.builder.switch_to_block(ok);
                let cur_mask = self.builder.use_var(mask_var);
                let updated_mask = self.builder.ins().bor_imm(cur_mask, bit_mask as i64);
                self.builder.def_var(mask_var, updated_mask);
                self.mark_const_mask_dirty();
                self.builder.ins().jump(verified, &[]);

                self.builder.switch_to_block(replaced);
                self.retain_slot(slot, joined, miss);

                self.builder.switch_to_block(verified);
                if let (Some(method), Some(target_index)) = (method, method_index) {
                    let selector = self.word(target_index + 1);
                    self.builder.def_var(method.selector, selector);
                    self.event(7);
                }
                if elide_callee {
                    let zero = self.word(0);
                    self.builder.ins().jump(joined, &[zero.into(), zero.into()]);
                } else {
                    let expected = self.word(entry_bits as usize);
                    let owner = if entry_owning {
                        self.word(std::ptr::from_ref(&*entry.value) as usize)
                    } else {
                        self.word(0)
                    };
                    self.builder
                        .ins()
                        .jump(joined, &[expected.into(), owner.into()]);
                }
            }
        } else {
            let holder = self.inherited_holder(&entry);
            let slot = inherited_slot_cached(
                self.builder,
                miss,
                &entry,
                Some(StorageCache {
                    variable: holder,
                    nonzero: &mut self.nonzero,
                    dirty: None,
                }),
            );
            self.event(6);
            if method_index.is_some() || entry_owning {
                let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let changed = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, bits, entry_bits as i64);
                let replaced = self.builder.create_block();
                self.builder.set_cold_block(replaced);
                self.check(changed, replaced);
                if let (Some(method), Some(target_index)) = (method, method_index) {
                    let selector = self.word(target_index + 1);
                    self.builder.def_var(method.selector, selector);
                    self.event(7);
                }
                if elide_callee {
                    let zero = self.word(0);
                    self.builder.ins().jump(joined, &[zero.into(), zero.into()]);
                } else {
                    let owner = if entry_owning {
                        self.word(std::ptr::from_ref(&*entry.value) as usize)
                    } else {
                        self.word(0)
                    };
                    self.builder
                        .ins()
                        .jump(joined, &[bits.into(), owner.into()]);
                }
                self.builder.switch_to_block(replaced);
            }
            self.retain_slot(slot, joined, miss);
        }
        self.dependencies.inherited_slots.push(entry);
        self.builder.switch_to_block(joined);
        Pair::block_params(self.builder, joined)
    }

    fn emit_write_slot(
        &mut self,
        slot: Value,
        src: Pair,
        src_kind: WriteSrcKind,
        prev_non_owning: bool,
        done: Block,
    ) {
        if prev_non_owning {
            match src_kind {
                WriteSrcKind::NonOwning => {
                    self.builder
                        .ins()
                        .store(MemFlags::trusted(), src.bits, slot, 0);
                    self.builder.ins().jump(done, &[]);
                    return;
                }
                WriteSrcKind::Object => {
                    let slow_owned = self.builder.create_block();
                    self.builder.set_cold_block(slow_owned);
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
                    let masked_rc = self
                        .builder
                        .ins()
                        .band_imm(new_rc, i64::from(JsObject::JIT_REF_COUNT_MASK));
                    let overflow = self.builder.ins().icmp_imm(IntCC::Equal, masked_rc, 0);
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
                    self.builder
                        .ins()
                        .store(MemFlags::trusted(), src.bits, slot, 0);
                    self.builder.ins().jump(done, &[]);

                    self.builder.switch_to_block(slow_owned);
                    self.invoke(
                        self.signatures.write_slot,
                        write_slot as *const () as usize,
                        &[slot, src.bits, src.owner],
                    );
                    self.builder.ins().jump(done, &[]);
                    return;
                }
                WriteSrcKind::Any => {
                    let src_kind_tag = self.kind(src.bits);
                    let src_prim = self.builder.ins().icmp_imm(
                        IntCC::UnsignedLessThan,
                        src_kind_tag,
                        JsValue::JIT_FIRST_POINTER_TAG as i64,
                    );
                    let primitive = self.builder.create_block();
                    let owned = self.builder.create_block();
                    self.builder
                        .ins()
                        .brif(src_prim, primitive, &[], owned, &[]);

                    self.builder.switch_to_block(primitive);
                    self.builder
                        .ins()
                        .store(MemFlags::trusted(), src.bits, slot, 0);
                    self.builder.ins().jump(done, &[]);

                    self.builder.switch_to_block(owned);
                    let src_is_obj = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        src_kind_tag,
                        JsValue::JIT_FIRST_POINTER_TAG as i64,
                    );
                    let inc_src = self.builder.create_block();
                    let slow_owned = self.builder.create_block();
                    self.builder.set_cold_block(slow_owned);
                    self.builder
                        .ins()
                        .brif(src_is_obj, inc_src, &[], slow_owned, &[]);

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
                    let masked_rc = self
                        .builder
                        .ins()
                        .band_imm(new_rc, i64::from(JsObject::JIT_REF_COUNT_MASK));
                    let overflow = self.builder.ins().icmp_imm(IntCC::Equal, masked_rc, 0);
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
                    self.builder
                        .ins()
                        .store(MemFlags::trusted(), src.bits, slot, 0);
                    self.builder.ins().jump(done, &[]);

                    self.builder.switch_to_block(slow_owned);
                    self.invoke(
                        self.signatures.write_slot,
                        write_slot as *const () as usize,
                        &[slot, src.bits, src.owner],
                    );
                    self.builder.ins().jump(done, &[]);
                    return;
                }
            }
        }
        let previous = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
        let changed = self.builder.ins().icmp(IntCC::NotEqual, src.bits, previous);
        let replace = self.builder.create_block();
        self.builder.ins().brif(changed, replace, &[], done, &[]);
        self.builder.switch_to_block(replace);

        match src_kind {
            WriteSrcKind::Object => {
                let prev_kind = self.kind(previous);
                let prev_fast = self.builder.ins().icmp_imm(
                    IntCC::UnsignedLessThanOrEqual,
                    prev_kind,
                    JsValue::JIT_FIRST_POINTER_TAG as i64,
                );
                let fast_object = self.builder.create_block();
                let slow_owned = self.builder.create_block();
                self.builder.set_cold_block(slow_owned);
                self.builder
                    .ins()
                    .brif(prev_fast, fast_object, &[], slow_owned, &[]);

                self.builder.switch_to_block(fast_object);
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
                let masked_rc = self
                    .builder
                    .ins()
                    .band_imm(new_rc, i64::from(JsObject::JIT_REF_COUNT_MASK));
                let overflow = self.builder.ins().icmp_imm(IntCC::Equal, masked_rc, 0);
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
            WriteSrcKind::NonOwning => {
                let prev_kind = self.kind(previous);
                let may_own = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    prev_kind,
                    JsValue::JIT_FIRST_POINTER_TAG as i64,
                );
                let owned = self.builder.create_block();
                self.builder.set_cold_block(owned);
                let primitive = self.builder.create_block();
                self.builder.ins().brif(may_own, owned, &[], primitive, &[]);
                self.builder.switch_to_block(primitive);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, slot, 0);
                self.builder.ins().jump(done, &[]);

                self.builder.switch_to_block(owned);
                // `previous` is owning (`>= JIT_FIRST_POINTER_TAG`), so `== JIT_FIRST_POINTER_TAG`
                // uniquely identifies a fast-path `JsObject`.
                let prev_is_obj = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    prev_kind,
                    JsValue::JIT_FIRST_POINTER_TAG as i64,
                );
                let fast_object = self.builder.create_block();
                self.builder.set_cold_block(fast_object);
                let slow_owned = self.builder.create_block();
                self.builder.set_cold_block(slow_owned);
                self.builder
                    .ins()
                    .brif(prev_is_obj, fast_object, &[], slow_owned, &[]);

                self.builder.switch_to_block(fast_object);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, slot, 0);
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
            WriteSrcKind::Any => {
                // `max_kind = umax(src_kind_tag, prev_kind)` partitions all cases in one
                // comparison without `bor` false positives or dual `<= FIRST_POINTER_TAG` checks:
                // - `< FIRST_POINTER_TAG`: both non-owning primitives (plain store).
                // - `== FIRST_POINTER_TAG`: neither is String/BigInt/Symbol, and at least one is
                //   `JsObject` (so if `src` is not an object, `previous` is guaranteed `JsObject`).
                // - `> FIRST_POINTER_TAG`: at least one is String/BigInt/Symbol (`slow_owned`).
                let src_kind_tag = self.kind(src.bits);
                let prev_kind = self.kind(previous);
                let max_kind = self.builder.ins().umax(src_kind_tag, prev_kind);
                let both_prim = self.builder.ins().icmp_imm(
                    IntCC::UnsignedLessThan,
                    max_kind,
                    JsValue::JIT_FIRST_POINTER_TAG as i64,
                );
                let primitive = self.builder.create_block();
                let owned = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(both_prim, primitive, &[], owned, &[]);

                self.builder.switch_to_block(primitive);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, slot, 0);
                self.builder.ins().jump(done, &[]);

                self.builder.switch_to_block(owned);
                let fast_ok = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    max_kind,
                    JsValue::JIT_FIRST_POINTER_TAG as i64,
                );
                let fast_object = self.builder.create_block();
                let slow_owned = self.builder.create_block();
                self.builder.set_cold_block(slow_owned);
                self.builder
                    .ins()
                    .brif(fast_ok, fast_object, &[], slow_owned, &[]);

                self.builder.switch_to_block(fast_object);
                let src_is_obj = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    src_kind_tag,
                    JsValue::JIT_FIRST_POINTER_TAG as i64,
                );
                let inc_src = self.builder.create_block();
                let store_prim_over_obj = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(src_is_obj, inc_src, &[], store_prim_over_obj, &[]);

                let dec_prev = self.builder.create_block();
                self.builder.switch_to_block(store_prim_over_obj);
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, slot, 0);
                self.builder.ins().jump(dec_prev, &[]);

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
                let masked_rc = self
                    .builder
                    .ins()
                    .band_imm(new_rc, i64::from(JsObject::JIT_REF_COUNT_MASK));
                let overflow = self.builder.ins().icmp_imm(IntCC::Equal, masked_rc, 0);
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
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), src.bits, slot, 0);
                let prev_is_obj = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    prev_kind,
                    JsValue::JIT_FIRST_POINTER_TAG as i64,
                );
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
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn store(
        &mut self,
        function: &Gc<Function>,
        pc: u32,
        index: usize,
        target: Pair,
        known_object: bool,
        src: Pair,
        src_kind: WriteSrcKind,
        prev_non_owning: bool,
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
        let speculate_ic = self.allow_speculate_ic
            && is_speculative_store_ic(&self.ic_fallback_sites, function, pc, index);
        let mono_shape = (speculate_ic && own.len() == 1).then(|| own[0].shape());
        let slots = self.builder.create_block();
        self.builder.append_block_param(slots, WORD);
        let prepared = self.write_receiver(fallback, target.bits, facts, known_object, false);
        for (idx, entry) in own.iter().enumerate() {
            let hit = self.builder.create_block();
            let other = self.builder.create_block();
            if idx + 1 == own.len() {
                self.builder.set_cold_block(other);
            }
            let matches =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, prepared.shape, entry.shape() as i64);
            self.builder.ins().brif(matches, hit, &[], other, &[]);
            self.builder.switch_to_block(hit);
            let slot = prepared.indexed_slot(self.builder, entry.index);
            self.clobber_shared_global_values_for(entry.shape(), entry.index);
            if ic.name == PROTOTYPE || self.const_shared_shapes.contains(&entry.shape()) {
                self.bump_const_gen();
            } else {
                self.spec_written_shapes.push(entry.shape());
            }
            self.builder.ins().jump(slots, &[slot.into()]);
            self.builder.switch_to_block(other);
        }
        if speculate_ic {
            self.builder.ins().jump(fallback, &[]);
        } else {
            let slot = prepared.slot(self.builder, fallback, &cache);
            self.clobber_shared_global_values();
            self.bump_const_gen();
            self.builder.ins().jump(slots, &[slot.into()]);
            self.dependencies.caches.push(cache);
        }
        self.dependencies.own_snapshots.extend(own);
        self.builder.switch_to_block(slots);
        let slot = self.builder.block_params(slots)[0];
        self.event(9);
        self.emit_write_slot(slot, src, src_kind, prev_non_owning, done);
        self.builder.switch_to_block(fallback);
        if speculate_ic {
            self.emit_ic_deopt(function, pc, false, miss);
        } else {
            let store_cache = Box::new(StoreCache::default());
            let cache_ptr = self.word(std::ptr::from_ref(&*store_cache) as usize);
            self.dependencies.store_caches.push(store_cache);
            let function = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            let index = self.word(index);
            let wrote = self.helper(
                self.signatures.call,
                write as *const () as usize,
                &[
                    self.activation,
                    cache_ptr,
                    function,
                    index,
                    target.owner,
                    src.bits,
                    src.owner,
                ],
            );
            self.require_nonzero(wrote, miss);
            let dirty_write = self.builder.create_block();
            self.builder.set_cold_block(dirty_write);
            let clean_write = self.builder.create_block();
            let is_dirty = self.builder.ins().icmp_imm(IntCC::NotEqual, wrote, 1);
            self.builder
                .ins()
                .brif(is_dirty, dirty_write, &[], clean_write, &[]);
            self.builder.switch_to_block(clean_write);
            self.clobber_after_clean_shared_write();
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(dirty_write);
            self.clobber_after_dirty_write();
            self.builder.ins().jump(done, &[]);
        }
        self.builder.switch_to_block(done);
        if let (Some(shape_addr), Some(facts)) = (mono_shape, facts) {
            let shape_const = self.word(shape_addr);
            self.nonzero.push(shape_const);
            self.builder.def_var(facts.shape, shape_const);
            if let Some(ws) = facts.write_shape {
                self.builder.def_var(ws, shape_const);
            }
        }
    }

    fn resolve_binding_env_guard(
        &mut self,
        function: &Gc<Function>,
        callee: Pair,
        captured_batch: Option<&CapturedBatch>,
        miss: Block,
    ) -> Option<Value> {
        if self.root_global_poison_addr != 0 {
            if function.code().has_function_scope() && !function.plan.lazy_vm_env {
                let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
                let flag = self.helper(
                    self.signatures.env_poison_flag,
                    frame_binding_env_poison_flag as *const () as usize,
                    &[self.activation, func_ptr],
                );
                let poisoned = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), flag, 0);
                self.check(poisoned, miss);
            } else if let Some(primary_bits) = function.primary_callee_bits {
                let global_addr = function.realm.environment().jit_poison_flag() as usize;
                let is_primary =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::Equal, callee.bits, primary_bits as i64);
                let slow = self.builder.create_block();
                let done = self.builder.create_block();
                self.builder.set_cold_block(slow);
                if global_addr == self.root_global_poison_addr {
                    self.builder.ins().brif(is_primary, done, &[], slow, &[]);
                } else {
                    let primary = self.builder.create_block();
                    self.builder.ins().brif(is_primary, primary, &[], slow, &[]);
                    self.builder.switch_to_block(primary);
                    let global_flag = self.word(global_addr);
                    let poisoned =
                        self.builder
                            .ins()
                            .load(types::I8, MemFlags::trusted(), global_flag, 0);
                    self.check(poisoned, miss);
                    self.builder.ins().jump(done, &[]);
                }

                self.builder.switch_to_block(slow);
                let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
                let flag = self.helper(
                    self.signatures.env_poison_flag,
                    binding_env_poison_flag as *const () as usize,
                    &[func_ptr, callee.owner],
                );
                let poisoned = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), flag, 0);
                self.check(poisoned, miss);
                self.builder.ins().jump(done, &[]);

                self.builder.switch_to_block(done);
            } else if let Some(batch) = captured_batch {
                let flag_offset = (batch.count * size_of::<*const JsValue>()) as i32;
                let flag = self.load_captured_batch_slot(batch, callee, flag_offset, |this| {
                    let func_ptr = this.word(std::ptr::from_ref::<Function>(&**function) as usize);
                    this.helper(
                        this.signatures.env_poison_flag,
                        binding_env_poison_flag as *const () as usize,
                        &[func_ptr, callee.owner],
                    )
                });
                let poisoned = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), flag, 0);
                self.check(poisoned, miss);
            } else {
                let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
                let flag = self.helper(
                    self.signatures.env_poison_flag,
                    binding_env_poison_flag as *const () as usize,
                    &[func_ptr, callee.owner],
                );
                let poisoned = self
                    .builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), flag, 0);
                self.check(poisoned, miss);
            }
            return None;
        }

        let flag = if function.code().has_function_scope() && !function.plan.lazy_vm_env {
            let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            self.helper(
                self.signatures.env_poison_flag,
                frame_binding_env_poison_flag as *const () as usize,
                &[self.activation, func_ptr],
            )
        } else if let Some(primary_bits) = function.primary_callee_bits {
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
        } else if let Some(batch) = captured_batch {
            let flag_offset = (batch.count * size_of::<*const JsValue>()) as i32;
            self.load_captured_batch_slot(batch, callee, flag_offset, |this| {
                let func_ptr = this.word(std::ptr::from_ref::<Function>(&**function) as usize);
                this.helper(
                    this.signatures.env_poison_flag,
                    binding_env_poison_flag as *const () as usize,
                    &[func_ptr, callee.owner],
                )
            })
        } else {
            let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            self.helper(
                self.signatures.env_poison_flag,
                binding_env_poison_flag as *const () as usize,
                &[func_ptr, callee.owner],
            )
        };
        Some(flag)
    }

    fn guard_binding_env(&mut self, poison_flag: Value, miss: Block) {
        let poisoned = self
            .builder
            .ins()
            .load(types::I8, MemFlags::trusted(), poison_flag, 0);
        self.check(poisoned, miss);
    }

    #[allow(clippy::too_many_arguments)]
    fn load_global(
        &mut self,
        function: &Gc<Function>,
        pc: u32,
        callee: Pair,
        poison_flag: Option<Value>,
        binding: usize,
        cache: Option<usize>,
        transient: bool,
        miss: Block,
    ) -> (Pair, Option<JsObject>) {
        let speculate_ic = self.allow_speculate_ic
            && !self
                .ic_fallback_sites
                .contains(&(function.code().debug_id, pc));
        let is_self_written = |obj: usize, idx: u32| {
            matches!(
                &self.self_written_globals,
                WrittenGlobals::Slots(slots) if slots.contains(&(obj, idx))
            )
        };
        if let Some((access, expected_bits)) = cache
            .and_then(|index| function.global_primitive_const(index))
            .filter(|(access, _)| {
                !self
                    .skip_const_globals
                    .contains(&(access.object, access.field.index))
                    && !is_self_written(access.object, access.field.index)
            })
        {
            let hkey = holder_key(access.object, &access.field, 0);
            let const_bit = self.const_global_bit(hkey, access.field.index);
            let cached = if const_bit.is_none() {
                self.global_values.get(&(hkey, access.field.index)).copied()
            } else {
                None
            };
            if let Some(poison_flag) = poison_flag {
                self.guard_binding_env(poison_flag, miss);
            }
            if let Some((_, bit_mask)) = const_bit
                && (self.known_valid_masks.const_global & bit_mask) != 0
            {
                return (self.immediate(expected_bits), None);
            }
            let done = self.builder.create_block();
            if let Some((mask_var, bit_mask)) = const_bit {
                let miss_cache = self.builder.create_block();
                self.builder.set_cold_block(miss_cache);
                let cur_mask = self.builder.use_var(mask_var);
                let valid = self.builder.ins().band_imm(cur_mask, bit_mask as i64);
                self.builder.ins().brif(valid, done, &[], miss_cache, &[]);
                self.builder.switch_to_block(miss_cache);
            } else if let Some(cached) = cached {
                let miss_cache = self.builder.create_block();
                self.builder.set_cold_block(miss_cache);
                let valid = self.builder.use_var(cached.valid);
                self.builder.ins().brif(valid, done, &[], miss_cache, &[]);
                self.builder.switch_to_block(miss_cache);
            }
            let fallback = self.builder.create_block();
            self.builder.set_cold_block(fallback);
            let mutated = self.builder.create_block();
            self.builder.set_cold_block(mutated);
            let slot = if const_bit.is_some() {
                fixed_named_slot_cold(self.builder, fallback, access.object, &access.field)
            } else {
                let holder = self.holder(access.object, &access.field);
                let dirty = self.holder_dirty(access.object, &access.field);
                fixed_named_slot_cached(
                    self.builder,
                    fallback,
                    access.object,
                    &access.field,
                    Some(StorageCache {
                        variable: holder,
                        nonzero: &mut self.nonzero,
                        dirty,
                    }),
                )
            };
            let obj_addr = access.object;
            let slot_idx = access.field.index;
            self.dependencies.global_slots.push(access.field);
            self.dependencies.const_globals.push((obj_addr, slot_idx));
            self.event(8);
            let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
            let changed = self
                .builder
                .ins()
                .icmp_imm(IntCC::NotEqual, bits, expected_bits as i64);
            let ok = self.builder.create_block();
            if const_bit.is_some() || cached.is_some() {
                self.builder.set_cold_block(ok);
            }
            self.builder.ins().brif(changed, mutated, &[], ok, &[]);

            self.builder.switch_to_block(fallback);
            if speculate_ic {
                self.emit_ic_deopt(function, pc, false, miss);
            } else {
                let prev_cold = std::mem::replace(&mut self.cold, true);
                let slow_val = self.load_global_slow(function, callee, binding, cache, miss);
                self.cold = prev_cold;
                let slow_changed = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    slow_val.bits,
                    expected_bits as i64,
                );
                self.builder
                    .ins()
                    .brif(slow_changed, mutated, &[], done, &[]);
            }

            self.builder.switch_to_block(mutated);
            let obj_val = self.word(obj_addr);
            let idx_val = self.word(slot_idx as usize);
            self.builder.ins().store(
                MemFlags::trusted(),
                obj_val,
                self.activation,
                offset_of!(Activation, mutated_global_object) as i32,
            );
            self.builder.ins().store(
                MemFlags::trusted(),
                idx_val,
                self.activation,
                offset_of!(Activation, mutated_global_index) as i32,
            );
            self.builder.ins().jump(miss, &[]);

            self.builder.switch_to_block(ok);
            if let Some((mask_var, bit_mask)) = const_bit {
                let cur_mask = self.builder.use_var(mask_var);
                let next_mask = self.builder.ins().bor_imm(cur_mask, bit_mask as i64);
                self.builder.def_var(mask_var, next_mask);
                self.mark_const_mask_dirty();
            } else if let Some(cached) = cached {
                let one = self.word(1);
                let val = self.immediate(expected_bits);
                self.builder.def_var(cached.valid, one);
                self.builder.def_var(cached.bits, val.bits);
                self.builder.def_var(cached.owner, val.owner);
            }
            self.builder.ins().jump(done, &[]);

            self.builder.switch_to_block(done);
            if speculate_ic && let Some((_, bit_mask)) = const_bit {
                self.known_valid_masks.const_global |= bit_mask;
            }
            return (self.immediate(expected_bits), None);
        }
        if let Some((access, snapshot)) =
            cache.and_then(|index| function.global_slot_with_snapshot(index))
        {
            let obj_addr = access.object;
            let slot_idx = access.field.index;
            let hkey = holder_key(obj_addr, &access.field, 0);
            let const_bit = self.const_global_bit(hkey, slot_idx);
            let cached = self.global_values.get(&(hkey, slot_idx)).copied();
            if !self.skip_const_globals.contains(&(obj_addr, slot_idx))
                && !is_self_written(obj_addr, slot_idx)
                && let Some(snapshot) = snapshot
            {
                let expected_bits = snapshot.jit_bits();
                let owner_ptr = std::ptr::from_ref(&*snapshot) as usize;
                let const_obj = snapshot.as_object();
                self.dependencies.global_values.push(snapshot);
                self.dependencies.const_globals.push((obj_addr, slot_idx));
                if let Some(poison_flag) = poison_flag {
                    self.guard_binding_env(poison_flag, miss);
                }
                if let Some((_, bit_mask)) = const_bit
                    && (self.known_valid_masks.const_global & bit_mask) != 0
                {
                    return (
                        Pair {
                            bits: self.word(expected_bits as usize),
                            owner: self.word(owner_ptr),
                        },
                        const_obj,
                    );
                }
                let done = self.builder.create_block();
                if let Some((mask_var, bit_mask)) = const_bit {
                    let miss_cache = self.builder.create_block();
                    self.builder.set_cold_block(miss_cache);
                    let cur_mask = self.builder.use_var(mask_var);
                    let valid = self.builder.ins().band_imm(cur_mask, bit_mask as i64);
                    self.builder.ins().brif(valid, done, &[], miss_cache, &[]);
                    self.builder.switch_to_block(miss_cache);
                } else if let Some(cached) = cached {
                    let miss_cache = self.builder.create_block();
                    self.builder.set_cold_block(miss_cache);
                    let valid = self.builder.use_var(cached.valid);
                    self.builder.ins().brif(valid, done, &[], miss_cache, &[]);
                    self.builder.switch_to_block(miss_cache);
                }
                let fallback = self.builder.create_block();
                self.builder.set_cold_block(fallback);
                let mutated = self.builder.create_block();
                self.builder.set_cold_block(mutated);
                let slot = if const_bit.is_some() {
                    fixed_named_slot_cold(self.builder, fallback, obj_addr, &access.field)
                } else {
                    let holder = self.holder(obj_addr, &access.field);
                    let dirty = self.holder_dirty(obj_addr, &access.field);
                    fixed_named_slot_cached(
                        self.builder,
                        fallback,
                        obj_addr,
                        &access.field,
                        Some(StorageCache {
                            variable: holder,
                            nonzero: &mut self.nonzero,
                            dirty,
                        }),
                    )
                };
                self.dependencies.global_slots.push(access.field);
                self.event(8);
                let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                let changed =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::NotEqual, bits, expected_bits as i64);
                let ok = self.builder.create_block();
                if const_bit.is_some() || cached.is_some() {
                    self.builder.set_cold_block(ok);
                }
                self.builder.ins().brif(changed, mutated, &[], ok, &[]);

                self.builder.switch_to_block(fallback);
                if speculate_ic {
                    self.emit_ic_deopt(function, pc, false, miss);
                } else {
                    let prev_cold = std::mem::replace(&mut self.cold, true);
                    let slow_val = self.load_global_slow(function, callee, binding, cache, miss);
                    self.cold = prev_cold;
                    let slow_changed = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        slow_val.bits,
                        expected_bits as i64,
                    );
                    self.builder
                        .ins()
                        .brif(slow_changed, mutated, &[], done, &[]);
                }

                self.builder.switch_to_block(mutated);
                let obj_val = self.word(obj_addr);
                let idx_val = self.word(slot_idx as usize);
                self.builder.ins().store(
                    MemFlags::trusted(),
                    obj_val,
                    self.activation,
                    offset_of!(Activation, mutated_global_object) as i32,
                );
                self.builder.ins().store(
                    MemFlags::trusted(),
                    idx_val,
                    self.activation,
                    offset_of!(Activation, mutated_global_index) as i32,
                );
                self.builder.ins().jump(miss, &[]);

                self.builder.switch_to_block(ok);
                if let Some((mask_var, bit_mask)) = const_bit {
                    let cur_mask = self.builder.use_var(mask_var);
                    let next_mask = self.builder.ins().bor_imm(cur_mask, bit_mask as i64);
                    self.builder.def_var(mask_var, next_mask);
                    self.mark_const_mask_dirty();
                } else if let Some(cached) = cached {
                    let one = self.word(1);
                    let bits_const = self.word(expected_bits as usize);
                    let owner_const = self.word(owner_ptr);
                    self.builder.def_var(cached.valid, one);
                    self.builder.def_var(cached.bits, bits_const);
                    self.builder.def_var(cached.owner, owner_const);
                }
                self.builder.ins().jump(done, &[]);

                self.builder.switch_to_block(done);
                if speculate_ic && let Some((_, bit_mask)) = const_bit {
                    self.known_valid_masks.const_global |= bit_mask;
                }
                return (
                    Pair {
                        bits: self.word(expected_bits as usize),
                        owner: self.word(owner_ptr),
                    },
                    const_obj,
                );
            }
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
            if let Some(poison_flag) = poison_flag {
                self.guard_binding_env(poison_flag, miss);
            }
            let fallback = self.builder.create_block();
            self.builder.set_cold_block(fallback);
            let holder = self.holder(obj_addr, &access.field);
            let dirty = self.holder_dirty(obj_addr, &access.field);
            let slot = fixed_named_slot_cached(
                self.builder,
                fallback,
                obj_addr,
                &access.field,
                Some(StorageCache {
                    variable: holder,
                    nonzero: &mut self.nonzero,
                    dirty,
                }),
            );
            self.dependencies.global_slots.push(access.field);
            self.event(8);
            let skip_retain = transient;
            let populate_cache = cached.filter(|_| !skip_retain);
            let retain_target = if populate_cache.is_some() {
                let fast_loaded = self.builder.create_block();
                self.builder.append_block_param(fast_loaded, WORD);
                self.builder.append_block_param(fast_loaded, WORD);
                fast_loaded
            } else {
                joined
            };
            if skip_retain {
                let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                self.builder
                    .ins()
                    .jump(retain_target, &[bits.into(), slot.into()]);
            } else {
                self.retain_slot(slot, retain_target, miss);
            }
            if let Some(cached) = populate_cache {
                self.builder.switch_to_block(retain_target);
                let value = Pair::block_params(self.builder, retain_target);
                let one = self.word(1);
                self.builder.def_var(cached.valid, one);
                self.builder.def_var(cached.bits, value.bits);
                self.builder.def_var(cached.owner, value.owner);
                self.builder
                    .ins()
                    .jump(joined, &[value.bits.into(), value.owner.into()]);
            }
            self.builder.switch_to_block(fallback);
            if speculate_ic {
                self.emit_ic_deopt(function, pc, false, miss);
            } else {
                let value = self.load_global_slow(function, callee, binding, cache, miss);
                self.builder
                    .ins()
                    .jump(joined, &[value.bits.into(), value.owner.into()]);
            }
            self.builder.switch_to_block(joined);
            (Pair::block_params(self.builder, joined), None)
        } else {
            (
                self.load_global_slow(function, callee, binding, cache, miss),
                None,
            )
        }
    }

    fn global_slot_prev_non_owning(
        &self,
        frame: &Frame<'_>,
        op_index: usize,
        cache: usize,
    ) -> bool {
        let ops = &frame.function.plan.operations;
        let Some(target) = frame.function.global_writable_slot(cache) else {
            return false;
        };
        let mut verified_reg: Option<u32> = None;
        let mut idx = op_index;
        while idx > 0 {
            let cur_pc = ops[idx].pc;
            if ops.iter().any(|op| op.target == Some(cur_pc)) {
                return false;
            }
            idx -= 1;
            let prev = &ops[idx];
            if !prev.step.falls_through() || prev.target.is_some() {
                return false;
            }
            match prev.step {
                Step::Primitive(Primitive::Update(_, src, _)) if verified_reg.is_none() => {
                    verified_reg = Some(u32::from(src));
                }
                Step::CaptureGlobalLocator(Some(dst), _, Some(load_cache))
                | Step::Global(dst, _, Some(load_cache))
                    if verified_reg == Some(u32::from(dst)) =>
                {
                    let load_speculates = self.allow_speculate_ic
                        && !self
                            .ic_fallback_sites
                            .contains(&(frame.function.code().debug_id, prev.pc));
                    return load_speculates
                        && frame.function.global_slot(load_cache).is_some_and(|load| {
                            load.object == target.object && load.field.index == target.field.index
                        });
                }
                Step::PopBinding | Step::Accumulator(_) => {}
                Step::Primitive(Primitive::Move(dst, _) | Primitive::Constant(dst, _))
                    if verified_reg != Some(u32::from(dst)) => {}
                _ => return false,
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn store_global(
        &mut self,
        function: &Gc<Function>,
        pc: u32,
        poison_flag: Option<Value>,
        binding: usize,
        cache: Option<usize>,
        src: Pair,
        src_kind: WriteSrcKind,
        prev_non_owning: bool,
        miss: Block,
    ) {
        if let Some(poison_flag) = poison_flag {
            self.guard_binding_env(poison_flag, miss);
        }
        if let Some(cache) = cache {
            if let Some(access) = function.global_writable_slot(cache) {
                let speculate_ic = self.allow_speculate_ic
                    && !self
                        .ic_fallback_sites
                        .contains(&(function.code().debug_id, pc));
                let fallback = self.builder.create_block();
                self.builder.set_cold_block(fallback);
                let done = self.builder.create_block();
                let holder = self.holder(access.object, &access.field);
                let dirty = self.holder_dirty(access.object, &access.field);
                let slot = fixed_named_slot_cached(
                    self.builder,
                    fallback,
                    access.object,
                    &access.field,
                    Some(StorageCache {
                        variable: holder,
                        nonzero: &mut self.nonzero,
                        dirty,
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
                if let Some(&clear_mask) = self
                    .const_global_by_object_slot
                    .get(&(access.object, field_index))
                {
                    self.clear_const_global_bits(clear_mask);
                }
                if let Some(&clear_mask) = self
                    .inherited_by_object_slot
                    .get(&(access.object, field_index))
                {
                    self.clear_inherited_bits(clear_mask);
                }
                if self
                    .const_global_slots
                    .contains(&(access.object, field_index))
                {
                    self.bump_const_gen();
                } else {
                    self.spec_written_global_slots
                        .push((access.object, field_index));
                }
                self.emit_write_slot(slot, src, src_kind, prev_non_owning, done);
                self.builder.switch_to_block(fallback);
                if speculate_ic {
                    self.emit_ic_deopt(function, pc, false, miss);
                } else {
                    let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
                    let index = self.word(cache);
                    let wrote = self.helper(
                        self.signatures.write_global,
                        write_global as *const () as usize,
                        &[func_ptr, index, src.bits, src.owner],
                    );
                    self.require_nonzero(wrote, miss);
                    self.clobber_global_values();
                    self.builder.ins().jump(done, &[]);
                }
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
            self.clobber_global_values();
        } else {
            let func_ptr = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
            let index = self.word(binding);
            let wrote = self.helper(
                self.signatures.write_global,
                write_global_declarative as *const () as usize,
                &[func_ptr, index, src.bits, src.owner],
            );
            self.require_nonzero(wrote, miss);
            self.clobber_global_values();
        }
    }

    fn emit_instance_of_bool(
        &mut self,
        lhs: Pair,
        lhs_known_object: bool,
        rhs: Pair,
        rhs_const_bits: Option<u64>,
        lhs_facts: Option<ReceiverFacts>,
        miss: Block,
    ) -> Value {
        const SHAPE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
        const STORAGE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage)) as i32;

        let (cache_ptr, slot_ptr, bit_entry) = if let Some(const_bits) = rhs_const_bits
            && let Some(&cached) = self.const_instanceof_caches.get(&const_bits)
        {
            cached
        } else {
            let cache = Box::new(InstanceOfCache::default());
            let cache_ptr = std::ptr::from_ref(&*cache) as usize;
            let slot_ptr = cache.slot_ptr() as usize;
            self.dependencies.instanceof_caches.push(cache);
            let bit_entry = self.instanceof_valid_mask.and_then(|mask_var| {
                (self.next_instanceof_bit < 64).then(|| {
                    let bit = self.next_instanceof_bit;
                    self.next_instanceof_bit += 1;
                    (mask_var, 1u64 << bit)
                })
            });
            if let Some(const_bits) = rhs_const_bits {
                self.const_instanceof_caches
                    .insert(const_bits, (cache_ptr, slot_ptr, bit_entry));
            }
            (cache_ptr, slot_ptr, bit_entry)
        };

        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let done = self.builder.create_block();
        self.builder.append_block_param(done, types::I8);

        let slot_addr = self.word(slot_ptr);
        let const_rhs_guarded = rhs_const_bits.is_some() && bit_entry.is_some();
        if !const_rhs_guarded {
            let cached_rhs_bits = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                slot_addr,
                offset_of!(InstanceOfSlot, rhs_bits) as i32,
            );
            // `cached_rhs_bits` is 0 until initialized; a live object value always
            // has nonzero tag bits, so one comparison checks both initialization
            // and constructor identity (including its immutable vtable).
            let wrong_rhs = self
                .builder
                .ins()
                .icmp(IntCC::NotEqual, rhs.bits, cached_rhs_bits);
            self.check(wrong_rhs, fallback);
        }

        let after_rhs_proto = self.builder.create_block();
        if let Some((mask_var, bit_mask)) = bit_entry {
            let cur_mask = self.builder.use_var(mask_var);
            let is_valid = self.builder.ins().band_imm(cur_mask, bit_mask as i64);
            let verify_rhs = self.builder.create_block();
            self.builder.set_cold_block(verify_rhs);
            if lhs_known_object {
                self.builder
                    .ins()
                    .brif(is_valid, after_rhs_proto, &[], verify_rhs, &[]);
            } else {
                let fast_lhs = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(is_valid, fast_lhs, &[], verify_rhs, &[]);

                self.builder.switch_to_block(fast_lhs);
                let lhs_kind_fast = self.kind(lhs.bits);
                let lhs_is_obj_fast = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    lhs_kind_fast,
                    JsValue::JIT_FIRST_POINTER_TAG as i64,
                );
                let zero_fast = self.builder.ins().iconst(types::I8, 0);
                self.builder.ins().brif(
                    lhs_is_obj_fast,
                    after_rhs_proto,
                    &[],
                    done,
                    &[zero_fast.into()],
                );
            }
            self.builder.switch_to_block(verify_rhs);
            if const_rhs_guarded {
                let cached_rhs_bits = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    slot_addr,
                    offset_of!(InstanceOfSlot, rhs_bits) as i32,
                );
                let wrong_rhs = self
                    .builder
                    .ins()
                    .icmp(IntCC::NotEqual, rhs.bits, cached_rhs_bits);
                self.check(wrong_rhs, fallback);
            }
        }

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
        // `InstanceOfCache::owner` pins the cached `Shape` (either `SharedShape`
        // or `UniqueShape`, both stored at `Shape::JIT_SHARED_POINTER_OFFSET`),
        // so pointer equality against `cached_rhs_shape` proves both variant
        // tag and shape identity.
        let rhs_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            rhs_obj,
            SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
        );
        let cached_rhs_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, rhs_shape) as i32,
        );
        let wrong_shape = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, rhs_shape, cached_rhs_shape);
        self.check(wrong_shape, fallback);
        let rhs_version_ptr = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, rhs_version_ptr) as i32,
        );
        let check_rhs_version = self.builder.create_block();
        let rhs_shape_ok = self.builder.create_block();
        if bit_entry.is_some() {
            self.builder.set_cold_block(check_rhs_version);
            self.builder.set_cold_block(rhs_shape_ok);
        }
        self.builder
            .ins()
            .brif(rhs_version_ptr, check_rhs_version, &[], rhs_shape_ok, &[]);
        self.builder.switch_to_block(check_rhs_version);
        let actual_rhs_version =
            self.builder
                .ins()
                .load(types::I64, MemFlags::trusted(), rhs_version_ptr, 0);
        let cached_rhs_version = self.builder.ins().load(
            types::I64,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, rhs_version) as i32,
        );
        let wrong_version =
            self.builder
                .ins()
                .icmp(IntCC::NotEqual, actual_rhs_version, cached_rhs_version);
        self.check(wrong_version, fallback);
        self.builder.ins().jump(rhs_shape_ok, &[]);
        self.builder.switch_to_block(rhs_shape_ok);

        if !lhs_known_object {
            let lhs_kind = self.kind(lhs.bits);
            let lhs_is_obj = self.builder.ins().icmp_imm(
                IntCC::Equal,
                lhs_kind,
                JsValue::JIT_FIRST_POINTER_TAG as i64,
            );
            let check_proto = self.builder.create_block();
            if bit_entry.is_some() {
                self.builder.set_cold_block(check_proto);
            }
            let zero = self.builder.ins().iconst(types::I8, 0);
            self.builder
                .ins()
                .brif(lhs_is_obj, check_proto, &[], done, &[zero.into()]);
            self.builder.switch_to_block(check_proto);
        }

        // The guarded shape (plus layout version for UniqueShape) fixes
        // `prototype`'s slot offset and guarantees `rhs`'s storage contains it.
        let rhs_data = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            rhs_obj,
            STORAGE_OFFSET + ObjectStorage::DATA_OFFSET as i32,
        );
        let proto_offset = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, proto_offset) as i32,
        );
        let proto_addr = self.builder.ins().iadd(rhs_data, proto_offset);
        let proto_bits = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), proto_addr, 0);
        let expected_proto_bits = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, expected_proto_bits) as i32,
        );
        let proto_changed =
            self.builder
                .ins()
                .icmp(IntCC::NotEqual, proto_bits, expected_proto_bits);
        self.check(proto_changed, fallback);
        if let Some((mask_var, bit_mask)) = bit_entry {
            // Also validate any cached `lhs_miss_chain_valid_ptr` once here so
            // hot miss-shape hits skip the double-indirection chain check while
            // `bit_mask` remains valid under `Tier::const_gen`.
            let verify_miss_chain_ptr = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                slot_addr,
                offset_of!(InstanceOfSlot, lhs_miss_chain_valid_ptr) as i32,
            );
            let verify_miss_chain = self.builder.create_block();
            self.builder.set_cold_block(verify_miss_chain);
            let set_valid_bit = self.builder.create_block();
            self.builder.set_cold_block(set_valid_bit);
            self.builder.ins().brif(
                verify_miss_chain_ptr,
                verify_miss_chain,
                &[],
                set_valid_bit,
                &[],
            );
            self.builder.switch_to_block(verify_miss_chain);
            let verify_miss_valid =
                self.builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), verify_miss_chain_ptr, 0);
            self.builder
                .ins()
                .brif(verify_miss_valid, set_valid_bit, &[], fallback, &[]);
            self.builder.switch_to_block(set_valid_bit);
            let cur_mask = self.builder.use_var(mask_var);
            let next_mask = self.builder.ins().bor_imm(cur_mask, bit_mask as i64);
            self.builder.def_var(mask_var, next_mask);
            self.mark_const_mask_dirty();
        }
        self.builder.ins().jump(after_rhs_proto, &[]);

        self.builder.switch_to_block(after_rhs_proto);
        let lhs_obj = self
            .builder
            .ins()
            .band_imm(lhs.bits, JsValue::JIT_POINTER_MASK as i64);
        let loop_head = self.builder.create_block();
        self.builder.set_cold_block(loop_head);
        self.builder.append_block_param(loop_head, WORD);

        let have_lhs_shape = self.builder.create_block();
        self.builder.append_block_param(have_lhs_shape, WORD);

        // Every vtable that sets `facts.shape` (`property_reads != READS_NONE`)
        // uses `ordinary_get_prototype_of`, so a known shared shape skips all
        // receiver borrow/vtable/shape checks.
        if let Some(shape) = lhs_facts.map(|facts| facts.shape) {
            let known = self.builder.use_var(shape);
            let verify_lhs = self.builder.create_block();
            self.builder
                .ins()
                .brif(known, have_lhs_shape, &[known.into()], verify_lhs, &[]);
            self.builder.switch_to_block(verify_lhs);
        }

        let lhs_borrow = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lhs_obj,
            JsObject::JIT_BORROW_OFFSET as i32,
        );
        let lhs_borrowed = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            lhs_borrow,
            GcRefCell::<ErasedObject>::UNBORROWED as i64,
        );
        self.check(lhs_borrowed, fallback);
        let lhs_vtable = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lhs_obj,
            JsObject::JIT_VTABLE_OFFSET as i32,
        );
        // Every vtable with `property_reads != 0` uses `ordinary_get_prototype_of`
        // (only `Proxy` and `ModuleNamespace` override `__get_prototype_of__`,
        // and both have `property_reads == READS_NONE == 0`) and satisfies
        // `ReadReceiver`'s `facts.shape` invariant.
        let lhs_reads = self.builder.ins().load(
            types::I8,
            MemFlags::trusted(),
            lhs_vtable,
            offset_of!(InternalObjectMethods, property_reads) as i32,
        );
        let check_lhs_shape_ordinary = self.builder.create_block();
        let non_ordinary_vtable = self.builder.create_block();
        self.builder.set_cold_block(non_ordinary_vtable);
        self.builder.ins().brif(
            lhs_reads,
            check_lhs_shape_ordinary,
            &[],
            non_ordinary_vtable,
            &[],
        );

        self.builder.switch_to_block(non_ordinary_vtable);
        let lhs_get_proto = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lhs_vtable,
            offset_of!(InternalObjectMethods, __get_prototype_of__) as i32,
        );
        let is_ordinary_proto_lhs = self.builder.ins().icmp_imm(
            IntCC::Equal,
            lhs_get_proto,
            ordinary_get_prototype_of as *const () as usize as i64,
        );
        let check_lhs_shape_other = self.builder.create_block();
        self.builder.set_cold_block(check_lhs_shape_other);
        self.builder.ins().brif(
            is_ordinary_proto_lhs,
            check_lhs_shape_other,
            &[],
            loop_head,
            &[lhs_obj.into()],
        );

        self.builder.switch_to_block(check_lhs_shape_other);
        let lhs_shape_other = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lhs_obj,
            SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
        );
        self.builder
            .ins()
            .jump(have_lhs_shape, &[lhs_shape_other.into()]);

        self.builder.switch_to_block(check_lhs_shape_ordinary);
        // Load the shape pointer directly without checking `JIT_SHARED_TAG`:
        // `cached_hit_shape` and `cached_miss_shape` are pinned `SharedShape`
        // pointers, so a `UniqueShape` pointer is disjoint and always misses
        // into `slow_walk` where `JIT_SHARED_TAG` is verified and `lhs_facts`
        // is cleared before fallback.
        let lhs_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lhs_obj,
            SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
        );
        if let Some(facts) = lhs_facts {
            let lhs_data = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                lhs_obj,
                STORAGE_OFFSET + ObjectStorage::DATA_OFFSET as i32,
            );
            self.nonzero.push(lhs_shape);
            self.nonzero.push(lhs_data);
            self.builder.def_var(facts.shape, lhs_shape);
            self.builder.def_var(facts.data, lhs_data);
            if let Some(write_shape) = facts.write_shape {
                let is_ordinary_vtable = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    lhs_vtable,
                    (&raw const ORDINARY_INTERNAL_METHODS) as usize as i64,
                );
                let zero = self.word(0);
                let ws = self
                    .builder
                    .ins()
                    .select(is_ordinary_vtable, lhs_shape, zero);
                self.builder.def_var(write_shape, ws);
            }
        }
        self.builder.ins().jump(have_lhs_shape, &[lhs_shape.into()]);

        self.builder.switch_to_block(have_lhs_shape);
        let lhs_shape = self.builder.block_params(have_lhs_shape)[0];
        let cached_hit_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, lhs_hit_shape) as i32,
        );
        let one = self.builder.ins().iconst(types::I8, 1);
        let hit_1hop = self
            .builder
            .ins()
            .icmp(IntCC::Equal, lhs_shape, cached_hit_shape);
        let check_miss = self.builder.create_block();
        self.builder
            .ins()
            .brif(hit_1hop, done, &[one.into()], check_miss, &[]);

        self.builder.switch_to_block(check_miss);
        let cached_miss_shape = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, lhs_miss_shape) as i32,
        );
        let hit_miss_shape = self
            .builder
            .ins()
            .icmp(IntCC::Equal, lhs_shape, cached_miss_shape);
        let slow_walk = self.builder.create_block();
        self.builder.set_cold_block(slow_walk);
        if bit_entry.is_some() {
            let zero_miss = self.builder.ins().iconst(types::I8, 0);
            self.builder
                .ins()
                .brif(hit_miss_shape, done, &[zero_miss.into()], slow_walk, &[]);
        } else {
            let check_miss_chain = self.builder.create_block();
            self.builder
                .ins()
                .brif(hit_miss_shape, check_miss_chain, &[], slow_walk, &[]);

            self.builder.switch_to_block(check_miss_chain);
            let miss_chain_ptr = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                slot_addr,
                offset_of!(InstanceOfSlot, lhs_miss_chain_valid_ptr) as i32,
            );
            let miss_chain_valid =
                self.builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), miss_chain_ptr, 0);
            let zero_miss = self.builder.ins().iconst(types::I8, 0);
            self.builder
                .ins()
                .brif(miss_chain_valid, done, &[zero_miss.into()], fallback, &[]);
        }

        self.builder.switch_to_block(slow_walk);
        let slow_lhs_tag =
            self.builder
                .ins()
                .load(types::I8, MemFlags::trusted(), lhs_obj, SHAPE_OFFSET);
        let slow_not_shared =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, slow_lhs_tag, Shape::JIT_SHARED_TAG);
        if let Some(facts) = lhs_facts {
            let unique_fallback = self.builder.create_block();
            self.builder.set_cold_block(unique_fallback);
            let slow_shared = self.builder.create_block();
            self.builder
                .ins()
                .brif(slow_not_shared, unique_fallback, &[], slow_shared, &[]);
            self.builder.switch_to_block(unique_fallback);
            let zero = self.word(0);
            self.builder.def_var(facts.shape, zero);
            self.builder.def_var(facts.data, zero);
            if let Some(ws) = facts.write_shape {
                self.builder.def_var(ws, zero);
            }
            self.builder.ins().jump(fallback, &[]);
            self.builder.switch_to_block(slow_shared);
        } else {
            self.check(slow_not_shared, fallback);
        }
        let slow_expected_proto_bits = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, expected_proto_bits) as i32,
        );
        let expected_proto = self
            .builder
            .ins()
            .band_imm(slow_expected_proto_bits, JsValue::JIT_POINTER_MASK as i64);
        let first_parent = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            lhs_shape,
            SharedShape::JIT_PROTOTYPE_OFFSET as i32,
        );
        let matched_first = self
            .builder
            .ins()
            .icmp(IntCC::Equal, first_parent, expected_proto);
        let check_populate = self.builder.create_block();
        let walk_next = self.builder.create_block();
        self.builder
            .ins()
            .brif(matched_first, check_populate, &[], walk_next, &[]);

        self.builder.switch_to_block(check_populate);
        // Populate `lhs_hit_shape` once via fallback when the first direct
        // instance arrives after caching `rhs` on a non-instance.
        let uncached_lhs = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, cached_hit_shape, 0);
        self.builder
            .ins()
            .brif(uncached_lhs, fallback, &[], done, &[one.into()]);

        self.builder.switch_to_block(walk_next);
        let first_null = self.builder.ins().icmp_imm(IntCC::Equal, first_parent, 0);
        let zero2 = self.builder.ins().iconst(types::I8, 0);
        let check_populate_miss = self.builder.create_block();
        self.builder
            .ins()
            .brif(first_null, done, &[zero2.into()], check_populate_miss, &[]);

        self.builder.switch_to_block(check_populate_miss);
        let uncached_miss = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, cached_miss_shape, 0);
        self.builder.ins().brif(
            uncached_miss,
            fallback,
            &[],
            loop_head,
            &[first_parent.into()],
        );

        self.builder.switch_to_block(loop_head);
        let cursor = self.builder.block_params(loop_head)[0];
        let loop_expected_proto_bits = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            slot_addr,
            offset_of!(InstanceOfSlot, expected_proto_bits) as i32,
        );
        let expected_proto_loop = self
            .builder
            .ins()
            .band_imm(loop_expected_proto_bits, JsValue::JIT_POINTER_MASK as i64);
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
            .icmp(IntCC::Equal, parent, expected_proto_loop);
        let one_loop = self.builder.ins().iconst(types::I8, 1);
        let not_matched = self.builder.create_block();
        self.builder
            .ins()
            .brif(matched, done, &[one_loop.into()], not_matched, &[]);
        self.builder.switch_to_block(not_matched);
        let is_null = self.builder.ins().icmp_imm(IntCC::Equal, parent, 0);
        let zero_loop = self.builder.ins().iconst(types::I8, 0);
        self.builder.ins().brif(
            is_null,
            done,
            &[zero_loop.into()],
            loop_head,
            &[parent.into()],
        );

        self.builder.switch_to_block(fallback);
        let cache_word = self.word(cache_ptr);
        let status = self.helper(
            self.signatures.instance_of,
            instance_of as *const () as usize,
            &[cache_word, lhs.owner, rhs.owner],
        );
        if bit_entry.is_some() {
            self.bump_const_gen();
        }
        let deopt = self.builder.ins().icmp_imm(IntCC::Equal, status, 2);
        let ok = self.builder.create_block();
        self.builder.set_cold_block(ok);
        self.builder.ins().brif(deopt, miss, &[], ok, &[]);
        self.builder.switch_to_block(ok);
        if let Some((mask_var, bit_mask)) = bit_entry {
            let cur_mask = self.builder.use_var(mask_var);
            let cleared = self.builder.ins().band_imm(cur_mask, (!bit_mask) as i64);
            self.builder.def_var(mask_var, cleared);
        }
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
        let prev_cold = std::mem::replace(&mut self.cold, true);
        let value = self.load(
            function,
            None,
            index,
            receiver,
            known_object,
            None,
            None,
            false,
            false,
            miss,
        );
        self.cold = prev_cold;
        self.builder
            .ins()
            .jump(joined, &[value.bits.into(), value.owner.into()]);
        self.builder.switch_to_block(joined);
        Pair::block_params(self.builder, joined)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_array_push(
        &mut self,
        receiver: Pair,
        receiver_ty: KnownType,
        argument: Pair,
        arg_ty: KnownType,
        fast_ptrs: Option<(usize, usize, usize, usize)>,
        meta_addr: usize,
        miss: Block,
    ) -> Pair {
        const SHAPE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
        const STORAGE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage)) as i32;
        const INDEXED_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, indexed_properties)) as i32;
        const EXTENSIBLE_OFFSET: i32 = (JsObject::JIT_PROPERTIES_OFFSET
            + offset_of!(crate::object::Object<()>, extensible))
            as i32;
        const THIN_VEC_CAP_OFFSET: i32 = size_of::<usize>() as i32;

        let Some((array_shape_addr, chain_valid_ptr, array_proto_ptr, object_proto_ptr)) =
            fast_ptrs
        else {
            let meta_ptr = self.word(meta_addr);
            let bits = self.helper(
                self.signatures.array_push,
                array_push as *const () as usize,
                &[receiver.owner, argument.bits, argument.owner, meta_ptr],
            );
            let failed =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, bits, JsValue::null().jit_bits() as i64);
            self.check(failed, miss);
            self.clobber_array_proto_clean();
            return Pair {
                bits,
                owner: self.word(0),
            };
        };

        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let done = self.builder.create_block();
        self.builder.append_block_param(done, WORD);

        if receiver_ty != KnownType::Object {
            let kind = self.kind(receiver.bits);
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
            .band_imm(receiver.bits, JsValue::JIT_POINTER_MASK as i64);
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
        let shape_tag =
            self.builder
                .ins()
                .load(types::I8, MemFlags::trusted(), obj_ptr, SHAPE_OFFSET);
        let not_shared =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, shape_tag, Shape::JIT_SHARED_TAG);
        self.check(not_shared, fallback);
        let shape_ptr = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
        );
        let wrong_shape =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, shape_ptr, array_shape_addr as i64);
        self.check(wrong_shape, fallback);
        let extensible =
            self.builder
                .ins()
                .load(types::I8, MemFlags::trusted(), obj_ptr, EXTENSIBLE_OFFSET);
        let not_extensible = self.builder.ins().icmp_imm(IntCC::Equal, extensible, 0);
        self.check(not_extensible, fallback);

        let cached_clean_var = self
            .array_proto_clean
            .filter(|&(key, _)| key == (chain_valid_ptr, array_proto_ptr, object_proto_ptr))
            .map(|(_, flag)| flag);
        let proto_ok = cached_clean_var.map(|flag| {
            let verify_proto = self.builder.create_block();
            self.builder.set_cold_block(verify_proto);
            let ok = self.builder.create_block();
            let is_clean = self.builder.use_var(flag);
            self.builder
                .ins()
                .brif(is_clean, ok, &[], verify_proto, &[]);
            self.builder.switch_to_block(verify_proto);
            (flag, ok)
        });

        let valid_addr = self.word(chain_valid_ptr);
        let valid = self
            .builder
            .ins()
            .load(types::I8, MemFlags::trusted(), valid_addr, 0);
        let chain_invalid = self.builder.ins().icmp_imm(IntCC::Equal, valid, 0);
        self.check(chain_invalid, fallback);

        for proto_addr in [array_proto_ptr, object_proto_ptr] {
            let proto = self.word(proto_addr);
            let p_borrow = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                proto,
                JsObject::JIT_BORROW_OFFSET as i32,
            );
            let p_borrowed = self.builder.ins().icmp_imm(
                IntCC::NotEqual,
                p_borrow,
                GcRefCell::<ErasedObject>::UNBORROWED as i64,
            );
            self.check(p_borrowed, fallback);
            let p_tag =
                self.builder
                    .ins()
                    .load(types::I8, MemFlags::trusted(), proto, INDEXED_OFFSET);
            let p_not_dense = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThan,
                p_tag,
                IndexedProperties::JIT_DENSE_ELEMENT_TAG,
            );
            self.check(p_not_dense, fallback);
            let p_hdr = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                proto,
                INDEXED_OFFSET + IndexedProperties::JIT_THIN_VEC_OFFSET as i32,
            );
            let p_len = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                p_hdr,
                IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
            );
            let p_nonempty = self.builder.ins().icmp_imm(IntCC::NotEqual, p_len, 0);
            self.check(p_nonempty, fallback);
        }

        if let Some((flag, ok)) = proto_ok {
            let one = self.word(1);
            self.builder.def_var(flag, one);
            self.builder.ins().jump(ok, &[]);
            self.builder.switch_to_block(ok);
        }

        let storage_data = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            STORAGE_OFFSET + ObjectStorage::DATA_OFFSET as i32,
        );
        let len_bits = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), storage_data, 0);
        let len_kind = self.kind(len_bits);
        let len_not_i32 =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, len_kind, JsValue::JIT_INT32_TAG as i64);
        self.check(len_not_i32, fallback);
        let len32 = self.builder.ins().ireduce(types::I32, len_bits);
        let len_invalid = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            len32,
            i64::from(i32::MAX),
        );
        self.check(len_invalid, fallback);
        let len64 = self.builder.ins().uextend(WORD, len32);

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
        let vec_len = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        let len_mismatch = self.builder.ins().icmp(IntCC::NotEqual, vec_len, len64);
        self.check(len_mismatch, fallback);

        let new_len32 = self.builder.ins().iadd_imm(len32, 1);
        let new_len64 = self.builder.ins().iadd_imm(len64, 1);
        let new_len_bits = self.integer_value(new_len32).bits;

        let dense_grow = self.builder.create_block();
        self.builder.set_cold_block(dense_grow);

        let vec_cap = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), hdr, THIN_VEC_CAP_OFFSET);
        let full = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, len64, vec_cap);
        self.check(full, dense_grow);

        let is_el = self.builder.ins().icmp_imm(
            IntCC::Equal,
            tag,
            IndexedProperties::JIT_DENSE_ELEMENT_TAG,
        );
        let dense_el = self.builder.create_block();
        let check_i32 = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_el, dense_el, &[], check_i32, &[]);

        self.builder.switch_to_block(dense_el);
        let arg_known_prim = matches!(
            arg_ty,
            KnownType::Int32
                | KnownType::Float
                | KnownType::Number
                | KnownType::Bool
                | KnownType::Nullish
        ) || matches!(
            arg_ty,
            KnownType::Const(c) if (c & JsValue::JIT_KIND_MASK) < JsValue::JIT_FIRST_POINTER_TAG
        );
        if !arg_known_prim {
            let store_el = self.builder.create_block();
            if arg_ty != KnownType::Object {
                let owns = is_owning(self.builder, argument.bits);
                let retain_obj = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(owns, retain_obj, &[], store_el, &[]);

                self.builder.switch_to_block(retain_obj);
                let arg_kind = self.kind(argument.bits);
                let arg_not_obj = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    arg_kind,
                    JsValue::JIT_FIRST_POINTER_TAG as i64,
                );
                self.check(arg_not_obj, dense_grow);
            }
            let arg_ptr = self
                .builder
                .ins()
                .band_imm(argument.bits, JsValue::JIT_POINTER_MASK as i64);
            let rc = self.builder.ins().load(
                types::I32,
                MemFlags::trusted(),
                arg_ptr,
                JsObject::JIT_REF_COUNT_OFFSET as i32,
            );
            let new_rc = self.builder.ins().iadd_imm(rc, 1);
            let masked_rc = self
                .builder
                .ins()
                .band_imm(new_rc, i64::from(JsObject::JIT_REF_COUNT_MASK));
            let rc_overflow = self.builder.ins().icmp_imm(IntCC::Equal, masked_rc, 0);
            self.check(rc_overflow, dense_grow);
            self.builder.ins().store(
                MemFlags::trusted(),
                new_rc,
                arg_ptr,
                JsObject::JIT_REF_COUNT_OFFSET as i32,
            );
            self.builder.ins().jump(store_el, &[]);
            self.builder.switch_to_block(store_el);
        }

        let offset = self.builder.ins().ishl_imm(len64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        self.builder.ins().store(
            MemFlags::trusted(),
            argument.bits,
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            new_len64,
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        self.builder
            .ins()
            .store(MemFlags::trusted(), new_len_bits, storage_data, 0);
        self.builder.ins().jump(done, &[new_len_bits.into()]);

        self.builder.switch_to_block(check_i32);
        let is_i32 =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, tag, IndexedProperties::JIT_DENSE_I32_TAG);
        let dense_i32 = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_i32, dense_i32, &[], dense_grow, &[]);

        self.builder.switch_to_block(dense_i32);
        if arg_ty != KnownType::Int32 {
            let arg_kind = self.kind(argument.bits);
            let arg_not_i32 = self.builder.ins().icmp_imm(
                IntCC::NotEqual,
                arg_kind,
                JsValue::JIT_INT32_TAG as i64,
            );
            self.check(arg_not_i32, dense_grow);
        }
        let val32 = self.builder.ins().ireduce(types::I32, argument.bits);
        let offset = self.builder.ins().ishl_imm(len64, 2);
        let addr = self.builder.ins().iadd(hdr, offset);
        self.builder.ins().store(
            MemFlags::trusted(),
            val32,
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            new_len64,
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        self.builder
            .ins()
            .store(MemFlags::trusted(), new_len_bits, storage_data, 0);
        self.builder.ins().jump(done, &[new_len_bits.into()]);

        self.builder.switch_to_block(dense_grow);
        let grow_bits = self.helper(
            self.signatures.array_push,
            array_push_dense_grow as *const () as usize,
            &[receiver.owner, argument.bits, argument.owner, new_len_bits],
        );
        let grow_failed =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, grow_bits, JsValue::null().jit_bits() as i64);
        self.check(grow_failed, miss);
        self.builder.ins().jump(done, &[grow_bits.into()]);

        self.builder.switch_to_block(fallback);
        let meta_ptr = self.word(meta_addr);
        let bits = self.helper(
            self.signatures.array_push,
            array_push as *const () as usize,
            &[receiver.owner, argument.bits, argument.owner, meta_ptr],
        );
        let failed =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, bits, JsValue::null().jit_bits() as i64);
        self.check(failed, miss);
        self.clobber_array_proto_clean();
        self.builder.ins().jump(done, &[bits.into()]);

        self.builder.switch_to_block(done);
        let bits = self.builder.block_params(done)[0];
        Pair {
            bits,
            owner: self.word(0),
        }
    }

    fn emit_array_pop(
        &mut self,
        receiver: Pair,
        receiver_ty: KnownType,
        array_shape_addr: usize,
        miss: Block,
    ) -> Pair {
        const SHAPE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
        const STORAGE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage)) as i32;
        const INDEXED_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, indexed_properties)) as i32;
        const ROOTS_LEN_OFFSET: i32 =
            (offset_of!(Activation, roots) + offset_of!(RootSlots, len)) as i32;
        const ROOTS_SLOTS_OFFSET: i64 =
            (offset_of!(Activation, roots) + offset_of!(RootSlots, slots)) as i64;

        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let done = self.builder.create_block();
        self.builder.append_block_param(done, WORD);
        self.builder.append_block_param(done, WORD);

        if receiver_ty != KnownType::Object {
            let kind = self.kind(receiver.bits);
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
            .band_imm(receiver.bits, JsValue::JIT_POINTER_MASK as i64);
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
        let shape_tag =
            self.builder
                .ins()
                .load(types::I8, MemFlags::trusted(), obj_ptr, SHAPE_OFFSET);
        let not_shared =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, shape_tag, Shape::JIT_SHARED_TAG);
        self.check(not_shared, fallback);
        let shape_ptr = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
        );
        let wrong_shape = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            shape_ptr,
            (array_shape_addr - SharedShape::JIT_VALUE_OFFSET) as i64,
        );
        self.check(wrong_shape, fallback);

        let storage_data = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            STORAGE_OFFSET + ObjectStorage::DATA_OFFSET as i32,
        );
        let len_bits = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), storage_data, 0);
        let len_kind = self.kind(len_bits);
        let len_not_i32 =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, len_kind, JsValue::JIT_INT32_TAG as i64);
        self.check(len_not_i32, fallback);
        let len32 = self.builder.ins().ireduce(types::I32, len_bits);
        let len_negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, len32, 0);
        self.check(len_negative, fallback);
        let len64 = self.builder.ins().uextend(WORD, len32);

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
        let vec_len = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        let len_mismatch = self.builder.ins().icmp(IntCC::NotEqual, vec_len, len64);
        self.check(len_mismatch, fallback);

        let is_empty = self.builder.ins().icmp_imm(IntCC::Equal, len64, 0);
        let non_empty = self.builder.create_block();
        let undef = self.word(JsValue::undefined().jit_bits() as usize);
        let no_owner = self.word(0);
        self.builder.ins().brif(
            is_empty,
            done,
            &[undef.into(), no_owner.into()],
            non_empty,
            &[],
        );

        self.builder.switch_to_block(non_empty);
        let new_len32 = self.builder.ins().iadd_imm(len32, -1);
        let new_len64 = self.builder.ins().iadd_imm(len64, -1);
        let new_len_bits = self.integer_value(new_len32).bits;

        let is_el = self.builder.ins().icmp_imm(
            IntCC::Equal,
            tag,
            IndexedProperties::JIT_DENSE_ELEMENT_TAG,
        );
        let dense_el = self.builder.create_block();
        let check_i32 = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_el, dense_el, &[], check_i32, &[]);

        self.builder.switch_to_block(dense_el);
        let offset = self.builder.ins().ishl_imm(new_len64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        let elem_bits = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        let owns = is_owning(self.builder, elem_bits);
        let root_elem = self.builder.create_block();
        let prim_elem = self.builder.create_block();
        self.builder
            .ins()
            .brif(owns, root_elem, &[], prim_elem, &[]);

        self.builder.switch_to_block(root_elem);
        let roots_len =
            self.builder
                .ins()
                .load(WORD, MemFlags::trusted(), self.activation, ROOTS_LEN_OFFSET);
        let roots_full = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            roots_len,
            runtime::MAX_ROOTS as i64,
        );
        self.check(roots_full, fallback);
        let root_off = self.builder.ins().ishl_imm(roots_len, 3);
        let roots_base = self
            .builder
            .ins()
            .iadd_imm(self.activation, ROOTS_SLOTS_OFFSET);
        let root_slot = self.builder.ins().iadd(roots_base, root_off);
        self.builder
            .ins()
            .store(MemFlags::trusted(), elem_bits, root_slot, 0);
        let next_roots_len = self.builder.ins().iadd_imm(roots_len, 1);
        self.builder.ins().store(
            MemFlags::trusted(),
            next_roots_len,
            self.activation,
            ROOTS_LEN_OFFSET,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            new_len64,
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        self.builder
            .ins()
            .store(MemFlags::trusted(), new_len_bits, storage_data, 0);
        self.builder
            .ins()
            .jump(done, &[elem_bits.into(), root_slot.into()]);

        self.builder.switch_to_block(prim_elem);
        self.builder.ins().store(
            MemFlags::trusted(),
            new_len64,
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        self.builder
            .ins()
            .store(MemFlags::trusted(), new_len_bits, storage_data, 0);
        self.builder
            .ins()
            .jump(done, &[elem_bits.into(), no_owner.into()]);

        self.builder.switch_to_block(check_i32);
        let is_i32 =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, tag, IndexedProperties::JIT_DENSE_I32_TAG);
        let dense_i32 = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_i32, dense_i32, &[], fallback, &[]);

        self.builder.switch_to_block(dense_i32);
        let offset = self.builder.ins().ishl_imm(new_len64, 2);
        let addr = self.builder.ins().iadd(hdr, offset);
        let elem32 = self.builder.ins().load(
            types::I32,
            MemFlags::trusted(),
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            new_len64,
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        self.builder
            .ins()
            .store(MemFlags::trusted(), new_len_bits, storage_data, 0);
        let boxed = self.integer_value(elem32);
        self.builder
            .ins()
            .jump(done, &[boxed.bits.into(), boxed.owner.into()]);

        self.builder.switch_to_block(fallback);
        let array_shape = self.word(array_shape_addr);
        let slot = self.stack(size_of::<NativeValue>());
        let out = self.builder.ins().stack_addr(WORD, slot, 0);
        let ok = self.helper(
            self.signatures.array_pop,
            array_pop as *const () as usize,
            &[self.activation, receiver.owner, array_shape, out],
        );
        self.require_nonzero(ok, miss);
        let pair = Pair::load(self.builder, out, 0);
        self.builder
            .ins()
            .jump(done, &[pair.bits.into(), pair.owner.into()]);

        self.builder.switch_to_block(done);
        Pair::block_params(self.builder, done)
    }

    fn load_indexed(
        &mut self,
        object: Pair,
        known_object: bool,
        index: Value,
        transient: bool,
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
        let dense_float = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_el, dense_el, &[], dense_float, &[]);

        self.builder.switch_to_block(dense_el);
        let offset = self.builder.ins().ishl_imm(idx64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        let slot = self
            .builder
            .ins()
            .iadd_imm(addr, IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i64);
        if transient {
            let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
            self.builder.ins().jump(joined, &[bits.into(), slot.into()]);
        } else {
            self.retain_slot(slot, joined, miss);
        }

        self.builder.switch_to_block(dense_float);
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

    #[allow(clippy::too_many_arguments)]
    fn store_indexed(
        &mut self,
        realm: &crate::realm::Realm,
        object: Pair,
        known_object: bool,
        index: Value,
        src_slot: RegSlot,
        src_ty: KnownType,
        miss: Block,
    ) {
        const INDEXED_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, indexed_properties)) as i32;

        let meta = Box::new(ArrayProtoMeta::new(realm));
        let meta_addr = std::ptr::from_ref(&*meta) as usize;
        self.dependencies.array_proto_metas.push(meta);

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
        let dense_float = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_el, dense_el, &[], dense_float, &[]);

        self.builder.switch_to_block(dense_el);
        let src_pair = src_slot.get_pair(self.builder);
        let offset = self.builder.ins().ishl_imm(idx64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        let slot = self
            .builder
            .ins()
            .iadd_imm(addr, IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i64);
        self.emit_write_slot(
            slot,
            src_pair,
            WriteSrcKind::from_reg_type(src_ty),
            false,
            done,
        );

        self.builder.switch_to_block(dense_float);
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
        let meta_ptr = self.word(meta_addr);
        let wrote = self.helper(
            self.signatures.write_indexed,
            write_indexed as *const () as usize,
            &[
                self.activation,
                object.owner,
                index,
                src_fallback.bits,
                src_fallback.owner,
                meta_ptr,
            ],
        );
        self.require_nonzero(wrote, miss);
        self.clobber_array_proto_clean();
        let dirty_write = self.builder.create_block();
        self.builder.set_cold_block(dirty_write);
        let is_dirty = self.builder.ins().icmp_imm(IntCC::NotEqual, wrote, 1);
        self.builder
            .ins()
            .brif(is_dirty, dirty_write, &[], done, &[]);
        self.builder.switch_to_block(dirty_write);
        self.clobber_local_inherited_values();
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
    }

    fn load_lazy_binding(&mut self, lazy: &LazyVmEnvState, bidx: usize) -> Pair {
        let base = (bidx * size_of::<NativeValue>()) as i32;
        let bits = self.builder.ins().stack_load(WORD, lazy.values_slot, base);
        let owner =
            self.builder
                .ins()
                .stack_load(WORD, lazy.values_slot, base + size_of::<u64>() as i32);
        Pair { bits, owner }
    }

    fn store_lazy_binding(&mut self, lazy: &LazyVmEnvState, bidx: usize, value: Pair) {
        let base = (bidx * size_of::<NativeValue>()) as i32;
        self.builder
            .ins()
            .stack_store(value.bits, lazy.values_slot, base);
        self.builder.ins().stack_store(
            value.owner,
            lazy.values_slot,
            base + size_of::<u64>() as i32,
        );
    }

    fn emit_ensure_lazy_vm_env_materialized(
        &mut self,
        frame: &Frame<'_>,
        check_active: bool,
        populate_captured_slots: bool,
    ) {
        const _: () = assert!(
            offset_of!(LazyEnvArgs, this_val) == 0
                && offset_of!(LazyEnvArgs, callee_val) == size_of::<NativeValue>()
        );
        let Some(ref lazy) = frame.lazy_vm_env else {
            return;
        };
        let done = if check_active {
            let active = self.builder.use_var(lazy.active);
            let mat_block = self.builder.create_block();
            if self.cold {
                self.builder.set_cold_block(mat_block);
            }
            let done = self.builder.create_block();
            self.builder.ins().brif(active, done, &[], mat_block, &[]);
            self.builder.switch_to_block(mat_block);
            Some(done)
        } else {
            None
        };
        let init_mask = self.builder.use_var(lazy.init_mask);
        self.builder.ins().stack_store(
            init_mask,
            lazy.args_slot,
            offset_of!(LazyEnvArgs, init_mask) as i32,
        );
        let args_ptr = self.builder.ins().stack_addr(WORD, lazy.args_slot, 0);
        let env_ptr = self.builder.ins().stack_addr(WORD, lazy.env_slot, 0);
        let func_ptr = self.word(std::ptr::from_ref::<Function>(&**frame.function) as usize);
        self.invoke(
            self.signatures.materialize_lazy_vm_env,
            materialize_lazy_vm_env as *const () as usize,
            &[self.activation, func_ptr, env_ptr, args_ptr],
        );
        if populate_captured_slots {
            let one = self.builder.ins().iconst(types::I8, 1);
            self.builder.def_var(lazy.active, one);
            let out_slots_ptr = self.builder.ins().stack_addr(WORD, lazy.out_slots_slot, 0);
            let code = frame.function.code();
            for (&binding, &var) in &frame.captured_slots {
                if let Some(bidx) = frame.function.plan.own_binding_index(code, binding) {
                    let slot = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        out_slots_ptr,
                        (bidx as usize * size_of::<*const JsValue>()) as i32,
                    );
                    self.builder.def_var(var, slot);
                }
            }
            self.invalidate_slot_cache_gc();
        }
        if let Some(done) = done {
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
        }
    }

    fn emit_drop_lazy_vm_env_if_active(&mut self, frame: &Frame<'_>, known_active: bool) {
        let Some(ref lazy) = frame.lazy_vm_env else {
            return;
        };
        if known_active {
            let env_ptr = self.builder.ins().stack_addr(WORD, lazy.env_slot, 0);
            self.invoke(
                self.signatures.drop_lazy_vm_env,
                drop_lazy_vm_env as *const () as usize,
                &[self.activation, env_ptr],
            );
            return;
        }
        let active = self.builder.use_var(lazy.active);
        let drop_block = self.builder.create_block();
        self.builder.set_cold_block(drop_block);
        let done = self.builder.create_block();
        self.builder.ins().brif(active, drop_block, &[], done, &[]);
        self.builder.switch_to_block(drop_block);
        let env_ptr = self.builder.ins().stack_addr(WORD, lazy.env_slot, 0);
        self.invoke(
            self.signatures.drop_lazy_vm_env,
            drop_lazy_vm_env as *const () as usize,
            &[self.activation, env_ptr],
        );
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
    }

    fn load_captured_at(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        binding: usize,
        transient: bool,
        miss: Block,
    ) -> Pair {
        if let Some(ref lazy) = frame.lazy_vm_env
            && let Some(bidx) = frame
                .function
                .plan
                .own_binding_index(frame.function.code(), binding)
        {
            let bidx = bidx as usize;
            let bit_mask = 1_i64 << bidx;
            if !lazy.may_be_materialized[op_index] {
                let mask = self.builder.use_var(lazy.init_mask);
                let initialized = self.builder.ins().band_imm(mask, bit_mask);
                self.require_nonzero(initialized, miss);
                return self.load_lazy_binding(lazy, bidx);
            }
            let active = self.builder.use_var(lazy.active);
            let env_block = self.builder.create_block();
            let ssa_block = self.builder.create_block();
            let done = self.builder.create_block();
            self.builder.append_block_param(done, WORD);
            self.builder.append_block_param(done, WORD);
            self.builder
                .ins()
                .brif(active, env_block, &[], ssa_block, &[]);
            self.builder.switch_to_block(ssa_block);
            let mask = self.builder.use_var(lazy.init_mask);
            let initialized = self.builder.ins().band_imm(mask, bit_mask);
            self.require_nonzero(initialized, miss);
            let ssa_val = self.load_lazy_binding(lazy, bidx);
            self.builder
                .ins()
                .jump(done, &[ssa_val.bits.into(), ssa_val.owner.into()]);
            self.builder.switch_to_block(env_block);
            let env_val = self.load_captured(frame, binding, transient, miss);
            self.builder
                .ins()
                .jump(done, &[env_val.bits.into(), env_val.owner.into()]);
            self.builder.switch_to_block(done);
            return Pair::block_params(self.builder, done);
        }
        self.load_captured(frame, binding, transient, miss)
    }

    fn store_captured_at(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        binding: usize,
        src: Pair,
        src_kind: WriteSrcKind,
        miss: Block,
    ) {
        if let Some(ref lazy) = frame.lazy_vm_env
            && let Some(bidx) = frame
                .function
                .plan
                .own_binding_index(frame.function.code(), binding)
        {
            let bidx = bidx as usize;
            let bit_mask = 1_i64 << bidx;
            if !lazy.may_be_materialized[op_index] {
                let mask = self.builder.use_var(lazy.init_mask);
                let initialized = self.builder.ins().band_imm(mask, bit_mask);
                self.require_nonzero(initialized, miss);
                self.store_lazy_binding(lazy, bidx, src);
                return;
            }
            let active = self.builder.use_var(lazy.active);
            let env_block = self.builder.create_block();
            let ssa_block = self.builder.create_block();
            let done = self.builder.create_block();
            self.builder
                .ins()
                .brif(active, env_block, &[], ssa_block, &[]);
            self.builder.switch_to_block(ssa_block);
            let mask = self.builder.use_var(lazy.init_mask);
            let initialized = self.builder.ins().band_imm(mask, bit_mask);
            self.require_nonzero(initialized, miss);
            self.store_lazy_binding(lazy, bidx, src);
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(env_block);
            self.store_captured(frame, binding, src, src_kind, miss);
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
            return;
        }
        self.store_captured(frame, binding, src, src_kind, miss);
    }

    fn init_own_binding_at(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        binding: usize,
        value: Pair,
        miss: Block,
    ) {
        if let Some(ref lazy) = frame.lazy_vm_env {
            let bidx = frame
                .function
                .plan
                .own_binding_index(frame.function.code(), binding)
                .expect("lazy own binding") as usize;
            let bit_mask = 1_i64 << bidx;
            if !lazy.may_be_materialized[op_index] {
                self.store_lazy_binding(lazy, bidx, value);
                let mask = self.builder.use_var(lazy.init_mask);
                let next_mask = self.builder.ins().bor_imm(mask, bit_mask);
                self.builder.def_var(lazy.init_mask, next_mask);
                return;
            }
            let active = self.builder.use_var(lazy.active);
            let env_block = self.builder.create_block();
            let ssa_block = self.builder.create_block();
            let done = self.builder.create_block();
            self.builder
                .ins()
                .brif(active, env_block, &[], ssa_block, &[]);
            self.builder.switch_to_block(ssa_block);
            self.store_lazy_binding(lazy, bidx, value);
            let mask = self.builder.use_var(lazy.init_mask);
            let next_mask = self.builder.ins().bor_imm(mask, bit_mask);
            self.builder.def_var(lazy.init_mask, next_mask);
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(env_block);
            let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
            let binding_word = self.word(binding);
            let slot = self.helper(
                self.signatures.global,
                init_frame_binding as *const () as usize,
                &[
                    self.activation,
                    function,
                    binding_word,
                    value.bits,
                    value.owner,
                ],
            );
            self.require_nonzero(slot, miss);
            if let Some(&var) = frame.captured_slots.get(&binding) {
                self.builder.def_var(var, slot);
                self.nonzero.push(slot);
            }
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
            return;
        }
        let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
        let binding_word = self.word(binding);
        let slot = self.helper(
            self.signatures.global,
            init_frame_binding as *const () as usize,
            &[
                self.activation,
                function,
                binding_word,
                value.bits,
                value.owner,
            ],
        );
        self.require_nonzero(slot, miss);
        if let Some(&var) = frame.captured_slots.get(&binding) {
            self.builder.def_var(var, slot);
            self.nonzero.push(slot);
        }
    }

    fn def_var_own_binding_at(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        binding: usize,
        miss: Block,
    ) {
        if let Some(ref lazy) = frame.lazy_vm_env {
            let bidx = frame
                .function
                .plan
                .own_binding_index(frame.function.code(), binding)
                .expect("lazy own binding") as usize;
            let bit_mask = 1_i64 << bidx;
            if !lazy.may_be_materialized[op_index] {
                // `values_slot[bidx]` is pre-initialized to `undefined` in the
                // prologue, so marking bit `bidx` initialized preserves any
                // prior parameter value and yields `undefined` otherwise.
                let mask = self.builder.use_var(lazy.init_mask);
                let next_mask = self.builder.ins().bor_imm(mask, bit_mask);
                self.builder.def_var(lazy.init_mask, next_mask);
                return;
            }
            let active = self.builder.use_var(lazy.active);
            let env_block = self.builder.create_block();
            let ssa_block = self.builder.create_block();
            let done = self.builder.create_block();
            self.builder
                .ins()
                .brif(active, env_block, &[], ssa_block, &[]);
            self.builder.switch_to_block(ssa_block);
            let mask = self.builder.use_var(lazy.init_mask);
            let next_mask = self.builder.ins().bor_imm(mask, bit_mask);
            self.builder.def_var(lazy.init_mask, next_mask);
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(env_block);
            let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
            let binding_word = self.word(binding);
            let slot = self.helper(
                self.signatures.captured,
                def_var_binding as *const () as usize,
                &[self.activation, function, binding_word],
            );
            self.require_nonzero(slot, miss);
            if let Some(&var) = frame.captured_slots.get(&binding) {
                self.builder.def_var(var, slot);
                self.nonzero.push(slot);
            }
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
            self.clobber_global_values();
            self.invalidate_slot_cache_all();
            return;
        }
        let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
        let binding_word = self.word(binding);
        let slot = self.helper(
            self.signatures.captured,
            def_var_binding as *const () as usize,
            &[self.activation, function, binding_word],
        );
        self.require_nonzero(slot, miss);
        if let Some(&var) = frame.captured_slots.get(&binding) {
            self.builder.def_var(var, slot);
            self.nonzero.push(slot);
        }
        self.clobber_global_values();
        self.invalidate_slot_cache_all();
    }

    fn fetch_captured_slot(
        &mut self,
        function: &Gc<Function>,
        callee: Pair,
        binding: usize,
        miss: Block,
    ) -> Value {
        let use_frame_env = function.code().has_function_scope()
            && !function.plan.is_outer_captured(function.code(), binding);
        let function = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
        let binding = self.word(binding);
        let slot = if use_frame_env {
            self.helper(
                self.signatures.captured,
                frame_captured_slot as *const () as usize,
                &[self.activation, function, binding],
            )
        } else {
            self.helper(
                self.signatures.captured,
                captured_slot as *const () as usize,
                &[function, callee.owner, binding],
            )
        };
        self.require_nonzero(slot, miss);
        slot
    }

    fn load_captured_batch_slot(
        &mut self,
        batch: &CapturedBatch,
        callee: Pair,
        offset: i32,
        on_fallback: impl FnOnce(&mut Self) -> Value,
    ) -> Value {
        let base = self.builder.use_var(batch.base_var);
        let fast = self.builder.create_block();
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let done = self.builder.create_block();
        self.builder.append_block_param(done, WORD);
        self.builder.ins().brif(base, fast, &[], slow, &[]);
        self.builder.switch_to_block(fast);
        let loaded = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), base, offset);
        self.builder.ins().jump(done, &[loaded.into()]);
        self.builder.switch_to_block(slow);
        let cache_ptr = self.word(batch.cache_addr);
        let cached_callee = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cache_ptr,
            offset_of!(CapturedSlotsCache, callee_bits) as i32,
        );
        let cached_gen = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cache_ptr,
            offset_of!(CapturedSlotsCache, generation) as i32,
        );
        let gen_ptr = self.word(self.const_gen_addr);
        let cur_gen = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), gen_ptr, 0);
        let callee_eq = self
            .builder
            .ins()
            .icmp(IntCC::Equal, cached_callee, callee.bits);
        let gen_eq = self.builder.ins().icmp(IntCC::Equal, cached_gen, cur_gen);
        let hit_cond = self.builder.ins().band(callee_eq, gen_eq);
        let cache_hit = self.builder.create_block();
        let cache_miss = self.builder.create_block();
        self.builder.set_cold_block(cache_miss);
        self.builder
            .ins()
            .brif(hit_cond, cache_hit, &[], cache_miss, &[]);
        self.builder.switch_to_block(cache_hit);
        let slots_base = self.word(batch.slots_addr);
        self.builder.def_var(batch.base_var, slots_base);
        let hit_slot = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), slots_base, offset);
        self.builder.ins().jump(done, &[hit_slot.into()]);
        self.builder.switch_to_block(cache_miss);
        let function_word = self.word(batch.function_word);
        let list_ptr = self.word(batch.list_ptr);
        let local_ptr = match batch.local_slots {
            Some(stack_slot) => self.builder.ins().stack_addr(WORD, stack_slot, 0),
            None => self.word(0),
        };
        let ret = self.helper(
            self.signatures.fetch_captured_batch,
            fetch_captured_slots_batch_cached as *const () as usize,
            &[
                self.activation,
                function_word,
                callee.bits,
                callee.owner,
                list_ptr,
                cache_ptr,
                local_ptr,
            ],
        );
        let miss_ok = self.builder.create_block();
        let miss_fallback = self.builder.create_block();
        self.builder.set_cold_block(miss_fallback);
        self.builder
            .ins()
            .brif(ret, miss_ok, &[], miss_fallback, &[]);
        self.builder.switch_to_block(miss_ok);
        self.builder.def_var(batch.base_var, ret);
        let miss_slot = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), ret, offset);
        self.builder.ins().jump(done, &[miss_slot.into()]);
        self.builder.switch_to_block(miss_fallback);
        let fetched = on_fallback(self);
        self.builder.ins().jump(done, &[fetched.into()]);
        self.builder.switch_to_block(done);
        let resolved = self.builder.block_params(done)[0];
        self.nonzero.push(resolved);
        resolved
    }

    fn resolve_captured_slot(&mut self, frame: &Frame<'_>, binding: usize, miss: Block) -> Value {
        if let Some(batch) = &frame.captured_batch
            && let Some(&idx) = batch.indices.get(&binding)
        {
            let offset = (idx * size_of::<*const JsValue>()) as i32;
            return self.load_captured_batch_slot(batch, frame.inputs[1], offset, |this| {
                this.fetch_captured_slot(frame.function, frame.inputs[1], binding, miss)
            });
        }
        if let Some(&var) = frame.captured_slots.get(&binding) {
            let cached = self.builder.use_var(var);
            let done = self.builder.create_block();
            self.builder.append_block_param(done, WORD);
            let slow = self.builder.create_block();
            self.builder.set_cold_block(slow);
            self.builder
                .ins()
                .brif(cached, done, &[cached.into()], slow, &[]);
            self.builder.switch_to_block(slow);
            let fetched = self.fetch_captured_slot(frame.function, frame.inputs[1], binding, miss);
            self.builder.def_var(var, fetched);
            self.nonzero.push(fetched);
            self.builder.ins().jump(done, &[fetched.into()]);
            self.builder.switch_to_block(done);
            let resolved = self.builder.block_params(done)[0];
            self.nonzero.push(resolved);
            self.builder.def_var(var, resolved);
            resolved
        } else {
            self.fetch_captured_slot(frame.function, frame.inputs[1], binding, miss)
        }
    }

    fn load_captured(
        &mut self,
        frame: &Frame<'_>,
        binding: usize,
        transient: bool,
        miss: Block,
    ) -> Pair {
        let slot = self.resolve_captured_slot(frame, binding, miss);
        self.event(11);
        if transient {
            let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
            Pair { bits, owner: slot }
        } else {
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, WORD);
            self.builder.append_block_param(joined, WORD);
            self.retain_slot(slot, joined, miss);
            self.builder.switch_to_block(joined);
            Pair::block_params(self.builder, joined)
        }
    }

    fn store_captured(
        &mut self,
        frame: &Frame<'_>,
        binding: usize,
        src: Pair,
        src_kind: WriteSrcKind,
        miss: Block,
    ) {
        if frame.captured_slots.contains_key(&binding)
            || frame
                .captured_batch
                .as_ref()
                .is_some_and(|batch| batch.indices.contains_key(&binding))
        {
            let slot = self.resolve_captured_slot(frame, binding, miss);
            let done = self.builder.create_block();
            self.emit_write_slot(slot, src, src_kind, false, done);
            self.builder.switch_to_block(done);
            return;
        }
        let use_frame_env = frame.function.code().has_function_scope()
            && !frame
                .function
                .plan
                .is_outer_captured(frame.function.code(), binding);
        let function = self.word(std::ptr::from_ref::<Function>(&**frame.function) as usize);
        let binding = self.word(binding);
        let wrote = if use_frame_env {
            self.helper(
                self.signatures.runtime_call,
                frame_write_captured as *const () as usize,
                &[self.activation, function, binding, src.bits, src.owner],
            )
        } else {
            self.helper(
                self.signatures.runtime_call,
                write_captured as *const () as usize,
                &[
                    function,
                    frame.inputs[1].owner,
                    binding,
                    src.bits,
                    src.owner,
                ],
            )
        };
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
        self.retain_slot_impl(slot, joined, miss, self.cold);
    }

    fn retain_slot_impl(&mut self, slot: Value, joined: Block, miss: Block, cold: bool) {
        let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
        let owns = is_owning(self.builder, bits);
        let root = self.builder.create_block();
        if cold {
            self.builder.set_cold_block(root);
        }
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
        if cold {
            self.builder.set_cold_block(borrowed);
        }
        let clone = self.builder.create_block();
        self.builder.set_cold_block(clone);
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

    fn retain_cached_pair(&mut self, cached: Pair, miss: Block) -> Pair {
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        self.builder.append_block_param(joined, WORD);
        let owns = is_owning(self.builder, cached.bits);
        let root = self.builder.create_block();
        let none = self.word(0);
        self.builder
            .ins()
            .brif(owns, root, &[], joined, &[cached.bits.into(), none.into()]);
        self.builder.switch_to_block(root);
        let kind = self.kind(cached.bits);
        let is_object =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, kind, JsValue::JIT_FIRST_POINTER_TAG as i64);
        let borrowed = self.builder.create_block();
        let clone = self.builder.create_block();
        self.builder.set_cold_block(clone);
        self.builder
            .ins()
            .brif(is_object, borrowed, &[], clone, &[]);
        self.builder.switch_to_block(borrowed);
        let owner = self.borrow_object(cached.bits, miss);
        self.event(5);
        self.builder
            .ins()
            .jump(joined, &[cached.bits.into(), owner.into()]);
        self.builder.switch_to_block(clone);
        self.require_nonzero(cached.owner, miss);
        let owner = self.helper(
            self.signatures.clone,
            runtime::clone_root as *const () as usize,
            &[self.activation, cached.owner],
        );
        self.require_nonzero(owner, miss);
        self.builder
            .ins()
            .jump(joined, &[cached.bits.into(), owner.into()]);
        self.builder.switch_to_block(joined);
        Pair::block_params(self.builder, joined)
    }

    fn object_roots_ptr(&mut self) -> Value {
        self.objects
    }

    fn root_count<const OBJECTS: bool>(&mut self) -> Value {
        if OBJECTS {
            let objects = self.object_roots_ptr();
            self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                objects,
                offset_of!(ObjectRoots, len) as i32,
            )
        } else {
            self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                self.activation,
                (offset_of!(Activation, roots) + offset_of!(RootSlots, len)) as i32,
            )
        }
    }

    fn root_slot<const OBJECTS: bool>(&mut self, index: Value) -> Value {
        let offset = self
            .builder
            .ins()
            .imul_imm(index, size_of::<JsValue>() as i64);
        let slots = if OBJECTS {
            let objects = self.object_roots_ptr();
            self.builder
                .ins()
                .iadd_imm(objects, offset_of!(ObjectRoots, slots) as i64)
        } else {
            self.builder.ins().iadd_imm(
                self.activation,
                (offset_of!(Activation, roots) + offset_of!(RootSlots, slots)) as i64,
            )
        };
        self.builder.ins().iadd(slots, offset)
    }

    fn set_object_count(&mut self, count: Value) {
        let objects = self.object_roots_ptr();
        self.builder.ins().store(
            MemFlags::trusted(),
            count,
            objects,
            offset_of!(ObjectRoots, len) as i32,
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
        const HIGH_WATER: i64 = (runtime::MAX_ROOTS / 2) as i64;
        const URGENT_WATER: i64 = (runtime::MAX_ROOTS - 128) as i64;
        const MIN_GROWTH: i64 = 128;
        const _: () = assert!((runtime::MAX_ROOTS / 2).is_power_of_two());

        let obj_count = self.root_count::<true>();
        let owned_count = self.root_count::<false>();
        let combined = self.builder.ins().bor(obj_count, owned_count);
        let any_high =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, combined, HIGH_WATER);
        let done = self.builder.create_block();
        let check_compact = self.builder.create_block();
        self.builder.set_cold_block(check_compact);
        self.builder
            .ins()
            .brif(any_high, check_compact, &[], done, &[]);

        self.builder.switch_to_block(check_compact);
        let obj_high =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, obj_count, HIGH_WATER);
        let obj_grew = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, obj_count, object_base);
        let obj_diff = self.builder.ins().isub(obj_count, object_base);
        let obj_batch =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, obj_diff, MIN_GROWTH);
        let obj_urgent =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, obj_count, URGENT_WATER);
        let obj_trigger = self.builder.ins().bor(obj_batch, obj_urgent);
        let obj_need = self.builder.ins().band(obj_high, obj_grew);
        let obj_need = self.builder.ins().band(obj_need, obj_trigger);
        let owned_high =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, owned_count, HIGH_WATER);
        let owned_grew =
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, owned_count, owned_base);
        let owned_diff = self.builder.ins().isub(owned_count, owned_base);
        let owned_batch =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, owned_diff, MIN_GROWTH);
        let owned_urgent = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            owned_count,
            URGENT_WATER,
        );
        let owned_trigger = self.builder.ins().bor(owned_batch, owned_urgent);
        let owned_need = self.builder.ins().band(owned_high, owned_grew);
        let owned_need = self.builder.ins().band(owned_need, owned_trigger);
        let needs_compact = self.builder.ins().bor(obj_need, owned_need);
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
        let target_idx = frame
            .function
            .plan
            .operations
            .binary_search_by_key(&target, |op| op.pc)
            .expect("loop compaction target");
        let target_classes = frame.classes.state(target_idx);
        let mut slots = Vec::with_capacity(frame.registers.len() + depth + 1);
        let mut seen_virtuals: FxHashSet<u32> = FxHashSet::default();
        for (index, slot) in frame.registers.iter().enumerate() {
            if live & (1_u64 << index) != 0 {
                if let Some(vobj) = frame.virtual_of(target_classes[index]) {
                    if seen_virtuals.insert(vobj.id) {
                        slots.extend(vobj.fields.iter().copied());
                        if let Some(ref def) = vobj.deferred {
                            slots.extend(def.fields.iter().copied());
                        }
                    }
                } else if let RegSlot::Boxed(slot) = *slot {
                    slots.push(slot);
                }
            }
        }
        for (slot_idx, &slot) in frame.operands[..depth].iter().enumerate() {
            if let Some(vobj) = frame.virtual_of(target_classes[MAX_REGISTERS + slot_idx]) {
                if seen_virtuals.insert(vobj.id) {
                    slots.extend(vobj.fields.iter().copied());
                    if let Some(ref def) = vobj.deferred {
                        slots.extend(def.fields.iter().copied());
                    }
                }
            } else {
                slots.push(slot);
            }
        }
        if let Some(vobj) = frame.virtual_of(target_classes[ACCUMULATOR_LOCATION]) {
            if seen_virtuals.insert(vobj.id) {
                slots.extend(vobj.fields.iter().copied());
                if let Some(ref def) = vobj.deferred {
                    slots.extend(def.fields.iter().copied());
                }
            }
        } else {
            slots.push(frame.accumulator);
        }
        let lazy_own_count = frame.lazy_vm_env.as_ref().map_or(0, |lazy| lazy.own_count);
        debug_assert!(slots.len() + lazy_own_count <= MAX_LIVE_OWNERS);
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
        if let Some(ref lazy) = frame.lazy_vm_env {
            let base_idx = slots.len();
            for bidx in 0..lazy.own_count {
                let owner = self.builder.ins().stack_load(
                    WORD,
                    lazy.values_slot,
                    (bidx * size_of::<NativeValue>() + size_of::<u64>()) as i32,
                );
                self.builder.ins().store(
                    MemFlags::trusted(),
                    owner,
                    buf,
                    ((base_idx + bidx) * size_of::<*const JsValue>()) as i32,
                );
            }
        }
        let len = self.word(slots.len() + lazy_own_count);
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
        if let Some(ref lazy) = frame.lazy_vm_env {
            let base_idx = slots.len();
            for bidx in 0..lazy.own_count {
                let updated = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    buf,
                    ((base_idx + bidx) * size_of::<*const JsValue>()) as i32,
                );
                self.builder.ins().stack_store(
                    updated,
                    lazy.values_slot,
                    (bidx * size_of::<NativeValue>() + size_of::<u64>()) as i32,
                );
            }
        }
        self.clobber_global_value_slots();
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
        if ty.is_object() {
            if !cfg!(feature = "annex-b") {
                return self.builder.ins().iconst(types::I8, 1);
            }
            let pair = slot.get_pair(self.builder);
            let is_dda = self.object_is_html_dda(pair.bits);
            return self.builder.ins().icmp_imm(IntCC::Equal, is_dda, 0);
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
        let prev_cold = std::mem::replace(&mut self.cold, true);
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
        self.cold = prev_cold;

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
        self.builder.set_cold_block(double);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I32);
        self.builder
            .ins()
            .brif(is_integer, joined, &[integer.into()], double, &[]);
        self.builder.switch_to_block(double);
        let prev_cold = std::mem::replace(&mut self.cold, true);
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
        self.cold = prev_cold;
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

    /// Loads `object.vtable().is_html_dda` (`0` or `1` as `I8`) from a known-object NaN-boxed word.
    fn object_is_html_dda(&mut self, bits: Value) -> Value {
        let ptr = self
            .builder
            .ins()
            .band_imm(bits, JsValue::JIT_POINTER_MASK as i64);
        let vtable = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            ptr,
            JsObject::JIT_VTABLE_OFFSET as i32,
        );
        self.builder.ins().load(
            types::I8,
            MemFlags::trusted(),
            vtable,
            offset_of!(InternalObjectMethods, is_html_dda) as i32,
        )
    }

    /// Evaluates `value == null` (identical to `value == undefined`) inline, including Annex B
    /// `[[IsHTMLDDA]]` objects without invoking the C equality helper.
    fn loose_eq_nullish(&mut self, slot: RegSlot, ty: KnownType) -> Value {
        if ty.is_nullish() {
            return self.builder.ins().iconst(types::I8, 1);
        }
        if ty.is_number()
            || ty.is_bool()
            || matches!(ty.kind(), KnownType::String | KnownType::TypeName)
        {
            return self.builder.ins().iconst(types::I8, 0);
        }
        let pair = slot.get_pair(self.builder);
        if ty.is_object() {
            if !cfg!(feature = "annex-b") {
                return self.builder.ins().iconst(types::I8, 0);
            }
            return self.object_is_html_dda(pair.bits);
        }
        let kind = self.kind(pair.bits);
        let is_nullish =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, kind, JsValue::null().jit_bits() as i64);
        if !cfg!(feature = "annex-b") {
            return is_nullish;
        }
        let is_obj =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, kind, JsValue::JIT_FIRST_POINTER_TAG as i64);
        let obj_block = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.append_block_param(done, types::I8);
        self.builder
            .ins()
            .brif(is_obj, obj_block, &[], done, &[is_nullish.into()]);
        self.builder.switch_to_block(obj_block);
        let is_dda = self.object_is_html_dda(pair.bits);
        self.builder.ins().jump(done, &[is_dda.into()]);
        self.builder.switch_to_block(done);
        self.builder.block_params(done)[0]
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
        if cfg!(feature = "annex-b") {
            let is_object = self
                .builder
                .ins()
                .icmp_imm(IntCC::Equal, kind, object as i64);
            let obj_block = self.builder.create_block();
            let non_obj = self.builder.create_block();
            self.builder
                .ins()
                .brif(is_object, obj_block, &[], non_obj, &[]);
            self.builder.switch_to_block(obj_block);
            let is_dda = self.object_is_html_dda(value.bits);
            let obj_truth = self.builder.ins().icmp_imm(IntCC::Equal, is_dda, 0);
            self.builder.ins().jump(joined, &[obj_truth.into()]);
            self.builder.switch_to_block(non_obj);
        }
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
        if left_ty == KnownType::TypeName && right_ty == KnownType::TypeName {
            let left = left_slot.get_pair(self.builder);
            let right = right_slot.get_pair(self.builder);
            return self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
        }
        if !matches!(mode, Equality::Value) && left_ty.is_number() && right_ty.is_number() {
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
        if matches!(mode, Equality::Strict) && (left_ty.is_number() || right_ty.is_number()) {
            let (known_slot, known_ty, other_slot) = if left_ty.is_number() {
                (left_slot, left_ty, right_slot)
            } else {
                (right_slot, right_ty, left_slot)
            };
            let other = other_slot.get_pair(self.builder);
            let other_kind = self.kind(other.bits);
            let is_num = self.builder.ins().icmp_imm(
                IntCC::UnsignedLessThanOrEqual,
                other_kind,
                JsValue::JIT_INT32_TAG as i64,
            );
            let num_block = self.builder.create_block();
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, types::I8);
            let zero = self.builder.ins().iconst(types::I8, 0);
            self.builder
                .ins()
                .brif(is_num, num_block, &[], joined, &[zero.into()]);
            self.builder.switch_to_block(num_block);
            let known_f64 = self.read_f64(known_slot, known_ty, miss);
            let other_f64 = self.number_unchecked(other);
            let eq = self
                .builder
                .ins()
                .fcmp(FloatCC::Equal, known_f64, other_f64);
            self.builder.ins().jump(joined, &[eq.into()]);
            self.builder.switch_to_block(joined);
            return self.builder.block_params(joined)[0];
        }
        if matches!(mode, Equality::Loose) {
            if left_ty.is_nullish() {
                return self.loose_eq_nullish(right_slot, right_ty);
            }
            if right_ty.is_nullish() {
                return self.loose_eq_nullish(left_slot, left_ty);
            }
            if left_ty.is_object() && right_ty.is_object() {
                let left = left_slot.get_pair(self.builder);
                let right = right_slot.get_pair(self.builder);
                return self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
            }
            if left_ty.is_int32() || right_ty.is_int32() {
                let left = left_slot.get_pair(self.builder);
                let right = right_slot.get_pair(self.builder);
                let (known_slot, known_ty, other) = if left_ty.is_int32() {
                    (left_slot, left_ty, right)
                } else {
                    (right_slot, right_ty, left)
                };
                let other_kind = self.kind(other.bits);
                let is_i32 = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    other_kind,
                    JsValue::JIT_INT32_TAG as i64,
                );
                let is_nullish = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    other_kind,
                    JsValue::null().jit_bits() as i64,
                );
                let fast = self.builder.ins().bor(is_i32, is_nullish);
                let result = self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
                let check_float = self.builder.create_block();
                let float_block = self.builder.create_block();
                let slow = self.builder.create_block();
                self.builder.set_cold_block(slow);
                let joined = self.builder.create_block();
                self.builder.append_block_param(joined, types::I8);
                self.builder
                    .ins()
                    .brif(fast, joined, &[result.into()], check_float, &[]);
                self.builder.switch_to_block(check_float);
                let is_float = self.builder.ins().icmp_imm(
                    IntCC::UnsignedLessThan,
                    other_kind,
                    JsValue::JIT_INT32_TAG as i64,
                );
                self.builder
                    .ins()
                    .brif(is_float, float_block, &[], slow, &[]);
                self.builder.switch_to_block(float_block);
                let known_f64 = self.read_f64(known_slot, known_ty, miss);
                let other_f64 = self
                    .builder
                    .ins()
                    .bitcast(types::F64, MemFlags::new(), other.bits);
                let eq = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::Equal, known_f64, other_f64);
                self.builder.ins().jump(joined, &[eq.into()]);
                self.builder.switch_to_block(slow);
                let helper_res = self.equality_helper(left, right, mode, miss);
                self.builder.ins().jump(joined, &[helper_res.into()]);
                self.builder.switch_to_block(joined);
                return self.builder.block_params(joined)[0];
            }
            if left_ty.is_object() || right_ty.is_object() {
                let left = left_slot.get_pair(self.builder);
                let right = right_slot.get_pair(self.builder);
                let (obj, other) = if left_ty.is_object() {
                    (left, right)
                } else {
                    (right, left)
                };
                let other_kind = self.kind(other.bits);
                let is_obj = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    other_kind,
                    JsValue::JIT_FIRST_POINTER_TAG as i64,
                );
                let is_nullish = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    other_kind,
                    JsValue::null().jit_bits() as i64,
                );
                let same_word = self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
                if !cfg!(feature = "annex-b") {
                    let fast = self.builder.ins().bor(is_obj, is_nullish);
                    return self.guarded_equality(left, right, mode, miss, fast, same_word);
                }
                let not_obj = self.builder.create_block();
                let null_block = self.builder.create_block();
                let slow = self.builder.create_block();
                self.builder.set_cold_block(slow);
                let joined = self.builder.create_block();
                self.builder.append_block_param(joined, types::I8);
                self.builder
                    .ins()
                    .brif(is_obj, joined, &[same_word.into()], not_obj, &[]);
                self.builder.switch_to_block(not_obj);
                self.builder
                    .ins()
                    .brif(is_nullish, null_block, &[], slow, &[]);
                self.builder.switch_to_block(null_block);
                let is_dda = self.object_is_html_dda(obj.bits);
                self.builder.ins().jump(joined, &[is_dda.into()]);
                self.builder.switch_to_block(slow);
                let helper_res = self.equality_helper(left, right, mode, miss);
                self.builder.ins().jump(joined, &[helper_res.into()]);
                self.builder.switch_to_block(joined);
                return self.builder.block_params(joined)[0];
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
        let obj_tag = JsValue::JIT_FIRST_POINTER_TAG as i64;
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
        let same_word = self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
        let non_float = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            left_kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        let identical_non_float = self.builder.ins().band(same_word, non_float);
        fast = self.builder.ins().bor(fast, identical_non_float);
        let result = self.builder.ins().bor(same_word, both_nullish);
        if !cfg!(feature = "annex-b") {
            let nullish = self.builder.ins().bor(left_nullish, right_nullish);
            fast = self.builder.ins().bor(fast, nullish);
            return self.guarded_numeric_equality(
                left, right, left_kind, right_kind, mode, miss, fast, result,
            );
        }
        let left_obj = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, left_kind, obj_tag);
        let right_obj = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, right_kind, obj_tag);
        let left_non_obj = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, left_kind, obj_tag);
        let right_non_obj = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, right_kind, obj_tag);
        let left_null_non_obj = self.builder.ins().band(left_nullish, right_non_obj);
        let right_null_non_obj = self.builder.ins().band(right_nullish, left_non_obj);
        let null_non_obj = self
            .builder
            .ins()
            .bor(left_null_non_obj, right_null_non_obj);
        fast = self.builder.ins().bor(fast, null_non_obj);

        let fallback = self.builder.create_block();
        let num_block = self.builder.create_block();
        let check_dda = self.builder.create_block();
        let dda_block = self.builder.create_block();
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);
        self.builder
            .ins()
            .brif(fast, joined, &[result.into()], fallback, &[]);
        self.builder.switch_to_block(fallback);
        let left_num = self.builder.ins().icmp_imm(
            IntCC::UnsignedLessThanOrEqual,
            left_kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        let right_num = self.builder.ins().icmp_imm(
            IntCC::UnsignedLessThanOrEqual,
            right_kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        let both_num = self.builder.ins().band(left_num, right_num);
        self.builder
            .ins()
            .brif(both_num, num_block, &[], check_dda, &[]);
        self.builder.switch_to_block(num_block);
        let l_f64 = self.number_unchecked(left);
        let r_f64 = self.number_unchecked(right);
        let num_eq = self.builder.ins().fcmp(FloatCC::Equal, l_f64, r_f64);
        self.builder.ins().jump(joined, &[num_eq.into()]);
        self.builder.switch_to_block(check_dda);
        let left_null_obj = self.builder.ins().band(left_nullish, right_obj);
        let right_null_obj = self.builder.ins().band(right_nullish, left_obj);
        let null_vs_obj = self.builder.ins().bor(left_null_obj, right_null_obj);
        self.builder
            .ins()
            .brif(null_vs_obj, dda_block, &[], slow, &[]);
        self.builder.switch_to_block(dda_block);
        let obj_bits = self
            .builder
            .ins()
            .select(left_null_obj, right.bits, left.bits);
        let is_dda = self.object_is_html_dda(obj_bits);
        self.builder.ins().jump(joined, &[is_dda.into()]);
        self.builder.switch_to_block(slow);
        let helper_res = self.equality_helper(left, right, mode, miss);
        self.builder.ins().jump(joined, &[helper_res.into()]);
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }

    fn word_equality(&mut self, left: Pair, right: Pair, mode: Equality, miss: Block) -> Value {
        let left_kind = self.kind(left.bits);
        let right_kind = self.kind(right.bits);
        // Either boolean, nullish or object operand determines equality by
        // its exact word. Any non-number (boolean..=bigint) paired with a
        // different kind is also unequal without calling the helper.
        // Numbers can use exact word equality when both are int32.
        let boolean = JsValue::from(false).jit_bits();
        let object = JsValue::JIT_FIRST_POINTER_TAG;
        let non_num_max = JsValue::JIT_STRING_TAG
            + (JsValue::JIT_STRING_TAG - JsValue::JIT_FIRST_POINTER_TAG) * 2;
        let left_word = self.kind_range(left_kind, boolean, object);
        let right_word = self.kind_range(right_kind, boolean, object);
        let word = self.builder.ins().bor(left_word, right_word);
        let left_non_num = self.kind_range(left_kind, boolean, non_num_max);
        let right_non_num = self.kind_range(right_kind, boolean, non_num_max);
        let any_non_num = self.builder.ins().bor(left_non_num, right_non_num);
        let diff_kind = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, left_kind, right_kind);
        let diff_non_num = self.builder.ins().band(any_non_num, diff_kind);
        let left_int =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, left_kind, JsValue::JIT_INT32_TAG as i64);
        let right_int =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, right_kind, JsValue::JIT_INT32_TAG as i64);
        let both_int = self.builder.ins().band(left_int, right_int);
        let fast = self.builder.ins().bor(word, diff_non_num);
        let fast = self.builder.ins().bor(fast, both_int);
        let result = self.builder.ins().icmp(IntCC::Equal, left.bits, right.bits);
        let non_float = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            left_kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        let identical_non_float = self.builder.ins().band(result, non_float);
        let fast = self.builder.ins().bor(fast, identical_non_float);
        if matches!(mode, Equality::Strict) {
            self.guarded_numeric_equality(
                left, right, left_kind, right_kind, mode, miss, fast, result,
            )
        } else {
            self.guarded_equality(left, right, mode, miss, fast, result)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn guarded_numeric_equality(
        &mut self,
        left: Pair,
        right: Pair,
        left_kind: Value,
        right_kind: Value,
        mode: Equality,
        miss: Block,
        fast: Value,
        result: Value,
    ) -> Value {
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let num_block = self.builder.create_block();
        self.builder.set_cold_block(num_block);
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, types::I8);
        self.builder
            .ins()
            .brif(fast, joined, &[result.into()], fallback, &[]);
        self.builder.switch_to_block(fallback);
        let left_num = self.builder.ins().icmp_imm(
            IntCC::UnsignedLessThanOrEqual,
            left_kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        let right_num = self.builder.ins().icmp_imm(
            IntCC::UnsignedLessThanOrEqual,
            right_kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        let both_num = self.builder.ins().band(left_num, right_num);
        self.builder.ins().brif(both_num, num_block, &[], slow, &[]);
        self.builder.switch_to_block(num_block);
        let l_f64 = self.number_unchecked(left);
        let r_f64 = self.number_unchecked(right);
        let num_eq = self.builder.ins().fcmp(FloatCC::Equal, l_f64, r_f64);
        self.builder.ins().jump(joined, &[num_eq.into()]);
        self.builder.switch_to_block(slow);
        let helper_res = self.equality_helper(left, right, mode, miss);
        self.builder.ins().jump(joined, &[helper_res.into()]);
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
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
        self.builder.set_cold_block(fallback);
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
    ) -> Option<(Value, bool)> {
        let reg =
            |operand: crate::vm::opcode::RegisterOperand| frame.registers[usize::from(operand)];
        let reg_ty =
            |operand: crate::vm::opcode::RegisterOperand| frame.reg_type(op_index, operand);
        match primitive {
            Primitive::Constant(dst, bits) => {
                reg(dst).set_const(self.builder, bits);
            }
            Primitive::Move(dst, src) => {
                reg(dst).move_from(self.builder, reg(src));
            }
            Primitive::Update(dst, src, delta) => {
                let src_class = frame.classes.register(op_index, src);
                let src = self.read_i32(reg(src), reg_ty(src), miss);
                self.mark_slot_cache_non_owning(frame, src_class);
                let delta = self.builder.ins().iconst(types::I32, i64::from(delta));
                let (result, failed) = self.builder.ins().sadd_overflow(src, delta);
                self.check(failed, miss);
                reg(dst).set_i32(self.builder, result);
            }
            Primitive::Binary(dst, lhs, rhs, operation) => {
                let lhs_class = frame.classes.register(op_index, lhs);
                let rhs_class = frame.classes.register(op_index, rhs);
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
                        self.mark_slot_cache_non_owning(frame, lhs_class);
                        self.mark_slot_cache_non_owning(frame, rhs_class);
                        let result = self.bitwise_i32(operation, lhs, rhs, miss);
                        reg(dst).set_i32(self.builder, result);
                    }
                    Binary::Compare(condition) => {
                        let result = self.compare_numbers_typed(
                            lhs_slot, lhs_ty, rhs_slot, rhs_ty, condition, false, miss,
                        );
                        self.mark_slot_cache_non_owning(frame, lhs_class);
                        self.mark_slot_cache_non_owning(frame, rhs_class);
                        reg(dst).set_bool(self.builder, result);
                    }
                    Binary::Add => {
                        self.add_typed(reg(dst), lhs_slot, lhs_ty, rhs_slot, rhs_ty, miss);
                        if lhs_ty.is_number() && rhs_ty.is_number() {
                            self.mark_slot_cache_non_owning(frame, lhs_class);
                            self.mark_slot_cache_non_owning(frame, rhs_class);
                        }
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
                        self.mark_slot_cache_non_owning(frame, lhs_class);
                        self.mark_slot_cache_non_owning(frame, rhs_class);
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
                    return Some((equal, false));
                }
                let lhs_class = frame.classes.register(op_index, lhs);
                let rhs_class = frame.classes.register(op_index, rhs);
                let result = self.compare_numbers_typed(
                    reg(lhs),
                    reg_ty(lhs),
                    reg(rhs),
                    reg_ty(rhs),
                    condition,
                    true,
                    miss,
                );
                self.mark_slot_cache_non_owning(frame, lhs_class);
                self.mark_slot_cache_non_owning(frame, rhs_class);
                return Some((result, true));
            }
            Primitive::BooleanBranch(src, sense) => {
                if frame
                    .virtual_of(frame.classes.register(op_index, src))
                    .is_some()
                {
                    return Some((self.builder.ins().iconst(types::I8, i64::from(sense)), true));
                }
                let truth = self.read_bool_truth(reg(src), reg_ty(src));
                return Some((truth, sense));
            }
            Primitive::NullishBranch(src, include_null) => {
                if frame
                    .virtual_of(frame.classes.register(op_index, src))
                    .is_some()
                {
                    return Some((
                        self.builder
                            .ins()
                            .iconst(types::I8, i64::from(!include_null)),
                        true,
                    ));
                }
                let ty = reg_ty(src);
                if ty.is_nullish() {
                    if include_null {
                        return Some((self.builder.ins().iconst(types::I8, 1), true));
                    }
                    if let Some(bits) = ty.as_const_bits() {
                        return Some((
                            self.builder.ins().iconst(
                                types::I8,
                                i64::from(bits != JsValue::undefined().jit_bits()),
                            ),
                            true,
                        ));
                    }
                } else if ty.is_number()
                    || ty.is_bool()
                    || ty.is_object()
                    || matches!(ty.kind(), KnownType::String | KnownType::TypeName)
                {
                    return Some((
                        self.builder
                            .ins()
                            .iconst(types::I8, i64::from(!include_null)),
                        true,
                    ));
                }
                let value = reg(src).get_pair(self.builder);
                if include_null {
                    let kind = self.kind(value.bits);
                    return Some((
                        self.builder.ins().icmp_imm(
                            IntCC::Equal,
                            kind,
                            JsValue::null().jit_bits() as i64,
                        ),
                        true,
                    ));
                }
                return Some((
                    self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        value.bits,
                        JsValue::undefined().jit_bits() as i64,
                    ),
                    true,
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

    #[allow(clippy::too_many_arguments)]
    fn read_boxed_f64_pair_fast(
        &mut self,
        lhs: Pair,
        lhs_kind: Value,
        lhs_ty: KnownType,
        rhs: Pair,
        rhs_kind: Value,
        rhs_ty: KnownType,
        non_number: Block,
    ) -> (Value, Value) {
        let lhs_is_float = self.builder.ins().icmp_imm(
            IntCC::UnsignedLessThan,
            lhs_kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        let rhs_is_float = self.builder.ins().icmp_imm(
            IntCC::UnsignedLessThan,
            rhs_kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        let both_float = self.builder.ins().band(lhs_is_float, rhs_is_float);
        let fast = self.builder.create_block();
        let mixed = self.builder.create_block();
        self.builder.set_cold_block(mixed);
        let ready = self.builder.create_block();
        self.builder.append_block_param(ready, types::F64);
        self.builder.append_block_param(ready, types::F64);
        self.builder.ins().brif(both_float, fast, &[], mixed, &[]);

        self.builder.switch_to_block(fast);
        let lf = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), lhs.bits);
        let rf = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), rhs.bits);
        self.builder.ins().jump(ready, &[lf.into(), rf.into()]);

        self.builder.switch_to_block(mixed);
        if !lhs_ty.is_number() {
            let lhs_bad = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThan,
                lhs_kind,
                JsValue::JIT_INT32_TAG as i64,
            );
            self.check(lhs_bad, non_number);
        }
        if !rhs_ty.is_number() {
            let rhs_bad = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThan,
                rhs_kind,
                JsValue::JIT_INT32_TAG as i64,
            );
            self.check(rhs_bad, non_number);
        }
        let l_low = self.builder.ins().ireduce(types::I32, lhs.bits);
        let l_conv = self.builder.ins().fcvt_from_sint(types::F64, l_low);
        let l_orig = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), lhs.bits);
        let l_val = self.builder.ins().select(lhs_is_float, l_orig, l_conv);
        let r_low = self.builder.ins().ireduce(types::I32, rhs.bits);
        let r_conv = self.builder.ins().fcvt_from_sint(types::F64, r_low);
        let r_orig = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), rhs.bits);
        let r_val = self.builder.ins().select(rhs_is_float, r_orig, r_conv);
        self.builder
            .ins()
            .jump(ready, &[l_val.into(), r_val.into()]);

        self.builder.switch_to_block(ready);
        let &[left, right] = self.builder.block_params(ready) else {
            unreachable!()
        };
        (left, right)
    }

    fn read_non_int32_boxed_f64(
        &mut self,
        pair: Pair,
        kind: Value,
        ty: KnownType,
        non_number: Block,
    ) -> Value {
        // Caller proved `kind != JIT_INT32_TAG`, so any numeric value here is
        // already an unboxed IEEE-754 f64 with no int32 conversion needed.
        if !ty.is_number() {
            let bad = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThan,
                kind,
                JsValue::JIT_INT32_TAG as i64,
            );
            self.check(bad, non_number);
        }
        self.builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), pair.bits)
    }

    fn is_boxed_unknown_or_number(slot: RegSlot, ty: KnownType) -> bool {
        matches!(slot, RegSlot::Boxed(_))
            && !ty.is_int32()
            && !ty.is_float()
            && ty.as_const_i32().is_none()
            && ty.as_const_f64().is_none()
    }

    fn is_known_int32_operand(slot: RegSlot, ty: KnownType) -> bool {
        matches!(slot, RegSlot::I32(_)) || ty.is_int32() || ty.as_const_i32().is_some()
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
        if matches!(lhs_ty.kind(), KnownType::String | KnownType::TypeName)
            || matches!(rhs_ty.kind(), KnownType::String | KnownType::TypeName)
        {
            let lhs = lhs_slot.get_pair(self.builder);
            let rhs = rhs_slot.get_pair(self.builder);
            let owner = self.helper(
                self.signatures.global,
                concat_strings as *const () as usize,
                &[self.activation, lhs.bits, lhs.owner, rhs.bits, rhs.owner],
            );
            self.require_nonzero(owner, miss);
            self.invalidate_slot_cache_gc();
            let value = self.root_value(owner);
            dst.set_pair(self.builder, value);
            return;
        }
        if lhs_ty.is_number() && rhs_ty.is_number() && (lhs_ty.is_float() || rhs_ty.is_float()) {
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            let result = self.builder.ins().fadd(left, right);
            dst.set_f64(self.builder, result);
            return;
        }
        if lhs_ty.is_float() || rhs_ty.is_float() {
            let string = self.builder.create_block();
            self.builder.set_cold_block(string);
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, WORD);
            self.builder.append_block_param(joined, WORD);
            let zero = self.word(0);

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
            self.invalidate_slot_cache_gc();
            let value = self.root_value(owner);
            self.builder
                .ins()
                .jump(joined, &[value.bits.into(), value.owner.into()]);

            self.builder.switch_to_block(joined);
            let pair = Pair::block_params(self.builder, joined);
            dst.set_pair(self.builder, pair);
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

            if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
                && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
            {
                let int_block = self.builder.create_block();
                let int_ovf = self.builder.create_block();
                self.builder.set_cold_block(int_ovf);
                let lhs = lhs_slot.get_pair(self.builder);
                let rhs = rhs_slot.get_pair(self.builder);
                let lhs_kind = self.kind(lhs.bits);
                let rhs_kind = self.kind(rhs.bits);
                let lhs_int = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    lhs_kind,
                    JsValue::JIT_INT32_TAG as i64,
                );
                let rhs_int = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    rhs_kind,
                    JsValue::JIT_INT32_TAG as i64,
                );
                let both_int = self.builder.ins().band(lhs_int, rhs_int);
                self.builder
                    .ins()
                    .brif(both_int, int_block, &[], float, &[]);

                self.builder.switch_to_block(int_block);
                let left = self.builder.ins().ireduce(types::I32, lhs.bits);
                let right = self.builder.ins().ireduce(types::I32, rhs.bits);
                let (result, needs_float) =
                    checked_integer_arithmetic(self.builder, Binary::Add, left, right);
                self.check(needs_float, int_ovf);
                let bits = self.integer_value(result).bits;
                self.builder.ins().jump(joined, &[bits.into()]);

                self.builder.switch_to_block(int_ovf);
                let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
                let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
                let sum = self.builder.ins().fadd(lf, rf);
                let bits = self.float_bits(sum);
                self.builder.ins().jump(joined, &[bits.into()]);

                self.builder.switch_to_block(float);
                let (left, right) = self
                    .read_boxed_f64_pair_fast(lhs, lhs_kind, lhs_ty, rhs, rhs_kind, rhs_ty, miss);
                let sum = self.builder.ins().fadd(left, right);
                let bits = self.float_bits(sum);
                self.builder.ins().jump(joined, &[bits.into()]);
            } else {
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
            }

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

        if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
            && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let int_ovf = self.builder.create_block();
            self.builder.set_cold_block(int_ovf);
            let lhs = lhs_slot.get_pair(self.builder);
            let rhs = rhs_slot.get_pair(self.builder);
            let lhs_kind = self.kind(lhs.bits);
            let rhs_kind = self.kind(rhs.bits);
            let lhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_kind, JsValue::JIT_INT32_TAG as i64);
            let rhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, rhs_kind, JsValue::JIT_INT32_TAG as i64);
            let both_int = self.builder.ins().band(lhs_int, rhs_int);
            self.builder
                .ins()
                .brif(both_int, int_block, &[], float, &[]);

            self.builder.switch_to_block(int_block);
            let left = self.builder.ins().ireduce(types::I32, lhs.bits);
            let right = self.builder.ins().ireduce(types::I32, rhs.bits);
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, Binary::Add, left, right);
            self.check(needs_float, int_ovf);
            let bits = self.integer_value(result).bits;
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(int_ovf);
            let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
            let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
            let result = self.builder.ins().fadd(lf, rf);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(float);
            let (left, right) =
                self.read_boxed_f64_pair_fast(lhs, lhs_kind, lhs_ty, rhs, rhs_kind, rhs_ty, string);
            let result = self.builder.ins().fadd(left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);
        } else if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
            && Self::is_known_int32_operand(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let int_ovf = self.builder.create_block();
            self.builder.set_cold_block(int_ovf);
            let lhs = lhs_slot.get_pair(self.builder);
            let lhs_kind = self.kind(lhs.bits);
            let lhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_kind, JsValue::JIT_INT32_TAG as i64);
            self.builder.ins().brif(lhs_int, int_block, &[], float, &[]);

            self.builder.switch_to_block(int_block);
            let left = self.builder.ins().ireduce(types::I32, lhs.bits);
            let right = self.read_i32(rhs_slot, rhs_ty, miss);
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, Binary::Add, left, right);
            self.check(needs_float, int_ovf);
            let bits = self.integer_value(result).bits;
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(int_ovf);
            let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
            let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
            let result = self.builder.ins().fadd(lf, rf);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(float);
            let left = self.read_non_int32_boxed_f64(lhs, lhs_kind, lhs_ty, string);
            let right = self.read_f64(rhs_slot, rhs_ty, string);
            let result = self.builder.ins().fadd(left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);
        } else if Self::is_known_int32_operand(lhs_slot, lhs_ty)
            && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let int_ovf = self.builder.create_block();
            self.builder.set_cold_block(int_ovf);
            let rhs = rhs_slot.get_pair(self.builder);
            let rhs_kind = self.kind(rhs.bits);
            let rhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, rhs_kind, JsValue::JIT_INT32_TAG as i64);
            self.builder.ins().brif(rhs_int, int_block, &[], float, &[]);

            self.builder.switch_to_block(int_block);
            let left = self.read_i32(lhs_slot, lhs_ty, miss);
            let right = self.builder.ins().ireduce(types::I32, rhs.bits);
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, Binary::Add, left, right);
            self.check(needs_float, int_ovf);
            let bits = self.integer_value(result).bits;
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(int_ovf);
            let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
            let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
            let result = self.builder.ins().fadd(lf, rf);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);

            self.builder.switch_to_block(float);
            let left = self.read_f64(lhs_slot, lhs_ty, string);
            let right = self.read_non_int32_boxed_f64(rhs, rhs_kind, rhs_ty, string);
            let result = self.builder.ins().fadd(left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into(), zero.into()]);
        } else {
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
        }

        self.builder.switch_to_block(string);
        let lhs = lhs_slot.get_pair(self.builder);
        let rhs = rhs_slot.get_pair(self.builder);
        let owner = self.helper(
            self.signatures.global,
            concat_strings as *const () as usize,
            &[self.activation, lhs.bits, lhs.owner, rhs.bits, rhs.owner],
        );
        self.require_nonzero(owner, miss);
        self.invalidate_slot_cache_gc();
        let value = self.root_value(owner);
        self.builder
            .ins()
            .jump(joined, &[value.bits.into(), value.owner.into()]);

        self.builder.switch_to_block(joined);
        let pair = Pair::block_params(self.builder, joined);
        dst.set_pair(self.builder, pair);
    }

    fn emit_int32_arithmetic_body(
        &mut self,
        operation: Binary,
        left: Value,
        right: Value,
        joined: Block,
        overflow_float: Block,
    ) {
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
            self.check(traps, overflow_float);
            let quotient = self.builder.ins().sdiv(left, right);
            let product = self.builder.ins().imul(quotient, right);
            let inexact = self.builder.ins().icmp(IntCC::NotEqual, product, left);
            self.check(inexact, overflow_float);
            let bits = self.integer_value(quotient).bits;
            self.builder.ins().jump(joined, &[bits.into()]);
        } else {
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, operation, left, right);
            self.check(needs_float, overflow_float);
            let bits = self.integer_value(result).bits;
            self.builder.ins().jump(joined, &[bits.into()]);
        }
    }

    fn emit_f64_arithmetic_op(&mut self, operation: Binary, left: Value, right: Value) -> Value {
        match operation {
            Binary::Sub => self.builder.ins().fsub(left, right),
            Binary::Mul => self.builder.ins().fmul(left, right),
            Binary::Div => self.builder.ins().fdiv(left, right),
            _ => unreachable!("arithmetic operation"),
        }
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
            let result = self.emit_f64_arithmetic_op(operation, left, right);
            dst.set_f64(self.builder, result);
            return;
        }
        let float = self.builder.create_block();
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
            && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let int_ovf = self.builder.create_block();
            self.builder.set_cold_block(int_ovf);
            let lhs = lhs_slot.get_pair(self.builder);
            let rhs = rhs_slot.get_pair(self.builder);
            let lhs_kind = self.kind(lhs.bits);
            let rhs_kind = self.kind(rhs.bits);
            let lhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_kind, JsValue::JIT_INT32_TAG as i64);
            let rhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, rhs_kind, JsValue::JIT_INT32_TAG as i64);
            let both_int = self.builder.ins().band(lhs_int, rhs_int);
            self.builder
                .ins()
                .brif(both_int, int_block, &[], float, &[]);

            self.builder.switch_to_block(int_block);
            let left = self.builder.ins().ireduce(types::I32, lhs.bits);
            let right = self.builder.ins().ireduce(types::I32, rhs.bits);
            self.emit_int32_arithmetic_body(operation, left, right, joined, int_ovf);

            self.builder.switch_to_block(int_ovf);
            let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
            let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
            let result = self.emit_f64_arithmetic_op(operation, lf, rf);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);

            self.builder.switch_to_block(float);
            let (left, right) =
                self.read_boxed_f64_pair_fast(lhs, lhs_kind, lhs_ty, rhs, rhs_kind, rhs_ty, miss);
            let result = self.emit_f64_arithmetic_op(operation, left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);
        } else if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
            && Self::is_known_int32_operand(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let int_ovf = self.builder.create_block();
            self.builder.set_cold_block(int_ovf);
            let lhs = lhs_slot.get_pair(self.builder);
            let lhs_kind = self.kind(lhs.bits);
            let lhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_kind, JsValue::JIT_INT32_TAG as i64);
            self.builder.ins().brif(lhs_int, int_block, &[], float, &[]);

            self.builder.switch_to_block(int_block);
            let left = self.builder.ins().ireduce(types::I32, lhs.bits);
            let right = self.read_i32(rhs_slot, rhs_ty, miss);
            self.emit_int32_arithmetic_body(operation, left, right, joined, int_ovf);

            self.builder.switch_to_block(int_ovf);
            let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
            let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
            let result = self.emit_f64_arithmetic_op(operation, lf, rf);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);

            self.builder.switch_to_block(float);
            let left = self.read_non_int32_boxed_f64(lhs, lhs_kind, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            let result = self.emit_f64_arithmetic_op(operation, left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);
        } else if Self::is_known_int32_operand(lhs_slot, lhs_ty)
            && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let int_ovf = self.builder.create_block();
            self.builder.set_cold_block(int_ovf);
            let rhs = rhs_slot.get_pair(self.builder);
            let rhs_kind = self.kind(rhs.bits);
            let rhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, rhs_kind, JsValue::JIT_INT32_TAG as i64);
            self.builder.ins().brif(rhs_int, int_block, &[], float, &[]);

            self.builder.switch_to_block(int_block);
            let left = self.read_i32(lhs_slot, lhs_ty, miss);
            let right = self.builder.ins().ireduce(types::I32, rhs.bits);
            self.emit_int32_arithmetic_body(operation, left, right, joined, int_ovf);

            self.builder.switch_to_block(int_ovf);
            let lf = self.builder.ins().fcvt_from_sint(types::F64, left);
            let rf = self.builder.ins().fcvt_from_sint(types::F64, right);
            let result = self.emit_f64_arithmetic_op(operation, lf, rf);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);

            self.builder.switch_to_block(float);
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_non_int32_boxed_f64(rhs, rhs_kind, rhs_ty, miss);
            let result = self.emit_f64_arithmetic_op(operation, left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);
        } else {
            let left = self.read_i32(lhs_slot, lhs_ty, float);
            let right = self.read_i32(rhs_slot, rhs_ty, float);
            self.emit_int32_arithmetic_body(operation, left, right, joined, float);
            self.builder.switch_to_block(float);
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            let result = self.emit_f64_arithmetic_op(operation, left, right);
            let bits = self.float_bits(result);
            self.builder.ins().jump(joined, &[bits.into()]);
        }
        self.builder.switch_to_block(joined);
        let pair = Pair::block_params_with_primitive(self.builder, joined);
        dst.set_pair(self.builder, pair);
    }

    fn emit_float_rem_pow2(&mut self, left: Value, abs_divisor: f64) -> Value {
        let inv = self.builder.ins().f64const(1.0 / abs_divisor);
        let abs = self.builder.ins().f64const(abs_divisor);
        let scaled = self.builder.ins().fmul(left, inv);
        let quotient = self.builder.ins().trunc(scaled);
        let multiple = self.builder.ins().fmul(quotient, abs);
        let rem = self.builder.ins().fsub(left, multiple);
        self.builder.ins().fcopysign(rem, left)
    }

    fn remainder_typed(
        &mut self,
        lhs_slot: RegSlot,
        lhs_ty: KnownType,
        rhs_slot: RegSlot,
        rhs_ty: KnownType,
        miss: Block,
    ) -> Pair {
        let const_pow2_divisor = match rhs_ty {
            KnownType::Const(bits) => {
                let kind = bits & JsValue::JIT_KIND_MASK;
                let value = match kind.cmp(&JsValue::JIT_INT32_TAG) {
                    std::cmp::Ordering::Equal => Some(f64::from(bits as i32)),
                    std::cmp::Ordering::Less => Some(f64::from_bits(bits)),
                    std::cmp::Ordering::Greater => None,
                };
                value.and_then(|v| {
                    let abs = v.abs();
                    // Exact IEEE-754 powers of two in [1, 2^1022] have an exact
                    // normal reciprocal `1.0 / abs`, making
                    // `fcopysign(x - trunc(x * (1 / abs)) * abs, x)` bit-exact
                    // to `fmod(x, v)` across all f64 inputs.
                    if abs.is_finite()
                        && abs >= 1.0
                        && abs <= f64::from_bits(0x7FD0_0000_0000_0000)
                        && abs.to_bits().trailing_zeros() >= 52
                    {
                        Some(abs)
                    } else {
                        None
                    }
                })
            }
            _ => None,
        };
        if lhs_ty.is_float() || rhs_ty.is_float() {
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let result = if let Some(abs_divisor) = const_pow2_divisor {
                self.emit_float_rem_pow2(left, abs_divisor)
            } else {
                let right = self.read_f64(rhs_slot, rhs_ty, miss);
                self.helper(
                    self.signatures.float_rem,
                    float_rem as *const () as usize,
                    &[left, right],
                )
            };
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
        let result = if let Some(abs_divisor) = const_pow2_divisor {
            self.emit_float_rem_pow2(left, abs_divisor)
        } else {
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            self.helper(
                self.signatures.float_rem,
                float_rem as *const () as usize,
                &[left, right],
            )
        };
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
        if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
            && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let lhs = lhs_slot.get_pair(self.builder);
            let rhs = rhs_slot.get_pair(self.builder);
            let lhs_kind = self.kind(lhs.bits);
            let rhs_kind = self.kind(rhs.bits);
            let lhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_kind, JsValue::JIT_INT32_TAG as i64);
            let rhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, rhs_kind, JsValue::JIT_INT32_TAG as i64);
            let both_int = self.builder.ins().band(lhs_int, rhs_int);
            self.builder
                .ins()
                .brif(both_int, int_block, &[], float, &[]);
            self.builder.switch_to_block(int_block);
            let left = self.builder.ins().ireduce(types::I32, lhs.bits);
            let right = self.builder.ins().ireduce(types::I32, rhs.bits);
            let result = self.builder.ins().icmp(condition, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
            self.builder.switch_to_block(float);
            let (left, right) =
                self.read_boxed_f64_pair_fast(lhs, lhs_kind, lhs_ty, rhs, rhs_kind, rhs_ty, miss);
            let result = self.builder.ins().fcmp(float_cc, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
        } else if Self::is_boxed_unknown_or_number(lhs_slot, lhs_ty)
            && Self::is_known_int32_operand(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let lhs = lhs_slot.get_pair(self.builder);
            let lhs_kind = self.kind(lhs.bits);
            let lhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, lhs_kind, JsValue::JIT_INT32_TAG as i64);
            self.builder.ins().brif(lhs_int, int_block, &[], float, &[]);
            self.builder.switch_to_block(int_block);
            let left = self.builder.ins().ireduce(types::I32, lhs.bits);
            let right = self.read_i32(rhs_slot, rhs_ty, miss);
            let result = self.builder.ins().icmp(condition, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
            self.builder.switch_to_block(float);
            let left = self.read_non_int32_boxed_f64(lhs, lhs_kind, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            let result = self.builder.ins().fcmp(float_cc, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
        } else if Self::is_known_int32_operand(lhs_slot, lhs_ty)
            && Self::is_boxed_unknown_or_number(rhs_slot, rhs_ty)
        {
            let int_block = self.builder.create_block();
            let rhs = rhs_slot.get_pair(self.builder);
            let rhs_kind = self.kind(rhs.bits);
            let rhs_int =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, rhs_kind, JsValue::JIT_INT32_TAG as i64);
            self.builder.ins().brif(rhs_int, int_block, &[], float, &[]);
            self.builder.switch_to_block(int_block);
            let left = self.read_i32(lhs_slot, lhs_ty, miss);
            let right = self.builder.ins().ireduce(types::I32, rhs.bits);
            let result = self.builder.ins().icmp(condition, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
            self.builder.switch_to_block(float);
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_non_int32_boxed_f64(rhs, rhs_kind, rhs_ty, miss);
            let result = self.builder.ins().fcmp(float_cc, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
        } else {
            let left = self.read_i32(lhs_slot, lhs_ty, float);
            let right = self.read_i32(rhs_slot, rhs_ty, float);
            let result = self.builder.ins().icmp(condition, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
            self.builder.switch_to_block(float);
            let left = self.read_f64(lhs_slot, lhs_ty, miss);
            let right = self.read_f64(rhs_slot, rhs_ty, miss);
            let result = self.builder.ins().fcmp(float_cc, left, right);
            self.builder.ins().jump(joined, &[result.into()]);
        }
        self.builder.switch_to_block(joined);
        self.builder.block_params(joined)[0]
    }
}
