//! Cranelift lowering. VM registers and operand slots are SSA variables.

#![allow(
    clippy::wildcard_imports,
    reason = "the child modules share the imports of this one"
)]

use std::{
    cell::{Cell, OnceCell},
    mem::offset_of,
    rc::Rc,
};

use boa_gc::{Finalize, Gc, Trace};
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
    builtins::function::ThisMode,
    object::{
        IndexedProperties, ObjectStorage, PROTOTYPE, PropertyMap,
        internal_methods::{
            VTABLE_FLAG_HTML_DDA, VTABLE_MASK_BORROW_OR_NON_ORDINARY_PROTO,
            VTABLE_MASK_BORROW_OR_NOT_READS_ALL, VTABLE_MASK_BORROW_OR_NOT_READS_NAMED,
            VTABLE_TAG_ARRAY, VTABLE_TAG_ORDINARY_CONSTRUCTOR, VTABLE_TAG_ORDINARY_FUNCTION,
        },
        shape::{Shape, SharedShape, chain::ChainCell},
    },
    property::PropertyKey,
    string::StaticJsStrings,
    vm::{
        CodeBlock, NativeInheritedCache, NativeInheritedSlot, NativeMissingSlot, NativeNamedSlot,
        NativeOwnCache, NativeOwnSnapshot, NativeWriteTransition,
    },
};

use super::super::super::{
    primitive::{Binary, Primitive, checked_integer_arithmetic, is_owning},
    property::{
        ReadReceiver, StorageCache, WriteReceiver, fixed_named_slot_cached, fixed_named_slot_cold,
        inherited_slot_cached, inherited_slot_cold, readable_dense_storage, unbox_object,
        unique_own_slot, verified_storage_data,
    },
};
use super::{
    super::{
        self as runtime, Activation, ActiveFrame, Artifact, ConstSlotValue, Entry, FastCallCache,
        Function, GlobalSlot, LeanContract, NativeTarget, ObjectRoots, RootSlots, SavedFrame,
        ShapeTarget, Tier, Value as NativeValue, WrittenGlobals, WrittenProperties,
    },
    ACCUMULATOR_LOCATION, ArrayIteratorMeta, ArrayProtoMeta, BindingRef, Call, CapturedSlotsCache,
    ClassOrigin, ConcatThird, ConstInstanceOfInfo, ConstructKind, ConstructSite, DataViewKind,
    DataViewSiteCache, DirectConstructMeta, DirectInitConstructMeta, Equality,
    FRAME_BINDING_INIT_DEF_VAR, FRAME_BINDING_INIT_WANT_SLOT, FieldRepContext, FloatDemandHint,
    FrameBindingInit, InstanceOfCache, InstanceOfSlot, Intrinsic, KnownType, LazyEnvArgs,
    LazyVmEnv, MAX_LIVE_OWNERS, MAX_REGISTERS, MaterializeTemplate, ObjectAssignSiteCache,
    ObjectLiteralMeta, Operation, OrdinaryConstructSite, PrivateFieldSiteCache, RegUnboxedKind,
    Selected, Step, StoreCache, UniqueOwnCache, UniqueOwnSlot, VClosureAbs, ValueClasses,
    ValueTypes, VirtualClosureSite, VirtualConstructGuard, VirtualConstructMeta, VirtualStateTable,
    VirtualTypeContext, VirtualTypeTarget, append_owned_string, array_join_jit, array_pop,
    array_push, array_push_dense_grow, array_range, binding_env_poison_flag, captured_slot,
    concat_string_range, concat_strings, concat_strings_3, concat_strings_3_into_slot,
    construct_initialized_direct, construct_initialized_direct_2, construct_ordinary_receiver,
    dataview_get_cached, dataview_get_jit, dataview_set_jit, def_var_binding, define_own_property,
    drop_lazy_vm_env, equal, fetch_captured_slots_batch_cached, find_const_instanceof_miss_chain,
    float_rem, frame_binding_env_poison_flag, frame_captured_slot, frame_write_captured,
    get_function, get_private_field, get_private_field_cached, global, global_declarative_slot,
    in_private, init_frame_binding, init_frame_bindings_batch, inspect_const_instanceof,
    instance_of, is_proper_tail_return, is_speculative_length_i32, is_speculative_store_ic, length,
    lexical_this, map_get_jit, map_has_jit, map_set_jit, mark_object_storage_non_gc_owned_jit,
    materialize_lazy_vm_env, materialize_live_virtual_object, materialize_live_virtual_object_1,
    materialize_live_virtual_object_2, materialize_live_virtual_object_2_any,
    materialize_live_virtual_object_2_prim, materialize_live_virtual_object_2_prim_slack,
    materialize_live_virtual_object_2_slack, materialize_live_virtual_object_3,
    materialize_live_virtual_object_3_prim, materialize_live_virtual_object_state,
    materialize_virtual_arguments, materialize_virtual_array, materialize_virtual_closure,
    materialize_virtual_object, materialize_virtual_object_state, math_pow, math_random, new_array,
    new_array_one, new_empty_object, new_i32_array, new_i32_array_into_slot, new_object_literal,
    new_object_literal_i32_array_concat3, object_assign_cached_jit, object_assign_jit,
    object_keys_jit, push_array, read, read_indexed, read_property_by_string, read_unique,
    set_add_jit, set_has_jit, set_private_field, set_private_field_cached, string_char_at,
    string_char_code_at, string_index_of_jit, string_slice_jit, string_split_jit,
    to_number_primitive, to_string_primitive, truthy, type_name_index, type_of, verify_const_deps,
    verify_const_deps_inner, verify_field_reps, verify_field_reps_inner, weakmap_get_jit,
    weakmap_has_jit, weakmap_set_jit, write, write_captured, write_dense_element_slot,
    write_global, write_global_declarative, write_indexed, write_new_object_slot,
    write_object_slot, write_slot,
};
#[cfg(not(feature = "trace"))]
use super::{
    ApplyForwardConstructMeta, ApplyForwardInitConstructMeta, construct_apply_forward_receiver,
    construct_initialized_apply_forward,
};

mod analysis;
mod arithmetic;
mod arrays;
mod caches;
mod calls;
mod clobber;
mod construct;
mod effects;
mod environments;
mod equality;
mod escape;
mod exits;
mod folding;
mod frames;
mod function;
mod fusion;
mod globals;
use globals::BindingEnvGuard;
mod instance_of;
mod intrinsics;
mod loop_site;
mod repeated_prefix;
#[cfg(test)]
pub(in super::super) use repeated_prefix::REPEATED_PREFIXES;
mod materialize;
mod native_calls;
mod operands;
mod operation;
mod predeclare;
mod properties;
use properties::PrevSlotKind;
mod receivers;
use receivers::ReceiverVtable;
mod registers;
mod roots;
mod transient_loads;
mod values;
mod virtual_objects;
mod virtual_states;

use analysis::*;
use caches::*;
use folding::*;
use frames::*;
use operands::ScratchSlot;
use registers::*;
use transient_loads::*;
use values::{TAG_SHIFT, jit_tag};
use virtual_objects::*;
use virtual_states::*;

const MAX_IR: usize = 131_072;
/// Receiver classes with remembered facts, per frame.
const MAX_RECEIVER_CLASSES: usize = 32;
const WORD: Type = types::I64;

/// Loads from initialized words that remain accessible and unchanged for the
/// entire native invocation. Cranelift may sink or eliminate unused loads.
const IMMUTABLE_WORD: MemFlags = MemFlags::trusted().with_readonly().with_can_move();

/// Per-artifact cache of verified constant-global, inherited-prototype,
/// `instanceof`, and constructor guards (packed into up to 4 64-bit bitmasks,
/// almost always 1), plus a mutable global holder address.
/// Each successful guard can update its entry immediately. Only entries from
/// the current `Tier::const_gen` can be read by generated code.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct ConstMaskCache {
    pub(super) generation: u64,
    pub(super) masks: [u64; 4],
    pub(super) primary_holder_data: u64,
}

#[derive(Clone, Copy)]
struct ValidMaskSlot {
    var: Variable,
    used_bits: u32,
    all_bits: u64,
    cacheable_mask: u64,
}

struct ArrayProtoEpoch {
    key: (usize, usize, usize),
    chain_cell: Rc<ChainCell>,
    array_proto: JsObject,
    object_proto: JsObject,
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum ConstDepKey {
    ConstGlobal(usize, u32, u64),
    Inherited(usize, u32, u64, usize),
    VConstruct(VConstructGuardKey),
    ArrayProtoClean(usize, usize, usize),
    InstanceOf(usize),
}

/// Checks that a fixed holder object (`global` or `prototype`) still has its
/// expected shape, layout version, prototype chain validity, and exact slot bits.
#[allow(clippy::cast_ptr_alignment)]
fn slot_dep_is_valid(
    holder_ptr: usize,
    field: &NativeNamedSlot,
    expected_bits: u64,
    chain_cell: Option<&Rc<ChainCell>>,
) -> bool {
    if let Some(cell) = chain_cell
        && !cell.is_valid()
    {
        return false;
    }
    let (_tag, expected_shape_id) = field.shape.jit_identity();
    // SAFETY: `holder_ptr` and `field.shape` are kept live by the owning `Artifact`'s `Dependencies`.
    unsafe {
        let holder = holder_ptr as *const u8;
        let raw_shape = *holder
            .add(
                JsObject::JIT_PROPERTIES_OFFSET
                    + offset_of!(PropertyMap, shape)
                    + Shape::JIT_SHARED_POINTER_OFFSET,
            )
            .cast::<usize>();
        let clean_shape = raw_shape & !Shape::JIT_INLINE_STORAGE_BIT;
        if clean_shape != expected_shape_id {
            return false;
        }
        if let Some(vptr) = field.shape.jit_layout_version_ptr()
            && *vptr != field.version
        {
            return false;
        }
        let storage_len = *holder
            .add(
                JsObject::JIT_PROPERTIES_OFFSET
                    + offset_of!(PropertyMap, storage)
                    + ObjectStorage::LENGTH_OFFSET,
            )
            .cast::<u32>();
        if field.index >= storage_len {
            return false;
        }
        let data = *holder
            .add(
                JsObject::JIT_PROPERTIES_OFFSET
                    + offset_of!(PropertyMap, storage)
                    + ObjectStorage::DATA_OFFSET,
            )
            .cast::<*const u64>();
        *data.add(field.index as usize) == expected_bits
    }
}

#[allow(clippy::cast_ptr_alignment)]
fn vconstruct_guard_is_valid(guard: &VirtualConstructGuard) -> bool {
    match guard {
        VirtualConstructGuard::Direct {
            ctor_obj_ptr,
            ctor_proto_field,
            expected_proto_bits,
            chain_cell,
            ..
        } => slot_dep_is_valid(
            *ctor_obj_ptr,
            ctor_proto_field,
            *expected_proto_bits,
            Some(chain_cell),
        ),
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
            if !slot_dep_is_valid(
                *wrapper_obj_ptr,
                wrapper_proto_field,
                *expected_proto_bits,
                Some(chain_cell),
            ) || !slot_dep_is_valid(
                *proto_obj_ptr,
                proto_target_field,
                *expected_target_bits,
                None,
            ) || !slot_dep_is_valid(
                *fn_proto_obj_ptr,
                fn_proto_apply_field,
                *expected_apply_bits,
                Some(fn_proto_chain),
            ) {
                return false;
            }
            // SAFETY: `target_obj_ptr` is kept live by `_expected_target` inside `guard`.
            unsafe {
                let target = *target_obj_ptr as *const u8;
                let raw_shape = *target
                    .add(
                        JsObject::JIT_PROPERTIES_OFFSET
                            + offset_of!(PropertyMap, shape)
                            + Shape::JIT_SHARED_POINTER_OFFSET,
                    )
                    .cast::<usize>();
                (raw_shape & !Shape::JIT_INLINE_STORAGE_BIT) == *target_shape_addr
            }
        }
    }
}

fn array_proto_clean_is_valid(
    chain_cell: &Rc<ChainCell>,
    array_proto: &JsObject,
    object_proto: &JsObject,
) -> bool {
    if !chain_cell.is_valid() {
        return false;
    }
    let is_empty_dense = |obj: &JsObject| -> bool {
        obj.try_borrow()
            .is_ok_and(|b| b.properties().indexed_properties().is_known_empty())
    };
    is_empty_dense(array_proto) && is_empty_dense(object_proto)
}

#[allow(clippy::cast_ptr_alignment)]
fn instanceof_dep_is_valid(
    rhs_obj_ptr: usize,
    rhs_shape: usize,
    rhs_version_ptr: usize,
    rhs_version: u64,
    proto_index: u32,
    expected_proto_bits: u64,
    cache_ptr: usize,
) -> bool {
    // SAFETY: `rhs_obj_ptr`, `rhs_version_ptr`, and `cache_ptr` are kept live by
    // the owning `Artifact`'s `Dependencies::instanceof_caches`.
    unsafe {
        let rhs = rhs_obj_ptr as *const u8;
        let raw_shape = *rhs
            .add(
                JsObject::JIT_PROPERTIES_OFFSET
                    + offset_of!(PropertyMap, shape)
                    + Shape::JIT_SHARED_POINTER_OFFSET,
            )
            .cast::<usize>();
        if (raw_shape & !Shape::JIT_INLINE_STORAGE_BIT) != rhs_shape {
            return false;
        }
        if rhs_version_ptr != 0 && *(rhs_version_ptr as *const u64) != rhs_version {
            return false;
        }
        let storage_len = *rhs
            .add(
                JsObject::JIT_PROPERTIES_OFFSET
                    + offset_of!(PropertyMap, storage)
                    + ObjectStorage::LENGTH_OFFSET,
            )
            .cast::<u32>();
        if proto_index >= storage_len {
            return false;
        }
        let data = *rhs
            .add(
                JsObject::JIT_PROPERTIES_OFFSET
                    + offset_of!(PropertyMap, storage)
                    + ObjectStorage::DATA_OFFSET,
            )
            .cast::<*const u64>();
        if *data.add(proto_index as usize) != expected_proto_bits {
            return false;
        }
        let cache = &*(cache_ptr as *const InstanceOfCache);
        let miss_chain_ptr = cache.slot.get().lhs_miss_chain_valid_ptr;
        miss_chain_ptr == 0 || *(miss_chain_ptr as *const u8) != 0
    }
}

/// A compile-time constant assumption guarded by `Tier::const_gen` (re-verified
/// lazily via `verify_const_deps` only when `const_gen` advances).
#[derive(Trace, Finalize)]
pub(in super::super) enum ConstDep {
    ConstGlobal {
        #[unsafe_ignore_trace]
        object_ptr: usize,
        field: NativeNamedSlot,
        #[unsafe_ignore_trace]
        expected_bits: u64,
    },
    Inherited {
        #[unsafe_ignore_trace]
        prototype_ptr: usize,
        field: NativeNamedSlot,
        #[unsafe_ignore_trace]
        expected_bits: u64,
        #[unsafe_ignore_trace]
        chain_cell: Option<Rc<ChainCell>>,
        _receiver: SharedShape,
        _value: Box<JsValue>,
    },
    VConstruct(Box<VirtualConstructGuard>),
    ArrayProtoClean {
        #[unsafe_ignore_trace]
        chain_cell: Rc<ChainCell>,
        array_proto: JsObject,
        object_proto: JsObject,
    },
    InstanceOf {
        #[unsafe_ignore_trace]
        rhs_obj_ptr: usize,
        #[unsafe_ignore_trace]
        rhs_shape: usize,
        #[unsafe_ignore_trace]
        rhs_version_ptr: usize,
        #[unsafe_ignore_trace]
        rhs_version: u64,
        #[unsafe_ignore_trace]
        proto_index: u32,
        #[unsafe_ignore_trace]
        expected_proto_bits: u64,
        #[unsafe_ignore_trace]
        cache_ptr: usize,
    },
}

impl ConstDep {
    pub(super) fn is_valid(&self) -> bool {
        match self {
            Self::ConstGlobal {
                object_ptr,
                field,
                expected_bits,
            } => slot_dep_is_valid(*object_ptr, field, *expected_bits, None),
            Self::Inherited {
                prototype_ptr,
                field,
                expected_bits,
                chain_cell,
                ..
            } => slot_dep_is_valid(*prototype_ptr, field, *expected_bits, chain_cell.as_ref()),
            Self::VConstruct(guard) => vconstruct_guard_is_valid(guard),
            Self::ArrayProtoClean {
                chain_cell,
                array_proto,
                object_proto,
            } => array_proto_clean_is_valid(chain_cell, array_proto, object_proto),
            Self::InstanceOf {
                rhs_obj_ptr,
                rhs_shape,
                rhs_version_ptr,
                rhs_version,
                proto_index,
                expected_proto_bits,
                cache_ptr,
            } => instanceof_dep_is_valid(
                *rhs_obj_ptr,
                *rhs_shape,
                *rhs_version_ptr,
                *rhs_version,
                *proto_index,
                *expected_proto_bits,
                *cache_ptr,
            ),
        }
    }

    pub(super) const fn mutated_global(&self) -> Option<(usize, u32)> {
        match self {
            Self::ConstGlobal {
                object_ptr, field, ..
            } => Some((*object_ptr, field.index)),
            Self::InstanceOf {
                rhs_obj_ptr,
                proto_index,
                ..
            } => Some((*rhs_obj_ptr, *proto_index)),
            Self::Inherited { .. } | Self::VConstruct(_) | Self::ArrayProtoClean { .. } => None,
        }
    }
}

/// Heap-pinned epoch-verified constant dependencies of a compiled artifact.
/// `verified_gen` sits at offset 0 for zero-displacement loads in generated code.
#[repr(C)]
#[derive(Trace, Finalize)]
pub(in super::super) struct ConstDeps {
    #[unsafe_ignore_trace]
    pub(super) verified_gen: Cell<u64>,
    #[unsafe_ignore_trace]
    pub(super) failed: Cell<bool>,
    #[unsafe_ignore_trace]
    pub(super) const_mask_cache: Cell<*const Cell<ConstMaskCache>>,
    pub(super) deps: Vec<ConstDep>,
    #[unsafe_ignore_trace]
    pub(super) lean_callees: Vec<Rc<ShapeTarget>>,
}

impl Default for ConstDeps {
    fn default() -> Self {
        Self {
            verified_gen: Cell::new(0),
            failed: Cell::new(false),
            const_mask_cache: Cell::new(std::ptr::null()),
            deps: Vec::new(),
            lean_callees: Vec::new(),
        }
    }
}

/// Heap-pinned epoch-verified `SharedShape` field-representation dependencies of
/// a compiled artifact. `verified_gen` sits at offset 0 for zero-displacement loads.
#[repr(C)]
#[derive(Default, Trace, Finalize)]
pub(in super::super) struct FieldRepDeps {
    #[unsafe_ignore_trace]
    pub(super) verified_gen: Cell<u64>,
    pub(super) deps: Vec<FieldRepDep>,
    #[unsafe_ignore_trace]
    pub(super) lean_callees: Vec<Rc<ShapeTarget>>,
}

/// A compiled artifact's assumption that slot `index` of a [`SharedShape`]
/// holds only objects (or `null` when `req_obj_or_null`) carrying the exact
/// stable [`SharedShape`] `target` (raw word `expected_raw`).
#[derive(Clone, Trace, Finalize)]
pub(in super::super) struct SlotShapeDep {
    #[unsafe_ignore_trace]
    pub(in super::super) index: u8,
    pub(in super::super) target: SharedShape,
    #[unsafe_ignore_trace]
    pub(in super::super) expected_raw: usize,
}

/// A compiled artifact's assumption about the per-slot representations and/or
/// stability of one [`SharedShape`].
#[derive(Clone, Trace, Finalize)]
pub(in super::super) struct FieldRepDep {
    pub(in super::super) shape: SharedShape,
    #[unsafe_ignore_trace]
    pub(in super::super) req_non_owning: u64,
    #[unsafe_ignore_trace]
    pub(in super::super) req_int32: u64,
    #[unsafe_ignore_trace]
    pub(in super::super) req_number: u64,
    #[unsafe_ignore_trace]
    pub(in super::super) req_bool: u64,
    #[unsafe_ignore_trace]
    pub(in super::super) req_object: u64,
    #[unsafe_ignore_trace]
    pub(in super::super) req_obj_or_null: u64,
    #[unsafe_ignore_trace]
    pub(in super::super) require_stable: bool,
    pub(in super::super) req_slot_shapes: Vec<SlotShapeDep>,
}

impl FieldRepDep {
    #[inline]
    pub(super) fn is_valid(&self) -> bool {
        (self.shape.owning_slots() & self.req_non_owning) == 0
            && (self.shape.non_int32_slots() & self.req_int32) == 0
            && (self.shape.non_number_slots() & self.req_number) == 0
            && (self.shape.non_bool_slots() & self.req_bool) == 0
            && (self.shape.non_object_slots() & self.req_object) == 0
            && (self.shape.non_obj_or_null_slots() & self.req_obj_or_null) == 0
            && (!self.require_stable || self.shape.is_stable())
            && self.req_slot_shapes.iter().all(|slot| {
                slot.target.is_stable()
                    && self.shape.raw_slot_shape(u32::from(slot.index)) == slot.expected_raw
            })
    }
}

fn find_or_insert_field_rep_dep<'a>(
    deps: &'a mut Vec<FieldRepDep>,
    shape: &SharedShape,
) -> &'a mut FieldRepDep {
    let addr = shape.to_addr_usize();
    if let Some(pos) = deps.iter().position(|d| d.shape.to_addr_usize() == addr) {
        return &mut deps[pos];
    }
    deps.push(FieldRepDep {
        shape: shape.clone(),
        req_non_owning: 0,
        req_int32: 0,
        req_number: 0,
        req_bool: 0,
        req_object: 0,
        req_obj_or_null: 0,
        require_stable: false,
        req_slot_shapes: Vec::new(),
    });
    deps.last_mut().expect("just pushed")
}

pub(super) fn record_field_rep_dep(
    deps: &mut Vec<FieldRepDep>,
    shape: &SharedShape,
    index: u32,
    rep: crate::object::shape::shared_shape::SlotRep,
) {
    use crate::object::shape::shared_shape::SlotRep;
    if index >= 64 || rep == SlotRep::Any {
        return;
    }
    let bit = 1u64 << index;
    let (req_own, req_i32, req_num, req_bool, req_obj, req_obj_null) = match rep {
        SlotRep::Int32 => (bit, bit, bit, 0, 0, 0),
        SlotRep::Number => (bit, 0, bit, 0, 0, 0),
        SlotRep::Bool => (bit, 0, 0, bit, 0, 0),
        SlotRep::NonOwning => (bit, 0, 0, 0, 0, 0),
        SlotRep::Object => (0, 0, 0, 0, bit, bit),
        SlotRep::ObjectOrNull => (0, 0, 0, 0, 0, bit),
        SlotRep::Any => return,
    };
    let dep = find_or_insert_field_rep_dep(deps, shape);
    dep.req_non_owning |= req_own;
    dep.req_int32 |= req_i32;
    dep.req_number |= req_num;
    dep.req_bool |= req_bool;
    dep.req_object |= req_obj;
    dep.req_obj_or_null |= req_obj_null;
}

pub(super) fn record_field_rep_slot_shape_dep(
    deps: &mut Vec<FieldRepDep>,
    shape: &SharedShape,
    index: u32,
    rep: crate::object::shape::shared_shape::SlotRep,
    target: &SharedShape,
    expected_raw: usize,
) {
    record_field_rep_dep(deps, shape, index, rep);
    let Ok(idx) = u8::try_from(index) else {
        return;
    };
    let dep = find_or_insert_field_rep_dep(deps, shape);
    if !dep
        .req_slot_shapes
        .iter()
        .any(|s| s.index == idx && s.expected_raw == expected_raw)
    {
        dep.req_slot_shapes.push(SlotShapeDep {
            index: idx,
            target: target.clone(),
            expected_raw,
        });
    }
}

pub(super) fn record_shape_stability_dep(deps: &mut Vec<FieldRepDep>, shape: &SharedShape) {
    let dep = find_or_insert_field_rep_dep(deps, shape);
    dep.require_stable = true;
}

pub(super) fn lookup_known_shape(deps: &[FieldRepDep], known_clean: usize) -> Option<&SharedShape> {
    for dep in deps {
        if dep.shape.jit_raw_shape(false) == known_clean {
            return Some(&dep.shape);
        }
        for s in &dep.req_slot_shapes {
            if s.target.jit_raw_shape(false) == known_clean {
                return Some(&s.target);
            }
        }
    }
    None
}

#[derive(Default, Trace, Finalize)]
pub(in super::super) struct Dependencies {
    functions: Vec<Gc<Function>>,
    caches: Vec<Gc<NativeOwnCache>>,
    inherited_caches: Vec<Gc<NativeInheritedCache>>,
    inherited_slots: Vec<NativeInheritedSlot>,
    missing_slots: Vec<NativeMissingSlot>,
    own_snapshots: Vec<NativeOwnSnapshot>,
    write_transitions: Vec<NativeWriteTransition>,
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
    for_of_metas: Vec<Box<ArrayIteratorMeta>>,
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
    #[allow(
        clippy::vec_box,
        reason = "templates have stable addresses embedded in generated code"
    )]
    deferred_literals: Vec<Box<MaterializeTemplate>>,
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
    #[allow(
        clippy::vec_box,
        reason = "each cache address is embedded in generated code before the vec finishes growing"
    )]
    #[unsafe_ignore_trace]
    private_field_caches: Vec<Box<PrivateFieldSiteCache>>,
    #[allow(
        clippy::vec_box,
        reason = "each cache address is embedded in generated code before the vec finishes growing"
    )]
    dataview_caches: Vec<Box<DataViewSiteCache>>,
    #[allow(
        clippy::vec_box,
        reason = "each cache address is embedded in generated code before the vec finishes growing"
    )]
    object_assign_caches: Vec<Box<ObjectAssignSiteCache>>,
    #[unsafe_ignore_trace]
    targets: Vec<Rc<NativeTarget>>,
    #[unsafe_ignore_trace]
    pure_targets: Vec<Rc<NativeTarget>>,
    #[unsafe_ignore_trace]
    no_gc_targets: Vec<Rc<NativeTarget>>,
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
    speculative_ic_sites: Vec<(u64, u32, bool)>,
    #[unsafe_ignore_trace]
    const_globals: Vec<(usize, u32)>,
    #[unsafe_ignore_trace]
    const_mask_cache: Option<Box<Cell<ConstMaskCache>>>,
    pub(in super::super) field_reps: Box<FieldRepDeps>,
    pub(in super::super) const_deps: Box<ConstDeps>,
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
            || self
                .no_gc_targets
                .iter()
                .any(|target| !target.is_no_gc_active())
            || self.shape_targets.iter().any(|target| !target.is_active())
            || self.has_invalid_field_reps()
            || self
                .field_reps
                .lean_callees
                .iter()
                .any(|target| !target.is_lean_active())
            || self
                .const_deps
                .lean_callees
                .iter()
                .any(|target| !target.is_lean_active())
            || self.has_invalid_const_deps()
    }

    /// Returns `true` if any epoch-verified [`ConstDep`] assumption embedded in
    /// this artifact failed runtime re-verification.
    pub(in super::super) fn has_invalid_const_deps(&self) -> bool {
        !self.const_deps.deps.is_empty() && self.const_deps.failed.get()
    }

    /// Returns `true` if any [`SharedShape`] slot-representation assumption
    /// embedded in this artifact has been widened since compilation.
    pub(in super::super) fn has_invalid_field_reps(&self) -> bool {
        if self.field_reps.deps.is_empty() && self.field_reps.lean_callees.is_empty() {
            return false;
        }
        let cur = crate::object::shape::shared_shape::FIELD_REP_GEN
            .load(std::sync::atomic::Ordering::Relaxed);
        !verify_field_reps_inner(&self.field_reps, cur)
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

    pub(in super::super) fn has_allocating_no_gc_target(&self) -> bool {
        self.no_gc_targets
            .iter()
            .any(|target| target.allocates_gc.get())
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
    // A built-in still needs room for a call, even when its body lowers
    // to one instruction. At the depth limit resume in the VM before any
    // side effects of that call, including on recursive backedges.
    let mut depth = 1 + selected
        .loop_call_frames
        .max(usize::from(!selected.intrinsics.is_empty()));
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
    for site in selected.virtual_closures.values() {
        depth = depth.max(1 + max_inline_depth(&site.selected));
    }
    depth
}

fn max_inline_stack(function: &Function, selected: &Selected) -> usize {
    let base = function.frame_stack();
    let mut stack = base + selected.loop_call_frames * super::MAX_FRAME_STACK;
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
    for site in selected.virtual_closures.values() {
        stack = stack.max(base + max_inline_stack(&site.callee, &site.selected));
    }
    stack
}

fn has_root_self_tail_call(function: &Function, selected: &Selected) -> bool {
    let code = function.code();
    if !selected.virtual_closures.is_empty()
        || code.has_function_scope()
        || function.plan.lazy_vm_env
        || function.plan.has_virtual_arguments
        || function.plan.operations.first().is_none_or(|op| op.pc != 0)
    {
        return false;
    }
    let ops = &function.plan.operations;
    ops.iter().enumerate().any(|(idx, op)| {
        let Step::Call(argc) = op.step else {
            return false;
        };
        if argc != function.key.arguments {
            return false;
        }
        let Some(site) = selected.calls.get(&op.pc) else {
            return false;
        };
        !site.boundary
            && site
                .targets
                .iter()
                .any(|t| matches!(t, Call::SelfRecursive(_)))
            && is_proper_tail_return(ops, idx)
    })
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
    let observed_inputs: Vec<runtime::ObservedInput> = tier
        .observed_inputs(function.key)
        .map(<[runtime::ObservedInput]>::to_vec)
        .unwrap_or_default();
    let module = &mut *tier.module;
    let mut context = module.make_context();
    context.func.signature = module.make_signature();
    context
        .func
        .signature
        .params
        .extend([AbiParam::new(WORD); 6]);
    context.func.signature.returns.push(AbiParam::new(WORD));
    let self_inline_stack = max_inline_stack(function, selected);
    let self_inline_depth = max_inline_depth(selected);
    // Self calls share the current artifact and its full clobber set.
    // Allocation and writes do not require a VM frame. Only publish this
    // entry to other artifacts under a shape-preserving contract below.
    // Read-only shape-preserving callees (including mutually recursive cycles and
    // hot leaf/loop helpers like `sc_assq` or vector math) can publish a register-ABI
    // lean entry for direct calls from other optimizing artifacts.
    let lean_direct = selected.stable_shape_preservation
        && selected.preserves_shapes
        && selected.written_globals.is_empty()
        && selected.written_properties.is_empty()
        && selected.written_captured.is_empty();
    let lean_self_entry = (selected.has_self_recursion || lean_direct)
        && !selected.materializes
        && function.key.arguments <= 2
        && !function.plan.has_virtual_arguments
        && !function.plan.lazy_vm_env
        && !function.code().has_function_scope()
        && function.primary_callee_bits.is_some()
        && !has_calling_loop_site_recursive(function, selected)
        && function
            .plan
            .operations
            .first()
            .is_some_and(|op| op.pc == 0 && op.depth == 0);
    let (predeclared_id, self_func) = if selected.has_self_recursion {
        let name = if lean_self_entry {
            format!("optimized_{serial}_self")
        } else {
            format!("optimized_{serial}")
        };
        let id = module
            .declare_function(&name, Linkage::Local, &context.func.signature)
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
    let &[activation, input_ptr, receiver, first, second, depth] = builder.block_params(entry)
    else {
        unreachable!()
    };
    let context_ptr = builder.ins().load(
        WORD,
        IMMUTABLE_WORD,
        activation,
        offset_of!(Activation, context) as i32,
    );
    let objects_ptr = builder.ins().load(
        WORD,
        IMMUTABLE_WORD,
        activation,
        offset_of!(Activation, objects) as i32,
    );
    let realm_global_poison_addr = function.realm.environment().jit_poison_flag() as usize;
    let realm_clean_env_gen = (crate::environments::env_layout_gen()
        == function.realm.clean_env_gen())
    .then(|| function.realm.clean_env_gen());
    let root_global_poison_addr = if !selected.materializes
        && !has_calling_loop_site_recursive(function, selected)
        && needs_binding_env_guard_recursive(function, selected)
    {
        realm_global_poison_addr
    } else {
        0
    };
    let returns = builder.create_block();
    builder.append_block_param(returns, WORD);
    let scratch_zero_word = builder.ins().iconst(WORD, 0);
    let scratch_zero_i8 = builder.ins().iconst(types::I8, 0);
    let scratch_array_vars: [(Variable, Variable, Variable); runtime::SCRATCH_ARRAY_LANES] =
        std::array::from_fn(|_| {
            let base = builder.declare_var(WORD);
            let len = builder.declare_var(WORD);
            let active = builder.declare_var(types::I8);
            builder.def_var(base, scratch_zero_word);
            builder.def_var(len, scratch_zero_word);
            builder.def_var(active, scratch_zero_i8);
            (base, len, active)
        });
    let dependencies = Dependencies::default();
    let initial_field_rep_gen = crate::object::shape::shared_shape::FIELD_REP_GEN
        .load(std::sync::atomic::Ordering::Relaxed);
    dependencies
        .field_reps
        .verified_gen
        .set(initial_field_rep_gen);
    // SAFETY: `const_gen_addr` points to `Tier`'s live `const_gen` cell.
    let initial_const_gen = unsafe { *(const_gen_addr as *const u64) };
    dependencies.const_deps.verified_gen.set(initial_const_gen);
    let mut emitter = Emitter {
        signatures: Signatures::new(&mut builder, module),
        builder: &mut builder,
        activation,
        context: context_ptr,
        objects: objects_ptr,
        self_func,
        lean_self_entry,
        self_arguments: function.key.arguments,
        self_inline_stack,
        self_inline_depth,
        const_gen_addr,
        const_mask_cache_addr: 0,
        valid_mask_slots: Vec::new(),
        const_shared_shapes: FxHashSet::default(),
        spec_written_shapes: Vec::new(),
        const_global_slots: FxHashSet::default(),
        spec_written_global_slots: Vec::new(),
        cold: false,
        staged_init_all_primitive: true,
        staged_init_types: Vec::new(),
        dependencies,
        potential_field_rep_shapes: Vec::new(),
        has_stability_deps: false,
        has_lean_callees: false,
        has_lean_field_rep_callees: false,
        field_rep_dirty: FieldRepDirty::None,
        has_potential_const_deps: false,
        const_deps_dirty: false,
        const_dep_keys: FxHashSet::default(),
        const_global_epoch_keys: FxHashSet::default(),
        inherited_epoch_keys: FxHashSet::default(),
        vconstruct_epoch_keys: FxHashSet::default(),
        array_proto_epoch: None,
        instanceof_epoch_bits: FxHashSet::default(),
        profiling: tier.profile.is_some(),
        preemption_checks: tier.preemption_checks,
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
        recording_length_aliases: None,
        no_gc: !selected.may_allocate_gc,
        caller_has_unrooted_objects: false,
        clobber_epoch: 0,
        type_names,
        facts: Vec::new(),
        captured_slots: Vec::new(),
        captured_batch_vars: Vec::new(),
        realm_global_poison_addr,
        realm_clean_env_gen,
        root_global_poison_addr,
        holders: FxHashMap::default(),
        primary_holder: None,
        global_values: FxHashMap::default(),
        const_global_valid_mask: None,
        const_global_all_bits: 0,
        const_global_bits: FxHashMap::default(),
        const_global_shared_mask: 0,
        const_global_shared_by_slot: FxHashMap::default(),
        const_global_by_object_slot: FxHashMap::default(),
        const_global_by_name: FxHashMap::default(),
        inherited_valid_mask: None,
        inherited_all_bits: 0,
        inherited_values: FxHashMap::default(),
        inherited_shared_mask: 0,
        inherited_shared_by_slot: FxHashMap::default(),
        inherited_by_object_slot: FxHashMap::default(),
        inherited_by_name: FxHashMap::default(),
        array_proto_clean: None,
        instanceof_valid_mask: None,
        instanceof_all_bits: 0,
        next_instanceof_bit: 0,
        instanceof_bit_limit: 0,
        const_instanceof_caches: FxHashMap::default(),
        vconstruct_valid_mask: None,
        vconstruct_all_bits: 0,
        vconstruct_guards: FxHashMap::default(),
        vconstruct_shared_mask: 0,
        vconstruct_shared_by_slot: FxHashMap::default(),
        vconstruct_by_object_slot: FxHashMap::default(),
        vconstruct_by_name: FxHashMap::default(),
        skip_const_globals: tier.mutated_globals.clone(),
        self_stored_names: FxHashSet::default(),
        pinned_const_objects: FxHashSet::default(),
        nonzero: Vec::new(),
        next_virtual_id: 0,
        scratch_array_vars,
        scratch_arrays_claimed: 0,
        next_alias: 1,
        saved_frame: ScratchSlot::default(),
        frame_state: ScratchSlot::default(),
        exit_inputs: ScratchSlot::default(),
        exit_fields: ScratchSlot::default(),
        call_inputs: ScratchSlot::default(),
        active_frames: Vec::new(),
        call_result: ScratchSlot::default(),
        slot_cache: FxHashMap::default(),
        private_slot_cache: FxHashMap::default(),
        return_slot_cache: ReturnMerge::Disabled,
        collect_next_return_slot_cache: false,
        last_return_slot_cache: None,
        known_arrays: FxHashMap::default(),
        return_known_arrays: ReturnMerge::Disabled,
        last_return_known_arrays: None,
        slot_cache_mutated: SlotCacheMutation::None,
        slot_cache_allocated: false,
        known_valid_masks: KnownValidMasks::default(),
        return_known_masks: ReturnMerge::Disabled,
        last_return_known_masks: None,
        value_knowledge: ValueKnowledge::default(),
        return_value_knowledge: ReturnMerge::Disabled,
        last_return_value_knowledge: None,
        object_roots_emitted: 0,
        owned_roots_emitted: 0,
        vclosure_frames: Vec::new(),
        vclosure_defs: FxHashMap::default(),
        vclosure_targets: FxHashMap::default(),
        deferred_literal_exit: None,
    };
    let mut new_const_shared_shapes: Vec<usize> = Vec::new();
    let mut new_const_global_slots: Vec<(usize, u32)> = Vec::new();
    let allow_epoch_const_deps = emitter.allow_speculate_ic;
    emitter.predeclare_global_values(
        function,
        selected,
        allow_epoch_const_deps,
        &tier.written_shared_shapes,
        &tier.written_global_slots,
        &mut new_const_shared_shapes,
        &mut new_const_global_slots,
    );
    emitter.predeclare_field_reps(function, selected);
    let root_input_types: Vec<KnownType> = if !observed_inputs.is_empty()
        && function
            .plan
            .operations
            .first()
            .is_some_and(|op| op.pc == 0)
        && !has_root_self_tail_call(function, selected)
    {
        let mut uses_this = false;
        let mut used_args_mask = 0u32;
        for op in &function.plan.operations {
            match op.step {
                Step::This(_) => uses_this = true,
                Step::Argument(_, arg) if arg < 32 => used_args_mask |= 1u32 << arg,
                _ => {}
            }
        }
        let expected_len = function.key.arguments + 2;
        let mut types = vec![KnownType::Any; expected_len];
        let mut any_specialized = false;
        let allow_shape_guard =
            !lean_self_entry && emitter.allow_speculate_ic && function.plan.has_loop_count;
        for (idx, obs) in observed_inputs.iter().enumerate().take(expected_len) {
            let used = match idx {
                0 => uses_this,
                1 => false,
                arg => (arg - 2) < 32 && (used_args_mask & (1u32 << (arg - 2))) != 0,
            };
            if !used {
                continue;
            }
            let ty = match obs {
                runtime::ObservedInput::Int32 => KnownType::Int32,
                runtime::ObservedInput::Float => KnownType::Float,
                runtime::ObservedInput::Number => KnownType::Number,
                runtime::ObservedInput::Bool => KnownType::Bool,
                runtime::ObservedInput::ObjectShape(shape, raw)
                    if allow_shape_guard
                        && shape.is_stable()
                        && shape.is_ordinary_named_reads() =>
                {
                    record_shape_stability_dep(&mut emitter.dependencies.field_reps.deps, shape);
                    emitter.has_stability_deps = true;
                    let addr = shape.to_addr_usize();
                    if !emitter.potential_field_rep_shapes.contains(&addr) {
                        emitter.potential_field_rep_shapes.push(addr);
                    }
                    KnownType::ObjectShape(*raw)
                }
                _ => KnownType::Any,
            };
            if ty != KnownType::Any {
                types[idx] = ty;
                any_specialized = true;
            }
        }
        if any_specialized { types } else { Vec::new() }
    } else {
        Vec::new()
    };
    let self_return_type = {
        let root_opaque = plan_opaque_pcs(function, selected);
        let mut fr = FieldRepContext {
            allow_speculate_ic: emitter.allow_speculate_ic,
            ic_fallback_sites: &emitter.ic_fallback_sites,
            deps: &mut emitter.dependencies.field_reps.deps,
            has_stability_deps: &mut emitter.has_stability_deps,
        };
        if selected.has_self_recursion {
            let mut current = KnownType::Bottom;
            let mut converged = false;
            for _ in 0..3 {
                let next = function
                    .plan
                    .value_types(
                        function,
                        selected,
                        &root_input_types,
                        &root_opaque,
                        function.key.arguments,
                        &emitter.skip_const_globals,
                        current,
                        FloatDemandHint::default(),
                        None,
                        Some(&mut fr),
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
                    &root_input_types,
                    &root_opaque,
                    function.key.arguments,
                    &emitter.skip_const_globals,
                    KnownType::Any,
                    FloatDemandHint::default(),
                    None,
                    Some(&mut fr),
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
    emitter.predeclare_inherited_values(
        function,
        selected,
        allow_epoch_const_deps,
        &tier.written_shared_shapes,
        &tier.written_global_slots,
        &mut new_const_shared_shapes,
        &mut new_const_global_slots,
    );
    emitter.predeclare_array_proto_clean(
        function,
        selected,
        allow_epoch_const_deps,
        &mut new_const_global_slots,
    );
    emitter.predeclare_instanceof_valid(
        function,
        selected,
        allow_epoch_const_deps,
        &tier.written_shared_shapes,
        &tier.written_global_slots,
        &mut new_const_shared_shapes,
        &mut new_const_global_slots,
    );
    let vconstruct_slots = emitter.predeclare_vconstruct_valid(
        function,
        selected,
        allow_epoch_const_deps,
        &tier.written_shared_shapes,
        &tier.written_global_slots,
        &mut new_const_shared_shapes,
        &mut new_const_global_slots,
    );
    emitter.predeclare_primary_holder(function, selected);
    let (has_lean_callees, has_lean_const_callees, has_lean_fr_callees) =
        lean_native_call_needs_recursive(selected);
    emitter.has_lean_callees = has_lean_callees;
    emitter.has_lean_field_rep_callees = has_lean_fr_callees;
    emitter.has_potential_const_deps = has_lean_const_callees
        || !emitter.const_global_epoch_keys.is_empty()
        || !emitter.inherited_epoch_keys.is_empty()
        || !emitter.vconstruct_epoch_keys.is_empty()
        || emitter.array_proto_epoch.is_some()
        || !emitter.instanceof_epoch_bits.is_empty();

    let mut const_global_cacheable_mask = 0u64;
    let mut inherited_cacheable_mask = 0u64;
    let mut vconstruct_cacheable_mask = 0u64;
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
    for (bit_mask, watched_slots) in vconstruct_slots {
        let cacheable = watched_slots.iter().all(|&(hkey, slot_index)| {
            (hkey.1 != Shape::JIT_SHARED_TAG || !tier.written_shared_shapes.contains(&hkey.2))
                && !tier.written_global_slots.contains(&(hkey.0, slot_index))
        });
        if cacheable {
            vconstruct_cacheable_mask |= bit_mask;
            for (hkey, slot_index) in watched_slots {
                new_const_global_slots.push((hkey.0, slot_index));
                if hkey.1 == Shape::JIT_SHARED_TAG {
                    new_const_shared_shapes.push(hkey.2);
                }
            }
        }
    }
    emitter.mark_valid_mask_cacheable(emitter.const_global_valid_mask, const_global_cacheable_mask);
    emitter.mark_valid_mask_cacheable(emitter.inherited_valid_mask, inherited_cacheable_mask);
    emitter.mark_valid_mask_cacheable(emitter.instanceof_valid_mask, emitter.instanceof_all_bits);
    emitter.mark_valid_mask_cacheable(emitter.vconstruct_valid_mask, vconstruct_cacheable_mask);
    if let Some(((_, array_proto_ptr, object_proto_ptr), mask_var, bit_mask)) =
        emitter.array_proto_clean
    {
        emitter.mark_valid_mask_cacheable(Some(mask_var), bit_mask);
        new_const_global_slots.push((array_proto_ptr, u32::MAX));
        new_const_global_slots.push((object_proto_ptr, u32::MAX));
    }
    let mut const_shared_shapes = tier.const_shared_shapes.clone();
    const_shared_shapes.extend(new_const_shared_shapes.iter().copied());
    emitter.const_shared_shapes = const_shared_shapes;
    let mut const_global_slots = tier.const_global_slots.clone();
    const_global_slots.extend(new_const_global_slots.iter().copied());
    emitter.const_global_slots = const_global_slots;

    if lean_self_entry {
        let holder_param =
            (selected.has_self_recursion && function.key.arguments <= 1).then_some(second);
        emitter.init_const_mask_cache_lean(input_ptr, holder_param);
    } else {
        emitter.init_const_mask_cache();
    }

    let (entry_input_ptr, inputs) = if lean_self_entry {
        let primary_callee = emitter.immediate(
            function
                .primary_callee_bits
                .expect("lean self entry requires primary_callee_bits"),
        );
        let mut inputs = Vec::with_capacity(function.key.arguments + 2);
        inputs.push(Pair { bits: receiver });
        inputs.push(primary_callee);
        if function.key.arguments >= 1 {
            inputs.push(Pair { bits: first });
        }
        if function.key.arguments >= 2 {
            inputs.push(Pair { bits: second });
        }
        (None, inputs)
    } else {
        (
            Some(input_ptr),
            emitter.inputs(
                input_ptr,
                &[receiver, first, second],
                function.key.arguments,
            ),
        )
    };
    emitter.function(
        function,
        selected,
        FrameEntry {
            loop_batch: None,
            input_ptr: entry_input_ptr,
            inputs: &inputs,
            depth,
            returns,
            callers: &[],
            caller_exit: None,
            construct_miss: None,
            staged_init: None,
            staged_deferred: None,
            staged_deferred_array: None,
            input_facts: &[],
            input_types: &root_input_types,
            input_virtuals: &[],
            input_virtual_arrays: &[],
            input_const_objects: &[],
            input_aliases: &[],
            return_virtual: None,
            return_transient: None,
            return_no_gc_object: false,
            is_construct: false,
            vclosure: None,
            float_demand: FloatDemandHint::default(),
        },
    );
    emitter.builder.switch_to_block(returns);
    let const_mask_cache_addr = emitter.const_mask_cache_addr;
    let valid_mask_cacheables: Vec<u64> = emitter
        .valid_mask_slots
        .iter()
        .map(|s| s.cacheable_mask)
        .collect();
    let has_primary_holder = emitter.primary_holder.is_some();
    let check_field_reps =
        emitter.allow_speculate_ic && !emitter.potential_field_rep_shapes.is_empty();
    let effective_may_allocate_gc = !emitter.no_gc;
    let dependencies = emitter.dependencies;
    let nonzero = emitter.nonzero;
    let spec_written_shapes = emitter.spec_written_shapes;
    let spec_written_global_slots = emitter.spec_written_global_slots;
    let primary_holder_key = emitter.primary_holder.map(|(hkey, _)| hkey);
    let value = Pair::block_params(&builder, returns);
    builder.ins().return_(&[value.bits]);
    builder.seal_all_blocks();
    builder.finalize();
    fold_known_branches(&mut context.func, &nonzero);
    elide_boxing_roundtrips(&mut context.func);
    prune_dead_and_trivial_block_params(&mut context.func);
    if unbox_boxed_block_params(&mut context.func) {
        prune_dead_and_trivial_block_params(&mut context.func);
    }
    sink_cold_only_boxing(&mut context.func);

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
    let root_poison_addr = if root_global_poison_addr != 0 {
        root_global_poison_addr
    } else if needs_binding_env_guard_recursive(function, selected) {
        realm_global_poison_addr
    } else {
        0
    };
    let lean_clean_env_gen =
        realm_clean_env_gen.filter(|_| root_poison_addr == realm_global_poison_addr);
    let passes_holder_in_second =
        selected.has_self_recursion && function.key.arguments <= 1 && has_primary_holder;
    // Direct lean callers from other artifacts verify this artifact's
    // `const_deps` (syncing `ConstMaskCache::generation` to `Tier::const_gen`)
    // and pass zero for the incoming mask/holder, so `init_const_mask_cache_lean`
    // safely reads generation-checked cached masks and primary holder data.
    let publish_direct_lean = lean_self_entry && selected.preserves_shapes;
    let needs_field_rep_check = (check_field_reps && !dependencies.field_reps.deps.is_empty())
        || !dependencies.field_reps.lean_callees.is_empty();
    let needs_const_deps_check = !dependencies.const_deps.deps.is_empty()
        || !dependencies.const_deps.lean_callees.is_empty()
        || const_mask_cache_addr != 0;
    let result = (|| {
        let id = if let Some(id) = predeclared_id {
            id
        } else {
            let name = if lean_self_entry {
                format!("optimized_{serial}_lean")
            } else {
                format!("optimized_{serial}")
            };
            module
                .declare_function(&name, Linkage::Local, &context.func.signature)
                .ok()?
        };
        module.define_function(id, &mut context).ok()?;
        let mut code_bytes = context.compiled_code()?.code_buffer().len();
        let entry_id = if lean_self_entry {
            let (wrapper_id, wrapper_bytes) = compile_lean_external_entry(
                module,
                serial,
                id,
                function,
                self_inline_stack,
                self_inline_depth,
                root_poison_addr,
                lean_clean_env_gen,
                const_gen_addr,
                const_mask_cache_addr,
                &valid_mask_cacheables,
                has_primary_holder,
                passes_holder_in_second,
                needs_field_rep_check,
                !dependencies.const_deps.deps.is_empty()
                    || !dependencies.const_deps.lean_callees.is_empty(),
                &dependencies,
            )?;
            code_bytes += wrapper_bytes;
            wrapper_id
        } else {
            id
        };
        module.finalize_definitions().ok()?;
        let entry_addr = module.get_finalized_function(entry_id);
        let lean_addr = if publish_direct_lean {
            module.get_finalized_function(id) as usize
        } else {
            0
        };
        Some((entry_addr, lean_addr, code_bytes))
    })();
    let Some((address, lean_entry, code_bytes)) = result else {
        // Keep already published entries and shut off further definitions.
        tier.work = runtime::MAX_WORK;
        return None;
    };
    let lean_contract = (lean_entry != 0).then(|| LeanContract {
        primary_callee_bits: function
            .primary_callee_bits
            .expect("lean entry requires primary_callee_bits"),
        arguments: function.key.arguments,
        inline_stack: self_inline_stack,
        inline_depth: self_inline_depth,
        root_poison_addr,
        clean_env_gen: lean_clean_env_gen,
        passes_holder_in_second,
        needs_field_rep_check,
        needs_const_deps_check,
    });
    // Ensure every direct lean callee is verified at this artifact's initial
    // `(const_gen, field_rep_gen)` epochs so callers entering at those epochs
    // never skip verifying a stale callee.
    for st in &dependencies.const_deps.lean_callees {
        let art_ptr = st.lean_artifact.get();
        if !art_ptr.is_null() {
            // SAFETY: `lean_artifact` is live while active in `Tier.functions`.
            let callee_art = unsafe { &*art_ptr };
            if !verify_const_deps_inner(
                &callee_art.dependencies.const_deps,
                initial_const_gen,
                std::ptr::null_mut(),
                false,
            ) {
                st.clear_lean();
            }
        }
    }
    for st in &dependencies.field_reps.lean_callees {
        let art_ptr = st.lean_artifact.get();
        if !art_ptr.is_null() {
            // SAFETY: `lean_artifact` is live while active in `Tier.functions`.
            let callee_art = unsafe { &*art_ptr };
            if !verify_field_reps_inner(&callee_art.dependencies.field_reps, initial_field_rep_gen)
            {
                st.clear_lean();
            }
        }
    }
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
        lean_entry,
        lean_contract,
        target: Rc::clone(target),
        shape_target: OnceCell::new(),
        depth: selected.depth,
        stack: selected.stack,
        frame_stack: selected.frame_stack,
        inline_stack: max_inline_stack(function, selected),
        recursive: selected.recursive,
        materializes: selected.materializes,
        may_allocate_gc: effective_may_allocate_gc,
        needs_vm_frame: function.plan.needs_vm_frame,
        lazy_vm_env: function.plan.lazy_vm_env,
        unvirtualized_local_closures: !function.plan.local_closures.is_empty()
            && selected.virtual_closures.is_empty(),
        pure_constructor: selected.pure_constructor,
        preserves_shapes: selected.preserves_shapes,
        stable_shape_preservation: selected.stable_shape_preservation,
        written_globals: selected.written_globals.clone(),
        written_properties: selected.written_properties.clone(),
        written_captured: selected.written_captured.clone(),
        return_type: self_return_type,
        reclaims_roots,
        retains_frame: selected.retains_frame(&function.plan),
        preemption_checks: tier.preemption_checks,
        enabled: Cell::new(1),
        retry: Cell::new(false),
        ir_work: work,
        misses: Cell::new(0),
        samples: Cell::new(0),
        sampled_exits: Cell::new(0),
        dependencies,
    }))
}

#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
fn compile_lean_external_entry(
    module: &mut crate::jit::memory::JitModule,
    serial: usize,
    inner_id: cranelift_module::FuncId,
    function: &Gc<Function>,
    inline_stack: usize,
    inline_depth: usize,
    root_poison_addr: usize,
    clean_env_gen: Option<u64>,
    const_gen_addr: usize,
    const_mask_cache_addr: usize,
    valid_mask_cacheables: &[u64],
    has_primary_holder: bool,
    passes_holder_in_second: bool,
    check_field_reps: bool,
    check_const_deps: bool,
    dependencies: &Dependencies,
) -> Option<(cranelift_module::FuncId, usize)> {
    let mut ctx = module.make_context();
    ctx.func.signature = module.make_signature();
    ctx.func.signature.params.extend([AbiParam::new(WORD); 6]);
    ctx.func.signature.returns.push(AbiParam::new(WORD));
    let inner_ref = module.declare_func_in_func(inner_id, &mut ctx.func);
    let mut bctx = FunctionBuilderContext::new();
    let mut builder = FunctionBuilder::new(&mut ctx.func, &mut bctx);
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    let &[activation, input_ptr, receiver, first, second, depth] = builder.block_params(entry)
    else {
        unreachable!()
    };

    let miss = builder.create_block();
    builder.set_cold_block(miss);
    let zero = builder.ins().iconst(WORD, 0);

    // 1. Verify callee == primary_callee_bits (offset 8 in input_ptr: [this, callee, ...]).
    let primary_bits = function
        .primary_callee_bits
        .expect("lean external entry requires primary_callee_bits");
    let callee = builder.ins().load(
        WORD,
        IMMUTABLE_WORD,
        input_ptr,
        size_of::<NativeValue>() as i32,
    );
    let wrong_callee = builder
        .ins()
        .icmp_imm(IntCC::NotEqual, callee, primary_bits as i64);
    let b1 = builder.create_block();
    builder.ins().brif(wrong_callee, miss, &[], b1, &[]);
    builder.switch_to_block(b1);

    // 2. Verify realm global poison flag / clean env generation (if needed).
    if let Some(expected) = clean_env_gen {
        let gen_ptr = builder.ins().iconst(
            WORD,
            crate::environments::env_layout_gen_ptr() as usize as i64,
        );
        let cur_gen = builder.ins().load(WORD, MemFlags::trusted(), gen_ptr, 0);
        let changed = builder
            .ins()
            .icmp_imm(IntCC::NotEqual, cur_gen, expected as i64);
        let b_next = builder.create_block();
        builder.ins().brif(changed, miss, &[], b_next, &[]);
        builder.switch_to_block(b_next);
    } else if root_poison_addr != 0 {
        let flag = builder.ins().iconst(WORD, root_poison_addr as i64);
        let poisoned = builder.ins().load(types::I8, MemFlags::trusted(), flag, 0);
        let b_next = builder.create_block();
        builder.ins().brif(poisoned, miss, &[], b_next, &[]);
        builder.switch_to_block(b_next);
    }

    // 3. Verify remaining_stack >= inline_stack.
    let remaining_stack = builder.ins().load(
        WORD,
        MemFlags::trusted(),
        activation,
        offset_of!(Activation, remaining_stack) as i32,
    );
    let stack_overflow = builder.ins().icmp_imm(
        IntCC::UnsignedLessThan,
        remaining_stack,
        inline_stack as i64,
    );
    let b2 = builder.create_block();
    builder.ins().brif(stack_overflow, miss, &[], b2, &[]);
    builder.switch_to_block(b2);

    // 4. Verify depth + (inline_depth - 1) <= max_depth (if inline_depth > 1).
    if inline_depth > 1 {
        let deepest = builder.ins().iadd_imm(depth, (inline_depth - 1) as i64);
        let max_depth = builder.ins().load(
            WORD,
            MemFlags::trusted(),
            activation,
            offset_of!(Activation, max_depth) as i32,
        );
        let overflow = builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, deepest, max_depth);
        let b_next = builder.create_block();
        builder.ins().brif(overflow, miss, &[], b_next, &[]);
        builder.switch_to_block(b_next);
    }

    // 5. Verify FIELD_REP_GEN (if this artifact relies on field representations).
    if check_field_reps {
        let gen_ptr =
            std::ptr::from_ref(&crate::object::shape::shared_shape::FIELD_REP_GEN) as usize;
        let deps_ptr = std::ptr::from_ref(&*dependencies.field_reps) as usize;
        let gen_addr = builder.ins().iconst(WORD, gen_ptr as i64);
        let cur_gen = builder.ins().load(WORD, MemFlags::trusted(), gen_addr, 0);
        let deps_addr = builder.ins().iconst(WORD, deps_ptr as i64);
        let verified_gen = builder.ins().load(
            WORD,
            MemFlags::trusted(),
            deps_addr,
            offset_of!(FieldRepDeps, verified_gen) as i32,
        );
        let changed = builder.ins().icmp(IntCC::NotEqual, cur_gen, verified_gen);
        let verify_blk = builder.create_block();
        builder.set_cold_block(verify_blk);
        let cont_blk = builder.create_block();
        builder.ins().brif(changed, verify_blk, &[], cont_blk, &[]);
        builder.switch_to_block(verify_blk);
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(WORD));
        sig.returns.push(AbiParam::new(types::I8));
        let sig_ref = builder.import_signature(sig);
        let helper = builder
            .ins()
            .iconst(WORD, verify_field_reps as *const () as usize as i64);
        let call = builder.ins().call_indirect(sig_ref, helper, &[deps_addr]);
        let ok = builder.inst_results(call)[0];
        builder.ins().brif(ok, cont_blk, &[], miss, &[]);
        builder.switch_to_block(cont_blk);
    }

    // 5b. Verify epoch-guarded constant dependencies (`Tier::const_gen`).
    if check_const_deps {
        let gen_addr = builder.ins().iconst(WORD, const_gen_addr as i64);
        let cur_gen = builder.ins().load(WORD, MemFlags::trusted(), gen_addr, 0);
        let deps_ptr = std::ptr::from_ref(&*dependencies.const_deps) as usize;
        let deps_addr = builder.ins().iconst(WORD, deps_ptr as i64);
        let verified_gen = builder.ins().load(
            WORD,
            MemFlags::trusted(),
            deps_addr,
            offset_of!(ConstDeps, verified_gen) as i32,
        );
        let changed = builder.ins().icmp(IntCC::NotEqual, cur_gen, verified_gen);
        let verify_blk = builder.create_block();
        builder.set_cold_block(verify_blk);
        let cont_blk = builder.create_block();
        builder.ins().brif(changed, verify_blk, &[], cont_blk, &[]);
        builder.switch_to_block(verify_blk);
        let mut sig = module.make_signature();
        sig.params.extend([
            AbiParam::new(WORD),
            AbiParam::new(WORD),
            AbiParam::new(WORD),
        ]);
        sig.returns.push(AbiParam::new(types::I8));
        let sig_ref = builder.import_signature(sig);
        let helper = builder
            .ins()
            .iconst(WORD, verify_const_deps as *const () as usize as i64);
        let call = builder
            .ins()
            .call_indirect(sig_ref, helper, &[activation, deps_addr, gen_addr]);
        let ok = builder.inst_results(call)[0];
        builder.ins().brif(ok, cont_blk, &[], miss, &[]);
        builder.switch_to_block(cont_blk);
    }

    // 6. Validate ConstMaskCache generation and load valid_mask[0] + primary_holder (if argc <= 1).
    let (valid_mask_0, second_or_holder) = if const_mask_cache_addr != 0 {
        let gen_ptr = builder.ins().iconst(WORD, const_gen_addr as i64);
        let act_gen = builder.ins().load(WORD, MemFlags::trusted(), gen_ptr, 0);
        let cache = builder.ins().iconst(WORD, const_mask_cache_addr as i64);
        let cached_gen = builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cache,
            offset_of!(ConstMaskCache, generation) as i32,
        );
        let same = builder.ins().icmp(IntCC::Equal, act_gen, cached_gen);
        let reset = builder.create_block();
        builder.set_cold_block(reset);
        let ready = builder.create_block();
        builder.ins().brif(same, ready, &[], reset, &[]);

        builder.switch_to_block(reset);
        for (idx, &cacheable) in valid_mask_cacheables.iter().enumerate() {
            if cacheable != 0 {
                let off = offset_of!(ConstMaskCache, masks) + idx * size_of::<u64>();
                builder
                    .ins()
                    .store(MemFlags::trusted(), zero, cache, off as i32);
            }
        }
        if has_primary_holder {
            builder.ins().store(
                MemFlags::trusted(),
                zero,
                cache,
                offset_of!(ConstMaskCache, primary_holder_data) as i32,
            );
        }
        builder.ins().store(
            MemFlags::trusted(),
            act_gen,
            cache,
            offset_of!(ConstMaskCache, generation) as i32,
        );
        builder.ins().jump(ready, &[]);

        builder.switch_to_block(ready);
        let vm0 = if valid_mask_cacheables.first().copied().unwrap_or(0) != 0 {
            builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache,
                offset_of!(ConstMaskCache, masks) as i32,
            )
        } else {
            zero
        };
        let second_arg = if passes_holder_in_second {
            builder.ins().load(
                WORD,
                MemFlags::trusted(),
                cache,
                offset_of!(ConstMaskCache, primary_holder_data) as i32,
            )
        } else {
            second
        };
        (vm0, second_arg)
    } else {
        (zero, second)
    };

    // 7. Call lean internal self-recursive body and return its result directly.
    let call = builder.ins().call(
        inner_ref,
        &[
            activation,
            valid_mask_0,
            receiver,
            first,
            second_or_holder,
            depth,
        ],
    );
    let ret = builder.inst_results(call)[0];
    builder.ins().return_(&[ret]);

    // Cold entry miss: capture pc=0 frame from caller's `input_ptr` and return DEOPT_SENTINEL.
    builder.switch_to_block(miss);
    let (live_at_zero, _) = function.plan.exit_layout(0);
    let state_words = live_at_zero.count_ones() as usize + 1;
    let state_slot = builder.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        (state_words * size_of::<u64>()) as u32,
        3,
    ));
    let state_ptr = builder.ins().stack_addr(WORD, state_slot, 0);
    let undef = builder
        .ins()
        .iconst(WORD, JsValue::undefined().jit_bits() as i64);
    for idx in 0..state_words {
        builder.ins().store(
            MemFlags::trusted(),
            undef,
            state_ptr,
            (idx * size_of::<u64>()) as i32,
        );
    }
    let mut cap_sig = module.make_signature();
    cap_sig.params.extend([AbiParam::new(WORD); 6]);
    let cap_sig_ref = builder.import_signature(cap_sig);
    let cap_fn = builder.ins().iconst(
        WORD,
        runtime::capture_exit_frame::<false> as *const () as usize as i64,
    );
    let fn_ptr = builder.ins().iconst(
        WORD,
        std::ptr::from_ref::<Function>(&**function) as usize as i64,
    );
    let site = builder.ins().iconst(
        WORD,
        runtime::ExitSite::new(0, 0, false, false).0.cast_signed(),
    );
    builder.ins().call_indirect(
        cap_sig_ref,
        cap_fn,
        &[activation, fn_ptr, input_ptr, state_ptr, site, zero],
    );
    let sentinel = builder.ins().iconst(WORD, runtime::DEOPT_SENTINEL as i64);
    builder.ins().return_(&[sentinel]);

    builder.seal_all_blocks();
    builder.finalize();

    let id = module
        .declare_function(
            &format!("optimized_{serial}"),
            Linkage::Local,
            &ctx.func.signature,
        )
        .ok()?;
    module.define_function(id, &mut ctx).ok()?;
    let bytes = ctx.compiled_code()?.code_buffer().len();
    Some((id, bytes))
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
    objects: Value,
    self_func: Option<FuncRef>,
    /// True when direct self-recursive calls enter a lean internal body that skips
    /// external prologue guards (callee, root poison, stack/depth, field-rep, `const_gen`)
    /// and receives `valid_mask_slots[0]` (and `primary_holder` when `argc <= 1`) in registers.
    lean_self_entry: bool,
    self_arguments: usize,
    self_inline_stack: usize,
    self_inline_depth: usize,
    /// Heap-pinned address of `Tier::const_gen` for cross-call cache validation.
    const_gen_addr: usize,
    /// Heap-pinned address of `Dependencies::const_mask_cache`, or `0` if unused.
    const_mask_cache_addr: usize,
    /// Packed 64-bit validity mask variables shared across constant-global,
    /// inherited-prototype, `instanceof`, and `vconstruct` guards (almost always 1 slot).
    valid_mask_slots: Vec<ValidMaskSlot>,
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
    /// Tracks whether every store into the current `staged_init` constructor has a
    /// statically non-owning source type, enabling primitive-only materialization.
    staged_init_all_primitive: bool,
    staged_init_types: Vec<KnownType>,
    dependencies: Dependencies,
    profiling: bool,
    preemption_checks: bool,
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
    /// While emitting a peeled `for`-loop condition, records the canonical
    /// aliases of arrays whose `.length` was evaluated so preheader BCE only
    /// guards arrays actually used as the loop bound.
    recording_length_aliases: Option<FxHashSet<u32>>,
    /// True when the entire compiled unit (including all inlined callees) cannot
    /// trigger GC on any non-deopt path, allowing loaded `JsObject`s to skip
    /// `ObjectRoots` borrowing (`owner = 0`) and rooting only at top-level return.
    no_gc: bool,
    caller_has_unrooted_objects: bool,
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
    /// Realm global environment poison flag address (always populated for the
    /// compiling function's realm so non-materializing callees and loops can
    /// deduplicate binding-environment poison checks via `KnownValidMasks`).
    realm_global_poison_addr: usize,
    /// Snapshot of `Realm::clean_env_gen()` when the realm still had zero
    /// poisoned/`with`/resized/deleted environments at compile time.
    realm_clean_env_gen: Option<u64>,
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
    /// Combined bitmask of all `const_global_bits` in `const_global_valid_mask`.
    const_global_all_bits: u64,
    /// Maps `(holder_key, slot_index)` to its single-bit mask in `const_global_valid_mask`.
    const_global_bits: FxHashMap<GlobalValueKey, u64>,
    /// Bitmask of all `const_global_bits` entries whose holder uses `Shape::JIT_SHARED_TAG`.
    const_global_shared_mask: u64,
    /// Bitmask of shared-shape `const_global_bits` entries keyed by `(shape_identity, slot_index)`.
    const_global_shared_by_slot: FxHashMap<(usize, u32), u64>,
    /// Bitmask of `const_global_bits` entries keyed by `(holder_object_addr, slot_index)`.
    const_global_by_object_slot: FxHashMap<(usize, u32), u64>,
    /// Bitmask of `const_global_bits` entries keyed by property name.
    const_global_by_name: FxHashMap<JsString, u64>,
    /// Single 64-bit SSA bitmask tracking verified inherited prototype slots
    /// (chain + holder shape + slot value match), invalidated on clobber/writes.
    inherited_valid_mask: Option<Variable>,
    /// Combined bitmask of all `inherited_values` in `inherited_valid_mask`.
    inherited_all_bits: u64,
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
    /// Cached validity mask bit indicating `Array.prototype` and `Object.prototype` have valid
    /// prototype chains and empty indexed properties for `(chain_valid_ptr, array_proto_ptr, object_proto_ptr)`.
    array_proto_clean: Option<((usize, usize, usize), Variable, u64)>,
    /// Cached SSA 64-bit validity mask for `InstanceOf` RHS constructor shape,
    /// layout version, and `prototype` slot verification.
    instanceof_valid_mask: Option<Variable>,
    /// Combined bitmask of all `instanceof` bits in `instanceof_valid_mask`.
    instanceof_all_bits: u64,
    /// Next bit index in `instanceof_valid_mask`.
    next_instanceof_bit: u8,
    /// Exclusive upper bit index in `instanceof_valid_mask`.
    instanceof_bit_limit: u8,
    /// Shared `InstanceOfCache` pointers and `instanceof_valid_mask` bits keyed by compile-time
    /// constant RHS constructor `JsValue` bits.
    const_instanceof_caches: FxHashMap<u64, ConstInstanceOfCacheEntry>,
    /// Single 64-bit SSA bitmask tracking verified `VirtualConstructGuard` checks
    /// (constructor prototype, `initialize` target, `Function.prototype.apply`, and chains).
    vconstruct_valid_mask: Option<Variable>,
    /// Combined bitmask of all `vconstruct_guards` in `vconstruct_valid_mask`.
    vconstruct_all_bits: u64,
    /// Maps each unique `VConstructGuardKey` to its single-bit mask in `vconstruct_valid_mask`.
    vconstruct_guards: FxHashMap<VConstructGuardKey, u64>,
    /// Bitmask of all `vconstruct_guards` entries that watch at least one shared-shape slot.
    vconstruct_shared_mask: u64,
    /// Bitmask of shared-shape `vconstruct_guards` entries keyed by `(shape_identity, slot_index)`.
    vconstruct_shared_by_slot: FxHashMap<(usize, u32), u64>,
    /// Bitmask of `vconstruct_guards` entries keyed by `(holder_object_addr, slot_index)`.
    vconstruct_by_object_slot: FxHashMap<(usize, u32), u64>,
    /// Bitmask of `vconstruct_guards` entries keyed by watched property name.
    vconstruct_by_name: FxHashMap<JsString, u64>,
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
    /// Pre-declared `(base, len, active)` SSA variables per LIFO scratch-backed
    /// `VirtualArray` lane allowed in a compiled function.
    scratch_array_vars: [(Variable, Variable, Variable); runtime::SCRATCH_ARRAY_LANES],
    /// Number of scratch lanes claimed by frames in this compiled function (`0..=SCRATCH_ARRAY_LANES`).
    scratch_arrays_claimed: u8,
    /// Monotonic canonical alias ID counter shared across inlined frames for `slot_cache`.
    next_alias: u32,
    // Exit capture copies one inlined frame before spilling the next. Its
    // record, inputs and state coexist. Materializing a field can also need
    // scratch space while the inputs and state are under construction.
    saved_frame: ScratchSlot,
    frame_state: ScratchSlot,
    exit_inputs: ScratchSlot,
    exit_fields: ScratchSlot,
    // Outgoing calls and allocation helpers consume their spilled inputs
    // before returning. Every recursive callee owns a separate machine frame.
    call_inputs: ScratchSlot,
    // The inlined caller records must coexist with each other and the
    // outgoing inputs until the callee unwinds or returns.
    active_frames: Vec<operands::ActiveFrameSlots>,
    // Each call reads its return pair into SSA before the next call.
    call_result: ScratchSlot,
    /// Straight-line / single-predecessor property value cache for the current
    /// frame, keyed by `(receiver_alias, property_name)`.
    slot_cache: FxHashMap<(u32, JsString), CachedSlot>,
    /// Straight-line basic-block cache for private field reads/writes:
    /// `(code_ptr, obj_alias, private_name_index) -> (slot_ptr, value)`.
    private_slot_cache: FxHashMap<(usize, u32, usize), (Value, Pair)>,
    /// Intersected `slot_cache` entries (keyed by `(receiver_alias, property_name)`)
    /// observed across all `Step::Return` paths of a single-arm inlined callee.
    return_slot_cache: ReturnMerge<FxHashMap<(u32, JsString), CachedSlot>>,
    /// Requests the next `Emitter::function` invocation to collect `return_slot_cache`.
    collect_next_return_slot_cache: bool,
    /// Exported `return_slot_cache` from the most recent `Emitter::function` call.
    last_return_slot_cache: Option<FxHashMap<(u32, JsString), CachedSlot>>,
    /// Canonical value aliases known (statically or via a guarded I8 flag) to be
    /// unborrowed JS Array objects on the current CFG path.
    known_arrays: FxHashMap<u32, KnownArray>,
    /// Intersected `known_arrays` observed across all `Step::Return` paths of
    /// a single-arm inlined callee.
    return_known_arrays: ReturnMerge<FxHashMap<u32, KnownArray>>,
    /// Exported `return_known_arrays` from the most recent `Emitter::function` call.
    last_return_known_arrays: Option<FxHashMap<u32, KnownArray>>,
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
    /// Flow-sensitive pure SSA value knowledge (`int32` unboxings and pure
    /// constant-i32 equality results) on the current CFG path.
    value_knowledge: ValueKnowledge,
    /// Intersected `value_knowledge` observed across all `Step::Return` paths of
    /// a single-arm inlined callee.
    return_value_knowledge: ReturnMerge<ValueKnowledge>,
    /// Exported `return_value_knowledge` from the most recent `Emitter::function` call.
    last_return_value_knowledge: Option<ValueKnowledge>,
    /// Monotonic counter incremented whenever emitted code can append to
    /// `ObjectRoots`.
    object_roots_emitted: u32,
    /// Monotonic counter incremented whenever emitted code can append to
    /// `Activation::roots` (`RootSlots`).
    owned_roots_emitted: u32,
    /// Active virtual-closure / lazy-vm-env enclosing frame stack (outermost first).
    vclosure_frames: Vec<ActiveVClosureFrame>,
    /// State for every elided virtual closure definition (`vc_id -> VClosureDefState`).
    vclosure_defs: FxHashMap<u32, VClosureDefState>,
    /// Tail-jump targets for active virtual closures with `has_tail_calls == true`.
    vclosure_targets: FxHashMap<u32, VClosureTailTarget>,
    /// Active deferred object literal state (1..=8 fields), materialized on cold caller exits.
    deferred_literal_exit: Option<DeferredLiteralExit>,
    /// `SharedShape` addresses (`to_addr_usize()`) whose `SlotRep` or `SlotShape`
    /// may be relied upon by this artifact, pre-scanned before emission.
    potential_field_rep_shapes: Vec<usize>,
    /// Whether this artifact may rely on any `SharedShape` stability assumption
    /// (invalidated only by `FieldRepDirty::Any`, never by `FieldRepDirty::Shapes`).
    has_stability_deps: bool,
    /// Whether this artifact may call any `ShapeTarget` directly via its lean entry.
    has_lean_callees: bool,
    /// Whether any reachable direct lean callee needs `FIELD_REP_GEN` verification.
    has_lean_field_rep_callees: bool,
    /// Tracks whether the current op executed a JS-reentrant or shape-widening
    /// operation so the enclosing op emits a `FIELD_REP_GEN` check before
    /// continuing to `op.next`.
    field_rep_dirty: FieldRepDirty,
    /// True if any compile-time constant guard was promoted to epoch-verified `ConstDeps`.
    has_potential_const_deps: bool,
    /// True if the current operation may have bumped `Tier::const_gen`.
    const_deps_dirty: bool,
    /// Deduplication keys for entries recorded in `dependencies.const_deps`.
    const_dep_keys: FxHashSet<ConstDepKey>,
    /// Epoch-verified constant-global `(holder_key, slot_index)` keys.
    const_global_epoch_keys: FxHashSet<GlobalValueKey>,
    /// Epoch-verified inherited prototype `(holder_key, slot_index, expected_bits)` keys.
    inherited_epoch_keys: FxHashSet<InheritedValueKey>,
    /// Epoch-verified virtual-constructor guard keys.
    vconstruct_epoch_keys: FxHashSet<VConstructGuardKey>,
    /// Epoch-verified clean `Array.prototype` / `Object.prototype` metadata.
    array_proto_epoch: Option<ArrayProtoEpoch>,
    /// Epoch-verified constant `instanceof` RHS `JsValue` bits.
    instanceof_epoch_bits: FxHashSet<u64>,
}

#[derive(Clone, Default)]
pub(super) enum FieldRepDirty {
    #[default]
    None,
    Shapes(Vec<SharedShape>),
    Any,
}

impl FieldRepDirty {
    pub(super) fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    pub(super) fn merge(&mut self, other: Self) {
        match (&mut *self, other) {
            (Self::Any, _) | (_, Self::None) => {}
            (_, Self::Any) => *self = Self::Any,
            (Self::None, other) => *self = other,
            (Self::Shapes(dst), Self::Shapes(src)) => {
                for shape in src {
                    if !dst
                        .iter()
                        .any(|existing| existing.to_addr_usize() == shape.to_addr_usize())
                    {
                        dst.push(shape);
                    }
                }
            }
        }
    }
}

impl Emitter<'_, '_> {
    pub(super) fn record_field_rep(
        &mut self,
        shape: &SharedShape,
        index: u32,
        rep: crate::object::shape::shared_shape::SlotRep,
    ) {
        record_field_rep_dep(&mut self.dependencies.field_reps.deps, shape, index, rep);
    }

    pub(super) fn record_shape_stability(&mut self, shape: &SharedShape) {
        self.has_stability_deps = true;
        record_shape_stability_dep(&mut self.dependencies.field_reps.deps, shape);
    }

    pub(super) fn record_lean_callee(&mut self, st: &Rc<ShapeTarget>, lean: LeanContract) {
        if lean.needs_const_deps_check
            && !self
                .dependencies
                .const_deps
                .lean_callees
                .iter()
                .any(|existing| Rc::ptr_eq(existing, st))
        {
            self.dependencies
                .const_deps
                .lean_callees
                .push(Rc::clone(st));
        }
        if lean.needs_field_rep_check
            && !self
                .dependencies
                .field_reps
                .lean_callees
                .iter()
                .any(|existing| Rc::ptr_eq(existing, st))
        {
            self.dependencies
                .field_reps
                .lean_callees
                .push(Rc::clone(st));
        }
    }

    pub(super) fn mark_field_rep_dirty_any(&mut self) {
        self.field_rep_dirty = FieldRepDirty::Any;
    }

    pub(super) fn mark_field_rep_dirty_shape_if_widening(
        &mut self,
        shape: Option<SharedShape>,
        field_types: &[KnownType],
    ) {
        let Some(shape) = shape else {
            return;
        };
        if Self::shape_may_widen_from_types(&shape, field_types) {
            self.mark_field_rep_dirty_shape(Some(shape));
        }
    }

    pub(super) fn shape_may_widen_from_types(
        shape: &SharedShape,
        field_types: &[KnownType],
    ) -> bool {
        use crate::object::shape::shared_shape::SlotRep;
        let observed = shape.owning_slots() | shape.non_object_slots();
        for (i, &ty) in field_types.iter().take(64).enumerate() {
            if (observed & (1u64 << i)) == 0 {
                return true;
            }
            let rep = shape.slot_rep(i as u32);
            let ok = match rep {
                SlotRep::Any => true,
                SlotRep::Int32 => ty.is_int32(),
                SlotRep::Number => ty.is_number(),
                SlotRep::Bool => ty.is_bool(),
                SlotRep::NonOwning => ty.is_non_owning(),
                SlotRep::Object => {
                    ty.is_object()
                        && match shape.raw_slot_shape(i as u32) {
                            usize::MAX => true,
                            0 => false,
                            raw => ty.as_object_shape().is_some_and(|t| {
                                t == raw
                                    || ((raw & Shape::JIT_INLINE_STORAGE_BIT) == 0
                                        && (t & !Shape::JIT_INLINE_STORAGE_BIT) == raw)
                            }),
                        }
                }
                SlotRep::ObjectOrNull => {
                    ty.is_object_or_null()
                        && (ty.is_null_const()
                            || match shape.raw_slot_shape(i as u32) {
                                usize::MAX => true,
                                0 => false,
                                raw => ty.as_object_shape_or_null().is_some_and(|t| {
                                    t == raw
                                        || ((raw & Shape::JIT_INLINE_STORAGE_BIT) == 0
                                            && (t & !Shape::JIT_INLINE_STORAGE_BIT) == raw)
                                }),
                            })
                }
            };
            if !ok {
                return true;
            }
        }
        false
    }

    pub(super) fn mark_field_rep_dirty_shape(&mut self, shape: Option<SharedShape>) {
        let Some(shape) = shape else {
            return;
        };
        match &mut self.field_rep_dirty {
            FieldRepDirty::Any => {}
            FieldRepDirty::None => self.field_rep_dirty = FieldRepDirty::Shapes(vec![shape]),
            FieldRepDirty::Shapes(shapes) => {
                let addr = shape.to_addr_usize();
                if !shapes.iter().any(|s| s.to_addr_usize() == addr) {
                    shapes.push(shape);
                }
            }
        }
    }

    pub(super) fn flush_field_rep_dirty(&mut self, miss: Block) {
        let dirty = std::mem::take(&mut self.field_rep_dirty);
        if !dirty.is_none() {
            self.emit_field_rep_check_point(miss, &dirty);
        }
    }

    pub(super) fn emit_field_rep_check_point(&mut self, miss: Block, dirty: &FieldRepDirty) {
        if !self.allow_speculate_ic || dirty.is_none() {
            return;
        }
        match dirty {
            FieldRepDirty::None => return,
            FieldRepDirty::Any => {
                if self.potential_field_rep_shapes.is_empty() && !self.has_stability_deps {
                    return;
                }
            }
            FieldRepDirty::Shapes(shapes) => {
                if self.potential_field_rep_shapes.is_empty()
                    || !shapes
                        .iter()
                        .any(|s| s.reaches_any_shape(&self.potential_field_rep_shapes))
                {
                    return;
                }
            }
        }
        self.emit_field_rep_check_raw(miss);
    }

    /// Unconditionally emits a `FIELD_REP_GEN` verification check point (used on
    /// entry and before direct lean calls whose callee requires field-rep verification).
    pub(super) fn emit_field_rep_check_raw(&mut self, miss: Block) {
        let gen_ptr =
            std::ptr::from_ref(&crate::object::shape::shared_shape::FIELD_REP_GEN) as usize;
        let deps_ptr = std::ptr::from_ref(&*self.dependencies.field_reps) as usize;
        let gen_addr = self.word(gen_ptr);
        let cur_gen = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), gen_addr, 0);
        let deps_addr = self.word(deps_ptr);
        let verified_gen = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            deps_addr,
            offset_of!(FieldRepDeps, verified_gen) as i32,
        );
        let changed = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, cur_gen, verified_gen);
        let verify_blk = self.builder.create_block();
        self.builder.set_cold_block(verify_blk);
        let cont_blk = self.create_block();
        self.builder
            .ins()
            .brif(changed, verify_blk, &[], cont_blk, &[]);
        self.builder.switch_to_block(verify_blk);
        let ok = self.helper(
            self.signatures.verify_field_reps,
            verify_field_reps as *const () as usize,
            &[deps_addr],
        );
        self.builder.ins().brif(ok, cont_blk, &[], miss, &[]);
        self.builder.switch_to_block(cont_blk);
    }

    pub(super) fn mark_const_deps_dirty(&mut self) {
        if self.has_potential_const_deps {
            self.const_deps_dirty = true;
        }
    }

    pub(super) fn flush_const_deps_dirty(&mut self, miss: Block) {
        if self.const_deps_dirty {
            self.const_deps_dirty = false;
            self.emit_const_deps_check_point(miss);
        }
    }

    pub(super) fn emit_const_deps_check_point(&mut self, miss: Block) {
        if !self.has_potential_const_deps {
            return;
        }
        let gen_addr = self.word(self.const_gen_addr);
        let cur_gen = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), gen_addr, 0);
        let deps_ptr = std::ptr::from_ref(&*self.dependencies.const_deps) as usize;
        let deps_addr = self.word(deps_ptr);
        let verified_gen = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            deps_addr,
            offset_of!(ConstDeps, verified_gen) as i32,
        );
        let changed = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, cur_gen, verified_gen);
        let verify_blk = self.builder.create_block();
        self.builder.set_cold_block(verify_blk);
        let cont_blk = self.create_block();
        self.builder
            .ins()
            .brif(changed, verify_blk, &[], cont_blk, &[]);
        self.builder.switch_to_block(verify_blk);
        let ok = self.helper(
            self.signatures.verify_const_deps,
            verify_const_deps as *const () as usize,
            &[self.activation, deps_addr, gen_addr],
        );
        self.builder.ins().brif(ok, cont_blk, &[], miss, &[]);
        self.builder.switch_to_block(cont_blk);
    }

    pub(super) fn try_epoch_const_global(
        &mut self,
        hkey: HolderKey,
        object_ptr: usize,
        field: &NativeNamedSlot,
        expected_bits: u64,
    ) -> bool {
        if !self.const_global_epoch_keys.contains(&(hkey, field.index)) {
            return false;
        }
        if !slot_dep_is_valid(object_ptr, field, expected_bits, None) {
            return false;
        }
        let key = ConstDepKey::ConstGlobal(object_ptr, field.index, expected_bits);
        if self.const_dep_keys.insert(key) {
            self.dependencies
                .const_deps
                .deps
                .push(ConstDep::ConstGlobal {
                    object_ptr,
                    field: field.clone(),
                    expected_bits,
                });
        }
        self.dependencies
            .const_globals
            .push((object_ptr, field.index));
        true
    }

    pub(super) fn try_epoch_inherited(&mut self, entry: &NativeInheritedSlot) -> bool {
        let key_val = inherited_value_key(entry);
        if !self.inherited_epoch_keys.contains(&key_val) {
            return false;
        }
        let expected_bits = entry.value_bits();
        if !slot_dep_is_valid(
            entry.prototype,
            &entry.field,
            expected_bits,
            entry.chain_cell.as_ref(),
        ) {
            return false;
        }
        let chain_ptr = entry
            .chain_cell
            .as_ref()
            .map_or(0, |c| c.valid_ptr() as usize);
        let dep_key =
            ConstDepKey::Inherited(entry.prototype, entry.field.index, expected_bits, chain_ptr);
        if self.const_dep_keys.insert(dep_key) {
            self.dependencies.const_deps.deps.push(ConstDep::Inherited {
                prototype_ptr: entry.prototype,
                field: entry.field.clone(),
                expected_bits,
                chain_cell: entry.chain_cell.clone(),
                _receiver: entry.receiver_shared_shape().clone(),
                _value: Box::new((*entry.value).clone()),
            });
        }
        true
    }

    pub(super) fn try_epoch_vconstruct(&mut self, meta_idx: usize) -> bool {
        let guard = &self.dependencies.virtual_construct_metas[meta_idx].guard;
        let guard_key = vconstruct_guard_key(guard);
        if !self.vconstruct_epoch_keys.contains(&guard_key) {
            return false;
        }
        if !vconstruct_guard_is_valid(guard) {
            return false;
        }
        let dep_key = ConstDepKey::VConstruct(guard_key);
        if self.const_dep_keys.insert(dep_key) {
            let cloned = guard.clone();
            self.dependencies
                .const_deps
                .deps
                .push(ConstDep::VConstruct(Box::new(cloned)));
        }
        true
    }

    pub(super) fn try_epoch_array_proto_clean(&mut self, key: (usize, usize, usize)) -> bool {
        let Some(ref epoch) = self.array_proto_epoch else {
            return false;
        };
        if epoch.key != key
            || !array_proto_clean_is_valid(
                &epoch.chain_cell,
                &epoch.array_proto,
                &epoch.object_proto,
            )
        {
            return false;
        }
        let dep_key = ConstDepKey::ArrayProtoClean(key.0, key.1, key.2);
        if self.const_dep_keys.insert(dep_key) {
            let chain_cell = Rc::clone(&epoch.chain_cell);
            let array_proto = epoch.array_proto.clone();
            let object_proto = epoch.object_proto.clone();
            self.dependencies
                .const_deps
                .deps
                .push(ConstDep::ArrayProtoClean {
                    chain_cell,
                    array_proto,
                    object_proto,
                });
        }
        true
    }

    pub(super) fn register_epoch_instanceof(
        &mut self,
        info: &ConstInstanceOfInfo,
        cache_ptr: usize,
    ) {
        let dep_key = ConstDepKey::InstanceOf(cache_ptr);
        if self.const_dep_keys.insert(dep_key) {
            self.dependencies
                .const_deps
                .deps
                .push(ConstDep::InstanceOf {
                    rhs_obj_ptr: info.rhs_obj_ptr,
                    rhs_shape: info.rhs_shape,
                    rhs_version_ptr: info.rhs_version_ptr,
                    rhs_version: info.rhs_version,
                    proto_index: info.proto_index,
                    expected_proto_bits: info.expected_proto_bits,
                    cache_ptr,
                });
        }
    }
}
