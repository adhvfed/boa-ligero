//! Descriptions of objects that are not allocated yet.

use super::*;

#[cfg(not(feature = "trace"))]
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct VConstructApplyForwardKey {
    pub(super) wrapper_holder: HolderKey,
    pub(super) wrapper_slot: u32,
    pub(super) expected_proto_bits: u64,
    pub(super) proto_holder: HolderKey,
    pub(super) proto_slot: u32,
    pub(super) expected_target_bits: u64,
    pub(super) target_obj_ptr: usize,
    pub(super) target_shape_addr: usize,
    pub(super) fn_proto_holder: HolderKey,
    pub(super) fn_proto_slot: u32,
    pub(super) expected_apply_bits: u64,
}

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct VConstructDirectKey {
    pub(super) ctor_holder: HolderKey,
    pub(super) ctor_slot: u32,
    pub(super) expected_proto_bits: u64,
}

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum VConstructGuardKey {
    Direct(Box<VConstructDirectKey>),
    #[cfg(not(feature = "trace"))]
    ApplyForward(Box<VConstructApplyForwardKey>),
}

pub(super) fn vconstruct_guard_key(guard: &VirtualConstructGuard) -> VConstructGuardKey {
    match guard {
        VirtualConstructGuard::Direct {
            ctor_obj_ptr,
            ctor_proto_field,
            expected_proto_bits,
            ..
        } => VConstructGuardKey::Direct(Box::new(VConstructDirectKey {
            ctor_holder: holder_key(*ctor_obj_ptr, ctor_proto_field, 0),
            ctor_slot: ctor_proto_field.index,
            expected_proto_bits: *expected_proto_bits,
        })),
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
            ..
        } => VConstructGuardKey::ApplyForward(Box::new(VConstructApplyForwardKey {
            wrapper_holder: holder_key(*wrapper_obj_ptr, wrapper_proto_field, 0),
            wrapper_slot: wrapper_proto_field.index,
            expected_proto_bits: *expected_proto_bits,
            proto_holder: holder_key(*proto_obj_ptr, proto_target_field, 0),
            proto_slot: proto_target_field.index,
            expected_target_bits: *expected_target_bits,
            target_obj_ptr: *target_obj_ptr,
            target_shape_addr: *target_shape_addr,
            fn_proto_holder: holder_key(*fn_proto_obj_ptr, fn_proto_apply_field, 0),
            fn_proto_slot: fn_proto_apply_field.index,
            expected_apply_bits: *expected_apply_bits,
        })),
    }
}

pub(super) fn vconstruct_guard_watches(
    guard: &VirtualConstructGuard,
) -> Vec<(HolderKey, u32, JsString)> {
    match guard {
        VirtualConstructGuard::Direct {
            ctor_obj_ptr,
            ctor_proto_field,
            ..
        } => vec![(
            holder_key(*ctor_obj_ptr, ctor_proto_field, 0),
            ctor_proto_field.index,
            PROTOTYPE,
        )],
        #[cfg(not(feature = "trace"))]
        VirtualConstructGuard::ApplyForward {
            wrapper_obj_ptr,
            wrapper_proto_field,
            proto_obj_ptr,
            proto_target_field,
            fn_proto_obj_ptr,
            fn_proto_apply_field,
            proto_target_name,
            fn_proto_apply_name,
            ..
        } => vec![
            (
                holder_key(*wrapper_obj_ptr, wrapper_proto_field, 0),
                wrapper_proto_field.index,
                PROTOTYPE,
            ),
            (
                holder_key(*proto_obj_ptr, proto_target_field, 0),
                proto_target_field.index,
                proto_target_name.clone(),
            ),
            (
                holder_key(*fn_proto_obj_ptr, fn_proto_apply_field, 0),
                fn_proto_apply_field.index,
                fn_proto_apply_name.clone(),
            ),
        ],
    }
}

pub(super) const MAX_VIRTUAL_STATES: usize = 24;
pub(super) const MAX_VIRTUAL_FIELDS: usize = 10;

/// Static description of a deferred nested `FinalShapeInit` child constructed
/// inside a pure constructor (e.g. `this.color = new Color(0, 0, 0)`).
pub(super) struct DeferredChildSpec {
    pub(super) key: PropertyKey,
    pub(super) ctor_field_idx: usize,
    pub(super) child_pc: u32,
    pub(super) child_meta: VirtualConstructMeta,
}

/// Live deferred nested virtual child stored inside a parent `VirtualObject`.
#[derive(Clone)]
pub(super) struct DeferredField {
    pub(super) key: PropertyKey,
    pub(super) field_idx: usize,
    /// `I8` SSA variable: `1` while the field holds the unmaterialized child,
    /// `0` once overwritten or materialized into `parent.fields[field_idx]`.
    pub(super) active: Variable,
    pub(super) template_ptr: usize,
    pub(super) child_shape_addr: usize,
    pub(super) fields: Rc<[Slot]>,
}

/// Static description of a deferred nested empty `Array` constructed inside
/// a pure constructor (e.g. `this.elms = new Array()` inside `OrderedCollection`).
#[derive(Clone)]
pub(super) struct DeferredArraySpec {
    pub(super) key: PropertyKey,
    pub(super) ctor_field_idx: usize,
    pub(super) array_pc: u32,
    /// `Some(callee_bits)` for `ConstructSite::Array { callee_bits }` (`argc == 0`),
    /// `None` for `Step::NewArray(_)`.
    pub(super) array_callee_bits: Option<u64>,
}

/// Live LIFO scratch-backed non-escaping array tracked during Cranelift lowering.
#[derive(Clone, Copy)]
pub(super) struct VirtualArray {
    pub(super) id: u32,
    /// Scratch lane index (`0..SCRATCH_ARRAY_LANES`) in `ObjectRoots`.
    pub(super) lane: u8,
    /// Saved `ObjectRoots::scratch_len[lane]` when this virtual array was initialized (`WORD`).
    pub(super) base: Variable,
    /// Current length of this virtual array (`WORD`). While `active == 1`,
    /// `ObjectRoots::scratch_len[lane] == base + len`.
    pub(super) len: Variable,
    /// `I8` flag: `1` while this scratch slice is active, `0` before creation or after cleanup.
    pub(super) active: Variable,
    /// Pointer to the owning `Function` for cold deopt materialization (`realm` array template).
    pub(super) function_ptr: usize,
}

/// Live deferred nested `VirtualArray` stored inside a parent `VirtualObject`.
#[derive(Clone)]
pub(super) struct DeferredArray {
    pub(super) key: PropertyKey,
    pub(super) field_idx: usize,
    pub(super) array: VirtualArray,
}

/// Multi-state layout for a growing virtual object that accepts post-construction
/// own-property additions with exact per-path shapes and insertion orders.
#[derive(Clone)]
pub(super) struct VirtualStateLayout {
    pub(super) state_var: Variable,
    pub(super) table_ptr: usize,
    pub(super) state_keys: Rc<[Rc<[PropertyKey]>]>,
    pub(super) state_shape_addrs: Rc<[usize]>,
}

pub(super) type DeferredKey = Option<(PropertyKey, usize)>;

pub(super) struct AllocVirtualSpec {
    pub(super) class: u32,
    pub(super) template_ptr: usize,
    pub(super) base_shape_addr: usize,
    pub(super) final_shape_addr: usize,
    pub(super) keys: Rc<[PropertyKey]>,
    pub(super) deferred_key: DeferredKey,
    pub(super) growing_table_ptr: Option<usize>,
    pub(super) group_key: (usize, DeferredKey),
}

impl AllocVirtualSpec {
    pub(super) fn coalescable_with(&self, other: &Self) -> bool {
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
pub(super) struct VirtualSpec {
    pub(super) base_shape_addr: usize,
    pub(super) final_shape_addr: usize,
    pub(super) keys: Rc<[PropertyKey]>,
    /// Optional `(property_key, child_final_shape_addr)` so merges only combine compatible deferreds.
    pub(super) deferred_key: DeferredKey,
    /// Number of extra GC root slots needed for a deferred child during loop compaction.
    pub(super) deferred_field_count: usize,
    /// Whether this virtual participates in multi-state growing shape tracking.
    pub(super) growing: bool,
}

impl VirtualSpec {
    pub(super) fn group_key(&self) -> (usize, DeferredKey) {
        (self.base_shape_addr, self.deferred_key.clone())
    }

    pub(super) fn compatible_with(&self, other: &Self) -> bool {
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
pub(super) struct VirtualObject {
    pub(super) id: u32,
    pub(super) template_ptr: usize,
    pub(super) base_shape_addr: usize,
    pub(super) final_shape_addr: usize,
    pub(super) keys: Rc<[PropertyKey]>,
    pub(super) fields: Rc<std::cell::RefCell<Box<[FieldSlot]>>>,
    pub(super) field_types: Rc<std::cell::RefCell<Box<[KnownType]>>>,
    pub(super) deferred: Option<DeferredField>,
    pub(super) deferred_array: Option<DeferredArray>,
    pub(super) states: Option<VirtualStateLayout>,
}

impl VirtualObject {
    pub(super) fn spec(&self) -> VirtualSpec {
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

    pub(super) fn slot_of(&self, name: &PropertyKey) -> Option<usize> {
        self.keys.iter().position(|key| key == name)
    }

    pub(super) fn to_snapshot_value(&self) -> SnapshotValue {
        SnapshotValue::Virtual(Box::new(SnapshotVirtual {
            id: self.id,
            template_ptr: self.template_ptr,
            fields: Rc::from(self.fields.borrow().as_ref()),
            deferred: self.deferred.clone(),
            deferred_array: self.deferred_array.clone(),
            states: self
                .states
                .as_ref()
                .map(|layout| (layout.state_var, layout.table_ptr)),
        }))
    }
}

#[derive(Clone, Copy)]
pub(super) enum VirtualEdgeAction {
    /// Copy all scalar-replaced field slots from virtual class `src` to `dst`.
    Copy { src: u32, dst: u32 },
    /// Lazily materialize virtual class `src` on a cold merge-loss edge and
    /// store the boxed `Pair` into frame location `loc`.
    Materialize { src: u32, loc: usize },
}

#[derive(Default)]
pub(super) struct FrameVirtualPlan {
    pub(super) virtuals: FxHashMap<u32, VirtualObject>,
    pub(super) virtual_constructs: FxHashMap<u32, usize>,
    pub(super) virtual_deferred_constructs: FxHashMap<u32, (u32, usize, usize)>,
    pub(super) virtual_deferred_arrays: FxHashMap<u32, (u32, usize, Option<u64>, VirtualArray)>,
    pub(super) virtual_arrays: FxHashMap<u32, VirtualArray>,
    pub(super) virtual_array_creations: FxHashMap<u32, (VirtualArray, Option<u64>)>,
    pub(super) owned_virtual_arrays: Vec<VirtualArray>,
    pub(super) virtual_op_states: FxHashMap<(usize, u32), u32>,
    pub(super) virtual_edges: FxHashMap<(usize, u32), Vec<VirtualEdgeAction>>,
}

#[derive(Clone, Copy)]
pub(super) struct VirtualArguments {
    pub(super) id: u32,
    pub(super) mapped: bool,
}

/// Virtual array iterator registers for one active `for..of` loop nesting level.
#[derive(Clone, Copy)]
pub(super) struct ForOfSlot {
    pub(super) arr: Slot,
    pub(super) idx: Variable,
    pub(super) val: Slot,
    pub(super) done: Variable,
}

pub(super) struct Frame<'a> {
    pub(super) typed_read: Cell<Option<arrays::TypedRead>>,
    pub(super) function: &'a Gc<Function>,
    pub(super) selected: &'a Selected,
    pub(super) inputs: &'a [Pair],
    pub(super) input_ptr: Option<Value>,
    pub(super) registers: Vec<RegSlot>,
    pub(super) operands: Vec<Slot>,
    pub(super) accumulator: Slot,
    pub(super) loop_iterations: Option<Variable>,
    pub(super) root_bases: Option<RootBases>,
    /// Private, rooted instances that may be refilled on the next loop trip.
    pub(super) reusable_literals: FxHashMap<u32, Slot>,
    pub(super) loop_max_pc: FxHashMap<u32, u32>,
    pub(super) no_overflow_updates: FxHashSet<u32>,
    pub(super) header_roots_emitted: std::cell::RefCell<FxHashMap<u32, (u32, u32)>>,
    pub(super) poison_flag: Option<BindingEnvGuard>,
    pub(super) depth: Value,
    pub(super) returns: Block,
    pub(super) construct_miss: Option<Block>,
    pub(super) staged_init: Option<(&'a FxHashMap<u32, usize>, &'a [FieldSlot])>,
    /// Deferred child staged inside a pure `FinalShapeInit` constructor:
    /// `(child_construct_pc, child_meta_idx, ctor_field_idx, deferred_field)`.
    pub(super) staged_deferred: Option<(u32, usize, usize, &'a DeferredField)>,
    /// Deferred empty `Array` staged inside a pure `FinalShapeInit` constructor:
    /// `(array_pc, ctor_field_idx, array_callee_bits, virtual_array)`.
    pub(super) staged_deferred_array: Option<(u32, usize, Option<u64>, VirtualArray)>,
    pub(super) blocks: FxHashMap<u32, Block>,
    pub(super) misses: FxHashMap<u32, Block>,
    pub(super) methods: FxHashMap<u32, MethodDispatch<'a>>,
    pub(super) loop_regs: Option<StackSlot>,
    pub(super) loop_iters_slot: Option<StackSlot>,
    pub(super) classes: ValueClasses,
    pub(super) types: ValueTypes,
    pub(super) input_types: &'a [KnownType],
    /// Scalar-replaced virtual objects mapped by `ValueClasses` id.
    pub(super) virtuals: FxHashMap<u32, VirtualObject>,
    /// Non-escaping LIFO scratch-backed virtual arrays mapped by `ValueClasses` id.
    pub(super) virtual_arrays: FxHashMap<u32, VirtualArray>,
    /// Standalone virtual array creation PCs mapped to `(va, array_callee_bits)`.
    pub(super) virtual_array_creations: FxHashMap<u32, (VirtualArray, Option<u64>)>,
    /// Deferred nested empty `Array` metadata for a virtualized `Step::Construct` PC.
    pub(super) virtual_deferred_arrays: FxHashMap<u32, (u32, usize, Option<u64>, VirtualArray)>,
    /// The `VirtualArray` owned by this frame (whose scratch slice must be cleaned up on return).
    pub(super) owned_virtual_arrays: Vec<VirtualArray>,
    /// Non-escaping virtual `arguments` objects mapped by `ValueClasses` id.
    pub(super) virtual_args: FxHashMap<u32, VirtualArguments>,
    /// Index into `Dependencies::virtual_construct_metas` for each virtualized
    /// `Step::Construct` PC in this frame.
    pub(super) virtual_constructs: FxHashMap<u32, usize>,
    /// Deferred nested child construct metadata for a virtualized `Step::Construct` PC:
    /// `(child_construct_pc, child_meta_idx, ctor_field_idx)`.
    pub(super) virtual_deferred_constructs: FxHashMap<u32, (u32, usize, usize)>,
    /// Reachable state bitmask before `(op_index, class)` for growing virtuals.
    pub(super) virtual_op_states: FxHashMap<(usize, u32), u32>,
    /// Virtual-object CFG edge transitions indexed by `(pred_op_index, succ_pc)`.
    pub(super) virtual_edges: FxHashMap<(usize, u32), Vec<VirtualEdgeAction>>,
    /// Virtual inputs passed to this inlined frame (aligned with `inputs`).
    pub(super) input_virtuals: &'a [Option<VirtualObject>],
    /// Caller-provided virtual object to populate for `Step::Return`, if any.
    pub(super) return_virtual: Option<&'a VirtualObject>,
    /// Whether each operation index can reach a `Step::Return`.
    pub(super) can_return: &'a [bool],
    /// Facts for each value class that is a receiver often enough.
    pub(super) class_facts: FxHashMap<u32, ReceiverFacts>,
    /// The receiver facts of each named load or store, by PC.
    pub(super) receivers: FxHashMap<u32, ReceiverFacts>,
    /// Facts to forget when control enters the operation at a PC.
    pub(super) merge_resets: FxHashMap<u32, Vec<ReceiverFacts>>,
    /// Facts to forget when the operation at a PC produces new results.
    pub(super) result_resets: FxHashMap<u32, Vec<ReceiverFacts>>,
    /// Whether this frame was entered as a `[[Construct]]` call.
    pub(super) is_construct: bool,
    /// Shared cold block that captures the enclosing caller chain on deopt.
    pub(super) caller_exit: Option<&'a CallerExit>,
    /// Tracks whether sloppy-mode `this` has already been verified as an object.
    pub(super) this_checked: Option<Variable>,
    /// The last closure verified at a monomorphic call in a non-allocating loop.
    pub(super) loop_callees: FxHashMap<u32, LoopCallee>,
    /// Global lexical slots resolved once on entry to a stable loop frame.
    pub(super) global_lexical_slots: FxHashMap<u32, Value>,
    /// Cached declarative environment slot pointers by binding index, cleared on clobber.
    pub(super) captured_slots: FxHashMap<usize, Variable>,
    /// Lazy single-pointer batch cache for outer captured declarative bindings.
    pub(super) captured_batch: Option<CapturedBatch>,
    /// `Step::Load` / `Step::LoadIndexed` / `Step::Captured` PCs whose slot pointer
    /// stays valid across shape-preserving calls and pure constructs until its last use.
    pub(super) transient_shared_loads: FxHashSet<u32>,
    /// `Step::Load` / `Step::LoadIndexed` / `Step::Global` / `Step::Captured` PCs
    /// whose loaded value never reaches a GC allocation, return, or virtual-object
    /// materialization, allowing `JsObject` values to skip `borrow_object` rooting.
    pub(super) no_gc_object_loads: FxHashSet<u32>,
    /// Whether this frame or an enclosing caller may hold unrooted `JsObject`s
    /// from `no_gc_object_loads` (prevents `S::Store` from forwarding as `Rooted`).
    pub(super) may_hold_unrooted_objects: bool,
    /// Inlined `Step::Call` PCs whose return value dies without GC allocations or
    /// backedges, mapped to the set of properties mutated while the return value is live.
    pub(super) return_transient_calls: FxHashMap<u32, WrittenProperties>,
    /// Inlined `Step::Call` PCs targeting GC-free callees whose return value never
    /// crosses a GC allocation, virtual store, or disallowed return, allowing the
    /// callee to return unrooted `JsObject`s (`no_gc_object`).
    pub(super) return_no_gc_object_calls: FxHashSet<u32>,
    /// Value classes known to hold a constant object (from speculative global or
    /// constant-receiver own-property snapshots), used to specialize chained loads.
    pub(super) const_objects: std::cell::RefCell<FxHashMap<u32, JsObject>>,
    /// Value classes whose emit-time constant-folded value has a refined static
    /// [`KnownType`] (e.g. a primitive constant loaded from a constant global object
    /// like `Direction.FORWARD`), used when `frame.types` only sees `Any`.
    pub(super) const_types: std::cell::RefCell<FxHashMap<u32, KnownType>>,
    /// Canonical cross-frame alias IDs keyed by local `ValueClasses` ID.
    pub(super) class_aliases: std::cell::RefCell<FxHashMap<u32, u32>>,
    /// Lazy `FunctionEnvironment` state for `has_function_scope()` functions
    /// whose own bindings stay in SSA registers until materialization is needed.
    pub(super) lazy_vm_env: Option<LazyVmEnvState>,
    /// Root-frame self-tail-call optimization state (mutable inputs/depth/compaction).
    pub(super) self_tail_call: Option<SelfTailCallState>,
    /// Callee object used for outer captured-binding / global lookups (for virtual
    /// closure frames, this is the root function's callee).
    pub(super) captured_callee: Pair,
    /// Virtual closure ID when emitting an inline virtual closure frame.
    pub(super) vclosure_id: Option<u32>,
    /// True if this frame pushed an entry onto `Emitter::vclosure_frames`.
    pub(super) vclosure_frame_pushed: bool,
    /// Mutable input slots when this virtual closure frame has tail-call back-edges.
    pub(super) vclosure_tail_input_slots: Option<Vec<Slot>>,
    /// Dynamic call depth when this virtual closure frame has tail-call back-edges.
    pub(super) vclosure_tail_depth_var: Option<Variable>,
    /// Active virtual array iterator slots for `for..of` loops in this frame.
    pub(super) for_of_slots: Vec<ForOfSlot>,
}
