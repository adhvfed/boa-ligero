//! Whole-function entry and interpreter reconstruction for the optimizing tier.

use std::{
    cell::{Cell, UnsafeCell},
    collections::hash_map::Entry as HashEntry,
    mem::{ManuallyDrop, MaybeUninit},
    ptr,
    rc::Rc,
};

use crate::jit::memory::JitModule;
use arrayvec::ArrayVec;
use boa_gc::{Finalize, Gc, Trace, Tracer, with_roots};
use rustc_hash::{FxHashMap, FxHashSet};

#[cfg(not(feature = "trace"))]
use crate::object::PROTOTYPE;
#[cfg(not(feature = "trace"))]
use crate::vm::{opcode::ReceiverApplyForward, read_data_through_chain};
use crate::{
    Context, JsObject, JsString, JsValue,
    builtins::function::{
        BuiltInFunctionObject, OrdinaryFunction, prepare_function_call,
        try_construct_ordinary_receiver,
    },
    jit::{JitBackend, OptimizingStats, compile_clock::CompileClock, with_native_backend},
    native_function::NativeFunctionObject,
    object::{internal_methods::InternalMethodCallContext, shape::slot::SlotAttributes},
    property::PropertyKey,
    realm::Realm,
    string::StaticJsStrings,
    vm::{
        ActiveRunnable, BindingReference, CallFrameFlags, CodeBlock, NativeNamedSlot,
        opcode::{IndexOperand, OPCODE_HANDLERS, Opcode},
    },
};

mod graph;
pub(super) mod loops;

const MAX_ARGUMENTS: usize = 8;
const MAX_FRAMES: usize = 24;
const MAX_ROOTS: usize = 2048;
const MAX_FUNCTIONS: usize = 512;
const MAX_SITES: usize = 1024;
const MAX_WORK: usize = 320_000;
const HOT_LOOP_ITERATIONS: u64 = 4_096;
const CUMULATIVE_LOOP_ITERATIONS: u64 = 1_024;
const MAX_DEPENDENCY_DEPTH: usize = 3;
const MAX_VERSIONS: u8 = 2;
const MAX_FEEDBACK_REFRESHES: u8 = 6;
/// Project this much IR work per completed entry when considering a retry.
const RETRY_IR_PER_COMPLETED_ENTRY: u64 = 16;
const MAX_CODE_BYTES: usize = 2 * 1024 * 1024;
const EXIT_RESERVE: usize = 64 * 1024;
const _: () = assert!(MAX_ROOTS > MAX_ARGUMENTS + 1);

type Entry = extern "C" fn(*mut Activation, *const Value, u64, u64, u64, *mut Value, usize) -> u8;

#[repr(C)]
#[derive(Clone, Copy)]
struct Value {
    bits: u64,
    owner: *const JsValue,
}

impl Value {
    fn borrowed(value: &JsValue) -> Self {
        let bits = value.jit_bits();
        Self {
            bits,
            owner: if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
                ptr::from_ref(value)
            } else {
                ptr::null()
            },
        }
    }

    /// A non-null owner points to an initialized value held live by its
    /// owner or the activation. A null owner denotes a non-owning primitive.
    unsafe fn clone_value(self) -> JsValue {
        match unsafe { self.owner.as_ref() } {
            Some(owner) => owner.clone(),
            None => unsafe { JsValue::from_jit_primitive(self.bits) },
        }
    }
}

struct LoopDeopt {
    pc: u32,
    operands: Vec<JsValue>,
}

/// The native activation holds owned references and borrowed GC objects.
/// Both backing arrays stay at fixed addresses throughout the call chain.
struct Activation {
    roots: RootSlots,
    objects: ObjectRoots,
    exit_frames: Vec<Snapshot>,
    construct_exit_indices: Vec<usize>,
    #[allow(
        clippy::vec_box,
        reason = "boxed JsValue pointers must remain stable across Vec growth during deopt materialization"
    )]
    exit_virtuals: Vec<Box<JsValue>>,
    call_exit: Option<CallExit>,
    loop_deopt: Option<LoopDeopt>,
    context: *mut Context,
    tier: *mut Tier,
    boundary: *mut Boundary,
    active_frame: *const ActiveFrame,
    max_depth: usize,
    stack_floor: usize,
    profile: *const Profile,
    loop_entries: Cell<u64>,
    loop_iterations: Cell<u64>,
    loop_exits: Cell<u64>,
    preempted: bool,
    #[cfg(test)]
    collect: bool,
}

/// Stack-allocated link describing an active native caller frame above a
/// callee that may materialize through `call_boundary`.
#[repr(C)]
struct ActiveFrame {
    parent: *const Self,
    function: *const Function,
    inputs: *const Value,
    pc: usize,
    depth: usize,
    loop_iterations: MaybeUninit<u64>,
}

/// Snapshots of object-valued slots. Generated code copies the object word
/// into this area and publishes the initialized prefix. Only collection
/// safepoints need to register the area with the collector.
struct ObjectRoots {
    slots: [UnsafeCell<MaybeUninit<JsValue>>; MAX_ROOTS],
    len: Cell<usize>,
}

impl ObjectRoots {
    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "builds the uninitialized slot array in the activation, not in a copy"
    )]
    const fn new() -> Self {
        Self {
            slots: [const { UnsafeCell::new(MaybeUninit::uninit()) }; MAX_ROOTS],
            len: Cell::new(0),
        }
    }
}

impl Finalize for ObjectRoots {}

// SAFETY: generated code publishes each slot after copying a live object
// value. Slots are never dropped or mutated while the collector scans them.
unsafe impl Trace for ObjectRoots {
    unsafe fn trace(&self, tracer: &mut Tracer) {
        for slot in &self.slots[..self.len.get()] {
            let value = unsafe { (&*slot.get()).assume_init_ref() };
            let object = value.as_object_borrowed().expect("borrowed object slot");
            unsafe { Trace::trace(&*object, tracer) };
        }
    }

    unsafe fn trace_non_roots(&self) {}

    fn run_finalizer(&self) {}
}

#[repr(C)]
struct SavedFrame {
    function: *const Function,
    inputs: *const Value,
    pc: usize,
    state: *const MaybeUninit<Value>,
    operands: usize,
    loop_iterations: MaybeUninit<u64>,
    live_registers: u64,
}

struct RootSlots {
    slots: [UnsafeCell<MaybeUninit<JsValue>>; MAX_ROOTS],
    len: Cell<usize>,
}

impl RootSlots {
    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "builds the uninitialized slot array in the activation, not in a copy"
    )]
    const fn new() -> Self {
        Self {
            slots: [const { UnsafeCell::new(MaybeUninit::uninit()) }; MAX_ROOTS],
            len: Cell::new(0),
        }
    }

    fn is_full(&self) -> bool {
        self.len.get() >= MAX_ROOTS
    }

    fn push(&self, value: JsValue) -> *const JsValue {
        let index = self.len.get();
        let Some(slot) = self.slots.get(index) else {
            return ptr::null();
        };
        let address = slot.get().cast::<JsValue>();
        // SAFETY: this index is uninitialized. Published slots stay immutable
        // until they are dead at a loop latch or the activation returns.
        unsafe { address.write(value) };
        self.len.set(index + 1);
        address
    }

    fn truncate(&self, base: usize) {
        let previous = self.len.replace(base);
        for slot in &self.slots[base..previous] {
            // SAFETY: this range was initialized by push and has no live owners.
            unsafe { (*slot.get()).assume_init_drop() };
        }
    }
}

impl Drop for RootSlots {
    fn drop(&mut self) {
        for slot in &mut self.slots[..self.len.get()] {
            // SAFETY: this prefix was initialized by push. Native code has
            // returned, and any result or interpreter snapshot owns its copy.
            unsafe { slot.get_mut().assume_init_drop() };
        }
    }
}

const _: () = assert!(size_of::<JsValue>() == size_of::<u64>());

extern "C" fn compact_loop_roots(
    activation: *mut Activation,
    object_base: usize,
    owned_base: usize,
    owners: *mut *const JsValue,
    count: usize,
) {
    // SAFETY: `owners[..count]` holds every live owner in the current frame;
    // all caller frames and frame inputs only point below the respective bases.
    let owners = unsafe { std::slice::from_raw_parts_mut(owners, count) };
    let threshold = MAX_ROOTS / 2;

    let objects = unsafe { &(*activation).objects };
    let obj_prev = objects.len.get();
    if obj_prev >= threshold && obj_prev > object_base {
        let start = objects.slots[object_base].get().cast::<JsValue>() as usize;
        let end = start + (obj_prev - object_base) * size_of::<JsValue>();
        let mut keep = [0usize; graph::MAX_LIVE_OWNERS];
        let mut keep_len = 0usize;
        for &owner in owners.iter() {
            let addr = owner as usize;
            if addr >= start && addr < end {
                let idx = object_base + (addr - start) / size_of::<JsValue>();
                if !keep[..keep_len].contains(&idx) {
                    keep[keep_len] = idx;
                    keep_len += 1;
                }
            }
        }
        keep[..keep_len].sort_unstable();
        for (offset, &src_idx) in keep[..keep_len].iter().enumerate() {
            let dst_idx = object_base + offset;
            if dst_idx != src_idx {
                // SAFETY: `ObjectRoots` slots hold raw non-dropping object words.
                unsafe {
                    let bits = objects.slots[src_idx].get().cast::<u64>().read();
                    objects.slots[dst_idx].get().cast::<u64>().write(bits);
                }
            }
        }
        objects.len.set(object_base + keep_len);
        for owner in owners.iter_mut() {
            let addr = *owner as usize;
            if addr >= start && addr < end {
                let idx = object_base + (addr - start) / size_of::<JsValue>();
                let offset = keep[..keep_len]
                    .binary_search(&idx)
                    .expect("live object root was recorded");
                *owner = objects.slots[object_base + offset].get().cast::<JsValue>();
            }
        }
    }

    let roots = unsafe { &(*activation).roots };
    let owned_prev = roots.len.get();
    if owned_prev >= threshold && owned_prev > owned_base {
        let start = roots.slots[owned_base].get().cast::<JsValue>() as usize;
        let end = start + (owned_prev - owned_base) * size_of::<JsValue>();
        let mut keep = [0usize; graph::MAX_LIVE_OWNERS];
        let mut keep_len = 0usize;
        for &owner in owners.iter() {
            let addr = owner as usize;
            if addr >= start && addr < end {
                let idx = owned_base + (addr - start) / size_of::<JsValue>();
                if !keep[..keep_len].contains(&idx) {
                    keep[keep_len] = idx;
                    keep_len += 1;
                }
            }
        }
        keep[..keep_len].sort_unstable();
        let mut next_keep = 0usize;
        let mut write_idx = owned_base;
        for idx in owned_base..owned_prev {
            if next_keep < keep_len && keep[next_keep] == idx {
                if write_idx != idx {
                    // SAFETY: `idx` is initialized and moved out; `write_idx < idx`
                    // has already been dropped or moved out in an earlier iteration.
                    unsafe {
                        let value = (*roots.slots[idx].get()).assume_init_read();
                        roots.slots[write_idx].get().cast::<JsValue>().write(value);
                    }
                }
                write_idx += 1;
                next_keep += 1;
            } else {
                // SAFETY: `idx` is initialized and has no live owner.
                unsafe { (*roots.slots[idx].get()).assume_init_drop() };
            }
        }
        debug_assert_eq!(write_idx, owned_base + keep_len);
        roots.len.set(owned_base + keep_len);
        for owner in owners.iter_mut() {
            let addr = *owner as usize;
            if addr >= start && addr < end {
                let idx = owned_base + (addr - start) / size_of::<JsValue>();
                let offset = keep[..keep_len]
                    .binary_search(&idx)
                    .expect("live owned root was recorded");
                *owner = roots.slots[owned_base + offset].get().cast::<JsValue>();
            }
        }
    }
}

extern "C" fn release_call_roots(
    activation: *mut Activation,
    base: usize,
    owner: *const JsValue,
) -> *const JsValue {
    // SAFETY: only `owner` may still refer to a slot in `base..previous`.
    // Preserve it at `base` if present and drop all other callee roots.
    let roots = unsafe { &(*activation).roots };
    let previous = roots.len.get();
    if previous <= base {
        return owner;
    }
    let start = roots.slots[base].get().cast::<JsValue>() as usize;
    let end = start + (previous - base) * size_of::<JsValue>();
    let address = owner as usize;
    if address >= start && address < end {
        let keep = base + (address - start) / size_of::<JsValue>();
        for (offset, slot) in roots.slots[base..previous].iter().enumerate() {
            if base + offset != keep {
                unsafe { (*slot.get()).assume_init_drop() };
            }
        }
        let dst = roots.slots[base].get().cast::<JsValue>();
        if keep != base {
            let value = unsafe { (*roots.slots[keep].get()).assume_init_read() };
            unsafe { dst.write(value) };
        }
        roots.len.set(base + 1);
        dst
    } else {
        roots.len.set(base);
        for slot in &roots.slots[base..previous] {
            unsafe { (*slot.get()).assume_init_drop() };
        }
        owner
    }
}

extern "C" fn clone_root(activation: *mut Activation, value: *const JsValue) -> *const JsValue {
    // SAFETY: the load's address is valid until the next heap operation. The
    // activation owns its storage for the entire generated call chain.
    unsafe { (&*activation).roots.push((&*value).clone()) }
}

extern "C" fn check_preemption(activation: *mut Activation) -> u8 {
    // SAFETY: generated code supplies its exclusively borrowed activation and
    // context. `check_jit_preemption` performs no JS or GC allocations, so all
    // unboxed registers and borrowed objects stay live when returning `0`.
    let activation = unsafe { &mut *activation };
    let ctx = unsafe { &mut *activation.context };
    if ctx.check_jit_preemption().is_ok() {
        0
    } else {
        activation.preempted = true;
        1
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    code: u64,
    realm: usize,
    arguments: usize,
}

impl Key {
    #[inline]
    fn from_value(value: &JsValue, arguments: usize) -> Option<Self> {
        let object = value.as_object_borrowed()?;
        if !OrdinaryFunction::is_function_object(&object) {
            return None;
        }
        #[cfg(not(feature = "trace"))]
        // SAFETY: `OrdinaryFunction::is_function_object` verified the concrete
        // type, `value` keeps the object alive, and no JS runs while reading
        // `code` and `realm`.
        let ordinary = unsafe { object.downcast_ref_unguarded::<OrdinaryFunction>() }?;
        #[cfg(feature = "trace")]
        let ordinary = object.downcast_ref::<OrdinaryFunction>()?;
        let code = ordinary.compiled_codeblock()?;
        Some(Self {
            code: code.debug_id,
            realm: ordinary.realm().jit_identity(),
            arguments,
        })
    }
}

#[derive(Trace, Finalize)]
struct Function {
    #[unsafe_ignore_trace]
    key: Key,
    code: Gc<CodeBlock>,
    code_raw: usize,
    _lazy_code: Option<Gc<CodeBlock>>,
    lazy_code_raw: usize,
    /// First observed top-level closure (`env_depth == 0`) for this `CodeBlock`.
    /// Retaining a top-level closure captures no nested lexical environments
    /// and keeps `primary_callee_bits` valid for a single-compare fast path.
    primary_object: Option<JsObject>,
    primary_callee_bits: Option<u64>,
    vtable: usize,
    realm: Realm,
    realm_raw: usize,
    runnable: Option<ActiveRunnable>,
    plan: graph::Plan,
    /// The string constants that the plan loads. Optimized code names them
    /// as owners, so their addresses stay fixed.
    literals: FxHashMap<usize, Box<JsValue>>,
}

impl Function {
    fn new(key: Key, value: &JsValue) -> Option<Self> {
        let object = value.as_object_borrowed()?;
        if !OrdinaryFunction::is_function_object(&object) || object.try_borrow().is_err() {
            return None;
        }
        let ordinary = object.downcast_ref::<OrdinaryFunction>()?;
        let code = ordinary.compiled_code_gc()?;
        let plan = graph::Plan::new(&code)?;
        let literals = plan
            .literal_indices()
            .map(|index| {
                (
                    index,
                    Box::new(code.literal(IndexOperand::new(index as u32))),
                )
            })
            .collect();
        let code_raw = Gc::as_raw(&code).as_ptr() as usize;
        let lazy_code = code.lazy_source.get().and_then(boa_gc::WeakGc::upgrade);
        let lazy_code_raw = lazy_code
            .as_ref()
            .map_or(0, |lazy| Gc::as_raw(lazy).as_ptr() as usize);
        let (primary_object, primary_callee_bits) = if ordinary.environments.len() == 0 {
            (value.as_object(), Some(value.jit_bits()))
        } else {
            (None, None)
        };
        let vtable = OrdinaryFunction::jit_vtable(code.has_prototype_property()) as usize;
        let realm = ordinary.realm().clone();
        let realm_raw = realm.jit_identity();
        Some(Self {
            key,
            code,
            code_raw,
            _lazy_code: lazy_code,
            lazy_code_raw,
            primary_object,
            primary_callee_bits,
            vtable,
            plan,
            literals,
            realm,
            realm_raw,
            runnable: ordinary.script_or_module.clone(),
        })
    }

    fn code(&self) -> &CodeBlock {
        &self.code
    }

    fn global_slot(&self, cache: usize) -> Option<GlobalSlot> {
        self.global_slot_in(self.code(), cache)
    }

    fn global_slot_in(&self, code: &CodeBlock, cache: usize) -> Option<GlobalSlot> {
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
        Some(GlobalSlot {
            object: (object_bits & JsValue::JIT_POINTER_MASK) as usize,
            field: NativeNamedSlot::new(object.shape(), slot.index),
        })
    }

    fn global_writable_slot(&self, cache: usize) -> Option<GlobalSlot> {
        let object = self.realm.global_object();
        if !object.uses_ordinary_named_writes() {
            return None;
        }
        let object_bits = JsValue::from(object.clone()).jit_bits();
        let object = object.try_borrow().ok()?;
        let key = self.code().ic[cache].name.clone().into();
        let slot = object.shape().lookup(&key)?;
        if slot
            .attributes
            .intersects(SlotAttributes::PROTOTYPE | SlotAttributes::GET | SlotAttributes::SET)
            || !slot.attributes.contains(SlotAttributes::WRITABLE)
        {
            return None;
        }
        object.properties().storage.get(slot.index as usize)?;
        Some(GlobalSlot {
            object: (object_bits & JsValue::JIT_POINTER_MASK) as usize,
            field: NativeNamedSlot::new(object.shape(), slot.index),
        })
    }

    fn string_prototype_slot(&self, cache: usize) -> Option<GlobalSlot> {
        let name = &self.code().ic[cache].name;
        if *name == StaticJsStrings::LENGTH {
            return None;
        }
        let key = PropertyKey::from(name.clone());
        if !matches!(key, PropertyKey::String(_)) {
            return None;
        }
        let object = self.realm.intrinsics().constructors().string().prototype();
        // `String.prototype` is a String exotic object whose `[[GetOwnProperty]]`
        // is identical to `OrdinaryGetOwnProperty` for non-index string keys.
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
        Some(GlobalSlot {
            object: (object_bits & JsValue::JIT_POINTER_MASK) as usize,
            field: NativeNamedSlot::new(object.shape(), slot.index),
        })
    }

    fn frame_stack(&self) -> usize {
        self.key.arguments + 2 + self.code().register_count as usize + self.plan.stack
    }

    fn same_origin(&self, realm: &Realm, runnable: Option<&ActiveRunnable>) -> bool {
        self.realm == *realm
            && match (self.runnable.as_ref(), runnable) {
                (None, None) => true,
                (Some(ActiveRunnable::Script(left)), Some(ActiveRunnable::Script(right))) => {
                    left.same_record(right)
                }
                (Some(ActiveRunnable::Module(left)), Some(ActiveRunnable::Module(right))) => {
                    left == right
                }
                _ => false,
            }
    }

    fn same_frame_origin(&self, frame: &crate::vm::CallFrame) -> bool {
        self.realm == frame.realm && frame.same_active_runnable(self.runnable.as_ref())
    }
}

struct GlobalSlot {
    object: usize,
    field: NativeNamedSlot,
}

/// Indirection cell for separately compiled native call targets.
///
/// Storing the active entry pointer here instead of a `Gc<Artifact>` edge lets
/// mutually recursive functions call each other without needing caller
/// recompilation when a callee installs a new version.
struct NativeTarget {
    entry: Cell<usize>,
    pure_entry: Cell<usize>,
    recursive: Cell<bool>,
    materializes: Cell<bool>,
}

impl NativeTarget {
    fn new() -> Self {
        Self {
            entry: Cell::new(0),
            pure_entry: Cell::new(0),
            recursive: Cell::new(false),
            materializes: Cell::new(false),
        }
    }

    fn entry_ptr(&self) -> *const usize {
        self.entry.as_ptr()
    }

    fn pure_entry_ptr(&self) -> *const usize {
        self.pure_entry.as_ptr()
    }

    fn is_active(&self) -> bool {
        self.entry.get() != 0
    }

    fn is_pure_active(&self) -> bool {
        self.pure_entry.get() != 0
    }
}

#[allow(
    clippy::struct_excessive_bools,
    reason = "artifact metadata flags are independent compilation properties"
)]
#[derive(Trace, Finalize)]
struct Artifact {
    #[unsafe_ignore_trace]
    entry: Entry,
    #[unsafe_ignore_trace]
    target: Rc<NativeTarget>,
    depth: usize,
    stack: usize,
    frame_stack: usize,
    recursive: bool,
    materializes: bool,
    pure_constructor: bool,
    reclaims_roots: bool,
    retains_frame: bool,
    #[unsafe_ignore_trace]
    enabled: Cell<u8>,
    #[unsafe_ignore_trace]
    retry: Cell<bool>,
    ir_work: usize,
    #[unsafe_ignore_trace]
    misses: Cell<u8>,
    #[unsafe_ignore_trace]
    samples: Cell<u64>,
    #[unsafe_ignore_trace]
    sampled_exits: Cell<u64>,
    dependencies: graph::Dependencies,
}

impl Artifact {
    fn may_materialize(&self) -> bool {
        self.materializes
    }

    fn disable(&self) {
        self.enabled.set(0);
        if self.target.entry.get() == self.entry as usize {
            self.target.entry.set(0);
        }
        if self.target.pure_entry.get() == self.entry as usize {
            self.target.pure_entry.set(0);
        }
    }

    fn refresh_call_targets(&self) {
        self.retry.set(true);
        self.disable();
    }
}

struct CallExit {
    caller: Key,
    code: u64,
    pc: u32,
    receiver: JsValue,
    callee: JsValue,
    arguments: usize,
    is_construct: bool,
}

struct Snapshot {
    /// `[this, callee, arg0, ..., arg(argc-1)]`
    inputs: Vec<JsValue>,
    registers: Vec<JsValue>,
    operands: Vec<JsValue>,
    bindings: ArrayVec<BindingReference, { graph::MAX_BINDINGS }>,
    accumulator: JsValue,
    loop_iterations: u64,
    pc: u32,
}

struct CallRecord {
    /// `[this, callee, arg0, ..., arg(argc-1)]`
    inputs: ArrayVec<JsValue, { MAX_ARGUMENTS + 2 }>,
}

impl CallRecord {
    fn push(self, ctx: &mut Context) {
        for value in self.inputs {
            ctx.vm.stack.push(value);
        }
    }
}

extern "C" fn rollback_pure_construct_exit(
    activation: *mut Activation,
    object_base: usize,
    owned_base: usize,
) {
    // SAFETY: a pure constructor exits without external side effects; discard
    // its partial exit state and transient roots before the caller exits at
    // its `Step::Construct` PC.
    unsafe {
        let activation = &mut *activation;
        activation.objects.len.set(object_base);
        activation.roots.truncate(owned_base);
        activation.exit_frames.clear();
        activation.construct_exit_indices.clear();
        activation.exit_virtuals.clear();
        activation.call_exit = None;
    }
}

extern "C" fn capture_exit_frame(activation: *mut Activation, frame: *const SavedFrame) {
    // SAFETY: the frame still has its native inputs and spill slots. Capture
    // owning copies before returning to the next enclosing machine caller.
    let activation = unsafe { &mut *activation };
    if let Some(boundary) = unsafe { activation.boundary.as_ref() }
        && boundary.outcome.is_some()
        && !boundary.resumed_nested
    {
        return;
    }
    let frame = unsafe { &*frame };
    let snapshot = unsafe { Snapshot::capture(frame) };
    if !activation.preempted && activation.exit_frames.is_empty() {
        let function = unsafe { &*frame.function };
        let site = function
            .plan
            .call_argument_count(snapshot.pc)
            .map(|argc| (argc, false))
            .or_else(|| {
                function
                    .plan
                    .construct_argument_count(snapshot.pc)
                    .map(|argc| (argc, true))
            });
        if let Some((arguments, is_construct)) = site {
            let receiver = &snapshot.operands[snapshot.operands.len() - arguments - 2];
            let callee = &snapshot.operands[snapshot.operands.len() - arguments - 1];
            if callee.is_object() {
                activation.call_exit = Some(CallExit {
                    caller: function.key,
                    code: function.code().debug_id,
                    pc: snapshot.pc,
                    receiver: receiver.clone(),
                    callee: callee.clone(),
                    arguments,
                    is_construct,
                });
            }
        }
    }
    activation.exit_frames.push(snapshot);
}

extern "C" fn capture_exit_frame_construct(activation: *mut Activation, frame: *const SavedFrame) {
    capture_exit_frame(activation, frame);
    mark_top_exit_frame_construct(activation);
}

extern "C" fn mark_top_exit_frame_construct(activation: *mut Activation) {
    // SAFETY: called only on the cold failure path of a native general
    // constructor call, before the enclosing caller frame is captured.
    let activation = unsafe { &mut *activation };
    if let Some(idx) = activation.exit_frames.len().checked_sub(1) {
        activation.construct_exit_indices.push(idx);
    }
}

extern "C" fn capture_loop_deopt_frame(activation: *mut Activation, frame: *const SavedFrame) {
    // SAFETY: the loop kernel's deopt helper stored the exact outer `pc` and
    // operand stack values in `activation.loop_deopt`, and `emit_loop_site`
    // spilled every live outer register into `frame`.
    unsafe {
        let activation = &mut *activation;
        let deopt = activation
            .loop_deopt
            .take()
            .expect("loop deopt metadata set before DEOPT_RESUME_CODE");
        let frame = &*frame;
        let function = &*frame.function;
        let live = function.plan.live_registers(deopt.pc);
        let inputs = std::slice::from_raw_parts(frame.inputs, function.key.arguments + 2)
            .iter()
            .map(|value| value.clone_value())
            .collect();
        let register_count = function.code().register_count as usize;
        let registers = (0..register_count)
            .map(|index| {
                if live & (1_u64 << index) == 0 {
                    JsValue::undefined()
                } else {
                    (*frame.state.add(index)).assume_init().clone_value()
                }
            })
            .collect();
        let loop_iterations = if function.plan.has_loop_count {
            frame.loop_iterations.assume_init()
        } else {
            0
        };
        activation.exit_frames.push(Snapshot {
            inputs,
            registers,
            operands: deopt.operands,
            bindings: binding_references(function, deopt.pc),
            accumulator: JsValue::undefined(),
            loop_iterations,
            pc: deopt.pc,
        });
    }
}

extern "C" fn capture_loop_deopt_frame_construct(
    activation: *mut Activation,
    frame: *const SavedFrame,
) {
    capture_loop_deopt_frame(activation, frame);
    mark_top_exit_frame_construct(activation);
}

fn binding_references(
    function: &Function,
    pc: u32,
) -> ArrayVec<BindingReference, { graph::MAX_BINDINGS }> {
    let code = function.code();
    function
        .plan
        .bindings_at(pc)
        .iter()
        .map(|binding| match *binding {
            graph::BindingRef::Global { ic_index } => BindingReference::Global { ic_index },
            graph::BindingRef::Declarative { binding_index }
            | graph::BindingRef::Captured { binding_index } => {
                BindingReference::Locator(code.bindings[binding_index as usize].clone())
            }
        })
        .collect()
}

impl Snapshot {
    unsafe fn capture(frame: &SavedFrame) -> Self {
        // SAFETY: the emitter initialized these spill ranges and all raw
        // owners refer to slots in the still-live activation.
        unsafe {
            let function = &*frame.function;
            let pc = frame.pc as u32;
            let inputs = std::slice::from_raw_parts(frame.inputs, function.key.arguments + 2);
            let registers = function.code().register_count as usize;
            let end = registers + frame.operands;
            let operands =
                std::slice::from_raw_parts(frame.state.add(registers).cast(), frame.operands);
            let owned = |values: &[Value]| values.iter().map(|value| value.clone_value()).collect();
            Self {
                inputs: owned(inputs),
                registers: (0..registers).map(|index| frame.register(index)).collect(),
                operands: owned(operands),
                bindings: binding_references(function, pc),
                accumulator: (*frame.state.add(end)).assume_init().clone_value(),
                loop_iterations: if function.plan.has_loop_count {
                    frame.loop_iterations.assume_init()
                } else {
                    0
                },
                pc,
            }
        }
    }

    fn restore(mut self, ctx: &mut Context, entry: bool, is_construct: bool) {
        let argument_count = self.inputs.len() - 2;
        let object = self.inputs[1].as_object().expect("ordinary callee");
        let object_this = self.inputs[0].is_object();
        if !entry {
            for input in std::mem::take(&mut self.inputs) {
                ctx.vm.stack.push(input);
            }
        }
        prepare_frame(ctx, &object, argument_count, object_this, is_construct);
        self.restore_state(ctx);
    }

    fn restore_state(self, ctx: &mut Context) {
        let frame = ctx.vm.frame_mut();
        frame.pc = self.pc;
        frame.loop_iteration_count = self.loop_iterations;
        frame.clear_binding_stack();
        for binding in self.bindings {
            frame.push_binding_reference(binding);
        }
        for (index, value) in self.registers.into_iter().enumerate() {
            ctx.vm.set_register(index, value);
        }
        for value in self.operands {
            ctx.vm.stack.push(value);
        }
        ctx.vm.set_return_value(self.accumulator);
    }
}

fn prepare_frame(
    ctx: &mut Context,
    object: &JsObject,
    argc: usize,
    object_this: bool,
    is_construct: bool,
) {
    let ordinary = object
        .downcast_ref::<OrdinaryFunction>()
        .expect("ordinary callee");
    let normalized = ordinary.codeblock().strict() || object_this;
    prepare_function_call::<false>(
        object,
        ordinary,
        argc,
        &mut InternalMethodCallContext::new(ctx),
    )
    .expect("optimized entry reserved the complete interpreter frame chain");
    let frame = ctx.vm.frame_mut();
    frame.mark_jit_entry_attempted();
    frame.mark_jit_osr_closed();
    if is_construct {
        frame.flags.set(CallFrameFlags::CONSTRUCT, true);
    }
    if normalized {
        frame.mark_this_value_cached();
    }
}

impl SavedFrame {
    unsafe fn register(&self, index: usize) -> JsValue {
        if self.live_registers & (1_u64 << index) == 0 {
            return JsValue::undefined();
        }
        // SAFETY: the emitter initialized each register listed in the mask.
        // Its original owner is still live while the frame is suspended.
        unsafe { (*self.state.add(index)).assume_init().clone_value() }
    }

    unsafe fn install_boundary(&self, ctx: &mut Context) -> CallRecord {
        // SAFETY: the emitter supplied complete live input and state
        // ranges in its suspended native frame.
        unsafe {
            let function = &*self.function;
            let argc = function.key.arguments;
            let inputs = std::slice::from_raw_parts(self.inputs, argc + 2);
            let record = CallRecord {
                inputs: inputs.iter().map(|input| input.clone_value()).collect(),
            };
            let object = record.inputs[1].as_object().expect("ordinary callee");
            prepare_frame(ctx, &object, argc, record.inputs[0].is_object(), false);
            self.install_operands(ctx);
            record
        }
    }

    unsafe fn install_operands(&self, ctx: &mut Context) {
        // SAFETY: the frame is installed and the emitter initialized the
        // operand and accumulator slots. A call cannot observe caller locals.
        unsafe {
            let function = &*self.function;
            let pc = self.pc as u32;
            let frame = ctx.vm.frame_mut();
            frame.pc = pc;
            if function.plan.has_loop_count {
                frame.loop_iteration_count = self.loop_iterations.assume_init();
            }
            frame.clear_binding_stack();
            for binding in binding_references(function, pc) {
                frame.push_binding_reference(binding);
            }
            let registers = function.code().register_count as usize;
            let end = registers + self.operands;
            let operands = std::slice::from_raw_parts(
                self.state.add(registers).cast::<Value>(),
                self.operands,
            );
            for value in operands {
                ctx.vm.stack.push(value.clone_value());
            }
            ctx.vm
                .set_return_value((*self.state.add(end)).assume_init().clone_value());
        }
    }
}

enum Outcome {
    Return(JsValue),
    Exit,
    Preempted,
    Status(u64),
}

enum Dispatch {
    Complete(Outcome),
    Materialize(PreparedEntry),
}

struct PreparedEntry {
    key: Key,
    artifact: Gc<Artifact>,
    max_frame_stack: usize,
    profile: *const Profile,
    #[cfg(test)]
    collect: bool,
}

enum Execution {
    Return(JsValue),
    GuardExit(Option<CallExit>),
    Preempted,
    Boundary(Outcome),
}

struct RunResult {
    execution: Execution,
    loop_entries: u64,
    loop_iterations: u64,
    loop_exits: u64,
}

impl Execution {
    fn into_outcome(self) -> Outcome {
        match self {
            Self::Return(value) => Outcome::Return(value),
            Self::GuardExit(_) => Outcome::Exit,
            Self::Preempted => Outcome::Preempted,
            Self::Boundary(outcome) => outcome,
        }
    }
}

struct Boundary {
    context: *mut Context,
    continuation: u32,
    outcome: Option<Outcome>,
    retain_frame: bool,
    resumed_nested: bool,
    caller: Option<BoundaryCaller>,
}

struct BoundaryCaller {
    record: CallRecord,
    pc: u32,
    result: JsValue,
    extra_frames: usize,
}

#[derive(Clone, Copy)]
#[repr(u8)]
enum BoundaryStatus {
    Miss,
    Returned,
    Unwound,
    Resume,
    CalleeExit,
}

impl ActiveFrame {
    unsafe fn install_boundary(&self, ctx: &mut Context, entry: bool) -> Option<CallRecord> {
        // SAFETY: the suspended native caller frame owns its inputs slice.
        unsafe {
            let function = &*self.function;
            let argc = function.key.arguments;
            let inputs = std::slice::from_raw_parts(self.inputs, argc + 2);
            let record = CallRecord {
                inputs: inputs.iter().map(|input| input.clone_value()).collect(),
            };
            let object = record.inputs[1].as_object().expect("ordinary callee");
            let object_this = record.inputs[0].is_object();
            if entry {
                prepare_frame(ctx, &object, argc, object_this, false);
                let frame = ctx.vm.frame_mut();
                frame.pc = self.pc as u32;
                if function.plan.has_loop_count {
                    frame.loop_iteration_count = self.loop_iterations.assume_init();
                }
                Some(record)
            } else {
                record.push(ctx);
                prepare_frame(ctx, &object, argc, object_this, false);
                let frame = ctx.vm.frame_mut();
                frame.pc = self.pc as u32;
                if function.plan.has_loop_count {
                    frame.loop_iteration_count = self.loop_iterations.assume_init();
                }
                None
            }
        }
    }
}

impl SavedFrame {
    unsafe fn install_nested_boundary(&self, ctx: &mut Context) {
        // SAFETY: the suspended native frame owns its live inputs and operands.
        unsafe {
            let function = &*self.function;
            let argc = function.key.arguments;
            let inputs = std::slice::from_raw_parts(self.inputs, argc + 2);
            let record = CallRecord {
                inputs: inputs.iter().map(|input| input.clone_value()).collect(),
            };
            let object = record.inputs[1].as_object().expect("ordinary callee");
            let object_this = record.inputs[0].is_object();
            record.push(ctx);
            prepare_frame(ctx, &object, argc, object_this, false);
            self.install_operands(ctx);
        }
    }
}

impl Boundary {
    fn remove_frame(&mut self, ctx: &mut Context) {
        if let Some(caller) = self.caller.take() {
            for _ in 0..caller.extra_frames {
                let frame = ctx.vm.pop_frame().expect("materialized nested caller");
                ctx.vm.stack.truncate_to_frame(&frame);
            }
            let frame = ctx.vm.pop_frame().expect("materialized caller");
            ctx.vm.stack.truncate_to_frame(&frame);
            caller.record.push(ctx);
            ctx.vm.frame_mut().pc = caller.pc;
            ctx.vm.set_return_value(caller.result);
        }
    }
}

fn resolve_pure_constructor_artifact(
    ctx: &mut Context,
    caller_fn: &Function,
    target_val: &JsValue,
    argc: usize,
) -> Option<Gc<Artifact>> {
    let target_obj = target_val.as_object_borrowed()?;
    if !OrdinaryFunction::is_function_object(&target_obj) {
        return None;
    }
    let (key, uncached_code) = {
        #[cfg(not(feature = "trace"))]
        // SAFETY: `OrdinaryFunction::is_function_object` verified the concrete
        // type, `target_val` keeps the object alive, and no JS runs here.
        let ordinary = unsafe { target_obj.downcast_ref_unguarded::<OrdinaryFunction>() }?;
        #[cfg(feature = "trace")]
        let ordinary = target_obj.downcast_ref::<OrdinaryFunction>()?;
        let code = ordinary.compiled_codeblock()?;
        let hint = code.pure_constructor_hint.get();
        if hint == 2 {
            return None;
        }
        if hint == 0
            && (!code.is_ordinary()
                || code.is_class_constructor()
                || code.is_derived_constructor()
                || !code.handlers.is_empty()
                || code.has_function_scope()
                || code.has_binding_identifier())
        {
            code.pure_constructor_hint.set(2);
            return None;
        }
        let uncached = (hint == 0).then(|| ordinary.compiled_code_gc()).flatten();
        (
            Key {
                code: code.debug_id,
                realm: ordinary.realm().jit_identity(),
                arguments: argc,
            },
            uncached,
        )
    };
    with_native_backend(ctx, |_, backend| {
        let tier = backend.optimizing.as_mut()?;
        let Some(candidate) = Tier::remember_function(
            &mut tier.functions,
            &mut tier.stats,
            &mut tier.max_frame_stack,
            tier.threshold,
            &caller_fn.realm,
            key,
            target_val,
        ) else {
            if let Some(code) = &uncached_code
                && matches!(tier.functions.get(&key), Some(None))
            {
                code.pure_constructor_hint.set(2);
            }
            return None;
        };
        if !candidate.function.plan.is_pure_constructor_candidate() {
            if let Some(code) = &uncached_code {
                code.pure_constructor_hint.set(2);
            }
            return None;
        }
        if candidate.function.plan.pure_constructor
            && let Some(code) = &uncached_code
        {
            code.pure_constructor_hint.set(1);
        }
        if !candidate
            .function
            .same_origin(&caller_fn.realm, caller_fn.runnable.as_ref())
        {
            return None;
        }
        if let Some(artifact) = &candidate.artifact {
            if artifact.enabled.get() != 0 {
                return artifact.pure_constructor.then(|| Gc::clone(artifact));
            }
            if !artifact.retry.get() {
                return None;
            }
        }
        if candidate.versions >= candidate.version_limit() {
            return None;
        }
        candidate.calls = candidate.calls.saturating_add(1);
        if candidate.calls != candidate.next_compile
            || tier.work >= MAX_WORK
            || tier.code_bytes >= MAX_CODE_BYTES
        {
            return None;
        }
        if candidate.calls == tier.threshold {
            tier.stats.hot += 1;
            tier.stats.hot_small += u64::from(candidate.function.plan.inlineable());
        }
        candidate.next_compile = candidate.next_compile.saturating_mul(2);
        let function = Gc::clone(&candidate.function);
        tier.compile(&function, false)
            .filter(|artifact| artifact.pure_constructor)
    })?
}

fn try_fast_construct(
    activation: *mut Activation,
    ctx: &mut Context,
    frame: &SavedFrame,
    callee_val: &JsValue,
    argc: usize,
    result: *mut Value,
) -> Option<BoundaryStatus> {
    let callee_obj = callee_val.as_object_borrowed()?;
    if !OrdinaryFunction::is_function_object(&callee_obj) {
        return None;
    }
    // SAFETY: `activation` stays live and pinned for this call. While
    // `with_roots(&(*activation).objects, ...)` holds a shared reference to
    // `objects`, only disjoint fields or interior-mutable `Cell`s are touched.
    let (native_depth, max_depth, stack_floor) = unsafe {
        let native_depth = (*activation)
            .active_frame
            .as_ref()
            .map_or(1, |af| af.depth + 1);
        (
            native_depth,
            (*activation).max_depth,
            (*activation).stack_floor,
        )
    };
    let marker = 0_u8;
    if native_depth >= max_depth || (&raw const marker as usize) < stack_floor {
        return None;
    }
    let caller_fn = unsafe { &*frame.function };
    let pc = frame.pc as u32;

    #[cfg(not(feature = "trace"))]
    let apply_forward = {
        // SAFETY: `OrdinaryFunction::is_function_object` verified the concrete
        // type, `callee_val` keeps the object alive, and no JS runs here.
        let ordinary = unsafe { callee_obj.downcast_ref_unguarded::<OrdinaryFunction>() }?;
        let code = ordinary.compiled_code_gc()?;
        (!code.is_derived_constructor())
            .then(|| {
                code.bytecode
                    .receiver_apply_forward()
                    .map(|forward| (code, forward))
            })
            .flatten()
    };

    #[cfg(feature = "trace")]
    let apply_forward: Option<(Gc<CodeBlock>, ())> = None;

    let (this_val, target_val, ctor_artifact, returns_result) =
        if let Some((wrapper_code, forward)) = apply_forward {
            #[cfg(not(feature = "trace"))]
            {
                let this_obj = try_construct_ordinary_receiver(&callee_obj, ctx)?;
                let target_val =
                    read_data_through_chain(&this_obj, &wrapper_code.ic[forward.target_ic])?;
                let target_obj = target_val.as_object_borrowed()?;
                let apply_val =
                    read_data_through_chain(&target_obj, &wrapper_code.ic[forward.apply_ic])?;
                let apply_obj = apply_val.as_object_borrowed()?;
                if !BuiltInFunctionObject::is_apply(&apply_obj) {
                    return None;
                }
                if let Some(target_key) = Key::from_value(&target_val, argc) {
                    with_native_backend(ctx, |_, backend| {
                        if let Some(tier) = backend.optimizing.as_mut() {
                            tier.record_construct_feedback(
                                &caller_fn.realm,
                                caller_fn.key,
                                caller_fn.code().debug_id,
                                pc,
                                ConstructTarget::ApplyForward {
                                    wrapper: callee_obj.clone(),
                                    wrapper_code: wrapper_code.clone(),
                                    forward,
                                    target_key,
                                },
                                &target_val,
                            );
                        }
                    });
                }
                let artifact =
                    resolve_pure_constructor_artifact(ctx, caller_fn, &target_val, argc)?;
                (
                    JsValue::from(this_obj),
                    target_val,
                    artifact,
                    forward.returns_result,
                )
            }
            #[cfg(feature = "trace")]
            {
                let _ = (wrapper_code, forward);
                unreachable!()
            }
        } else {
            if let Some(target_key) = Key::from_value(callee_val, argc) {
                with_native_backend(ctx, |_, backend| {
                    if let Some(tier) = backend.optimizing.as_mut() {
                        tier.record_construct_feedback(
                            &caller_fn.realm,
                            caller_fn.key,
                            caller_fn.code().debug_id,
                            pc,
                            ConstructTarget::Direct { key: target_key },
                            callee_val,
                        );
                    }
                });
            }
            let artifact = resolve_pure_constructor_artifact(ctx, caller_fn, callee_val, argc)?;
            let this_obj = try_construct_ordinary_receiver(&callee_obj, ctx)?;
            (JsValue::from(this_obj), callee_val.clone(), artifact, true)
        };

    let mut inputs = [Value::undefined(); MAX_ARGUMENTS + 2];
    inputs[0] = Value::borrowed(&this_val);
    inputs[1] = Value::borrowed(&target_val);
    let caller_registers = caller_fn.code().register_count as usize;
    let arg_start = caller_registers + frame.operands - argc;
    for (index, slot) in inputs.iter_mut().skip(2).take(argc).enumerate() {
        // SAFETY: the caller spilled all live operands up to `frame.operands`.
        *slot = unsafe { (*frame.state.add(arg_start + index)).assume_init() };
    }
    let object_base = unsafe { (*activation).objects.len.get() };
    let root_base = unsafe { (*activation).roots.len.get() };
    let exit_base = unsafe { (*activation).exit_frames.len() };
    let saved_call_exit = unsafe { (*activation).call_exit.take() };
    let mut ctor_result = Value::undefined();
    let completed = (ctor_artifact.entry)(
        activation,
        inputs.as_ptr(),
        inputs[0].bits,
        inputs[2].bits,
        inputs[3].bits,
        &raw mut ctor_result,
        native_depth + 1,
    );
    let samples = ctor_artifact.samples.get().saturating_add(1);
    ctor_artifact.samples.set(samples);
    if completed == 0 {
        unsafe {
            (*activation).objects.len.set(object_base);
            (*activation).roots.truncate(root_base);
            (*activation).exit_frames.truncate(exit_base);
            (*activation)
                .construct_exit_indices
                .retain(|&idx| idx < exit_base);
            (*activation).call_exit = saved_call_exit;
        }
        let exits = ctor_artifact.sampled_exits.get().saturating_add(1);
        ctor_artifact.sampled_exits.set(exits);
        let misses = ctor_artifact.misses.get().saturating_add(1);
        ctor_artifact.misses.set(misses);
        if misses >= 8 || (exits >= 8 && exits.saturating_mul(16) > samples) {
            ctor_artifact.disable();
        }
        return None;
    }
    ctor_artifact.misses.set(0);
    // SAFETY: `ctor_result` was initialized by the constructor artifact while
    // `inputs` and the activation roots remain live.
    let constructed = if returns_result {
        let returned = unsafe { ctor_result.clone_value() };
        if returned.is_object() {
            returned
        } else {
            this_val
        }
    } else {
        this_val
    };
    let owner = unsafe {
        (*activation).objects.len.set(object_base);
        (*activation).roots.truncate(root_base);
        (*activation).call_exit = saved_call_exit;
        (*activation).roots.push(constructed)
    };
    debug_assert!(!owner.is_null());
    // SAFETY: the caller reserved the result slot and the activation keeps its
    // owning value live across later allocations.
    unsafe { result.write(Value::borrowed(&*owner)) };
    if let Some(profile) = unsafe { (*activation).profile.as_ref() } {
        profile
            .constructor_calls
            .set(profile.constructor_calls.get() + 1);
    }
    Some(BoundaryStatus::Returned)
}

fn resolve_fast_call_artifact(
    ctx: &mut Context,
    caller_fn: &Function,
    callee_val: &JsValue,
    key: Key,
    this_is_object_for_fn_call: Option<bool>,
) -> Option<Gc<Artifact>> {
    let callee_obj = callee_val.as_object_borrowed()?;
    if !OrdinaryFunction::is_function_object(&callee_obj) {
        return None;
    }
    {
        #[cfg(not(feature = "trace"))]
        // SAFETY: `OrdinaryFunction::is_function_object` verified the concrete
        // type, `callee_val` keeps the object alive, and no JS runs here.
        let ordinary = unsafe { callee_obj.downcast_ref_unguarded::<OrdinaryFunction>() }?;
        #[cfg(feature = "trace")]
        let ordinary = callee_obj.downcast_ref::<OrdinaryFunction>()?;
        let code = ordinary.compiled_codeblock()?;
        if !code.is_ordinary() || code.is_class_constructor() {
            return None;
        }
        if let Some(this_is_object) = this_is_object_for_fn_call
            && !code.strict()
            && !this_is_object
        {
            return None;
        }
    }
    with_native_backend(ctx, |_, backend| {
        let tier = backend.optimizing.as_mut()?;
        let candidate = Tier::remember_function(
            &mut tier.functions,
            &mut tier.stats,
            &mut tier.max_frame_stack,
            tier.threshold,
            &caller_fn.realm,
            key,
            callee_val,
        )?;
        if !candidate
            .function
            .same_origin(&caller_fn.realm, caller_fn.runnable.as_ref())
        {
            return None;
        }
        if let Some(artifact) = &candidate.artifact {
            if artifact.enabled.get() != 0 {
                return Some(Gc::clone(artifact));
            }
            if !artifact.retry.get() {
                return None;
            }
        }
        if candidate.versions >= candidate.version_limit() {
            return None;
        }
        candidate.calls = candidate.calls.saturating_add(1);
        if candidate.calls != candidate.next_compile
            || tier.work >= MAX_WORK
            || tier.code_bytes >= MAX_CODE_BYTES
        {
            return None;
        }
        if candidate.calls == tier.threshold {
            tier.stats.hot += 1;
            tier.stats.hot_small += u64::from(candidate.function.plan.inlineable());
        }
        candidate.next_compile = candidate.next_compile.saturating_mul(2);
        let function = Gc::clone(&candidate.function);
        tier.compile(&function, false)
    })?
}

fn try_fast_call(
    activation: *mut Activation,
    ctx: &mut Context,
    frame: &SavedFrame,
    callee_val: &JsValue,
    argc: usize,
    result: *mut Value,
) -> Option<BoundaryStatus> {
    let caller_fn = unsafe { &*frame.function };
    let caller_registers = caller_fn.code().register_count as usize;
    let first = caller_registers + frame.operands - argc - 2;

    let is_fn_call = callee_val
        .as_object_borrowed()
        .is_some_and(|obj| BuiltInFunctionObject::is_call(&obj));

    let mut inputs = [Value::undefined(); MAX_ARGUMENTS + 2];
    let (target_val, call_argc, this_is_object_for_fn_call) = if is_fn_call {
        let call_argc = argc.saturating_sub(1);
        if call_argc > MAX_ARGUMENTS {
            return None;
        }
        // SAFETY: the caller spilled all live operands up to `frame.operands`.
        let target_slot = unsafe { (*frame.state.add(first)).assume_init() };
        let target_val = unsafe { target_slot.owner.as_ref() }?;
        inputs[0] = if argc >= 1 {
            unsafe { (*frame.state.add(first + 2)).assume_init() }
        } else {
            Value::undefined()
        };
        inputs[1] = target_slot;
        for index in 0..call_argc {
            inputs[2 + index] = unsafe { (*frame.state.add(first + 3 + index)).assume_init() };
        }
        let this_is_object =
            (inputs[0].bits & JsValue::JIT_KIND_MASK) == JsValue::JIT_FIRST_POINTER_TAG;
        (target_val, call_argc, Some(this_is_object))
    } else {
        if argc > MAX_ARGUMENTS {
            return None;
        }
        for (index, slot) in inputs.iter_mut().take(argc + 2).enumerate() {
            // SAFETY: the caller spilled all live operands up to `frame.operands`.
            *slot = unsafe { (*frame.state.add(first + index)).assume_init() };
        }
        (callee_val, argc, None)
    };

    let key = Key::from_value(target_val, call_argc)?;
    // SAFETY: `activation` stays live and pinned for this call. While
    // `with_roots(&(*activation).objects, ...)` holds a shared reference to
    // `objects`, only disjoint fields or interior-mutable `Cell`s are touched.
    let (native_depth, max_depth, stack_floor) = unsafe {
        let native_depth = (*activation)
            .active_frame
            .as_ref()
            .map_or(1, |af| af.depth + 1);
        (
            native_depth,
            (*activation).max_depth,
            (*activation).stack_floor,
        )
    };
    let marker = 0_u8;
    if native_depth >= max_depth || (&raw const marker as usize) < stack_floor {
        return None;
    }
    let callee_artifact =
        resolve_fast_call_artifact(ctx, caller_fn, target_val, key, this_is_object_for_fn_call)?;
    if native_depth.saturating_add(callee_artifact.depth) > max_depth {
        return None;
    }

    let may_materialize = callee_artifact.may_materialize();
    let prev_active = unsafe { (*activation).active_frame };
    let (_, next_pc) = caller_fn.code().bytecode.next_instruction(frame.pc);
    let active = ActiveFrame {
        parent: prev_active,
        function: frame.function,
        inputs: frame.inputs,
        pc: next_pc,
        depth: native_depth,
        loop_iterations: frame.loop_iterations,
    };
    if may_materialize {
        let boundary = unsafe { (*activation).boundary.as_mut() }.expect("materializing entry");
        if boundary.caller.is_some() {
            boundary.remove_frame(ctx);
        }
        unsafe { (*activation).active_frame = &raw const active };
    }

    let object_base = unsafe { (*activation).objects.len.get() };
    let root_base = unsafe { (*activation).roots.len.get() };
    let mut callee_result = Value::undefined();
    let completed = (callee_artifact.entry)(
        activation,
        inputs.as_ptr(),
        inputs[0].bits,
        inputs[2].bits,
        inputs[3].bits,
        &raw mut callee_result,
        native_depth + 1,
    );

    if may_materialize {
        unsafe { (*activation).active_frame = prev_active };
    }

    if completed == 0 {
        let boundary = unsafe { (*activation).boundary.as_mut() }.expect("materializing entry");
        if may_materialize {
            if boundary.outcome.is_some() && !boundary.resumed_nested {
                return Some(BoundaryStatus::Unwound);
            }
            if boundary.resumed_nested {
                return Some(BoundaryStatus::CalleeExit);
            }
        }
        if unsafe { (*activation).preempted } {
            return Some(BoundaryStatus::CalleeExit);
        }
        // Callee hit a guard exit or CallExit: record feedback against the
        // callee (never the caller!), finish the callee in the interpreter,
        // and return its value so the caller continues running natively.
        let call_exit = unsafe { (*activation).call_exit.take() };
        let exit_frames = std::mem::take(unsafe { &mut (*activation).exit_frames });
        let construct_indices =
            std::mem::take(unsafe { &mut (*activation).construct_exit_indices });
        with_native_backend(ctx, |_, backend| {
            if let Some(tier) = &mut backend.optimizing {
                tier.record_fast_exit(key, &callee_artifact, call_exit);
            }
        });
        if exit_frames.is_empty() {
            unsafe {
                (*activation).objects.len.set(object_base);
                (*activation).roots.truncate(root_base);
            }
            return None;
        }
        install_boundary_caller(ctx, unsafe { &*activation }, boundary, frame);
        let limits = ctx.runtime_limits();
        let depth = ctx.vm.frames.len();
        let caller_code = caller_fn.code();
        let caller_code_id = caller_code.debug_id;
        let pc = frame.pc as u32;
        let next = next_pc as u32;
        for _ in 0..(argc + 2) {
            drop(ctx.vm.stack.pop());
        }
        ctx.vm.frame_mut().pc = next;
        for (orig_idx, exit_frame) in exit_frames.into_iter().enumerate().rev() {
            exit_frame.restore(ctx, false, construct_indices.contains(&orig_idx));
        }
        let exec_result = ctx.run_interpreter_until_frame_depth(depth);
        let status = ctx.jit_call_result(depth, caller_code_id, pc, next, exec_result);
        if status > u64::from(u32::MAX) {
            boundary.outcome = Some(Outcome::Status(status));
            return Some(BoundaryStatus::Unwound);
        }
        let current = ctx.runtime_limits();
        if ctx.requires_exact_instruction_budget()
            || current.loop_iteration_limit() != u64::MAX
            || current.stack_size_limit() != limits.stack_size_limit()
            || current.recursion_limit() != limits.recursion_limit()
            || current.host_frame_cost() != limits.host_frame_cost()
            || (ctx.preemption_countdown <= 0 && ctx.check_jit_preemption().is_err())
        {
            boundary.outcome = Some(Outcome::Exit);
            return Some(BoundaryStatus::Resume);
        }
        let value = ctx.vm.stack.pop();
        if boundary.retain_frame
            && boundary
                .caller
                .as_ref()
                .is_none_or(|caller| caller.extra_frames == 0)
        {
            let vm_frame = ctx.vm.frames.last_mut().expect("materialized caller");
            vm_frame.clear_binding_stack();
            let vm_frame = ctx.vm.frames.last().expect("materialized caller");
            ctx.vm.stack.truncate_to_operands(vm_frame);
        } else {
            boundary.remove_frame(ctx);
        }
        unsafe {
            (*activation).objects.len.set(object_base);
            (*activation).roots.truncate(root_base);
        }
        let bits = value.jit_bits();
        if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
            let owner = unsafe { (*activation).roots.push(value) };
            debug_assert!(!owner.is_null());
            unsafe { result.write(Value::borrowed(&*owner)) };
        } else {
            unsafe {
                result.write(Value {
                    bits,
                    owner: ptr::null(),
                });
            }
        }
        return Some(BoundaryStatus::Returned);
    }
    callee_artifact
        .samples
        .set(callee_artifact.samples.get().saturating_add(1));
    callee_artifact.misses.set(0);
    // SAFETY: `callee_result` was initialized by the callee artifact while
    // `inputs` and the activation roots remain live.
    let returned = unsafe { callee_result.clone_value() };
    unsafe {
        (*activation).objects.len.set(object_base);
        (*activation).roots.truncate(root_base);
    }
    let bits = returned.jit_bits();
    if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
        let owner = unsafe { (*activation).roots.push(returned) };
        debug_assert!(!owner.is_null());
        unsafe { result.write(Value::borrowed(&*owner)) };
    } else {
        unsafe {
            result.write(Value {
                bits,
                owner: ptr::null(),
            });
        }
    }
    if let Some(profile) = unsafe { (*activation).profile.as_ref() } {
        profile.direct.set(profile.direct.get() + 1);
    }
    Some(BoundaryStatus::Returned)
}

fn install_boundary_caller(
    ctx: &mut Context,
    activation: &Activation,
    boundary: &mut Boundary,
    frame: &SavedFrame,
) {
    if boundary.caller.is_some() && !activation.active_frame.is_null() {
        boundary.remove_frame(ctx);
    }
    if boundary.caller.is_some() {
        unsafe { frame.install_operands(ctx) };
    } else {
        let caller_pc = ctx.vm.frame().pc;
        let caller_result = ctx.vm.take_return_value();
        ctx.vm.frame_mut().pc = boundary.continuation;
        if activation.active_frame.is_null() {
            let record = unsafe { frame.install_boundary(ctx) };
            boundary.caller = Some(BoundaryCaller {
                record,
                pc: caller_pc,
                result: caller_result,
                extra_frames: 0,
            });
        } else {
            let mut ancestors = Vec::new();
            let mut cursor = activation.active_frame;
            while let Some(active) = unsafe { cursor.as_ref() } {
                ancestors.push(active);
                cursor = active.parent;
            }
            ancestors.reverse();
            let record = unsafe { ancestors[0].install_boundary(ctx, true) }
                .expect("outermost native call record");
            for active in &ancestors[1..] {
                unsafe { active.install_boundary(ctx, false) };
            }
            unsafe { frame.install_nested_boundary(ctx) };
            boundary.caller = Some(BoundaryCaller {
                record,
                pc: caller_pc,
                result: caller_result,
                extra_frames: ancestors.len(),
            });
        }
    }
}

extern "C" fn call_boundary<const CONSTRUCT: bool>(
    activation: *mut Activation,
    frame: *const SavedFrame,
    callee: *const JsValue,
    argc: usize,
    result: *mut Value,
) -> BoundaryStatus {
    // SAFETY: the call's typed owner and spill record stay valid until the
    // generated frame returns. Only disjoint fields are mutated via `activation`.
    let activation_ptr = activation;
    let activation = unsafe { &*activation_ptr };
    if activation.roots.len.get() == MAX_ROOTS
        || (CONSTRUCT
            && !unsafe { callee.as_ref() }
                .and_then(JsValue::as_object_borrowed)
                .is_some_and(|object| {
                    object.is_constructor() && !object.is::<crate::builtins::Proxy>()
                }))
    {
        return BoundaryStatus::Miss;
    }
    // SAFETY: only materializing entry code calls this helper. Its record
    // remains at a fixed address until generated code returns.
    let boundary = unsafe { activation.boundary.as_mut() }.expect("materializing entry");
    // SAFETY: only an entry with the scheduler's context may materialize a
    // frame. The bridge has released its backend borrow before calling it.
    let ctx = unsafe { &mut *boundary.context };
    let frame = unsafe { &*frame };
    let pc = frame.pc as u32;
    let opcode = if CONSTRUCT { Opcode::New } else { Opcode::Call };
    with_roots(&activation.objects, || {
        if let Some(callee_val) = unsafe { callee.as_ref() } {
            let fast = if CONSTRUCT {
                try_fast_construct(activation_ptr, ctx, frame, callee_val, argc, result)
            } else {
                try_fast_call(activation_ptr, ctx, frame, callee_val, argc, result)
            };
            if let Some(status) = fast {
                return status;
            }
        }
        install_boundary_caller(ctx, activation, boundary, frame);
        if let Some(callee) = unsafe { callee.as_ref() } {
            debug_assert_eq!(
                ctx.vm
                    .stack
                    .calling_convention_get_function(argc)
                    .jit_bits(),
                callee.jit_bits()
            );
        }
        let limits = ctx.runtime_limits();
        let status = if CONSTRUCT {
            ctx.jit_execute_operation::<false>(pc, opcode, OPCODE_HANDLERS[opcode as usize])
        } else {
            let code = unsafe { &*frame.function }.code();
            let (_, next) = code.bytecode.next_instruction(pc as usize);
            try_call(ctx, argc, pc, next as u32).unwrap_or_else(|| {
                ctx.jit_execute_operation::<false>(pc, opcode, OPCODE_HANDLERS[opcode as usize])
            })
        };
        if status > u64::from(u32::MAX) {
            boundary.outcome = Some(Outcome::Status(status));
            return BoundaryStatus::Unwound;
        }
        let current = ctx.runtime_limits();
        if ctx.requires_exact_instruction_budget()
            || current.loop_iteration_limit() != u64::MAX
            || current.stack_size_limit() != limits.stack_size_limit()
            || current.recursion_limit() != limits.recursion_limit()
            || current.host_frame_cost() != limits.host_frame_cost()
            || (ctx.preemption_countdown <= 0 && ctx.check_jit_preemption().is_err())
        {
            boundary.outcome = Some(Outcome::Exit);
            return BoundaryStatus::Resume;
        }
        let value = ctx.vm.stack.pop();
        if boundary.retain_frame
            && boundary
                .caller
                .as_ref()
                .is_none_or(|caller| caller.extra_frames == 0)
        {
            let frame = ctx.vm.frames.last_mut().expect("materialized caller");
            frame.clear_binding_stack();
            let frame = ctx.vm.frames.last().expect("materialized caller");
            ctx.vm.stack.truncate_to_operands(frame);
        } else {
            boundary.remove_frame(ctx);
        }
        let owner = activation.roots.push(value);
        debug_assert!(!owner.is_null());
        // SAFETY: the caller reserved the result slot and the activation
        // keeps its owning value live across later allocations.
        unsafe { result.write(Value::borrowed(&*owner)) };
        if let Some(profile) = unsafe { activation.profile.as_ref() } {
            profile
                .materialized_calls
                .set(profile.materialized_calls.get() + 1);
            if CONSTRUCT {
                profile
                    .constructor_calls
                    .set(profile.constructor_calls.get() + 1);
            }
        }
        BoundaryStatus::Returned
    })
}

extern "C" fn restore_boundary_registers(activation: *mut Activation, frame: *const SavedFrame) {
    // SAFETY: the Resume status leaves the frame at the continuation of
    // the committed call. The emitted snapshot supplies its live registers.
    unsafe {
        let activation = &mut *activation;
        let boundary = activation.boundary.as_mut().expect("materialized caller");
        let ctx = &mut *boundary.context;
        let frame = &*frame;
        if boundary
            .caller
            .as_ref()
            .is_some_and(|caller| caller.extra_frames > 0)
        {
            let function = &*frame.function;
            let argc = function.key.arguments;
            let inputs = std::slice::from_raw_parts(frame.inputs, argc + 2);
            let registers = function.code().register_count as usize;
            let vm_frame = ctx.vm.frame();
            let operands = ctx.vm.stack.frame_operands(vm_frame).to_vec();
            let bindings = vm_frame.binding_stack().iter().cloned().collect();
            let pc = vm_frame.pc;
            let loop_iterations = vm_frame.loop_iteration_count;
            let accumulator = ctx.vm.take_return_value();
            let snapshot = Snapshot {
                inputs: inputs.iter().map(|value| value.clone_value()).collect(),
                registers: (0..registers).map(|index| frame.register(index)).collect(),
                operands,
                bindings,
                accumulator,
                loop_iterations,
                pc,
            };
            activation.exit_frames.push(snapshot);
            boundary.remove_frame(ctx);
            boundary.outcome = None;
            boundary.resumed_nested = true;
            return;
        }
        let mut live = frame.live_registers;
        while live != 0 {
            let index = live.trailing_zeros() as usize;
            ctx.vm.set_register(index, frame.register(index));
            live &= live - 1;
        }
    }
}

#[derive(Default)]
struct Profile {
    inlined: Cell<u64>,
    direct: Cell<u64>,
    inline_exits: Cell<u64>,
    boundaries: Cell<u64>,
    native_boundaries: Cell<u64>,
    polymorphic: Cell<u64>,
    inherited_loads: Cell<u64>,
    own_layout_loads: Cell<u64>,
    captured_loads: Cell<u64>,
    shape_dispatches: Cell<u64>,
    global_loads: Cell<u64>,
    own_writes: Cell<u64>,
    constructor_calls: Cell<u64>,
    materialized_calls: Cell<u64>,
    borrowed_objects: Cell<u64>,
}

extern "C" fn profile_event(activation: *mut Activation, event: u8) {
    // SAFETY: the profiling backend and activation remain live.
    let profile = unsafe { &*(*activation).profile };
    let counter = match event {
        0 => &profile.inlined,
        1 => &profile.direct,
        3 => &profile.inline_exits,
        4 => &profile.polymorphic,
        5 => &profile.borrowed_objects,
        6 => &profile.inherited_loads,
        7 => &profile.shape_dispatches,
        8 => &profile.global_loads,
        9 => &profile.own_writes,
        10 => &profile.own_layout_loads,
        11 => &profile.captured_loads,
        12 => &profile.constructor_calls,
        _ => unreachable!("optimizer profiling event"),
    };
    counter.set(counter.get().saturating_add(1));
}

extern "C" fn profile_boundary(activation: *mut Activation, callee: *const JsValue) {
    // SAFETY: profiling code passes its live activation and callee owner.
    let profile = unsafe { &*(*activation).profile };
    profile
        .boundaries
        .set(profile.boundaries.get().saturating_add(1));
    if unsafe { callee.as_ref() }
        .and_then(JsValue::as_object_borrowed)
        .is_some_and(|object| object.is::<NativeFunctionObject>())
    {
        profile
            .native_boundaries
            .set(profile.native_boundaries.get().saturating_add(1));
    }
}

#[cfg(test)]
extern "C" fn collect_at_call(activation: *mut Activation, _: u8) {
    // SAFETY: generated code lends the activation for this pure GC poll.
    let activation = unsafe { &*activation };
    if activation.collect {
        with_roots(&activation.objects, boa_gc::force_collect);
    }
}

#[derive(Trace, Finalize)]
struct Candidate {
    function: Gc<Function>,
    #[unsafe_ignore_trace]
    target: Rc<NativeTarget>,
    calls: u32,
    next_compile: u32,
    versions: u8,
    dependency_refresh: bool,
    feedback_refreshes: u8,
    loop_refresh: bool,
    loop_attempted: bool,
    artifact: Option<Gc<Artifact>>,
}

impl Candidate {
    fn version_limit(&self) -> u8 {
        MAX_VERSIONS
            + self
                .feedback_refreshes
                .max(u8::from(self.dependency_refresh))
    }

    fn allow_feedback_refresh(&mut self) {
        let needed = self.versions.saturating_add(1).saturating_sub(MAX_VERSIONS);
        self.feedback_refreshes = self
            .feedback_refreshes
            .max(needed)
            .min(MAX_FEEDBACK_REFRESHES);
    }
}

enum Feedback {
    Targets(ArrayVec<Key, 8>),
    Full,
}

#[derive(Clone, Trace, Finalize)]
enum ConstructTarget {
    Direct {
        #[unsafe_ignore_trace]
        key: Key,
    },
    #[cfg(not(feature = "trace"))]
    ApplyForward {
        wrapper: JsObject,
        wrapper_code: Gc<CodeBlock>,
        #[unsafe_ignore_trace]
        forward: ReceiverApplyForward,
        #[unsafe_ignore_trace]
        target_key: Key,
    },
    Array {
        callee: JsObject,
        #[unsafe_ignore_trace]
        argc: usize,
    },
}

impl ConstructTarget {
    const fn target_key(&self) -> Option<Key> {
        match self {
            Self::Direct { key } => Some(*key),
            #[cfg(not(feature = "trace"))]
            Self::ApplyForward { target_key, .. } => Some(*target_key),
            Self::Array { .. } => None,
        }
    }

    fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Direct { key: a }, Self::Direct { key: b }) => a == b,
            #[cfg(not(feature = "trace"))]
            (
                Self::ApplyForward {
                    wrapper: wa,
                    target_key: ka,
                    ..
                },
                Self::ApplyForward {
                    wrapper: wb,
                    target_key: kb,
                    ..
                },
            ) => JsObject::equals(wa, wb) && ka == kb,
            (
                Self::Array {
                    callee: a,
                    argc: argc_a,
                },
                Self::Array {
                    callee: b,
                    argc: argc_b,
                },
            ) => argc_a == argc_b && JsObject::equals(a, b),
            _ => false,
        }
    }

    fn matches_callee(&self, callee_val: &JsValue, argc: usize) -> bool {
        match self {
            Self::Direct { key } => Key::from_value(callee_val, argc) == Some(*key),
            #[cfg(not(feature = "trace"))]
            Self::ApplyForward {
                wrapper,
                target_key,
                ..
            } => {
                target_key.arguments == argc
                    && callee_val
                        .as_object_borrowed()
                        .is_some_and(|obj| JsObject::equals(wrapper, &obj))
            }
            Self::Array {
                callee,
                argc: target_argc,
            } => {
                *target_argc == argc
                    && callee_val
                        .as_object_borrowed()
                        .is_some_and(|obj| JsObject::equals(callee, &obj))
            }
        }
    }
}

#[derive(Trace, Finalize)]
enum ConstructFeedback {
    Target(ConstructTarget),
    Polymorphic,
}

#[cfg(not(feature = "trace"))]
fn lookup_ordinary_data_property(object: &JsObject, name: &JsString) -> Option<JsValue> {
    let key: PropertyKey = name.clone().into();
    let mut cursor = Some(object.clone());
    for _ in 0..16 {
        let current = cursor?;
        if !current.uses_ordinary_named_reads() {
            return None;
        }
        let borrowed = current.try_borrow().ok()?;
        if let Some(slot) = borrowed.shape().lookup(&key) {
            if slot.attributes.is_accessor_descriptor() {
                return None;
            }
            return borrowed
                .properties()
                .storage
                .get(slot.index as usize)
                .cloned();
        }
        cursor = borrowed.shape().prototype();
    }
    None
}

pub(in crate::jit) struct Tier {
    module: ManuallyDrop<JitModule>,
    functions: FxHashMap<Key, Option<Candidate>>,
    sites: FxHashMap<(u64, u32), Feedback>,
    construct_sites: FxHashMap<(u64, u32), ConstructFeedback>,
    /// The built-in function that a call site called when its optimized
    /// version left. The next version replaces the call.
    intrinsics: FxHashMap<(u64, u32), (JsValue, graph::Intrinsic)>,
    /// `Function.prototype.call` sites with their observed built-in `.call`
    /// function identity and target JS function feedback.
    fn_call_sites: FxHashMap<(u64, u32), (JsValue, Feedback)>,
    /// Call sites that exited on a callee that cannot be compiled natively
    /// (built-ins, ineligible JS functions, retired targets, or polymorphic
    /// sites) and should fall back through `call_boundary` instead of deopting.
    boundary_calls: FxHashSet<(u64, u32)>,
    hot_loops: FxHashSet<u64>,
    loop_heat: FxHashMap<u64, (u32, u64)>,
    max_frame_stack: usize,
    work: usize,
    code_bytes: usize,
    serial: usize,
    threshold: u32,
    profile: Option<Box<Profile>>,
    /// The strings that `typeof` gives, in the order of `graph::TYPE_NAMES`.
    type_names: Box<[JsValue; graph::TYPE_NAMES.len()]>,
    stats: OptimizingStats,
    pub(super) loops: loops::Loops,
    #[cfg(test)]
    collect: bool,
}

impl Finalize for Tier {}

// SAFETY: `Tier` traces every GC-managed handle it owns (`functions`,
// `construct_sites`, `intrinsics`, `fn_call_sites`, `type_names`). All other
// fields hold either raw numeric keys/metadata, Cranelift code memory, or
// non-GC profile/loop data.
unsafe impl Trace for Tier {
    boa_gc::custom_trace!(this, mark, {
        for candidate in this.functions.values() {
            mark(candidate);
        }
        for feedback in this.construct_sites.values() {
            mark(feedback);
        }
        for (callee, _) in this.intrinsics.values() {
            mark(callee);
        }
        for (fn_call, _) in this.fn_call_sites.values() {
            mark(fn_call);
        }
        for value in &*this.type_names {
            mark(value);
        }
        mark(&this.loops);
    });
}

impl Drop for Tier {
    fn drop(&mut self) {
        // SAFETY: entries run synchronously under the backend borrow. No
        // pointer from this module is reachable after the backend is dropped.
        unsafe { ManuallyDrop::take(&mut self.module).free_memory() };
    }
}

impl Tier {
    pub(in crate::jit) fn from_env() -> Option<Box<Self>> {
        if cfg!(feature = "trace") {
            return None;
        }
        match std::env::var("BOA_JIT_OPTIMIZING").as_deref() {
            Ok("1") | Err(std::env::VarError::NotPresent) => Self::new(256, false),
            Ok("force") => Self::new(2, false),
            Ok("profile") => Self::new(256, true),
            _ => None,
        }
    }

    pub(in crate::jit) fn new(threshold: u32, profile: bool) -> Option<Box<Self>> {
        let module = JitBackend::make_module(cranelift_native::builder())?;
        Some(Box::new(Self {
            module: ManuallyDrop::new(module),
            functions: FxHashMap::default(),
            sites: FxHashMap::default(),
            fn_call_sites: FxHashMap::default(),
            construct_sites: FxHashMap::default(),
            intrinsics: FxHashMap::default(),
            boundary_calls: FxHashSet::default(),
            hot_loops: FxHashSet::default(),
            loop_heat: FxHashMap::default(),
            max_frame_stack: 1,
            work: 0,
            code_bytes: 0,
            serial: 0,
            threshold,
            profile: profile.then(Box::default),
            type_names: Box::new(graph::TYPE_NAMES.map(|name| JsValue::from(JsString::from(name)))),
            stats: OptimizingStats::default(),
            loops: loops::Loops::new(threshold),
            #[cfg(test)]
            collect: false,
        }))
    }

    pub(in crate::jit) const fn stats(&self) -> OptimizingStats {
        let mut stats = self.stats;
        stats.code_bytes = self.code_bytes;
        if let Some(profile) = &self.profile {
            stats.inlined = profile.inlined.get();
            stats.direct = profile.direct.get();
            stats.inline_exits = profile.inline_exits.get();
            stats.boundaries = profile.boundaries.get();
            stats.native_boundaries = profile.native_boundaries.get();
            stats.polymorphic = profile.polymorphic.get();
            stats.inherited_loads = profile.inherited_loads.get();
            stats.own_layout_loads = profile.own_layout_loads.get();
            stats.captured_loads = profile.captured_loads.get();
            stats.shape_dispatches = profile.shape_dispatches.get();
            stats.global_loads = profile.global_loads.get();
            stats.own_writes = profile.own_writes.get();
            stats.constructor_calls = profile.constructor_calls.get();
            stats.materialized_calls = profile.materialized_calls.get();
            stats.borrowed_objects = profile.borrowed_objects.get();
        }
        stats
    }

    #[cfg(test)]
    pub(in crate::jit) const fn set_loop_threshold(&mut self, threshold: u32) {
        self.loops.threshold = threshold;
    }

    fn observe(
        sites: &mut FxHashMap<(u64, u32), Feedback>,
        caller: u64,
        pc: u32,
        key: Key,
    ) -> bool {
        if let Some(target) = sites.get_mut(&(caller, pc)) {
            if let Feedback::Targets(keys) = target
                && !keys.contains(&key)
            {
                if keys.try_push(key).is_ok() {
                    return true;
                }
                *target = Feedback::Full;
            }
        } else if sites.len() < MAX_SITES {
            let mut keys = ArrayVec::new();
            keys.push(key);
            sites.insert((caller, pc), Feedback::Targets(keys));
            return true;
        }
        false
    }

    fn observe_fn_call_site(
        sites: &mut FxHashMap<(u64, u32), (JsValue, Feedback)>,
        caller: u64,
        pc: u32,
        fn_call: &JsValue,
        key: Key,
    ) -> bool {
        if let Some((saved_fn_call, target)) = sites.get_mut(&(caller, pc)) {
            if saved_fn_call.jit_bits() != fn_call.jit_bits() {
                *target = Feedback::Full;
                return false;
            }
            if let Feedback::Targets(keys) = target
                && !keys.contains(&key)
            {
                if keys.try_push(key).is_ok() {
                    return true;
                }
                *target = Feedback::Full;
            }
        } else if sites.len() < MAX_SITES {
            let mut keys = ArrayVec::new();
            keys.push(key);
            sites.insert((caller, pc), (fn_call.clone(), Feedback::Targets(keys)));
            return true;
        }
        false
    }

    fn remember_function<'a>(
        functions: &'a mut FxHashMap<Key, Option<Candidate>>,
        stats: &mut OptimizingStats,
        max_frame_stack: &mut usize,
        threshold: u32,
        realm: &Realm,
        key: Key,
        value: &JsValue,
    ) -> Option<&'a mut Candidate> {
        let full = functions.len() >= MAX_FUNCTIONS;
        let entry = match functions.entry(key) {
            HashEntry::Occupied(entry) => return entry.into_mut().as_mut(),
            HashEntry::Vacant(entry) if !full && key.arguments <= MAX_ARGUMENTS => entry,
            HashEntry::Vacant(_) => return None,
        };
        let same_realm_and_compiled = {
            let object = value.as_object_borrowed()?;
            let ordinary = object.downcast_ref::<OrdinaryFunction>()?;
            *ordinary.realm() == *realm && ordinary.compiled_codeblock().is_some()
        };
        if !same_realm_and_compiled {
            return None;
        }
        let clock = CompileClock::start();
        let candidate = Function::new(key, value).map(|function| {
            *max_frame_stack = (*max_frame_stack).max(function.frame_stack());
            Candidate {
                function: Gc::new(function),
                target: Rc::new(NativeTarget::new()),
                calls: 0,
                next_compile: threshold,
                versions: 0,
                dependency_refresh: false,
                feedback_refreshes: 0,
                loop_refresh: false,
                loop_attempted: false,
                artifact: None,
            }
        });
        Self::record_compile_time(stats, clock);
        stats.inspected += 1;
        if let Some(candidate) = &candidate {
            stats.eligible += 1;
            stats.small += u64::from(candidate.function.plan.inlineable());
        }
        entry.insert(candidate).as_mut()
    }

    fn classify_construct_target(
        &mut self,
        caller_realm: &Realm,
        caller_runnable: Option<&ActiveRunnable>,
        callee_val: &JsValue,
        argc: usize,
    ) -> Option<ConstructTarget> {
        let callee_obj = callee_val.as_object_borrowed()?;
        if argc <= 1
            && JsObject::equals(
                &callee_obj,
                &caller_realm
                    .intrinsics()
                    .constructors()
                    .array()
                    .constructor(),
            )
        {
            return Some(ConstructTarget::Array {
                callee: callee_obj.clone(),
                argc,
            });
        }
        if !OrdinaryFunction::is_function_object(&callee_obj) || !callee_obj.is_constructor() {
            return None;
        }
        #[cfg(not(feature = "trace"))]
        let apply_forward = {
            // SAFETY: `OrdinaryFunction::is_function_object` verified the
            // concrete type, `callee_val` keeps the object alive, and no JS runs.
            let ordinary = unsafe { callee_obj.downcast_ref_unguarded::<OrdinaryFunction>() }?;
            if ordinary.realm() != caller_realm {
                return None;
            }
            let code = ordinary.compiled_code_gc()?;
            (!code.is_derived_constructor())
                .then(|| {
                    code.bytecode
                        .receiver_apply_forward()
                        .map(|forward| (code, forward))
                })
                .flatten()
        };
        #[cfg(feature = "trace")]
        let apply_forward: Option<(Gc<CodeBlock>, ())> = None;

        if let Some((wrapper_code, forward)) = apply_forward {
            #[cfg(not(feature = "trace"))]
            {
                let proto_obj = {
                    let borrowed = callee_obj.try_borrow().ok()?;
                    let slot = borrowed.shape().lookup(&PROTOTYPE.into())?;
                    if slot.attributes.is_accessor_descriptor() {
                        return None;
                    }
                    borrowed
                        .properties()
                        .storage
                        .get(slot.index as usize)?
                        .as_object()?
                };
                let target_val = lookup_ordinary_data_property(
                    &proto_obj,
                    &wrapper_code.ic[forward.target_ic].name,
                )?;
                let target_obj = target_val.as_object_borrowed()?;
                let apply_val = lookup_ordinary_data_property(
                    &target_obj,
                    &wrapper_code.ic[forward.apply_ic].name,
                )?;
                let apply_obj = apply_val.as_object_borrowed()?;
                if !BuiltInFunctionObject::is_apply(&apply_obj) {
                    return None;
                }
                let target_key = Key::from_value(&target_val, argc)?;
                let candidate = Self::remember_function(
                    &mut self.functions,
                    &mut self.stats,
                    &mut self.max_frame_stack,
                    self.threshold,
                    caller_realm,
                    target_key,
                    &target_val,
                )?;
                if !candidate.function.plan.is_pure_constructor_candidate()
                    || !candidate
                        .function
                        .same_origin(caller_realm, caller_runnable)
                {
                    return None;
                }
                return Some(ConstructTarget::ApplyForward {
                    wrapper: callee_obj.clone(),
                    wrapper_code,
                    forward,
                    target_key,
                });
            }
            #[cfg(feature = "trace")]
            {
                let _ = (wrapper_code, forward);
                unreachable!()
            }
        }

        let (is_derived, has_proto) = {
            #[cfg(not(feature = "trace"))]
            let ordinary = unsafe { callee_obj.downcast_ref_unguarded::<OrdinaryFunction>() }?;
            #[cfg(feature = "trace")]
            let ordinary = callee_obj.downcast_ref::<OrdinaryFunction>()?;
            let code = ordinary.compiled_codeblock()?;
            (code.is_derived_constructor(), code.has_prototype_property())
        };
        if is_derived || !has_proto {
            return None;
        }
        let key = Key::from_value(callee_val, argc)?;
        let candidate = Self::remember_function(
            &mut self.functions,
            &mut self.stats,
            &mut self.max_frame_stack,
            self.threshold,
            caller_realm,
            key,
            callee_val,
        )?;
        if !candidate
            .function
            .same_origin(caller_realm, caller_runnable)
        {
            return None;
        }
        Some(ConstructTarget::Direct { key })
    }

    fn observe_construct_site(
        construct_sites: &mut FxHashMap<(u64, u32), ConstructFeedback>,
        caller_code: u64,
        pc: u32,
        target: ConstructTarget,
    ) -> bool {
        if let Some(existing) = construct_sites.get_mut(&(caller_code, pc)) {
            if let ConstructFeedback::Target(current) = existing
                && !current.matches(&target)
            {
                *existing = ConstructFeedback::Polymorphic;
                return true;
            }
            return false;
        }
        if construct_sites.len() < MAX_SITES {
            construct_sites.insert((caller_code, pc), ConstructFeedback::Target(target));
            return true;
        }
        false
    }

    fn record_construct_feedback(
        &mut self,
        caller_realm: &Realm,
        caller_key: Key,
        caller_code: u64,
        pc: u32,
        target: ConstructTarget,
        target_val: &JsValue,
    ) {
        if let Some(target_key) = target.target_key()
            && Self::remember_function(
                &mut self.functions,
                &mut self.stats,
                &mut self.max_frame_stack,
                self.threshold,
                caller_realm,
                target_key,
                target_val,
            )
            .is_none()
        {
            return;
        }
        let changed =
            Self::observe_construct_site(&mut self.construct_sites, caller_code, pc, target);
        if !changed {
            return;
        }
        if let Some(Some(caller)) = self.functions.get_mut(&caller_key)
            && let Some(artifact) = &caller.artifact
            && artifact.may_materialize()
            && caller.versions < MAX_VERSIONS + MAX_FEEDBACK_REFRESHES
        {
            artifact.refresh_call_targets();
            caller.allow_feedback_refresh();
            if caller.loop_attempted {
                caller.loop_refresh = true;
            }
            caller.next_compile = caller.calls.saturating_add(1);
        }
    }

    fn has_boundary_call(&self, function: &Function) -> bool {
        let code_id = function.code().debug_id;
        for pc in function.plan.call_sites() {
            if self.boundary_calls.contains(&(code_id, pc))
                || matches!(self.sites.get(&(code_id, pc)), Some(Feedback::Full))
                || matches!(
                    self.fn_call_sites.get(&(code_id, pc)),
                    Some((_, Feedback::Full))
                )
            {
                return true;
            }
        }
        for (pc, _) in function.plan.construct_sites() {
            if self.boundary_calls.contains(&(code_id, pc))
                || matches!(
                    self.construct_sites.get(&(code_id, pc)),
                    Some(ConstructFeedback::Polymorphic)
                )
            {
                return true;
            }
        }
        false
    }

    fn can_inline_callee(&self, candidate: &Candidate) -> bool {
        candidate.function.plan.inlineable()
            && !self.has_unresolved_construct(&candidate.function)
            && !self.has_boundary_call(&candidate.function)
            && !candidate.target.materializes.get()
            && !candidate
                .artifact
                .as_ref()
                .is_some_and(|artifact| artifact.may_materialize())
    }

    fn has_unresolved_construct(&self, function: &Function) -> bool {
        if !function.plan.materializes {
            return false;
        }
        let code_id = function.code().debug_id;
        for (pc, argc) in function.plan.construct_sites() {
            let Some(ConstructFeedback::Target(target)) = self.construct_sites.get(&(code_id, pc))
            else {
                return true;
            };
            let Some(target_key) = target.target_key() else {
                if !matches!(target, ConstructTarget::Array { argc: a, .. } if *a == argc) {
                    return true;
                }
                continue;
            };
            if target_key.arguments != argc {
                return true;
            }
            let Some(Some(candidate)) = self.functions.get(&target_key) else {
                return true;
            };
            if !candidate
                .function
                .same_origin(&function.realm, function.runnable.as_ref())
            {
                return true;
            }
            match target {
                ConstructTarget::Direct { .. } => {
                    if !candidate.function.code().has_prototype_property() {
                        return true;
                    }
                    if !candidate.function.plan.is_pure_constructor_candidate()
                        && (self.has_boundary_call(&candidate.function)
                            || candidate.target.materializes.get()
                            || candidate
                                .artifact
                                .as_ref()
                                .is_some_and(|artifact| artifact.may_materialize()))
                    {
                        return true;
                    }
                }
                #[cfg(not(feature = "trace"))]
                ConstructTarget::ApplyForward { .. } => {
                    if !candidate.function.plan.is_pure_constructor_candidate() {
                        return true;
                    }
                }
                ConstructTarget::Array { .. } => unreachable!("handled above"),
            }
        }
        false
    }

    fn refresh_for_exit(
        &mut self,
        exit_caller: Key,
        entry: Key,
        artifact: &Artifact,
        from_loop: bool,
    ) -> bool {
        let in_entry = exit_caller == entry || artifact.dependencies.inlined_caller(exit_caller);
        let Some(Some(caller)) = self.functions.get(&exit_caller) else {
            return false;
        };
        if !in_entry && caller.artifact.is_none() {
            return false;
        }
        let Some(Some(owner)) = self.functions.get(&entry) else {
            return false;
        };
        let direct = !in_entry || artifact.dependencies.calls_target(&caller.target);
        let max_versions = MAX_VERSIONS + MAX_FEEDBACK_REFRESHES + u8::from(from_loop);
        if caller.versions >= max_versions {
            return false;
        }
        if in_entry && owner.versions >= max_versions {
            return false;
        }
        if let Some(previous) = &caller.artifact {
            previous.refresh_call_targets();
        }
        if in_entry {
            artifact.refresh_call_targets();
            if from_loop && let Some(Some(owner)) = self.functions.get_mut(&entry) {
                owner.loop_refresh = true;
            }
        }
        let warmup_calls = if in_entry { 8 } else { 2 };
        if let Some(Some(caller)) = self.functions.get_mut(&exit_caller) {
            caller.next_compile = caller.calls.saturating_add(warmup_calls);
            caller.allow_feedback_refresh();
            if direct {
                caller.dependency_refresh = true;
            }
        }
        if in_entry
            && exit_caller != entry
            && let Some(Some(owner)) = self.functions.get_mut(&entry)
        {
            owner.next_compile = owner.calls.saturating_add(warmup_calls);
            owner.allow_feedback_refresh();
            if direct {
                owner.dependency_refresh = true;
            }
        }
        true
    }

    fn observe_construct_exit(
        &mut self,
        exit: &CallExit,
        entry: Key,
        artifact: &Artifact,
        from_loop: bool,
    ) -> bool {
        let Some((caller_realm, caller_runnable)) = self
            .functions
            .get(&exit.caller)
            .and_then(Option::as_ref)
            .map(|c| (c.function.realm.clone(), c.function.runnable.clone()))
        else {
            return false;
        };
        let site = (exit.code, exit.pc);
        let changed = if let Some(target) = self.classify_construct_target(
            &caller_realm,
            caller_runnable.as_ref(),
            &exit.callee,
            exit.arguments,
        ) {
            Self::observe_construct_site(&mut self.construct_sites, exit.code, exit.pc, target)
        } else {
            if let Some(existing) = self.construct_sites.get_mut(&site)
                && let ConstructFeedback::Target(current) = existing
                && !current.matches_callee(&exit.callee, exit.arguments)
            {
                *existing = ConstructFeedback::Polymorphic;
            }
            return self.record_boundary_call(exit, entry, artifact, from_loop);
        };
        if matches!(
            self.construct_sites.get(&site),
            Some(ConstructFeedback::Polymorphic)
        ) {
            return self.record_boundary_call(exit, entry, artifact, from_loop);
        }
        let Some(Some(caller)) = self.functions.get(&exit.caller) else {
            return false;
        };
        let target_key = match self.construct_sites.get(&site) {
            Some(ConstructFeedback::Target(target)) => target.target_key(),
            _ => None,
        };
        if let Some(key) = target_key
            && let Some(Some(candidate)) = self.functions.get(&key)
        {
            let target_materializes = self.has_boundary_call(&candidate.function)
                || candidate.target.materializes.get()
                || candidate
                    .artifact
                    .as_ref()
                    .is_some_and(|target_artifact| target_artifact.may_materialize());
            let target_retired = !candidate.target.is_pure_active()
                && (candidate.versions >= candidate.version_limit()
                    || candidate
                        .artifact
                        .as_ref()
                        .is_some_and(|target_artifact| !target_artifact.retry.get()));
            if target_materializes || target_retired {
                return self.record_boundary_call(exit, entry, artifact, from_loop);
            }
        }
        let target_ready = match self.construct_sites.get(&site) {
            Some(ConstructFeedback::Target(target)) => match target.target_key() {
                Some(key) => self
                    .functions
                    .get(&key)
                    .and_then(Option::as_ref)
                    .is_some_and(|candidate| !self.has_unresolved_construct(&candidate.function)),
                None => true,
            },
            _ => false,
        };
        if !changed {
            let compiled = artifact.dependencies.has_construct_site(exit.code, exit.pc)
                || caller.artifact.as_ref().is_some_and(|caller_artifact| {
                    caller_artifact
                        .dependencies
                        .has_construct_site(exit.code, exit.pc)
                });
            if compiled || !target_ready {
                return false;
            }
        }
        if !self.refresh_for_exit(exit.caller, entry, artifact, from_loop) {
            return false;
        }
        if let Some(key) = target_key
            && let Some(Some(target)) = self.functions.get_mut(&key)
            && !target.target.is_pure_active()
        {
            target.dependency_refresh = true;
        }
        true
    }

    fn record_boundary_call(
        &mut self,
        exit: &CallExit,
        entry: Key,
        artifact: &Artifact,
        from_loop: bool,
    ) -> bool {
        let site = (exit.code, exit.pc);
        if self.boundary_calls.len() >= MAX_SITES || !self.boundary_calls.insert(site) {
            return false;
        }
        self.refresh_for_exit(exit.caller, entry, artifact, from_loop)
    }

    fn observe_exit(
        &mut self,
        exit: &CallExit,
        entry: Key,
        artifact: &Artifact,
        from_loop: bool,
    ) -> bool {
        if exit.is_construct {
            return self.observe_construct_exit(exit, entry, artifact, from_loop);
        }
        let Some(caller_realm) = self
            .functions
            .get(&exit.caller)
            .and_then(Option::as_ref)
            .map(|caller| caller.function.realm.clone())
        else {
            return false;
        };
        if let Some(kind) = graph::Intrinsic::of(&exit.callee, exit.arguments) {
            let same_realm = exit
                .callee
                .as_object_borrowed()
                .and_then(|object| {
                    object
                        .downcast_ref::<NativeFunctionObject>()
                        .map(|native| native.realm.as_ref() == Some(&caller_realm))
                })
                .unwrap_or(false);
            if !same_realm {
                return false;
            }
            let site = (exit.code, exit.pc);
            let inserted =
                if !self.intrinsics.contains_key(&site) && self.intrinsics.len() < MAX_SITES {
                    self.intrinsics.insert(site, (exit.callee.clone(), kind));
                    true
                } else {
                    false
                };
            if inserted
                || (self.intrinsics.contains_key(&site)
                    && !artifact.dependencies.has_intrinsic(exit.code, exit.pc))
            {
                return self.refresh_for_exit(exit.caller, entry, artifact, from_loop);
            }
            return false;
        }
        let is_fn_call = exit
            .callee
            .as_object_borrowed()
            .is_some_and(|obj| BuiltInFunctionObject::is_call(&obj));
        let (target_val, target_argc) = if is_fn_call {
            (&exit.receiver, exit.arguments.saturating_sub(1))
        } else {
            (&exit.callee, exit.arguments)
        };
        let Some(key) = Key::from_value(target_val, target_argc) else {
            return self.record_boundary_call(exit, entry, artifact, from_loop);
        };
        if Self::remember_function(
            &mut self.functions,
            &mut self.stats,
            &mut self.max_frame_stack,
            self.threshold,
            &caller_realm,
            key,
            target_val,
        )
        .is_none()
        {
            return self.record_boundary_call(exit, entry, artifact, from_loop);
        }
        if is_fn_call
            && exit.arguments == 0
            && let Some(Some(target)) = self.functions.get(&key)
            && !target.function.code().strict()
        {
            return self.record_boundary_call(exit, entry, artifact, from_loop);
        }
        let (observed, full) = if is_fn_call {
            let observed = Self::observe_fn_call_site(
                &mut self.fn_call_sites,
                exit.code,
                exit.pc,
                &exit.callee,
                key,
            );
            let full = matches!(
                self.fn_call_sites.get(&(exit.code, exit.pc)),
                Some((_, Feedback::Full))
            );
            (observed, full)
        } else {
            let observed = Self::observe(&mut self.sites, exit.code, exit.pc, key);
            let full = matches!(self.sites.get(&(exit.code, exit.pc)), Some(Feedback::Full));
            (observed, full)
        };
        if full {
            return self.record_boundary_call(exit, entry, artifact, from_loop);
        }
        let Some(Some(target)) = self.functions.get(&key) else {
            return false;
        };
        let Some(Some(caller)) = self.functions.get(&exit.caller) else {
            return false;
        };
        if !target
            .function
            .same_origin(&caller.function.realm, caller.function.runnable.as_ref())
        {
            return self.record_boundary_call(exit, entry, artifact, from_loop);
        }
        let target_ready =
            key == exit.caller || target.target.is_active() || self.can_inline_callee(target);
        let mut promote_target = false;
        if !observed {
            let compiled = artifact
                .dependencies
                .has_call_target(exit.code, exit.pc, key)
                || caller.artifact.as_ref().is_some_and(|caller_artifact| {
                    caller_artifact
                        .dependencies
                        .has_call_target(exit.code, exit.pc, key)
                });
            if compiled {
                if !target.target.is_active()
                    && target.versions < target.version_limit()
                    && self.work < MAX_WORK
                    && self.code_bytes < MAX_CODE_BYTES
                    && target
                        .artifact
                        .as_ref()
                        .is_some_and(|target_artifact| target_artifact.retry.get())
                {
                    let compile_target = {
                        let Some(Some(target)) = self.functions.get_mut(&key) else {
                            return false;
                        };
                        target.calls = target.calls.saturating_add(1);
                        let cap = target.calls.saturating_add(8);
                        target.next_compile = target.next_compile.min(cap);
                        if target.calls >= target.next_compile {
                            target.next_compile = target
                                .calls
                                .saturating_mul(2)
                                .max(target.calls.saturating_add(1));
                            Some(Gc::clone(&target.function))
                        } else {
                            None
                        }
                    };
                    if let Some(target_fn) = compile_target
                        && self.compile(&target_fn, false).is_none()
                        && let Some(Some(target)) = self.functions.get_mut(&key)
                        && let Some(target_artifact) = &target.artifact
                    {
                        target_artifact.retry.set(false);
                    }
                    return true;
                }
                return false;
            }
            let target_retired = !target.target.is_active()
                && (target.versions >= target.version_limit()
                    || target
                        .artifact
                        .as_ref()
                        .is_some_and(|target_artifact| !target_artifact.retry.get()));
            // The site was already observed for `key` yet the compiled artifact
            // still omitted it (e.g. inline budget/depth or transitive
            // materialization). Promote `key` to an out-of-line native target
            // instead of spinning in recompilation loops.
            if !target_ready || (key != exit.caller && !target.target.is_active()) {
                if target_retired {
                    return self.record_boundary_call(exit, entry, artifact, from_loop);
                }
                promote_target = true;
            }
        } else if !target_ready {
            let target_retired = !target.target.is_active()
                && (target.versions >= target.version_limit()
                    || target
                        .artifact
                        .as_ref()
                        .is_some_and(|target_artifact| !target_artifact.retry.get()));
            if target_retired {
                return self.record_boundary_call(exit, entry, artifact, from_loop);
            }
            promote_target = true;
        }
        if !self.refresh_for_exit(exit.caller, entry, artifact, from_loop) {
            return false;
        }
        if promote_target && let Some(Some(target)) = self.functions.get_mut(&key) {
            target.dependency_refresh = true;
        }
        true
    }

    fn entry(
        &mut self,
        ctx: &Context,
        key: Key,
        argc: usize,
        pc: u32,
        viable: &mut bool,
    ) -> Option<(Key, Gc<Artifact>)> {
        let value = ctx.vm.stack.calling_convention_get_function(argc);
        let caller = ctx.vm.frame();
        let caller_code = caller.code_block().debug_id;
        let function = {
            let Some(candidate) = Self::remember_function(
                &mut self.functions,
                &mut self.stats,
                &mut self.max_frame_stack,
                self.threshold,
                &caller.realm,
                key,
                value,
            ) else {
                if self.boundary_calls.len() < MAX_SITES {
                    self.boundary_calls.insert((caller_code, pc));
                }
                return None;
            };
            if !candidate.function.same_frame_origin(caller) {
                if self.boundary_calls.len() < MAX_SITES {
                    self.boundary_calls.insert((caller_code, pc));
                }
                return None;
            }
            Self::observe(&mut self.sites, caller_code, pc, key);
            if matches!(self.sites.get(&(caller_code, pc)), Some(Feedback::Full))
                && self.boundary_calls.len() < MAX_SITES
            {
                self.boundary_calls.insert((caller_code, pc));
            }
            Gc::clone(&candidate.function)
        };
        if function.plan.has_loop_count
            && !self.has_unresolved_construct(&function)
            && self.hot_loops.contains(&function.code().debug_id)
            && let Some(artifact) = self.loop_artifact(key)
        {
            *viable = true;
            return Some((key, artifact));
        }
        let candidate = self.functions.get_mut(&key)?.as_mut()?;
        if let Some(artifact) = &candidate.artifact {
            if artifact.enabled.get() != 0 {
                *viable = true;
                return Some((key, Gc::clone(artifact)));
            }
            if !artifact.retry.get() {
                return None;
            }
        }
        if candidate.versions >= candidate.version_limit() {
            return None;
        }
        *viable = self.work < MAX_WORK && self.code_bytes < MAX_CODE_BYTES;
        candidate.calls = candidate.calls.saturating_add(1);
        if candidate.calls != candidate.next_compile
            || self.work >= MAX_WORK
            || self.code_bytes >= MAX_CODE_BYTES
        {
            return None;
        }
        if candidate.calls == self.threshold {
            self.stats.hot += 1;
            self.stats.hot_small += u64::from(candidate.function.plan.inlineable());
        }
        candidate.next_compile = candidate.next_compile.saturating_mul(2);
        let function = Gc::clone(&candidate.function);
        let Some(artifact) = self.compile(&function, false) else {
            if let Some(Some(candidate)) = self.functions.get_mut(&key)
                && let Some(artifact) = &candidate.artifact
            {
                artifact.retry.set(false);
            }
            return None;
        };
        Some((key, artifact))
    }

    fn entry_for_function_call(
        &mut self,
        ctx: &Context,
        key: Key,
        raw_argc: usize,
        pc: u32,
        this_is_object: bool,
        viable: &mut bool,
    ) -> Option<PreparedEntry> {
        let fn_call_val = ctx.vm.stack.calling_convention_get_function(raw_argc);
        let value = ctx.vm.stack.calling_convention_get_this(raw_argc);
        let caller = ctx.vm.frame();
        let caller_code = caller.code_block().debug_id;
        let function = {
            let Some(candidate) = Self::remember_function(
                &mut self.functions,
                &mut self.stats,
                &mut self.max_frame_stack,
                self.threshold,
                &caller.realm,
                key,
                value,
            ) else {
                if self.boundary_calls.len() < MAX_SITES {
                    self.boundary_calls.insert((caller_code, pc));
                }
                return None;
            };
            if !candidate.function.same_frame_origin(caller)
                || (!candidate.function.code().strict() && !this_is_object)
            {
                if self.boundary_calls.len() < MAX_SITES {
                    self.boundary_calls.insert((caller_code, pc));
                }
                return None;
            }
            Self::observe_fn_call_site(&mut self.fn_call_sites, caller_code, pc, fn_call_val, key);
            if matches!(
                self.fn_call_sites.get(&(caller_code, pc)),
                Some((_, Feedback::Full))
            ) && self.boundary_calls.len() < MAX_SITES
            {
                self.boundary_calls.insert((caller_code, pc));
            }
            Gc::clone(&candidate.function)
        };
        let artifact = if function.plan.has_loop_count
            && !self.has_unresolved_construct(&function)
            && self.hot_loops.contains(&function.code().debug_id)
            && let Some(artifact) = self.loop_artifact(key)
        {
            *viable = true;
            artifact
        } else {
            let candidate = self.functions.get_mut(&key)?.as_mut()?;
            if let Some(artifact) = &candidate.artifact {
                if artifact.enabled.get() != 0 {
                    *viable = true;
                    Gc::clone(artifact)
                } else if !artifact.retry.get() {
                    return None;
                } else {
                    if candidate.versions >= candidate.version_limit() {
                        return None;
                    }
                    *viable = self.work < MAX_WORK && self.code_bytes < MAX_CODE_BYTES;
                    candidate.calls = candidate.calls.saturating_add(1);
                    if candidate.calls != candidate.next_compile
                        || self.work >= MAX_WORK
                        || self.code_bytes >= MAX_CODE_BYTES
                    {
                        return None;
                    }
                    if candidate.calls == self.threshold {
                        self.stats.hot += 1;
                        self.stats.hot_small += u64::from(candidate.function.plan.inlineable());
                    }
                    candidate.next_compile = candidate.next_compile.saturating_mul(2);
                    let function = Gc::clone(&candidate.function);
                    match self.compile(&function, false) {
                        Some(artifact) => artifact,
                        None => {
                            if let Some(Some(candidate)) = self.functions.get_mut(&key)
                                && let Some(artifact) = &candidate.artifact
                            {
                                artifact.retry.set(false);
                            }
                            return None;
                        }
                    }
                }
            } else {
                if candidate.versions >= candidate.version_limit() {
                    return None;
                }
                *viable = self.work < MAX_WORK && self.code_bytes < MAX_CODE_BYTES;
                candidate.calls = candidate.calls.saturating_add(1);
                if candidate.calls != candidate.next_compile
                    || self.work >= MAX_WORK
                    || self.code_bytes >= MAX_CODE_BYTES
                {
                    return None;
                }
                if candidate.calls == self.threshold {
                    self.stats.hot += 1;
                    self.stats.hot_small += u64::from(candidate.function.plan.inlineable());
                }
                candidate.next_compile = candidate.next_compile.saturating_mul(2);
                let function = Gc::clone(&candidate.function);
                match self.compile(&function, false) {
                    Some(artifact) => artifact,
                    None => {
                        if let Some(Some(candidate)) = self.functions.get_mut(&key)
                            && let Some(artifact) = &candidate.artifact
                        {
                            artifact.retry.set(false);
                        }
                        return None;
                    }
                }
            }
        };
        Some(PreparedEntry {
            key,
            artifact,
            max_frame_stack: self.max_frame_stack,
            profile: self.profile.as_deref().map_or(ptr::null(), ptr::from_ref),
            #[cfg(test)]
            collect: self.collect,
        })
    }

    fn compile(&mut self, function: &Gc<Function>, from_loop: bool) -> Option<Gc<Artifact>> {
        // Account for the whole attempt once, including recursive dependencies.
        let clock = CompileClock::start();
        let artifact = self.compile_candidate(function, &mut ArrayVec::new(), from_loop);
        Self::record_compile_time(&mut self.stats, clock);
        artifact
    }

    fn record_compile_time(stats: &mut OptimizingStats, clock: CompileClock) {
        let (wall_ns, cpu_ns) = clock.finish();
        stats.compile_time_ns = stats.compile_time_ns.saturating_add(wall_ns);
        stats.compile_cpu_ns = stats.compile_cpu_ns.saturating_add(cpu_ns);
    }

    fn compile_candidate(
        &mut self,
        function: &Gc<Function>,
        ancestors: &mut ArrayVec<Key, MAX_DEPENDENCY_DEPTH>,
        from_loop: bool,
    ) -> Option<Gc<Artifact>> {
        let key = function.key;
        let candidate = self.functions.get(&key)?.as_ref()?;
        if let Some(artifact) = &candidate.artifact
            && artifact.enabled.get() != 0
            && (!from_loop
                || ((!ancestors.is_empty() || artifact.reclaims_roots)
                    && !artifact.dependencies.has_retired_callee()))
        {
            return Some(Gc::clone(artifact));
        }
        if candidate.versions >= candidate.version_limit() + u8::from(from_loop)
            || ancestors.contains(&key)
            || self.work >= MAX_WORK
            || self.code_bytes >= MAX_CODE_BYTES
        {
            return None;
        }
        let target = Rc::clone(&candidate.target);
        if !ancestors.is_full() {
            let nested = !ancestors.is_empty();
            ancestors.push(key);
            for dependency in graph::dependencies(self, function, nested || from_loop) {
                if self
                    .compile_candidate(&dependency, ancestors, from_loop)
                    .is_some()
                {
                    // Its next regular entry can install a replacement if
                    // this dependency later exhausts its guard budget.
                    let candidate = self.functions.get_mut(&dependency.key)?.as_mut()?;
                    candidate.next_compile = candidate
                        .next_compile
                        .max(candidate.calls.saturating_add(1));
                }
            }
            ancestors.pop();
        }
        if self.work >= MAX_WORK || self.code_bytes >= MAX_CODE_BYTES {
            return None;
        }
        let plan = graph::select(self, function, ancestors)?;
        let serial = self.serial;
        self.serial += 1;
        let artifact = graph::compile(
            self,
            function,
            &target,
            &plan,
            serial,
            from_loop && ancestors.is_empty(),
        )?;
        let may_materialize = artifact.may_materialize();
        let candidate = self.functions.get_mut(&key)?.as_mut()?;
        candidate.versions += 1;
        candidate.artifact = Some(Gc::clone(&artifact));
        candidate.target.entry.set(artifact.entry as usize);
        candidate.target.pure_entry.set(if may_materialize {
            0
        } else {
            artifact.entry as usize
        });
        candidate.target.recursive.set(artifact.recursive);
        let became_materializing = may_materialize && !candidate.target.materializes.get();
        if became_materializing {
            candidate.target.materializes.set(true);
        }
        self.stats.compiled += 1;
        if became_materializing {
            for other in self.functions.values_mut().flatten() {
                if let Some(other_artifact) = &other.artifact
                    && other_artifact.enabled.get() != 0
                    && other_artifact.dependencies.has_materialized_pure_target()
                {
                    other_artifact.refresh_call_targets();
                    other.dependency_refresh = true;
                    other.allow_feedback_refresh();
                    other.next_compile = other.calls.saturating_add(1);
                }
            }
        }
        Some(artifact)
    }

    fn invoke(
        &mut self,
        ctx: &mut Context,
        key: Key,
        argc: usize,
        pc: u32,
        continuation: u32,
        viable: &mut bool,
    ) -> Option<Dispatch> {
        let (key, artifact) = self.entry(ctx, key, argc, pc, viable)?;
        let entry = PreparedEntry {
            key,
            artifact,
            max_frame_stack: self.max_frame_stack,
            profile: self.profile.as_deref().map_or(ptr::null(), ptr::from_ref),
            #[cfg(test)]
            collect: self.collect,
        };
        if entry.artifact.may_materialize() {
            return Some(Dispatch::Materialize(entry));
        }
        let tier_ptr = ptr::from_mut(self);
        let run = entry.run::<false, false>(ctx, argc, continuation, tier_ptr)?;
        self.record(&entry, &run, entry.artifact.reclaims_roots);
        Some(Dispatch::Complete(run.execution.into_outcome()))
    }

    fn loop_artifact(&mut self, key: Key) -> Option<Gc<Artifact>> {
        let candidate = self.functions.get_mut(&key)?.as_mut()?;
        let retired_callee = candidate.artifact.as_ref().is_some_and(|artifact| {
            artifact.enabled.get() != 0 && artifact.dependencies.has_retired_callee()
        });
        if let Some(artifact) = &candidate.artifact
            && artifact.enabled.get() != 0
            && artifact.reclaims_roots
            && !retired_callee
        {
            return Some(Gc::clone(artifact));
        }
        if candidate.versions > candidate.version_limit()
            || (candidate.loop_attempted && !candidate.loop_refresh && !retired_callee)
        {
            return None;
        }
        if retired_callee && let Some(artifact) = &candidate.artifact {
            // A rejected rebuild must also retire the old chain. Otherwise
            // every new invocation would retry the same compilation.
            artifact.disable();
        }
        candidate.loop_attempted = true;
        candidate.loop_refresh = false;
        let function = Gc::clone(&candidate.function);
        self.compile(&function, true)
    }

    fn invoke_prepared(&mut self, ctx: &mut Context) -> Option<Execution> {
        let frame = ctx.vm.frame();
        if frame.pc != 0
            || frame.construct()
            || !self.hot_loops.contains(&frame.code_block().debug_id)
        {
            return None;
        }
        let argc = frame.argument_count as usize;
        let value = ctx.vm.stack.frame_function(frame);
        let key = Key::from_value(value, argc)?;
        let function = {
            let candidate = Self::remember_function(
                &mut self.functions,
                &mut self.stats,
                &mut self.max_frame_stack,
                self.threshold,
                &frame.realm,
                key,
                value,
            )?;
            Gc::clone(&candidate.function)
        };
        if !function.plan.has_loop_count
            || self.has_unresolved_construct(&function)
            || !function.same_frame_origin(frame)
        {
            return None;
        }
        let artifact = self.loop_artifact(key)?;
        if artifact.may_materialize() {
            return None;
        }
        let entry = PreparedEntry {
            key,
            artifact,
            max_frame_stack: self.max_frame_stack,
            profile: self.profile.as_deref().map_or(ptr::null(), ptr::from_ref),
            #[cfg(test)]
            collect: self.collect,
        };
        let tier_ptr = ptr::from_mut(self);
        let run = entry.run::<false, true>(ctx, argc, 0, tier_ptr)?;
        self.stats.prepared_entries += 1;
        self.record(&entry, &run, true);
        Some(run.execution)
    }

    fn record(&mut self, entry: &PreparedEntry, run: &RunResult, from_loop: bool) {
        self.stats.entries += 1;
        self.stats.loop_entries = self.stats.loop_entries.saturating_add(run.loop_entries);
        self.stats.loop_iterations = self
            .stats
            .loop_iterations
            .saturating_add(run.loop_iterations);
        self.stats.loop_exits = self.stats.loop_exits.saturating_add(run.loop_exits);
        if matches!(run.execution, Execution::Preempted) {
            return;
        }
        let artifact = &entry.artifact;
        let samples = artifact.samples.get().saturating_add(1);
        artifact.samples.set(samples);
        let Execution::GuardExit(call_exit) = &run.execution else {
            artifact.misses.set(0);
            return;
        };
        let transient = call_exit
            .as_ref()
            .is_some_and(|call| self.observe_exit(call, entry.key, artifact, from_loop));
        self.stats.exits += 1;
        if transient {
            return;
        }
        let exits = artifact.sampled_exits.get().saturating_add(1);
        artifact.sampled_exits.set(exits);
        let misses = artifact.misses.get().saturating_add(1);
        artifact.misses.set(misses);
        if misses >= 8 || (exits >= 8 && exits.saturating_mul(16) > samples) {
            // A repeat of this version would have to recover its compile
            // work over a similar number of completed optimized entries.
            let completed = samples.saturating_sub(exits);
            if completed.saturating_mul(RETRY_IR_PER_COMPLETED_ENTRY) >= artifact.ir_work as u64 {
                artifact.retry.set(true);
            }
            artifact.disable();
        }
    }

    fn record_fast_exit(&mut self, key: Key, artifact: &Gc<Artifact>, call_exit: Option<CallExit>) {
        let samples = artifact.samples.get().saturating_add(1);
        artifact.samples.set(samples);
        let transient = call_exit
            .as_ref()
            .is_some_and(|call| self.observe_exit(call, key, artifact, false));
        self.stats.exits += 1;
        if transient {
            return;
        }
        let exits = artifact.sampled_exits.get().saturating_add(1);
        artifact.sampled_exits.set(exits);
        let misses = artifact.misses.get().saturating_add(1);
        artifact.misses.set(misses);
        if misses >= 8 || (exits >= 8 && exits.saturating_mul(16) > samples) {
            let completed = samples.saturating_sub(exits);
            if completed.saturating_mul(RETRY_IR_PER_COMPLETED_ENTRY) >= artifact.ir_work as u64 {
                artifact.retry.set(true);
            }
            artifact.disable();
        }
    }
}

impl PreparedEntry {
    fn run<const MATERIALIZES: bool, const PREPARED: bool>(
        &self,
        ctx: &mut Context,
        argc: usize,
        continuation: u32,
        tier: *mut Tier,
    ) -> Option<RunResult> {
        let artifact = &self.artifact;
        debug_assert_eq!(MATERIALIZES, artifact.may_materialize());
        let limits = ctx.runtime_limits();
        let caller_depth = ctx.vm.frames.len() - 1 - usize::from(PREPARED);
        let depth = caller_depth.saturating_add(
            ctx.vm
                .host_call_depth
                .saturating_mul(limits.host_frame_cost()),
        );
        let mut max_depth = limits.recursion_limit().saturating_sub(depth);
        if MATERIALIZES || artifact.recursive || artifact.dependencies.has_dynamic_target() {
            let per_frame = if MATERIALIZES {
                graph::MAX_FRAME_STACK
            } else if artifact.dependencies.has_dynamic_target() {
                self.max_frame_stack.max(artifact.frame_stack)
            } else {
                artifact.frame_stack
            };
            let headroom = limits.stack_size_limit().saturating_sub(ctx.vm.stack.len());
            max_depth = max_depth.min(headroom.saturating_sub(1) / per_frame.max(1));
            if max_depth == 0 || (!artifact.recursive && artifact.depth > max_depth) {
                return None;
            }
        } else if artifact.depth > max_depth
            || ctx.vm.stack.len().saturating_add(artifact.stack) >= limits.stack_size_limit()
        {
            return None;
        }

        let marker = 0_u8;
        let remaining = stacker::remaining_stack()?;
        if remaining < 2 * EXIT_RESERVE {
            return None;
        }
        let stack_floor = (&raw const marker as usize)
            .saturating_sub(remaining)
            .saturating_add(EXIT_RESERVE);
        let mut boundary = MATERIALIZES.then(|| Boundary {
            context: ptr::from_mut(ctx),
            continuation,
            outcome: None,
            retain_frame: artifact.retains_frame,
            resumed_nested: false,
            caller: None,
        });
        let mut activation = Activation {
            context: ptr::from_mut(ctx),
            tier,
            roots: RootSlots::new(),
            objects: ObjectRoots::new(),
            exit_frames: Vec::new(),
            construct_exit_indices: Vec::new(),
            exit_virtuals: Vec::new(),
            call_exit: None,
            loop_deopt: None,
            loop_entries: Cell::new(0),
            loop_iterations: Cell::new(0),
            loop_exits: Cell::new(0),
            preempted: false,
            boundary: boundary.as_mut().map_or(ptr::null_mut(), ptr::from_mut),
            active_frame: ptr::null(),
            max_depth,
            stack_floor,
            profile: self.profile,
            #[cfg(test)]
            collect: self.collect,
        };
        let stack = &ctx.vm.stack;
        let mut inputs = [Value::undefined(); MAX_ARGUMENTS + 2];
        let mut borrowed =
            [const { MaybeUninit::<ManuallyDrop<JsValue>>::uninit() }; MAX_ARGUMENTS + 2];
        for (index, (input, slot)) in inputs
            .iter_mut()
            .zip(&mut borrowed)
            .take(argc + 2)
            .enumerate()
        {
            let value = if PREPARED {
                let frame = ctx.vm.frame();
                match index {
                    0 => stack.frame_this(frame),
                    1 => stack.frame_function(frame),
                    _ => stack.get_argument(frame, index - 2)?,
                }
            } else {
                match index {
                    0 => stack.calling_convention_get_this(argc),
                    1 => stack.calling_convention_get_function(argc),
                    _ => stack.calling_convention_get_argument(argc, index - 2)?,
                }
            };
            // SAFETY: the original call record owns the value. Copy just
            // its typed representation into a fixed native slot. A runtime
            // boundary keeps the inputs owned while replacing the call record.
            let value = slot.write(ManuallyDrop::new(unsafe { ptr::read(value) }));
            *input = Value::borrowed(value);
        }
        let mut result = Value::undefined();
        let completed = (artifact.entry)(
            &raw mut activation,
            inputs.as_ptr(),
            inputs[0].bits,
            inputs[2].bits,
            inputs[3].bits,
            &raw mut result,
            1,
        );
        let finish = |execution: Execution, activation: &Activation| RunResult {
            execution,
            loop_entries: activation.loop_entries.get(),
            loop_iterations: activation.loop_iterations.get(),
            loop_exits: activation.loop_exits.get(),
        };
        let mut resumed_nested = false;
        if let Some(mut boundary) = boundary {
            if let Some(outcome) = boundary.outcome.take() {
                return Some(finish(Execution::Boundary(outcome), &activation));
            }
            resumed_nested = boundary.resumed_nested;
            boundary.remove_frame(ctx);
        }
        if completed != 0 {
            // SAFETY: the VM inputs and activation roots are both still live.
            return Some(finish(
                Execution::Return(unsafe { result.clone_value() }),
                &activation,
            ));
        }
        let frames = std::mem::take(&mut activation.exit_frames);
        let construct_indices = std::mem::take(&mut activation.construct_exit_indices);
        with_roots(&activation.objects, || {
            if !PREPARED {
                ctx.vm.frame_mut().pc = continuation;
            }
            let total = frames.len();
            for (orig_idx, frame) in frames.into_iter().enumerate().rev() {
                let is_entry = orig_idx + 1 == total;
                if PREPARED && is_entry {
                    let current = ctx.vm.frame_mut();
                    current.mark_jit_entry_attempted();
                    // The fresh frame can resume through an existing baseline
                    // loop at its next backedge after the guard failure.
                    if current.code_block().strict() || frame.inputs[0].is_object() {
                        current.mark_this_value_cached();
                    }
                    frame.restore_state(ctx);
                } else {
                    frame.restore(ctx, is_entry, construct_indices.contains(&orig_idx));
                }
            }
        });
        if activation.preempted {
            return Some(finish(Execution::Preempted, &activation));
        }
        if resumed_nested {
            return Some(finish(Execution::Boundary(Outcome::Exit), &activation));
        }
        let call_exit = activation.call_exit.take();
        Some(finish(Execution::GuardExit(call_exit), &activation))
    }
}

#[cfg(all(test, not(feature = "trace")))]
mod tests;

/// Object facts that generated code keeps between guards, and object
/// literals that start in their final shape. Each program runs in the
/// interpreter and in optimized code, which must agree.
#[cfg(all(test, not(feature = "trace")))]
mod fact_tests {
    use crate::{Context, Source, jit::JitThresholds};

    use super::{OptimizingStats, Tier};

    fn differential(source: &str, expected: &str) -> OptimizingStats {
        let mut interpreter = Context::builder().jit(false).build().expect("interpreter");
        let mut optimized = Context::builder().jit(true).build().expect("JIT context");
        let mut tier = Tier::new(8, true).expect("host optimizer");
        tier.collect = true;
        optimized
            .with_jit_backend_mut(|backend| backend.optimizing = Some(tier))
            .expect("baseline");
        optimized.set_jit_thresholds(JitThresholds {
            function_entries: 1,
            loop_backedges: 1,
        });
        let reference = interpreter
            .eval(Source::from_bytes(source))
            .expect("interpreted program");
        assert_eq!(
            reference
                .as_string()
                .expect("string result")
                .to_std_string_escaped(),
            expected
        );
        let result = optimized
            .eval(Source::from_bytes(source))
            .expect("optimized program");
        assert_eq!(result, reference);
        optimized.jit_stats().expect("JIT counters").optimizing
    }

    #[test]
    fn object_literals_keep_key_order_values_and_attributes() {
        // The setter on `Object.prototype` must not run, since a literal
        // defines its properties.
        let stats = differential(
            r#"
            Object.defineProperty(Object.prototype, "b", { set(v) { throw new Error("setter"); }, configurable: true });
            function pair(l, r) { return { left: l, right: r }; }
            function payload(tag) { return { array: [0, 1, 2], string: "leaf " + tag, nested: pair(tag, tag + 1), b: tag }; }
            const out = [];
            for (let i = 0; i < 60; ++i) {
                const p = payload(i);
                if (i % 20 === 0) {
                    out.push(Object.keys(p).join() + ":" + JSON.stringify(p) + ":" + JSON.stringify(Object.getOwnPropertyDescriptor(p, "b")));
                }
            }
            function dup(x) { return { a: x, b: 2, a: x + 1 }; }
            for (let i = 0; i < 40; ++i) dup(i);
            out.push(Object.keys(dup(5)).join() + JSON.stringify(dup(5)));
            delete Object.prototype.b;
            out.join("|");
            "#,
            r#"array,string,nested,b:{"array":[0,1,2],"string":"leaf 0","nested":{"left":0,"right":1},"b":0}:{"value":0,"writable":true,"enumerable":true,"configurable":true}|array,string,nested,b:{"array":[0,1,2],"string":"leaf 20","nested":{"left":20,"right":21},"b":20}:{"value":20,"writable":true,"enumerable":true,"configurable":true}|array,string,nested,b:{"array":[0,1,2],"string":"leaf 40","nested":{"left":40,"right":41},"b":40}:{"value":40,"writable":true,"enumerable":true,"configurable":true}|a,b{"a":6,"b":2}"#,
        );
        assert!(stats.compiled >= 2, "{stats:?}");
    }

    #[test]
    fn object_literal_exit_halfway_defines_the_remaining_properties() {
        // After warming up with numbers, `x + 1` leaves generated code once
        // the literal has its first property.
        let stats = differential(
            r#"
            function make(x) { return { a: x, b: x + 1, c: x * 2, d: [x] }; }
            for (let i = 0; i < 80; ++i) make(i);
            const results = [make("s"), make(2.5), make(7), make(undefined)].map(
                (o) => Object.keys(o).join() + "=" + JSON.stringify(o) + JSON.stringify(Object.getOwnPropertyDescriptor(o, "c")));
            results.join("|");
            "#,
            r#"a,b,c,d={"a":"s","b":"s1","c":null,"d":["s"]}{"value":null,"writable":true,"enumerable":true,"configurable":true}|a,b,c,d={"a":2.5,"b":3.5,"c":5,"d":[2.5]}{"value":5,"writable":true,"enumerable":true,"configurable":true}|a,b,c,d={"a":7,"b":8,"c":14,"d":[7]}{"value":14,"writable":true,"enumerable":true,"configurable":true}|a,b,c,d={"b":null,"c":null,"d":[null]}{"value":null,"writable":true,"enumerable":true,"configurable":true}"#,
        );
        assert!(stats.compiled >= 1, "{stats:?}");
    }

    #[test]
    fn repeated_reads_see_layout_changes_from_calls() {
        let stats = differential(
            r#"
            function reshape(o, i) {
                if (i % 7 === 3) { delete o.x; o.x = i; }
                else if (i % 7 === 5) { Object.defineProperty(o, "x", { get() { return -i; }, configurable: true }); }
            }
            function read(o, i) { const a = o.x + o.y; reshape(o, i); const b = o.x + o.y; o.y = b % 1000; return a * 1000 + o.x; }
            const objects = [{ x: 1, y: 2 }, { y: 2, x: 1 }, { x: 1, y: 2, z: 3 }];
            let sum = 0;
            for (let i = 0; i < 200; ++i) {
                sum += read(objects[i % 3], i);
                if (i % 7 === 6) objects[i % 3] = { x: i, y: 1 };
            }
            function loop(o, n, f) { let s = 0; for (let i = 0; i < n; ++i) { s += o.a; if (i === 5) f(o); s += o.b; } return s; }
            function change(o) { delete o.a; o.c = 1; o.a = 10; o.b = 20; }
            function keep(o) {}
            let loops = 0;
            for (let i = 0; i < 40; ++i) loops += loop({ a: 1, b: 2 }, 12, i % 2 ? change : keep);
            sum + ":" + loops;
            "#,
            "-20384278:5040",
        );
        assert!(stats.compiled >= 2, "{stats:?}");
    }

    #[test]
    fn globals_and_prototype_methods_see_changes_from_calls() {
        let stats = differential(
            r#"
            var g = 1;
            globalThis.h = 5;
            function bump() { g = g + 1; }
            function redefine() { delete globalThis.h; Object.defineProperty(globalThis, "h", { get() { return 100; }, configurable: true }); }
            function restore() { delete globalThis.h; globalThis.h = 5; }
            function P() {}
            P.prototype.m = function () { return 1; };
            function swap() { P.prototype.m = function () { return 2; }; }
            function shadow(o) { o.m = function () { return 3; }; }
            function use(o, f) { const a = g + h + o.m(); f(o); return a * 1000 + g + h + o.m(); }
            let total = 0;
            const steps = [bump, redefine, restore, swap, shadow, () => {}];
            for (let i = 0; i < 120; ++i) total += use(new P(), steps[i % steps.length]);
            String(total);
            "#,
            "4100137",
        );
        assert!(stats.compiled >= 2, "{stats:?}");
    }
}

impl Value {
    fn undefined() -> Self {
        Self::borrowed(&JsValue::undefined())
    }
}

pub(in crate::jit) fn note_optimized_loop_heat(ctx: &mut Context) {
    const MIN_CUMULATIVE_LOOP_CALL_ITERATIONS: u64 = 96;
    let frame = ctx.vm.frame();
    let count = frame.loop_iteration_count;
    if count >= MIN_CUMULATIVE_LOOP_CALL_ITERATIONS
        && frame.realm.addr() == ctx.active_jit_realm_addr
        && !frame.construct()
        && frame.code_block().is_ordinary()
    {
        let id = frame.code_block().debug_id;
        let has_ic = !frame.code_block().ic.is_empty();
        with_native_backend(ctx, |_, backend| {
            let Some(tier) = &mut backend.optimizing else {
                return;
            };
            if tier.hot_loops.contains(&id) || tier.hot_loops.len() >= MAX_FUNCTIONS {
                return;
            }
            if count >= HOT_LOOP_ITERATIONS {
                tier.loop_heat.remove(&id);
                tier.hot_loops.insert(id);
                return;
            }
            if !has_ic {
                return;
            }
            if let Some((calls, total)) = tier.loop_heat.get_mut(&id) {
                *calls = calls.saturating_add(1);
                *total = total.saturating_add(count);
                if *calls >= 4 && *total >= CUMULATIVE_LOOP_ITERATIONS {
                    tier.loop_heat.remove(&id);
                    tier.hot_loops.insert(id);
                }
            } else if tier.loop_heat.len() < MAX_FUNCTIONS {
                tier.loop_heat.insert(id, (1, count));
            }
        });
    }
}

pub(in crate::jit) fn try_prepared_call(
    backend: &mut JitBackend,
    ctx: &mut Context,
) -> Option<u64> {
    if ctx.vm.frame().realm.addr() != ctx.active_jit_realm_addr {
        return None;
    }
    let tier = backend.optimizing.as_mut()?;
    if ctx.requires_exact_instruction_budget()
        || ctx.runtime_limits().loop_iteration_limit() != u64::MAX
    {
        return None;
    }
    match tier.invoke_prepared(ctx)? {
        Execution::Return(value) => {
            ctx.vm.set_return_value(value);
            Some(ctx.jit_handle_return())
        }
        Execution::GuardExit(_) => Some(u64::from(ctx.vm.frame().pc)),
        Execution::Preempted => {
            let pc = ctx.vm.frame().pc;
            match ctx.check_jit_preemption() {
                Ok(()) => Some(u64::from(pc)),
                Err(error) => Some(ctx.jit_handle_preemption(error, pc)),
            }
        }
        Execution::Boundary(_) => unreachable!("prepared entry has no runtime boundary"),
    }
}

#[inline]
pub(in crate::jit) fn try_call(ctx: &mut Context, argc: usize, pc: u32, next: u32) -> Option<u64> {
    try_call_with_viability(ctx, argc, pc, next, &mut false)
}

#[inline]
pub(in crate::jit) fn try_call_with_viability(
    ctx: &mut Context,
    argc: usize,
    pc: u32,
    next: u32,
    viable: &mut bool,
) -> Option<u64> {
    if argc > MAX_ARGUMENTS {
        return None;
    }
    let callee = ctx.vm.stack.calling_convention_get_function(argc);
    if let Some(key) = Key::from_value(callee, argc) {
        return try_ordinary_call(ctx, key, argc, pc, next, viable);
    }
    if callee
        .as_object_borrowed()
        .is_some_and(|object| BuiltInFunctionObject::is_call(&object))
    {
        return try_function_prototype_call(ctx, argc, pc, next, viable);
    }
    if let Some(kind) = graph::Intrinsic::of(callee, argc) {
        with_native_backend(ctx, |ctx, backend| {
            let Some(tier) = backend.optimizing.as_mut() else {
                return;
            };
            let site = (ctx.vm.frame().code_block().debug_id, pc);
            if tier.intrinsics.len() < MAX_SITES {
                tier.intrinsics.entry(site).or_insert_with(|| {
                    (
                        ctx.vm.stack.calling_convention_get_function(argc).clone(),
                        kind,
                    )
                });
            }
        });
    }
    None
}

fn try_function_prototype_call(
    ctx: &mut Context,
    argc: usize,
    pc: u32,
    next: u32,
    viable: &mut bool,
) -> Option<u64> {
    if ctx.vm.frame().realm.addr() != ctx.active_jit_realm_addr
        || ctx.requires_exact_instruction_budget()
        || ctx.runtime_limits().loop_iteration_limit() != u64::MAX
    {
        return None;
    }
    let call_argc = argc.saturating_sub(1);
    let target_key = Key::from_value(ctx.vm.stack.calling_convention_get_this(argc), call_argc)?;
    let this_is_object = argc > 0
        && ctx
            .vm
            .stack
            .calling_convention_get_argument(argc, 0)
            .is_some_and(JsValue::is_object);
    let depth = ctx.vm.frames.len();
    let code_id = ctx.vm.frame().code_block().debug_id;
    let entry = with_native_backend(ctx, |ctx, backend| {
        backend.optimizing.as_mut()?.entry_for_function_call(
            ctx,
            target_key,
            argc,
            pc,
            this_is_object,
            viable,
        )
    })??;
    // Rewrite the top `argc + 2` stack slots `[target, fn_call, (this_arg?), arg1..]`
    // into `[this_arg, target, arg1..]` (`call_argc + 2` slots) without cloning.
    let mut incoming_values = ArrayVec::<JsValue, MAX_ARGUMENTS>::new();
    let (target_val, fn_call_val) = ctx
        .vm
        .stack
        .calling_convention_take_call(argc, &mut incoming_values);
    let mut values_iter = incoming_values.into_iter();
    let this_arg_val = values_iter.next().unwrap_or_else(JsValue::undefined);
    ctx.vm.stack.push(this_arg_val);
    ctx.vm.stack.push(target_val);
    for arg in values_iter {
        ctx.vm.stack.push(arg);
    }
    let may_materialize = entry.artifact.may_materialize();
    let run = if may_materialize {
        entry.run::<true, false>(ctx, call_argc, next, ptr::null_mut())
    } else {
        entry.run::<false, false>(ctx, call_argc, next, ptr::null_mut())
    };
    let Some(run) = run else {
        let mut forwarded_values = ArrayVec::<JsValue, MAX_ARGUMENTS>::new();
        let (this_arg_val, target_val) = ctx
            .vm
            .stack
            .calling_convention_take_call(call_argc, &mut forwarded_values);
        ctx.vm.stack.push(target_val);
        ctx.vm.stack.push(fn_call_val);
        if argc > 0 {
            ctx.vm.stack.push(this_arg_val);
        }
        for arg in forwarded_values {
            ctx.vm.stack.push(arg);
        }
        return None;
    };
    with_native_backend(ctx, |_, backend| {
        if let Some(tier) = &mut backend.optimizing {
            tier.record(
                &entry,
                &run,
                !may_materialize && entry.artifact.reclaims_roots,
            );
        }
    });
    match run.execution.into_outcome() {
        Outcome::Return(value) => {
            ctx.vm.frame_mut().pc = next;
            ctx.vm
                .stack
                .calling_convention_complete_fast_call(call_argc, value);
            Some(u64::from(next))
        }
        Outcome::Exit => {
            let result = ctx.run_interpreter_until_frame_depth(depth);
            Some(ctx.jit_call_result(depth, code_id, pc, next, result))
        }
        Outcome::Preempted => {
            let result = match ctx.check_jit_preemption() {
                Ok(()) => ctx.run_interpreter_until_frame_depth(depth),
                Err(error) => ctx.handle_error(error.into()),
            };
            Some(ctx.jit_call_result(depth, code_id, pc, next, result))
        }
        Outcome::Status(status) => Some(status),
    }
}

fn try_ordinary_call(
    ctx: &mut Context,
    key: Key,
    argc: usize,
    pc: u32,
    next: u32,
    viable: &mut bool,
) -> Option<u64> {
    if ctx.vm.frame().realm.addr() != ctx.active_jit_realm_addr
        || ctx.requires_exact_instruction_budget()
        || ctx.runtime_limits().loop_iteration_limit() != u64::MAX
    {
        return None;
    }
    let depth = ctx.vm.frames.len();
    let code_id = ctx.vm.frame().code_block().debug_id;
    let dispatch = with_native_backend(ctx, |ctx, backend| {
        backend
            .optimizing
            .as_mut()?
            .invoke(ctx, key, argc, pc, next, viable)
    })??;
    let outcome = match dispatch {
        Dispatch::Complete(outcome) => outcome,
        Dispatch::Materialize(entry) => {
            // The constructor runs through the live baseline scheduler, so
            // the backend must be accessible while generated code is paused.
            let run = entry.run::<true, false>(ctx, argc, next, ptr::null_mut())?;
            with_native_backend(ctx, |_, backend| {
                if let Some(tier) = &mut backend.optimizing {
                    tier.record(&entry, &run, false);
                }
            });
            run.execution.into_outcome()
        }
    };
    match outcome {
        Outcome::Return(value) => {
            ctx.vm.frame_mut().pc = next;
            ctx.vm
                .stack
                .calling_convention_complete_fast_call(argc, value);
            Some(u64::from(next))
        }
        Outcome::Exit => {
            let result = ctx.run_interpreter_until_frame_depth(depth);
            Some(ctx.jit_call_result(depth, code_id, pc, next, result))
        }
        Outcome::Preempted => {
            let result = match ctx.check_jit_preemption() {
                Ok(()) => ctx.run_interpreter_until_frame_depth(depth),
                Err(error) => ctx.handle_error(error.into()),
            };
            Some(ctx.jit_call_result(depth, code_id, pc, next, result))
        }
        Outcome::Status(status) => Some(status),
    }
}

#[inline]
pub(in crate::jit) fn observe_construct(ctx: &mut Context, argc: usize, pc: u32) {
    if argc > MAX_ARGUMENTS || ctx.vm.frame().realm.addr() != ctx.active_jit_realm_addr {
        return;
    }
    with_native_backend(ctx, |ctx, backend| {
        let Some(tier) = backend.optimizing.as_mut() else {
            return;
        };
        let frame = ctx.vm.frame();
        let caller_code = frame.code_block().debug_id;
        let callee_val = ctx.vm.stack.calling_convention_get_function(argc);
        let site = (caller_code, pc);
        if let Some(existing) = tier.construct_sites.get_mut(&site) {
            if let ConstructFeedback::Target(current) = existing
                && !current.matches_callee(callee_val, argc)
            {
                *existing = ConstructFeedback::Polymorphic;
                if tier.boundary_calls.len() < MAX_SITES {
                    tier.boundary_calls.insert(site);
                }
            }
            return;
        }
        let runnable = frame.active_runnable();
        if let Some(target) =
            tier.classify_construct_target(&frame.realm, runnable.as_ref(), callee_val, argc)
        {
            Tier::observe_construct_site(&mut tier.construct_sites, caller_code, pc, target);
        } else if tier.boundary_calls.len() < MAX_SITES {
            tier.boundary_calls.insert(site);
        }
    });
}
