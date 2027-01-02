//! Whole-function entry and interpreter reconstruction for the optimizing tier.

use std::{
    cell::{Cell, OnceCell, RefCell, UnsafeCell},
    collections::hash_map::Entry as HashEntry,
    mem::{ManuallyDrop, MaybeUninit},
    ptr,
    rc::Rc,
};

use crate::jit::memory::JitModule;
use arrayvec::ArrayVec;
use boa_gc::{Finalize, Gc, Trace, Tracer, with_roots};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::object::PROTOTYPE;
#[cfg(not(feature = "trace"))]
use crate::vm::{opcode::ReceiverApplyForward, read_data_through_chain};
use crate::{
    Context, JsObject, JsString, JsValue,
    builtins::function::{
        BuiltInFunctionObject, OrdinaryFunction, ThisMode, prepare_function_call,
        try_construct_ordinary_receiver,
    },
    environments::{EnvironmentStack, FunctionSlots, ThisBindingStatus},
    jit::{JitBackend, OptimizingStats, compile_clock::CompileClock, with_native_backend},
    native_function::NativeFunctionObject,
    object::{internal_methods::InternalMethodCallContext, shape::slot::SlotAttributes},
    property::PropertyKey,
    realm::Realm,
    string::StaticJsStrings,
    vm::{
        ActiveRunnable, BindingReference, CallFrameFlags, CodeBlock, NativeNamedSlot,
        opcode::{IndexOperand, Instruction, OPCODE_HANDLERS, Opcode},
    },
};
use boa_ast::scope::BindingLocatorScope;

#[cfg(not(feature = "trace"))]
mod callback;
mod graph;
pub(super) mod loops;
mod typed_array;

/// Operations that read the lexical receiver in an enclosing environment.
/// OSR loops exclude these because they only carry the call-site receiver.
fn needs_lexical_receiver(code: &CodeBlock, instruction: &Instruction) -> bool {
    code.this_mode == ThisMode::Lexical
        && matches!(
            instruction,
            Instruction::This { .. }
                | Instruction::NewTarget { .. }
                | Instruction::SuperCall { .. }
                | Instruction::SuperCallSpread
                | Instruction::SuperCallDerived
                | Instruction::BindThisValue { .. }
        )
}

/// The optimizing graph can resolve plain `this` with `Step::LexicalThis`.
fn needs_unsupported_lexical_receiver(code: &CodeBlock, instruction: &Instruction) -> bool {
    needs_lexical_receiver(code, instruction) && !matches!(instruction, Instruction::This { .. })
}

const MAX_ARGUMENTS: usize = 12;
const MAX_FRAMES: usize = 24;
const MAX_ROOTS: usize = 2048;
const MAX_FUNCTIONS: usize = 512;
const MAX_SITES: usize = 1024;
const MAX_WORK: usize = 512_000;
const HOT_LOOP_ITERATIONS: u64 = 4_096;
const CUMULATIVE_LOOP_ITERATIONS: u64 = 512;
const WARM_LOOP_ITERATIONS: u64 = 256;
const MAX_DEPENDENCY_DEPTH: usize = 3;
const MAX_VERSIONS: u8 = 2;
const MAX_FEEDBACK_REFRESHES: u8 = 6;
const IC_DEOPT_ALLOW_RETRY: u8 = 1;
const IC_DEOPT_SINGLE_SITE: u8 = 2;
/// Project this much IR work per completed entry when considering a retry.
const RETRY_IR_PER_COMPLETED_ENTRY: u64 = 16;
const MAX_CODE_BYTES: usize = 8 * 1024 * 1024;
const EXIT_RESERVE: usize = 64 * 1024;
const _: () = assert!(MAX_ROOTS > MAX_ARGUMENTS + 1);

/// Sentinel returned by [`Entry`] to indicate guard deopt / exit rather than a
/// completed JavaScript return value.
///
/// No valid NaN-boxed [`JsValue`] can encode `u64::MAX`: all non-float tags have
/// sign bit `0` (`0x7FF9..=0x7FFF`) and all IEEE-754 `NaN` values are canonicalized
/// to positive quiet `NaN` (`0x7FF8_0000_0000_0000`).
const DEOPT_SENTINEL: u64 = u64::MAX;

/// Entry ABI for optimized functions:
/// `(activation, input_ptr, this, arg0, arg1, depth) -> bits_or_deopt`.
type Entry = extern "C" fn(*mut Activation, *const Value, u64, u64, u64, usize) -> u64;

#[repr(transparent)]
#[derive(Clone, Copy)]
struct Value {
    bits: u64,
}

impl Value {
    #[inline]
    const fn from_bits(bits: u64) -> Self {
        Self { bits }
    }

    #[inline]
    fn borrowed(value: &JsValue) -> Self {
        Self {
            bits: value.jit_bits(),
        }
    }

    /// Borrows this NaN-boxed word as a `&JsValue`.
    ///
    /// # Safety
    /// `self.bits` must be the exact NaN-boxed representation of a live `JsValue`.
    #[inline]
    unsafe fn as_js_value_ref(&self) -> &JsValue {
        unsafe { &*ptr::from_ref(&self.bits).cast::<JsValue>() }
    }

    /// Clones the live `JsValue` represented by `self.bits`.
    ///
    /// # Safety
    /// Any pointer-tagged `self.bits` must remain rooted/alive in its owner or the activation.
    #[inline]
    unsafe fn clone_value(self) -> JsValue {
        if (self.bits & JsValue::JIT_KIND_MASK) < JsValue::JIT_FIRST_POINTER_TAG {
            return unsafe { JsValue::from_jit_primitive(self.bits) };
        }
        // SAFETY: `self.bits` is the exact bit pattern of a live pointer-tagged `JsValue`
        // (Object, String, BigInt, or Symbol) kept alive by its owner or the activation.
        unsafe { (&*ptr::from_ref(&self.bits).cast::<JsValue>()).clone() }
    }
}

struct LoopDeopt {
    pc: u32,
    operands: Vec<JsValue>,
}

/// The native activation holds owned references and a pointer to borrowed GC
/// objects. Both backing arrays stay at fixed addresses throughout the call
/// chain. Keeping `ObjectRoots` out-of-line in the caller's stack frame lets
/// `OptimizingTier::run` register it once with `boa_gc::with_roots` without
/// aliasing `&mut Activation` in helper or loop-deopt paths.
struct ExitArrayIterator {
    array: JsObject,
    next_index: u64,
    last_value: JsValue,
    done: bool,
}

#[allow(
    clippy::struct_excessive_bools,
    reason = "independent runtime flags for the active JIT invocation"
)]
struct Activation {
    objects: *const ObjectRoots,
    context: *mut Context,
    tier: *mut Tier,
    boundary: *mut Boundary,
    active_frame: *const ActiveFrame,
    active_environments: *const EnvironmentStack,
    max_depth: usize,
    tail_call_depth_limit: usize,
    recursion_budget: usize,
    remaining_stack: usize,
    stack_base_depth: usize,
    frame_stack_cost: usize,
    tier_max_frame_stack: *const Cell<usize>,
    has_dynamic_target: bool,
    stack_floor: usize,
    profile: *const Profile,
    loop_entries: Cell<u64>,
    loop_iterations: Cell<u64>,
    loop_exits: Cell<u64>,
    preempted: bool,
    preemption_checks: bool,
    tail_call_bounced: bool,
    stack_overflow: bool,
    #[cfg(test)]
    collect: bool,
    exit_frames: Vec<Snapshot>,
    construct_exit_indices: Vec<usize>,
    exit_environments: Vec<(usize, EnvironmentStack)>,
    pending_exit_iterators: Vec<ExitArrayIterator>,
    exit_iterators: Vec<(usize, Vec<ExitArrayIterator>)>,
    #[allow(
        clippy::vec_box,
        reason = "boxed JsValue pointers must remain stable across Vec growth during deopt materialization"
    )]
    exit_virtuals: Vec<Box<JsValue>>,
    call_exit: Option<CallExit>,
    loop_deopt: Option<LoopDeopt>,
    mutated_global_object: usize,
    mutated_global_index: usize,
    deopted_ic_code: u64,
    deopted_ic_pc: usize,
    deopted_ic_allow_retry: u8,
    deopted_input_code: u64,
    deopted_input_argc: usize,
    const_gen: *mut u64,
    pub(super) const_watch: *const ConstWatch,
    fast_gc: *mut u8,
    roots: RootSlots,
}

/// Runtime registry of `SharedShape` identities and object addresses currently
/// relied on by any compiled artifact's `ConstMaskCache`.
///
/// Checked by out-of-line ordinary write helpers (`graph::write`,
/// `graph::write_indexed`) so writes to unrelated ordinary instances avoid
/// bumping `Tier::const_gen` and thrashing `ConstMaskCache`.
pub(super) struct ConstWatch {
    epoch: Cell<u64>,
    shared_shapes: RefCell<FxHashSet<usize>>,
    global_objects: RefCell<FxHashSet<usize>>,
}

impl Default for ConstWatch {
    fn default() -> Self {
        Self {
            epoch: Cell::new(1),
            shared_shapes: RefCell::new(FxHashSet::default()),
            global_objects: RefCell::new(FxHashSet::default()),
        }
    }
}

impl ConstWatch {
    #[inline]
    pub(super) fn epoch(&self) -> u64 {
        self.epoch.get()
    }

    pub(super) fn record(&self, shapes: &[usize], global_slots: &[(usize, u32)]) {
        let mut changed = false;
        if !shapes.is_empty() {
            let mut set = self.shared_shapes.borrow_mut();
            for &shape in shapes {
                changed |= set.insert(shape);
            }
        }
        if !global_slots.is_empty() {
            let mut set = self.global_objects.borrow_mut();
            for &(obj, _) in global_slots {
                changed |= set.insert(obj);
            }
        }
        if changed {
            let next = self.epoch.get().wrapping_add(1);
            self.epoch.set(if next == 0 { 1 } else { next });
        }
    }

    #[inline]
    pub(super) fn contains_shape(&self, shape_identity: usize) -> bool {
        self.shared_shapes.borrow().contains(&shape_identity)
    }

    #[inline]
    pub(super) fn contains_object(&self, object_addr: usize) -> bool {
        self.global_objects.borrow().contains(&object_addr)
    }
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
    environments: *const EnvironmentStack,
    is_construct: u8,
    child_is_construct: u8,
}

/// Capacity of the LIFO scratch array stack stored inside [`ObjectRoots`].
///
/// Backed by primitives and uncounted `JsObject` words only (no strings/symbols/BigInts),
/// traced by `ObjectRoots::trace` on every minor and major GC.
const SCRATCH_ARRAY_CAP: usize = 512;

/// Number of independent LIFO scratch array lanes stored inside [`ObjectRoots`].
const SCRATCH_ARRAY_LANES: usize = 2;

/// Snapshots of object-valued slots. Generated code copies the object word
/// into this area and publishes the initialized prefix. The area is registered
/// once per top-level activation in `OptimizingTier::run`.
#[repr(C)]
struct ObjectRoots {
    len: Cell<usize>,
    scratch_len: [Cell<usize>; SCRATCH_ARRAY_LANES],
    slots: [UnsafeCell<MaybeUninit<JsValue>>; MAX_ROOTS],
    scratch_slots: [[UnsafeCell<MaybeUninit<JsValue>>; SCRATCH_ARRAY_CAP]; SCRATCH_ARRAY_LANES],
}

impl ObjectRoots {
    /// Initializes every non-uninit field of `ObjectRoots` in place without
    /// copying the backing root arrays.
    fn init_in_place(slot: &mut MaybeUninit<Self>) -> &Self {
        const _: fn(&ObjectRoots) = |r| {
            let ObjectRoots {
                len: _,
                scratch_len: _,
                slots: _,
                scratch_slots: _,
            } = r;
        };
        // SAFETY: `slots` and `scratch_slots` contain `UnsafeCell<MaybeUninit<JsValue>>`,
        // which are valid uninitialized; initializing `len` and `scratch_len` completes
        // `ObjectRoots`.
        unsafe {
            let ptr = slot.as_mut_ptr();
            (&raw mut (*ptr).len).write(Cell::new(0));
            (&raw mut (*ptr).scratch_len).write([const { Cell::new(0) }; SCRATCH_ARRAY_LANES]);
            slot.assume_init_ref()
        }
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.len.get() >= MAX_ROOTS
    }

    fn push_object(&self, object: JsObject) -> *const JsValue {
        let index = self.len.get();
        let Some(slot) = self.slots.get(index) else {
            return ptr::null();
        };
        let address = slot.get().cast::<JsValue>();
        // SAFETY: `object` is an owned `JsObject`. Convert its raw handle into
        // a tagged `JsValue` (preserving provenance) without dropping it, store
        // the bits into `ObjectRoots`, publish `len` so `ObjectRoots::trace`
        // keeps it alive, then drop the single `JsObject` root handle inline
        // (avoiding `#[cold] NanBoxedValue::drop_pointer`).
        let raw = object.into_raw();
        let value = ManuallyDrop::new(JsValue::from(unsafe { JsObject::from_raw(raw) }));
        unsafe { address.write(ptr::read(ptr::from_ref(&*value))) };
        self.len.set(index + 1);
        drop(unsafe { JsObject::from_raw(raw) });
        address
    }

    fn push_object_bits(&self, object: JsObject) -> u64 {
        let index = self.len.get();
        let Some(slot) = self.slots.get(index) else {
            return 0;
        };
        let address = slot.get().cast::<JsValue>();
        let raw = object.into_raw();
        let value = ManuallyDrop::new(JsValue::from(unsafe { JsObject::from_raw(raw) }));
        let bits = value.jit_bits();
        unsafe { address.write(ptr::read(ptr::from_ref(&*value))) };
        self.len.set(index + 1);
        drop(unsafe { JsObject::from_raw(raw) });
        bits
    }

    /// Stores an already-unrooted (`ref_count == 0`) tagged object word directly into
    /// `ObjectRoots` without bouncing `Gc` reference counts.
    ///
    /// # Safety
    ///
    /// `obj_bits` must be a valid `JsValue::JIT_FIRST_POINTER_TAG`-tagged pointer to a live,
    /// initialized `GcBox<ErasedVTableObject>` whose `ref_count` is already 0, and
    /// `!self.is_full()` must hold.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    unsafe fn push_object_bits_unrooted(&self, obj_bits: u64) -> *const JsValue {
        let index = self.len.get();
        debug_assert!(index < MAX_ROOTS);
        // SAFETY: Caller guarantees `index < MAX_ROOTS`.
        let slot = unsafe { self.slots.get_unchecked(index) };
        let address = slot.get().cast::<JsValue>();
        // SAFETY: `JsValue` on 64-bit NaN-boxed builds has the same layout as `u64`.
        unsafe { address.cast::<u64>().write(obj_bits) };
        self.len.set(index + 1);
        address
    }

    /// Stores an already-unrooted (`ref_count == 0`) tagged object word directly into
    /// `ObjectRoots` and returns `obj_bits`.
    ///
    /// # Safety
    ///
    /// See [`Self::push_object_bits_unrooted`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    unsafe fn push_object_bits_unrooted_raw(&self, obj_bits: u64) -> u64 {
        let index = self.len.get();
        // SAFETY: Caller guarantees `index < MAX_ROOTS`.
        unsafe { self.push_object_bits_unrooted_at(index, obj_bits) }
    }

    /// Stores `obj_bits` directly at pre-checked slot `index < MAX_ROOTS` and advances `len`.
    ///
    /// # Safety
    ///
    /// Caller guarantees `index == self.len.get() < MAX_ROOTS` and no intervening writes modified
    /// `self.len`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    unsafe fn push_object_bits_unrooted_at(&self, index: usize, obj_bits: u64) -> u64 {
        debug_assert!(index < MAX_ROOTS);
        // SAFETY: Caller guarantees `index < MAX_ROOTS`.
        let slot = unsafe { self.slots.get_unchecked(index) };
        // SAFETY: `JsValue` on 64-bit NaN-boxed builds has the same layout as `u64`.
        unsafe { slot.get().cast::<u64>().write(obj_bits) };
        self.len.set(index + 1);
        obj_bits
    }
}

struct ActivationInit {
    objects: *const ObjectRoots,
    context: *mut Context,
    tier: *mut Tier,
    boundary: *mut Boundary,
    max_depth: usize,
    tail_call_depth_limit: usize,
    recursion_budget: usize,
    remaining_stack: usize,
    frame_stack_cost: usize,
    tier_max_frame_stack: *const Cell<usize>,
    has_dynamic_target: bool,
    stack_floor: usize,
    profile: *const Profile,
    preemption_checks: bool,
    #[cfg(test)]
    collect: bool,
    const_gen: *mut u64,
    const_watch: *const ConstWatch,
    fast_gc: *mut u8,
}

impl Activation {
    /// Initializes every non-uninit field of `Activation` in place without
    /// copying the 16KB `RootSlots` array.
    fn init_in_place<'a>(slot: &'a mut MaybeUninit<Self>, init: &ActivationInit) -> &'a mut Self {
        const _: fn(&Activation) = |a| {
            let Activation {
                objects: _,
                context: _,
                tier: _,
                boundary: _,
                active_frame: _,
                active_environments: _,
                max_depth: _,
                tail_call_depth_limit: _,
                recursion_budget: _,
                remaining_stack: _,
                stack_base_depth: _,
                frame_stack_cost: _,
                tier_max_frame_stack: _,
                has_dynamic_target: _,
                stack_floor: _,
                profile: _,
                loop_entries: _,
                loop_iterations: _,
                loop_exits: _,
                preempted: _,
                preemption_checks: _,
                tail_call_bounced: _,
                stack_overflow: _,
                #[cfg(test)]
                    collect: _,
                exit_frames: _,
                construct_exit_indices: _,
                exit_environments: _,
                pending_exit_iterators: _,
                exit_iterators: _,
                exit_virtuals: _,
                call_exit: _,
                loop_deopt: _,
                mutated_global_object: _,
                mutated_global_index: _,
                deopted_ic_code: _,
                deopted_ic_pc: _,
                deopted_ic_allow_retry: _,
                deopted_input_code: _,
                deopted_input_argc: _,
                const_gen: _,
                const_watch: _,
                fast_gc: _,
                roots: _,
            } = a;
        };
        // SAFETY: every non-uninit field of `Activation` (including `roots.len`) is
        // initialized in-place here without copying the 16KB `RootSlots` array.
        unsafe {
            let ptr = slot.as_mut_ptr();
            (&raw mut (*ptr).objects).write(init.objects);
            (&raw mut (*ptr).context).write(init.context);
            (&raw mut (*ptr).tier).write(init.tier);
            (&raw mut (*ptr).boundary).write(init.boundary);
            (&raw mut (*ptr).active_frame).write(ptr::null());
            (&raw mut (*ptr).active_environments).write(ptr::null());
            (&raw mut (*ptr).max_depth).write(init.max_depth);
            (&raw mut (*ptr).tail_call_depth_limit).write(init.tail_call_depth_limit);
            (&raw mut (*ptr).recursion_budget).write(init.recursion_budget);
            (&raw mut (*ptr).remaining_stack).write(init.remaining_stack);
            (&raw mut (*ptr).stack_base_depth).write(0);
            (&raw mut (*ptr).frame_stack_cost).write(init.frame_stack_cost);
            (&raw mut (*ptr).tier_max_frame_stack).write(init.tier_max_frame_stack);
            (&raw mut (*ptr).has_dynamic_target).write(init.has_dynamic_target);
            (&raw mut (*ptr).stack_floor).write(init.stack_floor);
            (&raw mut (*ptr).profile).write(init.profile);
            (&raw mut (*ptr).loop_entries).write(Cell::new(0));
            (&raw mut (*ptr).loop_iterations).write(Cell::new(0));
            (&raw mut (*ptr).loop_exits).write(Cell::new(0));
            (&raw mut (*ptr).preempted).write(false);
            (&raw mut (*ptr).preemption_checks).write(init.preemption_checks);
            (&raw mut (*ptr).tail_call_bounced).write(false);
            (&raw mut (*ptr).stack_overflow).write(false);
            #[cfg(test)]
            (&raw mut (*ptr).collect).write(init.collect);
            (&raw mut (*ptr).exit_frames).write(Vec::new());
            (&raw mut (*ptr).construct_exit_indices).write(Vec::new());
            (&raw mut (*ptr).exit_environments).write(Vec::new());
            (&raw mut (*ptr).pending_exit_iterators).write(Vec::new());
            (&raw mut (*ptr).exit_iterators).write(Vec::new());
            (&raw mut (*ptr).exit_virtuals).write(Vec::new());
            (&raw mut (*ptr).call_exit).write(None);
            (&raw mut (*ptr).loop_deopt).write(None);
            (&raw mut (*ptr).mutated_global_object).write(0);
            (&raw mut (*ptr).mutated_global_index).write(0);
            (&raw mut (*ptr).deopted_ic_code).write(0);
            (&raw mut (*ptr).deopted_ic_pc).write(0);
            (&raw mut (*ptr).deopted_ic_allow_retry).write(0);
            (&raw mut (*ptr).deopted_input_code).write(0);
            (&raw mut (*ptr).deopted_input_argc).write(0);
            (&raw mut (*ptr).const_gen).write(init.const_gen);
            (&raw mut (*ptr).const_watch).write(init.const_watch);
            (&raw mut (*ptr).fast_gc).write(init.fast_gc);
            (&raw mut (*ptr).roots.len).write(Cell::new(0));
            slot.assume_init_mut()
        }
    }

    #[inline]
    pub(super) fn bump_const_gen(&self) {
        // SAFETY: `const_gen` points to `Tier::const_gen`'s heap-allocated `Cell<u64>`,
        // which stays live and single-threaded for the entire activation.
        unsafe {
            let next = (*self.const_gen).wrapping_add(1);
            *self.const_gen = if next == 0 { 1 } else { next };
        }
    }

    #[inline]
    pub(super) fn const_watch(&self) -> &ConstWatch {
        // SAFETY: `const_watch` points to `Tier::const_watch`'s heap-allocated `ConstWatch`,
        // which stays live and single-threaded for the entire activation.
        unsafe { &*self.const_watch }
    }

    #[inline]
    fn objects_is_full(&self) -> bool {
        // SAFETY: `objects` remains valid for the duration of the activation.
        unsafe { (*self.objects).is_full() }
    }

    fn push_object(&self, object: JsObject) -> *const JsValue {
        // SAFETY: `objects` remains valid for the duration of the activation.
        unsafe { (*self.objects).push_object(object) }
    }

    fn push_object_bits(&self, object: JsObject) -> u64 {
        // SAFETY: `objects` remains valid for the duration of the activation.
        unsafe { (*self.objects).push_object_bits(object) }
    }

    /// Pushes an already-unrooted (`ref_count == 0`) tagged `JsObject` word into `ObjectRoots`.
    ///
    /// # Safety
    ///
    /// See [`ObjectRoots::push_object_bits_unrooted`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    unsafe fn push_object_bits_unrooted(&self, obj_bits: u64) -> *const JsValue {
        // SAFETY: `objects` remains valid for the duration of the activation.
        unsafe { (*self.objects).push_object_bits_unrooted(obj_bits) }
    }

    /// Pushes an already-unrooted (`ref_count == 0`) tagged `JsObject` word into `ObjectRoots`
    /// and returns its tagged `JsValue` bits directly.
    ///
    /// # Safety
    ///
    /// See [`ObjectRoots::push_object_bits_unrooted_raw`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    unsafe fn push_object_bits_unrooted_raw(&self, obj_bits: u64) -> u64 {
        // SAFETY: `objects` remains valid for the duration of the activation.
        unsafe { (*self.objects).push_object_bits_unrooted_raw(obj_bits) }
    }

    fn push_value_bits(&self, value: JsValue) -> u64 {
        let bits = value.jit_bits();
        if (bits & JsValue::JIT_KIND_MASK) < JsValue::JIT_FIRST_POINTER_TAG {
            return bits;
        }
        if value.is_object() {
            let out = self.push_object_bits(value.into_object().expect("checked object"));
            if out == 0 { DEOPT_SENTINEL } else { out }
        } else if self.roots.push(value).is_null() {
            DEOPT_SENTINEL
        } else {
            bits
        }
    }

    fn push_root(&self, value: JsValue) -> *const JsValue {
        if value.is_object() {
            // SAFETY: `objects` remains valid for the duration of the activation.
            let objects = unsafe { &*self.objects };
            let index = objects.len.get();
            if let Some(slot) = objects.slots.get(index) {
                let address = slot.get().cast::<JsValue>();
                // SAFETY: `index` is uninitialized. Copy the tagged object word
                // with provenance into `ObjectRoots` and publish `len` before
                // dropping `value`.
                unsafe { address.write(ptr::read(ptr::from_ref(&value))) };
                objects.len.set(index + 1);
                drop(value);
                return address;
            }
        }
        self.roots.push(value)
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
        for lane in 0..SCRATCH_ARRAY_LANES {
            for slot in &self.scratch_slots[lane][..self.scratch_len[lane].get()] {
                let value = unsafe { (&*slot.get()).assume_init_ref() };
                if let Some(object) = value.as_object_borrowed() {
                    unsafe { Trace::trace(&*object, tracer) };
                }
            }
        }
    }

    unsafe fn trace_non_roots(&self) {}

    fn run_finalizer(&self) {}
}

struct FastCallCacheEntry {
    key: Key,
    artifact: Gc<Artifact>,
    for_fn_call: bool,
    strict: bool,
}

pub(crate) struct FastCallCache {
    entry: UnsafeCell<Option<FastCallCacheEntry>>,
    /// Code pointer of a verified non-intrinsic `NativeFunction::PointerFn` observed at this site,
    /// avoiding repeated `Intrinsic::of` scans on hot native/DOM calls.
    non_intrinsic_fn_ptr: Cell<usize>,
}

impl Default for FastCallCache {
    fn default() -> Self {
        Self {
            entry: UnsafeCell::new(None),
            non_intrinsic_fn_ptr: Cell::new(0),
        }
    }
}

impl Finalize for FastCallCache {}

// SAFETY: `FastCallCache` is single-threaded and only accessed while no JS is
// running inside `try_fast_call`; its cached `Gc<Artifact>` is traced here.
unsafe impl Trace for FastCallCache {
    unsafe fn trace(&self, tracer: &mut Tracer) {
        if let Some(entry) = unsafe { &*self.entry.get() } {
            unsafe { entry.artifact.trace(tracer) };
        }
    }

    unsafe fn trace_non_roots(&self) {
        if let Some(entry) = unsafe { &*self.entry.get() } {
            unsafe { entry.artifact.trace_non_roots() };
        }
    }

    fn run_finalizer(&self) {
        Finalize::finalize(self);
        if let Some(entry) = unsafe { &*self.entry.get() } {
            Trace::run_finalizer(&entry.artifact);
        }
    }
}

#[repr(C)]
struct SavedFrame {
    function: *const Function,
    inputs: *const Value,
    pc: usize,
    next_pc: usize,
    state: *const MaybeUninit<Value>,
    operands: usize,
    loop_iterations: MaybeUninit<u64>,
    live_registers: u64,
    fast_cache: *const FastCallCache,
}

struct RootSlots {
    len: Cell<usize>,
    slots: [UnsafeCell<MaybeUninit<JsValue>>; MAX_ROOTS],
}

impl RootSlots {
    #[inline]
    fn is_full(&self) -> bool {
        self.len.get() >= MAX_ROOTS
    }

    /// The generated read consumes this word immediately, before any other
    /// helper runs. A non-owning primitive can use the next slot as scratch
    /// without publishing a root or requiring a drop at the loop latch.
    fn read_result(&self, value: JsValue) -> *const JsValue {
        if (value.jit_bits() & JsValue::JIT_KIND_MASK) >= JsValue::JIT_FIRST_POINTER_TAG {
            return self.push(value);
        }
        let Some(slot) = self.slots.get(self.len.get()) else {
            return ptr::null();
        };
        let address = slot.get().cast::<JsValue>();
        // SAFETY: outside the live prefix, and this value owns no resources.
        unsafe { address.write(value) };
        address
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
    live_bits: *const u64,
    count: usize,
) {
    // SAFETY: `live_bits[..count]` holds every live boxed value in the current frame;
    // all caller frames and frame inputs only rely on roots below the respective bases.
    let live_bits = unsafe { std::slice::from_raw_parts(live_bits, count) };
    let threshold = MAX_ROOTS / 2;

    let objects = unsafe { &*(*activation).objects };
    let obj_prev = objects.len.get();
    if (obj_prev >= 64 || obj_prev.saturating_sub(object_base) >= 16) && obj_prev > object_base {
        let mut live_objs: ArrayVec<u64, { graph::MAX_LIVE_OWNERS }> = ArrayVec::new();
        for &bits in live_bits {
            if (bits & JsValue::JIT_KIND_MASK) == JsValue::JIT_FIRST_POINTER_TAG
                && !live_objs.contains(&bits)
            {
                live_objs.push(bits);
            }
        }
        if object_base + live_objs.len() < obj_prev {
            // `ObjectRoots` stores unowned raw object pointers (`Drop` is a no-op),
            // so directly writing the deduplicated live set into `object_base..`
            // strictly shrinks `objects.len` in O(live_objs.len()) without scanning
            // the entire `object_base..obj_prev` suffix.
            for (idx, &bits) in live_objs.iter().enumerate() {
                // SAFETY: `object_base + idx < obj_prev <= MAX_ROOTS`.
                unsafe {
                    objects.slots[object_base + idx]
                        .get()
                        .cast::<u64>()
                        .write(bits);
                }
            }
            objects.len.set(object_base + live_objs.len());
        } else {
            let mut write_idx = object_base;
            if !live_objs.is_empty() {
                for idx in object_base..obj_prev {
                    // SAFETY: `ObjectRoots` slots hold raw non-dropping object words.
                    let bits = unsafe { objects.slots[idx].get().cast::<u64>().read() };
                    if let Some(pos) = live_objs.iter().position(|&b| b == bits) {
                        live_objs.swap_remove(pos);
                        if write_idx != idx {
                            unsafe {
                                objects.slots[write_idx].get().cast::<u64>().write(bits);
                            }
                        }
                        write_idx += 1;
                        if live_objs.is_empty() {
                            break;
                        }
                    }
                }
            }
            objects.len.set(write_idx);
        }
    }

    let roots = unsafe { &(*activation).roots };
    let owned_prev = roots.len.get();
    if owned_prev >= threshold && owned_prev > owned_base {
        let mut live_owned: ArrayVec<u64, { graph::MAX_LIVE_OWNERS }> = ArrayVec::new();
        for &bits in live_bits {
            let kind = bits & JsValue::JIT_KIND_MASK;
            if kind > JsValue::JIT_FIRST_POINTER_TAG {
                if !live_owned.contains(&bits) {
                    live_owned.push(bits);
                }
            } else if kind == JsValue::JIT_FIRST_POINTER_TAG {
                // Migrate live `JsObject`s rooted in `RootSlots` into `ObjectRoots`
                // so `RootSlots` only holds refcounted non-object owned values.
                let obj_len = objects.len.get();
                if obj_len < MAX_ROOTS {
                    let already_rooted = (0..obj_len).rev().any(|i| unsafe {
                        objects.slots.get_unchecked(i).get().cast::<u64>().read() == bits
                    });
                    if !already_rooted {
                        unsafe {
                            objects
                                .slots
                                .get_unchecked(obj_len)
                                .get()
                                .cast::<u64>()
                                .write(bits);
                        }
                        objects.len.set(obj_len + 1);
                    }
                } else if !live_owned.contains(&bits) {
                    live_owned.push(bits);
                }
            }
        }
        let mut write_idx = owned_base;
        for idx in owned_base..owned_prev {
            // SAFETY: `idx` is initialized and stores a NaN-boxed `JsValue` word.
            let bits = unsafe { roots.slots[idx].get().cast::<u64>().read() };
            if let Some(pos) = live_owned.iter().position(|&b| b == bits) {
                live_owned.swap_remove(pos);
                if write_idx != idx {
                    // SAFETY: `idx` is initialized and moved out; `write_idx < idx`
                    // has already been dropped or moved out in an earlier iteration.
                    unsafe {
                        let value = (*roots.slots[idx].get()).assume_init_read();
                        roots.slots[write_idx].get().cast::<JsValue>().write(value);
                    }
                }
                write_idx += 1;
            } else {
                // SAFETY: `idx` is initialized and no longer needed (or a duplicate).
                unsafe { (*roots.slots[idx].get()).assume_init_drop() };
            }
        }
        roots.len.set(write_idx);
    }
}

/// If `result_bits` is rooted in the callee's suffix, move one matching root to
/// the first slot so the caller can truncate the rest.
///
/// # Safety
/// All slots must be initialized and no collection or other access may intervene.
unsafe fn retain_returned_root_bits(
    slots: &[UnsafeCell<MaybeUninit<JsValue>>],
    result_bits: u64,
) -> usize {
    for idx in (0..slots.len()).rev() {
        // SAFETY: `slots[idx]` is initialized and stores a NaN-boxed `JsValue` word.
        let bits = unsafe { slots[idx].get().cast::<u64>().read() };
        if bits == result_bits {
            if idx != 0 {
                // SAFETY: Both slots are initialized.
                unsafe { ptr::swap(slots[0].get(), slots[idx].get()) };
            }
            return 1;
        }
    }
    0
}

extern "C" fn release_call_roots(
    activation: *mut Activation,
    object_base: usize,
    owned_base: usize,
    result_bits: u64,
) {
    // SAFETY: The activation and both root arrays remain live. Only the
    // returned value can refer to a slot published by this callee.
    let activation = unsafe { &*activation };
    let kind = result_bits & JsValue::JIT_KIND_MASK;
    let objects = unsafe { &*activation.objects };
    let obj_count = objects.len.get();
    if obj_count > object_base {
        if kind == JsValue::JIT_FIRST_POINTER_TAG {
            // SAFETY: `object_base < obj_count <= MAX_ROOTS`, and `ObjectRoots` stores
            // raw uncounted `JsObject` words with no `Drop`, so writing `result_bits`
            // directly preserves the returned object in O(1) without scanning the suffix.
            unsafe {
                objects
                    .slots
                    .get_unchecked(object_base)
                    .get()
                    .cast::<u64>()
                    .write(result_bits);
            }
            objects.len.set(object_base + 1);
        } else {
            objects.len.set(object_base);
        }
    }
    let roots = &activation.roots;
    let owned_count = roots.len.get();
    if owned_count > owned_base {
        let kept = match kind.cmp(&JsValue::JIT_FIRST_POINTER_TAG) {
            std::cmp::Ordering::Equal => {
                // Migrate returned `JsObject`s from `RootSlots` into `ObjectRoots` so
                // `RootSlots` shrinks cleanly back to `owned_base` instead of leaking
                // slots until `roots.len >= MAX_ROOTS / 2` triggers `release_call_roots`
                // on every call in the call tree.
                let obj_len = objects.len.get();
                if obj_len < MAX_ROOTS {
                    let already_at_top = obj_len > 0
                        && unsafe {
                            objects
                                .slots
                                .get_unchecked(obj_len - 1)
                                .get()
                                .cast::<u64>()
                                .read()
                        } == result_bits;
                    if !already_at_top {
                        unsafe {
                            objects
                                .slots
                                .get_unchecked(obj_len)
                                .get()
                                .cast::<u64>()
                                .write(result_bits);
                        }
                        objects.len.set(obj_len + 1);
                    }
                    0
                } else {
                    unsafe {
                        retain_returned_root_bits(
                            &roots.slots[owned_base..owned_count],
                            result_bits,
                        )
                    }
                }
            }
            std::cmp::Ordering::Greater => unsafe {
                retain_returned_root_bits(&roots.slots[owned_base..owned_count], result_bits)
            },
            std::cmp::Ordering::Less => 0,
        };
        roots.truncate(owned_base + kept);
    }
}

extern "C" fn clone_root(activation: *mut Activation, bits: u64) -> *const JsValue {
    // SAFETY: `bits` is a live `JsValue` word and the activation owns its root
    // storage for the entire generated call chain.
    let value = unsafe { Value::from_bits(bits).clone_value() };
    unsafe { (&*activation).roots.push(value) }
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
    vtable_tag: u32,
    realm: Realm,
    realm_raw: usize,
    #[unsafe_ignore_trace]
    array_alloc: Option<crate::object::JitInlineTemplate<crate::builtins::Array>>,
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
        ordinary.realm().watch_jit_globals(&code)?;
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
        let (primary_object, primary_callee_bits) =
            if ordinary.environments.len() == 0 && !code.has_function_scope() {
                (value.as_object(), Some(value.jit_bits()))
            } else {
                (None, None)
            };
        let vtable_tag = OrdinaryFunction::jit_vtable_tag(code.has_prototype_property());
        let realm = ordinary.realm().clone();
        let realm_raw = realm.jit_identity();
        let array_alloc =
            JsObject::jit_inline_array_template(realm.intrinsics().templates().array().shape());
        Some(Self {
            key,
            code,
            code_raw,
            _lazy_code: lazy_code,
            lazy_code_raw,
            primary_object,
            primary_callee_bits,
            vtable_tag,
            plan,
            literals,
            realm,
            realm_raw,
            array_alloc,
            runnable: ordinary.script_or_module.clone(),
        })
    }

    fn code(&self) -> &CodeBlock {
        &self.code
    }

    fn prefers_indexed_scan(&self, backend_id: u64) -> bool {
        self.plan.has_loop_count
            && self.code().jit_admission(backend_id)
                == crate::vm::JitAdmissionState::ActiveIndexedScan
    }

    fn is_constant_namespace_object(&self, obj: &JsObject, depth: u8) -> bool {
        if depth == 0 || !obj.uses_ordinary_property_reads() || !obj.is_ordinary() {
            return false;
        }
        let object_proto = self.realm.intrinsics().constructors().object().prototype();
        let Ok(borrowed) = obj.try_borrow() else {
            return false;
        };
        if !borrowed
            .prototype()
            .as_ref()
            .is_some_and(|proto| JsObject::equals(proto, &object_proto))
        {
            return false;
        }
        let props = borrowed.properties();
        if !props.indexed_properties().is_known_empty() || props.storage.len() > 64 {
            return false;
        }
        // Only treat plain namespace objects (e.g. `Flog.RayTracer`, `Direction`) as constant
        // snapshots; never pin arbitrary mutable data graphs (like a global tree or cache) in
        // compiled JIT artifacts, which would leak them after the global is cleared.
        props.storage.iter().all(|value| {
            value.is_null_or_undefined()
                || value.is_boolean()
                || value.is_number()
                || value.is_string()
                || value.is_symbol()
                || value.as_object_borrowed().is_some_and(|child| {
                    child.is_callable()
                        || JsObject::equals(&child, &self.realm.intrinsics().objects().math())
                        || (!JsObject::equals(&child, obj)
                            && self.is_constant_namespace_object(&child, depth - 1))
                })
        })
    }

    fn snapshot_constant_value(&self, value: &JsValue) -> Option<Box<JsValue>> {
        let keep = value.is_string()
            || value.is_symbol()
            || value.as_object_borrowed().is_some_and(|obj| {
                obj.is_callable()
                    || JsObject::equals(&obj, &self.realm.intrinsics().objects().math())
                    || self.is_constant_namespace_object(&obj, 3)
            });
        keep.then(|| Box::new(value.clone()))
    }

    fn const_object_slot(
        &self,
        object: &JsObject,
        key: &PropertyKey,
    ) -> Option<(GlobalSlot, ConstSlotValue)> {
        if !matches!(key, PropertyKey::String(_)) || !object.uses_ordinary_property_reads() {
            return None;
        }
        let object_bits = JsValue::from(object.clone()).jit_bits();
        let borrowed = object.try_borrow().ok()?;
        let slot = borrowed.shape().lookup(key)?;
        if slot
            .attributes
            .intersects(SlotAttributes::PROTOTYPE | SlotAttributes::GET | SlotAttributes::SET)
        {
            return None;
        }
        let current = borrowed.properties().storage.get(slot.index as usize)?;
        let value = if current.is_null_or_undefined() || current.is_boolean() || current.is_number()
        {
            ConstSlotValue::Primitive(current.jit_bits())
        } else {
            // A constructor can own enum-like instances with its own
            // prototype. Only retain flat, ordinary records here. The same
            // identity, shape and slot guards as plain namespaces still
            // protect the constructor and each subsequent field read.
            let snapshot = self.snapshot_constant_value(current).or_else(|| {
                if !OrdinaryFunction::is_function_object(object) {
                    return None;
                }
                let prototype = borrowed
                    .properties()
                    .get_own_named_data_property_value(&PROTOTYPE.into())?
                    .as_object_borrowed()?;
                let child = current.as_object_borrowed()?;
                if !child.is_ordinary() || !child.has_ordinary_internal_methods() {
                    return None;
                }
                let record = child.try_borrow().ok()?;
                let props = record.properties();
                (record.shape().is_shared()
                    && record.shape().has_prototype(&prototype)
                    && props.indexed_properties().is_known_empty()
                    && props.storage.len() <= 8
                    && props.storage.iter().all(|v| !v.is_object()))
                .then(|| Box::new(current.clone()))
            })?;
            ConstSlotValue::Snapshot(snapshot)
        };
        Some((
            GlobalSlot {
                object: (object_bits & JsValue::JIT_POINTER_MASK) as usize,
                field: NativeNamedSlot::new(borrowed.shape(), slot.index),
            },
            value,
        ))
    }

    fn global_slot(&self, cache: usize) -> Option<GlobalSlot> {
        self.global_slot_in(self.code(), cache)
    }

    fn global_slot_with_snapshot(
        &self,
        cache: usize,
    ) -> Option<(GlobalSlot, Option<Box<JsValue>>)> {
        let object = self.realm.global_object();
        if !object.uses_ordinary_property_reads() {
            return None;
        }
        let object_bits = JsValue::from(object.clone()).jit_bits();
        let object = object.try_borrow().ok()?;
        let key = self.code().ic[cache].name.clone().into();
        let slot = object.shape().lookup(&key)?;
        if slot.attributes.is_accessor_descriptor() {
            return None;
        }
        let current = object.properties().storage.get(slot.index as usize)?;
        let snapshot = self.snapshot_constant_value(current);
        Some((
            GlobalSlot {
                object: (object_bits & JsValue::JIT_POINTER_MASK) as usize,
                field: NativeNamedSlot::new(object.shape(), slot.index),
            },
            snapshot,
        ))
    }

    fn global_primitive_const(&self, cache: usize) -> Option<(GlobalSlot, u64)> {
        let object = self.realm.global_object();
        if !object.uses_ordinary_property_reads() {
            return None;
        }
        let object_bits = JsValue::from(object.clone()).jit_bits();
        let object = object.try_borrow().ok()?;
        let key = self.code().ic[cache].name.clone().into();
        let slot = object.shape().lookup(&key)?;
        if slot.attributes.is_accessor_descriptor() {
            return None;
        }
        let current = object.properties().storage.get(slot.index as usize)?;
        if !(current.is_null_or_undefined() || current.is_boolean() || current.as_i32().is_some()) {
            return None;
        }
        Some((
            GlobalSlot {
                object: (object_bits & JsValue::JIT_POINTER_MASK) as usize,
                field: NativeNamedSlot::new(object.shape(), slot.index),
            },
            current.jit_bits(),
        ))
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
        if object.shape().is_shared() {
            object.shape().observe_slot_any(slot.index);
        }
        Some(GlobalSlot {
            object: (object_bits & JsValue::JIT_POINTER_MASK) as usize,
            field: NativeNamedSlot::new(object.shape(), slot.index),
        })
    }

    fn string_prototype_slot(&self, cache: usize) -> Option<(GlobalSlot, Option<Box<JsValue>>)> {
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
        let current = object.properties().storage.get(slot.index as usize)?;
        let snapshot = self.snapshot_constant_value(current);
        Some((
            GlobalSlot {
                object: (object_bits & JsValue::JIT_POINTER_MASK) as usize,
                field: NativeNamedSlot::new(object.shape(), slot.index),
            },
            snapshot,
        ))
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

enum ConstSlotValue {
    Primitive(u64),
    Snapshot(Box<JsValue>),
}

/// Indirection cell for separately compiled native call targets.
///
/// Storing the active entry pointer here instead of a `Gc<Artifact>` edge lets
/// mutually recursive functions call each other without needing caller
/// recompilation when a callee installs a new version.
struct NativeTarget {
    entry: Cell<usize>,
    pure_entry: Cell<usize>,
    no_gc_entry: Cell<usize>,
    recursive: Cell<bool>,
    materializes: Cell<bool>,
    allocates_gc: Cell<bool>,
}

impl NativeTarget {
    fn new() -> Self {
        Self {
            entry: Cell::new(0),
            pure_entry: Cell::new(0),
            no_gc_entry: Cell::new(0),
            recursive: Cell::new(false),
            materializes: Cell::new(false),
            allocates_gc: Cell::new(false),
        }
    }

    fn entry_ptr(&self) -> *const usize {
        self.entry.as_ptr()
    }

    fn pure_entry_ptr(&self) -> *const usize {
        self.pure_entry.as_ptr()
    }

    fn no_gc_entry_ptr(&self) -> *const usize {
        self.no_gc_entry.as_ptr()
    }

    fn is_active(&self) -> bool {
        self.entry.get() != 0
    }

    fn is_pure_active(&self) -> bool {
        self.pure_entry.get() != 0
    }

    fn is_no_gc_active(&self) -> bool {
        self.no_gc_entry.get() != 0
    }
}

/// Summary of fixed global-object slots a shape-preserving function may write.
#[derive(Clone, Debug, PartialEq, Eq)]
enum WrittenGlobals {
    /// Writes at most these `(global_object_addr, slot_index)` pairs.
    Slots(Vec<(usize, u32)>),
    /// May write arbitrary global slots.
    All,
}

impl WrittenGlobals {
    const MAX_TRACKED: usize = 8;

    const fn empty() -> Self {
        Self::Slots(Vec::new())
    }

    const fn is_empty(&self) -> bool {
        matches!(self, Self::Slots(slots) if slots.is_empty())
    }

    fn insert(&mut self, slot: (usize, u32)) {
        if let Self::Slots(slots) = self
            && !slots.contains(&slot)
        {
            if slots.len() >= Self::MAX_TRACKED {
                *self = Self::All;
            } else {
                slots.push(slot);
            }
        }
    }

    fn union_with(&mut self, other: &Self) {
        match other {
            Self::All => *self = Self::All,
            Self::Slots(slots) => {
                for &slot in slots {
                    self.insert(slot);
                }
            }
        }
    }

    fn contains(&self, slot: (usize, u32)) -> bool {
        match self {
            Self::All => true,
            Self::Slots(slots) => slots.contains(&slot),
        }
    }

    fn is_subset_of(&self, superset: &Self) -> bool {
        match (self, superset) {
            (_, Self::All) => true,
            (Self::All, Self::Slots(_)) => false,
            (Self::Slots(sub), Self::Slots(sup)) => sub.iter().all(|slot| sup.contains(slot)),
        }
    }
}

/// Summary of own property names written by speculative shared-shape stores in
/// a shape-preserving function (and its callees). Used to keep `transient_shared`
/// loads and `slot_cache` entries alive across calls that only mutate disjoint
/// property names, and to clobber shared global/inherited caches when needed.
#[derive(Clone, Debug, PartialEq, Eq)]
enum WrittenProperties {
    Names(Vec<JsString>),
    All,
}

impl WrittenProperties {
    const MAX_TRACKED: usize = 16;

    const fn empty() -> Self {
        Self::Names(Vec::new())
    }

    fn is_empty(&self) -> bool {
        matches!(self, Self::Names(names) if names.is_empty())
    }

    fn insert(&mut self, name: &JsString) {
        if let Self::Names(names) = self
            && !names.contains(name)
        {
            if names.len() >= Self::MAX_TRACKED {
                *self = Self::All;
            } else {
                names.push(name.clone());
            }
        }
    }

    fn union_with(&mut self, other: &Self) {
        match other {
            Self::All => *self = Self::All,
            Self::Names(names) => {
                for name in names {
                    self.insert(name);
                }
            }
        }
    }

    fn contains(&self, name: &JsString) -> bool {
        match self {
            Self::All => true,
            Self::Names(names) => names.contains(name),
        }
    }

    fn is_subset_of(&self, superset: &Self) -> bool {
        match (self, superset) {
            (_, Self::All) => true,
            (Self::All, Self::Names(_)) => false,
            (Self::Names(sub), Self::Names(sup)) => sub.iter().all(|name| sup.contains(name)),
        }
    }
}

/// Immutable ABI contract for calling a shape-preserving artifact's lean
/// internal entry directly from another optimizing-JIT function (`Call::Native`)
/// without spilling `[this, callee, args...]` or running the external wrapper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LeanContract {
    pub(super) primary_callee_bits: u64,
    pub(super) arguments: usize,
    pub(super) inline_stack: usize,
    pub(super) inline_depth: usize,
    pub(super) root_poison_addr: usize,
    pub(super) clean_env_gen: Option<u64>,
    pub(super) passes_holder_in_second: bool,
    pub(super) needs_field_rep_check: bool,
    pub(super) needs_const_deps_check: bool,
}

impl LeanContract {
    const fn compatible_with(self, existing: Self) -> bool {
        self.primary_callee_bits == existing.primary_callee_bits
            && self.arguments == existing.arguments
            && self.inline_stack <= existing.inline_stack
            && self.inline_depth <= existing.inline_depth
            && self.passes_holder_in_second == existing.passes_holder_in_second
            && (!self.needs_field_rep_check || existing.needs_field_rep_check)
            && (!self.needs_const_deps_check || existing.needs_const_deps_check)
            && (self.root_poison_addr == 0
                || (self.root_poison_addr == existing.root_poison_addr
                    && match (self.clean_env_gen, existing.clean_env_gen) {
                        (Some(a), Some(b)) => a == b,
                        (None, None) => true,
                        _ => false,
                    }))
    }
}

/// Indirection cell for a shape-preserving native callee with an immutable
/// `written_globals` / `written_properties` contract. If a callee ever loses
/// `preserves_shapes` or expands its written set, this cell is retired
/// (`entry = 0`, `retired = true`) so any active caller immediately bails out
/// safely and recompiles against the updated contract.
struct ShapeTarget {
    entry: Cell<usize>,
    lean_entry: Cell<usize>,
    lean_contract: Option<LeanContract>,
    lean_artifact: Cell<*const Artifact>,
    retired: Cell<bool>,
    may_allocate_gc: bool,
    written_globals: WrittenGlobals,
    written_properties: WrittenProperties,
    written_captured: WrittenProperties,
    return_type: Cell<graph::KnownType>,
}

impl ShapeTarget {
    const fn new(
        written_globals: WrittenGlobals,
        written_properties: WrittenProperties,
        written_captured: WrittenProperties,
        return_type: graph::KnownType,
    ) -> Self {
        Self {
            entry: Cell::new(0),
            lean_entry: Cell::new(0),
            lean_contract: None,
            lean_artifact: Cell::new(ptr::null()),
            retired: Cell::new(false),
            may_allocate_gc: true,
            written_globals,
            written_properties,
            written_captured,
            return_type: Cell::new(return_type),
        }
    }

    #[allow(clippy::too_many_arguments)]
    const fn with_entry(
        entry: usize,
        lean_entry: usize,
        lean_contract: Option<LeanContract>,
        lean_artifact: *const Artifact,
        may_allocate_gc: bool,
        written_globals: WrittenGlobals,
        written_properties: WrittenProperties,
        written_captured: WrittenProperties,
        return_type: graph::KnownType,
    ) -> Self {
        Self {
            entry: Cell::new(entry),
            lean_entry: Cell::new(lean_entry),
            lean_contract,
            lean_artifact: Cell::new(lean_artifact),
            retired: Cell::new(false),
            may_allocate_gc,
            written_globals,
            written_properties,
            written_captured,
            return_type: Cell::new(return_type),
        }
    }

    const fn entry_ptr(&self) -> *const usize {
        self.entry.as_ptr()
    }

    const fn lean_entry_ptr(&self) -> *const usize {
        self.lean_entry.as_ptr()
    }

    const fn lean_contract(&self) -> Option<LeanContract> {
        self.lean_contract
    }

    fn is_active(&self) -> bool {
        self.entry.get() != 0
    }

    fn is_lean_active(&self) -> bool {
        self.lean_entry.get() != 0
    }

    fn clear_lean(&self) {
        self.lean_entry.set(0);
        self.lean_artifact.set(ptr::null());
    }

    fn retire(&self) {
        self.entry.set(0);
        self.lean_entry.set(0);
        self.lean_artifact.set(ptr::null());
        self.retired.set(true);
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
    lean_entry: usize,
    #[unsafe_ignore_trace]
    lean_contract: Option<LeanContract>,
    #[unsafe_ignore_trace]
    target: Rc<NativeTarget>,
    #[unsafe_ignore_trace]
    shape_target: OnceCell<Rc<ShapeTarget>>,
    depth: usize,
    stack: usize,
    frame_stack: usize,
    inline_stack: usize,
    recursive: bool,
    materializes: bool,
    may_allocate_gc: bool,
    needs_vm_frame: bool,
    lazy_vm_env: bool,
    unvirtualized_local_closures: bool,
    pure_constructor: bool,
    preserves_shapes: bool,
    stable_shape_preservation: bool,
    #[unsafe_ignore_trace]
    written_globals: WrittenGlobals,
    #[unsafe_ignore_trace]
    written_properties: WrittenProperties,
    #[unsafe_ignore_trace]
    written_captured: WrittenProperties,
    #[unsafe_ignore_trace]
    return_type: graph::KnownType,
    reclaims_roots: bool,
    retains_frame: bool,
    preemption_checks: bool,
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
        self.materializes || self.needs_vm_frame
    }

    const fn eager_vm_frame(&self) -> bool {
        self.needs_vm_frame && !self.lazy_vm_env
    }

    fn disable(&self) {
        self.enabled.set(0);
        if self.target.entry.get() == self.entry as usize {
            self.target.entry.set(0);
        }
        if self.target.pure_entry.get() == self.entry as usize {
            self.target.pure_entry.set(0);
        }
        if self.target.no_gc_entry.get() == self.entry as usize {
            self.target.no_gc_entry.set(0);
        }
        if let Some(shape_target) = self.shape_target.get()
            && shape_target.entry.get() == self.entry as usize
        {
            shape_target.entry.set(0);
            shape_target.clear_lean();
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
        (*activation.objects).len.set(object_base);
        activation.roots.truncate(owned_base);
        activation.exit_frames.clear();
        activation.construct_exit_indices.clear();
        activation.exit_environments.clear();
        activation.pending_exit_iterators.clear();
        activation.exit_iterators.clear();
        activation.exit_virtuals.clear();
        activation.call_exit = None;
    }
}

/// Static exit information passed as one machine word. The low half is the
/// bytecode PC, the high half holds the operand count and frame flags.
/// A suspended caller can have fewer operands than the resumed instruction
/// expects because its callee has not supplied a result yet.
#[repr(transparent)]
#[derive(Clone, Copy)]
struct ExitSite(u64);

impl ExitSite {
    const CONSTRUCT: u64 = 1 << 63;

    const PACKED_INPUTS: u64 = 1 << 62;

    fn new(pc: u32, operands: usize, construct: bool, packed_inputs: bool) -> Self {
        const { assert!(graph::MAX_OPERANDS < 1 << 30) };
        assert!(operands <= graph::MAX_OPERANDS);
        let flags = if construct { Self::CONSTRUCT } else { 0 }
            | if packed_inputs {
                Self::PACKED_INPUTS
            } else {
                0
            };
        Self(u64::from(pc) | ((operands as u64) << 32) | flags)
    }

    const fn pc(self) -> u32 {
        self.0 as u32
    }

    const fn operands(self) -> usize {
        ((self.0 & !(Self::CONSTRUCT | Self::PACKED_INPUTS)) >> 32) as usize
    }

    const fn packed_inputs(self) -> bool {
        self.0 & Self::PACKED_INPUTS != 0
    }

    const fn is_construct(self) -> bool {
        self.0 & Self::CONSTRUCT != 0
    }
}

extern "C" fn record_exit_array_iterator(
    activation: *mut Activation,
    arr_bits: u64,
    next_idx: u64,
    val_bits: u64,
    done: u8,
) {
    // SAFETY: `activation`, `arr_bits`, and `val_bits` are live during cold exit capture.
    let activation = unsafe { &mut *activation };
    let array = unsafe { Value::from_bits(arr_bits).clone_value() }
        .into_object()
        .expect("for-of array iterator receiver");
    let last_value = unsafe { Value::from_bits(val_bits).clone_value() };
    activation.pending_exit_iterators.push(ExitArrayIterator {
        array,
        next_index: next_idx,
        last_value,
        done: done != 0,
    });
}

extern "C" fn capture_exit_frame<const LOOP_DEOPT: bool>(
    activation: *mut Activation,
    function: *const Function,
    inputs: *const Value,
    state: *const JsValue,
    site: ExitSite,
    loop_iterations: u64,
) {
    // SAFETY: The emitter keeps the function, inputs and spilled values
    // live until this helper has copied the frame into owning storage.
    let activation = unsafe { &mut *activation };
    if !LOOP_DEOPT
        && let Some(boundary) = unsafe { activation.boundary.as_ref() }
        && boundary.outcome.is_some()
        && !boundary.resumed_nested
    {
        activation.pending_exit_iterators.clear();
        return;
    }
    let function = unsafe { &*function };
    let deopt = LOOP_DEOPT.then(|| {
        activation
            .loop_deopt
            .take()
            .expect("loop deopt metadata set before DEOPT_RESUME_CODE")
    });
    // SAFETY: Ordinary exits spill live registers and the operand stack.
    // Loop exits spill every register and supply the stack in `deopt`.
    let snapshot =
        unsafe { Snapshot::capture(function, inputs, state, site, loop_iterations, deopt) };
    if !LOOP_DEOPT
        && !activation.preempted
        && !activation.tail_call_bounced
        && activation.exit_frames.is_empty()
    {
        let call = function
            .plan
            .call_argument_count(snapshot.pc)
            .map(|argc| (argc, false))
            .or_else(|| {
                function
                    .plan
                    .construct_argument_count(snapshot.pc)
                    .map(|argc| (argc, true))
            });
        if let Some((arguments, is_construct)) = call {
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
    let idx = activation.exit_frames.len();
    if function.plan.needs_vm_frame
        && (LOOP_DEOPT || !(function.plan.lazy_vm_env && snapshot.pc == 0))
        && let Some(environments) = unsafe { activation.active_environments.as_ref() }
    {
        activation
            .exit_environments
            .push((idx, environments.clone()));
    }
    if site.is_construct() {
        activation.construct_exit_indices.push(idx);
    }
    if !activation.pending_exit_iterators.is_empty() {
        let iters = std::mem::take(&mut activation.pending_exit_iterators);
        activation.exit_iterators.push((idx, iters));
    }
    activation.exit_frames.push(snapshot);
}

extern "C" fn mark_top_exit_frame_construct(activation: *mut Activation) {
    // SAFETY: called only on the cold failure path of a native general
    // constructor call, before the enclosing caller frame is captured.
    let activation = unsafe { &mut *activation };
    if let Some(idx) = activation.exit_frames.len().checked_sub(1) {
        activation.construct_exit_indices.push(idx);
    }
}

fn binding_references(
    function: &Function,
    bindings: &[graph::BindingRef],
) -> ArrayVec<BindingReference, { graph::MAX_BINDINGS }> {
    let code = function.code();
    bindings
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
    unsafe fn capture(
        function: &Function,
        inputs: *const Value,
        state: *const JsValue,
        site: ExitSite,
        loop_iterations: u64,
        deopt: Option<LoopDeopt>,
    ) -> Self {
        let registers = function.code().register_count as usize;
        let count = function.key.arguments + 2;
        let inputs = if site.packed_inputs() {
            // SAFETY: The emitter spilled exactly one borrowed word per input.
            unsafe { std::slice::from_raw_parts(inputs.cast::<JsValue>(), count) }.to_vec()
        } else {
            // SAFETY: Existing call records and virtual arguments use full pairs.
            unsafe { std::slice::from_raw_parts(inputs, count) }
                .iter()
                .map(|value| unsafe { value.clone_value() })
                .collect()
        };
        let pc = deopt.as_ref().map_or_else(|| site.pc(), |deopt| deopt.pc);
        let (live, bindings) = function.plan.exit_layout(pc);
        // Loop kernels determine the resume PC at runtime and spill all
        // registers. Ordinary exits know the mask and omit dead registers.
        let mut packed = 0;
        let registers = (0..registers)
            .map(|index| {
                if live & (1_u64 << index) == 0 {
                    return JsValue::undefined();
                }
                let slot = if deopt.is_some() { index } else { packed };
                packed += 1;
                // SAFETY: The emitter uses this same mask for the packed layout.
                // The activation holds each value live until we finish cloning.
                unsafe { (&*state.add(slot)).clone() }
            })
            .collect();
        let (operands, accumulator) = if let Some(deopt) = deopt {
            (deopt.operands, JsValue::undefined())
        } else {
            // SAFETY: Ordinary exits spill the contiguous operand stack and
            // accumulator immediately after the packed register words.
            let base = unsafe { state.add(packed) };
            let operands = unsafe { std::slice::from_raw_parts(base, site.operands()) }.to_vec();
            let accumulator = unsafe { (&*base.add(site.operands())).clone() };
            (operands, accumulator)
        };
        Self {
            inputs,
            registers,
            operands,
            bindings: binding_references(function, bindings),
            accumulator,
            loop_iterations,
            pc,
        }
    }

    fn restore(
        mut self,
        ctx: &mut Context,
        entry: bool,
        is_construct: bool,
        environments: Option<EnvironmentStack>,
    ) {
        let argument_count = self.inputs.len() - 2;
        let object = self.inputs[1].as_object().expect("ordinary callee");
        let object_this = self.inputs[0].is_object();
        if !entry {
            for input in std::mem::take(&mut self.inputs) {
                ctx.vm.stack.push(input);
            }
        }
        // A resumed frame has already executed the argument prologue.
        // Use the boxed entry's parameter layout when available, or each
        // restored recursive frame would consume extra argument slots.
        let reuse = !is_construct
            && object
                .downcast_ref::<OrdinaryFunction>()
                .is_some_and(|f| self.pc >= f.codeblock().argument_prologue_end);
        if reuse {
            prepare_frame_with_layout::<true>(
                ctx,
                &object,
                argument_count,
                object_this,
                is_construct,
            );
        } else {
            prepare_frame(ctx, &object, argument_count, object_this, is_construct);
        }
        if let Some(environments) = environments {
            *ctx.vm.frame_mut().environments_mut() = environments;
        }
        self.restore_state(ctx, Vec::new());
    }

    fn restore_with_iterators(
        self,
        ctx: &mut Context,
        entry: bool,
        is_construct: bool,
        environments: Option<EnvironmentStack>,
        iterators: Vec<ExitArrayIterator>,
    ) {
        self.restore(ctx, entry, is_construct, environments);
        if !iterators.is_empty() {
            restore_exit_iterators(ctx, iterators);
        }
    }

    fn restore_state(self, ctx: &mut Context, iterators: Vec<ExitArrayIterator>) {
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
        if !iterators.is_empty() {
            restore_exit_iterators(ctx, iterators);
        }
    }
}

fn restore_exit_iterators(ctx: &mut Context, iterators: Vec<ExitArrayIterator>) {
    use crate::{
        builtins::{
            array::ArrayIterator,
            iterable::{IteratorRecord, create_iter_result_object},
        },
        property::{PropertyKey, PropertyNameKind},
    };

    let iter_proto = ctx.intrinsics().objects().iterator_prototypes().array();
    let next_key: PropertyKey = crate::js_string!("next").into();
    let next_method = iter_proto
        .borrow()
        .properties()
        .shape
        .lookup(&next_key)
        .map_or_else(JsValue::undefined, |slot| {
            iter_proto.borrow().properties().storage[slot.index as usize].clone()
        });
    for iter in iterators {
        let arr_opt = (!iter.done).then_some(iter.array);
        let iterator_obj = ArrayIterator::create_array_iterator_at(
            arr_opt,
            PropertyNameKind::Value,
            iter.next_index,
            ctx,
        );
        let last_result = create_iter_result_object(iter.last_value, iter.done, ctx)
            .into_object()
            .expect("iterator result object");
        let record =
            IteratorRecord::from_parts(iterator_obj, next_method.clone(), iter.done, last_result);
        ctx.vm.push_iterator(record);
    }
}

fn prepare_frame(
    ctx: &mut Context,
    object: &JsObject,
    argc: usize,
    object_this: bool,
    is_construct: bool,
) {
    prepare_frame_with_layout::<false>(ctx, object, argc, object_this, is_construct);
}

fn prepare_frame_with_layout<const BOXED: bool>(
    ctx: &mut Context,
    object: &JsObject,
    argc: usize,
    object_this: bool,
    is_construct: bool,
) {
    let ordinary = object
        .downcast_ref::<OrdinaryFunction>()
        .expect("ordinary callee");
    let normalized = ordinary.codeblock().this_mode != ThisMode::Lexical
        && (ordinary.codeblock().strict() || object_this);
    prepare_function_call::<BOXED>(
        object,
        ordinary,
        argc,
        &mut InternalMethodCallContext::new(ctx),
    )
    .expect("optimized entry reserved the complete interpreter frame chain");
    let frame = ctx.vm.frame_mut();
    frame.mark_jit_entry_attempted();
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
        // SAFETY: The emitter initialized each register in the mask and its
        // original owner remains live while the frame is suspended.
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
            let (_, bindings) = function.plan.exit_layout(pc);
            for binding in binding_references(function, bindings) {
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
    StackOverflow,
    Status(u64),
}

enum Dispatch {
    Complete(Outcome),
    Materialize(PreparedEntry),
}

struct PreparedEntry {
    key: Key,
    artifact: Gc<Artifact>,
    max_frame_stack: Rc<Cell<usize>>,
    profile: *const Profile,
    const_gen: *mut u64,
    last_obj_epoch: *mut u64,
    const_watch: *const ConstWatch,
    #[cfg(test)]
    collect: bool,
}

enum Execution {
    Return(JsValue),
    GuardExit(Option<CallExit>),
    Preempted,
    StackOverflow,
    Boundary(Outcome),
}

struct RunResult {
    execution: Execution,
    loop_entries: u64,
    loop_iterations: u64,
    loop_exits: u64,
    mutated_global: Option<(usize, u32)>,
    deopted_ic: Option<(u64, u32, u8)>,
    deopted_input: Option<(Key, Vec<JsValue>)>,
    tail_call_bounced: bool,
}

impl Execution {
    fn into_outcome(self) -> Outcome {
        match self {
            Self::Return(value) => Outcome::Return(value),
            Self::GuardExit(_) => Outcome::Exit,
            Self::Preempted => Outcome::Preempted,
            Self::StackOverflow => Outcome::StackOverflow,
            Self::Boundary(outcome) => outcome,
        }
    }
}

struct Boundary {
    context: *mut Context,
    continuation: u32,
    outcome: Option<Outcome>,
    retain_frame: bool,
    prepared: bool,
    resumed_nested: bool,
    caller: Option<BoundaryCaller>,
    pending_register: Option<(usize, JsValue)>,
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
    unsafe fn install_boundary(
        &self,
        ctx: &mut Context,
        entry: bool,
        is_construct: bool,
    ) -> Option<CallRecord> {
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
                prepare_frame(ctx, &object, argc, object_this, is_construct);
                let frame = ctx.vm.frame_mut();
                if let Some(environments) = self.environments.as_ref() {
                    *frame.environments_mut() = environments.clone();
                }
                frame.pc = self.pc as u32;
                if function.plan.has_loop_count {
                    frame.loop_iteration_count = self.loop_iterations.assume_init();
                }
                Some(record)
            } else {
                record.push(ctx);
                prepare_frame(ctx, &object, argc, object_this, is_construct);
                let frame = ctx.vm.frame_mut();
                if let Some(environments) = self.environments.as_ref() {
                    *frame.environments_mut() = environments.clone();
                }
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
    unsafe fn install_nested_boundary(&self, ctx: &mut Context, is_construct: bool) {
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
            prepare_frame(ctx, &object, argc, object_this, is_construct);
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
            if self.prepared {
                let frame = ctx.vm.frames.last_mut().expect("prepared caller");
                frame.clear_binding_stack();
                let frame = ctx.vm.frames.last().expect("prepared caller");
                ctx.vm.stack.truncate_to_operands(frame);
                ctx.vm.set_return_value(caller.result);
            } else {
                let frame = ctx.vm.pop_frame().expect("materialized caller");
                ctx.vm.stack.truncate_to_frame(&frame);
                caller.record.push(ctx);
                ctx.vm.frame_mut().pc = caller.pc;
                ctx.vm.set_return_value(caller.result);
            }
        }
    }
}

fn resolve_pure_constructor_artifact(
    ctx: &mut Context,
    caller_fn: &Function,
    target_val: &JsValue,
    argc: usize,
) -> Option<(Gc<Artifact>, usize)> {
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
            &tier.max_frame_stack,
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
                return artifact.pure_constructor.then(|| {
                    (
                        Gc::clone(artifact),
                        artifact_per_frame(artifact, tier.max_frame_stack.get()),
                    )
                });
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
            .map(|artifact| {
                let per_frame = artifact_per_frame(&artifact, tier.max_frame_stack.get());
                (artifact, per_frame)
            })
    })?
}

#[inline]
fn artifact_per_frame(artifact: &Artifact, tier_max_frame_stack: usize) -> usize {
    if artifact.dependencies.has_dynamic_target() {
        tier_max_frame_stack.max(artifact.frame_stack)
    } else {
        artifact.frame_stack
    }
}

#[derive(Clone, Copy)]
struct SavedBudget {
    max_depth: usize,
    remaining_stack: usize,
    stack_base_depth: usize,
    frame_stack_cost: usize,
    has_dynamic_target: bool,
}

#[inline]
unsafe fn refresh_dynamic_budget(_activation: *mut Activation) {
    // Exact per-call `remaining_stack` accounting ensures each native entry
    // checks its own `inline_stack` directly, so `max_depth` stays bound only
    // by `recursion_budget` and does not shrink when larger functions compile.
}

#[inline]
unsafe fn enter_nested_budget(
    activation: *mut Activation,
    _caller_fn: &Function,
    native_depth: usize,
    callee: &Artifact,
    callee_per_frame: usize,
) -> Option<SavedBudget> {
    let prev = SavedBudget {
        max_depth: unsafe { (*activation).max_depth },
        remaining_stack: unsafe { (*activation).remaining_stack },
        stack_base_depth: unsafe { (*activation).stack_base_depth },
        frame_stack_cost: unsafe { (*activation).frame_stack_cost },
        has_dynamic_target: unsafe { (*activation).has_dynamic_target },
    };
    let recursion_budget = unsafe { (*activation).recursion_budget };
    if native_depth >= recursion_budget
        || (!callee.recursive && native_depth.saturating_add(callee.depth) > recursion_budget)
    {
        return None;
    }
    // The caller (`runtime_call`) already subtracted its `frame_stack` from
    // `activation.remaining_stack` before invoking `call_boundary`.
    let remaining_stack = prev.remaining_stack;
    let callee_has_dynamic = callee.dependencies.has_dynamic_target();
    if remaining_stack < callee.inline_stack {
        return None;
    }
    if !callee.may_materialize()
        && !callee.recursive
        && !callee_has_dynamic
        && callee.stack > remaining_stack
    {
        return None;
    }
    unsafe {
        (*activation).max_depth = recursion_budget;
        (*activation).remaining_stack = remaining_stack;
        (*activation).stack_base_depth = native_depth;
        (*activation).frame_stack_cost = callee_per_frame;
        (*activation).has_dynamic_target = callee_has_dynamic;
    }
    Some(prev)
}

#[inline]
unsafe fn restore_nested_budget(activation: *mut Activation, prev: SavedBudget) {
    unsafe {
        (*activation).max_depth = prev.max_depth;
        (*activation).remaining_stack = prev.remaining_stack;
        (*activation).stack_base_depth = prev.stack_base_depth;
        (*activation).frame_stack_cost = prev.frame_stack_cost;
        (*activation).has_dynamic_target = prev.has_dynamic_target;
        refresh_dynamic_budget(activation);
    }
}

fn try_fast_construct(
    activation: *mut Activation,
    ctx: &mut Context,
    frame: &SavedFrame,
    callee_val: &JsValue,
    argc: usize,
    result: *mut Value,
) -> Option<BoundaryStatus> {
    if boa_gc::jit::has_active_borrows() {
        return None;
    }
    let callee_obj = callee_val.as_object_borrowed()?;
    if !OrdinaryFunction::is_function_object(&callee_obj) {
        return None;
    }
    // SAFETY: `activation` stays live and pinned for this call. While
    // `with_roots(&(*activation).objects, ...)` holds a shared reference to
    // `objects`, only disjoint fields or interior-mutable `Cell`s are touched.
    let (native_depth, recursion_budget, stack_floor) = unsafe {
        let native_depth = (*activation)
            .active_frame
            .as_ref()
            .map_or(1, |af| af.depth + 1);
        (
            native_depth,
            (*activation).recursion_budget,
            (*activation).stack_floor,
        )
    };
    let marker = 0_u8;
    if native_depth >= recursion_budget || (&raw const marker as usize) < stack_floor {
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

    let (this_val, target_val, (ctor_artifact, ctor_per_frame), returns_result) =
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
                drop((wrapper_code, forward));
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

    let prev_budget = unsafe {
        enter_nested_budget(
            activation,
            caller_fn,
            native_depth,
            &ctor_artifact,
            ctor_per_frame,
        )
    }?;
    let mut inputs = [Value::undefined(); MAX_ARGUMENTS + 2];
    inputs[0] = Value::borrowed(&this_val);
    inputs[1] = Value::borrowed(&target_val);
    let caller_registers = caller_fn.code().register_count as usize;
    let arg_start = caller_registers + frame.operands - argc;
    for (index, slot) in inputs.iter_mut().skip(2).take(argc).enumerate() {
        // SAFETY: the caller spilled all live operands up to `frame.operands`.
        *slot = unsafe { (*frame.state.add(arg_start + index)).assume_init() };
    }
    let object_base = unsafe { (*(*activation).objects).len.get() };
    let root_base = unsafe { (*activation).roots.len.get() };
    let exit_base = unsafe { (*activation).exit_frames.len() };
    let saved_call_exit = unsafe { (*activation).call_exit.take() };
    let returned_bits = (ctor_artifact.entry)(
        activation,
        inputs.as_ptr(),
        inputs[0].bits,
        inputs[2].bits,
        inputs[3].bits,
        native_depth + 1,
    );
    unsafe { restore_nested_budget(activation, prev_budget) };
    let samples = ctor_artifact.samples.get().saturating_add(1);
    ctor_artifact.samples.set(samples);
    if returned_bits == DEOPT_SENTINEL {
        let tail_call_bounced =
            unsafe { std::mem::replace(&mut (*activation).tail_call_bounced, false) };
        let stack_overflow = unsafe { std::mem::replace(&mut (*activation).stack_overflow, false) };
        unsafe {
            (*(*activation).objects).len.set(object_base);
            (*activation).roots.truncate(root_base);
            (*activation).exit_frames.truncate(exit_base);
            (*activation)
                .construct_exit_indices
                .retain(|&idx| idx < exit_base);
            (*activation)
                .exit_environments
                .retain(|(idx, _)| *idx < exit_base);
            (*activation).pending_exit_iterators.clear();
            (*activation)
                .exit_iterators
                .retain(|(idx, _)| *idx < exit_base);
            (*activation).call_exit = saved_call_exit;
        }
        if !tail_call_bounced && !stack_overflow {
            let exits = ctor_artifact.sampled_exits.get().saturating_add(1);
            ctor_artifact.sampled_exits.set(exits);
            let misses = ctor_artifact.misses.get().saturating_add(1);
            ctor_artifact.misses.set(misses);
            if misses >= 8 || (exits >= 8 && exits.saturating_mul(16) > samples) {
                ctor_artifact.disable();
            }
        }
        return None;
    }
    ctor_artifact.misses.set(0);
    // SAFETY: `ctor_result` was initialized by the constructor artifact while
    // `inputs` and the activation roots remain live.
    let constructed = if returns_result {
        let returned = unsafe { Value::from_bits(returned_bits).clone_value() };
        if returned.is_object() {
            returned
        } else {
            this_val
        }
    } else {
        this_val
    };
    let owner = unsafe {
        (*(*activation).objects).len.set(object_base);
        (*activation).roots.truncate(root_base);
        (*activation).call_exit = saved_call_exit;
        (*activation).push_root(constructed)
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
) -> Option<(Gc<Artifact>, usize)> {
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
            &tier.max_frame_stack,
            tier.threshold,
            &caller_fn.realm,
            key,
            callee_val,
        )?;
        if (this_is_object_for_fn_call.is_some() && candidate.function.plan.needs_vm_frame)
            || !candidate
                .function
                .same_origin(&caller_fn.realm, caller_fn.runnable.as_ref())
        {
            return None;
        }
        if let Some(artifact) = &candidate.artifact {
            if artifact.enabled.get() != 0 {
                return Some((
                    Gc::clone(artifact),
                    artifact_per_frame(artifact, tier.max_frame_stack.get()),
                ));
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
        tier.compile(&function, false).map(|artifact| {
            let per_frame = artifact_per_frame(&artifact, tier.max_frame_stack.get());
            (artifact, per_frame)
        })
    })?
}

fn build_fast_vm_environments(target_val: &JsValue, this_input: Value) -> Option<EnvironmentStack> {
    let callee_obj = target_val.as_object_borrowed()?;
    #[cfg(not(feature = "trace"))]
    // SAFETY: `resolve_fast_call_artifact` verified `OrdinaryFunction`,
    // `target_val` keeps it alive, and no JS runs here.
    let ordinary = unsafe { callee_obj.downcast_ref_unguarded::<OrdinaryFunction>() }?;
    #[cfg(feature = "trace")]
    let ordinary = callee_obj.downcast_ref::<OrdinaryFunction>()?;
    let code = ordinary.compiled_codeblock()?;
    if code.is_class_constructor() {
        return None;
    }
    let mut environments = ordinary.environments.clone();
    let global = ordinary.realm().environment();
    let mut last_env = 0;
    if code.has_binding_identifier() {
        let index = environments.push_lexical(1, global);
        environments.put_lexical_value(
            BindingLocatorScope::Stack(index),
            0,
            callee_obj.clone().into(),
            global,
        );
        last_env += 1;
    }
    if code.has_function_scope() {
        let this = if code.this_mode == ThisMode::Lexical {
            ThisBindingStatus::Lexical
        } else if code.strict()
            || (this_input.bits & JsValue::JIT_KIND_MASK) == JsValue::JIT_FIRST_POINTER_TAG
        {
            ThisBindingStatus::Initialized(unsafe { this_input.clone_value() })
        } else if this_input.bits == JsValue::undefined().jit_bits()
            || this_input.bits == JsValue::null().jit_bits()
        {
            ThisBindingStatus::Initialized(ordinary.realm().global_this().clone().into())
        } else {
            return None;
        };
        let scope = code.constant_scope(last_env);
        let declares_variables = code.has_sloppy_direct_eval();
        environments.push_function(
            scope,
            FunctionSlots::new(this, callee_obj.clone(), None),
            declares_variables,
            global,
        );
    }
    Some(environments)
}

/// Invokes a compiled `needs_vm_frame` optimizing-JIT callee directly from
/// another native frame, bypassing `SavedFrame` spilling and `call_boundary`.
///
/// Returns `1` on normal completion, `0` when the callee exited/unwound/preempted
/// after running (caller must propagate via `finish_exit`), or `2` when the
/// callee could not be entered with zero side effects (caller jumps to `miss`).
extern "C" fn call_native_vm_frame(
    activation: *mut Activation,
    inputs: *const Value,
    argc: usize,
    entry: usize,
    depth: usize,
    result: *mut Value,
) -> u8 {
    if entry == 0 || boa_gc::jit::has_active_borrows() {
        return 2;
    }
    // SAFETY: caller spilled `inputs[0..argc+2]` and kept `activation` and `result` live.
    let callee_val = unsafe { (*inputs.add(1)).as_js_value_ref() };
    let this_input = unsafe { *inputs };
    let ctx = unsafe { &mut *(*activation).context };
    let object_base = unsafe { (*(*activation).objects).len.get() };
    let root_base = unsafe { (*activation).roots.len.get() };
    if ctx.preemption_countdown <= 0 || object_base + 64 >= MAX_ROOTS || root_base + 64 >= MAX_ROOTS
    {
        return 2;
    }
    let Some(vm_envs) = build_fast_vm_environments(callee_val, this_input) else {
        return 2;
    };
    if let Some(boundary) = unsafe { (*activation).boundary.as_mut() }
        && boundary.caller.is_some()
    {
        boundary.remove_frame(ctx);
    }
    let prev_envs = unsafe { (*activation).active_environments };
    let exit_before = unsafe { (*activation).exit_frames.len() };
    unsafe { (*activation).active_environments = &raw const vm_envs };
    let undefined = JsValue::undefined().jit_bits();
    let first = if argc >= 1 {
        unsafe { (*inputs.add(2)).bits }
    } else {
        undefined
    };
    let second = if argc >= 2 {
        unsafe { (*inputs.add(3)).bits }
    } else {
        undefined
    };
    // SAFETY: `entry` is a live `Entry` pointer loaded from `NativeTarget`.
    let entry_fn: Entry = unsafe { std::mem::transmute(entry) };
    let returned_bits = entry_fn(activation, inputs, this_input.bits, first, second, depth);
    unsafe { (*activation).active_environments = prev_envs };
    if returned_bits != DEOPT_SENTINEL {
        unsafe { result.write(Value::from_bits(returned_bits)) };
        return 1;
    }
    let unwound = unsafe { (*activation).boundary.as_ref() }
        .is_some_and(|boundary| boundary.outcome.is_some());
    let preempted = unsafe { (*activation).preempted };
    let stack_overflow = unsafe { (*activation).stack_overflow };
    let tail_call_bounced = unsafe { (*activation).tail_call_bounced };
    let captured = unsafe { (*activation).exit_frames.len() > exit_before };
    if captured || unwound || preempted || stack_overflow || tail_call_bounced {
        0
    } else {
        2
    }
}

fn try_fast_call(
    activation: *mut Activation,
    ctx: &mut Context,
    frame: &SavedFrame,
    callee_val: &JsValue,
    argc: usize,
    result: *mut Value,
) -> Option<BoundaryStatus> {
    if boa_gc::jit::has_active_borrows() {
        return None;
    }
    let caller_fn = unsafe { &*frame.function };
    let caller_registers = caller_fn.code().register_count as usize;
    let first = caller_registers + frame.operands - argc - 2;

    let callee_obj = callee_val.as_object_borrowed()?;
    let is_fn_call = if OrdinaryFunction::is_function_object(&callee_obj) {
        false
    } else if BuiltInFunctionObject::is_call(&callee_obj) {
        true
    } else {
        return None;
    };

    let mut inputs = [MaybeUninit::<Value>::uninit(); MAX_ARGUMENTS + 2];
    let (target_val, call_argc, this_is_object_for_fn_call) = if is_fn_call {
        let call_argc = argc.saturating_sub(1);
        if call_argc > MAX_ARGUMENTS {
            return None;
        }
        // SAFETY: the caller spilled all live operands up to `frame.operands`.
        let target_slot_ref = unsafe { (&*frame.state.add(first)).assume_init_ref() };
        let target_val = unsafe { target_slot_ref.as_js_value_ref() };
        let target_slot = *target_slot_ref;
        inputs[0].write(if argc >= 1 {
            unsafe { (*frame.state.add(first + 2)).assume_init() }
        } else {
            Value::undefined()
        });
        inputs[1].write(target_slot);
        for index in 0..call_argc {
            inputs[2 + index].write(unsafe { (*frame.state.add(first + 3 + index)).assume_init() });
        }
        if call_argc < 2 {
            if call_argc == 0 {
                inputs[2].write(Value::undefined());
            }
            inputs[3].write(Value::undefined());
        }
        let this_bits = unsafe { inputs[0].assume_init_ref().bits };
        let this_is_object = (this_bits & JsValue::JIT_KIND_MASK) == JsValue::JIT_FIRST_POINTER_TAG;
        (target_val, call_argc, Some(this_is_object))
    } else {
        if argc > MAX_ARGUMENTS {
            return None;
        }
        for (index, slot) in inputs.iter_mut().take(argc + 2).enumerate() {
            // SAFETY: the caller spilled all live operands up to `frame.operands`.
            slot.write(unsafe { (*frame.state.add(first + index)).assume_init() });
        }
        if argc < 2 {
            if argc == 0 {
                inputs[2].write(Value::undefined());
            }
            inputs[3].write(Value::undefined());
        }
        (callee_val, argc, None)
    };

    let key = Key::from_value(target_val, call_argc)?;
    // SAFETY: `activation` stays live and pinned for this call. While
    // `with_roots(&(*activation).objects, ...)` holds a shared reference to
    // `objects`, only disjoint fields or interior-mutable `Cell`s are touched.
    let (native_depth, recursion_budget, stack_floor) = unsafe {
        let native_depth = (*activation)
            .active_frame
            .as_ref()
            .map_or(1, |af| af.depth + 1);
        (
            native_depth,
            (*activation).recursion_budget,
            (*activation).stack_floor,
        )
    };
    let marker = 0_u8;
    if native_depth >= recursion_budget || (&raw const marker as usize) < stack_floor {
        return None;
    }
    let for_fn_call = this_is_object_for_fn_call.is_some();
    let cached = unsafe { frame.fast_cache.as_ref() }.and_then(|cache| {
        let entry = unsafe { (&*cache.entry.get()).as_ref() }?;
        if entry.key == key
            && entry.for_fn_call == for_fn_call
            && entry.artifact.enabled.get() != 0
            && this_is_object_for_fn_call.is_none_or(|is_obj| entry.strict || is_obj)
        {
            let tier_max = unsafe { (*(*activation).tier_max_frame_stack).get() };
            let per_frame = artifact_per_frame(&entry.artifact, tier_max);
            Some((Gc::clone(&entry.artifact), per_frame))
        } else {
            None
        }
    });
    let (callee_artifact, callee_per_frame) = if let Some(hit) = cached {
        hit
    } else {
        let (artifact, per_frame) = resolve_fast_call_artifact(
            ctx,
            caller_fn,
            target_val,
            key,
            this_is_object_for_fn_call,
        )?;
        if let Some(cache) = unsafe { frame.fast_cache.as_ref() } {
            let strict = if for_fn_call {
                target_val
                    .as_object_borrowed()
                    .and_then(|o| {
                        #[cfg(not(feature = "trace"))]
                        let ord = unsafe { o.downcast_ref_unguarded::<OrdinaryFunction>() }?;
                        #[cfg(feature = "trace")]
                        let ord = o.downcast_ref::<OrdinaryFunction>()?;
                        Some(ord.codeblock().strict())
                    })
                    .unwrap_or(false)
            } else {
                true
            };
            unsafe {
                *cache.entry.get() = Some(FastCallCacheEntry {
                    key,
                    artifact: Gc::clone(&artifact),
                    for_fn_call,
                    strict,
                });
            }
        }
        (artifact, per_frame)
    };
    let prev_budget = unsafe {
        enter_nested_budget(
            activation,
            caller_fn,
            native_depth,
            &callee_artifact,
            callee_per_frame,
        )
    }?;

    let vm_environments = if callee_artifact.eager_vm_frame() {
        let object_base = unsafe { (*(*activation).objects).len.get() };
        let root_base = unsafe { (*activation).roots.len.get() };
        if ctx.preemption_countdown <= 0
            || object_base + 64 >= MAX_ROOTS
            || root_base + 64 >= MAX_ROOTS
        {
            unsafe { restore_nested_budget(activation, prev_budget) };
            return None;
        }
        let Some(environments) =
            build_fast_vm_environments(target_val, unsafe { inputs[0].assume_init() })
        else {
            unsafe { restore_nested_budget(activation, prev_budget) };
            return None;
        };
        Some(environments)
    } else {
        None
    };

    let may_materialize = callee_artifact.may_materialize() || vm_environments.is_some();
    let prev_active = unsafe { (*activation).active_frame };
    let prev_environments = unsafe { (*activation).active_environments };
    let next_pc = if frame.next_pc != 0 {
        frame.next_pc
    } else {
        caller_fn.code().bytecode.next_instruction(frame.pc).1
    };
    let active = ActiveFrame {
        parent: prev_active,
        function: frame.function,
        inputs: frame.inputs,
        pc: next_pc,
        depth: native_depth,
        loop_iterations: frame.loop_iterations,
        environments: prev_environments,
        is_construct: 0,
        child_is_construct: 0,
    };
    if may_materialize {
        let boundary = unsafe { (*activation).boundary.as_mut() }.expect("materializing entry");
        if boundary.caller.is_some() {
            boundary.remove_frame(ctx);
        }
        unsafe {
            (*activation).active_frame = &raw const active;
            (*activation).active_environments =
                vm_environments.as_ref().map_or(ptr::null(), ptr::from_ref);
        }
    }

    let object_base = unsafe { (*(*activation).objects).len.get() };
    let root_base = unsafe { (*activation).roots.len.get() };
    let returned_bits = (callee_artifact.entry)(
        activation,
        inputs.as_ptr().cast::<Value>(),
        unsafe { inputs[0].assume_init_ref().bits },
        unsafe { inputs[2].assume_init_ref().bits },
        unsafe { inputs[3].assume_init_ref().bits },
        native_depth + 1,
    );

    unsafe { restore_nested_budget(activation, prev_budget) };
    if may_materialize {
        unsafe {
            (*activation).active_frame = prev_active;
            (*activation).active_environments = prev_environments;
        }
    }

    if returned_bits == DEOPT_SENTINEL {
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
        let mutated_global = unsafe {
            let obj = (*activation).mutated_global_object;
            if obj != 0 {
                (*activation).mutated_global_object = 0;
                Some((obj, (*activation).mutated_global_index as u32))
            } else {
                None
            }
        };
        let deopted_ic = unsafe {
            let code = (*activation).deopted_ic_code;
            if code != 0 {
                let pc = (*activation).deopted_ic_pc as u32;
                let mode = (*activation).deopted_ic_allow_retry;
                (*activation).deopted_ic_code = 0;
                (*activation).deopted_ic_allow_retry = 0;
                Some((code, pc, mode))
            } else {
                None
            }
        };
        let exit_frames = std::mem::take(unsafe { &mut (*activation).exit_frames });
        let deopted_input = unsafe {
            let code = (*activation).deopted_input_code;
            if code != 0 {
                let argc = (*activation).deopted_input_argc;
                (*activation).deopted_input_code = 0;
                (*activation).deopted_input_argc = 0;
                let vals = exit_frames
                    .first()
                    .map(|f| f.inputs.clone())
                    .unwrap_or_default();
                Some((
                    Key {
                        code,
                        realm: key.realm,
                        arguments: argc,
                    },
                    vals,
                ))
            } else {
                None
            }
        };
        let construct_indices =
            std::mem::take(unsafe { &mut (*activation).construct_exit_indices });
        let mut exit_environments = std::mem::take(unsafe { &mut (*activation).exit_environments });
        let mut exit_iterators = std::mem::take(unsafe { &mut (*activation).exit_iterators });
        unsafe { (*activation).pending_exit_iterators.clear() };
        let tail_call_bounced =
            unsafe { std::mem::replace(&mut (*activation).tail_call_bounced, false) };
        let stack_overflow = unsafe { std::mem::replace(&mut (*activation).stack_overflow, false) };
        if stack_overflow {
            unsafe {
                (*(*activation).objects).len.set(object_base);
                (*activation).roots.truncate(root_base);
            }
            boundary.outcome = Some(Outcome::StackOverflow);
            return Some(BoundaryStatus::Unwound);
        }
        if !tail_call_bounced {
            with_native_backend(ctx, |_, backend| {
                if let Some(tier) = &mut backend.optimizing {
                    tier.record_fast_exit(
                        key,
                        &callee_artifact,
                        call_exit.as_ref(),
                        mutated_global,
                        deopted_ic,
                        deopted_input.as_ref(),
                    );
                }
            });
        }
        if exit_frames.is_empty() {
            unsafe {
                (*(*activation).objects).len.set(object_base);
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
            let environments = exit_environments
                .iter()
                .position(|(idx, _)| *idx == orig_idx)
                .map(|pos| exit_environments.swap_remove(pos).1);
            let iterators = exit_iterators
                .iter()
                .position(|(idx, _)| *idx == orig_idx)
                .map_or_else(Vec::new, |pos| exit_iterators.swap_remove(pos).1);
            exit_frame.restore_with_iterators(
                ctx,
                false,
                construct_indices.contains(&orig_idx),
                environments,
                iterators,
            );
        }
        let before_obj_epoch = JsObject::object_mutation_epoch();
        let status = {
            let _suspend = boa_gc::jit::suspend_borrow_scope();
            if ctx.vm.frames.len() > depth {
                ctx.jit_finish_call(depth, pc)
            } else {
                let exec_result = ctx.run_interpreter_until_frame_depth(depth);
                ctx.jit_call_result(depth, caller_code_id, pc, next, exec_result)
            }
        };
        if JsObject::object_mutation_epoch() != before_obj_epoch {
            // SAFETY: `activation` stays live for the duration of `call_boundary`.
            unsafe { (&*activation).bump_const_gen() };
        }
        if status > u64::from(u32::MAX) {
            boundary.outcome = Some(Outcome::Status(status));
            return Some(BoundaryStatus::Unwound);
        }
        let current = ctx.runtime_limits();
        if ctx.active_jit_backend_id == 0
            || ctx.requires_exact_instruction_budget()
            || current.loop_iteration_limit() != u64::MAX
            || current.stack_size_limit() != limits.stack_size_limit()
            || current.recursion_limit() != limits.recursion_limit()
            || current.host_frame_cost() != limits.host_frame_cost()
            || (ctx.preemption_countdown <= 0 && ctx.check_jit_preemption().is_err())
            || (!unsafe { (*activation).preemption_checks } && ctx.has_execution_deadline())
            || boa_gc::jit::has_active_borrows()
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
            (*(*activation).objects).len.set(object_base);
            (*activation).roots.truncate(root_base);
        }
        let bits = value.jit_bits();
        if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
            let owner = unsafe { (*activation).push_root(value) };
            debug_assert!(!owner.is_null());
            unsafe { result.write(Value::borrowed(&*owner)) };
        } else {
            unsafe {
                result.write(Value::from_bits(bits));
            }
        }
        return Some(BoundaryStatus::Returned);
    }
    callee_artifact
        .samples
        .set(callee_artifact.samples.get().saturating_add(1));
    callee_artifact.misses.set(0);
    // SAFETY: `returned_bits` was returned by the callee artifact while
    // `inputs` and the activation roots remain live.
    let returned = unsafe { Value::from_bits(returned_bits).clone_value() };
    unsafe {
        (*(*activation).objects).len.set(object_base);
        (*activation).roots.truncate(root_base);
    }
    let bits = returned.jit_bits();
    if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
        let owner = unsafe { (*activation).push_root(returned) };
        debug_assert!(!owner.is_null());
        unsafe { result.write(Value::borrowed(&*owner)) };
    } else {
        unsafe {
            result.write(Value::from_bits(bits));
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
    } else if boundary.prepared {
        let caller_result = ctx.vm.take_return_value();
        if activation.active_frame.is_null() {
            unsafe { frame.install_operands(ctx) };
            boundary.caller = Some(BoundaryCaller {
                record: CallRecord {
                    inputs: ArrayVec::new(),
                },
                pc: 0,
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
            {
                let entry_active = ancestors[0];
                let entry_fn = unsafe { &*entry_active.function };
                let vm_frame = ctx.vm.frame_mut();
                vm_frame.pc = entry_active.pc as u32;
                if entry_fn.plan.has_loop_count {
                    vm_frame.loop_iteration_count =
                        unsafe { entry_active.loop_iterations.assume_init() };
                }
            }
            for idx in 1..ancestors.len() {
                let is_construct =
                    ancestors[idx].is_construct != 0 || ancestors[idx - 1].child_is_construct != 0;
                unsafe { ancestors[idx].install_boundary(ctx, false, is_construct) };
            }
            let frame_is_construct = ancestors
                .last()
                .is_some_and(|active| active.child_is_construct != 0);
            unsafe { frame.install_nested_boundary(ctx, frame_is_construct) };
            if let Some(environments) = unsafe { activation.active_environments.as_ref() }
                && unsafe { &*frame.function }.plan.needs_vm_frame
            {
                *ctx.vm.frame_mut().environments_mut() = environments.clone();
            }
            boundary.caller = Some(BoundaryCaller {
                record: CallRecord {
                    inputs: ArrayVec::new(),
                },
                pc: 0,
                result: caller_result,
                extra_frames: ancestors.len(),
            });
        }
    } else {
        let caller_pc = ctx.vm.frame().pc;
        let caller_result = ctx.vm.take_return_value();
        ctx.vm.frame_mut().pc = boundary.continuation;
        if activation.active_frame.is_null() {
            let record = unsafe { frame.install_boundary(ctx) };
            if let Some(environments) = unsafe { activation.active_environments.as_ref() }
                && unsafe { &*frame.function }.plan.needs_vm_frame
            {
                *ctx.vm.frame_mut().environments_mut() = environments.clone();
            }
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
            let record = unsafe { ancestors[0].install_boundary(ctx, true, false) }
                .expect("outermost native call record");
            for idx in 1..ancestors.len() {
                let is_construct =
                    ancestors[idx].is_construct != 0 || ancestors[idx - 1].child_is_construct != 0;
                unsafe { ancestors[idx].install_boundary(ctx, false, is_construct) };
            }
            let frame_is_construct = ancestors
                .last()
                .is_some_and(|active| active.child_is_construct != 0);
            unsafe { frame.install_nested_boundary(ctx, frame_is_construct) };
            if let Some(environments) = unsafe { activation.active_environments.as_ref() }
                && unsafe { &*frame.function }.plan.needs_vm_frame
            {
                *ctx.vm.frame_mut().environments_mut() = environments.clone();
            }
            boundary.caller = Some(BoundaryCaller {
                record,
                pc: caller_pc,
                result: caller_result,
                extra_frames: ancestors.len(),
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_fast_native_call(
    activation_ptr: *mut Activation,
    activation: &Activation,
    boundary: &mut Boundary,
    ctx: &mut Context,
    frame: &SavedFrame,
    callee_val: &JsValue,
    argc: usize,
    result: *mut Value,
) -> Option<BoundaryStatus> {
    use crate::native_function::{
        INLINE_ARGUMENTS, is_native_function_object, run_native_function,
    };
    use crate::vm::source_info::NativeSourceInfo;

    if argc > INLINE_ARGUMENTS
        || !activation.active_frame.is_null()
        || ctx.active_jit_observes_interpreted_sites
        || boa_gc::jit::has_active_borrows()
        || boundary
            .caller
            .as_ref()
            .is_none_or(|caller| caller.extra_frames != 0)
    {
        return None;
    }
    let callee_obj = callee_val.as_object_borrowed()?;
    if !is_native_function_object(&callee_obj) {
        return None;
    }
    // Check that this native function is not an un-inlined JIT intrinsic (which needs
    // `try_call` to record intrinsic feedback). Closures are never intrinsics, and
    // non-intrinsic function pointers are cached per call site in `FastCallCache`.
    let fn_ptr = {
        #[cfg(not(feature = "trace"))]
        let native = unsafe { callee_obj.downcast_ref_unguarded::<NativeFunctionObject>() }?;
        #[cfg(feature = "trace")]
        let native = callee_obj.downcast_ref::<NativeFunctionObject>()?;
        native.f.pointer_addr()
    };
    if let Some(addr) = fn_ptr {
        let cached_hit = unsafe { frame.fast_cache.as_ref() }
            .is_some_and(|cache| cache.non_intrinsic_fn_ptr.get() == addr);
        if !cached_hit {
            if graph::Intrinsic::of(callee_val, argc).is_some() {
                return None;
            }
            if let Some(cache) = unsafe { frame.fast_cache.as_ref() } {
                cache.non_intrinsic_fn_ptr.set(addr);
            }
        }
    }

    let caller_fn = unsafe { &*frame.function };
    let pc = frame.pc as u32;
    let (_, bindings) = caller_fn.plan.exit_layout(pc);
    if !bindings.is_empty() {
        return None;
    }

    let caller_registers = caller_fn.code().register_count as usize;
    let first = caller_registers + frame.operands - argc - 2;
    // Clone `this` and `args` onto the Rust stack (bypassing `ctx.vm.stack` push/pop) so
    // any transient unrooted operands stay strongly referenced if the native call triggers GC.
    // SAFETY: the caller spilled all live operands up to `frame.operands`.
    let this = unsafe { (*frame.state.add(first)).assume_init().clone_value() };
    let mut call_args = ArrayVec::<JsValue, INLINE_ARGUMENTS>::new();
    for index in 0..argc {
        call_args.push(unsafe {
            (*frame.state.add(first + 2 + index))
                .assume_init()
                .clone_value()
        });
    }
    let next = if frame.next_pc != 0 {
        frame.next_pc
    } else {
        caller_fn.code().bytecode.next_instruction(frame.pc).1
    } as u32;
    let vm_frame = ctx.vm.frame_mut();
    vm_frame.pc = next;
    if caller_fn.plan.has_loop_count {
        vm_frame.loop_iteration_count = unsafe { frame.loop_iterations.assume_init() };
    }
    let limits = ctx.runtime_limits();
    let call_result = {
        let _suspend = boa_gc::jit::suspend_borrow_scope();
        run_native_function(
            &callee_obj,
            &this,
            &call_args,
            NativeSourceInfo::caller(),
            ctx,
        )
    };
    this.release();
    while let Some(arg) = call_args.pop() {
        arg.release();
    }
    match call_result {
        Ok(value) => {
            let current = ctx.runtime_limits();
            if ctx.active_jit_backend_id == 0
                || ctx.requires_exact_instruction_budget()
                || current.loop_iteration_limit() != u64::MAX
                || current.stack_size_limit() != limits.stack_size_limit()
                || current.recursion_limit() != limits.recursion_limit()
                || current.host_frame_cost() != limits.host_frame_cost()
                || (ctx.preemption_countdown <= 0 && ctx.check_jit_preemption().is_err())
                || (!activation.preemption_checks && ctx.has_execution_deadline())
                || boa_gc::jit::has_active_borrows()
            {
                let extra_operands = frame.operands - argc - 2;
                for idx in 0..extra_operands {
                    let val = unsafe {
                        (*frame.state.add(caller_registers + idx))
                            .assume_init()
                            .clone_value()
                    };
                    ctx.vm.stack.push(val);
                }
                ctx.vm.stack.push(value);
                let end = caller_registers + frame.operands;
                let acc = unsafe { (*frame.state.add(end)).assume_init().clone_value() };
                ctx.vm.set_return_value(acc);
                boundary.outcome = Some(Outcome::Exit);
                return Some(BoundaryStatus::Resume);
            }
            let bits = value.jit_bits();
            if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
                let owner = activation.push_root(value);
                debug_assert!(!owner.is_null());
                // SAFETY: the caller reserved the result slot and the activation keeps it live.
                unsafe { result.write(Value::borrowed(&*owner)) };
            } else {
                // SAFETY: non-owning primitive requires no root slot.
                unsafe {
                    result.write(Value::from_bits(bits));
                }
            }
            if let Some(profile) = unsafe { activation.profile.as_ref() } {
                profile
                    .materialized_calls
                    .set(profile.materialized_calls.get() + 1);
            }
            unsafe { refresh_dynamic_budget(activation_ptr) };
            Some(BoundaryStatus::Returned)
        }
        Err(error) => {
            let end = caller_registers + frame.operands;
            let acc = unsafe { (*frame.state.add(end)).assume_init().clone_value() };
            ctx.vm.set_return_value(acc);
            let depth = ctx.vm.frames.len();
            let code_id = ctx.vm.frame().code_block.debug_id;
            let flow = {
                let _suspend = boa_gc::jit::suspend_borrow_scope();
                ctx.handle_error(error)
            };
            match flow {
                std::ops::ControlFlow::Break(record) => {
                    ctx.vm.jit_exit_pending = Some(crate::jit::JitExit {
                        kind: crate::jit::JitExitKind::Completion,
                        reason: if record.is_throw_completion() {
                            crate::jit::JitExitReason::Exception
                        } else {
                            crate::jit::JitExitReason::Return
                        },
                        pc,
                    });
                    ctx.vm.jit_pending = Some(record);
                    boundary.outcome = Some(Outcome::Status(crate::jit::JIT_BREAK_BIT));
                    Some(BoundaryStatus::Unwound)
                }
                std::ops::ControlFlow::Continue(()) => {
                    if ctx.vm.frames.len() == depth
                        && ctx.vm.frame().code_block.debug_id == code_id
                        && ctx.vm.pending_exception.is_none()
                    {
                        boundary.outcome = Some(Outcome::Exit);
                        Some(BoundaryStatus::Resume)
                    } else {
                        let status = crate::jit::JitExit::encode_with_reason(
                            crate::jit::JitExitKind::Call,
                            crate::jit::JitExitReason::Exception,
                            pc,
                        );
                        boundary.outcome = Some(Outcome::Status(status));
                        Some(BoundaryStatus::Unwound)
                    }
                }
            }
        }
    }
}

extern "C" fn call_boundary<const CONSTRUCT: bool>(
    activation: *mut Activation,
    frame: *const SavedFrame,
    callee_bits: u64,
    argc: usize,
    result: *mut Value,
) -> BoundaryStatus {
    // SAFETY: the call's callee word and spill record stay valid until the
    // generated frame returns. Only disjoint fields are mutated via `activation`.
    let activation_ptr = activation;
    let activation = unsafe { &*activation_ptr };
    let callee_slot = Value::from_bits(callee_bits);
    let callee_val = unsafe { callee_slot.as_js_value_ref() };
    if activation.roots.len.get() == MAX_ROOTS
        || (CONSTRUCT
            && !callee_val.as_object_borrowed().is_some_and(|object| {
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
    let fast = if CONSTRUCT {
        try_fast_construct(activation_ptr, ctx, frame, callee_val, argc, result)
    } else {
        try_fast_call(activation_ptr, ctx, frame, callee_val, argc, result).or_else(|| {
            try_fast_native_call(
                activation_ptr,
                activation,
                boundary,
                ctx,
                frame,
                callee_val,
                argc,
                result,
            )
        })
    };
    if let Some(status) = fast {
        return status;
    }
    install_boundary_caller(ctx, activation, boundary, frame);
    debug_assert_eq!(
        ctx.vm
            .stack
            .calling_convention_get_function(argc)
            .jit_bits(),
        callee_bits
    );
    let limits = ctx.runtime_limits();
    let status = {
        let _suspend = boa_gc::jit::suspend_borrow_scope();
        if CONSTRUCT {
            ctx.jit_execute_operation::<false>(pc, opcode, OPCODE_HANDLERS[opcode as usize])
        } else {
            let code = unsafe { &*frame.function }.code();
            let (_, next) = code.bytecode.next_instruction(pc as usize);
            try_call(ctx, argc, pc, next as u32).unwrap_or_else(|| {
                ctx.jit_execute_operation::<false>(pc, opcode, OPCODE_HANDLERS[opcode as usize])
            })
        }
    };
    if status > u64::from(u32::MAX) {
        boundary.outcome = Some(Outcome::Status(status));
        return BoundaryStatus::Unwound;
    }
    let current = ctx.runtime_limits();
    if ctx.active_jit_backend_id == 0
        || ctx.requires_exact_instruction_budget()
        || current.loop_iteration_limit() != u64::MAX
        || current.stack_size_limit() != limits.stack_size_limit()
        || current.recursion_limit() != limits.recursion_limit()
        || current.host_frame_cost() != limits.host_frame_cost()
        || (ctx.preemption_countdown <= 0 && ctx.check_jit_preemption().is_err())
        || (!activation.preemption_checks && ctx.has_execution_deadline())
        || boa_gc::jit::has_active_borrows()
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
    let bits = value.jit_bits();
    if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
        let owner = activation.push_root(value);
        debug_assert!(!owner.is_null());
        // SAFETY: the caller reserved the result slot and the activation
        // keeps its owning value live across later allocations.
        unsafe { result.write(Value::borrowed(&*owner)) };
    } else {
        // SAFETY: non-owning primitive requires no root slot.
        unsafe {
            result.write(Value::from_bits(bits));
        }
    }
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
    unsafe { refresh_dynamic_budget(activation_ptr) };
    BoundaryStatus::Returned
}

#[allow(clippy::too_many_arguments)]
fn finish_property_boundary(
    activation_ptr: *mut Activation,
    activation: &Activation,
    boundary: &mut Boundary,
    ctx: &mut Context,
    frame: &SavedFrame,
    caller_fn: &Function,
    pc: u32,
    limits: crate::vm::RuntimeLimits,
    installed_fresh: bool,
    dst: Option<usize>,
    result_slot: *mut Value,
    outcome: crate::JsResult<Option<JsValue>>,
) -> BoundaryStatus {
    let caller_registers = caller_fn.code().register_count as usize;
    match outcome {
        Ok(maybe_val) => {
            let current = ctx.runtime_limits();
            if ctx.active_jit_backend_id == 0
                || ctx.requires_exact_instruction_budget()
                || current.loop_iteration_limit() != u64::MAX
                || current.stack_size_limit() != limits.stack_size_limit()
                || current.recursion_limit() != limits.recursion_limit()
                || current.host_frame_cost() != limits.host_frame_cost()
                || (ctx.preemption_countdown <= 0 && ctx.check_jit_preemption().is_err())
                || (!activation.preemption_checks && ctx.has_execution_deadline())
                || boa_gc::jit::has_active_borrows()
            {
                if !installed_fresh {
                    for idx in 0..frame.operands {
                        let val = unsafe {
                            (*frame.state.add(caller_registers + idx))
                                .assume_init()
                                .clone_value()
                        };
                        ctx.vm.stack.push(val);
                    }
                    let end = caller_registers + frame.operands;
                    let acc = unsafe { (*frame.state.add(end)).assume_init().clone_value() };
                    ctx.vm.set_return_value(acc);
                }
                if let (Some(dst_reg), Some(val)) = (dst, maybe_val) {
                    boundary.pending_register = Some((dst_reg, val));
                }
                boundary.outcome = Some(Outcome::Exit);
                return BoundaryStatus::Resume;
            }
            if installed_fresh {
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
            }
            if let Some(value) = maybe_val {
                let bits = value.jit_bits();
                if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
                    let owner = activation.push_root(value);
                    debug_assert!(!owner.is_null());
                    // SAFETY: the caller reserved the result slot and the activation keeps it live.
                    unsafe { result_slot.write(Value::borrowed(&*owner)) };
                } else {
                    // SAFETY: non-owning primitive requires no root slot.
                    unsafe {
                        result_slot.write(Value::from_bits(bits));
                    }
                }
            }
            unsafe { refresh_dynamic_budget(activation_ptr) };
            BoundaryStatus::Returned
        }
        Err(error) => {
            if !installed_fresh {
                let end = caller_registers + frame.operands;
                let acc = unsafe { (*frame.state.add(end)).assume_init().clone_value() };
                ctx.vm.set_return_value(acc);
            }
            let depth = ctx.vm.frames.len();
            let code_id = ctx.vm.frame().code_block.debug_id;
            let flow = {
                let _suspend = boa_gc::jit::suspend_borrow_scope();
                ctx.handle_error(error)
            };
            match flow {
                std::ops::ControlFlow::Break(record) => {
                    ctx.vm.jit_exit_pending = Some(crate::jit::JitExit {
                        kind: crate::jit::JitExitKind::Completion,
                        reason: if record.is_throw_completion() {
                            crate::jit::JitExitReason::Exception
                        } else {
                            crate::jit::JitExitReason::Return
                        },
                        pc,
                    });
                    ctx.vm.jit_pending = Some(record);
                    boundary.outcome = Some(Outcome::Status(crate::jit::JIT_BREAK_BIT));
                    BoundaryStatus::Unwound
                }
                std::ops::ControlFlow::Continue(()) => {
                    if ctx.vm.frames.len() == depth
                        && ctx.vm.frame().code_block.debug_id == code_id
                        && ctx.vm.pending_exception.is_none()
                    {
                        boundary.outcome = Some(Outcome::Exit);
                        BoundaryStatus::Resume
                    } else {
                        let status = crate::jit::JitExit::encode_with_reason(
                            crate::jit::JitExitKind::Call,
                            crate::jit::JitExitReason::Exception,
                            pc,
                        );
                        boundary.outcome = Some(Outcome::Status(status));
                        BoundaryStatus::Unwound
                    }
                }
            }
        }
    }
}

extern "C" fn property_get_boundary(
    activation: *mut Activation,
    frame: *const SavedFrame,
    receiver_bits: u64,
    ic_and_dst: usize,
    result: *mut Value,
) -> BoundaryStatus {
    use crate::native_function::{is_native_function_object, run_native_function};
    use crate::vm::{
        CachedRead, opcode::get_by_name_value, read_cached_through_chain,
        source_info::NativeSourceInfo,
    };

    let activation_ptr = activation;
    let activation = unsafe { &*activation_ptr };
    if activation.roots.len.get() == MAX_ROOTS {
        return BoundaryStatus::Miss;
    }
    let ic_index = ic_and_dst & 0xFFFF_FFFF;
    let dst = ic_and_dst >> 32;
    let boundary = unsafe { activation.boundary.as_mut() }.expect("materializing entry");
    let ctx = unsafe { &mut *boundary.context };
    let frame = unsafe { &*frame };
    let caller_fn = unsafe { &*frame.function };
    let pc = frame.pc as u32;
    let next = if frame.next_pc != 0 {
        frame.next_pc
    } else {
        caller_fn.code().bytecode.next_instruction(frame.pc).1
    } as u32;

    let can_fast = activation.active_frame.is_null()
        && !ctx.active_jit_observes_interpreted_sites
        && !boa_gc::jit::has_active_borrows()
        && boundary
            .caller
            .as_ref()
            .is_some_and(|caller| caller.extra_frames == 0)
        && caller_fn.plan.exit_layout(pc).1.is_empty();

    if can_fast {
        let receiver_slot = Value::from_bits(receiver_bits);
        let receiver_val = unsafe { receiver_slot.as_js_value_ref() };
        if let Some(obj) = receiver_val.as_object_borrowed() {
            let ic = &caller_fn.code().ic[ic_index];
            let cached = ic
                .read_named_data::<false>(&obj)
                .map(CachedRead::Value)
                .or_else(|| read_cached_through_chain(&obj, ic));
            if let Some(read) = cached {
                match read {
                    CachedRead::Value(value) => {
                        let bits = value.jit_bits();
                        if bits & JsValue::JIT_KIND_MASK >= JsValue::JIT_FIRST_POINTER_TAG {
                            let owner = activation.push_root(value);
                            debug_assert!(!owner.is_null());
                            unsafe { result.write(Value::borrowed(&*owner)) };
                        } else {
                            unsafe { result.write(Value::from_bits(bits)) };
                        }
                        return BoundaryStatus::Returned;
                    }
                    CachedRead::Getter(getter) if getter.is_undefined() => {
                        unsafe { result.write(Value::from_bits(JsValue::undefined().jit_bits())) };
                        return BoundaryStatus::Returned;
                    }
                    CachedRead::Getter(getter) => {
                        let receiver = unsafe { receiver_slot.clone_value() };
                        let vm_frame = ctx.vm.frame_mut();
                        vm_frame.pc = next;
                        if caller_fn.plan.has_loop_count {
                            vm_frame.loop_iteration_count =
                                unsafe { frame.loop_iterations.assume_init() };
                        }
                        let limits = ctx.runtime_limits();
                        let call_result = {
                            let _suspend = boa_gc::jit::suspend_borrow_scope();
                            if let Some(getter_obj) = getter.as_object_borrowed()
                                && is_native_function_object(&getter_obj)
                            {
                                run_native_function(
                                    &getter_obj,
                                    &receiver,
                                    &[],
                                    NativeSourceInfo::caller(),
                                    ctx,
                                )
                            } else {
                                getter.call(&receiver, &[], ctx)
                            }
                        };
                        receiver.release();
                        getter.release();
                        return finish_property_boundary(
                            activation_ptr,
                            activation,
                            boundary,
                            ctx,
                            frame,
                            caller_fn,
                            pc,
                            limits,
                            false,
                            Some(dst),
                            result,
                            call_result.map(Some),
                        );
                    }
                }
            }
        }
    }

    install_boundary_caller(ctx, activation, boundary, frame);
    let receiver = unsafe { Value::from_bits(receiver_bits).clone_value() };
    let vm_frame = ctx.vm.frame_mut();
    vm_frame.pc = next;
    if caller_fn.plan.has_loop_count {
        vm_frame.loop_iteration_count = unsafe { frame.loop_iterations.assume_init() };
    }
    let limits = ctx.runtime_limits();
    let call_result = {
        let _suspend = boa_gc::jit::suspend_borrow_scope();
        get_by_name_value::<false>(&receiver, &receiver, ic_index, ctx)
    };
    receiver.release();
    finish_property_boundary(
        activation_ptr,
        activation,
        boundary,
        ctx,
        frame,
        caller_fn,
        pc,
        limits,
        true,
        Some(dst),
        result,
        call_result.map(Some),
    )
}

extern "C" fn property_set_boundary(
    activation: *mut Activation,
    frame: *const SavedFrame,
    target_bits: u64,
    value_bits: u64,
    ic_index: usize,
) -> BoundaryStatus {
    use crate::native_function::{is_native_function_object, run_native_function};
    use crate::vm::{
        opcode::set_by_name_index, source_info::NativeSourceInfo, write_cached_through_chain,
    };

    let activation_ptr = activation;
    let activation = unsafe { &*activation_ptr };
    if activation.roots.len.get() == MAX_ROOTS {
        return BoundaryStatus::Miss;
    }
    let boundary = unsafe { activation.boundary.as_mut() }.expect("materializing entry");
    let ctx = unsafe { &mut *boundary.context };
    let frame = unsafe { &*frame };
    let caller_fn = unsafe { &*frame.function };
    let pc = frame.pc as u32;
    let next = if frame.next_pc != 0 {
        frame.next_pc
    } else {
        caller_fn.code().bytecode.next_instruction(frame.pc).1
    } as u32;

    let can_fast = activation.active_frame.is_null()
        && !ctx.active_jit_observes_interpreted_sites
        && !boa_gc::jit::has_active_borrows()
        && boundary
            .caller
            .as_ref()
            .is_some_and(|caller| caller.extra_frames == 0)
        && caller_fn.plan.exit_layout(pc).1.is_empty();

    if can_fast {
        let target_slot = Value::from_bits(target_bits);
        let target_val = unsafe { target_slot.as_js_value_ref() };
        if let Some(obj) = target_val.as_object_borrowed() {
            let ic = &caller_fn.code().ic[ic_index];
            if let Some(setter) = write_cached_through_chain(&obj, ic) {
                if setter.is_undefined() {
                    if caller_fn.code().strict() {
                        let name = ic.name.to_std_string_escaped();
                        let vm_frame = ctx.vm.frame_mut();
                        vm_frame.pc = next;
                        let limits = ctx.runtime_limits();
                        let err: crate::JsResult<Option<JsValue>> =
                            Err(crate::JsNativeError::typ()
                                .with_message(format!("cannot set non-writable property: {name}"))
                                .into());
                        return finish_property_boundary(
                            activation_ptr,
                            activation,
                            boundary,
                            ctx,
                            frame,
                            caller_fn,
                            pc,
                            limits,
                            false,
                            None,
                            ptr::null_mut(),
                            err,
                        );
                    }
                    return BoundaryStatus::Returned;
                }
                let target = unsafe { target_slot.clone_value() };
                let value = unsafe { Value::from_bits(value_bits).clone_value() };
                let vm_frame = ctx.vm.frame_mut();
                vm_frame.pc = next;
                if caller_fn.plan.has_loop_count {
                    vm_frame.loop_iteration_count = unsafe { frame.loop_iterations.assume_init() };
                }
                let limits = ctx.runtime_limits();
                let call_result = {
                    let _suspend = boa_gc::jit::suspend_borrow_scope();
                    if let Some(setter_obj) = setter.as_object_borrowed()
                        && is_native_function_object(&setter_obj)
                    {
                        run_native_function(
                            &setter_obj,
                            &target,
                            std::slice::from_ref(&value),
                            NativeSourceInfo::caller(),
                            ctx,
                        )
                        .map(|_| None)
                    } else {
                        setter
                            .call(&target, std::slice::from_ref(&value), ctx)
                            .map(|_| None)
                    }
                };
                target.release();
                value.release();
                setter.release();
                return finish_property_boundary(
                    activation_ptr,
                    activation,
                    boundary,
                    ctx,
                    frame,
                    caller_fn,
                    pc,
                    limits,
                    false,
                    None,
                    ptr::null_mut(),
                    call_result,
                );
            }
        }
    }

    install_boundary_caller(ctx, activation, boundary, frame);
    let target = unsafe { Value::from_bits(target_bits).clone_value() };
    let value = unsafe { Value::from_bits(value_bits).clone_value() };
    let vm_frame = ctx.vm.frame_mut();
    vm_frame.pc = next;
    if caller_fn.plan.has_loop_count {
        vm_frame.loop_iteration_count = unsafe { frame.loop_iterations.assume_init() };
    }
    let limits = ctx.runtime_limits();
    let call_result = {
        let _suspend = boa_gc::jit::suspend_borrow_scope();
        set_by_name_index::<true>(value, &target, &target, ic_index, ctx).map(|()| None)
    };
    target.release();
    finish_property_boundary(
        activation_ptr,
        activation,
        boundary,
        ctx,
        frame,
        caller_fn,
        pc,
        limits,
        true,
        None,
        ptr::null_mut(),
        call_result,
    )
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
            let idx = activation.exit_frames.len();
            if function.plan.needs_vm_frame {
                activation
                    .exit_environments
                    .push((idx, (*vm_frame.environments).clone()));
            }
            let accumulator = ctx.vm.take_return_value();
            let mut snapshot = Snapshot {
                inputs: inputs.iter().map(|value| value.clone_value()).collect(),
                registers: (0..registers).map(|index| frame.register(index)).collect(),
                operands,
                bindings,
                accumulator,
                loop_iterations,
                pc,
            };
            if let Some((reg_idx, val)) = boundary.pending_register.take()
                && let Some(slot) = snapshot.registers.get_mut(reg_idx)
            {
                *slot = val;
            }
            activation.exit_frames.push(snapshot);
            boundary.remove_frame(ctx);
            boundary.outcome = None;
            boundary.resumed_nested = true;
            return;
        }
        if boundary.prepared {
            ctx.vm.frame_mut().mark_jit_entry_attempted();
        }
        let mut live = frame.live_registers;
        while live != 0 {
            let index = live.trailing_zeros() as usize;
            ctx.vm.set_register(index, frame.register(index));
            live &= live - 1;
        }
        if let Some((reg_idx, val)) = boundary.pending_register.take() {
            ctx.vm.set_register(reg_idx, val);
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

extern "C" fn profile_boundary(activation: *mut Activation, callee_bits: u64) {
    // SAFETY: profiling code passes its live activation and callee bits.
    let profile = unsafe { &*(*activation).profile };
    profile
        .boundaries
        .set(profile.boundaries.get().saturating_add(1));
    let callee_slot = Value::from_bits(callee_bits);
    if unsafe { callee_slot.as_js_value_ref() }
        .as_object_borrowed()
        .is_some_and(|object| object.is::<NativeFunctionObject>())
    {
        profile
            .native_boundaries
            .set(profile.native_boundaries.get().saturating_add(1));
    }
}

#[cfg(test)]
extern "C" fn collect_at_call(activation: *mut Activation, _: u8) {
    // SAFETY: generated code lends the activation for this pure GC poll;
    // `OptimizingTier::run` already holds `with_roots(&objects, ...)`.
    let activation = unsafe { &*activation };
    if activation.collect {
        boa_gc::force_collect();
    }
}

#[allow(
    clippy::struct_excessive_bools,
    reason = "candidate state tracks independent compilation flags"
)]
#[derive(Clone, Debug, Default, Trace, Finalize)]
pub(super) enum ObservedInput {
    #[default]
    Unseen,
    Int32,
    Float,
    Number,
    Bool,
    ObjectShape(
        crate::object::shape::SharedShape,
        #[unsafe_ignore_trace] usize,
    ),
    Object,
    Any,
}

impl ObservedInput {
    fn classify(value: &JsValue) -> Self {
        let bits = value.jit_bits();
        let signed = bits.cast_signed();
        if signed < JsValue::JIT_INT32_TAG.cast_signed() {
            return Self::Float;
        }
        let kind = bits & JsValue::JIT_KIND_MASK;
        if kind == JsValue::JIT_INT32_TAG {
            return Self::Int32;
        }
        if kind == JsValue::JIT_BOOLEAN_TAG {
            return Self::Bool;
        }
        if let Some(obj) = value.as_object_borrowed() {
            if let Ok(borrowed) = obj.try_borrow() {
                let shape = borrowed.properties().shape.as_shape();
                let raw = shape.raw_bits();
                if raw != 0
                    && raw != usize::MAX
                    && let Some(shared) = shape.to_shared()
                    && shared.is_stable()
                    && shared.is_ordinary_named_reads()
                {
                    return Self::ObjectShape(shared, raw);
                }
            }
            return Self::Object;
        }
        Self::Any
    }

    fn observe(&mut self, value: &JsValue) -> bool {
        if matches!(self, Self::Any) {
            return false;
        }
        let incoming = Self::classify(value);
        match (&mut *self, incoming) {
            (Self::Unseen, x) => {
                *self = x;
                true
            }
            (Self::Int32, Self::Int32)
            | (Self::Float, Self::Float)
            | (Self::Bool, Self::Bool)
            | (Self::Number, Self::Int32 | Self::Float | Self::Number)
            | (Self::Object, Self::Object | Self::ObjectShape(..)) => false,
            (Self::Int32, Self::Float) | (Self::Float, Self::Int32) => {
                *self = Self::Number;
                true
            }
            (Self::ObjectShape(s0, r0), Self::ObjectShape(ref s1, r1)) => {
                if s0.to_addr_usize() == s1.to_addr_usize() {
                    let merged = *r0 & r1;
                    if merged == *r0 {
                        false
                    } else {
                        *r0 = merged;
                        true
                    }
                } else {
                    *self = Self::Object;
                    true
                }
            }
            (Self::ObjectShape(..), Self::Object) => {
                *self = Self::Object;
                true
            }
            _ => {
                *self = Self::Any;
                true
            }
        }
    }

    fn observe_call_stack(slots: &mut Vec<Self>, ctx: &Context, argc: usize, prepared: bool) {
        let len = (argc + 2).min(MAX_ARGUMENTS + 2);
        if slots.len() < len {
            slots.resize_with(len, Self::default);
        }
        let stack = &ctx.vm.stack;
        if prepared {
            let frame = ctx.vm.frame();
            slots[0].observe(stack.frame_this(frame));
            slots[1] = Self::Any;
            for (i, slot) in slots.iter_mut().enumerate().skip(2) {
                if let Some(val) = stack.get_argument(frame, i - 2) {
                    slot.observe(val);
                }
            }
        } else {
            slots[0].observe(stack.calling_convention_get_this(argc));
            slots[1] = Self::Any;
            for (i, slot) in slots.iter_mut().enumerate().skip(2) {
                if let Some(val) = stack.calling_convention_get_argument(argc, i - 2) {
                    slot.observe(val);
                }
            }
        }
    }

    fn observe_slice(slots: &mut Vec<Self>, values: &[JsValue]) -> bool {
        let len = values.len().min(MAX_ARGUMENTS + 2);
        if slots.len() < len {
            slots.resize_with(len, Self::default);
        }
        let mut changed = false;
        for (i, val) in values.iter().take(len).enumerate() {
            if i == 1 {
                slots[1] = Self::Any;
            } else {
                changed |= slots[i].observe(val);
            }
        }
        changed
    }
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Trace, Finalize)]
struct Candidate {
    prefers_inline_entry: bool,
    function: Gc<Function>,
    #[unsafe_ignore_trace]
    target: Rc<NativeTarget>,
    #[unsafe_ignore_trace]
    shape_target: Option<Rc<ShapeTarget>>,
    observed_inputs: Vec<ObservedInput>,
    #[unsafe_ignore_trace]
    input_guard_deopts: u8,
    calls: u32,
    next_compile: u32,
    versions: u8,
    dependency_refresh: bool,
    feedback_refreshes: u8,
    loop_refresh: bool,
    loop_attempted: bool,
    depth_capped: bool,
    artifact: Option<Gc<Artifact>>,
}

impl Candidate {
    /// The baseline caller still records the target for future inlining.
    fn prefers_baseline_entry(&self, backend_id: u64) -> bool {
        self.prefers_inline_entry || self.function.prefers_indexed_scan(backend_id)
    }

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
    backend_id: u64,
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
    mutated_globals: FxHashSet<(usize, u32)>,
    ic_deopt_refreshes: FxHashMap<(u64, u32), u8>,
    ic_fallback_sites: FxHashSet<(u64, u32)>,
    no_speculate_ic_hosts: FxHashSet<Key>,
    hot_loops: FxHashSet<u64>,
    loop_heat: FxHashMap<u64, (u32, u64)>,
    warm_loops: FxHashSet<u64>,
    warm_loop_heat: FxHashMap<u64, (u32, u64)>,
    max_frame_stack: Rc<Cell<usize>>,
    /// Monotonic generation bumped on every top-level optimizing-JIT entry,
    /// boundary exit, and mutation that could invalidate cached const globals,
    /// inherited prototype slots, or `instanceof` prototype chains.
    const_gen: Box<Cell<u64>>,
    last_obj_epoch: Box<Cell<u64>>,
    const_watch: Box<ConstWatch>,
    /// `SharedShape` pointers depended on by any compiled artifact's `ConstMaskCache`.
    const_shared_shapes: FxHashSet<usize>,
    /// `SharedShape` pointers written by fast-path speculative `Step::Store`
    /// in compiled artifacts that omit `const_gen` bumps on those writes.
    written_shared_shapes: FxHashSet<usize>,
    /// `(object_addr, slot_index)` pairs depended on by any compiled artifact's `ConstMaskCache`.
    const_global_slots: FxHashSet<(usize, u32)>,
    /// `(object_addr, slot_index)` pairs written by fast-path `store_global`
    /// in compiled artifacts that omit `const_gen` bumps on those writes.
    written_global_slots: FxHashSet<(usize, u32)>,
    work: usize,
    code_bytes: usize,
    serial: usize,
    threshold: u32,
    preemption_checks: bool,
    profile: Option<Box<Profile>>,
    /// The strings that `typeof` gives, in the order of `graph::TYPE_NAMES`.
    type_names: Box<[JsValue; graph::TYPE_NAMES.len()]>,
    stats: OptimizingStats,
    pub(super) loops: loops::Loops,
    #[cfg(not(feature = "trace"))]
    callbacks: FxHashMap<u64, Option<callback::Kernel>>,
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
    #[inline]
    pub(super) fn const_gen_ptr(&self) -> *mut u64 {
        self.const_gen.as_ptr()
    }

    #[inline]
    pub(super) fn last_obj_epoch_ptr(&self) -> *mut u64 {
        self.last_obj_epoch.as_ptr()
    }

    #[inline]
    pub(super) fn const_watch_ptr(&self) -> *const ConstWatch {
        ptr::from_ref(&*self.const_watch)
    }

    pub(super) fn record_const_watch(&self, shapes: &[usize], global_slots: &[(usize, u32)]) {
        self.const_watch.record(shapes, global_slots);
    }

    pub(in crate::jit) fn from_env(backend_id: u64) -> Option<Box<Self>> {
        if cfg!(feature = "trace") {
            return None;
        }
        match std::env::var("BOA_JIT_OPTIMIZING").as_deref() {
            Ok("1") | Err(std::env::VarError::NotPresent) => {
                Self::for_backend(backend_id, 256, false)
            }
            Ok("force") => Self::for_backend(backend_id, 2, false),
            Ok("profile") => Self::for_backend(backend_id, 256, true),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(in crate::jit) fn new(threshold: u32, profile: bool) -> Option<Box<Self>> {
        Self::for_backend(0, threshold, profile)
    }

    fn for_backend(backend_id: u64, threshold: u32, profile: bool) -> Option<Box<Self>> {
        let module = JitBackend::make_module(cranelift_native::builder())?;
        Some(Box::new(Self {
            backend_id,
            module: ManuallyDrop::new(module),
            functions: FxHashMap::default(),
            sites: FxHashMap::default(),
            fn_call_sites: FxHashMap::default(),
            construct_sites: FxHashMap::default(),
            intrinsics: FxHashMap::default(),
            boundary_calls: FxHashSet::default(),
            mutated_globals: FxHashSet::default(),
            ic_deopt_refreshes: FxHashMap::default(),
            ic_fallback_sites: FxHashSet::default(),
            no_speculate_ic_hosts: FxHashSet::default(),
            hot_loops: FxHashSet::default(),
            loop_heat: FxHashMap::default(),
            warm_loops: FxHashSet::default(),
            warm_loop_heat: FxHashMap::default(),
            max_frame_stack: Rc::new(Cell::new(1)),
            const_gen: Box::new(Cell::new(1)),
            last_obj_epoch: Box::new(Cell::new(0)),
            const_watch: Box::default(),
            const_shared_shapes: FxHashSet::default(),
            written_shared_shapes: FxHashSet::default(),
            const_global_slots: FxHashSet::default(),
            written_global_slots: FxHashSet::default(),
            work: 0,
            code_bytes: 0,
            serial: 0,
            threshold,
            preemption_checks: false,
            profile: profile.then(Box::default),
            type_names: Box::new(graph::TYPE_NAMES.map(|name| JsValue::from(JsString::from(name)))),
            stats: OptimizingStats::default(),
            loops: loops::Loops::new(threshold),
            #[cfg(not(feature = "trace"))]
            callbacks: FxHashMap::default(),
            #[cfg(test)]
            collect: false,
        }))
    }

    pub(in crate::jit) const fn stats(&self) -> OptimizingStats {
        let mut stats = self.stats;
        stats.code_bytes = self.code_bytes;
        stats.compile_work = self.work;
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
        max_frame_stack: &Cell<usize>,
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
            let frame_stack = function.frame_stack();
            if frame_stack > max_frame_stack.get() {
                max_frame_stack.set(frame_stack);
            }
            Candidate {
                prefers_inline_entry: function.plan.prefers_inline_entry(),
                function: Gc::new(function),
                target: Rc::new(NativeTarget::new()),
                shape_target: None,
                observed_inputs: Vec::new(),
                input_guard_deopts: 0,
                calls: 0,
                next_compile: threshold,
                versions: 0,
                dependency_refresh: false,
                feedback_refreshes: 0,
                loop_refresh: false,
                loop_attempted: false,
                depth_capped: false,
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
                    &self.max_frame_stack,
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
                drop((wrapper_code, forward));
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
            &self.max_frame_stack,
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
                &self.max_frame_stack,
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

    fn is_unresolved_construct_site(
        &self,
        function: &Function,
        code_id: u64,
        pc: u32,
        argc: usize,
    ) -> bool {
        if self.boundary_calls.contains(&(code_id, pc)) {
            return false;
        }
        let Some(ConstructFeedback::Target(target)) = self.construct_sites.get(&(code_id, pc))
        else {
            return true;
        };
        let Some(target_key) = target.target_key() else {
            return !matches!(target, ConstructTarget::Array { argc: a, .. } if *a == argc);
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
                !candidate.function.code().has_prototype_property()
                    || candidate.function.plan.needs_vm_frame
            }
            #[cfg(not(feature = "trace"))]
            ConstructTarget::ApplyForward { .. } => {
                !candidate.function.plan.is_pure_constructor_candidate()
            }
            ConstructTarget::Array { .. } => unreachable!("handled above"),
        }
    }

    fn has_unresolved_construct(&self, function: &Function) -> bool {
        if !function.plan.materializes {
            return false;
        }
        let code_id = function.code().debug_id;
        function
            .plan
            .construct_sites()
            .any(|(pc, argc)| self.is_unresolved_construct_site(function, code_id, pc, argc))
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
        let max_versions = MAX_VERSIONS + MAX_FEEDBACK_REFRESHES + u8::from(from_loop);
        let caller_active = caller
            .artifact
            .as_ref()
            .is_some_and(|art| art.enabled.get() != 0);
        if !in_entry && !caller_active {
            let hosts: Vec<Key> = self
                .functions
                .iter()
                .filter_map(|(&host_key, slot)| {
                    let host = slot.as_ref()?;
                    let art = host.artifact.as_ref()?;
                    (host_key != entry
                        && art.enabled.get() != 0
                        && art.dependencies.inlined_caller(exit_caller)
                        && host.versions < max_versions)
                        .then_some(host_key)
                })
                .collect();
            if hosts.is_empty() {
                if caller.artifact.is_none() {
                    return false;
                }
            } else {
                let caller_depth_capped = caller.depth_capped;
                let host_warmup = if caller_depth_capped { 1 } else { 2 };
                for host_key in hosts {
                    if let Some(Some(host)) = self.functions.get_mut(&host_key) {
                        if let Some(art) = &host.artifact {
                            art.refresh_call_targets();
                        }
                        if caller_depth_capped {
                            host.depth_capped = true;
                        }
                        host.next_compile = host.calls.saturating_add(host_warmup);
                        host.allow_feedback_refresh();
                        host.dependency_refresh = true;
                        if host.function.plan.has_loop_count {
                            host.loop_refresh = true;
                        }
                    }
                }
                return true;
            }
        }
        let Some(Some(owner)) = self.functions.get(&entry) else {
            return false;
        };
        let depth_capped = caller.depth_capped || owner.depth_capped;
        let direct = !in_entry || artifact.dependencies.calls_target(&caller.target);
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
        let warmup_calls = if depth_capped {
            1
        } else if in_entry {
            8
        } else {
            2
        };
        if let Some(Some(caller)) = self.functions.get_mut(&exit_caller) {
            if depth_capped {
                caller.depth_capped = true;
            }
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
            if depth_capped {
                owner.depth_capped = true;
            }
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
            if is_uncompiled_lazy_function(&caller_realm, &exit.callee) {
                return false;
            }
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
        let (is_direct, target_key) = match self.construct_sites.get(&site) {
            Some(ConstructFeedback::Target(target)) => (
                matches!(target, ConstructTarget::Direct { .. }),
                target.target_key(),
            ),
            _ => (false, None),
        };
        if let Some(key) = target_key
            && let Some(Some(candidate)) = self.functions.get(&key)
        {
            let target_disallowed = if is_direct {
                candidate.function.plan.needs_vm_frame
            } else {
                self.has_boundary_call(&candidate.function)
                    || candidate.target.materializes.get()
                    || candidate
                        .artifact
                        .as_ref()
                        .is_some_and(|target_artifact| target_artifact.may_materialize())
            };
            let target_active = if is_direct {
                candidate.target.is_active()
            } else {
                candidate.target.is_pure_active()
            };
            let target_retired = !target_active
                && (candidate.versions >= candidate.version_limit()
                    || candidate
                        .artifact
                        .as_ref()
                        .is_some_and(|target_artifact| !target_artifact.retry.get()));
            if target_disallowed || target_retired {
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
            let in_entry =
                exit.caller == entry || artifact.dependencies.inlined_caller(exit.caller);
            let compiled = if in_entry {
                artifact.dependencies.has_construct_site(exit.code, exit.pc)
            } else if let Some(caller_artifact) =
                caller.artifact.as_ref().filter(|a| a.enabled.get() != 0)
            {
                caller_artifact
                    .dependencies
                    .has_construct_site(exit.code, exit.pc)
            } else {
                self.functions.values().flatten().any(|host| {
                    host.artifact.as_ref().is_some_and(|art| {
                        art.enabled.get() != 0
                            && art.dependencies.inlined_caller(exit.caller)
                            && art.dependencies.has_construct_site(exit.code, exit.pc)
                    })
                })
            };
            if compiled {
                return false;
            }
            if !target_ready {
                return self.record_boundary_call(exit, entry, artifact, from_loop);
            }
        }
        if !self.refresh_for_exit(exit.caller, entry, artifact, from_loop) {
            return false;
        }
        if let Some(key) = target_key
            && let Some(Some(target)) = self.functions.get_mut(&key)
            && !(if is_direct {
                target.target.is_active()
            } else {
                target.target.is_pure_active()
            })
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
        let inserted = if self.boundary_calls.contains(&site) {
            false
        } else if self.boundary_calls.len() < MAX_SITES {
            self.boundary_calls.insert(site);
            true
        } else {
            return false;
        };
        if !inserted {
            let in_entry =
                exit.caller == entry || artifact.dependencies.inlined_caller(exit.caller);
            let compiled = if in_entry {
                artifact.dependencies.has_boundary_site(exit.code, exit.pc)
            } else if let Some(caller_artifact) = self
                .functions
                .get(&exit.caller)
                .and_then(Option::as_ref)
                .and_then(|caller| caller.artifact.as_ref())
                .filter(|a| a.enabled.get() != 0)
            {
                caller_artifact
                    .dependencies
                    .has_boundary_site(exit.code, exit.pc)
            } else {
                self.functions.values().flatten().any(|host| {
                    host.artifact.as_ref().is_some_and(|art| {
                        art.enabled.get() != 0
                            && art.dependencies.inlined_caller(exit.caller)
                            && art.dependencies.has_boundary_site(exit.code, exit.pc)
                    })
                })
            };
            if compiled {
                return false;
            }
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
            if is_uncompiled_lazy_function(&caller_realm, target_val) {
                return false;
            }
            return self.record_boundary_call(exit, entry, artifact, from_loop);
        };
        if Self::remember_function(
            &mut self.functions,
            &mut self.stats,
            &self.max_frame_stack,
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
            let in_entry =
                exit.caller == entry || artifact.dependencies.inlined_caller(exit.caller);
            let compiled = if in_entry {
                artifact
                    .dependencies
                    .has_call_target(exit.code, exit.pc, key)
            } else if let Some(caller_artifact) =
                caller.artifact.as_ref().filter(|a| a.enabled.get() != 0)
            {
                caller_artifact
                    .dependencies
                    .has_call_target(exit.code, exit.pc, key)
            } else {
                self.functions.values().flatten().any(|host| {
                    host.artifact.as_ref().is_some_and(|art| {
                        art.enabled.get() != 0
                            && art.dependencies.inlined_caller(exit.caller)
                            && art.dependencies.has_call_target(exit.code, exit.pc, key)
                    })
                })
            };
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
                    let caller_depth_capped = caller.depth_capped;
                    let compile_target = {
                        let Some(Some(target)) = self.functions.get_mut(&key) else {
                            return false;
                        };
                        target.calls = target.calls.saturating_add(1);
                        if target.depth_capped || caller_depth_capped {
                            target.depth_capped = true;
                            target.next_compile = target.calls;
                        } else {
                            let cap = target.calls.saturating_add(8);
                            target.next_compile = target.next_compile.min(cap);
                        }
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
        if exit.caller != entry
            && !artifact.dependencies.inlined_caller(exit.caller)
            && self.work < MAX_WORK
            && self.code_bytes < MAX_CODE_BYTES
        {
            let immediate = self
                .functions
                .get(&exit.caller)
                .and_then(Option::as_ref)
                .filter(|caller| {
                    caller.depth_capped
                        && !caller.target.is_active()
                        && caller.versions < caller.version_limit()
                })
                .map(|caller| Gc::clone(&caller.function));
            if let Some(caller_fn) = immediate
                && self.compile(&caller_fn, false).is_none()
                && let Some(Some(caller)) = self.functions.get_mut(&exit.caller)
                && let Some(caller_artifact) = &caller.artifact
            {
                caller_artifact.retry.set(false);
            }
        }
        true
    }

    /// Transitions this tier into preemption-checked mode the first time a
    /// context runs with an execution deadline or interrupt handle, disabling
    /// any existing artifacts compiled without per-entry/backedge checks.
    fn ensure_preemption_mode(&mut self, ctx: &Context) {
        if ctx.has_execution_deadline() && !self.preemption_checks {
            self.preemption_checks = true;
            for candidate in self.functions.values_mut().flatten() {
                if let Some(artifact) = &candidate.artifact
                    && artifact.enabled.get() != 0
                    && !artifact.preemption_checks
                {
                    artifact.disable();
                    candidate.versions = candidate.versions.saturating_sub(1);
                    candidate.next_compile = candidate.calls;
                    candidate.loop_refresh = true;
                }
            }
        }
    }

    fn entry(
        &mut self,
        ctx: &Context,
        key: Key,
        argc: usize,
        pc: u32,
        at_native_depth_cap: bool,
        viable: &mut bool,
    ) -> Option<(Key, Gc<Artifact>)> {
        self.ensure_preemption_mode(ctx);
        let caller = ctx.vm.frame();
        let caller_code = caller.code_block().debug_id;
        if let Some(entry) = self.functions.get(&key) {
            let Some(candidate) = entry.as_ref() else {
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
            if ((candidate.function.plan.needs_vm_frame && !candidate.function.plan.lazy_vm_env)
                || matches!(self.sites.get(&(caller_code, pc)), Some(Feedback::Full)))
                && self.boundary_calls.len() < MAX_SITES
            {
                self.boundary_calls.insert((caller_code, pc));
            }
            if candidate.prefers_baseline_entry(self.backend_id) {
                return None;
            }
            if let Some(artifact) = &candidate.artifact
                && artifact.enabled.get() != 0
            {
                let needs_loop_upgrade = candidate.function.plan.has_loop_count
                    && self.has_hot_loop(candidate.function.code().debug_id)
                    && artifact.dependencies.has_retired_callee();
                if !needs_loop_upgrade {
                    *viable = true;
                    return Some((key, Gc::clone(artifact)));
                }
            }
        }
        let value = ctx.vm.stack.calling_convention_get_function(argc);
        let was_absent = !self.functions.contains_key(&key);
        let function = {
            let Some(candidate) = Self::remember_function(
                &mut self.functions,
                &mut self.stats,
                &self.max_frame_stack,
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
            if ((candidate.function.plan.needs_vm_frame && !candidate.function.plan.lazy_vm_env)
                || matches!(self.sites.get(&(caller_code, pc)), Some(Feedback::Full)))
                && self.boundary_calls.len() < MAX_SITES
            {
                self.boundary_calls.insert((caller_code, pc));
            }
            Gc::clone(&candidate.function)
        };
        if was_absent {
            self.refresh_unvirtualized_local_closures(Some(key));
        }
        if function.plan.has_loop_count && self.has_hot_loop(function.code().debug_id) {
            if let Some(Some(candidate)) = self.functions.get_mut(&key)
                && candidate
                    .artifact
                    .as_ref()
                    .is_none_or(|a| a.enabled.get() == 0)
            {
                ObservedInput::observe_call_stack(&mut candidate.observed_inputs, ctx, argc, false);
            }
            if self.has_unresolved_construct(&function) {
                graph::seed_feedback(self, &function);
            }
            if !self.has_unresolved_construct(&function)
                && let Some(artifact) = self.loop_artifact(key)
            {
                *viable = true;
                return Some((key, artifact));
            }
        }
        let candidate = self.functions.get_mut(&key)?.as_mut()?;
        if candidate
            .artifact
            .as_ref()
            .is_none_or(|a| a.enabled.get() == 0)
        {
            ObservedInput::observe_call_stack(&mut candidate.observed_inputs, ctx, argc, false);
        }
        if candidate.prefers_inline_entry {
            return None;
        }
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
        if at_native_depth_cap {
            candidate.depth_capped = true;
        }
        candidate.calls = candidate.calls.saturating_add(1);
        let warm_loop_ready = candidate.artifact.is_none()
            && candidate.next_compile == self.threshold
            && !candidate.function.plan.needs_vm_frame
            && candidate.function.plan.bytecodes <= 256
            && !self.warm_loops.is_empty()
            && self
                .warm_loops
                .contains(&candidate.function.code().debug_id);
        let depth_cap_ready = at_native_depth_cap
            && candidate.artifact.is_none()
            && candidate.next_compile == self.threshold
            && candidate.calls >= 2
            && (candidate.function.plan.has_loop_count || candidate.function.plan.has_nested_calls);
        if (!warm_loop_ready && !depth_cap_ready && candidate.calls != candidate.next_compile)
            || self.work >= MAX_WORK
            || self.code_bytes >= MAX_CODE_BYTES
        {
            return None;
        }
        if warm_loop_ready || depth_cap_ready || candidate.calls == self.threshold {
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

    #[allow(clippy::too_many_arguments)]
    fn entry_for_function_call(
        &mut self,
        ctx: &Context,
        key: Key,
        raw_argc: usize,
        pc: u32,
        this_is_object: bool,
        at_native_depth_cap: bool,
        viable: &mut bool,
    ) -> Option<PreparedEntry> {
        self.ensure_preemption_mode(ctx);
        let fn_call_val = ctx.vm.stack.calling_convention_get_function(raw_argc);
        let caller = ctx.vm.frame();
        let caller_code = caller.code_block().debug_id;
        if let Some(entry) = self.functions.get(&key) {
            let Some(candidate) = entry.as_ref() else {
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
            if ((candidate.function.plan.needs_vm_frame && !candidate.function.plan.lazy_vm_env)
                || matches!(
                    self.fn_call_sites.get(&(caller_code, pc)),
                    Some((_, Feedback::Full))
                ))
                && self.boundary_calls.len() < MAX_SITES
            {
                self.boundary_calls.insert((caller_code, pc));
            }
            if candidate.prefers_baseline_entry(self.backend_id) {
                return None;
            }
            if let Some(artifact) = &candidate.artifact
                && artifact.enabled.get() != 0
            {
                let needs_loop_upgrade = candidate.function.plan.has_loop_count
                    && self.has_hot_loop(candidate.function.code().debug_id)
                    && artifact.dependencies.has_retired_callee();
                if !needs_loop_upgrade {
                    *viable = true;
                    return Some(PreparedEntry {
                        key,
                        artifact: Gc::clone(artifact),
                        max_frame_stack: Rc::clone(&self.max_frame_stack),
                        profile: self.profile.as_deref().map_or(ptr::null(), ptr::from_ref),
                        const_gen: self.const_gen_ptr(),
                        last_obj_epoch: self.last_obj_epoch_ptr(),
                        const_watch: self.const_watch_ptr(),
                        #[cfg(test)]
                        collect: self.collect,
                    });
                }
            }
        }
        let value = ctx.vm.stack.calling_convention_get_this(raw_argc);
        let function = {
            let Some(candidate) = Self::remember_function(
                &mut self.functions,
                &mut self.stats,
                &self.max_frame_stack,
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
            if ((candidate.function.plan.needs_vm_frame && !candidate.function.plan.lazy_vm_env)
                || matches!(
                    self.fn_call_sites.get(&(caller_code, pc)),
                    Some((_, Feedback::Full))
                ))
                && self.boundary_calls.len() < MAX_SITES
            {
                self.boundary_calls.insert((caller_code, pc));
            }
            Gc::clone(&candidate.function)
        };
        let loop_artifact =
            if function.plan.has_loop_count && self.has_hot_loop(function.code().debug_id) {
                if let Some(Some(candidate)) = self.functions.get_mut(&key)
                    && candidate
                        .artifact
                        .as_ref()
                        .is_none_or(|a| a.enabled.get() == 0)
                {
                    ObservedInput::observe_call_stack(
                        &mut candidate.observed_inputs,
                        ctx,
                        raw_argc,
                        false,
                    );
                }
                if self.has_unresolved_construct(&function) {
                    graph::seed_feedback(self, &function);
                }
                if self.has_unresolved_construct(&function) {
                    None
                } else {
                    self.loop_artifact(key)
                }
            } else {
                None
            };
        let artifact = if let Some(artifact) = loop_artifact {
            *viable = true;
            artifact
        } else {
            let candidate = self.functions.get_mut(&key)?.as_mut()?;
            if candidate
                .artifact
                .as_ref()
                .is_none_or(|a| a.enabled.get() == 0)
            {
                ObservedInput::observe_call_stack(
                    &mut candidate.observed_inputs,
                    ctx,
                    raw_argc,
                    false,
                );
            }
            if candidate.prefers_inline_entry {
                return None;
            }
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
                    let Some(artifact) = self.compile(&function, false) else {
                        if let Some(Some(candidate)) = self.functions.get_mut(&key)
                            && let Some(artifact) = &candidate.artifact
                        {
                            artifact.retry.set(false);
                        }
                        return None;
                    };
                    artifact
                }
            } else {
                if candidate.versions >= candidate.version_limit() {
                    return None;
                }
                *viable = self.work < MAX_WORK && self.code_bytes < MAX_CODE_BYTES;
                if at_native_depth_cap {
                    candidate.depth_capped = true;
                }
                candidate.calls = candidate.calls.saturating_add(1);
                let depth_cap_ready = at_native_depth_cap
                    && candidate.next_compile == self.threshold
                    && candidate.calls >= 2
                    && (candidate.function.plan.has_loop_count
                        || candidate.function.plan.has_nested_calls);
                if (!depth_cap_ready && candidate.calls != candidate.next_compile)
                    || self.work >= MAX_WORK
                    || self.code_bytes >= MAX_CODE_BYTES
                {
                    return None;
                }
                if depth_cap_ready || candidate.calls == self.threshold {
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
                artifact
            }
        };
        Some(PreparedEntry {
            key,
            artifact,
            max_frame_stack: Rc::clone(&self.max_frame_stack),
            profile: self.profile.as_deref().map_or(ptr::null(), ptr::from_ref),
            const_gen: self.const_gen_ptr(),
            last_obj_epoch: self.last_obj_epoch_ptr(),
            const_watch: self.const_watch_ptr(),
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
            && (!from_loop || !artifact.dependencies.has_retired_callee())
        {
            return Some(Gc::clone(artifact));
        }
        if function.prefers_indexed_scan(self.backend_id)
            || candidate.versions >= candidate.version_limit() + u8::from(from_loop)
            || ancestors.contains(&key)
            || self.work >= MAX_WORK
            || self.code_bytes >= MAX_CODE_BYTES
        {
            return None;
        }
        let target = Rc::clone(&candidate.target);
        let pre_created_shape_target = if candidate.shape_target.is_none() {
            if let Some((written_globals, written_properties, written_captured)) =
                graph::estimate_shape_target(self, function)
            {
                let st = Rc::new(ShapeTarget::new(
                    written_globals,
                    written_properties,
                    written_captured,
                    graph::KnownType::Any,
                ));
                if let Some(Some(candidate)) = self.functions.get_mut(&key) {
                    candidate.shape_target = Some(Rc::clone(&st));
                }
                Some(st)
            } else {
                None
            }
        } else {
            None
        };
        graph::seed_feedback(self, function);
        let parent_depth_capped = self
            .functions
            .get(&key)
            .and_then(Option::as_ref)
            .is_some_and(|c| c.depth_capped);
        if !ancestors.is_full() {
            let nested = !ancestors.is_empty();
            ancestors.push(key);
            for dependency in graph::dependencies(self, function, nested || from_loop) {
                if parent_depth_capped
                    && let Some(Some(dep)) = self.functions.get_mut(&dependency.key)
                {
                    dep.depth_capped = true;
                }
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
        let compiled = (|| {
            if self.work >= MAX_WORK || self.code_bytes >= MAX_CODE_BYTES {
                return None;
            }
            let plan = graph::select(self, function, ancestors)?;
            let serial = self.serial;
            self.serial += 1;
            graph::compile(
                self,
                function,
                &target,
                &plan,
                serial,
                from_loop && ancestors.is_empty(),
            )
        })();
        let Some(artifact) = compiled else {
            if let Some(pre) = pre_created_shape_target {
                pre.retire();
                if let Some(Some(candidate)) = self.functions.get_mut(&key)
                    && candidate
                        .shape_target
                        .as_ref()
                        .is_some_and(|existing| Rc::ptr_eq(existing, &pre))
                {
                    candidate.shape_target = None;
                }
                self.invalidate_retired_shape_callers();
            }
            return None;
        };
        let may_materialize = artifact.may_materialize();
        let may_allocate_gc = may_materialize || artifact.may_allocate_gc;
        let candidate = self.functions.get_mut(&key)?.as_mut()?;
        if let Some(prev) = &candidate.artifact
            && let Some(prev_st) = prev.shape_target.get()
            && prev_st.lean_artifact.get() == ptr::from_ref(&**prev)
        {
            prev_st.clear_lean();
        }
        candidate.versions += 1;
        candidate.artifact = Some(Gc::clone(&artifact));
        let artifact_ptr = ptr::from_ref(&*artifact);
        candidate.target.entry.set(artifact.entry as usize);
        candidate.target.pure_entry.set(if may_materialize {
            0
        } else {
            artifact.entry as usize
        });
        candidate.target.no_gc_entry.set(if may_allocate_gc {
            0
        } else {
            artifact.entry as usize
        });
        candidate.target.recursive.set(artifact.recursive);
        let became_materializing = may_materialize && !candidate.target.materializes.get();
        if became_materializing {
            candidate.target.materializes.set(true);
        }
        let became_allocating = may_allocate_gc && !candidate.target.allocates_gc.get();
        if became_allocating {
            candidate.target.allocates_gc.set(true);
        }
        let mut shape_target_retired = false;
        if !may_materialize && artifact.preserves_shapes && artifact.stable_shape_preservation {
            let reuse = candidate.shape_target.as_ref().is_some_and(|existing| {
                !existing.retired.get()
                    && (!artifact.may_allocate_gc || existing.may_allocate_gc)
                    && artifact
                        .written_globals
                        .is_subset_of(&existing.written_globals)
                    && artifact
                        .written_properties
                        .is_subset_of(&existing.written_properties)
                    && artifact
                        .written_captured
                        .is_subset_of(&existing.written_captured)
                    && existing.return_type.get().join(artifact.return_type)
                        == existing.return_type.get()
                    && existing.lean_contract.is_none_or(|existing_lean| {
                        artifact.lean_entry != 0
                            && artifact
                                .lean_contract
                                .is_some_and(|new_lean| new_lean.compatible_with(existing_lean))
                    })
            });
            let published = if reuse {
                let st = Rc::clone(candidate.shape_target.as_ref().expect("checked reuse"));
                if st.entry.get() == 0 {
                    st.return_type.set(artifact.return_type);
                }
                st.entry.set(artifact.entry as usize);
                if st.lean_contract.is_some() && artifact.lean_entry != 0 {
                    st.lean_entry.set(artifact.lean_entry);
                    st.lean_artifact.set(artifact_ptr);
                }
                st
            } else {
                if let Some(old) = candidate.shape_target.take() {
                    old.retire();
                    shape_target_retired = true;
                }
                let (lean_entry, lean_contract, lean_art) = if artifact.lean_entry != 0 {
                    (artifact.lean_entry, artifact.lean_contract, artifact_ptr)
                } else {
                    (0, None, ptr::null())
                };
                let st = Rc::new(ShapeTarget::with_entry(
                    artifact.entry as usize,
                    lean_entry,
                    lean_contract,
                    lean_art,
                    artifact.may_allocate_gc,
                    artifact.written_globals.clone(),
                    artifact.written_properties.clone(),
                    artifact.written_captured.clone(),
                    artifact.return_type,
                ));
                candidate.shape_target = Some(Rc::clone(&st));
                st
            };
            drop(artifact.shape_target.set(published));
        } else if let Some(old) = candidate.shape_target.take() {
            old.retire();
            shape_target_retired = true;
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
        if became_allocating {
            for other in self.functions.values_mut().flatten() {
                if let Some(other_artifact) = &other.artifact
                    && other_artifact.enabled.get() != 0
                    && other_artifact.dependencies.has_allocating_no_gc_target()
                {
                    other_artifact.refresh_call_targets();
                    other.dependency_refresh = true;
                    other.allow_feedback_refresh();
                    other.next_compile = other.calls.saturating_add(1);
                }
            }
        }
        if shape_target_retired {
            self.invalidate_retired_shape_callers();
        }
        self.refresh_unvirtualized_local_closures(Some(key));
        Some(artifact)
    }

    fn refresh_unvirtualized_local_closures(&mut self, skip_key: Option<Key>) {
        let pending: Vec<(Key, Gc<Function>)> = self
            .functions
            .iter()
            .filter_map(|(&other_key, entry)| {
                if skip_key == Some(other_key) {
                    return None;
                }
                let other = entry.as_ref()?;
                if other.versions >= other.version_limit() {
                    return None;
                }
                let other_artifact = other.artifact.as_ref()?;
                if other_artifact.enabled.get() == 0 || !other_artifact.unvirtualized_local_closures
                {
                    return None;
                }
                Some((other_key, Gc::clone(&other.function)))
            })
            .collect();
        for (other_key, other_fn) in pending {
            if graph::select(self, &other_fn, &[])
                .is_some_and(|sel| !sel.virtual_closures.is_empty())
                && let Some(Some(other)) = self.functions.get_mut(&other_key)
            {
                if let Some(other_artifact) = &other.artifact {
                    other_artifact.refresh_call_targets();
                }
                other.dependency_refresh = true;
                other.allow_feedback_refresh();
                other.next_compile = other.calls.saturating_add(1);
            }
        }
    }

    fn invalidate_retired_shape_callers(&mut self) {
        for other in self.functions.values_mut().flatten() {
            if let Some(other_artifact) = &other.artifact
                && other_artifact.enabled.get() != 0
                && (other_artifact.dependencies.has_retired_shape_target()
                    || other_artifact.dependencies.has_invalid_field_reps()
                    || other_artifact.dependencies.has_invalid_const_deps())
            {
                other_artifact.refresh_call_targets();
                other.dependency_refresh = true;
                other.allow_feedback_refresh();
                other.next_compile = other.calls.saturating_add(1);
            }
        }
    }

    fn prepared_entry(&self, key: Key, artifact: Gc<Artifact>) -> PreparedEntry {
        PreparedEntry {
            key,
            artifact,
            max_frame_stack: Rc::clone(&self.max_frame_stack),
            profile: self.profile.as_deref().map_or(ptr::null(), ptr::from_ref),
            const_gen: self.const_gen_ptr(),
            last_obj_epoch: self.last_obj_epoch_ptr(),
            const_watch: self.const_watch_ptr(),
            #[cfg(test)]
            collect: self.collect,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke(
        &mut self,
        ctx: &mut Context,
        key: Key,
        argc: usize,
        pc: u32,
        continuation: u32,
        at_native_depth_cap: bool,
        viable: &mut bool,
    ) -> Option<Dispatch> {
        let (key, artifact) = self.entry(ctx, key, argc, pc, at_native_depth_cap, viable)?;
        let entry = self.prepared_entry(key, artifact);
        if entry.artifact.may_materialize() {
            return Some(Dispatch::Materialize(entry));
        }
        let tier_ptr = ptr::from_mut(self);
        let run = entry.run::<false, false>(ctx, argc, continuation, tier_ptr)?;
        self.record(&entry, &run, entry.artifact.reclaims_roots);
        Some(Dispatch::Complete(run.execution.into_outcome()))
    }

    fn refresh_retired_callees(&mut self, artifact: &Artifact) -> bool {
        if artifact.dependencies.has_materialized_pure_target()
            || artifact.dependencies.has_allocating_no_gc_target()
            || artifact.dependencies.has_retired_shape_target()
            || artifact.dependencies.has_invalid_field_reps()
            || artifact.dependencies.has_invalid_const_deps()
        {
            return false;
        }
        let mut to_refresh = Vec::new();
        let mut waiting_warmup = false;
        for dep in artifact.dependencies.functions() {
            let key = dep.key;
            let Some(Some(candidate)) = self.functions.get(&key) else {
                continue;
            };
            if candidate.target.is_active() {
                continue;
            }
            let retryable = candidate
                .artifact
                .as_ref()
                .is_some_and(|dep_artifact| dep_artifact.retry.get())
                && candidate.versions < candidate.version_limit();
            if !retryable {
                return false;
            }
            if candidate.calls >= candidate.next_compile {
                if !to_refresh
                    .iter()
                    .any(|existing: &Gc<Function>| existing.key == key)
                {
                    to_refresh.push(Gc::clone(dep));
                }
            } else {
                waiting_warmup = true;
            }
        }
        for dep in to_refresh {
            drop(self.compile(&dep, false));
        }
        artifact.enabled.get() != 0
            && (!artifact.dependencies.has_retired_callee() || waiting_warmup)
    }

    fn loop_artifact(&mut self, key: Key) -> Option<Gc<Artifact>> {
        let existing = {
            let candidate = self.functions.get(&key)?.as_ref()?;
            candidate
                .artifact
                .as_ref()
                .and_then(|artifact| (artifact.enabled.get() != 0).then(|| Gc::clone(artifact)))
        };
        if let Some(artifact) = existing
            && (!artifact.dependencies.has_retired_callee()
                || self.refresh_retired_callees(&artifact))
        {
            return Some(artifact);
        }
        let candidate = self.functions.get_mut(&key)?.as_mut()?;
        let retired_callee = candidate.artifact.as_ref().is_some_and(|artifact| {
            artifact.enabled.get() != 0 && artifact.dependencies.has_retired_callee()
        });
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

    pub(in crate::jit) fn has_hot_loop(&self, code_id: u64) -> bool {
        !self.hot_loops.is_empty() && self.hot_loops.contains(&code_id)
    }

    fn invoke_prepared(&mut self, ctx: &mut Context) -> Option<Dispatch> {
        self.ensure_preemption_mode(ctx);
        let frame = ctx.vm.frame();
        if frame.pc != 0 || frame.construct() || !self.has_hot_loop(frame.code_block().debug_id) {
            return None;
        }
        let argc = frame.argument_count as usize;
        let value = ctx.vm.stack.frame_function(frame);
        let key = Key::from_value(value, argc)?;
        let function = {
            let candidate = Self::remember_function(
                &mut self.functions,
                &mut self.stats,
                &self.max_frame_stack,
                self.threshold,
                &frame.realm,
                key,
                value,
            )?;
            if candidate
                .artifact
                .as_ref()
                .is_none_or(|a| a.enabled.get() == 0)
            {
                ObservedInput::observe_call_stack(&mut candidate.observed_inputs, ctx, argc, true);
            }
            Gc::clone(&candidate.function)
        };
        if !function.plan.has_loop_count
            || function.prefers_indexed_scan(self.backend_id)
            || function.plan.needs_vm_frame
            || !function.same_frame_origin(frame)
        {
            return None;
        }
        if self.has_unresolved_construct(&function) {
            graph::seed_feedback(self, &function);
            if self.has_unresolved_construct(&function) {
                return None;
            }
        }
        let artifact = self.loop_artifact(key)?;
        if artifact.needs_vm_frame {
            return None;
        }
        let entry = self.prepared_entry(key, artifact);
        if entry.artifact.may_materialize() {
            return Some(Dispatch::Materialize(entry));
        }
        let tier_ptr = ptr::from_mut(self);
        let run = entry.run::<false, true>(ctx, argc, 0, tier_ptr)?;
        self.stats.prepared_entries += 1;
        self.record(&entry, &run, true);
        Some(Dispatch::Complete(run.execution.into_outcome()))
    }

    fn record(&mut self, entry: &PreparedEntry, run: &RunResult, from_loop: bool) {
        self.stats.entries += 1;
        self.stats.loop_entries = self.stats.loop_entries.saturating_add(run.loop_entries);
        self.stats.loop_iterations = self
            .stats
            .loop_iterations
            .saturating_add(run.loop_iterations);
        self.stats.loop_exits = self.stats.loop_exits.saturating_add(run.loop_exits);
        if matches!(
            run.execution,
            Execution::Preempted | Execution::StackOverflow
        ) || run.tail_call_bounced
        {
            return;
        }
        let artifact = &entry.artifact;
        let samples = artifact.samples.get().saturating_add(1);
        artifact.samples.set(samples);
        let Execution::GuardExit(call_exit) = &run.execution else {
            artifact.misses.set(0);
            return;
        };
        if let Some(mutated) = run.mutated_global {
            self.handle_mutated_global(mutated, entry.key, artifact, from_loop);
            return;
        }
        if artifact.dependencies.has_invalid_field_reps() {
            self.handle_invalid_field_reps(entry.key, artifact, from_loop);
            return;
        }
        if artifact.dependencies.has_invalid_const_deps() {
            self.handle_invalid_const_deps(entry.key, artifact, from_loop);
            return;
        }
        if let Some((deopt_key, ref actual_inputs)) = run.deopted_input
            && self.handle_input_guard_deopt(
                deopt_key,
                actual_inputs,
                entry.key,
                artifact,
                from_loop,
            )
        {
            return;
        }
        if let Some((code_id, pc, mode)) = run.deopted_ic
            && self.handle_ic_deopt((code_id, pc), mode, entry.key, artifact, from_loop)
        {
            return;
        }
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

    fn handle_invalid_field_reps(&mut self, entry: Key, artifact: &Artifact, from_loop: bool) {
        self.stats.exits += 1;
        let mut hosts: Vec<Key> = self
            .functions
            .iter()
            .filter_map(|(&host_key, slot)| {
                let host = slot.as_ref()?;
                let art = host.artifact.as_ref()?;
                (art.enabled.get() != 0 && art.dependencies.has_invalid_field_reps())
                    .then_some(host_key)
            })
            .collect();
        if !hosts.contains(&entry) {
            hosts.push(entry);
        }
        for host_key in hosts {
            if let Some(Some(candidate)) = self.functions.get_mut(&host_key) {
                if let Some(art) = &candidate.artifact {
                    art.refresh_call_targets();
                }
                if host_key == entry {
                    artifact.refresh_call_targets();
                }
                candidate.allow_feedback_refresh();
                candidate.next_compile = candidate.calls.saturating_add(1);
                if from_loop || candidate.function.plan.has_loop_count {
                    candidate.loop_refresh = true;
                }
            }
        }
    }

    fn handle_invalid_const_deps(&mut self, entry: Key, artifact: &Artifact, from_loop: bool) {
        self.stats.exits += 1;
        let mut hosts: Vec<Key> = self
            .functions
            .iter()
            .filter_map(|(&host_key, slot)| {
                let host = slot.as_ref()?;
                let art = host.artifact.as_ref()?;
                (art.enabled.get() != 0 && art.dependencies.has_invalid_const_deps())
                    .then_some(host_key)
            })
            .collect();
        if !hosts.contains(&entry) {
            hosts.push(entry);
        }
        for host_key in hosts {
            if let Some(Some(candidate)) = self.functions.get_mut(&host_key) {
                if let Some(art) = &candidate.artifact {
                    art.refresh_call_targets();
                }
                if host_key == entry {
                    artifact.refresh_call_targets();
                }
                candidate.allow_feedback_refresh();
                candidate.next_compile = candidate.calls.saturating_add(1);
                if from_loop || candidate.function.plan.has_loop_count {
                    candidate.loop_refresh = true;
                }
            }
        }
    }

    fn handle_mutated_global(
        &mut self,
        mutated: (usize, u32),
        entry: Key,
        artifact: &Artifact,
        from_loop: bool,
    ) {
        self.mutated_globals.insert(mutated);
        self.stats.exits += 1;
        let mut hosts: Vec<Key> = self
            .functions
            .iter()
            .filter_map(|(&host_key, slot)| {
                let host = slot.as_ref()?;
                let art = host.artifact.as_ref()?;
                (art.enabled.get() != 0 && art.dependencies.has_const_global(mutated))
                    .then_some(host_key)
            })
            .collect();
        if !hosts.contains(&entry) {
            hosts.push(entry);
        }
        for host_key in hosts {
            if let Some(Some(candidate)) = self.functions.get_mut(&host_key) {
                if let Some(art) = &candidate.artifact {
                    art.refresh_call_targets();
                }
                if host_key == entry {
                    artifact.refresh_call_targets();
                }
                candidate.allow_feedback_refresh();
                candidate.next_compile = candidate.calls.saturating_add(1);
                if from_loop || candidate.function.plan.has_loop_count {
                    candidate.loop_refresh = true;
                }
            }
        }
    }

    fn handle_ic_deopt(
        &mut self,
        site: (u64, u32),
        mode: u8,
        entry: Key,
        artifact: &Artifact,
        from_loop: bool,
    ) -> bool {
        const MAX_IC_SPECULATE_REFRESHES: u8 = 2;
        const LARGE_ARTIFACT_IR_WORK: usize = 2_000;
        let allow_retry = mode == IC_DEOPT_ALLOW_RETRY;
        let single_site = mode == IC_DEOPT_SINGLE_SITE;
        let count = self.ic_deopt_refreshes.entry(site).or_insert(0);
        *count = count.saturating_add(1);
        let mut should_fallback = !allow_retry || *count >= MAX_IC_SPECULATE_REFRESHES;
        let max_versions = MAX_VERSIONS + MAX_FEEDBACK_REFRESHES + u8::from(from_loop);

        let entry_has_site = artifact.dependencies.has_speculative_ic(site);
        let mut hosts: Vec<Key> = self
            .functions
            .iter()
            .filter_map(|(&host_key, slot)| {
                let host = slot.as_ref()?;
                let art = host.artifact.as_ref()?;
                (art.enabled.get() != 0 && art.dependencies.has_speculative_ic(site))
                    .then_some(host_key)
            })
            .collect();
        if entry_has_site && !hosts.contains(&entry) {
            hosts.push(entry);
        }
        if hosts.is_empty() {
            self.ic_fallback_sites.insert(site);
            return false;
        }
        let mut large_host = entry_has_site && artifact.ir_work >= LARGE_ARTIFACT_IR_WORK;
        if large_host && !allow_retry && !single_site {
            self.no_speculate_ic_hosts.insert(entry);
        }
        for &host_key in &hosts {
            if let Some(Some(host)) = self.functions.get(&host_key) {
                if host.versions + 1 >= max_versions {
                    should_fallback = true;
                }
                if host
                    .artifact
                    .as_ref()
                    .is_some_and(|art| art.ir_work >= LARGE_ARTIFACT_IR_WORK)
                {
                    large_host = true;
                    if !allow_retry && !single_site {
                        self.no_speculate_ic_hosts.insert(host_key);
                    }
                }
            }
        }
        if should_fallback {
            let code_id = site.0;
            self.ic_fallback_sites.insert(site);
            let fallbacks_in_code = self
                .ic_fallback_sites
                .iter()
                .filter(|&&(c, _)| c == code_id)
                .count();
            if !allow_retry && !single_site && (large_host || fallbacks_in_code >= 2) {
                let mut bulk = Vec::new();
                for &host_key in &hosts {
                    if let Some(Some(host)) = self.functions.get(&host_key)
                        && let Some(art) = &host.artifact
                    {
                        for &(c, p, site_retry) in art.dependencies.speculative_ic_sites() {
                            if c == code_id && !site_retry {
                                bulk.push((c, p));
                            }
                        }
                    }
                }
                for &(c, p, site_retry) in artifact.dependencies.speculative_ic_sites() {
                    if c == code_id && !site_retry {
                        bulk.push((c, p));
                    }
                }
                self.ic_fallback_sites.extend(bulk);
            }
        }
        let mut refreshed_any = false;
        for host_key in hosts {
            if let Some(Some(host)) = self.functions.get_mut(&host_key)
                && host.versions < max_versions
            {
                if let Some(art) = &host.artifact {
                    art.refresh_call_targets();
                }
                if host_key == entry {
                    artifact.refresh_call_targets();
                }
                host.allow_feedback_refresh();
                host.next_compile = host.calls.saturating_add(1);
                if from_loop || host.function.plan.has_loop_count {
                    host.loop_refresh = true;
                }
                refreshed_any = true;
            }
        }
        if refreshed_any {
            self.stats.exits += 1;
            return true;
        }
        false
    }

    fn observed_inputs(&self, key: Key) -> Option<&[ObservedInput]> {
        self.functions
            .get(&key)
            .and_then(Option::as_ref)
            .map(|c| c.observed_inputs.as_slice())
    }

    fn handle_input_guard_deopt(
        &mut self,
        deopt_key: Key,
        actual_inputs: &[JsValue],
        entry: Key,
        artifact: &Artifact,
        from_loop: bool,
    ) -> bool {
        let Some(Some(candidate)) = self.functions.get_mut(&deopt_key) else {
            return false;
        };
        candidate.input_guard_deopts = candidate.input_guard_deopts.saturating_add(1);
        let changed = ObservedInput::observe_slice(&mut candidate.observed_inputs, actual_inputs);
        if !changed
            || candidate.input_guard_deopts >= 4
            || candidate.versions.saturating_add(1) >= candidate.version_limit()
        {
            for slot in &mut candidate.observed_inputs {
                *slot = ObservedInput::Any;
            }
        }
        let max_versions = MAX_VERSIONS + MAX_FEEDBACK_REFRESHES + u8::from(from_loop);
        if candidate.versions < max_versions {
            if let Some(art) = &candidate.artifact {
                art.refresh_call_targets();
            }
            if deopt_key == entry {
                artifact.refresh_call_targets();
            }
            candidate.allow_feedback_refresh();
            candidate.next_compile = candidate.calls.saturating_add(1);
            if from_loop || candidate.function.plan.has_loop_count {
                candidate.loop_refresh = true;
            }
            self.stats.exits += 1;
            return true;
        }
        false
    }

    fn record_fast_exit(
        &mut self,
        key: Key,
        artifact: &Gc<Artifact>,
        call_exit: Option<&CallExit>,
        mutated_global: Option<(usize, u32)>,
        deopted_ic: Option<(u64, u32, u8)>,
        deopted_input: Option<&(Key, Vec<JsValue>)>,
    ) {
        let samples = artifact.samples.get().saturating_add(1);
        artifact.samples.set(samples);
        if let Some(mutated) = mutated_global {
            self.handle_mutated_global(mutated, key, artifact, false);
            return;
        }
        if artifact.dependencies.has_invalid_field_reps() {
            self.handle_invalid_field_reps(key, artifact, false);
            return;
        }
        if artifact.dependencies.has_invalid_const_deps() {
            self.handle_invalid_const_deps(key, artifact, false);
            return;
        }
        if let Some((deopt_key, actual_inputs)) = deopted_input
            && self.handle_input_guard_deopt(*deopt_key, actual_inputs, key, artifact, false)
        {
            return;
        }
        if let Some((code_id, pc, mode)) = deopted_ic
            && self.handle_ic_deopt((code_id, pc), mode, key, artifact, false)
        {
            return;
        }
        let transient = call_exit.is_some_and(|call| self.observe_exit(call, key, artifact, false));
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

#[inline]
fn cached_stack_floor(marker_addr: usize) -> Option<usize> {
    thread_local! {
        static STACK_BOUNDS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    }
    let (high, low) = STACK_BOUNDS.get();
    if marker_addr <= high && marker_addr > low {
        let remaining = marker_addr - low;
        if remaining >= 4 * EXIT_RESERVE {
            return Some(low.saturating_add(EXIT_RESERVE));
        }
    }
    let remaining = stacker::remaining_stack()?;
    let new_low = marker_addr.saturating_sub(remaining);
    if remaining < 2 * EXIT_RESERVE {
        return None;
    }
    STACK_BOUNDS.set((marker_addr, new_low));
    Some(new_low.saturating_add(EXIT_RESERVE))
}

impl PreparedEntry {
    fn can_prepare_materializing(&self, ctx: &Context) -> bool {
        let artifact = &self.artifact;
        let limits = ctx.runtime_limits();
        let caller_depth = ctx.vm.frames.len() - 1;
        let depth = limits.recursion_depth(caller_depth, ctx.vm.host_call_depth);
        let max_depth = limits.recursion_limit().saturating_sub(depth);
        let headroom = limits.stack_size_limit().saturating_sub(ctx.vm.stack.len());
        if max_depth == 0
            || (!artifact.recursive && artifact.depth > max_depth)
            || headroom.saturating_sub(artifact.frame_stack + 1) < artifact.inline_stack
        {
            return false;
        }
        let marker = 0_u8;
        cached_stack_floor(&raw const marker as usize).is_some()
    }

    fn run<const MATERIALIZES: bool, const PREPARED: bool>(
        &self,
        ctx: &mut Context,
        argc: usize,
        continuation: u32,
        tier: *mut Tier,
    ) -> Option<RunResult> {
        struct ScopedActivation(MaybeUninit<Activation>);
        impl Drop for ScopedActivation {
            fn drop(&mut self) {
                // SAFETY: initialized in-place immediately below before any early return.
                unsafe { self.0.assume_init_drop() };
            }
        }
        let artifact = &self.artifact;
        debug_assert_eq!(MATERIALIZES, artifact.may_materialize());
        let limits = ctx.runtime_limits();
        let caller_depth = ctx.vm.frames.len() - 1 - usize::from(PREPARED);
        let depth = limits.recursion_depth(caller_depth, ctx.vm.host_call_depth);
        let recursion_budget = limits.recursion_limit().saturating_sub(depth);
        let headroom = limits.stack_size_limit().saturating_sub(ctx.vm.stack.len());
        let remaining_stack = headroom.saturating_sub(1);
        let entry_has_dynamic = artifact.dependencies.has_dynamic_target();
        let entry_per_frame = artifact_per_frame(artifact, self.max_frame_stack.get());
        let max_depth = recursion_budget;
        let tail_call_depth_limit = (limits.recursion_limit() / 2)
            .min(256)
            .saturating_sub(depth);
        if max_depth == 0
            || (!artifact.recursive && artifact.depth > max_depth)
            || remaining_stack < artifact.inline_stack
        {
            return None;
        }
        if !MATERIALIZES
            && !artifact.recursive
            && !entry_has_dynamic
            && ctx.vm.stack.len().saturating_add(artifact.stack) >= limits.stack_size_limit()
        {
            return None;
        }

        let marker = 0_u8;
        let stack_floor = cached_stack_floor(&raw const marker as usize)?;
        let mut boundary = MATERIALIZES.then(|| Boundary {
            context: ptr::from_mut(ctx),
            continuation,
            outcome: None,
            retain_frame: artifact.retains_frame,
            prepared: PREPARED,
            resumed_nested: false,
            caller: None,
            pending_register: None,
        });
        let mut objects_slot = MaybeUninit::<ObjectRoots>::uninit();
        let objects: &ObjectRoots = ObjectRoots::init_in_place(&mut objects_slot);
        debug_assert!(
            !ctx.has_execution_deadline() || self.artifact.preemption_checks,
            "cannot run non-preempting artifact while execution deadline/interrupt is active"
        );
        // SAFETY: `self.const_gen` and `self.last_obj_epoch` point to live `Tier` state.
        unsafe {
            let cur_obj_epoch = JsObject::object_mutation_epoch();
            if cur_obj_epoch != *self.last_obj_epoch {
                let next_gen = (*self.const_gen).wrapping_add(1);
                *self.const_gen = if next_gen == 0 { 1 } else { next_gen };
                *self.last_obj_epoch = cur_obj_epoch;
            }
        }
        let mut activation_slot = ScopedActivation(MaybeUninit::<Activation>::uninit());
        let activation: &mut Activation = Activation::init_in_place(
            &mut activation_slot.0,
            &ActivationInit {
                objects: ptr::from_ref(objects),
                context: ptr::from_mut(ctx),
                tier,
                boundary: boundary.as_mut().map_or(ptr::null_mut(), ptr::from_mut),
                max_depth,
                tail_call_depth_limit,
                recursion_budget,
                remaining_stack,
                frame_stack_cost: entry_per_frame,
                tier_max_frame_stack: Rc::as_ptr(&self.max_frame_stack),
                has_dynamic_target: entry_has_dynamic,
                stack_floor,
                profile: self.profile,
                preemption_checks: self.artifact.preemption_checks,
                #[cfg(test)]
                collect: self.collect,
                const_gen: self.const_gen,
                const_watch: self.const_watch,
                fast_gc: boa_gc::jit::fast_gc_ptr(),
            },
        );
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
        if boa_gc::jit::has_active_borrows() {
            return None;
        }
        let jit_scope = boa_gc::jit::enter_borrow_scope();
        let returned_bits = with_roots(objects, || {
            (artifact.entry)(
                ptr::from_mut(activation),
                inputs.as_ptr(),
                inputs[0].bits,
                inputs[2].bits,
                inputs[3].bits,
                1,
            )
        });
        drop(jit_scope);
        let finish = |execution: Execution,
                      activation: &Activation,
                      deopted_input: Option<(Key, Vec<JsValue>)>| {
            // SAFETY: `last_obj_epoch` points to `Tier::last_obj_epoch`, which stays pinned
            // for the duration of this entry. Any object mutations performed inside the JIT
            // already updated `const_gen` directly when touching watched shapes/globals.
            unsafe { *self.last_obj_epoch = JsObject::object_mutation_epoch() };
            RunResult {
                execution,
                loop_entries: activation.loop_entries.get(),
                loop_iterations: activation.loop_iterations.get(),
                loop_exits: activation.loop_exits.get(),
                mutated_global: (activation.mutated_global_object != 0).then_some((
                    activation.mutated_global_object,
                    activation.mutated_global_index as u32,
                )),
                deopted_ic: (activation.deopted_ic_code != 0).then_some((
                    activation.deopted_ic_code,
                    activation.deopted_ic_pc as u32,
                    activation.deopted_ic_allow_retry,
                )),
                deopted_input,
                tail_call_bounced: activation.tail_call_bounced,
            }
        };
        let mut resumed_nested = false;
        if let Some(mut boundary) = boundary {
            if let Some(outcome) = boundary.outcome.take() {
                debug_assert!(
                    !PREPARED
                        || !matches!(outcome, Outcome::Exit)
                        || ctx.vm.frame().jit_entry_attempted(),
                    "prepared boundary resume must mark the entry frame attempted"
                );
                return Some(finish(Execution::Boundary(outcome), activation, None));
            }
            resumed_nested = boundary.resumed_nested;
            boundary.remove_frame(ctx);
        }
        if returned_bits != DEOPT_SENTINEL {
            // SAFETY: the VM inputs and activation roots are both still live.
            return Some(finish(
                Execution::Return(unsafe { Value::from_bits(returned_bits).clone_value() }),
                activation,
                None,
            ));
        }
        let frames = std::mem::take(&mut activation.exit_frames);
        let deopted_input = (activation.deopted_input_code != 0).then(|| {
            let deopt_key = Key {
                code: activation.deopted_input_code,
                realm: self.key.realm,
                arguments: activation.deopted_input_argc,
            };
            let vals = frames.first().map(|f| f.inputs.clone()).unwrap_or_default();
            (deopt_key, vals)
        });
        let construct_indices = std::mem::take(&mut activation.construct_exit_indices);
        let mut exit_environments = std::mem::take(&mut activation.exit_environments);
        let mut exit_iterators = std::mem::take(&mut activation.exit_iterators);
        activation.pending_exit_iterators.clear();
        with_roots(objects, || {
            if !PREPARED {
                ctx.vm.frame_mut().pc = continuation;
            }
            let total = frames.len();
            for (orig_idx, frame) in frames.into_iter().enumerate().rev() {
                let is_entry = orig_idx + 1 == total;
                let iterators = exit_iterators
                    .iter()
                    .position(|(idx, _)| *idx == orig_idx)
                    .map_or_else(Vec::new, |pos| exit_iterators.swap_remove(pos).1);
                if PREPARED && is_entry {
                    let current = ctx.vm.frame_mut();
                    current.mark_jit_entry_attempted();
                    // The fresh frame can resume through an existing baseline
                    // loop at its next backedge after the guard failure.
                    if current.code_block().this_mode != ThisMode::Lexical
                        && (current.code_block().strict() || frame.inputs[0].is_object())
                    {
                        current.mark_this_value_cached();
                    }
                    frame.restore_state(ctx, iterators);
                } else {
                    let environments = exit_environments
                        .iter()
                        .position(|(idx, _)| *idx == orig_idx)
                        .map(|pos| exit_environments.swap_remove(pos).1);
                    frame.restore_with_iterators(
                        ctx,
                        is_entry,
                        construct_indices.contains(&orig_idx),
                        environments,
                        iterators,
                    );
                }
            }
        });
        if activation.stack_overflow {
            return Some(finish(Execution::StackOverflow, activation, None));
        }
        if activation.preempted {
            return Some(finish(Execution::Preempted, activation, None));
        }
        if resumed_nested {
            return Some(finish(Execution::Boundary(Outcome::Exit), activation, None));
        }
        let call_exit = activation.call_exit.take();
        Some(finish(
            Execution::GuardExit(call_exit),
            activation,
            deopted_input,
        ))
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
    const MIN_CUMULATIVE_LOOP_CALL_ITERATIONS: u64 = 16;
    const MIN_WARM_LOOP_CALL_ITERATIONS: u64 = 4;
    let frame = ctx.vm.frame();
    let count = frame.loop_iteration_count;
    // A boxed continuation has not tried the specialized entry yet. Give
    // its guarded range operation priority over compiling a scalar loop.
    if frame.jit_osr_closed()
        && matches!(
            frame.code_block().jit_admission(ctx.active_jit_backend_id),
            crate::vm::JitAdmissionState::AllowedIndexedLoop
                | crate::vm::JitAdmissionState::ActiveIndexedScan
        )
    {
        return;
    }
    if count >= MIN_WARM_LOOP_CALL_ITERATIONS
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
            if tier.has_hot_loop(id) || tier.hot_loops.len() >= MAX_FUNCTIONS {
                return;
            }
            if count >= HOT_LOOP_ITERATIONS {
                tier.loop_heat.remove(&id);
                tier.warm_loop_heat.remove(&id);
                tier.hot_loops.insert(id);
                return;
            }
            if !has_ic {
                return;
            }
            if count >= MIN_CUMULATIVE_LOOP_CALL_ITERATIONS {
                if let Some((calls, total)) = tier.loop_heat.get_mut(&id) {
                    *calls = calls.saturating_add(1);
                    *total = total.saturating_add(count);
                    if (*calls >= 4 && *total >= CUMULATIVE_LOOP_ITERATIONS)
                        || (*calls >= 8 && *total >= WARM_LOOP_ITERATIONS)
                    {
                        tier.loop_heat.remove(&id);
                        tier.warm_loop_heat.remove(&id);
                        tier.hot_loops.insert(id);
                        return;
                    }
                } else if tier.loop_heat.len() < MAX_FUNCTIONS {
                    tier.loop_heat.insert(id, (1, count));
                }
            }
            if !tier.warm_loops.contains(&id) && tier.warm_loops.len() < MAX_FUNCTIONS {
                if let Some((calls, total)) = tier.warm_loop_heat.get_mut(&id) {
                    *calls = calls.saturating_add(1);
                    *total = total.saturating_add(count);
                    if *calls >= 16 && *total >= WARM_LOOP_ITERATIONS {
                        tier.warm_loop_heat.remove(&id);
                        tier.warm_loops.insert(id);
                    }
                } else if tier.warm_loop_heat.len() < MAX_FUNCTIONS {
                    tier.warm_loop_heat.insert(id, (1, count));
                }
            }
        });
    }
}

pub(in crate::jit) fn try_prepared_call(
    backend: &mut JitBackend,
    ctx: &mut Context,
) -> Option<u64> {
    if ctx.vm.frame().realm.addr() != ctx.active_jit_realm_addr
        || ctx.active_jit_backend_id != backend.id()
        || ctx.requires_exact_instruction_budget()
        || ctx.runtime_limits().loop_iteration_limit() != u64::MAX
        || boa_gc::jit::has_active_borrows()
    {
        return None;
    }
    let dispatch = backend.optimizing.as_mut()?.invoke_prepared(ctx)?;
    let outcome = match dispatch {
        Dispatch::Complete(outcome) => outcome,
        Dispatch::Materialize(entry) => {
            let run = backend.with_native_runtime(ctx, |ctx| {
                entry.run::<true, true>(ctx, entry.key.arguments, 0, ptr::null_mut())
            })?;
            if let Some(tier) = backend.optimizing.as_mut() {
                tier.stats.prepared_entries += 1;
                tier.record(&entry, &run, true);
            }
            run.execution.into_outcome()
        }
    };
    match outcome {
        Outcome::Return(value) => {
            ctx.vm.set_return_value(value);
            Some(ctx.jit_handle_return())
        }
        Outcome::Exit => {
            let pc = ctx.vm.frame().pc;
            if ctx.preemption_countdown <= 0
                && let Err(error) = ctx.check_jit_preemption()
            {
                Some(ctx.jit_handle_preemption(error, pc))
            } else {
                Some(u64::from(pc))
            }
        }
        Outcome::Preempted => {
            let pc = ctx.vm.frame().pc;
            match ctx.check_jit_preemption() {
                Ok(()) => Some(u64::from(pc)),
                Err(error) => Some(ctx.jit_handle_preemption(error, pc)),
            }
        }
        Outcome::StackOverflow => {
            let error =
                crate::JsNativeError::range().with_message("Maximum call stack size exceeded");
            Some(ctx.jit_handle_error(error.into()))
        }
        Outcome::Status(status) => Some(status),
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
    if is_uncompiled_lazy_function(&ctx.vm.frame().realm, callee) {
        *viable = true;
        return None;
    }
    if callee
        .as_object_borrowed()
        .is_some_and(|object| BuiltInFunctionObject::is_call(&object))
    {
        return try_function_prototype_call(ctx, argc, pc, next, viable);
    }
    if ctx.vm.frame().realm.addr() == ctx.active_jit_realm_addr {
        if let Some(kind) = graph::Intrinsic::of(callee, argc) {
            let same_realm = callee
                .as_object_borrowed()
                .and_then(|object| {
                    object
                        .downcast_ref::<NativeFunctionObject>()
                        .map(|native| native.realm.as_ref() == Some(&ctx.vm.frame().realm))
                })
                .unwrap_or(false);
            with_native_backend(ctx, |ctx, backend| {
                let Some(tier) = backend.optimizing.as_mut() else {
                    return;
                };
                let site = (ctx.vm.frame().code_block().debug_id, pc);
                if same_realm {
                    if tier.intrinsics.len() < MAX_SITES {
                        tier.intrinsics.entry(site).or_insert_with(|| {
                            (
                                ctx.vm.stack.calling_convention_get_function(argc).clone(),
                                kind,
                            )
                        });
                    }
                } else if tier.boundary_calls.len() < MAX_SITES {
                    tier.boundary_calls.insert(site);
                }
            });
        } else if callee.is_callable() {
            with_native_backend(ctx, |ctx, backend| {
                let Some(tier) = backend.optimizing.as_mut() else {
                    return;
                };
                let site = (ctx.vm.frame().code_block().debug_id, pc);
                if tier.boundary_calls.len() < MAX_SITES {
                    tier.boundary_calls.insert(site);
                }
            });
        }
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
        || boa_gc::jit::has_active_borrows()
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
        let at_native_depth_cap = backend.native_call_depth >= super::super::MAX_NATIVE_CALL_DEPTH;
        backend.optimizing.as_mut()?.entry_for_function_call(
            ctx,
            target_key,
            argc,
            pc,
            this_is_object,
            at_native_depth_cap,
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
    let eager_vm_frame = entry.artifact.eager_vm_frame();
    let run = if eager_vm_frame {
        if entry.can_prepare_materializing(ctx) {
            let callee_obj = ctx
                .vm
                .stack
                .calling_convention_get_function(call_argc)
                .as_object()
                .expect("ordinary callee");
            let this_obj = ctx
                .vm
                .stack
                .calling_convention_get_this(call_argc)
                .is_object();
            ctx.vm.frame_mut().pc = next;
            prepare_frame(ctx, &callee_obj, call_argc, this_obj, false);
            Some(
                entry
                    .run::<true, true>(ctx, call_argc, next, ptr::null_mut())
                    .unwrap_or(RunResult {
                        execution: Execution::GuardExit(None),
                        loop_entries: 0,
                        loop_iterations: 0,
                        loop_exits: 0,
                        mutated_global: None,
                        deopted_ic: None,
                        deopted_input: None,
                        tail_call_bounced: false,
                    }),
            )
        } else {
            None
        }
    } else if may_materialize {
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
            if eager_vm_frame {
                let popped = ctx.vm.pop_frame().expect("prepared optimizing frame");
                ctx.vm.stack.truncate_to_frame(&popped);
                ctx.vm.frame_mut().pc = next;
                ctx.vm.stack.push(value);
            } else {
                ctx.vm.frame_mut().pc = next;
                ctx.vm
                    .stack
                    .calling_convention_complete_fast_call(call_argc, value);
            }
            Some(u64::from(next))
        }
        Outcome::Exit => Some(resume_guard_exit(ctx, depth, code_id, pc, next)),
        Outcome::Preempted => match ctx.check_jit_preemption() {
            Ok(()) => Some(resume_guard_exit(ctx, depth, code_id, pc, next)),
            Err(error) => {
                let result = ctx.handle_error(error.into());
                Some(ctx.jit_call_result(depth, code_id, pc, next, result))
            }
        },
        Outcome::StackOverflow => {
            let error =
                crate::JsNativeError::range().with_message("Maximum call stack size exceeded");
            let result = ctx.handle_error(error.into());
            Some(ctx.jit_call_result(depth, code_id, pc, next, result))
        }
        Outcome::Status(status) => Some(status),
    }
}

#[inline]
fn resume_guard_exit(ctx: &mut Context, depth: usize, code_id: u64, pc: u32, next: u32) -> u64 {
    if ctx.vm.frames.len() > depth {
        ctx.jit_finish_call(depth, pc)
    } else {
        let result = ctx.run_interpreter_until_frame_depth(depth);
        ctx.jit_call_result(depth, code_id, pc, next, result)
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
        || boa_gc::jit::has_active_borrows()
    {
        return None;
    }
    let depth = ctx.vm.frames.len();
    let code_id = ctx.vm.frame().code_block().debug_id;
    let dispatch = with_native_backend(ctx, |ctx, backend| {
        let at_native_depth_cap = backend.native_call_depth >= super::super::MAX_NATIVE_CALL_DEPTH;
        backend
            .optimizing
            .as_mut()?
            .invoke(ctx, key, argc, pc, next, at_native_depth_cap, viable)
    })??;
    let mut prepared_frame = false;
    let outcome = match dispatch {
        Dispatch::Complete(outcome) => outcome,
        Dispatch::Materialize(entry) => {
            // The constructor or function-scoped callee runs with a live
            // context/frame, so the backend must be accessible while paused.
            let run = if entry.artifact.eager_vm_frame() {
                if !entry.can_prepare_materializing(ctx) {
                    return None;
                }
                let callee_obj = ctx
                    .vm
                    .stack
                    .calling_convention_get_function(argc)
                    .as_object()?;
                let this_obj = ctx.vm.stack.calling_convention_get_this(argc).is_object();
                ctx.vm.frame_mut().pc = next;
                prepare_frame(ctx, &callee_obj, argc, this_obj, false);
                prepared_frame = true;
                entry
                    .run::<true, true>(ctx, argc, next, ptr::null_mut())
                    .unwrap_or(RunResult {
                        execution: Execution::GuardExit(None),
                        loop_entries: 0,
                        loop_iterations: 0,
                        loop_exits: 0,
                        mutated_global: None,
                        deopted_ic: None,
                        deopted_input: None,
                        tail_call_bounced: false,
                    })
            } else {
                entry.run::<true, false>(ctx, argc, next, ptr::null_mut())?
            };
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
            if prepared_frame {
                let popped = ctx.vm.pop_frame().expect("prepared optimizing frame");
                ctx.vm.stack.truncate_to_frame(&popped);
                ctx.vm.frame_mut().pc = next;
                ctx.vm.stack.push(value);
            } else {
                ctx.vm.frame_mut().pc = next;
                ctx.vm
                    .stack
                    .calling_convention_complete_fast_call(argc, value);
            }
            Some(u64::from(next))
        }
        Outcome::Exit => Some(resume_guard_exit(ctx, depth, code_id, pc, next)),
        Outcome::Preempted => match ctx.check_jit_preemption() {
            Ok(()) => Some(resume_guard_exit(ctx, depth, code_id, pc, next)),
            Err(error) => {
                let result = ctx.handle_error(error.into());
                Some(ctx.jit_call_result(depth, code_id, pc, next, result))
            }
        },
        Outcome::StackOverflow => {
            let error =
                crate::JsNativeError::range().with_message("Maximum call stack size exceeded");
            let result = ctx.handle_error(error.into());
            Some(ctx.jit_call_result(depth, code_id, pc, next, result))
        }
        Outcome::Status(status) => Some(status),
    }
}

fn is_uncompiled_lazy_function(realm: &Realm, value: &JsValue) -> bool {
    let Some(object) = value.as_object_borrowed() else {
        return false;
    };
    if !OrdinaryFunction::is_function_object(&object) {
        return false;
    }
    object
        .downcast_ref::<OrdinaryFunction>()
        .is_some_and(|ordinary| {
            *ordinary.realm() == *realm && ordinary.compiled_codeblock().is_none()
        })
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
        } else if !is_uncompiled_lazy_function(&frame.realm, callee_val)
            && tier.boundary_calls.len() < MAX_SITES
        {
            tier.boundary_calls.insert(site);
        }
    });
}
