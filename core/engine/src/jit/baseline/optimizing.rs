//! Whole-function entry and interpreter reconstruction for the optimizing tier.

use std::{
    cell::{Cell, UnsafeCell},
    collections::hash_map::Entry as HashEntry,
    mem::{ManuallyDrop, MaybeUninit},
    ptr,
};

use crate::jit::memory::JitModule;
use arrayvec::ArrayVec;
use boa_ast::scope::BindingLocatorScope;
use boa_gc::{Finalize, Gc, Trace, Tracer, with_roots};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    Context, JsObject, JsString, JsValue,
    builtins::function::{OrdinaryFunction, prepare_function_call},
    environments::{DeclarativeEnvironment, Environment, EnvironmentStack},
    jit::{JitBackend, OptimizingStats, compile_clock::CompileClock, with_native_backend},
    native_function::NativeFunctionObject,
    object::internal_methods::InternalMethodCallContext,
    realm::Realm,
    vm::{
        ActiveRunnable, CodeBlock, NativeNamedSlot,
        opcode::{IndexOperand, OPCODE_HANDLERS, Opcode},
    },
};

mod graph;
pub(super) mod loops;

const MAX_ARGUMENTS: usize = 8;
const MAX_FRAMES: usize = 8;
const MAX_ROOTS: usize = 256;
const MAX_FUNCTIONS: usize = 96;
const MAX_SITES: usize = 256;
const MAX_WORK: usize = 100_000;
const HOT_LOOP_ITERATIONS: u64 = 4_096;
const MAX_DEPENDENCY_DEPTH: usize = 3;
const MAX_VERSIONS: u8 = 2;
/// Project this much IR work per completed entry when considering a retry.
const RETRY_IR_PER_COMPLETED_ENTRY: u64 = 16;
const MAX_CODE_BYTES: usize = 1024 * 1024;
const EXIT_RESERVE: usize = 64 * 1024;
const _: () = assert!(MAX_ROOTS > MAX_ARGUMENTS);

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

/// The native activation holds owned references and borrowed GC objects.
/// Both backing arrays stay at fixed addresses throughout the call chain.
struct Activation {
    roots: RootSlots,
    objects: ObjectRoots,
    exit_frames: ArrayVec<Snapshot, MAX_FRAMES>,
    call_exit: Option<CallExit>,
    context: *mut Context,
    boundary: *mut Boundary,
    max_depth: usize,
    stack_floor: usize,
    profile: *const Profile,
    preempted: bool,
    #[cfg(test)]
    collect: bool,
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
    live_registers: u32,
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

extern "C" fn release_owned_roots(activation: *mut Activation, base: usize) {
    // SAFETY: the loop latch proved that no live owner refers to the suffix.
    // The prefix contains inputs and values owned by suspended callers.
    let roots = unsafe { &(*activation).roots };
    let previous = roots.len.replace(base);
    for slot in &roots.slots[base..previous] {
        unsafe { (*slot.get()).assume_init_drop() };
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
    function: u64,
    arguments: usize,
}

#[derive(Trace, Finalize)]
struct Function {
    #[unsafe_ignore_trace]
    key: Key,
    object: JsValue,
    code: Gc<CodeBlock>,
    realm: Realm,
    binding_environment: Option<Gc<DeclarativeEnvironment>>,
    /// The environments the closure captured. A binding that lives in one of
    /// them has the same address in every call of the closure.
    environments: EnvironmentStack,
    runnable: Option<ActiveRunnable>,
    #[unsafe_ignore_trace]
    plan: graph::Plan,
    /// The string constants that the plan loads. Optimized code names them
    /// as owners, so their addresses stay fixed.
    literals: FxHashMap<usize, Box<JsValue>>,
}

impl Function {
    fn new(key: Key, value: &JsValue) -> Option<Self> {
        let object = value.as_object_borrowed()?;
        let ordinary = object.downcast_ref::<OrdinaryFunction>()?;
        let code = ordinary.compiled_codeblock()?;
        let plan = graph::Plan::new(code)?;
        let binding_environment = ordinary
            .environments
            .current_declarative_ref(ordinary.realm().environment())
            .filter(|environment| !environment.with())
            .cloned();
        let literals = plan
            .literal_indices()
            .map(|index| {
                (
                    index,
                    Box::new(code.literal(IndexOperand::new(index as u32))),
                )
            })
            .collect();
        Some(Self {
            key,
            object: value.clone(),
            code: ordinary.code.clone(),
            plan,
            literals,
            realm: ordinary.realm().clone(),
            binding_environment,
            environments: ordinary.environments.clone(),
            runnable: ordinary.script_or_module.clone(),
        })
    }

    fn code(&self) -> &CodeBlock {
        self.code
            .compiled_if_ready()
            .expect("published function bytecode")
    }

    fn global_slot(&self, cache: usize) -> Option<GlobalSlot> {
        let environment = self.binding_environment.as_ref()?;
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
        object.properties().storage.get(slot.index as usize)?;
        Some(GlobalSlot {
            object: (object_bits & JsValue::JIT_POINTER_MASK) as usize,
            field: NativeNamedSlot::new(object.shape(), slot.index),
            poisoned: environment.jit_poison_flag(),
        })
    }

    /// The address of a captured binding that is initialized now.
    ///
    /// The binding lives in an environment that the closure captured, which
    /// is not always the closure's innermost one. The address stays valid
    /// until an `eval` resizes the bindings of a function environment. That
    /// `eval` poisons the environment first, so generated code checks the flag
    /// of the environment that owns the binding. The flag of the closure's
    /// innermost environment decides whether the compiler's choice of
    /// binding still holds, and generated code checks it too. The closure
    /// keeps all of the environments alive.
    fn captured_address(&self, binding: usize) -> Option<CapturedAddress> {
        let locator = &self.code().bindings[binding];
        let BindingLocatorScope::Stack(index) = locator.scope() else {
            return None;
        };
        let Some(Environment::Declarative(environment)) = self.environments.get(index as usize)
        else {
            return None;
        };
        let owner_poisoned = if environment.is_function() {
            if environment.poisoned() {
                return None;
            }
            Some(environment.jit_poison_flag() as usize)
        } else {
            // The bindings of any other environment have a fixed size.
            None
        };
        Some(CapturedAddress {
            slot: environment.jit_slot(locator.binding_index())? as usize,
            owner_poisoned,
        })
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
}

/// A binding of a captured environment, see [`Function::captured_address`].
struct CapturedAddress {
    slot: usize,
    /// The poison flag of the environment that owns the binding, when it can
    /// resize its bindings.
    owner_poisoned: Option<usize>,
}

struct GlobalSlot {
    object: usize,
    field: NativeNamedSlot,
    poisoned: *const bool,
}

#[derive(Trace, Finalize)]
struct Artifact {
    #[unsafe_ignore_trace]
    entry: Entry,
    depth: usize,
    stack: usize,
    materializes: bool,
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
    fn refresh_call_targets(&self) {
        self.retry.set(true);
        self.enabled.set(0);
    }
}

struct CallExit {
    caller: Key,
    code: u64,
    pc: u32,
    callee: JsValue,
    arguments: usize,
}

struct Snapshot {
    function: JsValue,
    inputs: Vec<JsValue>,
    registers: Vec<JsValue>,
    operands: Vec<JsValue>,
    accumulator: JsValue,
    loop_iterations: u64,
    pc: u32,
}

struct CallRecord {
    function: JsValue,
    inputs: ArrayVec<JsValue, { MAX_ARGUMENTS + 1 }>,
}

impl CallRecord {
    fn push(self, ctx: &mut Context) {
        let mut inputs = self.inputs.into_iter();
        ctx.vm.stack.push(inputs.next().expect("receiver"));
        ctx.vm.stack.push(self.function);
        for value in inputs {
            ctx.vm.stack.push(value);
        }
    }
}

extern "C" fn capture_exit_frame(activation: *mut Activation, frame: *const SavedFrame) {
    // SAFETY: the frame still has its native inputs and spill slots. Capture
    // owning copies before returning to the next enclosing machine caller.
    let activation = unsafe { &mut *activation };
    let frame = unsafe { &*frame };
    let snapshot = unsafe { Snapshot::capture(frame) };
    if !activation.preempted && activation.exit_frames.is_empty() {
        let function = unsafe { &*frame.function };
        if let Some(arguments) = function.plan.call_argument_count(snapshot.pc) {
            let callee = &snapshot.operands[snapshot.operands.len() - arguments - 1];
            if callee.is_object() {
                activation.call_exit = Some(CallExit {
                    caller: function.key,
                    code: function.code().debug_id,
                    pc: snapshot.pc,
                    callee: callee.clone(),
                    arguments,
                });
            }
        }
    }
    activation.exit_frames.push(snapshot);
}

impl Snapshot {
    unsafe fn capture(frame: &SavedFrame) -> Self {
        // SAFETY: the emitter initialized these spill ranges and all raw
        // owners refer to slots in the still-live activation.
        unsafe {
            let function = &*frame.function;
            let inputs = std::slice::from_raw_parts(frame.inputs, function.key.arguments + 1);
            let registers = function.code().register_count as usize;
            let end = registers + frame.operands;
            let operands =
                std::slice::from_raw_parts(frame.state.add(registers).cast(), frame.operands);
            let owned = |values: &[Value]| values.iter().map(|value| value.clone_value()).collect();
            Self {
                function: function.object.clone(),
                inputs: owned(inputs),
                registers: (0..registers).map(|index| frame.register(index)).collect(),
                operands: owned(operands),
                accumulator: (*frame.state.add(end)).assume_init().clone_value(),
                loop_iterations: if function.plan.has_loop_count {
                    frame.loop_iterations.assume_init()
                } else {
                    0
                },
                pc: frame.pc as u32,
            }
        }
    }

    fn restore(mut self, ctx: &mut Context, entry: bool) {
        let argument_count = self.inputs.len() - 1;
        let object = self.function.as_object().expect("ordinary callee");
        let object_this = self.inputs[0].is_object();
        if !entry {
            let mut inputs = std::mem::take(&mut self.inputs).into_iter();
            ctx.vm.stack.push(inputs.next().expect("receiver"));
            ctx.vm.stack.push(std::mem::take(&mut self.function));
            for input in inputs {
                ctx.vm.stack.push(input);
            }
        }
        prepare_frame(ctx, &object, argument_count, object_this);
        self.restore_state(ctx);
    }

    fn restore_state(self, ctx: &mut Context) {
        ctx.vm.frame_mut().pc = self.pc;
        ctx.vm.frame_mut().loop_iteration_count = self.loop_iterations;
        for (index, value) in self.registers.into_iter().enumerate() {
            ctx.vm.set_register(index, value);
        }
        for value in self.operands {
            ctx.vm.stack.push(value);
        }
        ctx.vm.set_return_value(self.accumulator);
    }
}

fn prepare_frame(ctx: &mut Context, object: &JsObject, argc: usize, object_this: bool) {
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
    if normalized {
        frame.mark_this_value_cached();
    }
}

impl SavedFrame {
    unsafe fn register(&self, index: usize) -> JsValue {
        if self.live_registers & (1 << index) == 0 {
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
            let inputs = std::slice::from_raw_parts(self.inputs, argc + 1);
            let record = CallRecord {
                function: function.object.clone(),
                inputs: inputs.iter().map(|input| input.clone_value()).collect(),
            };
            let object = function.object.as_object().expect("ordinary callee");
            prepare_frame(ctx, &object, argc, record.inputs[0].is_object());
            self.install_operands(ctx);
            record
        }
    }

    unsafe fn install_operands(&self, ctx: &mut Context) {
        // SAFETY: the frame is installed and the emitter initialized the
        // operand and accumulator slots. A call cannot observe caller locals.
        unsafe {
            let function = &*self.function;
            let frame = ctx.vm.frame_mut();
            frame.pc = self.pc as u32;
            if function.plan.has_loop_count {
                frame.loop_iteration_count = self.loop_iterations.assume_init();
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
    caller: Option<BoundaryCaller>,
}

struct BoundaryCaller {
    record: CallRecord,
    pc: u32,
    result: JsValue,
}

#[derive(Clone, Copy)]
#[repr(u8)]
enum BoundaryStatus {
    Miss,
    Returned,
    Unwound,
    Resume,
}

impl Boundary {
    fn remove_frame(&mut self, ctx: &mut Context) {
        if let Some(caller) = self.caller.take() {
            let frame = ctx.vm.pop_frame().expect("materialized caller");
            ctx.vm.stack.truncate_to_frame(&frame);
            caller.record.push(ctx);
            ctx.vm.frame_mut().pc = caller.pc;
            ctx.vm.set_return_value(caller.result);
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
    // generated frame returns. The activation is exclusively borrowed here.
    let activation = unsafe { &mut *activation };
    if activation.roots.len.get() == MAX_ROOTS
        || (CONSTRUCT
            && !unsafe { callee.as_ref() }
                .and_then(JsValue::as_object_borrowed)
                .is_some_and(|object| object.is_constructor() && object.is::<OrdinaryFunction>()))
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
        if boundary.caller.is_some() {
            unsafe { frame.install_operands(ctx) };
        } else {
            let pc = ctx.vm.frame().pc;
            let result = ctx.vm.take_return_value();
            ctx.vm.frame_mut().pc = boundary.continuation;
            let record = unsafe { frame.install_boundary(ctx) };
            boundary.caller = Some(BoundaryCaller { record, pc, result });
        }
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
        if boundary.retain_frame {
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
            let count = if CONSTRUCT {
                &profile.constructor_calls
            } else {
                &profile.materialized_calls
            };
            count.set(count.get() + 1);
        }
        BoundaryStatus::Returned
    })
}

extern "C" fn restore_boundary_registers(activation: *mut Activation, frame: *const SavedFrame) {
    // SAFETY: the Resume status leaves the frame at the continuation of
    // the committed call. The emitted snapshot supplies its live registers.
    unsafe {
        let boundary = (*activation)
            .boundary
            .as_ref()
            .expect("materialized caller");
        let ctx = &mut *boundary.context;
        let frame = &*frame;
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
    calls: u32,
    next_compile: u32,
    versions: u8,
    dependency_refresh: bool,
    loop_refresh: bool,
    loop_attempted: bool,
    artifact: Option<Gc<Artifact>>,
}

impl Candidate {
    fn version_limit(&self) -> u8 {
        MAX_VERSIONS + u8::from(self.dependency_refresh)
    }
}

enum Feedback {
    Targets(ArrayVec<Key, 4>),
    Full,
}

pub(in crate::jit) struct Tier {
    module: ManuallyDrop<JitModule>,
    functions: FxHashMap<Key, Option<Candidate>>,
    sites: FxHashMap<(u64, u32), Feedback>,
    /// The built-in function that a call site called when its optimized
    /// version left. The next version replaces the call.
    intrinsics: FxHashMap<(u64, u32), (JsValue, graph::Intrinsic)>,
    hot_loops: FxHashSet<u64>,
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
// `intrinsics`, `type_names`). All other fields hold either raw numeric
// keys/metadata, Cranelift code memory, or non-GC profile/loop data.
unsafe impl Trace for Tier {
    boa_gc::custom_trace!(this, mark, {
        for candidate in this.functions.values() {
            mark(candidate);
        }
        for (callee, _) in this.intrinsics.values() {
            mark(callee);
        }
        for value in &*this.type_names {
            mark(value);
        }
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
            intrinsics: FxHashMap::default(),
            hot_loops: FxHashSet::default(),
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

    fn remember_function<'a>(
        functions: &'a mut FxHashMap<Key, Option<Candidate>>,
        stats: &mut OptimizingStats,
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
        let candidate = Function::new(key, value).map(|function| Candidate {
            function: Gc::new(function),
            calls: 0,
            next_compile: threshold,
            versions: 0,
            dependency_refresh: false,
            loop_refresh: false,
            loop_attempted: false,
            artifact: None,
        });
        Self::record_compile_time(stats, clock);
        stats.inspected += 1;
        if let Some(candidate) = &candidate {
            stats.eligible += 1;
            stats.small += u64::from(candidate.function.plan.inlineable());
        }
        entry.insert(candidate).as_mut()
    }

    fn observe_exit(&mut self, exit: &CallExit, entry: Key, artifact: &Artifact, from_loop: bool) {
        let Some(caller_realm) = self
            .functions
            .get(&exit.caller)
            .and_then(Option::as_ref)
            .map(|caller| caller.function.realm.clone())
        else {
            return;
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
                return;
            }
            let site = (exit.code, exit.pc);
            if self.intrinsics.len() < MAX_SITES && !self.intrinsics.contains_key(&site) {
                self.intrinsics.insert(site, (exit.callee.clone(), kind));
                // The caller and the entry both embedded the exit.
                if let Some(Some(caller)) = self.functions.get(&exit.caller)
                    && let Some(previous) = &caller.artifact
                {
                    previous.refresh_call_targets();
                }
                artifact.refresh_call_targets();
            }
            return;
        }
        let key = Key {
            function: exit.callee.jit_bits(),
            arguments: exit.arguments,
        };
        if Self::remember_function(
            &mut self.functions,
            &mut self.stats,
            self.threshold,
            &caller_realm,
            key,
            &exit.callee,
        )
        .is_none()
            || !Self::observe(&mut self.sites, exit.code, exit.pc, key)
        {
            return;
        }
        let Some(Some(target)) = self.functions.get(&key) else {
            return;
        };
        let Some(Some(caller)) = self.functions.get(&exit.caller) else {
            return;
        };
        let Some(Some(owner)) = self.functions.get(&entry) else {
            return;
        };
        let direct = caller
            .artifact
            .as_ref()
            .is_some_and(|callee| artifact.dependencies.calls_directly(callee));
        let limit = |candidate: &Candidate| {
            if direct {
                MAX_VERSIONS + 1
            } else {
                candidate.version_limit()
            }
        };
        if caller.versions >= limit(caller) + u8::from(from_loop)
            || owner.versions >= limit(owner) + u8::from(from_loop)
            || !target
                .function
                .same_origin(&caller.function.realm, caller.function.runnable.as_ref())
        {
            return;
        }
        // Let a new ordinary target improve the next version. Both the
        // immediate caller and the entry may have embedded the old choice.
        if let Some(previous) = &caller.artifact {
            previous.refresh_call_targets();
        }
        artifact.refresh_call_targets();
        if from_loop && let Some(Some(owner)) = self.functions.get_mut(&entry) {
            owner.loop_refresh = true;
        }
        if direct {
            // A separately compiled callee can discover a call after its
            // caller has already refreshed. Rebuild both sides of that edge.
            for key in [exit.caller, entry] {
                if let Some(Some(candidate)) = self.functions.get_mut(&key) {
                    candidate.dependency_refresh = true;
                }
            }
        }
    }

    fn entry(
        &mut self,
        ctx: &Context,
        argc: usize,
        pc: u32,
        viable: &mut bool,
    ) -> Option<(Key, Gc<Artifact>)> {
        let value = ctx.vm.stack.calling_convention_get_function(argc);
        let key = Key {
            function: value.jit_bits(),
            arguments: argc,
        };
        let caller = ctx.vm.frame();
        let candidate = Self::remember_function(
            &mut self.functions,
            &mut self.stats,
            self.threshold,
            &caller.realm,
            key,
            value,
        )?;
        if !candidate
            .function
            .same_origin(&caller.realm, caller.active_runnable.as_ref())
        {
            return None;
        }
        Self::observe(&mut self.sites, caller.code_block().debug_id, pc, key);
        if candidate.function.plan.has_loop_count
            && !candidate.function.plan.materializes
            && self.hot_loops.contains(&candidate.function.code().debug_id)
        {
            let artifact = self.loop_artifact(key)?;
            *viable = true;
            return Some((key, artifact));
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
        let artifact = self.compile(&function, false)?;
        Some((key, artifact))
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
        let plan = graph::select(self, function)?;
        let serial = self.serial;
        self.serial += 1;
        let artifact = graph::compile(
            self,
            function,
            &plan,
            serial,
            from_loop && ancestors.is_empty(),
        )?;
        let candidate = self.functions.get_mut(&key)?.as_mut()?;
        candidate.versions += 1;
        candidate.artifact = Some(Gc::clone(&artifact));
        self.stats.compiled += 1;
        Some(artifact)
    }

    fn invoke(
        &mut self,
        ctx: &mut Context,
        argc: usize,
        pc: u32,
        continuation: u32,
        viable: &mut bool,
    ) -> Option<Dispatch> {
        let (key, artifact) = self.entry(ctx, argc, pc, viable)?;
        let entry = PreparedEntry {
            key,
            artifact,
            profile: self.profile.as_deref().map_or(ptr::null(), ptr::from_ref),
            #[cfg(test)]
            collect: self.collect,
        };
        if entry.artifact.materializes {
            return Some(Dispatch::Materialize(entry));
        }
        let execution = entry.run::<false, false>(ctx, argc, continuation)?;
        self.record(&entry, &execution, entry.artifact.reclaims_roots);
        Some(Dispatch::Complete(execution.into_outcome()))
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
            artifact.enabled.set(0);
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
        let key = Key {
            function: value.jit_bits(),
            arguments: argc,
        };
        let candidate = Self::remember_function(
            &mut self.functions,
            &mut self.stats,
            self.threshold,
            &frame.realm,
            key,
            value,
        )?;
        if !candidate.function.plan.has_loop_count
            || candidate.function.plan.materializes
            || !candidate
                .function
                .same_origin(&frame.realm, frame.active_runnable.as_ref())
        {
            return None;
        }
        let artifact = self.loop_artifact(key)?;
        let entry = PreparedEntry {
            key,
            artifact,
            profile: self.profile.as_deref().map_or(ptr::null(), ptr::from_ref),
            #[cfg(test)]
            collect: self.collect,
        };
        let execution = entry.run::<false, true>(ctx, argc, 0)?;
        self.stats.prepared_entries += 1;
        self.record(&entry, &execution, true);
        Some(execution)
    }

    fn record(&mut self, entry: &PreparedEntry, execution: &Execution, from_loop: bool) {
        self.stats.entries += 1;
        if matches!(execution, Execution::Preempted) {
            return;
        }
        let artifact = &entry.artifact;
        let samples = artifact.samples.get().saturating_add(1);
        artifact.samples.set(samples);
        let Execution::GuardExit(call_exit) = execution else {
            artifact.misses.set(0);
            return;
        };
        if let Some(call) = call_exit {
            self.observe_exit(call, entry.key, artifact, from_loop);
        }
        self.stats.exits += 1;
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
            artifact.enabled.set(0);
        }
    }
}

impl PreparedEntry {
    fn run<const MATERIALIZES: bool, const PREPARED: bool>(
        &self,
        ctx: &mut Context,
        argc: usize,
        continuation: u32,
    ) -> Option<Execution> {
        let artifact = &self.artifact;
        debug_assert_eq!(MATERIALIZES, artifact.materializes);
        let limits = ctx.runtime_limits();
        let caller_depth = ctx.vm.frames.len() - 1 - usize::from(PREPARED);
        let depth = caller_depth.saturating_add(
            ctx.vm
                .host_call_depth
                .saturating_mul(limits.host_frame_cost()),
        );
        let max_depth = limits.recursion_limit().saturating_sub(depth);
        if artifact.depth > max_depth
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
            caller: None,
        });
        let mut activation = Activation {
            context: ptr::from_mut(ctx),
            roots: RootSlots::new(),
            objects: ObjectRoots::new(),
            exit_frames: ArrayVec::new(),
            call_exit: None,
            preempted: false,
            boundary: boundary.as_mut().map_or(ptr::null_mut(), ptr::from_mut),
            max_depth,
            stack_floor,
            profile: self.profile,
            #[cfg(test)]
            collect: self.collect,
        };
        let stack = &ctx.vm.stack;
        let mut inputs = [Value::undefined(); MAX_ARGUMENTS + 1];
        let mut borrowed =
            [const { MaybeUninit::<ManuallyDrop<JsValue>>::uninit() }; MAX_ARGUMENTS + 1];
        for (index, (input, slot)) in inputs
            .iter_mut()
            .zip(&mut borrowed)
            .take(argc + 1)
            .enumerate()
        {
            let value = if PREPARED {
                let frame = ctx.vm.frame();
                if index == 0 {
                    stack.frame_this(frame)
                } else {
                    stack.get_argument(frame, index - 1)?
                }
            } else if index == 0 {
                stack.calling_convention_get_this(argc)
            } else {
                stack.calling_convention_get_argument(argc, index - 1)?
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
            inputs[1].bits,
            inputs[2].bits,
            &raw mut result,
            1,
        );
        if let Some(mut boundary) = boundary {
            if let Some(outcome) = boundary.outcome.take() {
                return Some(Execution::Boundary(outcome));
            }
            boundary.remove_frame(ctx);
        }
        if completed != 0 {
            // SAFETY: the VM inputs and activation roots are both still live.
            return Some(Execution::Return(unsafe { result.clone_value() }));
        }
        let frames = std::mem::take(&mut activation.exit_frames);
        with_roots(&activation.objects, || {
            if !PREPARED {
                ctx.vm.frame_mut().pc = continuation;
            }
            for (index, frame) in frames.into_iter().rev().enumerate() {
                if PREPARED && index == 0 {
                    let current = ctx.vm.frame_mut();
                    current.mark_jit_entry_attempted();
                    // The fresh frame can resume through an existing baseline
                    // loop at its next backedge after the guard failure.
                    if current.code_block().strict() || frame.inputs[0].is_object() {
                        current.mark_this_value_cached();
                    }
                    frame.restore_state(ctx);
                } else {
                    frame.restore(ctx, index == 0);
                }
            }
        });
        if activation.preempted {
            Some(Execution::Preempted)
        } else {
            Some(Execution::GuardExit(activation.call_exit))
        }
    }
}

#[cfg(all(test, not(feature = "trace")))]
mod tests;

impl Value {
    fn undefined() -> Self {
        Self::borrowed(&JsValue::undefined())
    }
}

pub(in crate::jit) fn note_optimized_loop_heat(ctx: &mut Context) {
    let frame = ctx.vm.frame();
    if frame.realm.addr() == ctx.active_jit_realm_addr
        && frame.loop_iteration_count >= HOT_LOOP_ITERATIONS
        && !frame.construct()
        && frame.code_block().is_ordinary()
    {
        let id = frame.code_block().debug_id;
        with_native_backend(ctx, |_, backend| {
            if let Some(tier) = &mut backend.optimizing
                && tier.hot_loops.len() < MAX_FUNCTIONS
            {
                tier.hot_loops.insert(id);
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
    if argc > MAX_ARGUMENTS
        || !ctx
            .vm
            .stack
            .calling_convention_get_function(argc)
            .as_object_borrowed()
            .is_some_and(|object| object.is::<OrdinaryFunction>())
    {
        return None;
    }
    try_ordinary_call(ctx, argc, pc, next, viable)
}

fn try_ordinary_call(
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
    let depth = ctx.vm.frames.len();
    let code_id = ctx.vm.frame().code_block().debug_id;
    let dispatch = with_native_backend(ctx, |ctx, backend| {
        backend
            .optimizing
            .as_mut()?
            .invoke(ctx, argc, pc, next, viable)
    })??;
    let outcome = match dispatch {
        Dispatch::Complete(outcome) => outcome,
        Dispatch::Materialize(entry) => {
            // The constructor runs through the live baseline scheduler, so
            // the backend must be accessible while generated code is paused.
            let execution = entry.run::<true, false>(ctx, argc, next)?;
            with_native_backend(ctx, |_, backend| {
                if let Some(tier) = &mut backend.optimizing {
                    tier.record(&entry, &execution, false);
                }
            });
            execution.into_outcome()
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
