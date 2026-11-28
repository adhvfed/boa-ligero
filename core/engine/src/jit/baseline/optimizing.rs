//! Whole-function entry and interpreter reconstruction for the optimizing tier.

use std::{
    cell::{Cell, UnsafeCell},
    mem::{ManuallyDrop, MaybeUninit},
    ptr,
    rc::Rc,
};

use arrayvec::ArrayVec;
use boa_gc::{Finalize, Gc, Trace, Tracer, with_roots};
use cranelift_jit::JITModule;
use rustc_hash::FxHashMap;

use crate::{
    Context, JsValue,
    builtins::function::{OrdinaryFunction, prepare_function_call},
    environments::DeclarativeEnvironment,
    jit::{JitBackend, OptimizingStats, with_native_backend},
    native_function::NativeFunctionObject,
    object::internal_methods::InternalMethodCallContext,
    realm::Realm,
    vm::{ActiveRunnable, CodeBlock, NativeNamedSlot},
};

mod graph;

const MAX_ARGUMENTS: usize = 8;
const MAX_FRAMES: usize = 8;
const MAX_ROOTS: usize = 256;
const MAX_FUNCTIONS: usize = 96;
const MAX_SITES: usize = 256;
const MAX_WORK: usize = 100_000;
const MAX_DEPENDENCY_DEPTH: usize = 3;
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
    max_depth: usize,
    stack_floor: usize,
    profile: *const Profile,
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
    state: *const Value,
    operands: usize,
    loop_iterations: MaybeUninit<u64>,
}

struct RootSlots {
    slots: [UnsafeCell<MaybeUninit<JsValue>>; MAX_ROOTS],
    len: Cell<usize>,
}

impl RootSlots {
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
        // SAFETY: this index is uninitialized. Published slots are immutable
        // until all generated code has returned.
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

extern "C" fn clone_root(activation: *mut Activation, value: *const JsValue) -> *const JsValue {
    // SAFETY: the load's address is valid until the next heap operation. The
    // activation owns its storage for the entire generated call chain.
    unsafe { (&*activation).roots.push((&*value).clone()) }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    function: u64,
    arguments: usize,
}

struct Function {
    key: Key,
    object: JsValue,
    code: Gc<CodeBlock>,
    realm: Realm,
    binding_environment: Option<Gc<DeclarativeEnvironment>>,
    runnable: Option<ActiveRunnable>,
    plan: graph::Plan,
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
        Some(Self {
            key,
            object: value.clone(),
            code: ordinary.code.clone(),
            plan,
            realm: ordinary.realm().clone(),
            binding_environment,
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

struct GlobalSlot {
    object: usize,
    field: NativeNamedSlot,
    poisoned: *const bool,
}

struct Artifact {
    entry: Entry,
    depth: usize,
    stack: usize,
    enabled: Cell<u8>,
    misses: Cell<u8>,
    samples: Cell<u64>,
    sampled_exits: Cell<u64>,
    _dependencies: graph::Dependencies,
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

extern "C" fn capture_exit_frame(activation: *mut Activation, frame: *const SavedFrame) {
    // SAFETY: the frame still has its native inputs and spill slots. Capture
    // owning copies before returning to the next enclosing machine caller.
    let activation = unsafe { &mut *activation };
    let frame = unsafe { &*frame };
    let snapshot = unsafe { Snapshot::capture(frame) };
    if activation.exit_frames.is_empty() {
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
            let state = std::slice::from_raw_parts(frame.state, end + 1);
            let owned = |values: &[Value]| values.iter().map(|value| value.clone_value()).collect();
            Self {
                function: function.object.clone(),
                inputs: owned(inputs),
                registers: owned(&state[..registers]),
                operands: owned(&state[registers..end]),
                accumulator: state[end].clone_value(),
                loop_iterations: if function.plan.has_loop_count {
                    frame.loop_iterations.assume_init()
                } else {
                    0
                },
                pc: frame.pc as u32,
            }
        }
    }

    fn restore(self, ctx: &mut Context, entry: bool) {
        let argument_count = self.inputs.len() - 1;
        let object = self.function.as_object().expect("ordinary callee");
        let ordinary = object
            .downcast_ref::<OrdinaryFunction>()
            .expect("ordinary callee");
        let normalized = ordinary.codeblock().strict() || self.inputs[0].is_object();
        if !entry {
            let mut inputs = self.inputs.into_iter();
            ctx.vm.stack.push(inputs.next().expect("receiver"));
            ctx.vm.stack.push(self.function.clone());
            for argument in inputs {
                ctx.vm.stack.push(argument);
            }
        }
        prepare_function_call(
            &object,
            ordinary,
            argument_count,
            &mut InternalMethodCallContext::new(ctx),
        )
        .expect("optimized entry reserved the complete interpreter frame chain");
        let frame = ctx.vm.frame_mut();
        frame.pc = self.pc;
        frame.loop_iteration_count = self.loop_iterations;
        frame.mark_jit_entry_attempted();
        frame.mark_jit_osr_closed();
        if normalized {
            frame.mark_this_value_cached();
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

enum Outcome {
    Return(JsValue),
    Exit,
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
    shape_dispatches: Cell<u64>,
    global_loads: Cell<u64>,
    own_writes: Cell<u64>,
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

struct Candidate {
    function: Rc<Function>,
    calls: u32,
    next_compile: u32,
    versions: u8,
    artifact: Option<Rc<Artifact>>,
}

enum Feedback {
    Targets(ArrayVec<Key, 4>),
    Full,
}

pub(in crate::jit) struct Tier {
    module: ManuallyDrop<JITModule>,
    functions: FxHashMap<Key, Option<Candidate>>,
    sites: FxHashMap<(u64, u32), Feedback>,
    work: usize,
    code_bytes: usize,
    serial: usize,
    threshold: u32,
    profile: Option<Box<Profile>>,
    stats: OptimizingStats,
    #[cfg(test)]
    collect: bool,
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
        let mode = std::env::var_os("BOA_JIT_OPTIMIZING")?;
        match mode.to_str()? {
            "1" => Self::new(256, false),
            "force" => Self::new(2, false),
            "profile" => Self::new(256, true),
            _ => None,
        }
    }

    fn new(threshold: u32, profile: bool) -> Option<Box<Self>> {
        let module = JitBackend::make_module(cranelift_native::builder())?;
        Some(Box::new(Self {
            module: ManuallyDrop::new(module),
            functions: FxHashMap::default(),
            sites: FxHashMap::default(),
            work: 0,
            code_bytes: 0,
            serial: 0,
            threshold,
            profile: profile.then(Box::default),
            stats: OptimizingStats::default(),
            #[cfg(test)]
            collect: false,
        }))
    }

    pub(in crate::jit) const fn stats(&self) -> OptimizingStats {
        let mut stats = self.stats;
        if let Some(profile) = &self.profile {
            stats.inlined = profile.inlined.get();
            stats.direct = profile.direct.get();
            stats.inline_exits = profile.inline_exits.get();
            stats.boundaries = profile.boundaries.get();
            stats.native_boundaries = profile.native_boundaries.get();
            stats.polymorphic = profile.polymorphic.get();
            stats.inherited_loads = profile.inherited_loads.get();
            stats.shape_dispatches = profile.shape_dispatches.get();
            stats.global_loads = profile.global_loads.get();
            stats.own_writes = profile.own_writes.get();
            stats.borrowed_objects = profile.borrowed_objects.get();
        }
        stats
    }

    fn observe(&mut self, caller: u64, pc: u32, key: Key) -> bool {
        if let Some(target) = self.sites.get_mut(&(caller, pc)) {
            if let Feedback::Targets(keys) = target
                && !keys.contains(&key)
            {
                if keys.try_push(key).is_ok() {
                    return true;
                }
                *target = Feedback::Full;
            }
        } else if self.sites.len() < MAX_SITES {
            let mut keys = ArrayVec::new();
            keys.push(key);
            self.sites.insert((caller, pc), Feedback::Targets(keys));
            return true;
        }
        false
    }

    fn remember_function(&mut self, key: Key, value: &JsValue) {
        if key.arguments > MAX_ARGUMENTS
            || self.functions.contains_key(&key)
            || self.functions.len() >= MAX_FUNCTIONS
        {
            return;
        }
        let Some(object) = value.as_object_borrowed() else {
            return;
        };
        let Some(ordinary) = object.downcast_ref::<OrdinaryFunction>() else {
            return;
        };
        if ordinary.compiled_codeblock().is_none() {
            return;
        }
        let candidate = Function::new(key, value).map(|function| Candidate {
            function: Rc::new(function),
            calls: 0,
            next_compile: self.threshold,
            versions: 0,
            artifact: None,
        });
        self.stats.inspected += 1;
        if let Some(candidate) = &candidate {
            self.stats.eligible += 1;
            self.stats.small += u64::from(candidate.function.plan.inlineable());
        }
        self.functions.insert(key, candidate);
    }

    fn observe_exit(&mut self, exit: &CallExit, entry: Key, artifact: &Artifact) {
        let key = Key {
            function: exit.callee.jit_bits(),
            arguments: exit.arguments,
        };
        if !self.observe(exit.code, exit.pc, key) {
            return;
        }
        self.remember_function(key, &exit.callee);
        let Some(Some(target)) = self.functions.get(&key) else {
            return;
        };
        let Some(Some(caller)) = self.functions.get(&exit.caller) else {
            return;
        };
        if caller.versions >= 2
            || self
                .functions
                .get(&entry)
                .and_then(Option::as_ref)
                .is_none_or(|entry| entry.versions >= 2)
            || !target
                .function
                .same_origin(&caller.function.realm, caller.function.runnable.as_ref())
        {
            return;
        }
        // Let a new ordinary target improve the next version. Both the
        // immediate caller and the entry may have embedded the old choice.
        if let Some(previous) = &caller.artifact {
            previous.enabled.set(0);
        }
        artifact.enabled.set(0);
    }

    fn entry(&mut self, ctx: &Context, argc: usize, pc: u32) -> Option<(Key, Rc<Artifact>)> {
        let value = ctx.vm.stack.calling_convention_get_function(argc);
        let key = Key {
            function: value.jit_bits(),
            arguments: argc,
        };
        self.observe(ctx.vm.frame().code_block().debug_id, pc, key);
        self.remember_function(key, value);
        let candidate = self.functions.get_mut(&key)?.as_mut()?;
        let caller = ctx.vm.frame();
        if !candidate
            .function
            .same_origin(&caller.realm, caller.active_runnable.as_ref())
        {
            return None;
        }
        if let Some(artifact) = &candidate.artifact
            && artifact.enabled.get() != 0
        {
            return Some((key, Rc::clone(artifact)));
        }
        if candidate.versions >= 2 {
            return None;
        }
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
        let function = Rc::clone(&candidate.function);
        let artifact = self.compile_candidate(&function, &mut ArrayVec::new())?;
        Some((key, artifact))
    }

    fn compile_candidate(
        &mut self,
        function: &Rc<Function>,
        ancestors: &mut ArrayVec<Key, MAX_DEPENDENCY_DEPTH>,
    ) -> Option<Rc<Artifact>> {
        let key = function.key;
        let candidate = self.functions.get(&key)?.as_ref()?;
        if let Some(artifact) = &candidate.artifact
            && artifact.enabled.get() != 0
        {
            return Some(Rc::clone(artifact));
        }
        if candidate.versions >= 2
            || ancestors.contains(&key)
            || self.work >= MAX_WORK
            || self.code_bytes >= MAX_CODE_BYTES
        {
            return None;
        }
        if !ancestors.is_full() {
            let nested = !ancestors.is_empty();
            ancestors.push(key);
            for dependency in graph::dependencies(self, function, nested) {
                if self.compile_candidate(&dependency, ancestors).is_some() {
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
        let artifact = graph::compile(self, function, &plan, serial)?;
        let candidate = self.functions.get_mut(&key)?.as_mut()?;
        candidate.versions += 1;
        candidate.artifact = Some(Rc::clone(&artifact));
        self.stats.compiled += 1;
        Some(artifact)
    }

    fn invoke(
        &mut self,
        ctx: &mut Context,
        argc: usize,
        pc: u32,
        continuation: u32,
    ) -> Option<Outcome> {
        let (entry, artifact) = self.entry(ctx, argc, pc)?;
        let limits = ctx.runtime_limits();
        let depth = (ctx.vm.frames.len() - 1).saturating_add(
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
        let mut activation = Activation {
            roots: RootSlots::new(),
            objects: ObjectRoots::new(),
            exit_frames: ArrayVec::new(),
            call_exit: None,
            max_depth,
            stack_floor,
            profile: self.profile.as_deref().map_or(ptr::null(), ptr::from_ref),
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
            let value = if index == 0 {
                stack.calling_convention_get_this(argc)
            } else {
                stack.calling_convention_get_argument(argc, index - 1)?
            };
            // SAFETY: the original call record owns the value. Copy just
            // its typed representation into a fixed native slot. No native
            // helper changes the VM stack while machine frames are live.
            let value = slot.write(ManuallyDrop::new(unsafe { ptr::read(value) }));
            *input = Value::borrowed(value);
        }
        let mut result = Value::undefined();
        self.stats.entries += 1;
        let completed = (artifact.entry)(
            &raw mut activation,
            inputs.as_ptr(),
            inputs[0].bits,
            inputs[1].bits,
            inputs[2].bits,
            &raw mut result,
            1,
        );
        let samples = artifact.samples.get().saturating_add(1);
        artifact.samples.set(samples);
        if completed != 0 {
            artifact.misses.set(0);
            // SAFETY: the VM inputs and activation roots are both still live.
            return Some(Outcome::Return(unsafe { result.clone_value() }));
        }
        let frames = std::mem::take(&mut activation.exit_frames);
        with_roots(&activation.objects, || {
            ctx.vm.frame_mut().pc = continuation;
            for (index, frame) in frames.into_iter().rev().enumerate() {
                frame.restore(ctx, index == 0);
            }
        });
        if let Some(call) = activation.call_exit.take() {
            self.observe_exit(&call, entry, &artifact);
        }
        self.stats.exits += 1;
        let exits = artifact.sampled_exits.get().saturating_add(1);
        artifact.sampled_exits.set(exits);
        let misses = artifact.misses.get().saturating_add(1);
        artifact.misses.set(misses);
        if misses >= 8 || (exits >= 8 && exits.saturating_mul(16) > samples) {
            artifact.enabled.set(0);
        }
        Some(Outcome::Exit)
    }
}

#[cfg(all(test, not(feature = "trace")))]
mod tests;

impl Value {
    fn undefined() -> Self {
        Self::borrowed(&JsValue::undefined())
    }
}

pub(in crate::jit) fn try_call(ctx: &mut Context, argc: usize, pc: u32, next: u32) -> Option<u64> {
    if ctx.requires_execution_checkpoints()
        || ctx.runtime_limits().loop_iteration_limit() != u64::MAX
    {
        return None;
    }
    let depth = ctx.vm.frames.len();
    let code_id = ctx.vm.frame().code_block().debug_id;
    let outcome = with_native_backend(ctx, |ctx, backend| {
        backend.optimizing.as_mut()?.invoke(ctx, argc, pc, next)
    })??;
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
    }
}
