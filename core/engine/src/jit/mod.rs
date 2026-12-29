//! Experimental Cranelift-based JIT tier (work in progress).
//!
//! Hot ordinary functions enter a boxed baseline with native control flow and
//! the VM's opcode handlers. Numeric function and loop artifacts can keep
//! proven primitive values in Cranelift registers.
//!
//! The tier is enabled for new contexts by default when Boa is built with the
//! default `jit` feature. Embedders can construct an interpreter-only context
//! with [`crate::ContextBuilder::jit`] or disable an existing backend with
//! [`Context::disable_jit`]. Failed speculative guards resume at an exact
//! interpreter bytecode boundary.

use crate::Context;
use crate::builtins::function::OrdinaryFunction;
use crate::vm::CodeBlock;
use crate::vm::CompletionRecord;
use crate::vm::opcode::{Instruction, InstructionIterator, JIT_OP_SHIMS, Opcode};

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, types};
use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{Linkage, Module};
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use std::{cell::Cell, mem::ManuallyDrop, ptr::NonNull};

mod background;
mod baseline;
mod compile_clock;
mod memory;
mod native;

pub use background::compile_in_background;
use compile_clock::CompileClock;
use memory::JitModule;

static NEXT_BACKEND_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy)]
struct NativeRuntime {
    context: *const Context,
    backend: NonNull<JitBackend>,
    backend_id: u64,
}

thread_local! {
    static NATIVE_RUNTIME: Cell<Option<NativeRuntime>> = const { Cell::new(None) };
}

struct NativeRuntimeScope<'a> {
    slot: &'a Cell<Option<NativeRuntime>>,
    previous: Option<NativeRuntime>,
}

impl<'a> NativeRuntimeScope<'a> {
    fn replace(slot: &'a Cell<Option<NativeRuntime>>, runtime: Option<NativeRuntime>) -> Self {
        Self {
            slot,
            previous: slot.replace(runtime),
        }
    }
}

impl Drop for NativeRuntimeScope<'_> {
    fn drop(&mut self) {
        self.slot.set(self.previous);
    }
}

/// Temporarily borrow the backend of a live native activation. The ambient
/// slot is unavailable while the callback holds the mutable borrow.
pub(crate) fn with_native_backend<T>(
    context: &mut Context,
    operation: impl FnOnce(&mut Context, &mut JitBackend) -> T,
) -> Option<T> {
    if context.active_jit_backend_id == 0 {
        return None;
    }
    NATIVE_RUNTIME.with(|slot| {
        let runtime = slot.get()?;
        if context.active_jit_backend_id != runtime.backend_id
            || !std::ptr::eq(runtime.context, context)
        {
            return None;
        }
        let _scope = NativeRuntimeScope::replace(slot, None);
        let mut backend = runtime.backend;
        // SAFETY: the activation owns the scheduler's backend borrow. The
        // registration is scoped to that activation and removed before this
        // reborrow, leaving no ambient pointer accessible during it.
        Some(operation(context, unsafe { backend.as_mut() }))
    })
}

fn live_native_runtime(context: &Context) -> Option<NativeRuntime> {
    let runtime = NATIVE_RUNTIME.with(Cell::get)?;
    (runtime.backend_id == context.active_jit_backend_id && std::ptr::eq(runtime.context, context))
        .then_some(runtime)
}

pub(crate) struct DirectCallGuard {
    context: *const Context,
    backend_id: u64,
}

impl Drop for DirectCallGuard {
    fn drop(&mut self) {
        NATIVE_RUNTIME.with(|slot| {
            if let Some(mut runtime) = slot.get()
                && runtime.backend_id == self.backend_id
                && std::ptr::eq(runtime.context, self.context)
            {
                // SAFETY: `DirectCallGuard` lives strictly inside the enclosing
                // `with_native_runtime` scope, and all inner `NativeRuntimeScope`
                // guards have dropped before this guard drops. Updating the
                // depth counter cannot re-enter the VM or JIT.
                unsafe { runtime.backend.as_mut() }.leave_native_call();
            }
        });
    }
}

fn enter_direct_call(context: &mut Context) -> Option<(CompiledEntry, DirectCallGuard)> {
    let frame = context.vm.frame();
    if frame.realm.addr() != context.active_jit_realm_addr {
        return None;
    }
    let entry = frame
        .code_block
        .jit_ready_entry(context.active_jit_backend_id)?;
    let mut runtime = live_native_runtime(context)?;
    // SAFETY: the caller's native scope owns the backend borrow. Entry
    // accounting does not compile, run JavaScript, or reborrow the backend.
    let backend = unsafe { runtime.backend.as_mut() };
    if !backend.enter_direct_callee(context) {
        return None;
    }
    #[cfg(test)]
    match entry {
        CompiledEntry::Specialized(_) => backend.direct_specialized_calls += 1,
        CompiledEntry::Boxed(_) => backend.direct_boxed_calls += 1,
    }
    Some((
        entry,
        DirectCallGuard {
            context: std::ptr::from_ref(context),
            backend_id: runtime.backend_id,
        },
    ))
}

/// Temporarily clear the ambient native runtime slot while running `operation`.
///
/// Prepared call-free leaves and their direct interpreter continuations use
/// this so property getters and setters triggered inside them run on the
/// interpreter path without re-entering the active JIT backend.
pub(crate) fn suspend_native_runtime<R>(operation: impl FnOnce() -> R) -> R {
    NATIVE_RUNTIME.with(|slot| {
        let _scope = NativeRuntimeScope::replace(slot, None);
        operation()
    })
}

/// Mark the ambient native runtime backend for `context`, if any, as disabled
/// so compiled callers immediately deopt and the outer check-in drops it.
pub(crate) fn mark_active_backend_disabled(context: &Context) {
    NATIVE_RUNTIME.with(|slot| {
        if let Some(mut runtime) = slot.get()
            && std::ptr::eq(runtime.context, context)
        {
            // SAFETY: called from host code running inside `with_native_runtime`
            // while no `with_native_backend` borrow is active (`NATIVE_RUNTIME`
            // is cleared whenever `with_native_backend` holds `&mut JitBackend`).
            unsafe { runtime.backend.as_mut() }.mark_disabled();
        }
    });
}

/// Returns whether restoring `active_jit_backend_id = backend_id` is safe.
///
/// If an ambient runtime for `(context, backend_id)` is currently installed,
/// restoration is permitted only while that backend is still healthy.
pub(crate) fn native_runtime_allows_restore(context: &Context, backend_id: u64) -> bool {
    NATIVE_RUNTIME.with(|slot| {
        if let Some(runtime) = slot.get()
            && runtime.backend_id == backend_id
            && std::ptr::eq(runtime.context, context)
        {
            // SAFETY: `NATIVE_RUNTIME` is only populated while no mutable borrow
            // via `with_native_backend` is active.
            !unsafe { runtime.backend.as_ref() }.should_drop()
        } else {
            true
        }
    })
}

#[cfg(test)]
thread_local! {
    /// Accounted `code_buffer` bytes released by [`JitBackend`]'s destructor on
    /// this thread, and the number of destructors that ran.
    ///
    /// Test-only witness that the reclamation path ran for a backend that
    /// really held emitted code. The byte total is the governor's own
    /// accounting at the moment of release — the only number the governor can
    /// attribute — not a count of unmapped pages, which the process cannot
    /// observe portably. Thread-local rather than global so the parallel test
    /// harness cannot perturb a measurement.
    static RELEASED_CODE: Cell<(usize, u64)> = const { Cell::new((0, 0)) };
}

/// Snapshot of this thread's reclamation witnesses: `(bytes, modules)`.
#[cfg(test)]
pub(crate) fn released_code_totals() -> (usize, u64) {
    RELEASED_CODE.with(Cell::get)
}

/// Number of currently mapped executable JIT code slabs on this thread.
#[cfg(test)]
pub(crate) fn live_executable_slabs() -> usize {
    memory::live_executable_slabs()
}

/// High bit of a shim's `u64` return value: set means the op broke (a
/// [`CompletionRecord`] was stashed in `vm.jit_pending`); clear means continue,
/// with the low bits holding the new `frame.pc`.
pub(crate) const JIT_BREAK_BIT: u64 = 1 << 63;

/// Marker used by the native entry ABI. Legacy shim statuses are untagged
/// bytecode PCs, so a tagged status can be decoded without changing the shim
/// table while the native compiler is being introduced.
pub(crate) const JIT_EXIT_BIT: u64 = 1 << 62;
pub(crate) const JIT_GUARD_FAIL_BIT: u64 = 1 << 61;
const JIT_EXIT_KIND_MASK: u64 = 0xff;
const JIT_EXIT_REASON_SHIFT: u32 = 8;
const JIT_EXIT_PC_SHIFT: u32 = 16;
const JIT_EXIT_PC_MASK: u64 = (u32::MAX as u64) << JIT_EXIT_PC_SHIFT;

/// Enter a prepared call-free callee and validate its return against the
/// interpreter caller that installed its frame.
pub(crate) fn call_prepared_leaf(
    context: &mut Context,
    caller_depth: usize,
    caller_code_id: u64,
    continuation_pc: u32,
) -> Option<u64> {
    native::call_prepared_leaf(context, caller_depth, caller_code_id, continuation_pc)
}

/// Cold preemption helper called by generated JIT code when
/// `Context::preemption_countdown <= 0`.
///
/// Returns `0` to continue execution (with `preemption_countdown` refilled and
/// no JS/GC allocations performed) or `JIT_BREAK_BIT` after unwinding the VM
/// stack for an uncatchable interrupt or execution deadline error.
pub(super) extern "C" fn jit_check_preemption(context: *mut Context, pc: u32) -> u64 {
    // SAFETY: generated code supplies its exclusively borrowed context.
    let context = unsafe { &mut *context };
    match context.check_jit_preemption() {
        Ok(()) => 0,
        Err(error) => context.jit_handle_preemption(error, pc),
    }
}

/// Emit an inline countdown decrement and cold preemption check on `ctx`.
///
/// If preemption triggers, branches to `exit_block` with the non-zero status
/// (`JIT_BREAK_BIT`). Otherwise continues in a fresh block.
pub(super) fn emit_preemption_check(
    builder: &mut FunctionBuilder<'_>,
    ptr: cranelift_codegen::ir::Type,
    signature: cranelift_codegen::ir::SigRef,
    ctx: cranelift_codegen::ir::Value,
    pc: cranelift_codegen::ir::Value,
    exit_block: cranelift_codegen::ir::Block,
) {
    use cranelift_codegen::ir::{InstBuilder, MemFlags, condcodes::IntCC, types};

    let offset = std::mem::offset_of!(Context, preemption_countdown) as i32;
    let countdown = builder
        .ins()
        .load(types::I32, MemFlags::trusted(), ctx, offset);
    let next = builder.ins().iadd_imm(countdown, -1);
    builder.ins().store(MemFlags::trusted(), next, ctx, offset);
    let due = builder
        .ins()
        .icmp_imm(IntCC::SignedLessThanOrEqual, next, 0);
    let check = builder.create_block();
    let cont = builder.create_block();
    builder.set_cold_block(check);
    builder.ins().brif(due, check, &[], cont, &[]);

    builder.switch_to_block(check);
    let helper = builder
        .ins()
        .iconst(ptr, jit_check_preemption as *const () as usize as i64);
    let call = builder.ins().call_indirect(signature, helper, &[ctx, pc]);
    let status = builder.inst_results(call)[0];
    builder
        .ins()
        .brif(status, exit_block, &[status.into()], cont, &[]);
    builder.switch_to_block(cont);
}

/// Kinds of exits from generated code.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JitExitKind {
    /// Resume the current frame in the interpreter at the encoded PC.
    Deopt = 1,
    /// Finish the current frame through the VM-owned return transition.
    Return = 2,
    /// Let the runtime perform a call/frame transition.
    Call = 3,
    /// A completion record has been stored in VM state.
    Completion = 4,
    /// A runtime budget or limit stopped native execution.
    Budget = 5,
    /// A loop artifact rejected the current frame before charging or changing
    /// any interpreter-visible state.
    EntryRejected = 6,
    /// A loop artifact completed a taken external branch and materialized the
    /// exact post-effect interpreter continuation.
    Continuation = 7,
}

impl JitExitKind {
    fn from_u8(kind: u8) -> Option<Self> {
        match kind {
            1 => Some(Self::Deopt),
            2 => Some(Self::Return),
            3 => Some(Self::Call),
            4 => Some(Self::Completion),
            5 => Some(Self::Budget),
            6 => Some(Self::EntryRejected),
            7 => Some(Self::Continuation),
            _ => None,
        }
    }
}

/// A decoded status returned by a native entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JitExit {
    pub(crate) kind: JitExitKind,
    pub(crate) reason: JitExitReason,
    pub(crate) pc: u32,
}

impl JitExit {
    /// Test a known continuation without materializing its PC or enum values.
    #[inline]
    pub(crate) const fn has_status(status: u64, kind: JitExitKind, reason: JitExitReason) -> bool {
        status & !JIT_EXIT_PC_MASK == Self::encode_with_reason(kind, reason, 0)
    }

    /// Encode an explicit native exit with a diagnostic reason.
    #[inline]
    pub(crate) const fn encode_with_reason(
        kind: JitExitKind,
        reason: JitExitReason,
        pc: u32,
    ) -> u64 {
        JIT_EXIT_BIT
            | ((pc as u64) << JIT_EXIT_PC_SHIFT)
            | ((reason as u64) << JIT_EXIT_REASON_SHIFT)
            | kind as u64
    }

    /// Decode an explicit native exit. Legacy shim statuses intentionally
    /// return `None` and continue to use their old PC/break protocol.
    #[inline]
    pub(crate) fn decode(status: u64) -> Option<Self> {
        if status & JIT_EXIT_BIT == 0 || status & JIT_BREAK_BIT != 0 {
            return None;
        }

        let kind = JitExitKind::from_u8((status & JIT_EXIT_KIND_MASK) as u8)?;
        let reason = JitExitReason::from_u8(((status >> JIT_EXIT_REASON_SHIFT) & 0xff) as u8)?;
        let pc = (status >> JIT_EXIT_PC_SHIFT) as u32;
        Some(Self { kind, reason, pc })
    }
}

/// Hotness thresholds used by the opt-in runtime tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JitThresholds {
    /// Number of entries before an ordinary function is considered hot.
    pub function_entries: u32,
    /// Number of observed backward edges before a loop is considered hot.
    pub loop_backedges: u32,
}

impl Default for JitThresholds {
    fn default() -> Self {
        Self {
            function_entries: 64,
            loop_backedges: 256,
        }
    }
}

/// Runtime counters for the opt-in JIT tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitStats {
    /// Number of cache lookup requests.
    pub cache_requests: u64,
    /// Number of compiled-entry cache hits.
    pub cache_hits: u64,
    /// Number of compiled-entry cache misses.
    pub cache_misses: u64,
    /// Number of successful compilations.
    pub compilations: u64,
    /// Number of successful native baseline compilations.
    pub native_compilations: u64,
    /// Number of successful shim-fallback compilations.
    pub shim_compilations: u64,
    /// Reserved count of fatal compilation failures. Native eligibility
    /// rejections that successfully select the shim fallback are not failures.
    /// The current compiler reports fatal code-generation failures by panic,
    /// so this counter remains zero.
    pub compilation_failures: u64,
    /// Number of function entries observed by the tiering loop.
    pub function_entries: u64,
    /// Number of backward edges observed by the tiering loop.
    pub loop_backedges: u64,
    /// Number of code blocks that crossed either configured hotness threshold.
    pub hotness_threshold_crossings: u64,
    /// Number of loop backedges that bypassed code-block hotness updates after
    /// their frame had already observed a hot code block.
    pub saturated_loop_backedges: u64,
    /// Number of hot nonzero-PC frames handed to dormant interpreter dispatch
    /// after proving that they cannot branch back to PC zero.
    pub dormant_loop_frames: u64,
    /// Number of native baseline entries invoked.
    pub native_entries: u64,
    /// Number of prepared call-free entries invoked directly from native
    /// callers without returning to interpreter dispatch.
    pub native_leaf_entries: u64,
    /// Number of native entries that returned to the interpreter.
    pub deopts: u64,
    /// Number of native call exits handed to the general VM scheduler.
    pub scheduler_call_exits: u64,
    /// Number of static context-tier admission decisions that kept a code
    /// block on the interpreter path.
    pub admission_denials: u64,
    /// Nanoseconds spent compiling generated entries.
    pub compile_time_ns: u128,
    /// Fixed-size counters for the loop-OSR tier. These remain zero until the
    /// scheduler slice begins observing typed loop regions.
    pub osr: JitOsrCounters,
    /// Fixed-size counters for backend-lifetime resource admission.
    pub resources: JitResourceCounters,
    /// Regions emitted for the default-off SSA prototype.
    pub ssa_regions: u64,
    /// Successful region executions, counted in prototype profile mode.
    pub ssa_region_hits: u64,
    /// Region guard failures, counted in prototype profile mode.
    pub ssa_region_misses: u64,
    /// Bytecodes covered by successful executions in prototype profile mode.
    pub ssa_bytecodes: u64,
    /// Successful regions that use reference-counted writeback in profile mode.
    pub ssa_owned_commits: u64,
    /// Whole-function optimizing-tier experiment counters.
    pub optimizing: OptimizingStats,
}

/// Coverage counters for the optimizing tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptimizingStats {
    /// Ordinary callees inspected by the eligibility planner.
    pub inspected: u64,
    /// Eligible function and arity pairs.
    pub eligible: u64,
    /// Eligible pairs within the inline bytecode limit.
    pub small: u64,
    /// Eligible pairs that reached the optimizer threshold.
    pub hot: u64,
    /// Hot pairs within the inline bytecode limit.
    pub hot_small: u64,
    /// Compiled entries installed in the optimizing tier.
    pub compiled: u64,
    /// Wall time spent planning and compiling optimized entries, including rejected attempts.
    pub compile_time_ns: u128,
    /// Active compiler time in nanoseconds, using wall time where thread CPU time is unavailable.
    pub compile_cpu_ns: u128,
    /// Machine code bytes retained in the optimizing module, including retired entries.
    pub code_bytes: usize,
    /// Whole-function compiler work charged against the optimizing tier budget.
    pub compile_work: usize,
    /// Entries into whole-function optimized code.
    pub entries: u64,
    /// Entries that reconstructed VM frames.
    pub exits: u64,
    /// Inlined calls executed in profile mode.
    pub inlined: u64,
    /// Lean calls executed in profile mode.
    pub direct: u64,
    /// Exits from inlined frames in profile mode.
    pub inline_exits: u64,
    /// Calls that required materialization in profile mode.
    pub boundaries: u64,
    /// Native-function calls that required materialization in profile mode.
    pub native_boundaries: u64,
    /// Calls dispatched among multiple observed optimized targets in profile mode.
    pub polymorphic: u64,
    /// Inherited data loads that reached a native prototype-slot read in profile mode.
    pub inherited_loads: u64,
    /// Reads of a captured variable from a fixed address in profile mode.
    pub captured_loads: u64,
    /// Own data loads served by one of several receiver layouts in profile mode.
    pub own_layout_loads: u64,
    /// Method loads selecting an optimized call arm by receiver shape in profile mode.
    pub shape_dispatches: u64,
    /// Global object loads that read a guarded slot in profile mode.
    pub global_loads: u64,
    /// Guarded direct stores into writable own data slots.
    pub own_writes: u64,
    /// Ordinary constructor boundaries that returned to optimized code.
    pub constructor_calls: u64,
    /// Call operations that resumed generated code after materializing the caller.
    pub materialized_calls: u64,
    /// Optimized entries that used a function frame already installed by the VM.
    pub prepared_entries: u64,
    /// Object slots copied into the collector root area in profile mode.
    pub borrowed_objects: u64,
    /// Loop kernels compiled for entry on the stack.
    pub loop_compiled: u64,
    /// Entries into loop kernels.
    pub loop_entries: u64,
    /// Loop iterations that ran in kernels.
    pub loop_iterations: u64,
    /// Kernel entries that resumed boxed code after a failed check.
    pub loop_exits: u64,
}

/// Source-free counters for backend-lifetime JIT resource admission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct JitResourceCounters {
    /// Unseen function variants suppressed after the function-state table filled.
    pub function_capacity: u64,
    /// Function bodies denied after the bounded decoder reached its limit.
    pub oversized_functions: u64,
    /// Exact function variants that hit an already-retained terminal failure.
    pub terminal_failure_hits: u64,
    /// Reserved schema-10 counter from the removed last-target feedback map.
    /// Generic ordinary-call continuations do not update it.
    pub call_target_capacity: u64,
    /// Unseen artifacts suppressed after the aggregate code-payload threshold.
    pub code_bytes: u64,
    /// Unseen artifacts suppressed after the deterministic compiler work budget.
    pub compile_work: u64,
    /// Unseen artifacts suppressed after the cumulative time safety limit.
    pub compile_time: u64,
    /// Unseen artifacts suppressed after one attempt crossed the time safety limit.
    pub slow_attempt: u64,
    /// Backends retired after a finalized artifact crossed a payload limit.
    pub payload_overrun_retirements: u64,
    /// Backends retired after a returned compiler or module error.
    pub compilation_failure_retirements: u64,
    /// Machine-code payload bytes retained by this usable backend.
    pub retained_code_bytes: usize,
    /// Cranelift IR instructions allocated by lowering before optimization.
    pub compile_work_units: u64,
    /// Compiler CPU nanoseconds, or elapsed nanoseconds on hosts without a
    /// thread CPU clock. Used for reporting and the time safety limit.
    pub compile_time_ns: u128,
}

/// Uniform numeric representation selected for one loop-OSR artifact.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JitOsrRepresentation {
    /// Every live value is guarded as an exact Boa integer.
    I32,
    /// Every live value is guarded as a JavaScript Number and represented as
    /// an IEEE-754 double, including integer-valued Numbers.
    F64,
}

/// Why a loop region was permanently rejected before code generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JitOsrRejectionReason {
    /// The code-block kind, handlers, or register bound is ineligible.
    IneligibleCodeBlock,
    /// Header or latch is not a decoded ordered instruction boundary.
    InvalidBoundary,
    /// The candidate exceeds the hard decoded-instruction bound.
    RegionTooLarge,
    /// The region contains an opcode outside the first numeric allowlist.
    UnsupportedRegionOpcode,
    /// The region does not have the single canonical-latch CFG shape.
    InvalidControlFlow,
    /// The external edge does not reach the bounded return continuation.
    UnsupportedContinuation,
    /// An I32 key was requested for a region that statically requires F64.
    RepresentationMismatch,
    /// Entry or path-specific exit liveness could not prove a value source.
    UnprovenValue,
    /// Native IR construction rejected an otherwise planned region.
    Lowering,
    /// Native module declaration, definition, or finalization failed.
    CompilerFailure,
}

/// Why new loop-OSR compilation was suppressed by a backend-wide bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JitOsrSuppressionReason {
    /// The backend already retains its maximum 64 exact region keys.
    RegionCapacity,
    /// Accounted emitted loop code reached the backend circuit breaker.
    CodeBytes,
    /// The backend used its deterministic compiler work budget.
    CompileWork,
    /// The backend crossed a compiler time safety limit.
    CompileTime,
}

/// Fixed rejection counts, split by a bounded source-free reason taxonomy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct JitOsrRejectionCounters {
    /// Rejections for function kind, handler metadata, or register bounds.
    pub ineligible_code_block: u64,
    /// Rejections for invalid header or latch boundaries.
    pub invalid_boundary: u64,
    /// Rejections for regions over the instruction bound.
    pub region_too_large: u64,
    /// Rejections for opcodes outside the first numeric allowlist.
    pub unsupported_region_opcode: u64,
    /// Rejections for CFGs outside the canonical single-latch shape.
    pub invalid_control_flow: u64,
    /// Rejections for external continuations outside the bounded epilogue.
    pub unsupported_continuation: u64,
    /// Rejections for a representation incompatible with static constants.
    pub representation_mismatch: u64,
    /// Rejections for entry or exit values without a proven source.
    pub unproven_value: u64,
    /// Rejections from native IR construction.
    pub lowering: u64,
    /// Rejections from a returned native module failure.
    pub compiler_failure: u64,
}

impl JitOsrRejectionCounters {
    fn record(&mut self, reason: JitOsrRejectionReason) {
        let counter = match reason {
            JitOsrRejectionReason::IneligibleCodeBlock => &mut self.ineligible_code_block,
            JitOsrRejectionReason::InvalidBoundary => &mut self.invalid_boundary,
            JitOsrRejectionReason::RegionTooLarge => &mut self.region_too_large,
            JitOsrRejectionReason::UnsupportedRegionOpcode => &mut self.unsupported_region_opcode,
            JitOsrRejectionReason::InvalidControlFlow => &mut self.invalid_control_flow,
            JitOsrRejectionReason::UnsupportedContinuation => &mut self.unsupported_continuation,
            JitOsrRejectionReason::RepresentationMismatch => &mut self.representation_mismatch,
            JitOsrRejectionReason::UnprovenValue => &mut self.unproven_value,
            JitOsrRejectionReason::Lowering => &mut self.lowering,
            JitOsrRejectionReason::CompilerFailure => &mut self.compiler_failure,
        };
        *counter = counter.saturating_add(1);
    }
}

/// Fixed suppression counts for the backend-wide OSR circuit breakers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct JitOsrSuppressionCounters {
    /// Unseen observations suppressed after the 64-key table filled.
    pub region_capacity: u64,
    /// New compilations suppressed by accounted emitted loop code.
    pub code_bytes: u64,
    /// New compilations suppressed by the deterministic compiler work budget.
    pub compile_work: u64,
    /// New compilations suppressed by a compiler time safety limit.
    pub compile_time: u64,
}

impl JitOsrSuppressionCounters {
    fn record(&mut self, reason: JitOsrSuppressionReason) {
        let counter = match reason {
            JitOsrSuppressionReason::RegionCapacity => &mut self.region_capacity,
            JitOsrSuppressionReason::CodeBytes => &mut self.code_bytes,
            JitOsrSuppressionReason::CompileWork => &mut self.compile_work,
            JitOsrSuppressionReason::CompileTime => &mut self.compile_time,
        };
        *counter = counter.saturating_add(1);
    }
}

/// Fixed-size source-free loop-OSR counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct JitOsrCounters {
    /// Exact typed-region lookup requests.
    pub cache_requests: u64,
    /// Lookups for already retained exact keys.
    pub cache_hits: u64,
    /// Lookups for previously unseen exact keys.
    pub cache_misses: u64,
    /// Region keys that reached their independent backedge threshold.
    pub hotness_crossings: u64,
    /// Synchronous native loop compilation attempts.
    pub compile_attempts: u64,
    /// Successful native loop compilations.
    pub compilations: u64,
    /// Native loop entries invoked by the scheduler.
    pub entries: u64,
    /// Guarded loop entries rejected before any native effect or charge.
    pub entry_rejections: u64,
    /// Post-effect native loop exits resumed through a proven continuation.
    pub continuations: u64,
    /// Pre-effect native loop guards replayed in the interpreter.
    pub deopts: u64,
    /// Aggregate native loop compiler CPU time, or elapsed time without a thread CPU clock.
    pub compile_time_ns: u128,
    /// Accounted emitted native loop code bytes.
    pub code_bytes: usize,
    /// Permanent planner/codegen rejections by fixed reason.
    pub rejections: JitOsrRejectionCounters,
    /// Backend-wide suppression observations by fixed circuit breaker.
    pub suppressions: JitOsrSuppressionCounters,
}

impl JitStats {
    pub(crate) fn add_delta(&mut self, before: &Self, after: &Self) {
        macro_rules! add_fields {
            ($dst:expr, $b:expr, $a:expr; $($field:ident),+ $(,)?) => {
                $(
                    $dst.$field = $dst.$field.saturating_add($a.$field.saturating_sub($b.$field));
                )+
            };
        }

        add_fields!(
            self, before, after;
            cache_requests,
            cache_hits,
            cache_misses,
            compilations,
            native_compilations,
            shim_compilations,
            compilation_failures,
            function_entries,
            loop_backedges,
            hotness_threshold_crossings,
            saturated_loop_backedges,
            dormant_loop_frames,
            native_entries,
            native_leaf_entries,
            deopts,
            scheduler_call_exits,
            admission_denials,
            compile_time_ns,
            ssa_regions,
            ssa_region_hits,
            ssa_region_misses,
            ssa_bytecodes,
            ssa_owned_commits,
        );
        add_fields!(
            self.osr, before.osr, after.osr;
            cache_requests,
            cache_hits,
            cache_misses,
            hotness_crossings,
            compile_attempts,
            compilations,
            entries,
            entry_rejections,
            continuations,
            deopts,
            compile_time_ns,
            code_bytes,
        );
        add_fields!(
            self.osr.rejections, before.osr.rejections, after.osr.rejections;
            ineligible_code_block,
            invalid_boundary,
            region_too_large,
            unsupported_region_opcode,
            invalid_control_flow,
            unsupported_continuation,
            representation_mismatch,
            unproven_value,
            lowering,
            compiler_failure,
        );
        add_fields!(
            self.osr.suppressions, before.osr.suppressions, after.osr.suppressions;
            region_capacity,
            code_bytes,
            compile_work,
            compile_time,
        );
        add_fields!(
            self.resources, before.resources, after.resources;
            function_capacity,
            oversized_functions,
            terminal_failure_hits,
            call_target_capacity,
            code_bytes,
            compile_work,
            compile_time,
            slow_attempt,
            payload_overrun_retirements,
            compilation_failure_retirements,
            retained_code_bytes,
            compile_work_units,
            compile_time_ns,
        );
        add_fields!(
            self.optimizing, before.optimizing, after.optimizing;
            inspected,
            eligible,
            small,
            hot,
            hot_small,
            compiled,
            compile_time_ns,
            compile_cpu_ns,
            code_bytes,
            compile_work,
            entries,
            exits,
            inlined,
            direct,
            inline_exits,
            boundaries,
            native_boundaries,
            polymorphic,
            inherited_loads,
            captured_loads,
            own_layout_loads,
            shape_dispatches,
            global_loads,
            own_writes,
            constructor_calls,
            materialized_calls,
            prepared_entries,
            borrowed_objects,
            loop_compiled,
            loop_entries,
            loop_iterations,
            loop_exits,
        );
    }
}

/// Schema version for [`JitDiagnosticSnapshot`].
pub const JIT_DIAGNOSTIC_SCHEMA_VERSION: u32 = 13;

/// Hard retention cap for each detailed JIT diagnostic record class.
///
/// Runtime callers may request a lower bound, but cannot turn diagnostics into
/// an unbounded page-controlled allocation.
pub const MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND: usize = 4_096;

/// Bounded record limits for opt-in detailed JIT diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct JitDiagnosticLimits {
    /// Maximum number of compilation records retained by a context.
    pub compile_records: usize,
    /// Maximum number of function-entry admission records retained by a
    /// context.
    pub admission_records: usize,
    /// Maximum number of distinct exit records retained by a context.
    pub exit_records: usize,
    /// Maximum number of distinct interpreted call-site records retained by a
    /// context.
    pub call_records: usize,
    /// Maximum number of distinct interpreted loop-backedge records retained
    /// by a context.
    pub loop_records: usize,
    /// Maximum number of distinct interpreted storage-read records retained
    /// by a context.
    pub storage_records: usize,
}

impl JitDiagnosticLimits {
    fn bounded(self) -> Self {
        Self {
            compile_records: self
                .compile_records
                .min(MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND),
            admission_records: self
                .admission_records
                .min(MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND),
            exit_records: self.exit_records.min(MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND),
            call_records: self.call_records.min(MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND),
            loop_records: self.loop_records.min(MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND),
            storage_records: self
                .storage_records
                .min(MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND),
        }
    }
}

impl Default for JitDiagnosticLimits {
    fn default() -> Self {
        Self {
            compile_records: 256,
            admission_records: 256,
            exit_records: 256,
            call_records: 256,
            loop_records: 256,
            storage_records: 256,
        }
    }
}

/// Why context-tier function-entry admission allowed or denied a code block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JitAdmissionReason {
    /// A fully native body contains a validated backward branch.
    AllowedBackwardBranch,
    /// A fully native straight-line body meets the measured work floor.
    AllowedStraightLineWork,
    /// The body uses boxed VM registers and per-opcode continuations.
    AllowedBoxed,
    /// Static native eligibility rejected the body before code generation.
    DeniedNativeIneligible,
    /// Legacy schema value retained for consumers of older diagnostic records.
    /// Current ordinary-call continuations no longer emit this reason.
    DeniedCallBoundary,
    /// A fully native straight-line body is below the measured work floor.
    DeniedStraightLineTooSmall,
}

/// Artifact selected for a JIT compilation request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JitCompileOutcome {
    /// The specialized or boxed tier compiled the complete code block.
    Native,
    /// The complete-semantics opcode-shim fallback was emitted.
    Shim,
}

/// Why the narrow native compiler could not accept a code block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JitCompileBlockerKind {
    /// The function kind is outside the ordinary-function baseline contract.
    FunctionKind,
    /// The code block contains exception-handler metadata.
    ExceptionHandlers,
    /// The register file exceeds the current native compiler bound.
    RegisterLimit,
    /// The decoded function body exceeds the runtime compiler input bound.
    InstructionLimit,
    /// The code block contains no instructions.
    EmptyCodeBlock,
    /// Decoding produced the same bytecode boundary more than once.
    DuplicateInstructionBoundary,
    /// The first opcode outside the native allowlist was encountered.
    UnsupportedOpcode,
    /// A branch target was not a decoded instruction boundary.
    InvalidBranchTarget,
    /// Register representation analysis could not produce a safe map.
    RegisterAnalysis,
    /// Native IR construction or code generation rejected the otherwise
    /// eligible block.
    Lowering,
}

/// Why generated code returned to the VM.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JitExitReason {
    /// The exit did not yet carry a more specific reason.
    #[default]
    Unknown = 0,
    /// The generated entry's frame or budget-mode guard failed.
    EntryGuard = 1,
    /// A function argument did not match the numeric specialization.
    ArgumentType = 2,
    /// A VM operand-stack value did not match the numeric specialization.
    StackType = 3,
    /// Dense indexed storage, bounds, hole, or element representation changed.
    DenseElement = 4,
    /// Named-property shape, slot, or representation changed.
    NamedProperty = 5,
    /// The call target was not eligible for the ordinary-call continuation.
    CallTarget = 6,
    /// An integer result left the native `i32` representation.
    IntegerOverflow = 7,
    /// The VM scheduler owns the next call/frame transition.
    Scheduler = 8,
    /// The shared VM return transition completed the native frame.
    Return = 9,
    /// Native instruction or loop accounting exhausted a runtime limit.
    RuntimeLimit = 10,
    /// A helper produced a JavaScript exception.
    Exception = 11,
    /// A declarative binding could not be read with the compiled entry's
    /// stable locator and value representation.
    BindingRead = 12,
    /// A native loop completed its single path-proven external edge.
    LoopExit = 13,
}

impl JitExitReason {
    const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Unknown),
            1 => Some(Self::EntryGuard),
            2 => Some(Self::ArgumentType),
            3 => Some(Self::StackType),
            4 => Some(Self::DenseElement),
            5 => Some(Self::NamedProperty),
            6 => Some(Self::CallTarget),
            7 => Some(Self::IntegerOverflow),
            8 => Some(Self::Scheduler),
            9 => Some(Self::Return),
            10 => Some(Self::RuntimeLimit),
            11 => Some(Self::Exception),
            12 => Some(Self::BindingRead),
            13 => Some(Self::LoopExit),
            _ => None,
        }
    }
}

/// VM-facing category of a detailed native exit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JitDiagnosticExitKind {
    /// Resume the current frame in the interpreter.
    Deopt,
    /// Let the VM perform a call/frame transition.
    Call,
    /// The generated frame returned normally.
    Return,
    /// A pending completion record ended native execution.
    Completion,
    /// A finite runtime budget ended native execution.
    Budget,
    /// A loop entry guard rejected the current frame before native effects.
    EntryRejected,
    /// A native loop materialized a post-effect interpreter continuation.
    Continuation,
}

impl From<JitExitKind> for JitDiagnosticExitKind {
    fn from(value: JitExitKind) -> Self {
        match value {
            JitExitKind::Deopt => Self::Deopt,
            JitExitKind::Call => Self::Call,
            JitExitKind::Return => Self::Return,
            JitExitKind::Completion => Self::Completion,
            JitExitKind::Budget => Self::Budget,
            JitExitKind::EntryRejected => Self::EntryRejected,
            JitExitKind::Continuation => Self::Continuation,
        }
    }
}

/// One aggregated, source-free native exit site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct JitExitRecord {
    /// Runtime-local code-block identity.
    pub code_id: u64,
    /// Entry PC of the compiled artifact. Phase 1 uses zero.
    pub entry_pc: u32,
    /// Exact interpreter-visible exit PC.
    pub pc: u32,
    /// VM-facing exit category.
    pub kind: JitDiagnosticExitKind,
    /// Guard, transition, or completion reason.
    pub reason: JitExitReason,
    /// Number of exits observed at this site.
    pub count: u64,
    /// Aggregate wall time spent inside native entries ending at this site.
    pub native_ns: u128,
}

/// One bounded, source-free compilation diagnostic.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct JitCompileRecord {
    /// Runtime-local code-block identity. This is not stable across processes.
    pub code_id: u64,
    /// Entry bytecode PC. Phase 1 entries always begin at zero.
    pub entry_pc: u32,
    /// Whether the selected artifact charges a finite instruction budget.
    pub budgeted: bool,
    /// Whether the selected artifact charges a finite loop-iteration limit.
    pub loop_metered: bool,
    /// Artifact selected for the cache entry.
    pub outcome: JitCompileOutcome,
    /// First native-eligibility blocker, if the shim was selected.
    pub blocker: Option<JitCompileBlockerKind>,
    /// Debug name of the first blocking opcode. This is a static opcode name,
    /// never source text or a property value.
    pub first_blocking_opcode: Option<String>,
    /// PC of the first blocking opcode or malformed edge.
    pub first_blocking_pc: Option<u32>,
    /// Instructions preceding the first blocker that are individually in the
    /// native allowlist. This is eligibility coverage, not executed coverage.
    pub supported_prefix_instructions: u32,
    /// Instructions in the emitted native artifact, or zero for a shim.
    pub native_instructions: u32,
    /// Static backward branches in a fully accepted native code block.
    pub native_backward_branches: u32,
    /// Static call instructions in a fully accepted native code block.
    pub native_call_instructions: u32,
    /// Static property-read instructions in a fully accepted native code block.
    pub native_property_instructions: u32,
    /// Total decoded bytecode instructions in the code block.
    pub bytecode_instructions: u32,
    /// Wall-clock nanoseconds spent selecting and compiling the artifact.
    pub compile_ns: u128,
    /// Machine-code bytes emitted for the selected artifact.
    pub code_bytes: usize,
}

/// One bounded, source-free context-tier admission decision.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct JitAdmissionRecord {
    /// Runtime-local code-block identity. This is not stable across processes.
    pub code_id: u64,
    /// Whether the context tier may compile this function entry.
    pub allowed: bool,
    /// Static reason for the decision.
    pub reason: JitAdmissionReason,
    /// Whether denied calls may use the frame-change interpreter fast path.
    pub leaf_fast_path: bool,
    /// First native-eligibility blocker for an ineligible body.
    pub blocker: Option<JitCompileBlockerKind>,
    /// Debug name of the first blocking opcode, never source or property data.
    pub first_blocking_opcode: Option<String>,
    /// PC of the first blocking opcode or malformed edge.
    pub first_blocking_pc: Option<u32>,
    /// Instructions preceding the first blocker that are individually in the
    /// native allowlist.
    pub supported_prefix_instructions: u32,
    /// Total decoded bytecode instructions available to admission.
    pub bytecode_instructions: u32,
    /// Static backward branches in a fully native body.
    pub native_backward_branches: u32,
    /// Static call instructions in a fully native body.
    pub native_call_instructions: u32,
    /// Static property-read instructions in a fully native body.
    pub native_property_instructions: u32,
}

/// One bounded, source-free interpreted call-site record.
///
/// The target identity used to classify first/same/changed observations is
/// retained only inside the context's bounded diagnostic state. It is never
/// included in this public snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct JitCallSiteRecord {
    /// Runtime-local caller code-block identity.
    pub caller_code_id: u64,
    /// Bytecode PC of the interpreted `Call` instruction.
    pub pc: u32,
    /// Total calls observed at this site.
    pub calls: u64,
    /// Calls whose current target satisfies the narrow ordinary-function
    /// predicate used by the existing native call lowering.
    pub ordinary_calls: u64,
    /// Calls to every other target, including values that later throw as
    /// non-callable and native, proxy, bound, or constructor targets.
    pub non_ordinary_calls: u64,
    /// First retained ordinary-target observation at this site.
    pub first_ordinary_target_calls: u64,
    /// Ordinary calls matching the last retained target at this site.
    pub same_ordinary_target_calls: u64,
    /// Ordinary calls differing from the last retained target at this site.
    pub changed_ordinary_target_calls: u64,
    /// Ordinary calls whose target already had a cached native entry for the
    /// current instruction-budget mode.
    pub cached_native_target_calls: u64,
    /// Ordinary calls whose target already had a cached shim entry for the
    /// current instruction-budget mode.
    pub cached_shim_target_calls: u64,
}

/// One bounded, source-free interpreted loop-backedge record.
///
/// Static candidacy means only that the observed loop range satisfies the
/// deliberately narrow Phase 2 opcode/metadata screen. It is not an OSR
/// compilation promise: live-state materialization, a typed nonzero-PC cache
/// key, and the entry/deopt ABI remain separate reviewed work.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct JitLoopSiteRecord {
    /// Runtime-local code-block identity.
    pub code_id: u64,
    /// Bytecode PC reached by the backward edge.
    pub header_pc: u32,
    /// Bytecode PC of the branch that produced the backward edge.
    pub backedge_pc: u32,
    /// Total interpreted backedges observed at this site.
    pub backedges: u64,
    /// Backedges that made the code block cross a configured hotness
    /// threshold. A code block can cross at most once per backend generation.
    pub hotness_crossings: u64,
    /// Backedges observed after the frame's native-entry decision was closed.
    pub closed_entry_backedges: u64,
    /// Whether the observed loop range passes the conservative static OSR
    /// screen described above.
    pub static_osr_candidate: bool,
    /// Static blocker when the observed loop range is not a candidate.
    pub static_osr_blocker: Option<JitCompileBlockerKind>,
    /// Static opcode name for the first blocker, never source text.
    pub first_blocking_opcode: Option<String>,
    /// Bytecode PC of the first blocker.
    pub first_blocking_pc: Option<u32>,
    /// Number of decoded instructions in the observed loop range.
    pub region_instructions: u32,
}

/// Interpreted storage-read shape observed at one bytecode site.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JitStorageSiteKind {
    /// Static-name property read backed by Boa's named inline cache.
    Named,
    /// Numeric indexed read eligible for Boa's dense-element inline cache.
    Dense,
    /// Computed property read outside the narrow dense numeric shape.
    #[default]
    Computed,
    /// Specialized `length` read, which has no named/dense cache record.
    Length,
}

/// One bounded, source-free interpreted storage-read record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct JitStorageSiteRecord {
    /// Runtime-local code-block identity.
    pub code_id: u64,
    /// Bytecode PC of the interpreted read.
    pub pc: u32,
    /// Coarse operation/receiver shape; never a property name or key value.
    pub kind: JitStorageSiteKind,
    /// Total reads observed at this site.
    pub executions: u64,
    /// Reads for which the existing named/dense inline cache matched before
    /// the opcode executed.
    pub inline_cache_hits: u64,
    /// Reads for which the applicable inline cache did not match.
    pub inline_cache_misses: u64,
    /// Reads whose coarse shape has no applicable named/dense cache.
    pub inline_cache_not_applicable: u64,
}

/// Fixed aggregate counters produced only by diagnostic native artifacts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct JitNativeStorageRecord {
    /// Successful named-property guards.
    pub named_guard_hits: u64,
    /// Failed named-property guards that returned to the interpreter.
    pub named_guard_misses: u64,
    /// Named-property helper loads following successful guards.
    pub named_loads: u64,
    /// Successful dense-element guards.
    pub dense_guard_hits: u64,
    /// Failed dense-element guards that returned to the interpreter.
    pub dense_guard_misses: u64,
    /// Dense-element helper loads following successful guards.
    pub dense_loads: u64,
    /// Pure wrapping-affine loop ranges collapsed by one native helper.
    pub affine_range_hits: u64,
    /// Source loop iterations represented by successful affine ranges.
    pub affine_iterations: u64,
    /// Pure numeric reader loop ranges collapsed by one guarded helper.
    pub pure_reader_range_hits: u64,
    /// Reader-range guards that returned to the ordinary caller bytecodes.
    pub pure_reader_guard_misses: u64,
    /// Source-level ordinary calls represented by successful reader ranges.
    pub pure_reader_calls_elided: u64,
}

impl JitNativeStorageRecord {
    fn merge(&mut self, other: Self) {
        self.named_guard_hits = self.named_guard_hits.saturating_add(other.named_guard_hits);
        self.named_guard_misses = self
            .named_guard_misses
            .saturating_add(other.named_guard_misses);
        self.named_loads = self.named_loads.saturating_add(other.named_loads);
        self.dense_guard_hits = self.dense_guard_hits.saturating_add(other.dense_guard_hits);
        self.dense_guard_misses = self
            .dense_guard_misses
            .saturating_add(other.dense_guard_misses);
        self.dense_loads = self.dense_loads.saturating_add(other.dense_loads);
        self.affine_range_hits = self
            .affine_range_hits
            .saturating_add(other.affine_range_hits);
        self.affine_iterations = self
            .affine_iterations
            .saturating_add(other.affine_iterations);
        self.pure_reader_range_hits = self
            .pure_reader_range_hits
            .saturating_add(other.pure_reader_range_hits);
        self.pure_reader_guard_misses = self
            .pure_reader_guard_misses
            .saturating_add(other.pure_reader_guard_misses);
        self.pure_reader_calls_elided = self
            .pure_reader_calls_elided
            .saturating_add(other.pure_reader_calls_elided);
    }
}

/// Stable snapshot of opt-in detailed JIT diagnostics.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct JitDiagnosticSnapshot {
    /// Version of the public record schema.
    pub schema_version: u32,
    /// Effective hard-bounded retention limits for this snapshot.
    pub limits: JitDiagnosticLimits,
    /// Compilation records in deterministic cache-key order.
    pub compile_records: Vec<JitCompileRecord>,
    /// Function-entry admission decisions in runtime-local code-ID order.
    pub admission_records: Vec<JitAdmissionRecord>,
    /// Aggregated native exits in deterministic key order.
    pub exit_records: Vec<JitExitRecord>,
    /// Aggregated interpreted calls in deterministic caller/PC order.
    pub call_records: Vec<JitCallSiteRecord>,
    /// Aggregated interpreted loop backedges in deterministic code/header/
    /// backedge order.
    pub loop_records: Vec<JitLoopSiteRecord>,
    /// Aggregated interpreted storage reads in deterministic code/PC/kind
    /// order.
    pub storage_records: Vec<JitStorageSiteRecord>,
    /// Fixed native guard/load aggregates from diagnostic artifacts.
    pub native_storage: JitNativeStorageRecord,
    /// Fixed source-free loop-OSR aggregates collected while diagnostics were
    /// enabled. No per-site value or source information is retained here.
    pub osr: JitOsrCounters,
    /// Backend-lifetime resource admission and accounting.
    pub resources: JitResourceCounters,
    /// Compilation records omitted after reaching the configured bound.
    pub dropped_compile_records: u64,
    /// Admission records omitted after reaching the configured bound.
    pub dropped_admission_records: u64,
    /// Exit records omitted after reaching the configured bound.
    pub dropped_exit_records: u64,
    /// Call observations omitted because their site was not retained after
    /// reaching the configured bound.
    pub dropped_call_observations: u64,
    /// Loop observations omitted because their site was not retained after
    /// reaching the configured bound.
    pub dropped_loop_observations: u64,
    /// Storage observations omitted because their site was not retained after
    /// reaching the configured bound.
    pub dropped_storage_observations: u64,
}

#[derive(Debug)]
struct JitCallSiteDiagnosticState {
    record: JitCallSiteRecord,
    last_ordinary_target_code_id: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
enum JitCallTargetObservation {
    NonOrdinary,
    Ordinary {
        code_id: u64,
        cached_native: Option<bool>,
    },
}

#[derive(Debug)]
struct JitDiagnosticState {
    limits: JitDiagnosticLimits,
    compile_records: Vec<JitCompileRecord>,
    admission_records: Vec<JitAdmissionRecord>,
    exit_records: Vec<JitExitRecord>,
    call_records: Vec<JitCallSiteDiagnosticState>,
    call_record_indices: FxHashMap<(u64, u32), usize>,
    loop_records: Vec<JitLoopSiteRecord>,
    loop_record_indices: FxHashMap<(u64, u32, u32), usize>,
    storage_records: Vec<JitStorageSiteRecord>,
    storage_record_indices: FxHashMap<(u64, u32, JitStorageSiteKind), usize>,
    native_storage: JitNativeStorageRecord,
    osr: JitOsrCounters,
    resources: JitResourceCounters,
    dropped_compile_records: u64,
    dropped_admission_records: u64,
    dropped_exit_records: u64,
    dropped_call_observations: u64,
    dropped_loop_observations: u64,
    dropped_storage_observations: u64,
}

impl JitDiagnosticState {
    fn new(limits: JitDiagnosticLimits) -> Self {
        let limits = limits.bounded();
        Self {
            limits,
            compile_records: Vec::with_capacity(limits.compile_records.min(64)),
            admission_records: Vec::with_capacity(limits.admission_records.min(64)),
            exit_records: Vec::with_capacity(limits.exit_records.min(64)),
            call_records: Vec::with_capacity(limits.call_records.min(64)),
            call_record_indices: FxHashMap::default(),
            loop_records: Vec::with_capacity(limits.loop_records.min(64)),
            loop_record_indices: FxHashMap::default(),
            storage_records: Vec::with_capacity(limits.storage_records.min(64)),
            storage_record_indices: FxHashMap::default(),
            native_storage: JitNativeStorageRecord::default(),
            osr: JitOsrCounters::default(),
            resources: JitResourceCounters::default(),
            dropped_compile_records: 0,
            dropped_admission_records: 0,
            dropped_exit_records: 0,
            dropped_call_observations: 0,
            dropped_loop_observations: 0,
            dropped_storage_observations: 0,
        }
    }

    fn record_compile(&mut self, record: JitCompileRecord) {
        if self.compile_records.len() < self.limits.compile_records {
            self.compile_records.push(record);
        } else {
            self.dropped_compile_records = self.dropped_compile_records.saturating_add(1);
        }
    }

    fn record_admission(&mut self, record: JitAdmissionRecord) {
        if self.admission_records.len() < self.limits.admission_records {
            self.admission_records.push(record);
        } else {
            self.dropped_admission_records = self.dropped_admission_records.saturating_add(1);
        }
    }

    fn record_exit(&mut self, code_id: u64, entry_pc: u32, exit: JitExit, native_ns: u128) {
        let kind = JitDiagnosticExitKind::from(exit.kind);
        if let Some(record) = self.exit_records.iter_mut().find(|record| {
            record.code_id == code_id
                && record.entry_pc == entry_pc
                && record.pc == exit.pc
                && record.kind == kind
                && record.reason == exit.reason
        }) {
            record.count = record.count.saturating_add(1);
            record.native_ns = record.native_ns.saturating_add(native_ns);
            return;
        }

        if self.exit_records.len() < self.limits.exit_records {
            self.exit_records.push(JitExitRecord {
                code_id,
                entry_pc,
                pc: exit.pc,
                kind,
                reason: exit.reason,
                count: 1,
                native_ns,
            });
        } else {
            self.dropped_exit_records = self.dropped_exit_records.saturating_add(1);
        }
    }

    fn record_call_site(&mut self, caller_code_id: u64, pc: u32, target: JitCallTargetObservation) {
        let key = (caller_code_id, pc);
        let state = if let Some(index) = self.call_record_indices.get(&key).copied() {
            &mut self.call_records[index]
        } else if self.call_records.len() < self.limits.call_records {
            let index = self.call_records.len();
            self.call_records.push(JitCallSiteDiagnosticState {
                record: JitCallSiteRecord {
                    caller_code_id,
                    pc,
                    ..JitCallSiteRecord::default()
                },
                last_ordinary_target_code_id: None,
            });
            self.call_record_indices.insert(key, index);
            &mut self.call_records[index]
        } else {
            self.dropped_call_observations = self.dropped_call_observations.saturating_add(1);
            return;
        };

        state.record.calls = state.record.calls.saturating_add(1);
        match target {
            JitCallTargetObservation::NonOrdinary => {
                state.record.non_ordinary_calls = state.record.non_ordinary_calls.saturating_add(1);
            }
            JitCallTargetObservation::Ordinary {
                code_id,
                cached_native,
            } => {
                state.record.ordinary_calls = state.record.ordinary_calls.saturating_add(1);
                match state.last_ordinary_target_code_id {
                    None => {
                        state.record.first_ordinary_target_calls =
                            state.record.first_ordinary_target_calls.saturating_add(1);
                    }
                    Some(previous) if previous == code_id => {
                        state.record.same_ordinary_target_calls =
                            state.record.same_ordinary_target_calls.saturating_add(1);
                    }
                    Some(_) => {
                        state.record.changed_ordinary_target_calls =
                            state.record.changed_ordinary_target_calls.saturating_add(1);
                    }
                }
                state.last_ordinary_target_code_id = Some(code_id);
                match cached_native {
                    Some(true) => {
                        state.record.cached_native_target_calls =
                            state.record.cached_native_target_calls.saturating_add(1);
                    }
                    Some(false) => {
                        state.record.cached_shim_target_calls =
                            state.record.cached_shim_target_calls.saturating_add(1);
                    }
                    None => {}
                }
            }
        }
    }

    fn has_loop_site(&self, code_id: u64, header_pc: u32, backedge_pc: u32) -> bool {
        self.loop_record_indices
            .contains_key(&(code_id, header_pc, backedge_pc))
    }

    fn record_loop_site(
        &mut self,
        mut new_record: JitLoopSiteRecord,
        crossed_hotness: bool,
        entry_decision_closed: bool,
    ) {
        let key = (
            new_record.code_id,
            new_record.header_pc,
            new_record.backedge_pc,
        );
        let record = if let Some(index) = self.loop_record_indices.get(&key).copied() {
            &mut self.loop_records[index]
        } else if self.loop_records.len() < self.limits.loop_records {
            let index = self.loop_records.len();
            new_record.backedges = 0;
            new_record.hotness_crossings = 0;
            new_record.closed_entry_backedges = 0;
            self.loop_records.push(new_record);
            self.loop_record_indices.insert(key, index);
            &mut self.loop_records[index]
        } else {
            self.dropped_loop_observations = self.dropped_loop_observations.saturating_add(1);
            return;
        };

        record.backedges = record.backedges.saturating_add(1);
        if crossed_hotness {
            record.hotness_crossings = record.hotness_crossings.saturating_add(1);
        }
        if entry_decision_closed {
            record.closed_entry_backedges = record.closed_entry_backedges.saturating_add(1);
        }
    }

    fn record_storage_site(
        &mut self,
        code_id: u64,
        pc: u32,
        kind: JitStorageSiteKind,
        inline_cache_hit: Option<bool>,
    ) {
        let key = (code_id, pc, kind);
        let record = if let Some(index) = self.storage_record_indices.get(&key).copied() {
            &mut self.storage_records[index]
        } else if self.storage_records.len() < self.limits.storage_records {
            let index = self.storage_records.len();
            self.storage_records.push(JitStorageSiteRecord {
                code_id,
                pc,
                kind,
                ..JitStorageSiteRecord::default()
            });
            self.storage_record_indices.insert(key, index);
            &mut self.storage_records[index]
        } else {
            self.dropped_storage_observations = self.dropped_storage_observations.saturating_add(1);
            return;
        };

        record.executions = record.executions.saturating_add(1);
        match inline_cache_hit {
            Some(true) => record.inline_cache_hits = record.inline_cache_hits.saturating_add(1),
            Some(false) => {
                record.inline_cache_misses = record.inline_cache_misses.saturating_add(1);
            }
            None => {
                record.inline_cache_not_applicable =
                    record.inline_cache_not_applicable.saturating_add(1);
            }
        }
    }

    fn record_native_storage(&mut self, record: JitNativeStorageRecord) {
        self.native_storage.merge(record);
    }

    fn snapshot(&self) -> JitDiagnosticSnapshot {
        let mut compile_records = self.compile_records.clone();
        compile_records.sort_by_key(|record| {
            (
                record.code_id,
                record.entry_pc,
                record.budgeted,
                record.loop_metered,
            )
        });
        let mut admission_records = self.admission_records.clone();
        admission_records.sort_by_key(|record| record.code_id);
        let mut exit_records = self.exit_records.clone();
        exit_records.sort_by_key(|record| {
            (
                record.code_id,
                record.entry_pc,
                record.pc,
                record.kind,
                record.reason,
            )
        });
        let mut call_records = self
            .call_records
            .iter()
            .map(|state| state.record)
            .collect::<Vec<_>>();
        call_records.sort_by_key(|record| (record.caller_code_id, record.pc));
        let mut loop_records = self.loop_records.clone();
        loop_records.sort_by_key(|record| (record.code_id, record.header_pc, record.backedge_pc));
        let mut storage_records = self.storage_records.clone();
        storage_records.sort_by_key(|record| (record.code_id, record.pc, record.kind));
        JitDiagnosticSnapshot {
            schema_version: JIT_DIAGNOSTIC_SCHEMA_VERSION,
            limits: self.limits,
            compile_records,
            admission_records,
            exit_records,
            call_records,
            loop_records,
            storage_records,
            native_storage: self.native_storage,
            osr: self.osr,
            resources: self.resources,
            dropped_compile_records: self.dropped_compile_records,
            dropped_admission_records: self.dropped_admission_records,
            dropped_exit_records: self.dropped_exit_records,
            dropped_call_observations: self.dropped_call_observations,
            dropped_loop_observations: self.dropped_loop_observations,
            dropped_storage_observations: self.dropped_storage_observations,
        }
    }
}

#[derive(Clone, Copy)]
struct CachedEntry {
    entry: CompiledEntry,
    native: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum CompiledEntry {
    Specialized(extern "C" fn(*mut Context) -> u64),
    Boxed(baseline::Entry),
}

#[derive(Clone, Copy)]
enum FunctionEntryState {
    Ready(CachedEntry),
    /// The compiler thread has the function, see [`JitBackend::compiling`].
    Compiling,
    TerminalFailure,
}

enum FunctionCompileResult {
    Compiled {
        entry: CompiledEntry,
        native: bool,
        code_bytes: usize,
        profile: native::NativeStaticProfile,
        rejection: Option<native::NativeRejection>,
    },
    Rejected,
    ModuleFailure(JitModuleFailureStage),
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum JitEntryPoint {
    Function,
    Boxed,
    Loop {
        header_pc: u32,
        backedge_pc: u32,
        representation: JitOsrRepresentation,
    },
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct JitCacheKey {
    code_id: u64,
    entry_point: JitEntryPoint,
    budgeted: bool,
    loop_metered: bool,
    diagnostic: bool,
}

impl JitCacheKey {
    #[cfg(test)]
    const fn function(code_id: u64, budgeted: bool, diagnostic: bool) -> Self {
        Self::function_with_loop_mode(code_id, budgeted, false, diagnostic)
    }

    const fn function_with_loop_mode(
        code_id: u64,
        budgeted: bool,
        loop_metered: bool,
        diagnostic: bool,
    ) -> Self {
        Self {
            code_id,
            entry_point: JitEntryPoint::Function,
            budgeted,
            loop_metered,
            diagnostic,
        }
    }

    const fn loop_region(
        code_id: u64,
        header_pc: u32,
        backedge_pc: u32,
        representation: JitOsrRepresentation,
        budgeted: bool,
        diagnostic: bool,
    ) -> Self {
        Self {
            code_id,
            entry_point: JitEntryPoint::Loop {
                header_pc,
                backedge_pc,
                representation,
            },
            budgeted,
            // OSR still charges exact iterations on every backedge. Its
            // batching contract can become a separate optimization without
            // weakening function-entry accounting in the meantime.
            loop_metered: true,
            diagnostic,
        }
    }
}

const MAX_LOOP_REGION_STATES: usize = 64;
/// A code block gets its first loop state after this share of the loop
/// hotness threshold in backward branches.
const LOOP_STATE_WARMUP_DIVISOR: u32 = 8;
const MAX_LOOP_CODE_BYTES: usize = 1024 * 1024;
const MAX_FUNCTION_ENTRY_STATES: usize = 192;
const MAX_FUNCTION_BYTECODE_INSTRUCTIONS: usize = 1_024;
const MAX_RETAINED_CODE_BYTES: usize = 8 * 1024 * 1024;
const MAX_COMPILER_IR_INSTRUCTIONS: u64 = 100_000;
/// Limits for a backend that compiles on another thread. Script does not wait
/// for the compiler there, so they only bound the memory and the energy that a
/// page may use.
const MAX_BACKGROUND_RETAINED_CODE_BYTES: usize = 32 * 1024 * 1024;
const MAX_BACKGROUND_COMPILER_IR_INSTRUCTIONS: u64 = 1_000_000;
// Code generation is synchronous. These limits prevent further attempts after
// an anomalous compile while the IR budget governs normal tiering.
const COMPILE_ATTEMPT_SAFETY_NS: u128 = 2_000_000_000;
const CUMULATIVE_COMPILE_SAFETY_NS: u128 = 20_000_000_000;
const MAX_NATIVE_CALL_DEPTH: u8 = 8;
const MAX_DIRECT_CALL_DEPTH: u8 = 64;
const DIRECT_CALL_STACK_RESERVE: usize = 256 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JitCompilationSuppressionReason {
    CodeBytes,
    CompileWork,
    CompileTime,
    SlowAttempt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoopRegionStateKind {
    Observed,
    Ready,
    Rejected { reason: JitOsrRejectionReason },
    Suppressed { reason: JitOsrSuppressionReason },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LoopRegionState {
    kind: LoopRegionStateKind,
    backedges: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoopRegionAction {
    Cold,
    Compile,
    Closed,
    Suppressed(JitOsrSuppressionReason),
}

/// Result of observing and, when ready, entering one exact loop region at the
/// post-backedge scheduler boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JitLoopScheduleAction {
    /// The exact region has not reached its independent hotness threshold.
    Cold,
    /// This loop gets no typed region: the region cannot represent it, or
    /// the backend takes no new regions. The boxed tier can enter the loop
    /// once the code block reaches the loop hotness threshold.
    Boxed,
    /// This frame must remain in the interpreter for the rest of its lifetime.
    Closed,
    /// Native execution returned a validated continuation or replay PC.
    Resume,
    /// Native execution stored a validated uncatchable completion in VM state.
    Break,
    /// Generated code returned a status inconsistent with immutable metadata.
    Invalid,
}

/// A native loop exit whose status, pending VM state, and cached PCs agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValidatedLoopExit {
    /// Generated code stored a validated uncatchable completion in VM state.
    Break(JitExit),
    /// Generated code materialized a validated interpreter resume state.
    Resume(JitExit),
}

impl ValidatedLoopExit {
    const fn exit(self) -> JitExit {
        match self {
            Self::Break(exit) | Self::Resume(exit) => exit,
        }
    }

    const fn schedule_action(self) -> JitLoopScheduleAction {
        match self {
            Self::Break(_) => JitLoopScheduleAction::Break,
            Self::Resume(_) => JitLoopScheduleAction::Resume,
        }
    }
}

#[derive(Clone)]
struct LoopCachedEntry {
    compiled: native::CompiledLoopRegion,
    header_pc: u32,
    resume_pc: u32,
    instruction_pcs: Box<[u32]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JitBackendHealth {
    Active,
    Compromised,
    RetiringResourceOverrun,
    RetiringCompilationFailure,
    RetiringDisabled,
}

/// A source-free point at which the native module returned an error.
///
/// Once declaration starts, the module may have retained state that cannot be
/// individually reclaimed. Callers must retire the complete backend instead
/// of attempting another producer on that module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum JitModuleFailureStage {
    NativeDeclare,
    NativeDefine,
    NativeCompiledCode,
    NativeFinalize,
    ShimDeclare,
    ShimDefine,
    ShimCompiledCode,
    ShimFinalize,
    BoxedDeclare,
    BoxedDefine,
    BoxedCompiledCode,
    BoxedFinalize,
    LoopDeclare,
    LoopDefine,
    LoopCompiledCode,
    LoopFinalize,
}

/// If `instr` is a **same-frame** branch (no frame push), return its target
/// `pc`. The JIT can then lower it to a native edge to that target's block.
///
/// Safe-by-construction allowlist: only opcodes that set `frame.pc` within the
/// current frame and never push a new frame. Anything not listed (calls, `new`,
/// returns, `JumpTable`, generators, …) returns `None` and is handled by the
/// generic deopt-on-pc-change path — so a missing entry just costs a deopt, it
/// can never miscompile.
fn same_frame_jump_target(instr: &Instruction) -> Option<u32> {
    match instr {
        Instruction::Jump { address }
        | Instruction::JumpIfTrue { address, .. }
        | Instruction::JumpIfFalse { address, .. }
        | Instruction::JumpIfNotUndefined { address, .. }
        | Instruction::JumpIfNullOrUndefined { address, .. }
        | Instruction::JumpIfNotLessThan { address, .. }
        | Instruction::JumpIfNotLessThanOrEqual { address, .. }
        | Instruction::JumpIfNotGreaterThan { address, .. }
        | Instruction::JumpIfNotGreaterThanOrEqual { address, .. }
        | Instruction::JumpIfNotEqual { address, .. }
        | Instruction::LogicalAnd { address, .. }
        | Instruction::LogicalOr { address, .. }
        | Instruction::Coalesce { address, .. }
        | Instruction::Case { address, .. }
        | Instruction::TemplateLookup { address, .. } => Some(address.as_u32()),
        _ => None,
    }
}

/// A JIT backend bound to the host machine.
///
/// Owns the [`JitModule`]. Dropping the backend releases every executable page
/// the module allocated (see the [`Drop`] impl), so callers must keep it alive
/// for as long as any compiled function pointer is in use. The compiled
/// pointers never leave this type, which is what makes that release sound; see
/// the destructor's safety argument. The real tier will hold one of these per
/// realm.
pub struct JitBackend {
    id: u64,
    /// Generation id of the `ContextJitConfig` under which this backend was
    /// checked out (`0` for standalone test backends).
    config_id: u64,
    /// Set after generated code returns metadata that cannot be reconciled
    /// with the immutable artifact contract. A compromised backend is never
    /// retained or entered again by the context-owned scheduler.
    health: JitBackendHealth,
    /// `ManuallyDrop` because reclamation needs `JitModule` by value:
    /// `JitModule::free_memory` consumes it, while `JitModule`'s own `Drop`
    /// deliberately leaks the pages. The destructor below is the only consumer.
    pub(super) module: ManuallyDrop<JitModule>,
    /// Monotonic counter for unique symbol names. `JITModule::declare_function`
    /// deduplicates by name, so reusing a fixed name (e.g. "`jit_codeblock`")
    /// across compilations makes the second `define_function` fail with
    /// `DuplicateDefinition`. Each compile gets a fresh name from this counter.
    pub(super) next_fn_id: u64,
    /// Compiled entries are scoped to this backend. The code block's debug ID
    /// is unique for the lifetime of the current thread, which is sufficient
    /// because a backend is not shared across threads or realms. Budgeted and
    /// unbudgeted entries are distinct so the latter keep their fast path.
    cache: FxHashMap<JitCacheKey, FunctionEntryState>,
    /// The ISA of `module`, for the compiler thread. `None` when this backend
    /// compiles on the thread that runs script.
    background_isa: Option<OwnedTargetIsa>,
    /// The functions whose entry state is [`FunctionEntryState::Compiling`].
    compiling: FxHashMap<JitCacheKey, background::Pending>,
    /// Roots the named slots embedded in compiled artifacts until their
    /// executable allocations are released, including when code is cloned.
    #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
    property_caches: Vec<boa_gc::Gc<crate::vm::NativeOwnCache>>,
    /// Owns the probe counters embedded in boxed call sites.
    boxed_call_sites: Vec<Box<[baseline::BoxedCallSite]>>,
    #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
    ssa_prototype: Option<Box<baseline::Prototype>>,
    #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
    optimizing: Option<Box<baseline::OptimizingTier>>,
    /// Bounded per-key loop hotness and terminal admission state. No generated
    /// loop entry can be invoked until the following scheduler slice.
    loop_regions: FxHashMap<JitCacheKey, LoopRegionState>,
    /// Successfully compiled loop regions invoked only at the validated
    /// post-backedge scheduler boundary.
    loop_cache: FxHashMap<JitCacheKey, LoopCachedEntry>,
    /// Immutable planner output retained only for the same bounded exact keys
    /// as `loop_regions`. This avoids repeating CFG/liveness analysis on every
    /// cold backedge while keeping code generation responsible for full-plan
    /// revalidation.
    loop_plans: FxHashMap<JitCacheKey, native::LoopRegionPlan>,
    loop_code_bytes: usize,
    compilation_breakers: JitCompilationBreakers,
    thresholds: JitThresholds,
    thresholds_generation: u64,
    admission_min_straight_line_instructions: u32,
    native_call_depth: u8,
    #[cfg(test)]
    direct_boxed_calls: u64,
    #[cfg(test)]
    direct_specialized_calls: u64,
    stats: JitStats,
    diagnostics: Option<JitDiagnosticState>,
    diagnostics_generation: u64,
    #[cfg(test)]
    compile_fault: Option<JitModuleFailureStage>,
}

impl boa_gc::Finalize for JitBackend {}

// SAFETY: `JitBackend` traces every GC-managed handle it owns (`property_caches`
// and `optimizing`). All other fields hold either raw Cranelift machine code,
// numeric cache keys/counters, or non-GC metadata.
unsafe impl boa_gc::Trace for JitBackend {
    boa_gc::custom_trace!(this, mark, {
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        {
            mark(&this.property_caches);
            mark(&this.optimizing);
        }
        #[cfg(not(all(target_pointer_width = "64", not(feature = "jsvalue-enum"))))]
        {
            let _ = this;
            mark(&());
        }
    });
}

#[derive(Clone, Copy, Debug, Default)]
struct JitCompilationBreakers {
    loop_code_bytes: bool,
    slow_attempt: bool,
}

impl std::fmt::Debug for JitBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JitBackend").finish_non_exhaustive()
    }
}

impl Drop for JitBackend {
    /// Release every executable page this backend's module allocated.
    ///
    /// `JITModule`'s own `Drop` deliberately leaks its allocations so that
    /// function pointers stay valid for the rest of the process. That default
    /// makes the resource governor's payload ceilings bound only how much code
    /// *one* generation emits, not how much a process retains across
    /// generations: every `RetireAndInterpret` retirement, every
    /// [`Context::disable_jit`], every collected [`crate::realm::Realm`], and
    /// every context teardown would strand up to `MAX_RETAINED_CODE_BYTES` of
    /// executable pages permanently. Reclaiming them is what makes the governor
    /// a memory bound rather than a per-generation emission bound.
    fn drop(&mut self) {
        #[cfg(test)]
        {
            let released = self.stats.resources.retained_code_bytes;
            let _ = RELEASED_CODE.try_with(|cell| {
                let (bytes, modules) = cell.get();
                cell.set((bytes.saturating_add(released), modules.saturating_add(1)));
            });
        }

        // SAFETY: `JITModule::free_memory` requires that no function from this
        // module is executing and that no pointer obtained from it is called
        // afterwards. Both hold for every `JitBackend`, by construction:
        //
        // 1. Every callable address remains scoped to this backend generation.
        //    Most pointers stay in the private `cache` and `loop_cache`. A
        //    prepared denied leaf also publishes its entry in the owning
        //    `CodeBlock`, paired with this backend's unique generation ID.
        //    The call helper reads that entry only while
        //    `Context::active_jit_backend_id` exactly matches; `Context::run`
        //    clears the ID before dropping or replacing this backend. The
        //    stale, non-owning pointer can therefore remain in the code block
        //    but can never be entered after its executable pages are freed.
        //
        // 2. Compiled code contains no cross-module or self-referential code
        //    pointers. Every call the lowering emits is an indirect call
        //    through an absolute constant naming a *Rust* function
        //    (an opcode handler or a runtime helper). No generated body
        //    embeds an address from this or another JIT module.
        //
        // 3. Nothing can be executing. Root entries are called only from
        //    `invoke_at` and `invoke_loop_region`, whose borrows keep this
        //    value alive. While `Context::run` owns the backend in a stack
        //    local (and roots the owning `Realm` on the Rust stack), native
        //    helpers and host re-entry can only take a scoped reborrow of it.
        //    Any backend retirement waits for the root invocation to return.
        //    `Script::evaluate_jit` instead keeps its caller-owned borrow
        //    throughout the invocation.
        //
        // 4. Deopts and OSR continuations do not resume into freed code. Every
        //    exit is an ordinary `return` of a `u64` status; the interpreter
        //    continues from `frame.pc`, and re-entry requires a fresh cache
        //    lookup on a live backend.
        //
        // `ManuallyDrop::take` moves the module out exactly once, and the field
        // is never touched again.
        unsafe {
            ManuallyDrop::take(&mut self.module).free_memory();
        }
    }
}

impl JitBackend {
    /// Straight-line native bodies below this size did not amortize their
    /// entry transition in the measured Phase 2 crossover. Backward-branch
    /// bodies remain eligible because their work can stay native across loop
    /// iterations.
    const MIN_STRAIGHT_LINE_INSTRUCTIONS: u32 = 45;

    /// Return whether Cranelift can target the current host ISA.
    #[must_use]
    pub(crate) fn is_supported() -> bool {
        static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            cranelift_native::builder()
                .ok()
                .and_then(|builder| {
                    let mut flags = settings::builder();
                    flags.set("use_colocated_libcalls", "false").ok()?;
                    flags.set("is_pic", "false").ok()?;
                    flags.set("opt_level", "speed").ok()?;
                    builder.finish(settings::Flags::new(flags)).ok()
                })
                .is_some()
        })
    }

    /// Build an empty diagnostic snapshot for a realm whose JIT backend has not
    /// been lazily materialized yet.
    #[must_use]
    pub(crate) fn empty_diagnostic_snapshot(limits: JitDiagnosticLimits) -> JitDiagnosticSnapshot {
        JitDiagnosticState::new(limits).snapshot()
    }

    /// Synchronize context-wide threshold and diagnostic settings onto this
    /// realm's backend whenever their generation changed.
    pub(crate) fn sync_context_config(
        &mut self,
        thresholds: JitThresholds,
        thresholds_generation: u64,
        diagnostic_limits: Option<JitDiagnosticLimits>,
        diagnostics_generation: u64,
    ) {
        if self.thresholds_generation != thresholds_generation {
            self.thresholds = thresholds;
            self.thresholds_generation = thresholds_generation;
        }
        if self.diagnostics_generation != diagnostics_generation {
            match diagnostic_limits {
                Some(limits) => self.enable_diagnostics(limits),
                None => self.disable_diagnostics(),
            }
            self.diagnostics_generation = diagnostics_generation;
        }
    }

    /// Try to build a JIT backend configured for the host ISA.
    ///
    /// Returns [`None`] when Cranelift cannot target the current host. This is
    /// the constructor used by [`Context`], which can continue executing with
    /// the interpreter when native code generation is unavailable.
    #[must_use]
    pub fn try_new() -> Option<Self> {
        Self::try_new_with_isa_builder(cranelift_native::builder())
    }

    pub(crate) fn try_new_with_isa_builder(
        isa_builder: Result<cranelift_codegen::isa::Builder, &'static str>,
    ) -> Option<Self> {
        let isa = Self::make_isa(isa_builder)?;
        let background_isa = background::is_available().then(|| isa.clone());
        let module = memory::new_jit_module(isa);
        let id = NEXT_BACKEND_ID.fetch_add(1, Ordering::Relaxed);
        Some(Self {
            id,
            config_id: 0,
            health: JitBackendHealth::Active,
            module: ManuallyDrop::new(module),
            next_fn_id: 0,
            cache: FxHashMap::default(),
            background_isa,
            compiling: FxHashMap::default(),
            #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
            property_caches: Vec::new(),
            boxed_call_sites: Vec::new(),
            #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
            ssa_prototype: baseline::Prototype::from_env(),
            #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
            optimizing: baseline::OptimizingTier::from_env(id),
            loop_regions: FxHashMap::default(),
            loop_cache: FxHashMap::default(),
            loop_plans: FxHashMap::default(),
            loop_code_bytes: 0,
            compilation_breakers: JitCompilationBreakers::default(),
            thresholds: JitThresholds::default(),
            thresholds_generation: 0,
            admission_min_straight_line_instructions: Self::MIN_STRAIGHT_LINE_INSTRUCTIONS,
            native_call_depth: 0,
            #[cfg(test)]
            direct_boxed_calls: 0,
            #[cfg(test)]
            direct_specialized_calls: 0,
            stats: JitStats::default(),
            diagnostics: None,
            diagnostics_generation: 0,
            #[cfg(test)]
            compile_fault: None,
        })
    }

    #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
    fn make_module(
        isa_builder: Result<cranelift_codegen::isa::Builder, &'static str>,
    ) -> Option<JitModule> {
        Self::make_isa(isa_builder).map(memory::new_jit_module)
    }

    fn make_isa(
        isa_builder: Result<cranelift_codegen::isa::Builder, &'static str>,
    ) -> Option<OwnedTargetIsa> {
        let isa_builder = isa_builder.ok()?;
        let mut flags = settings::builder();
        flags
            .set("use_colocated_libcalls", "false")
            .expect("valid flag");
        flags.set("is_pic", "false").expect("valid flag");
        // Cranelift defaults to `none`, which preserves deliberately simple
        // lowering but also leaves loop phis, redundant coercions, and dead
        // guards in generated code. This backend admits only hot functions and
        // already accounts compilation time, so optimize retained artifacts
        // for execution speed.
        flags.set("opt_level", "speed").expect("valid flag");
        // The verifier checks the IR that this backend builds. A build without
        // debug assertions does not pay for the check on every compilation.
        let verifier = if cfg!(debug_assertions) {
            "true"
        } else {
            "false"
        };
        flags.set("enable_verifier", verifier).expect("valid flag");
        isa_builder.finish(settings::Flags::new(flags)).ok()
    }

    /// Build a JIT backend configured for the host ISA.
    ///
    /// # Panics
    /// Panics if the host platform is not supported by Cranelift.
    #[must_use]
    pub fn new() -> Self {
        Self::try_new().expect("host ISA must be supported")
    }

    /// Return a snapshot of the counters collected by this backend.
    #[must_use]
    pub const fn stats(&self) -> JitStats {
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        {
            let mut stats = self.stats;
            if let Some(prototype) = &self.ssa_prototype {
                stats = prototype.stats(stats);
            }
            if let Some(tier) = &self.optimizing {
                stats.optimizing = tier.stats();
            }
            stats
        }
        #[cfg(not(all(target_pointer_width = "64", not(feature = "jsvalue-enum"))))]
        self.stats
    }

    #[cfg_attr(
        not(all(target_pointer_width = "64", not(feature = "jsvalue-enum"))),
        expect(
            clippy::unused_self,
            reason = "this value representation has no optimizing tier"
        )
    )]
    pub(super) const fn optimizing_calls(&self) -> bool {
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        {
            self.optimizing.is_some()
        }
        #[cfg(not(all(target_pointer_width = "64", not(feature = "jsvalue-enum"))))]
        {
            false
        }
    }

    /// Bound synchronous Rust scheduler nesting independently of JavaScript's
    /// call-depth limit. Deeper callees continue on the VM's heap stack.
    pub(crate) fn enter_native_call(&mut self) -> bool {
        if self.native_call_depth >= MAX_NATIVE_CALL_DEPTH {
            return false;
        }
        self.native_call_depth += 1;
        true
    }

    /// Run `operation` with `native_call_depth` incremented and unconditionally
    /// restored on drop (including panic unwind).
    pub(crate) fn with_native_call<R>(
        &mut self,
        operation: impl FnOnce(&mut Self) -> R,
    ) -> Option<R> {
        struct LeaveNativeCallGuard<'a>(&'a mut JitBackend);
        impl Drop for LeaveNativeCallGuard<'_> {
            fn drop(&mut self) {
                self.0.leave_native_call();
            }
        }
        if !self.enter_native_call() {
            return None;
        }
        let guard = LeaveNativeCallGuard(self);
        Some(operation(guard.0))
    }

    /// A ready callee reuses the current runtime scope. Check stack headroom
    /// periodically before extending the chain beyond the scheduler limit.
    fn enter_direct_native_call(&mut self) -> bool {
        let depth = self.native_call_depth;
        if depth >= MAX_DIRECT_CALL_DEPTH
            || (depth >= MAX_NATIVE_CALL_DEPTH
                && depth.is_multiple_of(MAX_NATIVE_CALL_DEPTH)
                && stacker::remaining_stack().is_none_or(|bytes| bytes < DIRECT_CALL_STACK_RESERVE))
        {
            return false;
        }
        self.native_call_depth += 1;
        true
    }

    pub(crate) fn leave_native_call(&mut self) {
        self.native_call_depth -= 1;
    }

    /// Runtime-local generation used to scope cached admission decisions.
    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn set_config_id(&mut self, config_id: u64) {
        self.config_id = config_id;
    }

    pub(crate) fn matches_config_id(&self, current: Option<u64>) -> bool {
        self.config_id == 0 || current == Some(self.config_id)
    }

    pub(crate) fn should_retire_for_context(&self, context: &Context) -> bool {
        self.should_drop() || !self.matches_config_id(context.jit_config_id())
    }

    #[cfg(test)]
    const fn is_compromised(&self) -> bool {
        matches!(self.health, JitBackendHealth::Compromised)
    }

    #[cfg(test)]
    pub(crate) const fn is_retiring_for_resource_overrun(&self) -> bool {
        matches!(self.health, JitBackendHealth::RetiringResourceOverrun)
    }

    #[cfg(test)]
    pub(crate) const fn must_retire_before_interpreter(&self) -> bool {
        matches!(
            self.health,
            JitBackendHealth::RetiringResourceOverrun
                | JitBackendHealth::RetiringCompilationFailure
        )
    }

    /// Whether retiring this backend should mark the owning realm `Retired`
    /// (true for faults/compromise, false for explicit `disable_jit()`).
    pub(crate) const fn retires_realm(&self) -> bool {
        matches!(
            self.health,
            JitBackendHealth::Compromised
                | JitBackendHealth::RetiringResourceOverrun
                | JitBackendHealth::RetiringCompilationFailure
        )
    }

    pub(crate) const fn should_drop(&self) -> bool {
        !matches!(self.health, JitBackendHealth::Active)
    }

    pub(crate) fn mark_compromised(&mut self) {
        self.health = JitBackendHealth::Compromised;
    }

    pub(crate) fn mark_disabled(&mut self) {
        if self.health == JitBackendHealth::Active {
            self.health = JitBackendHealth::RetiringDisabled;
        }
    }

    fn mark_resource_overrun(&mut self) {
        if self.health == JitBackendHealth::Active {
            self.health = JitBackendHealth::RetiringResourceOverrun;
            self.update_resource_counters(|counters| {
                counters.payload_overrun_retirements =
                    counters.payload_overrun_retirements.saturating_add(1);
            });
        }
    }

    fn mark_compilation_failure(&mut self, _stage: JitModuleFailureStage) {
        if self.health == JitBackendHealth::Active {
            self.health = JitBackendHealth::RetiringCompilationFailure;
            self.stats.compilation_failures = self.stats.compilation_failures.saturating_add(1);
            self.update_resource_counters(|counters| {
                counters.compilation_failure_retirements =
                    counters.compilation_failure_retirements.saturating_add(1);
            });
        }
    }

    /// Return a source-free module failure at a deterministic private test
    /// seam. Production builds contain no injectable emitter path.
    #[cfg(test)]
    pub(super) fn before_module_stage(
        &mut self,
        stage: JitModuleFailureStage,
    ) -> Result<(), JitModuleFailureStage> {
        if self.compile_fault == Some(stage) {
            self.compile_fault = None;
            return Err(stage);
        }
        Ok(())
    }

    /// Production builds contain no injectable emitter path, so this always
    /// succeeds. The `Result` return type is kept so call sites don't need a
    /// `#[cfg]`-conditional shape between test and production builds.
    #[cfg(not(test))]
    #[allow(clippy::unnecessary_wraps, clippy::unused_self)]
    pub(super) fn before_module_stage(
        &mut self,
        _stage: JitModuleFailureStage,
    ) -> Result<(), JitModuleFailureStage> {
        Ok(())
    }

    #[cfg(test)]
    fn fail_next_module_stage_for_test(&mut self, stage: JitModuleFailureStage) {
        self.compile_fault = Some(stage);
    }

    fn invalid_loop_state(&mut self) -> JitLoopScheduleAction {
        self.mark_compromised();
        JitLoopScheduleAction::Invalid
    }

    /// Enable bounded detailed diagnostics for cached runtime-tier compilation
    /// and native exits, clearing any prior records.
    ///
    /// The low-level [`Self::compile_codeblock`] escape hatch does not enter
    /// the runtime cache and is therefore outside this diagnostic stream.
    pub fn enable_diagnostics(&mut self, limits: JitDiagnosticLimits) {
        self.diagnostics = Some(JitDiagnosticState::new(limits));
    }

    /// Disable detailed diagnostics and release their retained records.
    pub fn disable_diagnostics(&mut self) {
        self.diagnostics = None;
    }

    /// Return a clone of the current detailed diagnostic records.
    #[must_use]
    pub fn diagnostic_snapshot(&self) -> Option<JitDiagnosticSnapshot> {
        self.diagnostics.as_ref().map(JitDiagnosticState::snapshot)
    }

    /// Configure the thresholds used by the opt-in tiering loop.
    pub fn set_thresholds(&mut self, thresholds: JitThresholds) {
        self.thresholds = thresholds;
    }

    /// Return the currently configured tiering thresholds.
    #[must_use]
    pub const fn thresholds(&self) -> JitThresholds {
        self.thresholds
    }

    fn update_osr_counters(&mut self, mut update: impl FnMut(&mut JitOsrCounters)) {
        update(&mut self.stats.osr);
        if let Some(diagnostics) = &mut self.diagnostics {
            update(&mut diagnostics.osr);
        }
    }

    fn update_resource_counters(&mut self, mut update: impl FnMut(&mut JitResourceCounters)) {
        update(&mut self.stats.resources);
        if let Some(diagnostics) = &mut self.diagnostics {
            update(&mut diagnostics.resources);
        }
    }

    const fn max_retained_code_bytes(&self) -> usize {
        if self.background_isa.is_some() {
            MAX_BACKGROUND_RETAINED_CODE_BYTES
        } else {
            MAX_RETAINED_CODE_BYTES
        }
    }

    const fn max_compiler_ir_instructions(&self) -> u64 {
        if self.background_isa.is_some() {
            MAX_BACKGROUND_COMPILER_IR_INSTRUCTIONS
        } else {
            MAX_COMPILER_IR_INSTRUCTIONS
        }
    }

    fn compilation_suppression_reason(&self) -> Option<JitCompilationSuppressionReason> {
        if self.stats.resources.retained_code_bytes >= self.max_retained_code_bytes() {
            Some(JitCompilationSuppressionReason::CodeBytes)
        } else if self.stats.resources.compile_work_units >= self.max_compiler_ir_instructions() {
            Some(JitCompilationSuppressionReason::CompileWork)
        } else if self.compilation_breakers.slow_attempt {
            Some(JitCompilationSuppressionReason::SlowAttempt)
        } else if self.stats.resources.compile_time_ns >= CUMULATIVE_COMPILE_SAFETY_NS {
            Some(JitCompilationSuppressionReason::CompileTime)
        } else {
            None
        }
    }

    fn record_compilation_suppression(&mut self, reason: JitCompilationSuppressionReason) {
        self.update_resource_counters(|counters| {
            let counter = match reason {
                JitCompilationSuppressionReason::CodeBytes => &mut counters.code_bytes,
                JitCompilationSuppressionReason::CompileWork => &mut counters.compile_work,
                JitCompilationSuppressionReason::CompileTime => &mut counters.compile_time,
                JitCompilationSuppressionReason::SlowAttempt => &mut counters.slow_attempt,
            };
            *counter = counter.saturating_add(1);
        });
    }

    /// Charge the generated IR at the boundary between lowering and code
    /// generation. The attempt that crosses the budget completes. Later
    /// requests can use retained artifacts and skip new compilation.
    fn record_compiler_work(&mut self, function: &Function) {
        let instructions = function.dfg.num_insts() as u64;
        self.update_resource_counters(|counters| {
            counters.compile_work_units = counters.compile_work_units.saturating_add(instructions);
        });
    }

    /// Account the code payload and timing of a completed synchronous attempt.
    /// A payload overrun retires the module. The time safety limits close
    /// admission for later work.
    fn record_compilation_result(
        &mut self,
        code_bytes: usize,
        compile_ns: u128,
        loop_artifact: bool,
    ) -> bool {
        let retained_code_bytes = self
            .stats
            .resources
            .retained_code_bytes
            .saturating_add(code_bytes);
        let retained_loop_code_bytes = self.loop_code_bytes.saturating_add(code_bytes);
        let payload_overrun = retained_code_bytes > self.max_retained_code_bytes()
            || (loop_artifact && retained_loop_code_bytes > MAX_LOOP_CODE_BYTES);

        self.update_resource_counters(|counters| {
            counters.compile_time_ns = counters.compile_time_ns.saturating_add(compile_ns);
            if !payload_overrun {
                counters.retained_code_bytes = retained_code_bytes;
            }
        });
        self.compilation_breakers.slow_attempt |= compile_ns > COMPILE_ATTEMPT_SAFETY_NS;
        if payload_overrun {
            self.mark_resource_overrun();
            return false;
        }
        true
    }

    fn loop_compilation_breaker(&self) -> Option<JitOsrSuppressionReason> {
        if self.compilation_breakers.loop_code_bytes {
            return Some(JitOsrSuppressionReason::CodeBytes);
        }
        self.compilation_suppression_reason()
            .map(|reason| match reason {
                JitCompilationSuppressionReason::CodeBytes => JitOsrSuppressionReason::CodeBytes,
                JitCompilationSuppressionReason::CompileWork => {
                    JitOsrSuppressionReason::CompileWork
                }
                JitCompilationSuppressionReason::CompileTime
                | JitCompilationSuppressionReason::SlowAttempt => {
                    JitOsrSuppressionReason::CompileTime
                }
            })
    }

    /// The backward branches a code block runs before one of its loops gets
    /// a state.
    const fn loop_state_warmup(&self) -> u32 {
        self.thresholds.loop_backedges / LOOP_STATE_WARMUP_DIVISOR
    }

    fn new_loop_suppression_reason(&self) -> Option<JitOsrSuppressionReason> {
        self.loop_compilation_breaker().or_else(|| {
            (self.loop_regions.len() >= MAX_LOOP_REGION_STATES)
                .then_some(JitOsrSuppressionReason::RegionCapacity)
        })
    }

    /// Refuse planner work for an unseen loop key after a backend-wide bound
    /// has closed. The planner is intentionally downstream of this check so a
    /// page cannot keep paying CFG/liveness work with allocation-free misses.
    fn suppress_unseen_loop_before_planning(&mut self, key: JitCacheKey) -> bool {
        if self.loop_regions.contains_key(&key) {
            return false;
        }
        let Some(reason) = self.new_loop_suppression_reason() else {
            return false;
        };
        self.update_osr_counters(|counters| {
            counters.cache_requests = counters.cache_requests.saturating_add(1);
            counters.cache_misses = counters.cache_misses.saturating_add(1);
        });
        self.record_loop_suppression(reason);
        true
    }

    fn record_loop_suppression(&mut self, reason: JitOsrSuppressionReason) {
        self.update_osr_counters(|counters| counters.suppressions.record(reason));
        match reason {
            JitOsrSuppressionReason::RegionCapacity => {}
            JitOsrSuppressionReason::CodeBytes => {
                self.record_compilation_suppression(JitCompilationSuppressionReason::CodeBytes);
            }
            JitOsrSuppressionReason::CompileWork => {
                self.record_compilation_suppression(JitCompilationSuppressionReason::CompileWork);
            }
            JitOsrSuppressionReason::CompileTime => {
                let reason = if self.compilation_breakers.slow_attempt {
                    JitCompilationSuppressionReason::SlowAttempt
                } else {
                    JitCompilationSuppressionReason::CompileTime
                };
                self.record_compilation_suppression(reason);
            }
        }
    }

    /// Observe one exact typed loop key without compiling or invoking it.
    ///
    /// New keys are retained only while the 64-state table has capacity.
    /// Once any global circuit breaker trips, unseen keys are rejected without
    /// allocating negative entries; already-retained keys remain queryable.
    fn observe_loop_region(&mut self, key: JitCacheKey) -> LoopRegionAction {
        debug_assert!(matches!(key.entry_point, JitEntryPoint::Loop { .. }));
        self.update_osr_counters(|counters| {
            counters.cache_requests = counters.cache_requests.saturating_add(1);
        });
        match self.health {
            JitBackendHealth::Active => {}
            JitBackendHealth::Compromised | JitBackendHealth::RetiringDisabled => {
                return LoopRegionAction::Closed;
            }
            JitBackendHealth::RetiringResourceOverrun
            | JitBackendHealth::RetiringCompilationFailure => {
                self.update_osr_counters(|counters| {
                    counters.cache_misses = counters.cache_misses.saturating_add(1);
                });
                self.record_loop_suppression(JitOsrSuppressionReason::CodeBytes);
                return LoopRegionAction::Suppressed(JitOsrSuppressionReason::CodeBytes);
            }
        }

        if self.loop_regions.contains_key(&key) {
            self.update_osr_counters(|counters| {
                counters.cache_hits = counters.cache_hits.saturating_add(1);
            });
            let suppression = self.loop_compilation_breaker();
            let threshold = self.thresholds.loop_backedges.max(1);
            let mut crossed_hotness = false;
            let mut terminal_suppression = None;
            let Some(state) = self.loop_regions.get_mut(&key) else {
                return LoopRegionAction::Closed;
            };
            let action = match state.kind {
                LoopRegionStateKind::Observed => {
                    state.backedges = state.backedges.saturating_add(1);
                    match state.backedges.cmp(&threshold) {
                        std::cmp::Ordering::Equal => {
                            crossed_hotness = true;
                            if let Some(reason) = suppression {
                                terminal_suppression = Some(reason);
                                LoopRegionAction::Suppressed(reason)
                            } else {
                                LoopRegionAction::Compile
                            }
                        }
                        std::cmp::Ordering::Less => LoopRegionAction::Cold,
                        std::cmp::Ordering::Greater => LoopRegionAction::Closed,
                    }
                }
                LoopRegionStateKind::Ready
                | LoopRegionStateKind::Rejected { .. }
                | LoopRegionStateKind::Suppressed { .. } => LoopRegionAction::Closed,
            };
            if crossed_hotness {
                self.update_osr_counters(|counters| {
                    counters.hotness_crossings = counters.hotness_crossings.saturating_add(1);
                });
            }
            if let Some(reason) = terminal_suppression {
                self.loop_regions.insert(
                    key,
                    LoopRegionState {
                        kind: LoopRegionStateKind::Suppressed { reason },
                        backedges: threshold,
                    },
                );
                self.record_loop_suppression(reason);
            }
            return action;
        }

        self.update_osr_counters(|counters| {
            counters.cache_misses = counters.cache_misses.saturating_add(1);
        });
        if let Some(reason) = self.new_loop_suppression_reason() {
            self.record_loop_suppression(reason);
            return LoopRegionAction::Suppressed(reason);
        }

        // The backward branches of the warm-up count toward the hotness of
        // the first region.
        let backedges = self.loop_state_warmup().max(1);
        self.loop_regions.insert(
            key,
            LoopRegionState {
                kind: LoopRegionStateKind::Observed,
                backedges,
            },
        );
        if backedges == self.thresholds.loop_backedges.max(1) {
            self.update_osr_counters(|counters| {
                counters.hotness_crossings = counters.hotness_crossings.saturating_add(1);
            });
            LoopRegionAction::Compile
        } else {
            LoopRegionAction::Cold
        }
    }

    fn reject_loop_region(&mut self, key: JitCacheKey, reason: JitOsrRejectionReason) -> bool {
        let Some(state) = self.loop_regions.get_mut(&key) else {
            return false;
        };
        if state.kind != LoopRegionStateKind::Observed {
            return false;
        }
        state.kind = LoopRegionStateKind::Rejected { reason };
        self.update_osr_counters(|counters| counters.rejections.record(reason));
        true
    }

    /// Compile a proven loop plan into the bounded loop cache.
    fn compile_loop_region(&mut self, code: &CodeBlock, plan: &native::LoopRegionPlan) -> bool {
        let key = plan.key;
        let JitEntryPoint::Loop { header_pc, .. } = key.entry_point else {
            return false;
        };
        let hotness_threshold = self.thresholds.loop_backedges.max(1);
        if !matches!(
            self.loop_regions.get(&key),
            Some(LoopRegionState {
                kind: LoopRegionStateKind::Observed,
                backedges,
            }) if *backedges == hotness_threshold
        ) || self.loop_cache.contains_key(&key)
        {
            return false;
        }

        self.record_loop_compile_attempt();
        let started = CompileClock::start();
        let result = native::compile_loop_region(self, code, plan);
        let (_, compile_ns) = started.finish();
        match result {
            native::LoopNativeCompileResult::Compiled(compiled) => {
                let Some(exit) = plan.exits.first() else {
                    self.record_loop_compile_result(false, 0, compile_ns);
                    return self.reject_loop_region(key, JitOsrRejectionReason::Lowering);
                };
                if !self.record_loop_compile_result(true, compiled.code_bytes, compile_ns) {
                    return false;
                }
                self.loop_cache.insert(
                    key,
                    LoopCachedEntry {
                        compiled,
                        header_pc,
                        resume_pc: exit.resume_pc,
                        instruction_pcs: plan.instruction_pcs.clone().into_boxed_slice(),
                    },
                );
                let Some(state) = self.loop_regions.get_mut(&key) else {
                    return false;
                };
                state.kind = LoopRegionStateKind::Ready;
                true
            }
            native::LoopNativeCompileResult::Rejected(reason) => {
                self.record_loop_compile_result(false, 0, compile_ns);
                self.reject_loop_region(key, reason);
                false
            }
            native::LoopNativeCompileResult::ModuleFailure(stage) => {
                self.record_loop_compile_result(false, 0, compile_ns);
                self.reject_loop_region(key, JitOsrRejectionReason::CompilerFailure);
                self.mark_compilation_failure(stage);
                false
            }
        }
    }

    #[cfg(test)]
    fn compiled_loop_entry_for_test(&self, key: JitCacheKey) -> Option<LoopCachedEntry> {
        self.loop_cache.get(&key).cloned()
    }

    /// Observe one completed interpreter latch and, when its exact typed
    /// region is ready, synchronously compile or invoke it. The caller owns
    /// the post-`execute_one` boundary and must close the current frame's OSR
    /// decision for every result except [`JitLoopScheduleAction::Cold`].
    pub(crate) fn schedule_loop_backedge(
        &mut self,
        code: &CodeBlock,
        header_pc: u32,
        backedge_pc: u32,
        context: &mut Context,
    ) -> JitLoopScheduleAction {
        match self.health {
            JitBackendHealth::Active => {}
            JitBackendHealth::Compromised => return JitLoopScheduleAction::Invalid,
            JitBackendHealth::RetiringResourceOverrun
            | JitBackendHealth::RetiringCompilationFailure
            | JitBackendHealth::RetiringDisabled => {
                return JitLoopScheduleAction::Closed;
            }
        }
        if boa_gc::jit::has_active_borrows() {
            return JitLoopScheduleAction::Closed;
        }
        // Most loops of a program run a few times. A state lasts as long as
        // the backend, so only code that keeps looping gets one.
        let (_, code_backedges) = code.jit_hotness(self.id);
        if code_backedges < self.loop_state_warmup() {
            return JitLoopScheduleAction::Cold;
        }
        let budgeted = context.requires_exact_instruction_budget();
        let diagnostic = self.diagnostics.is_some();
        let i32_key = JitCacheKey::loop_region(
            code.debug_id,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::I32,
            budgeted,
            diagnostic,
        );
        let f64_key = JitCacheKey::loop_region(
            code.debug_id,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::F64,
            budgeted,
            diagnostic,
        );

        let mut new_plan = None;
        let key = if self
            .loop_plans
            .get(&i32_key)
            .is_some_and(|plan| Self::loop_live_ins_match(plan, context, true))
        {
            i32_key
        } else if let Some(plan) = self.loop_plans.get(&f64_key) {
            let all_i32 = Self::loop_live_ins_match(plan, context, true);
            if !plan.requires_f64 && all_i32 {
                if self.suppress_unseen_loop_before_planning(i32_key) {
                    return JitLoopScheduleAction::Boxed;
                }
                let Ok(plan) = native::plan_loop_region(
                    code,
                    header_pc,
                    backedge_pc,
                    JitOsrRepresentation::I32,
                    budgeted,
                    diagnostic,
                ) else {
                    return JitLoopScheduleAction::Closed;
                };
                new_plan = Some(plan);
                i32_key
            } else if Self::loop_live_ins_match(plan, context, false) {
                f64_key
            } else {
                self.record_loop_exit(JitExitKind::EntryRejected);
                return JitLoopScheduleAction::Boxed;
            }
        } else {
            if let Some(state) = self.loop_regions.get(&f64_key)
                && matches!(
                    state.kind,
                    LoopRegionStateKind::Rejected { .. } | LoopRegionStateKind::Suppressed { .. }
                )
            {
                return JitLoopScheduleAction::Boxed;
            }
            if self.suppress_unseen_loop_before_planning(f64_key) {
                return JitLoopScheduleAction::Boxed;
            }
            let f64_plan = match native::plan_loop_region(
                code,
                header_pc,
                backedge_pc,
                JitOsrRepresentation::F64,
                budgeted,
                diagnostic,
            ) {
                Ok(plan) => plan,
                Err(reason) => {
                    if !matches!(
                        self.observe_loop_region(f64_key),
                        LoopRegionAction::Suppressed(_)
                    ) {
                        self.reject_loop_region(f64_key, reason.into());
                    }
                    return JitLoopScheduleAction::Boxed;
                }
            };
            if !f64_plan.requires_f64 && Self::loop_live_ins_match(&f64_plan, context, true) {
                if self.suppress_unseen_loop_before_planning(i32_key) {
                    return JitLoopScheduleAction::Boxed;
                }
                let Ok(plan) = native::plan_loop_region(
                    code,
                    header_pc,
                    backedge_pc,
                    JitOsrRepresentation::I32,
                    budgeted,
                    diagnostic,
                ) else {
                    return JitLoopScheduleAction::Closed;
                };
                new_plan = Some(plan);
                i32_key
            } else if Self::loop_live_ins_match(&f64_plan, context, false) {
                new_plan = Some(f64_plan);
                f64_key
            } else {
                self.record_loop_exit(JitExitKind::EntryRejected);
                return JitLoopScheduleAction::Boxed;
            }
        };

        let action = self.observe_loop_region(key);
        if let Some(plan) = new_plan
            && self.loop_regions.contains_key(&key)
        {
            self.loop_plans.entry(key).or_insert(plan);
        }

        match action {
            LoopRegionAction::Cold => JitLoopScheduleAction::Cold,
            LoopRegionAction::Compile => {
                let Some(plan) = self.loop_plans.get(&key).cloned() else {
                    self.reject_loop_region(key, JitOsrRejectionReason::UnprovenValue);
                    return JitLoopScheduleAction::Closed;
                };
                if !self.compile_loop_region(code, &plan) {
                    return JitLoopScheduleAction::Closed;
                }
                self.invoke_loop_region(key, context)
            }
            LoopRegionAction::Closed if self.loop_cache.contains_key(&key) => {
                self.invoke_loop_region(key, context)
            }
            LoopRegionAction::Closed => JitLoopScheduleAction::Closed,
            LoopRegionAction::Suppressed(_) => JitLoopScheduleAction::Boxed,
        }
    }

    fn loop_live_ins_match(
        plan: &native::LoopRegionPlan,
        context: &Context,
        require_i32: bool,
    ) -> bool {
        let frame = context.vm.frame();
        plan.entry.iter().all(|entry| {
            context
                .vm
                .stack
                .get_register(frame, entry.register as usize)
                .is_some_and(|value| {
                    if require_i32 {
                        value.as_i32().is_some()
                    } else {
                        value.as_number().is_some()
                    }
                })
        })
    }

    fn invoke_loop_region(
        &mut self,
        key: JitCacheKey,
        context: &mut Context,
    ) -> JitLoopScheduleAction {
        if self.health != JitBackendHealth::Active || boa_gc::jit::has_active_borrows() {
            return JitLoopScheduleAction::Closed;
        }
        let Some(cached) = self.loop_cache.get(&key) else {
            return JitLoopScheduleAction::Closed;
        };
        let entry = cached.compiled.entry;
        let header_pc = cached.header_pc;
        self.record_loop_entry();
        context.vm.jit_exit_pending = None;
        let started = self.diagnostics.is_some().then(Instant::now);
        let status = entry(std::ptr::from_mut(context));

        let Some(validated) = self.validate_loop_exit(key, context, status) else {
            return self.invalid_loop_state();
        };
        let exit = validated.exit();
        self.record_loop_exit(exit.kind);
        if let (Some(diagnostics), Some(started)) = (&mut self.diagnostics, started) {
            diagnostics.record_exit(key.code_id, header_pc, exit, started.elapsed().as_nanos());
        }
        validated.schedule_action()
    }

    fn validate_loop_exit(
        &self,
        key: JitCacheKey,
        context: &Context,
        status: u64,
    ) -> Option<ValidatedLoopExit> {
        let cached = self.loop_cache.get(&key)?;
        if status & JIT_BREAK_BIT != 0 {
            let exit = context.vm.jit_exit_pending?;
            return (context.vm.jit_pending.is_some()
                && exit.kind == JitExitKind::Budget
                && exit.reason == JitExitReason::RuntimeLimit
                && cached.instruction_pcs.contains(&exit.pc))
            .then_some(ValidatedLoopExit::Break(exit));
        }

        let exit = JitExit::decode(status)?;
        let valid = match exit.kind {
            JitExitKind::EntryRejected => {
                matches!(
                    exit.reason,
                    JitExitReason::EntryGuard | JitExitReason::ArgumentType
                ) && exit.pc == cached.header_pc
                    && context.vm.frame().pc == cached.header_pc
            }
            JitExitKind::Continuation => {
                exit.reason == JitExitReason::LoopExit
                    && exit.pc == cached.resume_pc
                    && context.vm.frame().pc == cached.resume_pc
            }
            JitExitKind::Deopt => {
                exit.reason == JitExitReason::IntegerOverflow
                    && context.vm.frame().pc == exit.pc
                    && cached.instruction_pcs.contains(&exit.pc)
            }
            JitExitKind::Return
            | JitExitKind::Call
            | JitExitKind::Completion
            | JitExitKind::Budget => false,
        };
        valid.then_some(ValidatedLoopExit::Resume(exit))
    }

    fn record_loop_compile_attempt(&mut self) {
        self.update_osr_counters(|counters| {
            counters.compile_attempts = counters.compile_attempts.saturating_add(1);
        });
    }

    /// Account one completed native loop compile attempt and trip future-new-
    /// site circuit breakers after the unavoidable synchronous work. Failed
    /// lowering contributes time but never emitted-code bytes or compilations.
    fn record_loop_compile_result(
        &mut self,
        compiled: bool,
        code_bytes: usize,
        compile_ns: u128,
    ) -> bool {
        let retained =
            self.record_compilation_result(if compiled { code_bytes } else { 0 }, compile_ns, true);
        if compiled && retained {
            self.loop_code_bytes = self.loop_code_bytes.saturating_add(code_bytes);
            self.compilation_breakers.loop_code_bytes = self.loop_code_bytes >= MAX_LOOP_CODE_BYTES;
        }
        self.update_osr_counters(|counters| {
            if compiled && retained {
                counters.compilations = counters.compilations.saturating_add(1);
                counters.code_bytes = counters.code_bytes.saturating_add(code_bytes);
            }
            counters.compile_time_ns = counters.compile_time_ns.saturating_add(compile_ns);
        });
        retained
    }

    fn record_loop_entry(&mut self) {
        self.stats.native_entries = self.stats.native_entries.saturating_add(1);
        self.update_osr_counters(|counters| {
            counters.entries = counters.entries.saturating_add(1);
        });
    }

    fn record_loop_exit(&mut self, kind: JitExitKind) {
        if kind == JitExitKind::Deopt {
            self.stats.deopts = self.stats.deopts.saturating_add(1);
        }
        self.update_osr_counters(|counters| match kind {
            JitExitKind::EntryRejected => {
                counters.entry_rejections = counters.entry_rejections.saturating_add(1);
            }
            JitExitKind::Continuation => {
                counters.continuations = counters.continuations.saturating_add(1);
            }
            JitExitKind::Deopt => {
                counters.deopts = counters.deopts.saturating_add(1);
            }
            JitExitKind::Return
            | JitExitKind::Call
            | JitExitKind::Completion
            | JitExitKind::Budget => {}
        });
    }

    #[cfg(test)]
    fn allow_small_native_entries_for_tests(&mut self) {
        self.admission_min_straight_line_instructions = 0;
    }

    /// Record an ordinary function entry for tiering.
    pub(crate) fn record_function_entry(&mut self, code: &CodeBlock) {
        self.stats.function_entries = self.stats.function_entries.saturating_add(1);
        if matches!(
            code.jit_admission(self.id),
            crate::vm::JitAdmissionState::Denied
                | crate::vm::JitAdmissionState::DeniedLeaf
                | crate::vm::JitAdmissionState::DeniedSmall
                | crate::vm::JitAdmissionState::DeniedNoLoop
                | crate::vm::JitAdmissionState::Suppressed
        ) || self.is_function_hot(code)
        {
            return;
        }
        let was_hot = self.is_hot(code);
        code.record_jit_function_entry(self.id);
        if !was_hot && self.is_hot(code) {
            self.stats.hotness_threshold_crossings =
                self.stats.hotness_threshold_crossings.saturating_add(1);
        }
    }

    /// Select the first entry tier for a hot function and cache the decision.
    pub(crate) fn admit_function_entry(&mut self, code: &CodeBlock) -> bool {
        use crate::vm::JitAdmissionState;

        match code.jit_admission(self.id) {
            JitAdmissionState::Unknown => {}
            JitAdmissionState::AllowedBoxed => return true,
            state => return state.allows_specialization(),
        }

        let analysis = native::admission_profile(code, false);
        let (allowed, mut state, reason, profile, rejection) = match analysis {
            Ok((profile, opportunity)) if profile.backward_branches > 0 => (
                true,
                match opportunity {
                    native::LoopOpportunity::IndexedFusion => JitAdmissionState::AllowedIndexedLoop,
                    native::LoopOpportunity::Kernel => JitAdmissionState::AllowedKernelLoop,
                    native::LoopOpportunity::None => JitAdmissionState::Allowed,
                },
                JitAdmissionReason::AllowedBackwardBranch,
                profile,
                None,
            ),
            Ok((profile, _)) if profile.call_instructions > 0 => (
                true,
                JitAdmissionState::AllowedBoxed,
                JitAdmissionReason::AllowedBoxed,
                profile,
                None,
            ),
            Ok((profile, _))
                if profile.bytecode_instructions
                    >= self.admission_min_straight_line_instructions =>
            {
                (
                    true,
                    JitAdmissionState::Allowed,
                    JitAdmissionReason::AllowedStraightLineWork,
                    profile,
                    None,
                )
            }
            Ok((profile, _)) => {
                let state = if profile.call_instructions == 0 {
                    if profile.property_instructions == 0 {
                        JitAdmissionState::DeniedLeaf
                    } else {
                        JitAdmissionState::DeniedSmall
                    }
                } else {
                    JitAdmissionState::Denied
                };
                (
                    false,
                    state,
                    JitAdmissionReason::DeniedStraightLineTooSmall,
                    profile,
                    None,
                )
            }
            Err(_) => match baseline::Plan::new(code) {
                Ok(plan) => (
                    true,
                    JitAdmissionState::AllowedBoxed,
                    if plan.profile.backward_branches > 0 {
                        JitAdmissionReason::AllowedBackwardBranch
                    } else {
                        JitAdmissionReason::AllowedBoxed
                    },
                    plan.profile,
                    None,
                ),
                Err(rejection) => (
                    false,
                    JitAdmissionState::Denied,
                    JitAdmissionReason::DeniedNativeIneligible,
                    native::NativeStaticProfile::default(),
                    Some(rejection),
                ),
            },
        };
        if !allowed
            && state == JitAdmissionState::Denied
            && !Self::has_observable_loop_backedge(code)
        {
            state = JitAdmissionState::DeniedNoLoop;
        }
        if rejection
            .as_ref()
            .is_some_and(|rejection| rejection.kind == JitCompileBlockerKind::InstructionLimit)
        {
            self.update_resource_counters(|counters| {
                counters.oversized_functions = counters.oversized_functions.saturating_add(1);
            });
        }
        code.set_jit_admission(self.id, state);
        if !allowed {
            self.stats.admission_denials = self.stats.admission_denials.saturating_add(1);
        }
        if let Some(diagnostics) = &mut self.diagnostics {
            let (
                blocker,
                first_blocking_opcode,
                first_blocking_pc,
                supported_prefix_instructions,
                bytecode_instructions,
            ) = rejection.map_or(
                (
                    None,
                    None,
                    None,
                    profile.bytecode_instructions,
                    profile.bytecode_instructions,
                ),
                |rejection| {
                    (
                        Some(rejection.kind),
                        rejection
                            .first_blocking_opcode
                            .map(|opcode| format!("{opcode:?}")),
                        rejection.first_blocking_pc,
                        rejection.supported_prefix_instructions,
                        rejection.bytecode_instructions,
                    )
                },
            );
            diagnostics.record_admission(JitAdmissionRecord {
                code_id: code.debug_id,
                allowed,
                reason,
                leaf_fast_path: state == JitAdmissionState::DeniedLeaf,
                blocker,
                first_blocking_opcode,
                first_blocking_pc,
                supported_prefix_instructions,
                bytecode_instructions,
                native_backward_branches: profile.backward_branches,
                native_call_instructions: profile.call_instructions,
                native_property_instructions: profile.property_instructions,
            });
        }
        allowed
    }

    /// Compile a hot, call-free denied body without changing its ordinary
    /// function-entry admission decision.
    ///
    /// Tiny arithmetic leaves are entered only by native callers. Small
    /// property bodies may also amortize entry from an interpreter caller, so
    /// the call opcode can use the same prepared entry for `DeniedSmall`.
    /// Runtime-accounted and diagnostic variants retain the scheduler path.
    pub(crate) fn prepare_call_free_entry(&mut self, code: &CodeBlock, context: &Context) {
        if !matches!(
            code.jit_admission(self.id),
            crate::vm::JitAdmissionState::DeniedLeaf | crate::vm::JitAdmissionState::DeniedSmall
        ) || context.requires_exact_instruction_budget()
            || context.runtime_limits().loop_iteration_limit() != u64::MAX
            || self.diagnostics.is_some()
        {
            return;
        }

        if let Some(cached) = self.cached_entry(code, false, false)
            && cached.native
            && let CompiledEntry::Specialized(entry) = cached.entry
        {
            code.set_jit_leaf_entry(self.id, entry);
        }
    }

    /// Record a backward edge for tiering.
    pub(crate) fn record_loop_backedge(
        &mut self,
        code: &CodeBlock,
        header_pc: u32,
        backedge_pc: u32,
    ) -> bool {
        self.stats.loop_backedges = self.stats.loop_backedges.saturating_add(1);
        let was_hot = self.is_hot(code);
        code.record_jit_loop_backedge(self.id);
        let is_hot = self.is_hot(code);
        let crossed_hotness = !was_hot && is_hot;
        if crossed_hotness {
            self.stats.hotness_threshold_crossings =
                self.stats.hotness_threshold_crossings.saturating_add(1);
        }
        self.record_loop_site(code, header_pc, backedge_pc, crossed_hotness, false);
        is_hot
    }

    /// Count one backedge after the current frame no longer needs to mutate
    /// code-block hotness.
    pub(crate) fn record_saturated_loop_backedge(
        &mut self,
        code: &CodeBlock,
        header_pc: u32,
        backedge_pc: u32,
    ) {
        self.stats.loop_backedges = self.stats.loop_backedges.saturating_add(1);
        self.stats.saturated_loop_backedges = self.stats.saturated_loop_backedges.saturating_add(1);
        self.record_loop_site(code, header_pc, backedge_pc, false, false);
    }

    /// Count a diagnostic-only backedge in a frame whose native-entry
    /// decision was already closed before dormant interpreter dispatch.
    pub(crate) fn record_closed_loop_backedge(
        &mut self,
        code: &CodeBlock,
        header_pc: u32,
        backedge_pc: u32,
    ) {
        self.stats.loop_backedges = self.stats.loop_backedges.saturating_add(1);
        self.record_loop_site(code, header_pc, backedge_pc, false, true);
    }

    fn record_loop_site(
        &mut self,
        code: &CodeBlock,
        header_pc: u32,
        backedge_pc: u32,
        crossed_hotness: bool,
        entry_decision_closed: bool,
    ) {
        let Some(diagnostics) = &self.diagnostics else {
            return;
        };
        let record = if diagnostics.has_loop_site(code.debug_id, header_pc, backedge_pc) {
            JitLoopSiteRecord {
                code_id: code.debug_id,
                header_pc,
                backedge_pc,
                ..JitLoopSiteRecord::default()
            }
        } else {
            match baseline::Plan::new(code).and_then(|plan| {
                plan.loop_instruction_count(header_pc, backedge_pc)
                    .ok_or_else(|| {
                        native::NativeRejection::new(
                            JitCompileBlockerKind::InvalidBranchTarget,
                            None,
                            Some(backedge_pc),
                            0,
                            0,
                        )
                    })
            }) {
                Ok(region_instructions) => JitLoopSiteRecord {
                    code_id: code.debug_id,
                    header_pc,
                    backedge_pc,
                    static_osr_candidate: true,
                    region_instructions,
                    ..JitLoopSiteRecord::default()
                },
                Err(rejection) => JitLoopSiteRecord {
                    code_id: code.debug_id,
                    header_pc,
                    backedge_pc,
                    static_osr_blocker: Some(rejection.kind),
                    first_blocking_opcode: rejection
                        .first_blocking_opcode
                        .map(|opcode| format!("{opcode:?}")),
                    first_blocking_pc: rejection.first_blocking_pc,
                    region_instructions: rejection.bytecode_instructions,
                    ..JitLoopSiteRecord::default()
                },
            }
        };
        if let Some(diagnostics) = &mut self.diagnostics {
            diagnostics.record_loop_site(record, crossed_hotness, entry_decision_closed);
        }
    }

    /// Count one hot nonzero-PC frame handed to dormant interpreter dispatch.
    pub(crate) fn record_dormant_loop_frame(&mut self) {
        self.stats.dormant_loop_frames = self.stats.dormant_loop_frames.saturating_add(1);
    }

    /// Whether the current run must retain exact post-threshold loop records.
    /// Headline timing keeps diagnostics disabled and may use dormant dispatch.
    pub(crate) const fn observes_loop_backedges(&self) -> bool {
        self.diagnostics.is_some()
    }

    /// Whether an interpreter PC decrease was produced by an explicit
    /// same-frame branch to the reported target rather than exception unwind,
    /// frame replacement, or another VM transition.
    pub(crate) fn is_observed_loop_backedge(
        code: &CodeBlock,
        backedge_pc: u32,
        header_pc: u32,
    ) -> bool {
        if header_pc >= backedge_pc {
            return false;
        }
        let (instruction, _) = code.bytecode.next_instruction(backedge_pc as usize);
        match &instruction {
            Instruction::JumpTable { addresses, .. } => addresses
                .iter()
                .any(|address| address.as_u32() == header_pc),
            _ => same_frame_jump_target(&instruction) == Some(header_pc),
        }
    }

    /// Whether an opcode can explicitly branch within its current frame.
    /// Non-branch bytecodes cannot form loop backedges and need no post-op VM
    /// frame/PC inspection in the production interpreter path.
    pub(crate) const fn can_observe_loop_backedge_opcode(opcode: Opcode) -> bool {
        matches!(
            opcode,
            Opcode::Jump
                | Opcode::JumpIfTrue
                | Opcode::JumpIfFalse
                | Opcode::JumpIfNotUndefined
                | Opcode::JumpIfNullOrUndefined
                | Opcode::JumpIfNotLessThan
                | Opcode::JumpIfNotLessThanOrEqual
                | Opcode::JumpIfNotGreaterThan
                | Opcode::JumpIfNotGreaterThanOrEqual
                | Opcode::JumpIfNotEqual
                | Opcode::LogicalAnd
                | Opcode::LogicalOr
                | Opcode::Coalesce
                | Opcode::Case
                | Opcode::TemplateLookup
                | Opcode::JumpTable
        )
    }

    /// Whether any same-frame branch can make a nonzero-PC frame eligible for
    /// the existing whole-function entry by returning to PC zero.
    pub(crate) fn can_reenter_at_pc_zero(code: &CodeBlock) -> bool {
        InstructionIterator::new(&code.bytecode).any(|(pc, _, instruction)| {
            pc > 0
                && match &instruction {
                    Instruction::JumpTable { addresses, .. } => {
                        addresses.iter().any(|address| address.as_u32() == 0)
                    }
                    _ => same_frame_jump_target(&instruction) == Some(0),
                }
        })
    }

    /// Whether a branch of this frame back to PC zero would enter the
    /// whole-function entry. That needs a hot function, so a frame of a
    /// function that is not hot has nothing to wait for at PC zero.
    pub(crate) fn can_enter_from_branch_to_start(&self, code: &CodeBlock) -> bool {
        self.is_function_hot(code) && Self::can_reenter_at_pc_zero(code)
    }

    /// Whether static bytecode contains an explicit same-frame backward edge
    /// that the interpreter can report to the loop scheduler.
    pub(crate) fn has_observable_loop_backedge(code: &CodeBlock) -> bool {
        InstructionIterator::new(&code.bytecode).any(|(pc, _, instruction)| match &instruction {
            Instruction::JumpTable { addresses, .. } => addresses
                .iter()
                .any(|address| (address.as_u32() as usize) < pc),
            _ => same_frame_jump_target(&instruction).is_some_and(|target| (target as usize) < pc),
        })
    }

    /// Record a native entry that returned to the interpreter.
    pub(crate) fn record_deopt(&mut self) {
        self.stats.deopts = self.stats.deopts.saturating_add(1);
    }

    /// Whether the interpreter needs to report call sites to this backend.
    ///
    /// Call-site feedback is diagnostics-only and bounded. The generic
    /// ordinary-call continuation does not speculate on target identity.
    pub(crate) const fn observes_call_sites(&self) -> bool {
        self.diagnostics.is_some()
    }

    /// Whether the interpreter must report storage-read sites to this backend.
    ///
    /// Storage attribution is diagnostics-only. Normal JIT execution retains
    /// no per-opcode observer or storage-site state.
    pub(crate) const fn observes_storage_sites(&self) -> bool {
        self.diagnostics.is_some()
    }

    /// Preserve canonical instruction boundaries when profiling individual operations.
    pub(crate) const fn observes_interpreted_sites(&self) -> bool {
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        if self.ssa_prototype.is_some() {
            return true;
        }
        self.observes_call_sites() || self.observes_storage_sites()
    }

    /// Record one interpreted storage read without retaining page data.
    pub(crate) fn observe_storage_site(
        &mut self,
        code: &CodeBlock,
        pc: u32,
        kind: JitStorageSiteKind,
        inline_cache_hit: Option<bool>,
    ) {
        if let Some(diagnostics) = &mut self.diagnostics {
            diagnostics.record_storage_site(code.debug_id, pc, kind, inline_cache_hit);
        }
    }

    /// Observe one `Call` without changing production admission.
    ///
    /// Detailed records are bounded and source-free. They measure target
    /// stability and cached-code availability, but do not steer production
    /// compilation or continuation eligibility.
    pub(crate) fn observe_call_site(
        &mut self,
        code: &CodeBlock,
        pc: u32,
        context: &Context,
        argument_count: usize,
    ) {
        if !self.observes_call_sites() {
            return;
        }

        let function = context
            .vm
            .stack
            .calling_convention_get_function(argument_count);
        let ordinary_target = function.as_object().and_then(|object| {
            let function = object.downcast_ref::<OrdinaryFunction>()?;
            (function.codeblock().is_ordinary() && !function.codeblock().is_class_constructor())
                .then(|| function.codeblock().debug_id)
        });

        let target = if let Some(target_code_id) = ordinary_target {
            let budgeted = context.requires_exact_instruction_budget();
            let loop_metered = context.runtime_limits().loop_iteration_limit() != u64::MAX;
            let key = JitCacheKey::function_with_loop_mode(
                target_code_id,
                budgeted,
                loop_metered,
                self.diagnostics.is_some(),
            );
            let boxed = JitCacheKey {
                entry_point: JitEntryPoint::Boxed,
                ..key
            };
            let cached_native = [boxed, key]
                .iter()
                .find_map(|key| match self.cache.get(key) {
                    Some(FunctionEntryState::Ready(entry)) => Some(entry.native),
                    Some(FunctionEntryState::Compiling | FunctionEntryState::TerminalFailure)
                    | None => None,
                });
            JitCallTargetObservation::Ordinary {
                code_id: target_code_id,
                cached_native,
            }
        } else {
            JitCallTargetObservation::NonOrdinary
        };

        if let Some(diagnostics) = &mut self.diagnostics {
            diagnostics.record_call_site(code.debug_id, pc, target);
        }
    }

    /// Whether this code block has enough observed activity for compilation.
    #[must_use]
    pub(crate) fn is_hot(&self, code: &CodeBlock) -> bool {
        let (function_entries, loop_backedges) = code.jit_hotness(self.id);
        function_entries >= self.thresholds.function_entries
            || loop_backedges >= self.thresholds.loop_backedges
    }

    pub(crate) fn is_function_hot(&self, code: &CodeBlock) -> bool {
        use crate::vm::JitAdmissionState;
        let (entries, backedges) = code.jit_hotness(self.id);
        // After boxed OSR, reuse the boxed entry or enter a proven bulk loop
        // at PC zero. Other kernel candidates need a completed hot run
        // before promotion at the next function entry.
        // Backedge heat alone does not justify another scalar compilation.
        entries >= self.thresholds.function_entries
            || (self.thresholds.function_entries != u32::MAX
                && backedges >= self.thresholds.loop_backedges
                && match code.jit_admission(self.id) {
                    JitAdmissionState::AllowedIndexedLoop
                    | JitAdmissionState::ActiveIndexedScan
                    | JitAdmissionState::AllowedBoxed => true,
                    #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
                    JitAdmissionState::AllowedKernelLoop => self
                        .optimizing
                        .as_ref()
                        .is_some_and(|tier| tier.has_hot_loop(code.debug_id)),
                    _ => false,
                })
    }

    /// Return a cached entry if one exists, compiling and caching it otherwise.
    fn cached_entry(
        &mut self,
        code: &CodeBlock,
        charge_execution_checkpoints: bool,
        charge_loop_iterations: bool,
    ) -> Option<CachedEntry> {
        self.get_or_compile_entry(
            code,
            charge_execution_checkpoints,
            charge_loop_iterations,
            false,
        )
    }

    fn get_or_compile_entry(
        &mut self,
        code: &CodeBlock,
        charge_execution_checkpoints: bool,
        charge_loop_iterations: bool,
        boxed: bool,
    ) -> Option<CachedEntry> {
        self.stats.cache_requests = self.stats.cache_requests.saturating_add(1);
        let diagnostic = self.diagnostics.is_some();
        let mut cache_key = JitCacheKey::function_with_loop_mode(
            code.debug_id,
            charge_execution_checkpoints,
            charge_loop_iterations,
            diagnostic,
        );
        if boxed {
            cache_key.entry_point = JitEntryPoint::Boxed;
        }

        if let Some(state) = self.cache.get(&cache_key).copied() {
            self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
            return match state {
                FunctionEntryState::Ready(cached) if self.health == JitBackendHealth::Active => {
                    Some(cached)
                }
                FunctionEntryState::Ready(_) => None,
                FunctionEntryState::Compiling => self.finish_background_compilation(cache_key),
                FunctionEntryState::TerminalFailure => {
                    self.update_resource_counters(|counters| {
                        counters.terminal_failure_hits =
                            counters.terminal_failure_hits.saturating_add(1);
                    });
                    None
                }
            };
        }

        if self.health != JitBackendHealth::Active {
            return None;
        }

        self.stats.cache_misses = self.stats.cache_misses.saturating_add(1);
        if self.cache.len() >= MAX_FUNCTION_ENTRY_STATES {
            self.update_resource_counters(|counters| {
                counters.function_capacity = counters.function_capacity.saturating_add(1);
            });
            return None;
        }
        if let Some(reason) = self.compilation_suppression_reason() {
            self.record_compilation_suppression(reason);
            return None;
        }
        // An admitted exact key owns one terminal state before its only
        // producer runs. This makes a returned module failure non-retryable
        // without introducing another failure map.
        self.cache
            .insert(cache_key, FunctionEntryState::TerminalFailure);
        if boxed && !diagnostic && self.background_isa.is_some() {
            self.start_background_compilation(code, cache_key, charge_execution_checkpoints);
            return None;
        }
        let started = CompileClock::start();
        let result = if boxed {
            self.compile_boxed_codeblock(code, charge_execution_checkpoints)
        } else {
            self.compile_codeblock_with_kind(
                code,
                native::NativeAccounting {
                    execution_checkpoints: charge_execution_checkpoints,
                    loop_iterations: charge_loop_iterations,
                },
                diagnostic,
                code.jit_admission(self.id).allows_specialization(),
            )
        };
        let (compile_ns, compiler_cpu_ns) = started.finish();
        self.stats.compile_time_ns = self.stats.compile_time_ns.saturating_add(compile_ns);
        let (entry, native, code_bytes, native_profile, rejection) = match result {
            FunctionCompileResult::Compiled {
                entry,
                native,
                code_bytes,
                profile,
                rejection,
            } => (entry, native, code_bytes, profile, rejection),
            FunctionCompileResult::Rejected => {
                self.record_compilation_result(0, compiler_cpu_ns, false);
                return None;
            }
            FunctionCompileResult::ModuleFailure(stage) => {
                self.record_compilation_result(0, compiler_cpu_ns, false);
                self.mark_compilation_failure(stage);
                return None;
            }
        };
        self.stats.compilations = self.stats.compilations.saturating_add(1);
        if native {
            self.stats.native_compilations = self.stats.native_compilations.saturating_add(1);
        } else {
            self.stats.shim_compilations = self.stats.shim_compilations.saturating_add(1);
        }
        let cached = CachedEntry { entry, native };
        let retained = self.record_compilation_result(code_bytes, compiler_cpu_ns, false);
        if let Some(diagnostics) = &mut self.diagnostics {
            let (
                blocker,
                first_blocking_opcode,
                first_blocking_pc,
                supported_prefix_instructions,
                bytecode_instructions,
            ) = rejection.map_or(
                (
                    None,
                    None,
                    None,
                    native_profile.bytecode_instructions,
                    native_profile.bytecode_instructions,
                ),
                |rejection| {
                    (
                        Some(rejection.kind),
                        rejection
                            .first_blocking_opcode
                            .map(|opcode| format!("{opcode:?}")),
                        rejection.first_blocking_pc,
                        rejection.supported_prefix_instructions,
                        rejection.bytecode_instructions,
                    )
                },
            );
            diagnostics.record_compile(JitCompileRecord {
                code_id: code.debug_id,
                entry_pc: 0,
                budgeted: charge_execution_checkpoints,
                loop_metered: charge_loop_iterations,
                outcome: if native {
                    JitCompileOutcome::Native
                } else {
                    JitCompileOutcome::Shim
                },
                blocker,
                first_blocking_opcode,
                first_blocking_pc,
                supported_prefix_instructions: if native {
                    bytecode_instructions
                } else {
                    supported_prefix_instructions
                },
                native_instructions: if native { bytecode_instructions } else { 0 },
                native_backward_branches: if native {
                    native_profile.backward_branches
                } else {
                    0
                },
                native_call_instructions: if native {
                    native_profile.call_instructions
                } else {
                    0
                },
                native_property_instructions: if native {
                    native_profile.property_instructions
                } else {
                    0
                },
                bytecode_instructions,
                compile_ns,
                code_bytes,
            });
        }
        if !retained {
            return None;
        }
        self.cache
            .insert(cache_key, FunctionEntryState::Ready(cached));
        Some(cached)
    }

    /// Lower a function on this thread and let the compiler thread do the
    /// rest. A function that cannot be lowered keeps the terminal state that
    /// its caller gave it.
    fn start_background_compilation(
        &mut self,
        code: &CodeBlock,
        cache_key: JitCacheKey,
        budgeted: bool,
    ) {
        let clock = CompileClock::start();
        let lowered = baseline::Plan::new(code).map(|plan| plan.lower(self, code, budgeted));
        let (lowering_ns, _) = clock.finish();
        self.stats.compile_time_ns = self.stats.compile_time_ns.saturating_add(lowering_ns);
        match lowered {
            Ok(Ok(lowered)) => {
                if let Some(isa) = &self.background_isa
                    && let Some(pending) =
                        background::Pending::start(isa, lowered.function, lowered.context)
                {
                    self.compiling.insert(cache_key, pending);
                    self.cache.insert(cache_key, FunctionEntryState::Compiling);
                }
            }
            Ok(Err(stage)) => self.mark_compilation_failure(stage),
            Err(_) => {}
        }
    }

    /// Take a function over from the compiler thread. Gives `None` while that
    /// still works on it.
    fn finish_background_compilation(&mut self, cache_key: JitCacheKey) -> Option<CachedEntry> {
        if self.health != JitBackendHealth::Active {
            return None;
        }
        if !self.compiling.get(&cache_key)?.is_done() {
            return None;
        }
        let pending = self.compiling.remove(&cache_key)?;
        self.cache
            .insert(cache_key, FunctionEntryState::TerminalFailure);
        let machine_code = pending.machine_code()?;
        let clock = CompileClock::start();
        let entry = self
            .before_module_stage(JitModuleFailureStage::BoxedDefine)
            .and_then(|()| {
                machine_code
                    .define(&mut *self.module, pending.function)
                    .then_some(())
                    .ok_or(JitModuleFailureStage::BoxedDefine)
            })
            .and_then(|()| baseline::finalize(self, pending.function));
        let (installing_ns, _) = clock.finish();
        self.stats.compile_time_ns = self.stats.compile_time_ns.saturating_add(installing_ns);
        let entry = match entry {
            Ok(entry) => entry,
            Err(stage) => {
                self.mark_compilation_failure(stage);
                return None;
            }
        };
        self.stats.compilations = self.stats.compilations.saturating_add(1);
        self.stats.native_compilations = self.stats.native_compilations.saturating_add(1);
        if !self.record_compilation_result(machine_code.len(), machine_code.cpu_ns, false) {
            return None;
        }
        let cached = CachedEntry {
            entry: CompiledEntry::Boxed(entry),
            native: true,
        };
        self.cache
            .insert(cache_key, FunctionEntryState::Ready(cached));
        Some(cached)
    }

    /// Whether the compiler thread still works on the code that a hot loop of
    /// `code` would continue in. Hands it over if that has not happened.
    pub(crate) fn awaits_boxed_entry(&mut self, code: &CodeBlock, context: &Context) -> bool {
        self.background_isa.is_some()
            && self
                .get_or_compile_entry(
                    code,
                    context.requires_exact_instruction_budget(),
                    context.runtime_limits().loop_iteration_limit() != u64::MAX,
                    true,
                )
                .is_none()
            && self
                .compiling
                .keys()
                .any(|key| key.code_id == code.debug_id)
    }

    /// Invoke a cached entry for the current frame. This is the shared runtime
    /// hook used by both the explicit API and the context-owned tier.
    pub(crate) fn invoke_cached_entry(
        &mut self,
        code: &CodeBlock,
        context: &mut Context,
    ) -> Option<u64> {
        if boa_gc::jit::has_active_borrows() {
            return None;
        }
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        if let Some(status) = baseline::try_prepared_call(self, context) {
            return Some(status);
        }
        let status = self.invoke_at(code, context, 0, false);
        if status.is_none()
            && self.compilation_suppression_reason().is_some()
            && self.diagnostics.is_none()
            && !self.cache.iter().any(|(key, state)| {
                key.code_id == code.debug_id
                    && matches!(
                        state,
                        FunctionEntryState::Ready(_) | FunctionEntryState::Compiling
                    )
            })
            && !self
                .loop_cache
                .keys()
                .any(|key| key.code_id == code.debug_id)
        {
            // All compile modes share the breaker. Preserve existing artifacts
            // across budget/limit changes and close only wholly uncompiled code.
            code.set_jit_admission(self.id, crate::vm::JitAdmissionState::Suppressed);
        }
        status
    }

    pub(crate) fn invoke_boxed_loop(
        &mut self,
        code: &CodeBlock,
        context: &mut Context,
        header_pc: u32,
    ) -> Option<u64> {
        self.invoke_at(code, context, header_pc, true)
    }

    /// Enter a compiled function from its fresh callee frame. Cold, metered,
    /// or already-started frames still go through the ordinary scheduler.
    pub(crate) fn invoke_ready_callee(&mut self, context: &mut Context) -> Option<u64> {
        if self.health != JitBackendHealth::Active || boa_gc::jit::has_active_borrows() {
            return None;
        }

        let frame = context.vm.frame();
        if (frame.pc != 0
            && (frame.this_offset == 0 || frame.pc != frame.code_block.argument_prologue_end))
            || frame.jit_entry_attempted()
        {
            return None;
        }
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        if let Some(status) = baseline::try_prepared_call(self, context) {
            return Some(status);
        }
        let frame = context.vm.frame();
        let code_id = frame.code_block.debug_id;
        let start = frame.pc;
        let entry = if self.diagnostics.is_none() {
            CachedEntry {
                entry: frame.code_block.jit_ready_entry(self.id)?,
                native: true,
            }
        } else {
            let mut key = JitCacheKey::function_with_loop_mode(code_id, false, false, true);
            match frame.code_block.jit_admission(self.id) {
                state if state.allows_specialization() => {}
                crate::vm::JitAdmissionState::AllowedBoxed => {
                    key.entry_point = JitEntryPoint::Boxed;
                }
                _ => return None,
            }
            match self.cache.get(&key) {
                Some(FunctionEntryState::Ready(entry)) if entry.native => *entry,
                _ => return None,
            }
        };
        if context.requires_exact_instruction_budget()
            || context.runtime_limits().loop_iteration_limit() != u64::MAX
        {
            return None;
        }

        let frame = context.vm.frame_mut();
        if !frame.jit_entry_counted() {
            self.stats.function_entries = self.stats.function_entries.saturating_add(1);
            frame.mark_jit_entry_counted();
        }
        frame.mark_jit_entry_attempted();
        self.stats.cache_requests = self.stats.cache_requests.saturating_add(1);
        self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
        Some(self.invoke_entry(entry, code_id, context, start, false))
    }

    /// Account for an unmetered entry which the caller will invoke
    /// inside its existing native runtime scope.
    fn enter_direct_callee(&mut self, context: &mut Context) -> bool {
        let frame = context.vm.frame();
        if self.health != JitBackendHealth::Active
            || self.diagnostics.is_some()
            || (frame.pc != 0
                && (frame.this_offset == 0 || frame.pc != frame.code_block.argument_prologue_end))
            || frame.jit_entry_attempted()
            || context.requires_exact_instruction_budget()
            || context.runtime_limits().loop_iteration_limit() != u64::MAX
            || boa_gc::jit::has_active_borrows()
            || !self.enter_direct_native_call()
        {
            return false;
        }

        let frame = context.vm.frame_mut();
        if !frame.jit_entry_counted() {
            self.stats.function_entries = self.stats.function_entries.saturating_add(1);
            frame.mark_jit_entry_counted();
        }
        frame.mark_jit_entry_attempted();
        self.stats.cache_requests = self.stats.cache_requests.saturating_add(1);
        self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
        self.stats.native_entries = self.stats.native_entries.saturating_add(1);
        true
    }

    fn invoke_at(
        &mut self,
        code: &CodeBlock,
        context: &mut Context,
        pc: u32,
        osr: bool,
    ) -> Option<u64> {
        if boa_gc::jit::has_active_borrows() {
            return None;
        }
        let charge_execution_checkpoints = context.requires_exact_instruction_budget();
        let charge_loop_iterations = context.runtime_limits().loop_iteration_limit() != u64::MAX;
        // Only the boxed baseline checks for a kernel at loop headers.
        // Use it for calls and indexed reads that get hot at PC zero so
        // their first invocation can specialize inside the loop.
        let admission = code.jit_admission(self.id);
        let boxed = osr || admission == crate::vm::JitAdmissionState::AllowedBoxed;
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        let boxed = boxed
            || (admission == crate::vm::JitAdmissionState::AllowedKernelLoop
                && self.optimizing.is_some()
                && !charge_execution_checkpoints
                && !charge_loop_iterations
                && !self.observes_interpreted_sites());
        let mut cached = self.get_or_compile_entry(
            code,
            charge_execution_checkpoints,
            charge_loop_iterations,
            boxed,
        )?;
        if !cached.native && context.active_jit_backend_id == self.id {
            cached = self.get_or_compile_entry(
                code,
                charge_execution_checkpoints,
                charge_loop_iterations,
                true,
            )?;
        }
        if !osr
            && cached.native
            && !charge_execution_checkpoints
            && !charge_loop_iterations
            && self.diagnostics.is_none()
        {
            code.set_jit_ready_entry(self.id, cached.entry);
        }
        Some(self.invoke_entry(cached, code.debug_id, context, pc, osr))
    }

    /// Temporarily expose `self` as the ambient native runtime for `context`
    /// while `operation` runs with exclusive access to `context`.
    pub(crate) fn with_native_runtime<R>(
        &mut self,
        context: &mut Context,
        operation: impl FnOnce(&mut Context) -> R,
    ) -> R {
        // SAFETY: `context` and `self` are exclusively borrowed for the duration
        // of `operation`. `with_native_backend` clears the ambient slot before
        // reborrowing `self`, preventing aliasing.
        NATIVE_RUNTIME.with(|slot| {
            let runtime = (context.active_jit_backend_id == self.id).then(|| NativeRuntime {
                context: std::ptr::from_ref(context),
                backend_id: self.id,
                backend: NonNull::from(&mut *self),
            });
            let _scope = NativeRuntimeScope::replace(slot, runtime);
            operation(context)
        })
    }

    fn invoke_entry(
        &mut self,
        cached: CachedEntry,
        code_id: u64,
        context: &mut Context,
        pc: u32,
        osr: bool,
    ) -> u64 {
        debug_assert!(
            !boa_gc::jit::has_active_borrows(),
            "baseline JIT entry must be gated while GcRefCell borrows are active"
        );
        context.give_back_prepaid_instructions();
        if osr {
            self.record_loop_entry();
        } else if cached.native {
            self.stats.native_entries = self.stats.native_entries.saturating_add(1);
        }
        let started = if cached.native && self.diagnostics.is_some() {
            context.vm.jit_exit_pending = None;
            Some((
                Instant::now(),
                std::mem::take(&mut context.vm.jit_native_storage),
            ))
        } else {
            None
        };
        // SAFETY: `context` is exclusively borrowed for the duration of the
        // native call, and the backend owns the generated code pointer.
        let status = self.with_native_runtime(context, |context| match cached.entry {
            CompiledEntry::Specialized(entry) => entry(std::ptr::from_mut(context)),
            CompiledEntry::Boxed(entry) => {
                let registers = context.vm.jit_registers();
                entry(std::ptr::from_mut(context), pc, registers)
            }
        });
        self.record_scheduler_call_exit(status);
        if let Some((started, previous_storage)) = started {
            let native_storage =
                std::mem::replace(&mut context.vm.jit_native_storage, previous_storage);
            if let Some(diagnostics) = &mut self.diagnostics {
                diagnostics.record_native_storage(native_storage);
            }
            let exit = JitExit::decode(status).or_else(|| {
                if status & JIT_BREAK_BIT != 0 {
                    context.vm.jit_exit_pending.take().or(Some(JitExit {
                        kind: JitExitKind::Completion,
                        reason: JitExitReason::Unknown,
                        pc: context.vm.frame().pc,
                    }))
                } else {
                    None
                }
            });
            if let (Some(diagnostics), Some(exit)) = (&mut self.diagnostics, exit) {
                diagnostics.record_exit(code_id, pc, exit, started.elapsed().as_nanos());
            }
        }
        status
    }

    pub(crate) fn record_scheduler_call_exit(&mut self, status: u64) {
        if JitExit::has_status(status, JitExitKind::Call, JitExitReason::Scheduler) {
            self.stats.scheduler_call_exits = self.stats.scheduler_call_exits.saturating_add(1);
        }
    }

    /// Invoke a cached entry and finish it through the existing interpreter
    /// transition machinery. The context-owned tier uses
    /// [`Self::invoke_cached_entry`] directly so it can continue its one-step
    /// scheduling loop after a deopt.
    pub(crate) fn run_cached_entry(
        &mut self,
        code: &CodeBlock,
        context: &mut Context,
    ) -> CompletionRecord {
        let Some(status) = self.invoke_cached_entry(code, context) else {
            return context.run_interpreter();
        };

        if status & JIT_BREAK_BIT != 0 {
            return context
                .vm
                .jit_pending
                .take()
                .expect("a break status must have stashed a completion record");
        }

        if let Some(exit) = JitExit::decode(status)
            && matches!(exit.kind, JitExitKind::Deopt)
        {
            self.record_deopt();
        }

        // Legacy shim entries and explicit deopt entries both leave the VM at
        // an interpreter-visible program counter. The interpreter owns all
        // frame, exception, and return transitions.
        context.run_interpreter()
    }

    /// Allocate a process-unique-within-this-backend symbol name for a freshly
    /// compiled function. Prevents `DuplicateDefinition` when the same backend
    /// compiles more than one function (or the same `CodeBlock` twice).
    pub(super) fn next_fn_name(&mut self, prefix: &str) -> String {
        let id = self.next_fn_id;
        self.next_fn_id += 1;
        format!("{prefix}_{id}")
    }

    /// Compile a function `extern "C" fn(*mut Context) -> i64` whose body is a
    /// single indirect call to the given host `helper`, threading the context
    /// pointer through.
    ///
    /// This is the in-engine analogue of the spike's `compile_call_helper`, but
    /// the helper now operates on a real [`Context`]. It is the minimal proof
    /// that JIT-emitted native code can invoke `boa_engine` runtime routines —
    /// exactly how every lowered bytecode op will reach VM state in JIT-1.
    ///
    /// # Panics
    /// Panics if Cranelift codegen fails.
    #[must_use]
    #[cfg(test)]
    fn compile_ctx_thunk(
        &mut self,
        helper: extern "C" fn(*mut Context) -> i64,
    ) -> extern "C" fn(*mut Context) -> i64 {
        let ptr = self.module.target_config().pointer_type();
        let mut ctx = self.module.make_context();
        let mut fctx = FunctionBuilderContext::new();

        ctx.func.signature.params.push(AbiParam::new(ptr));
        ctx.func.signature.returns.push(AbiParam::new(types::I64));

        {
            let mut bcx = FunctionBuilder::new(&mut ctx.func, &mut fctx);
            let block = bcx.create_block();
            bcx.append_block_params_for_function_params(block);
            bcx.switch_to_block(block);
            bcx.seal_block(block);
            let ctx_arg = bcx.block_params(block)[0];

            let mut sig = self.module.make_signature();
            sig.params.push(AbiParam::new(ptr));
            sig.returns.push(AbiParam::new(types::I64));
            let sigref = bcx.import_signature(sig);

            let helper_addr = bcx.ins().iconst(ptr, helper as usize as i64);
            let call = bcx.ins().call_indirect(sigref, helper_addr, &[ctx_arg]);
            let result = bcx.inst_results(call)[0];
            bcx.ins().return_(&[result]);
            bcx.finalize();
        }

        let name = self.next_fn_name("ctx_thunk");
        let id = self
            .module
            .declare_function(&name, Linkage::Export, &ctx.func.signature)
            .expect("declare");
        self.record_compiler_work(&ctx.func);
        self.module.define_function(id, &mut ctx).expect("define");
        self.module.clear_context(&mut ctx);
        self.module.finalize_definitions().expect("finalize");

        let code = self.module.get_finalized_function(id);
        // SAFETY: the compiled function matches this signature, and `self`
        // (which owns the code) outlives the returned pointer by contract.
        unsafe { std::mem::transmute::<*const u8, extern "C" fn(*mut Context) -> i64>(code) }
    }

    /// Compile a [`CodeBlock`] using the narrow native baseline lowering when
    /// its bytecode and frame metadata satisfy the native allowlist. The
    /// complete shim bridge remains the semantics-preserving fallback for
    /// unsupported or malformed blocks.
    ///
    /// # Panics
    /// Panics if Cranelift codegen fails.
    #[must_use]
    #[cfg(test)]
    fn compile_codeblock(&mut self, code: &CodeBlock) -> extern "C" fn(*mut Context) -> u64 {
        let accounting = native::NativeAccounting {
            execution_checkpoints: false,
            loop_iterations: false,
        };
        match self.compile_codeblock_with_kind(code, accounting, false, false) {
            FunctionCompileResult::Compiled {
                entry: CompiledEntry::Specialized(entry),
                ..
            } => entry,
            FunctionCompileResult::Compiled { .. } | FunctionCompileResult::Rejected => {
                unreachable!("test-only compilation uses the specialized ABI")
            }
            FunctionCompileResult::ModuleFailure(stage) => {
                panic!("test-only compilation failed at {stage:?}")
            }
        }
    }

    fn compile_codeblock_with_kind(
        &mut self,
        code: &CodeBlock,
        accounting: native::NativeAccounting,
        instrument_storage: bool,
        boxed_fallback: bool,
    ) -> FunctionCompileResult {
        let collect_diagnostic_metadata = self.diagnostics.is_some();
        match native::compile(
            self,
            code,
            native::NativeCompileOptions {
                accounting,
                diagnostics: native::NativeDiagnostics {
                    collect_metadata: collect_diagnostic_metadata,
                    instrument_storage,
                },
            },
        ) {
            native::NativeCompileResult::Compiled {
                entry,
                profile,
                code_bytes,
            } => FunctionCompileResult::Compiled {
                entry: CompiledEntry::Specialized(entry),
                native: true,
                code_bytes,
                profile,
                rejection: None,
            },
            native::NativeCompileResult::Rejected(_) if boxed_fallback => {
                self.compile_boxed_codeblock(code, accounting.execution_checkpoints)
            }
            native::NativeCompileResult::Rejected(rejection) => {
                let (entry, code_bytes) = match self.compile_shim_codeblock(code) {
                    Ok(compiled) => compiled,
                    Err(stage) => return FunctionCompileResult::ModuleFailure(stage),
                };
                FunctionCompileResult::Compiled {
                    entry: CompiledEntry::Specialized(entry),
                    native: false,
                    code_bytes,
                    profile: native::NativeStaticProfile::default(),
                    rejection: Some(rejection),
                }
            }
            native::NativeCompileResult::ModuleFailure(stage) => {
                FunctionCompileResult::ModuleFailure(stage)
            }
        }
    }

    fn compile_boxed_codeblock(
        &mut self,
        code: &CodeBlock,
        budgeted: bool,
    ) -> FunctionCompileResult {
        let Ok(plan) = baseline::Plan::new(code) else {
            return FunctionCompileResult::Rejected;
        };
        let compiled = plan
            .lower(self, code, budgeted)
            .and_then(|lowered| lowered.compile(self));
        match compiled {
            Ok((entry, code_bytes)) => FunctionCompileResult::Compiled {
                entry: CompiledEntry::Boxed(entry),
                native: true,
                code_bytes,
                profile: plan.profile,
                rejection: None,
            },
            Err(stage) => FunctionCompileResult::ModuleFailure(stage),
        }
    }

    /// Compile a code block using the legacy shim bridge. This remains the
    /// complete-semantics fallback while the native allowlist grows.
    fn compile_shim_codeblock(
        &mut self,
        code: &CodeBlock,
    ) -> Result<(extern "C" fn(*mut Context) -> u64, usize), JitModuleFailureStage> {
        let ptr = self.module.target_config().pointer_type();

        // Walk the bytecode into (pc, opcode index, linear-next pc, jump target)
        // tuples, and map each instruction's pc to its index for jump edges.
        let bytes = code.bytecode.canonical_bytes();
        let mut ops: Vec<(usize, usize, usize, Option<u32>)> = Vec::new();
        let mut pc_to_index: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::new();
        let mut pc = 0usize;
        while pc < bytes.len() {
            let opcode = Opcode::decode(bytes[pc]);
            let (instruction, next) = code.bytecode.next_instruction(pc);
            let target = same_frame_jump_target(&instruction);
            pc_to_index.insert(pc, ops.len());
            ops.push((pc, opcode as usize, next, target));
            pc = next;
        }

        let mut cctx = self.module.make_context();
        let mut fctx = FunctionBuilderContext::new();
        cctx.func.signature.params.push(AbiParam::new(ptr));
        cctx.func.signature.returns.push(AbiParam::new(types::I64));

        {
            let mut bcx = FunctionBuilder::new(&mut cctx.func, &mut fctx);

            // The shared shim signature: extern "C" fn(*mut Context, u32) -> u64.
            let mut shim_sig = self.module.make_signature();
            shim_sig.params.push(AbiParam::new(ptr));
            shim_sig.params.push(AbiParam::new(types::I32));
            shim_sig.returns.push(AbiParam::new(types::I64));
            let shim_sigref = bcx.import_signature(shim_sig);

            let entry = bcx.create_block();
            bcx.append_block_params_for_function_params(entry);
            let op_blocks: Vec<_> = ops.iter().map(|_| bcx.create_block()).collect();
            let break_block = bcx.create_block();
            let deopt_block = bcx.create_block();
            bcx.append_block_param(deopt_block, types::I64);

            bcx.switch_to_block(entry);
            let ctx_val = bcx.block_params(entry)[0];
            if let Some(first) = op_blocks.first() {
                bcx.ins().jump(*first, &[]);
            } else {
                let zero = bcx.ins().iconst(types::I64, 0);
                bcx.ins().jump(deopt_block, &[zero.into()]);
            }

            for (i, &(op_pc, op_idx, linear_next, jump_target)) in ops.iter().enumerate() {
                bcx.switch_to_block(op_blocks[i]);

                // Bake the specific shim's address and call it directly.
                let shim_addr = JIT_OP_SHIMS[op_idx] as usize as i64;
                let shim_addr_val = bcx.ins().iconst(ptr, shim_addr);
                let pc_arg = bcx.ins().iconst(types::I32, op_pc as i64);
                let call = bcx
                    .ins()
                    .call_indirect(shim_sigref, shim_addr_val, &[ctx_val, pc_arg]);
                let status = bcx.inst_results(call)[0];

                // Break? (high bit set)
                #[allow(clippy::cast_possible_wrap)]
                let break_bit = bcx.ins().iconst(types::I64, JIT_BREAK_BIT as i64);
                let masked = bcx.ins().band(status, break_bit);
                let cont = bcx.create_block();
                bcx.ins().brif(masked, break_block, &[], cont, &[]);

                // Continue: where did `frame.pc` go?
                bcx.switch_to_block(cont);
                let fall_block = op_blocks.get(i + 1).copied();
                let lin = bcx.ins().iconst(types::I64, linear_next as i64);
                let is_linear = bcx.ins().icmp(IntCC::Equal, status, lin);

                // If this is a same-frame jump whose target is an instruction in
                // this CodeBlock, give it a native edge: pc == linear-next →
                // fall through; pc == target → branch to the target's block;
                // anything else → deopt. (Backward targets make loops run in
                // native code.) For non-jumps, only linear-next is native.
                // Carry the jump target's pc alongside its block so the branch
                // arms can use it without re-unwrapping `jump_target`.
                let target_block = jump_target.and_then(|t| {
                    pc_to_index
                        .get(&(t as usize))
                        .map(|&idx| (t, op_blocks[idx]))
                });

                match (fall_block, target_block) {
                    (Some(fall), Some((target_pc, tgt))) => {
                        let check_target = bcx.create_block();
                        bcx.ins().brif(is_linear, fall, &[], check_target, &[]);
                        bcx.switch_to_block(check_target);
                        let tpc = bcx.ins().iconst(types::I64, i64::from(target_pc));
                        let is_target = bcx.ins().icmp(IntCC::Equal, status, tpc);
                        bcx.ins()
                            .brif(is_target, tgt, &[], deopt_block, &[status.into()]);
                    }
                    (Some(fall), None) => {
                        bcx.ins()
                            .brif(is_linear, fall, &[], deopt_block, &[status.into()]);
                    }
                    (None, Some((target_pc, tgt))) => {
                        // Last instruction is a jump (e.g. a loop's trailing back-edge).
                        let tpc = bcx.ins().iconst(types::I64, i64::from(target_pc));
                        let is_target = bcx.ins().icmp(IntCC::Equal, status, tpc);
                        bcx.ins()
                            .brif(is_target, tgt, &[], deopt_block, &[status.into()]);
                    }
                    (None, None) => {
                        bcx.ins().jump(deopt_block, &[status.into()]);
                    }
                }
            }

            // break_block → return the break sentinel.
            bcx.switch_to_block(break_block);
            #[allow(clippy::cast_possible_wrap)]
            let sentinel = bcx.ins().iconst(types::I64, JIT_BREAK_BIT as i64);
            bcx.ins().return_(&[sentinel]);

            // deopt_block → return the pc-carrying status.
            bcx.switch_to_block(deopt_block);
            let status = bcx.block_params(deopt_block)[0];
            bcx.ins().return_(&[status]);

            bcx.seal_all_blocks();
            bcx.finalize();
        }

        let name = self.next_fn_name("jit_codeblock");
        self.before_module_stage(JitModuleFailureStage::ShimDeclare)?;
        let id = self
            .module
            .declare_function(&name, Linkage::Export, &cctx.func.signature)
            .map_err(|_| JitModuleFailureStage::ShimDeclare)?;
        self.before_module_stage(JitModuleFailureStage::ShimDefine)?;
        self.record_compiler_work(&cctx.func);
        self.module
            .define_function(id, &mut cctx)
            .map_err(|_| JitModuleFailureStage::ShimDefine)?;
        self.before_module_stage(JitModuleFailureStage::ShimCompiledCode)?;
        let code_bytes = cctx
            .compiled_code()
            .ok_or(JitModuleFailureStage::ShimCompiledCode)?
            .code_buffer()
            .len();
        self.module.clear_context(&mut cctx);
        self.before_module_stage(JitModuleFailureStage::ShimFinalize)?;
        self.module
            .finalize_definitions()
            .map_err(|_| JitModuleFailureStage::ShimFinalize)?;

        let code_ptr = self.module.get_finalized_function(id);
        // SAFETY: the compiled function matches this signature, and `self` owns
        // the code for as long as the returned pointer is used.
        let entry = unsafe {
            std::mem::transmute::<*const u8, extern "C" fn(*mut Context) -> u64>(code_ptr)
        };
        Ok((entry, code_bytes))
    }

    /// Compile `code` and run it against the current (already-entered) frame on
    /// `context`, returning the resulting [`CompletionRecord`].
    ///
    /// The caller must have pushed the frame for `code` (as the interpreter does
    /// before [`Context::run`]). If the JIT-compiled code deopts (hits any control
    /// flow), execution transparently continues in the interpreter from the
    /// current `frame.pc`, so the result is always correct.
    ///
    /// # Panics
    /// Panics if Cranelift codegen fails.
    #[must_use]
    pub(crate) fn run_codeblock(
        &mut self,
        code: &CodeBlock,
        context: &mut Context,
    ) -> CompletionRecord {
        self.run_cached_entry(code, context)
    }
}

impl Default for JitBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{EngineError, JsNativeErrorKind, RuntimeLimitError};
    use crate::vm::GlobalFunctionBinding;
    use crate::{JsValue, NativeFunction, js_string};

    /// A host helper that drives real VM state: it pushes a value onto the VM
    /// stack and returns a sentinel. Reaching `context.vm.stack` proves the
    /// JIT-threaded pointer is a usable, real `Context`.
    extern "C" fn probe_push(ctx: *mut Context) -> i64 {
        // SAFETY: the test passes a pointer to a live `Context` and does not
        // alias it for the duration of this call.
        let context = unsafe { &mut *ctx };
        context.vm.stack.push(JsValue::new(7i32));
        42
    }

    extern "C" fn malformed_loop_untagged(_: *mut Context) -> u64 {
        0
    }

    extern "C" fn malformed_loop_unknown_kind(_: *mut Context) -> u64 {
        JIT_EXIT_BIT | 0xff
    }

    extern "C" fn malformed_loop_unknown_reason(_: *mut Context) -> u64 {
        JIT_EXIT_BIT | (0xff << JIT_EXIT_REASON_SHIFT) | JitExitKind::Deopt as u64
    }

    extern "C" fn malformed_loop_return(context: *mut Context) -> u64 {
        malformed_loop_status(context, JitExitKind::Return, JitExitReason::Return)
    }

    extern "C" fn malformed_loop_call(context: *mut Context) -> u64 {
        malformed_loop_status(context, JitExitKind::Call, JitExitReason::Scheduler)
    }

    extern "C" fn malformed_loop_completion(context: *mut Context) -> u64 {
        malformed_loop_status(context, JitExitKind::Completion, JitExitReason::Exception)
    }

    extern "C" fn malformed_loop_budget(context: *mut Context) -> u64 {
        malformed_loop_status(context, JitExitKind::Budget, JitExitReason::RuntimeLimit)
    }

    extern "C" fn malformed_loop_entry_rejected(context: *mut Context) -> u64 {
        malformed_loop_status(context, JitExitKind::EntryRejected, JitExitReason::Unknown)
    }

    extern "C" fn malformed_loop_continuation(context: *mut Context) -> u64 {
        malformed_loop_status(context, JitExitKind::Continuation, JitExitReason::LoopExit)
    }

    extern "C" fn malformed_loop_deopt(_: *mut Context) -> u64 {
        JitExit::encode_with_reason(JitExitKind::Deopt, JitExitReason::IntegerOverflow, u32::MAX)
    }

    extern "C" fn malformed_loop_break_without_pending(_: *mut Context) -> u64 {
        JIT_BREAK_BIT
    }

    extern "C" fn malformed_loop_break_without_completion(context: *mut Context) -> u64 {
        // SAFETY: the production scheduler passes an exclusive pointer to the
        // live context for the duration of the native entry.
        let context = unsafe { &mut *context };
        context.vm.jit_exit_pending = Some(JitExit {
            kind: JitExitKind::Budget,
            reason: JitExitReason::RuntimeLimit,
            pc: context.vm.frame().pc,
        });
        JIT_BREAK_BIT
    }

    extern "C" fn malformed_loop_break_without_exit(context: *mut Context) -> u64 {
        // SAFETY: the production scheduler passes an exclusive pointer to the
        // live context for the duration of the native entry.
        let context = unsafe { &mut *context };
        context.vm.jit_pending = Some(CompletionRecord::Throw(
            crate::error::PanicError::new("synthetic malformed JIT break").into(),
        ));
        JIT_BREAK_BIT
    }

    extern "C" fn malformed_loop_break_mismatched_exit(context: *mut Context) -> u64 {
        // SAFETY: the production scheduler passes an exclusive pointer to the
        // live context for the duration of the native entry.
        let context = unsafe { &mut *context };
        context.vm.jit_pending = Some(CompletionRecord::Throw(
            crate::error::PanicError::new("synthetic malformed JIT break").into(),
        ));
        context.vm.jit_exit_pending = Some(JitExit {
            kind: JitExitKind::Budget,
            reason: JitExitReason::RuntimeLimit,
            pc: u32::MAX,
        });
        JIT_BREAK_BIT
    }

    fn malformed_loop_status(
        context: *mut Context,
        kind: JitExitKind,
        reason: JitExitReason,
    ) -> u64 {
        // SAFETY: each caller is a test native entry invoked with the
        // scheduler's exclusive pointer to a live context.
        let context = unsafe { &mut *context };
        JitExit::encode_with_reason(kind, reason, context.vm.frame().pc)
    }

    fn first_function_code(source: &str) -> boa_gc::Gc<CodeBlock> {
        let mut context = Context::default();
        let script = crate::Script::parse(crate::Source::from_bytes(source), None, &mut context)
            .expect("parse");
        let code = script.codeblock(&mut context).expect("codeblock");
        let GlobalFunctionBinding { function_index, .. } = code.global_fns[0];
        code.constant_function(function_index as usize)
    }

    fn canonical_loop(code: &CodeBlock) -> (u32, u32) {
        InstructionIterator::new(&code.bytecode)
            .find_map(|(pc, _, instruction)| match instruction {
                Instruction::Jump { address } if address.as_u32() < pc as u32 => {
                    Some((address.as_u32(), pc as u32))
                }
                _ => None,
            })
            .expect("canonical backward jump")
    }

    fn loop_key(code_id: u64, header_pc: u32) -> JitCacheKey {
        JitCacheKey::loop_region(
            code_id,
            header_pc,
            header_pc + 1,
            JitOsrRepresentation::I32,
            false,
            false,
        )
    }

    fn push_loop_test_frame(context: &mut Context, code: boa_gc::Gc<CodeBlock>) {
        let (active_runnable, environments, realm) = {
            let frame = context.vm.frame();
            (
                frame.active_runnable(),
                frame.environments.clone(),
                frame.realm.clone(),
            )
        };
        let frame = crate::vm::CallFrame::new(code, active_runnable, environments, realm);
        context
            .vm
            .push_frame_with_stack(frame, JsValue::undefined(), JsValue::undefined());
    }

    fn enable_jit_without_admission_floor(context: &mut Context) {
        context.enable_jit();
        context
            .with_jit_backend_mut(JitBackend::allow_small_native_entries_for_tests)
            .expect("JIT was enabled");
    }

    fn enable_jit_diagnostics_without_admission_floor(
        context: &mut Context,
        limits: JitDiagnosticLimits,
    ) {
        context.enable_jit_diagnostics(limits);
        context
            .with_jit_backend_mut(JitBackend::allow_small_native_entries_for_tests)
            .expect("JIT was enabled");
    }

    #[test]
    fn jit_function_entry_states_are_bounded_and_terminal() {
        let ready_code = first_function_code("function ready(value) { return value + 1; }");
        let failed_code = first_function_code("function failed(value) { return value + 2; }");
        let unseen_code = first_function_code("function unseen(value) { return value + 3; }");
        let ready = CachedEntry {
            entry: CompiledEntry::Specialized(malformed_loop_untagged),
            native: true,
        };
        let mut backend = JitBackend::new();
        backend.cache.insert(
            JitCacheKey::function(ready_code.debug_id, false, false),
            FunctionEntryState::Ready(ready),
        );
        backend.cache.insert(
            JitCacheKey::function(failed_code.debug_id, false, false),
            FunctionEntryState::TerminalFailure,
        );
        for index in 0..MAX_FUNCTION_ENTRY_STATES - 2 {
            backend.cache.insert(
                JitCacheKey::function(u64::MAX - index as u64, false, false),
                FunctionEntryState::Ready(ready),
            );
        }
        assert_eq!(backend.cache.len(), MAX_FUNCTION_ENTRY_STATES);

        let retained = backend
            .cached_entry(&ready_code, false, false)
            .expect("ready entry remains reusable at capacity");
        let expected_entry: extern "C" fn(*mut Context) -> u64 = malformed_loop_untagged;
        assert!(matches!(retained.entry, CompiledEntry::Specialized(entry)
            if std::ptr::fn_addr_eq(entry, expected_entry)
        ));
        assert!(backend.cached_entry(&failed_code, false, false).is_none());
        assert!(backend.cached_entry(&unseen_code, false, false).is_none());
        assert_eq!(backend.cache.len(), MAX_FUNCTION_ENTRY_STATES);
        assert_eq!(backend.stats().cache_hits, 2);
        assert_eq!(backend.stats().cache_misses, 1);
        assert_eq!(backend.stats().resources.terminal_failure_hits, 1);
        assert_eq!(backend.stats().resources.function_capacity, 1);
    }

    #[test]
    fn jit_admission_stops_decoding_oversized_functions_before_compilation() {
        let mut source = String::from("function oversized(value) {");
        for _ in 0..=MAX_FUNCTION_BYTECODE_INSTRUCTIONS {
            source.push_str("value = value + 1;");
        }
        source.push_str("return value; }");
        let code = first_function_code(&source);
        let mut backend = JitBackend::new();
        backend.enable_diagnostics(JitDiagnosticLimits::default());

        assert!(!backend.admit_function_entry(&code));
        assert!(!backend.admit_function_entry(&code));
        assert!(backend.cache.is_empty());
        assert_eq!(backend.stats().compilations, 0);
        assert_eq!(backend.stats().compile_time_ns, 0);
        assert_eq!(backend.stats().resources.oversized_functions, 1);
        let snapshot = backend.diagnostic_snapshot().expect("diagnostics enabled");
        let admission = snapshot
            .admission_records
            .first()
            .expect("oversized admission record");
        assert!(!admission.allowed);
        assert_eq!(admission.reason, JitAdmissionReason::DeniedNativeIneligible);
        assert_eq!(
            admission.blocker,
            Some(JitCompileBlockerKind::InstructionLimit)
        );
        assert_eq!(
            admission.bytecode_instructions,
            MAX_FUNCTION_BYTECODE_INSTRUCTIONS as u32 + 1
        );
    }

    #[test]
    fn jit_function_and_loop_capacity_reservations_coexist_in_both_fill_orders() {
        fn fill_function_states(backend: &mut JitBackend) {
            let ready = CachedEntry {
                entry: CompiledEntry::Specialized(malformed_loop_untagged),
                native: true,
            };
            for index in 0..MAX_FUNCTION_ENTRY_STATES {
                backend.cache.insert(
                    JitCacheKey::function(index as u64, index & 1 != 0, index & 2 != 0),
                    FunctionEntryState::Ready(ready),
                );
            }
        }

        fn fill_loop_states(backend: &mut JitBackend) {
            for index in 0..MAX_LOOP_REGION_STATES {
                assert_eq!(
                    backend.observe_loop_region(loop_key(index as u64, 10)),
                    LoopRegionAction::Cold
                );
            }
        }

        for functions_first in [true, false] {
            let mut backend = JitBackend::new();
            if functions_first {
                fill_function_states(&mut backend);
                fill_loop_states(&mut backend);
            } else {
                fill_loop_states(&mut backend);
                fill_function_states(&mut backend);
            }

            assert_eq!(backend.cache.len(), MAX_FUNCTION_ENTRY_STATES);
            assert_eq!(backend.loop_regions.len(), MAX_LOOP_REGION_STATES);
            assert!(
                backend
                    .loop_plans
                    .keys()
                    .all(|key| backend.loop_regions.contains_key(key))
            );
            assert!(
                backend
                    .loop_cache
                    .keys()
                    .all(|key| backend.loop_regions.contains_key(key))
            );
            assert_eq!(
                backend.observe_loop_region(loop_key(u64::MAX, 10)),
                LoopRegionAction::Suppressed(JitOsrSuppressionReason::RegionCapacity)
            );
            assert_eq!(backend.loop_regions.len(), MAX_LOOP_REGION_STATES);
        }
    }

    #[test]
    fn jit_cache_keys_keep_entry_mode_variants_distinct() {
        let mut keys = std::collections::HashSet::new();
        for budgeted in [false, true] {
            for diagnostic in [false, true] {
                for loop_metered in [false, true] {
                    assert!(keys.insert(JitCacheKey::function_with_loop_mode(
                        7,
                        budgeted,
                        loop_metered,
                        diagnostic,
                    )));
                }
                for representation in [JitOsrRepresentation::I32, JitOsrRepresentation::F64] {
                    assert!(keys.insert(JitCacheKey::loop_region(
                        7,
                        10,
                        20,
                        representation,
                        budgeted,
                        diagnostic,
                    )));
                }
            }
        }
        assert_eq!(keys.len(), 16);
    }

    #[test]
    fn jit_diagnostic_vectors_and_indices_saturate_at_the_hard_cap() {
        let mut diagnostics = JitDiagnosticState::new(JitDiagnosticLimits {
            compile_records: usize::MAX,
            admission_records: usize::MAX,
            exit_records: usize::MAX,
            call_records: usize::MAX,
            loop_records: usize::MAX,
            storage_records: usize::MAX,
        });

        for index in 0..=MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND {
            let code_id = index as u64;
            diagnostics.record_compile(JitCompileRecord {
                code_id,
                entry_pc: 0,
                budgeted: false,
                loop_metered: false,
                outcome: JitCompileOutcome::Native,
                blocker: None,
                first_blocking_opcode: None,
                first_blocking_pc: None,
                supported_prefix_instructions: 1,
                native_instructions: 1,
                native_backward_branches: 0,
                native_call_instructions: 0,
                native_property_instructions: 0,
                bytecode_instructions: 1,
                compile_ns: 1,
                code_bytes: 1,
            });
            diagnostics.record_admission(JitAdmissionRecord {
                code_id,
                allowed: true,
                reason: JitAdmissionReason::AllowedStraightLineWork,
                leaf_fast_path: false,
                blocker: None,
                first_blocking_opcode: None,
                first_blocking_pc: None,
                supported_prefix_instructions: 1,
                bytecode_instructions: 1,
                native_backward_branches: 0,
                native_call_instructions: 0,
                native_property_instructions: 0,
            });
            diagnostics.record_exit(
                code_id,
                0,
                JitExit {
                    kind: JitExitKind::Return,
                    reason: JitExitReason::Return,
                    pc: 1,
                },
                1,
            );
            diagnostics.record_call_site(code_id, 1, JitCallTargetObservation::NonOrdinary);
            diagnostics.record_loop_site(
                JitLoopSiteRecord {
                    code_id,
                    header_pc: 1,
                    backedge_pc: 2,
                    ..JitLoopSiteRecord::default()
                },
                false,
                false,
            );
            diagnostics.record_storage_site(code_id, 1, JitStorageSiteKind::Computed, None);
        }

        assert_eq!(
            diagnostics.compile_records.len(),
            MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND
        );
        assert_eq!(
            diagnostics.admission_records.len(),
            MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND
        );
        assert_eq!(
            diagnostics.exit_records.len(),
            MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND
        );
        assert_eq!(
            diagnostics.call_records.len(),
            MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND
        );
        assert_eq!(
            diagnostics.loop_records.len(),
            MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND
        );
        assert_eq!(
            diagnostics.storage_records.len(),
            MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND
        );
        assert_eq!(
            diagnostics.call_record_indices.len(),
            diagnostics.call_records.len()
        );
        assert_eq!(
            diagnostics.loop_record_indices.len(),
            diagnostics.loop_records.len()
        );
        assert_eq!(
            diagnostics.storage_record_indices.len(),
            diagnostics.storage_records.len()
        );

        let snapshot = diagnostics.snapshot();
        assert_eq!(snapshot.dropped_compile_records, 1);
        assert_eq!(snapshot.dropped_admission_records, 1);
        assert_eq!(snapshot.dropped_exit_records, 1);
        assert_eq!(snapshot.dropped_call_observations, 1);
        assert_eq!(snapshot.dropped_loop_observations, 1);
        assert_eq!(snapshot.dropped_storage_observations, 1);
        let serialized = serde_json::to_string(&snapshot).expect("serialize saturated diagnostics");
        assert!(!serialized.contains("record_indices"));
        assert!(!serialized.contains("distinctive_private_page_data"));
    }

    #[test]
    fn jit_production_emitters_remain_structurally_bounded() {
        let declare_needle = [".declare_", "function("].concat();
        let define_needle = [".define_", "function("].concat();
        let finalize_needle = [".finalize_", "definitions("].concat();
        let module_source = include_str!("mod.rs");
        let native_source = include_str!("native.rs");
        let baseline_source = include_str!("baseline.rs");

        // `mod.rs` contains one production shim emitter and one `#[cfg(test)]`
        // context-thunk seam. `native.rs` contains the governed PC-zero and
        // loop emitters. Any additional producer requires an ownership review.
        assert_eq!(module_source.matches(&declare_needle).count(), 2);
        assert_eq!(module_source.matches(&define_needle).count(), 2);
        assert_eq!(module_source.matches(&finalize_needle).count(), 2);
        assert_eq!(native_source.matches(&declare_needle).count(), 2);
        assert_eq!(native_source.matches(&define_needle).count(), 2);
        assert_eq!(native_source.matches(&finalize_needle).count(), 2);
        assert_eq!(baseline_source.matches(&declare_needle).count(), 1);
        assert_eq!(baseline_source.matches(&define_needle).count(), 1);
        assert_eq!(baseline_source.matches(&finalize_needle).count(), 1);
    }

    #[test]
    fn jit_backend_resource_thresholds_suppress_unseen_work_and_reuse_ready_entries() {
        let ready_code = first_function_code("function ready(value) { return value + 1; }");
        let unseen_code = first_function_code("function unseen(value) { return value + 2; }");
        let ready = CachedEntry {
            entry: CompiledEntry::Specialized(malformed_loop_untagged),
            native: true,
        };

        let mut bytes = JitBackend::new();
        bytes.enable_diagnostics(JitDiagnosticLimits::default());
        bytes.cache.insert(
            JitCacheKey::function(ready_code.debug_id, false, true),
            FunctionEntryState::Ready(ready),
        );
        bytes.stats.resources.retained_code_bytes = MAX_RETAINED_CODE_BYTES;
        bytes
            .diagnostics
            .as_mut()
            .expect("diagnostics")
            .resources
            .retained_code_bytes = MAX_RETAINED_CODE_BYTES;
        assert!(bytes.cached_entry(&ready_code, false, false).is_some());
        assert!(bytes.cached_entry(&unseen_code, false, false).is_none());
        assert_eq!(bytes.stats().resources.code_bytes, 1);
        assert_eq!(
            bytes.diagnostic_snapshot().expect("diagnostics").resources,
            bytes.stats().resources
        );

        let mut work = JitBackend::new();
        work.cache.insert(
            JitCacheKey::function(ready_code.debug_id, false, false),
            FunctionEntryState::Ready(ready),
        );
        // This duration can occur during ordinary tiering under load.
        assert!(work.record_compilation_result(0, 500_000_000, false));
        assert_eq!(work.compilation_suppression_reason(), None);
        work.stats.resources.compile_work_units = MAX_COMPILER_IR_INSTRUCTIONS - 3;
        let _thunk = work.compile_ctx_thunk(probe_push);
        assert_eq!(
            work.stats().resources.compile_work_units,
            MAX_COMPILER_IR_INSTRUCTIONS
        );
        assert!(work.cached_entry(&ready_code, false, false).is_some());
        assert!(work.cached_entry(&unseen_code, false, false).is_none());
        assert_eq!(work.stats().resources.compile_work, 1);

        let mut cumulative = JitBackend::new();
        cumulative.stats.resources.compile_time_ns = CUMULATIVE_COMPILE_SAFETY_NS;
        assert!(
            cumulative
                .cached_entry(&unseen_code, false, false)
                .is_none()
        );
        assert_eq!(cumulative.stats().resources.compile_time, 1);

        let mut slow = JitBackend::new();
        assert!(slow.record_compilation_result(1, COMPILE_ATTEMPT_SAFETY_NS + 1, false));
        assert!(slow.cached_entry(&unseen_code, false, false).is_none());
        assert_eq!(slow.stats().resources.slow_attempt, 1);

        let mut overrun = JitBackend::new();
        overrun.stats.resources.retained_code_bytes = MAX_RETAINED_CODE_BYTES - 1;
        assert!(!overrun.record_compilation_result(2, 1, false));
        assert!(overrun.is_retiring_for_resource_overrun());
        assert_eq!(
            overrun.stats().resources.retained_code_bytes,
            MAX_RETAINED_CODE_BYTES - 1
        );
        assert_eq!(overrun.stats().resources.payload_overrun_retirements, 1);
        assert!(overrun.cached_entry(&ready_code, false, false).is_none());
    }

    #[test]
    fn suppression_closes_only_code_without_retained_entries() {
        use crate::vm::JitAdmissionState;

        let ready = first_function_code("function add(a, b) { return a + b; }");
        let unseen = first_function_code("function sub(a, b) { return a - b; }");
        let mut backend = JitBackend::new();
        backend.allow_small_native_entries_for_tests();
        assert!(backend.cached_entry(&ready, false, false).is_some());
        backend.stats.resources.compile_work_units = MAX_COMPILER_IR_INSTRUCTIONS;
        let mut context = Context::builder().jit(false).build().expect("context");
        context.set_instruction_budget(100);

        assert!(backend.invoke_cached_entry(&ready, &mut context).is_none());
        assert_eq!(
            ready.jit_admission(backend.id()),
            JitAdmissionState::Unknown
        );
        assert!(backend.invoke_cached_entry(&unseen, &mut context).is_none());
        assert_eq!(
            unseen.jit_admission(backend.id()),
            JitAdmissionState::Suppressed,
        );
        assert_eq!(
            unseen.jit_admission(JitBackend::new().id()),
            JitAdmissionState::Unknown,
        );
    }

    /// D1 acceptance item 10: dropping a backend releases the executable code
    /// it owns. Measured through the governor's own accounting — the bytes it
    /// charged against `MAX_RETAINED_CODE_BYTES` are the bytes it reports
    /// released — rather than RSS, which is too noisy and too coarse to
    /// attribute a [`MAX_RETAINED_CODE_BYTES`] ceiling to.
    #[test]
    fn jit_backend_drop_releases_accounted_executable_code() {
        let code = first_function_code("function add(left, right) { return left + right; }");

        let (bytes_before, modules_before) = released_code_totals();

        let mut backend = JitBackend::new();
        backend.admission_min_straight_line_instructions = 0;
        assert!(
            backend.cached_entry(&code, false, false).is_some(),
            "the witness is only meaningful for a backend that emitted code"
        );
        let accounted = backend.stats().resources.retained_code_bytes;
        assert!(accounted > 0, "compilation must have charged code bytes");

        assert_eq!(
            released_code_totals(),
            (bytes_before, modules_before),
            "nothing is released while the backend is live"
        );

        drop(backend);

        assert_eq!(
            released_code_totals(),
            (bytes_before + accounted, modules_before + 1),
            "backend drop must release every accounted code byte it owned"
        );
    }

    /// The retirement path drops a module whose pages a compiled entry has
    /// already executed from. Nothing may reach into that code afterwards: the
    /// interpreter has to keep producing correct results for the very function
    /// whose native entry was just freed.
    #[test]
    fn context_owned_jit_retirement_frees_executed_code_and_keeps_interpreting() {
        let mut context = Context::default();
        crate::Script::parse(
            crate::Source::from_bytes(
                "function add(left, right) { return left + right; }
                 function mul(left, right) { return left * right; }",
            ),
            None,
            &mut context,
        )
        .expect("parse definitions")
        .evaluate(&mut context)
        .expect("define functions");

        context.enable_jit();
        context
            .with_jit_backend_mut(|backend| {
                backend.set_thresholds(JitThresholds {
                    function_entries: 1,
                    loop_backedges: u32::MAX,
                });
                backend.admission_min_straight_line_instructions = 0;
            })
            .expect("JIT backend");

        let eval = |context: &mut Context, source: &str| {
            crate::Script::parse(crate::Source::from_bytes(source), None, context)
                .expect("parse call")
                .evaluate(context)
                .expect("evaluate")
                .as_i32()
        };

        // Prime a real compiled entry and execute it, so the module that is
        // about to be freed holds pages this thread has actually run from.
        assert_eq!(eval(&mut context, "add(20, 22)"), Some(42));
        context
            .with_jit_backend_mut(|backend| {
                assert!(backend.stats().resources.retained_code_bytes > 0);
                assert!(backend.stats().compilations > 0);

                // Push the next compile over the payload ceiling. It retires the whole
                // backend, which frees `add`'s entry along with the overrun artifact.
                backend.stats.resources.retained_code_bytes = MAX_RETAINED_CODE_BYTES - 1;
            })
            .expect("JIT backend");
        let (bytes_before, modules_before) = released_code_totals();

        assert_eq!(eval(&mut context, "mul(6, 7)"), Some(42));
        assert!(!context.jit_enabled(), "overrun module must be retired");

        let (bytes_after, modules_after) = released_code_totals();
        assert_eq!(modules_after, modules_before + 1, "one module was released");
        assert_eq!(bytes_after, bytes_before + MAX_RETAINED_CODE_BYTES - 1);

        // The interpreter continues from the proven VM state, including for
        // the function whose native code no longer exists.
        for _ in 0..4 {
            assert_eq!(eval(&mut context, "add(20, 22)"), Some(42));
            assert_eq!(eval(&mut context, "mul(6, 7)"), Some(42));
        }
    }

    #[test]
    fn context_owned_jit_drops_function_payload_overrun_before_interpreter_continuation() {
        let mut context = Context::default();
        let definition = crate::Script::parse(
            crate::Source::from_bytes("function add(left, right) { return left + right; }"),
            None,
            &mut context,
        )
        .expect("parse definition");
        definition.evaluate(&mut context).expect("define function");

        context.enable_jit();
        context
            .with_jit_backend_mut(|backend| {
                backend.set_thresholds(JitThresholds {
                    function_entries: 1,
                    loop_backedges: u32::MAX,
                });
                backend.admission_min_straight_line_instructions = 0;
                backend.stats.resources.retained_code_bytes = MAX_RETAINED_CODE_BYTES - 1;
            })
            .expect("JIT backend");

        let call =
            crate::Script::parse(crate::Source::from_bytes("add(20, 22)"), None, &mut context)
                .expect("parse call");
        assert_eq!(
            call.evaluate(&mut context)
                .expect("interpreter continuation")
                .as_i32(),
            Some(42)
        );
        assert!(!context.jit_enabled(), "overrun module must be dropped");
    }

    #[test]
    fn jit_returned_module_failures_are_terminal_and_source_free() {
        let native_code = first_function_code("function add(left, right) { return left + right; }");
        for stage in [
            JitModuleFailureStage::NativeDeclare,
            JitModuleFailureStage::NativeDefine,
            JitModuleFailureStage::NativeCompiledCode,
            JitModuleFailureStage::NativeFinalize,
        ] {
            let mut backend = JitBackend::new();
            backend.fail_next_module_stage_for_test(stage);
            assert!(
                backend.cached_entry(&native_code, false, false).is_none(),
                "{stage:?}"
            );
            assert!(matches!(
                backend
                    .cache
                    .get(&JitCacheKey::function(native_code.debug_id, false, false)),
                Some(FunctionEntryState::TerminalFailure)
            ));
            assert!(backend.must_retire_before_interpreter());
            assert_eq!(backend.stats().compilation_failures, 1, "{stage:?}");
            assert_eq!(
                backend.stats().resources.compilation_failure_retirements,
                1,
                "{stage:?}"
            );
            let attempts = backend.stats().compilation_failures;
            assert!(
                backend.cached_entry(&native_code, false, false).is_none(),
                "{stage:?}"
            );
            assert_eq!(backend.stats().compilation_failures, attempts, "{stage:?}");
            assert_eq!(
                backend.stats().resources.terminal_failure_hits,
                1,
                "{stage:?}"
            );
        }

        let shim_code = first_function_code("function bitwise(value) { return value & 255; }");
        for stage in [
            JitModuleFailureStage::ShimDeclare,
            JitModuleFailureStage::ShimDefine,
            JitModuleFailureStage::ShimCompiledCode,
            JitModuleFailureStage::ShimFinalize,
        ] {
            let mut backend = JitBackend::new();
            backend.fail_next_module_stage_for_test(stage);
            assert!(
                backend.cached_entry(&shim_code, false, false).is_none(),
                "{stage:?}"
            );
            assert!(matches!(
                backend
                    .cache
                    .get(&JitCacheKey::function(shim_code.debug_id, false, false)),
                Some(FunctionEntryState::TerminalFailure)
            ));
            assert!(backend.must_retire_before_interpreter());
            assert_eq!(backend.stats().compilation_failures, 1, "{stage:?}");
        }
    }

    #[test]
    fn jit_returned_loop_module_failures_are_terminal_and_source_free() {
        let code = first_function_code(
            "function once(limit) { let total = 0; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
        );
        let (header_pc, backedge_pc) = canonical_loop(&code);
        let plan = native::plan_loop_region(
            &code,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::I32,
            false,
            false,
        )
        .expect("selected loop plan");

        for stage in [
            JitModuleFailureStage::LoopDeclare,
            JitModuleFailureStage::LoopDefine,
            JitModuleFailureStage::LoopCompiledCode,
            JitModuleFailureStage::LoopFinalize,
        ] {
            let mut backend = JitBackend::new();
            backend.set_thresholds(JitThresholds {
                function_entries: u32::MAX,
                loop_backedges: 1,
            });
            assert_eq!(
                backend.observe_loop_region(plan.key),
                LoopRegionAction::Compile,
                "{stage:?}"
            );
            backend.fail_next_module_stage_for_test(stage);
            assert!(!backend.compile_loop_region(&code, &plan), "{stage:?}");
            assert!(matches!(
                backend.loop_regions.get(&plan.key),
                Some(LoopRegionState {
                    kind: LoopRegionStateKind::Rejected {
                        reason: JitOsrRejectionReason::CompilerFailure
                    },
                    ..
                })
            ));
            assert!(backend.compiled_loop_entry_for_test(plan.key).is_none());
            assert!(backend.must_retire_before_interpreter());
            assert_eq!(backend.stats().compilation_failures, 1, "{stage:?}");
            assert_eq!(backend.stats().osr.compile_attempts, 1, "{stage:?}");
            assert_eq!(
                backend.stats().osr.rejections.compiler_failure,
                1,
                "{stage:?}"
            );
            assert!(!backend.compile_loop_region(&code, &plan), "{stage:?}");
            assert_eq!(backend.stats().osr.compile_attempts, 1, "{stage:?}");
        }
    }

    #[test]
    fn context_owned_jit_drops_returned_function_module_failure_before_interpreter() {
        let mut context = Context::default();
        crate::Script::parse(
            crate::Source::from_bytes("function add(left, right) { return left + right; }"),
            None,
            &mut context,
        )
        .expect("parse definition")
        .evaluate(&mut context)
        .expect("define function");
        context.enable_jit();
        context
            .with_jit_backend_mut(|backend| {
                backend.set_thresholds(JitThresholds {
                    function_entries: 1,
                    loop_backedges: u32::MAX,
                });
                backend.admission_min_straight_line_instructions = 0;
                backend.fail_next_module_stage_for_test(JitModuleFailureStage::NativeDefine);
            })
            .expect("JIT backend");

        let call =
            crate::Script::parse(crate::Source::from_bytes("add(20, 22)"), None, &mut context)
                .expect("parse call");
        assert_eq!(
            call.evaluate(&mut context)
                .expect("interpreter continuation")
                .as_i32(),
            Some(42)
        );
        assert!(!context.jit_enabled(), "failed module must be dropped");
        assert_eq!(
            crate::Script::parse(crate::Source::from_bytes("40 + 2"), None, &mut context)
                .expect("parse recovery")
                .evaluate(&mut context)
                .expect("interpreter recovery")
                .as_i32(),
            Some(42)
        );
    }

    #[test]
    fn context_owned_jit_drops_returned_loop_module_failure_before_interpreter() {
        let mut context = Context::default();
        crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit) { let total = 0; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
            ),
            None,
            &mut context,
        )
        .expect("parse definition")
        .evaluate(&mut context)
        .expect("define function");
        context.enable_jit();
        context
            .with_jit_backend_mut(|backend| {
                backend.set_thresholds(JitThresholds {
                    function_entries: u32::MAX,
                    loop_backedges: 1,
                });
                backend.fail_next_module_stage_for_test(JitModuleFailureStage::LoopDefine);
            })
            .expect("JIT backend");

        let call = crate::Script::parse(crate::Source::from_bytes("once(3)"), None, &mut context)
            .expect("parse call");
        assert_eq!(
            call.evaluate(&mut context)
                .expect("interpreter continuation")
                .as_i32(),
            Some(3)
        );
        assert!(!context.jit_enabled(), "failed module must be dropped");
    }

    #[test]
    fn context_owned_jit_drops_loop_payload_overrun_before_interpreter_continuation() {
        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        context
            .with_jit_backend_mut(|backend| {
                backend.loop_code_bytes = MAX_LOOP_CODE_BYTES - 1;
                backend.compilation_breakers.loop_code_bytes = false;
            })
            .expect("JIT backend");

        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum(limit) { Math.abs(limit); let total = 0; for (let i = 0; i < limit; i++) { total = total + i; } return total; } sum(4)",
            ),
            None,
            &mut context,
        )
        .expect("parse loop");
        assert_eq!(
            script
                .evaluate(&mut context)
                .expect("interpreter continuation")
                .as_i32(),
            Some(6)
        );
        assert!(!context.jit_enabled(), "overrun module must be dropped");
    }

    #[test]
    fn jit_compile_diagnostics_are_opt_in_bounded_and_source_free() {
        let native_code = first_function_code(
            "function sum(n) { let total = 0; for (let i = 0; i < n; i++) { total = total + i; } return total; }",
        );
        let unsupported_code = first_function_code(
            "function distinctive_private_source_name(left, right) { return left & right; }",
        );

        let mut disabled = JitBackend::new();
        let _ = disabled.cached_entry(&native_code, false, false);
        assert_eq!(disabled.diagnostic_snapshot(), None);

        let mut native_backend = JitBackend::new();
        native_backend.enable_diagnostics(JitDiagnosticLimits::default());
        let _ = native_backend.cached_entry(&native_code, false, false);
        let native_snapshot = native_backend
            .diagnostic_snapshot()
            .expect("diagnostics enabled");
        assert_eq!(
            native_snapshot.schema_version,
            JIT_DIAGNOSTIC_SCHEMA_VERSION
        );
        assert_eq!(native_snapshot.compile_records.len(), 1);
        assert_eq!(native_snapshot.dropped_compile_records, 0);
        let native = &native_snapshot.compile_records[0];
        assert_eq!(native.outcome, JitCompileOutcome::Native);
        assert_eq!(native.blocker, None);
        assert!(native.bytecode_instructions > 0, "record: {native:?}");
        assert_eq!(native.native_instructions, native.bytecode_instructions);
        assert!(native.native_backward_branches > 0, "record: {native:?}");
        assert_eq!(native.native_call_instructions, 0);
        assert_eq!(native.native_property_instructions, 0);
        assert_eq!(
            native.supported_prefix_instructions,
            native.bytecode_instructions
        );
        assert!(native.code_bytes > 0, "record: {native:?}");

        let mut shim_backend = JitBackend::new();
        shim_backend.enable_diagnostics(JitDiagnosticLimits::default());
        let _ = shim_backend.cached_entry(&unsupported_code, false, false);
        let shim_snapshot = shim_backend
            .diagnostic_snapshot()
            .expect("diagnostics enabled");
        let shim = &shim_snapshot.compile_records[0];
        assert_eq!(shim.outcome, JitCompileOutcome::Shim);
        assert_eq!(shim.blocker, Some(JitCompileBlockerKind::UnsupportedOpcode));
        assert_eq!(shim.first_blocking_opcode.as_deref(), Some("BitAnd"));
        assert!(shim.first_blocking_pc.is_some(), "record: {shim:?}");
        assert_eq!(shim.native_instructions, 0);
        assert_eq!(shim.native_backward_branches, 0);
        assert_eq!(shim.native_call_instructions, 0);
        assert_eq!(shim.native_property_instructions, 0);
        assert!(shim.supported_prefix_instructions < shim.bytecode_instructions);
        assert!(shim.code_bytes > 0, "record: {shim:?}");
        let serialized = serde_json::to_string(&shim_snapshot).expect("serialize diagnostics");
        assert!(
            !serialized.contains("distinctive_private_source_name"),
            "diagnostics must not contain source or function names: {serialized}"
        );
        assert!(serialized.contains("\"unsupported_opcode\""));
        assert!(serialized.contains("\"BitAnd\""));

        let mut bounded = JitBackend::new();
        bounded.enable_diagnostics(JitDiagnosticLimits {
            compile_records: 1,
            admission_records: 0,
            exit_records: 0,
            call_records: 0,
            loop_records: 0,
            storage_records: 0,
        });
        let _ = bounded.cached_entry(&native_code, false, false);
        let _ = bounded.cached_entry(&unsupported_code, false, false);
        let bounded = bounded.diagnostic_snapshot().expect("diagnostics enabled");
        assert_eq!(bounded.compile_records.len(), 1);
        assert_eq!(bounded.dropped_compile_records, 1);

        let mut hard_bounded = JitBackend::new();
        hard_bounded.enable_diagnostics(JitDiagnosticLimits {
            compile_records: usize::MAX,
            admission_records: usize::MAX,
            exit_records: usize::MAX,
            call_records: usize::MAX,
            loop_records: usize::MAX,
            storage_records: usize::MAX,
        });
        let hard_bounded = hard_bounded
            .diagnostic_snapshot()
            .expect("diagnostics enabled");
        assert_eq!(
            hard_bounded.limits,
            JitDiagnosticLimits {
                compile_records: MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND,
                admission_records: MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND,
                exit_records: MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND,
                call_records: MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND,
                loop_records: MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND,
                storage_records: MAX_JIT_DIAGNOSTIC_RECORDS_PER_KIND,
            }
        );
    }

    #[test]
    fn jit_admission_diagnostics_are_bounded_and_source_free() {
        let tiny_code = first_function_code(
            "function distinctive_private_tiny(left, right) { return left + right; }",
        );
        let loop_code = first_function_code(
            "function distinctive_private_loop(limit) { let total = 0; for (let index = 0; index < limit; index++) { total += index; } return total; }",
        );
        let unsupported_code =
            first_function_code("function* distinctive_private_blocked(value) { yield value; }");
        let call_boundary_code = first_function_code(
            "function distinctive_private_call_loop(callback, limit) { let total = 0; for (let index = 0; index < limit; index++) { total = total + callback(index); } return total; }",
        );

        let mut backend = JitBackend::new();
        backend.enable_diagnostics(JitDiagnosticLimits::default());
        assert!(!backend.admit_function_entry(&tiny_code));
        assert!(backend.admit_function_entry(&loop_code));
        assert!(!backend.admit_function_entry(&unsupported_code));
        assert!(backend.admit_function_entry(&call_boundary_code));

        let snapshot = backend.diagnostic_snapshot().expect("diagnostics enabled");
        assert_eq!(snapshot.schema_version, JIT_DIAGNOSTIC_SCHEMA_VERSION);
        assert_eq!(snapshot.admission_records.len(), 4);
        assert_eq!(snapshot.dropped_admission_records, 0);
        assert_eq!(snapshot.compile_records.len(), 0);
        assert!(snapshot.admission_records.iter().any(|record| {
            !record.allowed
                && record.reason == JitAdmissionReason::DeniedStraightLineTooSmall
                && record.leaf_fast_path
                && record.blocker.is_none()
                && record.bytecode_instructions > 0
        }));
        assert!(snapshot.admission_records.iter().any(|record| {
            record.allowed
                && record.reason == JitAdmissionReason::AllowedBackwardBranch
                && !record.leaf_fast_path
                && record.native_backward_branches > 0
        }));
        assert!(snapshot.admission_records.iter().any(|record| {
            !record.allowed
                && record.reason == JitAdmissionReason::DeniedNativeIneligible
                && record.blocker == Some(JitCompileBlockerKind::FunctionKind)
                && record.first_blocking_opcode.is_none()
                && record.first_blocking_pc.is_none()
        }));
        assert!(snapshot.admission_records.iter().any(|record| {
            record.allowed
                && record.reason == JitAdmissionReason::AllowedBackwardBranch
                && !record.leaf_fast_path
                && record.blocker.is_none()
                && record.native_backward_branches > 0
                && record.native_call_instructions > 0
        }));
        let serialized = serde_json::to_string(&snapshot).expect("serialize diagnostics");
        assert!(!serialized.contains("distinctive_private"));
        assert!(serialized.contains("\"denied_straight_line_too_small\""));
        assert!(serialized.contains("\"denied_native_ineligible\""));
        assert!(!serialized.contains("\"denied_call_boundary\""));

        let mut bounded = JitBackend::new();
        bounded.enable_diagnostics(JitDiagnosticLimits {
            compile_records: 0,
            admission_records: 1,
            exit_records: 0,
            call_records: 0,
            loop_records: 0,
            storage_records: 0,
        });
        assert!(!bounded.admit_function_entry(&tiny_code));
        assert!(bounded.admit_function_entry(&loop_code));
        let bounded = bounded.diagnostic_snapshot().expect("diagnostics enabled");
        assert_eq!(bounded.admission_records.len(), 1);
        assert_eq!(bounded.dropped_admission_records, 1);
    }

    #[test]
    fn context_owned_jit_continues_ordinary_call_without_scheduler_exit() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function increment(value) { return value + 1; } function sum(callback, limit) { let total = 0; for (let index = 0; index < limit; index++) { total = total + callback(index); } return total; } let answer = 0; for (let index = 0; index < 80; index++) { answer = sum(increment, 10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(55));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.scheduler_call_exits, 0, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.compile_records.iter().any(|record| {
            record.outcome == JitCompileOutcome::Native && record.native_call_instructions > 0
        }));
        assert!(diagnostics.admission_records.iter().any(|record| {
            record.allowed
                && record.reason == JitAdmissionReason::AllowedBackwardBranch
                && record.native_backward_branches > 0
                && record.native_call_instructions > 0
        }));
        let call = diagnostics
            .call_records
            .iter()
            .find(|record| record.ordinary_calls > 0 && record.same_ordinary_target_calls > 0)
            .expect("the warming caller's dynamic call site was retained");
        assert_eq!(call.calls, call.ordinary_calls + call.non_ordinary_calls);
        assert_eq!(
            call.ordinary_calls,
            call.first_ordinary_target_calls
                + call.same_ordinary_target_calls
                + call.changed_ordinary_target_calls
        );
        assert_eq!(call.first_ordinary_target_calls, 1);
        assert_eq!(call.changed_ordinary_target_calls, 0);
        assert_eq!(diagnostics.dropped_call_observations, 0);
        let serialized = serde_json::to_string(&diagnostics).expect("serialize diagnostics");
        assert!(!serialized.contains("increment"));
        assert!(!serialized.contains("sum"));
    }

    #[test]
    fn context_owned_jit_call_diagnostics_attribute_targets_inside_native_callers() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        // This test counts calls through the baseline diagnostics bridge.
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        context.with_jit_backend_mut(|backend| {
            backend.optimizing = None;
        });
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function hot(limit) { let total = 0; for (let index = 0; index < limit; index++) { total = total + index; } return total; } function subtract(value) { return value - 1; } function apply(callback, value) { return callback(value) & 255; } let answer = 0; for (let index = 0; index < 70; index++) { answer = hot(10); } for (let index = 0; index < 70; index++) { answer = apply(hot, 10); } answer = answer + apply(subtract, 5); answer = answer + apply(Math.max, 5); answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(54));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert_eq!(stats.scheduler_call_exits, 0, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        let call = diagnostics
            .call_records
            .iter()
            .find(|record| {
                record.same_ordinary_target_calls > 0
                    && record.changed_ordinary_target_calls > 0
                    && record.non_ordinary_calls > 0
            })
            .expect("the mixed dynamic call site was retained");
        assert_eq!(call.calls, call.ordinary_calls + call.non_ordinary_calls);
        assert_eq!(
            call.ordinary_calls,
            call.first_ordinary_target_calls
                + call.same_ordinary_target_calls
                + call.changed_ordinary_target_calls
        );
        assert_eq!(call.first_ordinary_target_calls, 1);
        assert!(call.cached_native_target_calls >= 70, "call: {call:?}");
        assert_eq!(call.cached_shim_target_calls, 0);
        assert!(diagnostics.admission_records.iter().any(|record| {
            record.code_id == call.caller_code_id
                && record.allowed
                && record.reason == JitAdmissionReason::AllowedBoxed
        }));
        assert!(
            diagnostics
                .compile_records
                .iter()
                .any(|record| record.code_id == call.caller_code_id
                    && record.outcome == JitCompileOutcome::Native),
            "the native caller must install an artifact: {diagnostics:?}"
        );
    }

    #[test]
    fn jit_call_diagnostics_are_hard_bounded() {
        let source = "function increment(value) { return value + 1; } function first(callback, value) { return callback(value); } function second(callback, value) { return callback(value); } first(increment, 1) + second(increment, 2)";

        let run = |call_records| {
            let mut context = Context::default();
            context.enable_jit_diagnostics(JitDiagnosticLimits {
                call_records,
                ..JitDiagnosticLimits::default()
            });
            let script =
                crate::Script::parse(crate::Source::from_bytes(source), None, &mut context)
                    .expect("parse");
            let result = script.evaluate(&mut context).expect("evaluate");
            assert_eq!(result.as_i32(), Some(5));
            context
                .jit_diagnostic_snapshot()
                .expect("diagnostics were enabled")
        };

        let one = run(1);
        assert_eq!(one.call_records.len(), 1);
        assert!(one.dropped_call_observations >= 1, "snapshot: {one:?}");

        let zero = run(0);
        assert_eq!(zero.call_records.len(), 0);
        assert!(zero.dropped_call_observations >= 2, "snapshot: {zero:?}");
    }

    #[test]
    fn jit_compiles_real_codeblock() {
        // Lower a real function's bytecode end-to-end. Reaching the end without
        // panicking proves the safe baseline compiler handles real opcode shapes
        // (operands, control flow, calls) — control flow simply lowers to deopt
        // edges. This does not execute the code (that needs frame setup / tiering,
        // the next step); it exercises the bytecode → Cranelift lowering.
        let mut context = Context::default();
        let src = "function add(a, b) { return a + b; }";
        let script = crate::Script::parse(crate::Source::from_bytes(src), None, &mut context)
            .expect("parse");
        let code = script.codeblock(&mut context).expect("codeblock");
        let mut backend = JitBackend::new();
        let _compiled = backend.compile_codeblock(&code);
    }

    #[test]
    fn native_admission_preserves_observed_affine_summaries_without_penalizing_misses() {
        let code = first_function_code(
            "function main() {\n\
                 let accumulator = 0;\n\
                 for (let index = 0; index < 100; index++) {\n\
                     accumulator = step(accumulator);\n\
                 }\n\
                 return accumulator;\n\
             }\n\
             function step(value) { return value + 1; }",
        );
        assert!(
            InstructionIterator::new(&code.bytecode).any(|(_, _, instruction)| {
                matches!(instruction, Instruction::PureAffineLoopIteration)
            }),
            "the bytecompiler must mark the candidate loop before JIT admission"
        );

        assert!(
            native::admission_profile(&code, false).is_ok(),
            "an unproven affine candidate must retain ordinary native lowering"
        );

        code.mark_pure_range_loop_observed();
        let rejection = native::admission_profile(&code, false)
            .expect_err("native lowering must not discard an observed affine range summary");
        assert_eq!(rejection.kind, JitCompileBlockerKind::UnsupportedOpcode);
        assert_eq!(
            rejection.first_blocking_opcode,
            Some(Opcode::PureAffineLoopIteration)
        );
    }

    #[test]
    fn native_admission_preserves_observed_property_write_summaries_without_penalizing_misses() {
        let code = first_function_code(
            "function main() {\n\
                 for (let index = 0; index < 100; index++) {\n\
                     target.x = index;\n\
                     target.y = index + 1;\n\
                 }\n\
                 return target.x + target.y;\n\
             }\n\
             const target = { x: 0, y: 0 };",
        );
        assert!(
            InstructionIterator::new(&code.bytecode).any(|(_, _, instruction)| {
                matches!(instruction, Instruction::PurePropertyWriteLoopIteration)
            }),
            "the bytecompiler must mark the property-write candidate before JIT admission"
        );
        assert!(
            native::admission_profile(&code, false).is_ok(),
            "an unproven property-write candidate must retain ordinary native lowering"
        );

        code.mark_pure_range_loop_observed();
        let rejection = native::admission_profile(&code, false)
            .expect_err("native lowering must not discard an observed property-write summary");
        assert_eq!(rejection.kind, JitCompileBlockerKind::UnsupportedOpcode);
        assert_eq!(
            rejection.first_blocking_opcode,
            Some(Opcode::PurePropertyWriteLoopIteration)
        );
    }

    #[test]
    fn native_admission_preserves_observed_method_summaries_without_penalizing_misses() {
        let code = first_function_code(
            "class Counter {\n\
                 constructor() { this.value = 0; }\n\
                 increment(amount) {\n\
                     this.value = this.value + amount;\n\
                     return this.value;\n\
                 }\n\
             }\n\
             const counter = new Counter();\n\
             function main() {\n\
                 let last = 0;\n\
                 for (let index = 0; index < 100; index++) {\n\
                     last = counter.increment(1);\n\
                 }\n\
                 return last;\n\
             }",
        );
        assert!(
            InstructionIterator::new(&code.bytecode).any(|(_, _, instruction)| {
                matches!(instruction, Instruction::PureMethodLoopIteration)
            }),
            "the bytecompiler must mark the method candidate before JIT admission"
        );
        assert!(
            native::admission_profile(&code, false).is_ok(),
            "an unproven method candidate must retain ordinary native lowering"
        );

        code.mark_pure_range_loop_observed();
        let rejection = native::admission_profile(&code, false)
            .expect_err("native lowering must not discard an observed method range summary");
        assert_eq!(rejection.kind, JitCompileBlockerKind::UnsupportedOpcode);
        assert_eq!(
            rejection.first_blocking_opcode,
            Some(Opcode::PureMethodLoopIteration)
        );
    }

    #[test]
    fn native_admission_preserves_observed_global_affine_summaries() {
        let code = first_function_code(
            "var counter = 0; const N = 100;\n\
             function main() {\n\
                 for (let index = 0; index < N; index++) { bump(); }\n\
                 return counter;\n\
             }\n\
             function bump() { counter = counter + 1; }",
        );
        assert!(
            InstructionIterator::new(&code.bytecode).any(|(_, _, instruction)| {
                matches!(instruction, Instruction::PureGlobalAffineLoopIteration)
            }),
            "the bytecompiler must mark the global-affine candidate before JIT admission"
        );
        let rejection = native::admission_profile(&code, false)
            .expect_err("discarded call results are not part of native lowering");
        assert_eq!(rejection.kind, JitCompileBlockerKind::UnsupportedOpcode);
        assert_eq!(rejection.first_blocking_opcode, Some(Opcode::Pop));

        code.mark_pure_range_loop_observed();
        let rejection = native::admission_profile(&code, false)
            .expect_err("native lowering must not discard an observed global-affine summary");
        assert_eq!(rejection.kind, JitCompileBlockerKind::UnsupportedOpcode);
        assert_eq!(
            rejection.first_blocking_opcode,
            Some(Opcode::PureGlobalAffineLoopIteration)
        );
    }

    #[test]
    fn native_admission_preserves_observed_indexed_reader_summaries() {
        let code = first_function_code(
            "const N = 100;\n\
             const o1 = { x: 1 }; const o2 = { a: 0, x: 2 };\n\
             const o3 = { x: 3, b: 0 }; const o4 = { c: 0, x: 4 };\n\
             const values = [o1, o2, o3, o4];\n\
             function main() {\n\
                 let sum = 0;\n\
                 for (let index = 0; index < N; index++) {\n\
                     sum += read(values[index & 3]);\n\
                 }\n\
                 return sum;\n\
             }\n\
             function read(value) { return value.x; }",
        );
        assert!(
            InstructionIterator::new(&code.bytecode).any(|(_, _, instruction)| {
                matches!(instruction, Instruction::PureIndexedReaderLoopIteration)
            }),
            "the bytecompiler must mark the indexed-reader candidate before JIT admission"
        );
        let rejection = native::admission_profile(&code, false)
            .expect_err("bitwise index selection is not part of native lowering");
        assert_eq!(rejection.kind, JitCompileBlockerKind::UnsupportedOpcode);
        assert_eq!(rejection.first_blocking_opcode, Some(Opcode::BitAnd));

        code.mark_pure_range_loop_observed();
        let rejection = native::admission_profile(&code, false)
            .expect_err("native lowering must not discard an observed indexed-reader summary");
        assert_eq!(rejection.kind, JitCompileBlockerKind::UnsupportedOpcode);
        assert_eq!(
            rejection.first_blocking_opcode,
            Some(Opcode::PureIndexedReaderLoopIteration)
        );
    }

    #[test]
    fn native_admission_preserves_observed_closure_affine_summaries() {
        let code = first_function_code(
            "const N = 100;\n\
             function main() {\n\
                 let accumulator = 0;\n\
                 for (let index = 0; index < N; index++) {\n\
                     accumulator = (accumulator + add(index)) | 0;\n\
                 }\n\
                 return accumulator;\n\
             }\n\
             function makeAdder(base) {\n\
                 let shift = 0;\n\
                 return function(value) {\n\
                     shift = shift + 1;\n\
                     return value + base + shift;\n\
                 };\n\
             }\n\
             const add = makeAdder(7);",
        );
        assert!(
            InstructionIterator::new(&code.bytecode).any(|(_, _, instruction)| {
                matches!(instruction, Instruction::PureClosureAffineLoopIteration)
            }),
            "the bytecompiler must mark the captured-affine candidate before JIT admission"
        );
        assert!(
            native::admission_profile(&code, false).is_ok(),
            "an unproven captured-affine candidate must retain ordinary native lowering"
        );

        code.mark_pure_range_loop_observed();
        let rejection = native::admission_profile(&code, false)
            .expect_err("native lowering must not discard an observed closure range summary");
        assert_eq!(rejection.kind, JitCompileBlockerKind::UnsupportedOpcode);
        assert_eq!(
            rejection.first_blocking_opcode,
            Some(Opcode::PureClosureAffineLoopIteration)
        );
    }

    #[test]
    fn native_admission_preserves_observed_numeric_summaries() {
        let code = first_function_code(
            "const N = 100;\n\
             function main() {\n\
                 let accumulator = 0;\n\
                 for (let index = 0; index < N; index++) {\n\
                     accumulator = (accumulator + index) | 0;\n\
                     accumulator = (accumulator * 3) | 0;\n\
                     accumulator = (accumulator - 7) | 0;\n\
                 }\n\
                 return accumulator;\n\
             }",
        );
        assert!(
            InstructionIterator::new(&code.bytecode).any(|(_, _, instruction)| {
                matches!(instruction, Instruction::PureNumericLoopIteration)
            }),
            "the bytecompiler must mark the numeric candidate before JIT admission"
        );
        assert!(
            native::admission_profile(&code, false).is_ok(),
            "a numeric candidate must retain ordinary native lowering"
        );

        code.mark_pure_range_loop_observed();
        let rejection = native::admission_profile(&code, false)
            .expect_err("native lowering must not discard an observed numeric summary");
        assert_eq!(rejection.kind, JitCompileBlockerKind::UnsupportedOpcode);
        assert_eq!(
            rejection.first_blocking_opcode,
            Some(Opcode::PureNumericLoopIteration)
        );
    }

    #[test]
    fn jit_executes_script_matches_interpreter() {
        // End-to-end: run a real script through the JIT trampoline and confirm
        // the result matches the interpreter exactly. The JIT runs native code
        // for the prologue, deopts on the first control flow (the `add` call),
        // and the interpreter finishes — so this exercises the compiled code,
        // the break/deopt status protocol, and the trampoline's interpreter
        // hand-off, all producing the correct value.
        let src = "function add(a, b) { return a + b; } let r = add(2, 3) + 10; r";

        let mut c1 = Context::default();
        let s1 =
            crate::Script::parse(crate::Source::from_bytes(src), None, &mut c1).expect("parse");
        let interp = s1.evaluate(&mut c1).expect("interpret");

        let mut c2 = Context::default();
        let s2 =
            crate::Script::parse(crate::Source::from_bytes(src), None, &mut c2).expect("parse");
        let mut backend = JitBackend::new();
        let jit = s2.evaluate_jit(&mut c2, &mut backend).expect("jit");

        assert_eq!(jit.as_i32(), Some(15));
        assert_eq!(interp.as_i32(), jit.as_i32());
    }

    #[test]
    fn jit_backend_can_be_reused_across_compilations() {
        // Regression: `compile_codeblock` previously declared every emitted
        // function with the fixed name "jit_codeblock". Because
        // `JITModule::declare_function` dedups by name, the second compilation
        // on the same backend panicked in `define_function` with
        // `DuplicateDefinition`. A backend must compile many scripts.
        let mut backend = JitBackend::new();

        let mut c1 = Context::default();
        let s1 =
            crate::Script::parse(crate::Source::from_bytes("1 + 1"), None, &mut c1).expect("parse");
        let r1 = s1.evaluate_jit(&mut c1, &mut backend).expect("jit #1");
        assert_eq!(r1.as_i32(), Some(2));

        let mut c2 = Context::default();
        let s2 = crate::Script::parse(crate::Source::from_bytes("20 + 22"), None, &mut c2)
            .expect("parse");
        let r2 = s2
            .evaluate_jit(&mut c2, &mut backend)
            .expect("jit #2 (must not panic)");
        assert_eq!(r2.as_i32(), Some(42));
    }

    #[test]
    fn jit_backend_caches_codeblock_entries() {
        let mut context = Context::default();
        let script = crate::Script::parse(crate::Source::from_bytes("1 + 1"), None, &mut context)
            .expect("parse");
        let mut backend = JitBackend::new();

        assert_eq!(
            script
                .evaluate_jit(&mut context, &mut backend)
                .unwrap()
                .as_i32(),
            Some(2)
        );
        assert_eq!(
            script
                .evaluate_jit(&mut context, &mut backend)
                .unwrap()
                .as_i32(),
            Some(2)
        );

        let stats = backend.stats();
        assert_eq!(stats.cache_requests, 2);
        assert_eq!(stats.cache_misses, 1);
        assert_eq!(stats.cache_hits, 1);
        assert_eq!(stats.compilations, 1);
        assert_eq!(stats.native_entries, 2);
    }

    #[test]
    fn context_owned_jit_prepares_tiny_hot_function_for_native_callers() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function add(a, b) { return a + b; } let total = 0; for (let i = 0; i < 80; i++) { total = add(total, i); } total",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(3160));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.function_entries >= 2, "stats: {stats:?}");
        assert_eq!(stats.admission_denials, 1, "stats: {stats:?}");
        assert_eq!(stats.compilations, 1, "stats: {stats:?}");
        assert_eq!(stats.native_compilations, 1, "stats: {stats:?}");
        assert_eq!(stats.native_entries, 0, "stats: {stats:?}");
    }

    #[test]
    fn native_caller_enters_prepared_tiny_leaf_without_interpreter_dispatch() {
        let mut context = Context::default();
        context.enable_jit();
        #[cfg(all(target_pointer_width = "64", not(feature = "jsvalue-enum")))]
        context.with_jit_backend_mut(|backend| {
            backend.optimizing = None;
        });
        // The leaf is deliberately outside the VM's affine proof. This keeps
        // the canonical call loop eligible for ordinary native lowering.
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function leaf(value) { return (value + 1) | 0; } function hot(limit) { let total = 0; for (let index = 0; index < limit; index++) { total = leaf(total); } return total; } let answer = 0; for (let index = 0; index < 80; index++) { answer = hot(10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(10));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 2, "stats: {stats:?}");
        assert!(stats.native_leaf_entries > 0, "stats: {stats:?}");
        assert_eq!(stats.scheduler_call_exits, 0, "stats: {stats:?}");

        let native_leaf_entries = stats.native_leaf_entries;
        context.set_instruction_budget(10_000);
        assert_eq!(
            context
                .eval(crate::Source::from_bytes("hot(10)"))
                .expect("evaluate budgeted call")
                .as_i32(),
            Some(10)
        );
        assert_eq!(
            context
                .jit_stats()
                .expect("JIT was enabled")
                .native_leaf_entries,
            native_leaf_entries,
            "an unmetered prepared entry must not run under an instruction budget"
        );

        context.clear_instruction_budget();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        assert_eq!(
            context
                .eval(crate::Source::from_bytes("hot(10)"))
                .expect("evaluate diagnostic call")
                .as_i32(),
            Some(10)
        );
        assert_eq!(
            context
                .jit_stats()
                .expect("JIT was enabled")
                .native_leaf_entries,
            native_leaf_entries,
            "an uninstrumented prepared entry must not run under diagnostics"
        );
    }

    #[test]
    fn caller_enters_prepared_small_property_reader_without_binding_deopt() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                // Keep this loop deliberately outside the pure range reducer:
                // the test owns the prepared leaf-call path, while the
                // canonical `total += read(object)` shape now completes
                // without needing native compilation at all.
                "function read(object) { return (object.x + object.y + object.z) | 0; } let object = { x: 1, y: 2, z: 3 }; function main() { let total = 0; for (let index = 0; index < 100; index++) { total = (total + read(object)) | 0; } return total; } main()",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(600));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_leaf_entries > 0, "stats: {stats:?}");
        assert_eq!(stats.scheduler_call_exits, 0, "stats: {stats:?}");

        let initial_deopts = stats.deopts;
        assert_eq!(
            context
                .eval(crate::Source::from_bytes("main()"))
                .expect("evaluate warm property reader")
                .as_i32(),
            Some(600)
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(
            stats.deopts, initial_deopts,
            "a global object passed as an argument must stay boxed: {stats:?}"
        );

        boa_gc::force_collect();
        assert_eq!(
            context
                .eval(crate::Source::from_bytes(
                    "object = { x: 4, y: 5, z: 6 }; main()",
                ))
                .expect("evaluate replaced property reader argument")
                .as_i32(),
            Some(1_500)
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(
            stats.deopts, initial_deopts,
            "a replacement object with the cached shape must stay native: {stats:?}"
        );
        context
            .eval(crate::Source::from_bytes("object = { x: 1, y: 2, z: 3 }"))
            .expect("restore property reader argument");

        let native_leaf_entries = stats.native_leaf_entries;
        context.set_instruction_budget(100_000);
        assert_eq!(
            context
                .eval(crate::Source::from_bytes("main()"))
                .expect("evaluate budgeted property reader")
                .as_i32(),
            Some(600)
        );
        assert_eq!(
            context
                .jit_stats()
                .expect("JIT was enabled")
                .native_leaf_entries,
            native_leaf_entries,
            "the unmetered property entry must not run under an instruction budget"
        );
    }

    #[test]
    fn context_owned_jit_bulk_reduces_pure_property_reader_calls() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function rangeRead(object) { return object.x + object.y + object.z; } let rangeObject = { x: 1, y: 2, z: 3 }; function rangeMain() { let total = 0; for (let index = 0; index < 100; index++) { total += rangeRead(rangeObject); } return total; } let rangeWarm = 0; for (let warmup = 0; warmup < 80; warmup++) { rangeWarm = rangeMain(); } rangeWarm",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        assert_eq!(
            script.evaluate(&mut context).expect("evaluate").as_i32(),
            Some(600)
        );
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(
            diagnostics.native_storage.pure_reader_range_hits > 0,
            "diagnostics: {diagnostics:?}"
        );
        assert_eq!(
            diagnostics.native_storage.pure_reader_calls_elided,
            diagnostics.native_storage.pure_reader_range_hits * 100,
            "each successful range must represent all source calls: {diagnostics:?}"
        );

        boa_gc::force_collect();
        assert_eq!(
            context
                .eval(crate::Source::from_bytes(
                    "rangeObject = { x: 4, y: 5, z: 6 }; rangeMain()",
                ))
                .expect("evaluate replacement after GC")
                .as_i32(),
            Some(1_500)
        );
    }

    #[test]
    fn context_owned_jit_pure_reader_rejects_effects_accessors_and_overflow() {
        let mut context = Context::default();
        context.enable_jit();
        context
            .eval(crate::Source::from_bytes(
                "function guardedRead(object) { return object.x + object.y + object.z; } let guardedObject = { x: 1, y: 2, z: 3 }; function guardedMain() { let total = 0; for (let index = 0; index < 100; index++) { total += guardedRead(guardedObject); } return total; } for (let warmup = 0; warmup < 80; warmup++) { guardedMain(); }",
            ))
            .expect("warm pure reader");

        assert_eq!(
            context
                .eval(crate::Source::from_bytes(
                    "let callEffects = 0; guardedRead = function (object) { callEffects++; return object.x + object.y + object.z; }; let callResult = guardedMain(); callResult === 600 && callEffects === 100",
                ))
                .expect("effectful replacement")
                .as_boolean(),
            Some(true),
            "an effectful replacement function must execute every source call"
        );

        assert_eq!(
            context
                .eval(crate::Source::from_bytes(
                    "guardedRead = function (object) { return object.x + object.y + object.z; }; let getterEffects = 0; guardedObject = { get x() { getterEffects++; return 1; }, y: 2, z: 3 }; let getterResult = guardedMain(); getterResult === 600 && getterEffects === 100",
                ))
                .expect("accessor replacement")
                .as_boolean(),
            Some(true),
            "an accessor receiver must execute every source property read"
        );

        assert_eq!(
            context
                .eval(crate::Source::from_bytes(
                    "guardedObject = { x: 2147483647, y: 0, z: 0 }; guardedMain()",
                ))
                .expect("overflowing reduction")
                .as_number(),
            Some(214_748_364_700.0),
            "a range that leaves i32 must preserve ordinary Number promotion"
        );
    }

    #[test]
    fn context_owned_jit_pure_reader_preserves_runtime_accounting_and_call_limits() {
        const DEFINITION: &str = "function limitedRead(object) { return object.x + object.y + object.z; } let limitedObject = { x: 1, y: 2, z: 3 }; function limitedMain() { let total = 0; for (let index = 0; index < 100; index++) { total += limitedRead(limitedObject); } return total; }";
        const WARMUP: &str = "for (let warmup = 0; warmup < 80; warmup++) { limitedMain(); }";

        let mut context = Context::default();
        context.enable_jit();
        context
            .eval(crate::Source::from_bytes(DEFINITION))
            .expect("define JIT case");
        context
            .eval(crate::Source::from_bytes(WARMUP))
            .expect("warm JIT case");

        context.runtime_limits_mut().set_loop_iteration_limit(3);
        let error = context
            .eval(crate::Source::from_bytes("limitedMain()"))
            .expect_err("the metered variant must execute each source loop charge");
        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        context.runtime_limits_mut().disable_loop_iteration_limit();

        context.runtime_limits_mut().set_recursion_limit(3);
        assert_eq!(
            context
                .eval(crate::Source::from_bytes(
                    "let limitedCaught = false; try { limitedMain(); } catch (error) { limitedCaught = error instanceof RangeError && error.message === 'Maximum call stack size exceeded'; } limitedCaught",
                ))
                .expect("catch reader call-depth failure")
                .as_boolean(),
            Some(true),
            "the reduction must not bypass an ordinary call-depth failure"
        );

        let mut interpreter = Context::default();
        interpreter
            .eval(crate::Source::from_bytes(DEFINITION))
            .expect("define interpreter budget case");
        interpreter
            .eval(crate::Source::from_bytes(WARMUP))
            .expect("warm interpreter budget case");
        context.runtime_limits_mut().set_recursion_limit(512);

        let expected = evaluate_with_instruction_budget(&mut interpreter, "limitedMain()", 10_000)
            .expect("interpreter budgeted reader");
        let result = evaluate_with_instruction_budget(&mut context, "limitedMain()", 10_000)
            .expect("JIT budgeted reader");
        assert_eq!(result, expected);
        assert_eq!(
            context.instruction_budget_remaining(),
            interpreter.instruction_budget_remaining(),
            "the metered artifact must charge every elided-candidate bytecode"
        );
    }

    #[test]
    fn prepared_method_preserves_receiver_mutation_and_this_modes() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "class Counter { constructor() { this.value = 0; } increment(amount) { this.value = this.value + amount; return this.value; } } function strictThis() { 'use strict'; return this === undefined; } function sloppyThis() { return this === globalThis; } const counter = new Counter(); let last = 0; let strict = false; let sloppy = false; for (let index = 0; index < 80; index++) { last = counter.increment(1); strict = strictThis(); sloppy = sloppyThis(); }",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        script.evaluate(&mut context).expect("evaluate");
        assert_eq!(
            context
                .eval(crate::Source::from_bytes("last"))
                .expect("read last")
                .as_i32(),
            Some(80)
        );
        assert_eq!(
            context
                .eval(crate::Source::from_bytes("counter.value"))
                .expect("read receiver")
                .as_i32(),
            Some(80)
        );
        assert_eq!(
            context
                .eval(crate::Source::from_bytes("strict"))
                .expect("read strict this result")
                .as_boolean(),
            Some(true)
        );
        assert_eq!(
            context
                .eval(crate::Source::from_bytes("sloppy"))
                .expect("read sloppy this result")
                .as_boolean(),
            Some(true)
        );

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_leaf_entries > 0, "stats: {stats:?}");

        let native_leaf_entries = stats.native_leaf_entries;
        context.set_instruction_budget(100_000);
        assert_eq!(
            context
                .eval(crate::Source::from_bytes("counter.increment(1)"))
                .expect("evaluate budgeted method call")
                .as_i32(),
            Some(81)
        );
        assert_eq!(
            context
                .jit_stats()
                .expect("JIT was enabled")
                .native_leaf_entries,
            native_leaf_entries,
            "an unmetered prepared method must not run under an instruction budget"
        );
    }

    #[test]
    fn prepared_property_writer_suspends_native_entry_for_setters() {
        let mut context = Context::default();
        context.enable_jit();
        context
            .register_global_callable(
                js_string!("probeNestedSetter"),
                0,
                NativeFunction::from_copy_closure(|_, _, context| {
                    assert_eq!(context.active_jit_backend_id, 0);
                    Ok(JsValue::new(45))
                }),
            )
            .expect("register probe");
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function write(object, value) { object.value = value; return value; } let observed = 0; const object = { set value(value) { observed = probeNestedSetter(value); } }; let last = 0; for (let index = 0; index < 80; index++) { last = write(object, index); } last === 79 && observed === 45",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_boolean(), Some(true));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_leaf_entries > 0, "stats: {stats:?}");
    }

    #[test]
    fn native_boolean_values_remain_booleans_across_vm_boundaries() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function identity(value) { return value; } function compareAndStore(object, count) { let result = 0; for (let index = 0; index < count; index++) { const equal = object === object; object.value = equal; result = identity(equal); } return result; } const object = { value: false }; let answer = false; for (let index = 0; index < 80; index++) { answer = compareAndStore(object, 4); } typeof answer === 'boolean' && answer === true && typeof object.value === 'boolean' && object.value === true",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_boolean(), Some(true));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries > 0, "stats: {stats:?}");
    }

    #[test]
    fn native_wrapper_schedules_eligible_callee() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum(n) { let total = 0; for (let i = 0; i < n; i++) { total += i; } return total; } function wrapper(n) { return sum(n); } let answer = 0; for (let i = 0; i < 80; i++) { answer = wrapper(10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(45));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 2, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
    }

    #[test]
    fn denied_leaf_preserves_exception_unwind_to_caller() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function read(object) { return object.value; } const plain = { value: 1 }; for (let i = 0; i < 80; i++) { read(plain); } const throwing = { get value() { throw new Error('expected'); } }; let caught = false; try { read(throwing); } catch (error) { caught = error.message === 'expected'; } caught",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_boolean(), Some(true));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.admission_denials >= 1, "stats: {stats:?}");
        assert!(stats.native_leaf_entries > 0, "stats: {stats:?}");
    }

    #[test]
    fn prepared_property_reader_deopts_before_nested_getter() {
        let mut context = Context::default();
        context.enable_jit();
        context
            .register_global_callable(
                js_string!("probeNestedInterpreter"),
                0,
                NativeFunction::from_copy_closure(|_, _, context| {
                    assert_eq!(context.active_jit_backend_id, 0);
                    Ok(JsValue::new(45))
                }),
            )
            .expect("register probe");
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function read(input) { return input.value; } const object = { get value() { return probeNestedInterpreter(); } }; let answer = 0; for (let i = 0; i < 80; i++) { answer = read(object); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");
        let top_level = script.codeblock(&mut context).expect("top-level codeblock");
        let GlobalFunctionBinding { function_index, .. } = top_level.global_fns[0];
        let read_code = top_level.constant_function(function_index as usize);
        let result = script.evaluate(&mut context).expect("evaluate");
        let backend_id = context
            .with_jit_backend(JitBackend::id)
            .expect("JIT backend");
        assert_eq!(result.as_i32(), Some(45));
        assert_eq!(
            read_code.jit_admission(backend_id),
            crate::vm::JitAdmissionState::DeniedSmall
        );

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.admission_denials >= 1, "stats: {stats:?}");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
    }

    #[test]
    fn boxed_function_enters_native_from_pc_zero() {
        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: 1,
            loop_backedges: 1,
        });
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum(n) { typeof n; let total = 0; for (let i = 0; i < n; i++) { total += i; } return total; } sum(10)",
            ),
            None,
            &mut context,
        )
        .expect("parse");
        let top_level = script.codeblock(&mut context).expect("top-level codeblock");
        let GlobalFunctionBinding { function_index, .. } = top_level.global_fns[0];
        let sum_code = top_level.constant_function(function_index as usize);

        let result = script.evaluate(&mut context).expect("evaluate");
        let backend_id = context
            .with_jit_backend(JitBackend::id)
            .expect("JIT backend");
        assert_eq!(result.as_i32(), Some(45));
        assert_eq!(
            sum_code.jit_admission(backend_id),
            crate::vm::JitAdmissionState::AllowedBoxed
        );

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert_eq!(stats.osr.compilations, 0, "stats: {stats:?}");
        assert_eq!(stats.osr.entries, 0, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
    }

    #[test]
    fn admission_cache_is_scoped_to_backend_generation() {
        let mut context = Context::default();
        context.enable_jit();
        let thresholds = JitThresholds {
            function_entries: 64,
            // This test exercises function-entry admission. Letting the inner loop
            // compile first couples the assertion to the independent OSR resource
            // breaker, whose wall-clock limit can trip under parallel test load.
            loop_backedges: u32::MAX,
        };
        context.set_jit_thresholds(thresholds);
        let setup = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum(n) { let total = 0; for (let i = 0; i < n; i++) { total += i; } return total; } let first = 0; for (let i = 0; i < 80; i++) { first = sum(10); } first",
            ),
            None,
            &mut context,
        )
        .expect("parse setup");
        assert_eq!(
            setup
                .evaluate(&mut context)
                .expect("evaluate setup")
                .as_i32(),
            Some(45)
        );
        let stats = context.jit_stats().expect("first JIT backend");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");

        context.disable_jit();
        assert_eq!(context.active_jit_backend_id, 0);
        let interpreted =
            crate::Script::parse(crate::Source::from_bytes("sum(10)"), None, &mut context)
                .expect("parse interpreted call");
        assert_eq!(
            interpreted
                .evaluate(&mut context)
                .expect("evaluate with JIT disabled")
                .as_i32(),
            Some(45)
        );

        context.enable_jit();
        context.set_jit_thresholds(thresholds);
        let warm_again = crate::Script::parse(
            crate::Source::from_bytes(
                "let second = 0; for (let i = 0; i < 80; i++) { second = sum(10); } second",
            ),
            None,
            &mut context,
        )
        .expect("parse second warmup");
        assert_eq!(
            warm_again
                .evaluate(&mut context)
                .expect("evaluate second warmup")
                .as_i32(),
            Some(45)
        );
        let stats = context.jit_stats().expect("second JIT backend");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
    }

    #[test]
    fn hotness_cache_is_scoped_to_backend_generation() {
        let code = first_function_code(
            "function sum(n) { let total = 0; for (let i = 0; i < n; i++) { total += i; } return total; }",
        );
        let thresholds = JitThresholds {
            function_entries: 2,
            loop_backedges: 3,
        };

        let mut first = JitBackend::new();
        first.set_thresholds(thresholds);
        assert!(!first.is_hot(&code));
        first.record_function_entry(&code);
        assert!(!first.is_hot(&code));
        first.record_function_entry(&code);
        assert!(first.is_hot(&code));
        assert_eq!(first.stats().hotness_threshold_crossings, 1);

        let mut replacement = JitBackend::new();
        replacement.set_thresholds(thresholds);
        assert!(
            !replacement.is_hot(&code),
            "a replacement backend must not inherit the prior generation's hotness"
        );
        assert!(!replacement.record_loop_backedge(&code, 1, 2));
        assert!(!replacement.record_loop_backedge(&code, 1, 2));
        assert!(!replacement.is_hot(&code));
        assert!(replacement.record_loop_backedge(&code, 1, 2));
        assert!(replacement.is_hot(&code));
        assert_eq!(replacement.stats().hotness_threshold_crossings, 1);
    }

    #[test]
    fn context_owned_jit_enters_hot_nonzero_loop_and_reuses_osr_artifact() {
        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 256,
        });
        let definition = crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit) { Math.abs(limit); let total = 0.5; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
            ),
            None,
            &mut context,
        )
        .expect("parse definition");
        definition.evaluate(&mut context).expect("define function");

        let first =
            crate::Script::parse(crate::Source::from_bytes("once(1024)"), None, &mut context)
                .expect("parse first call");
        assert_eq!(
            first
                .evaluate(&mut context)
                .expect("evaluate first call")
                .as_number(),
            Some(523_776.5)
        );
        let first_stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(first_stats.compilations, 0, "stats: {first_stats:?}");
        assert_eq!(first_stats.native_entries, 1, "stats: {first_stats:?}");
        assert_eq!(first_stats.loop_backedges, 256, "stats: {first_stats:?}");
        assert_eq!(
            first_stats.hotness_threshold_crossings, 1,
            "stats: {first_stats:?}"
        );
        assert_eq!(
            first_stats.saturated_loop_backedges, 0,
            "stats: {first_stats:?}"
        );
        assert_eq!(first_stats.dormant_loop_frames, 1, "stats: {first_stats:?}");
        assert_eq!(first_stats.osr.compilations, 1, "stats: {first_stats:?}");
        assert_eq!(first_stats.osr.entries, 1, "stats: {first_stats:?}");
        assert_eq!(first_stats.osr.continuations, 1, "stats: {first_stats:?}");
        assert_eq!(first_stats.osr.deopts, 0, "stats: {first_stats:?}");

        let second =
            crate::Script::parse(crate::Source::from_bytes("once(1024)"), None, &mut context)
                .expect("parse second call");
        assert_eq!(
            second
                .evaluate(&mut context)
                .expect("evaluate second call")
                .as_number(),
            Some(523_776.5)
        );
        let second_stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(
            second_stats.hotness_threshold_crossings, 1,
            "stats: {second_stats:?}"
        );
        assert_eq!(second_stats.compilations, 0, "stats: {second_stats:?}");
        assert_eq!(
            second_stats.native_compilations, 0,
            "stats: {second_stats:?}"
        );
        assert_eq!(second_stats.native_entries, 2, "stats: {second_stats:?}");
        assert_eq!(second_stats.loop_backedges, 257, "stats: {second_stats:?}");
        assert_eq!(
            second_stats.osr.compile_attempts, 1,
            "stats: {second_stats:?}"
        );
        assert_eq!(second_stats.osr.compilations, 1, "stats: {second_stats:?}");
        assert_eq!(second_stats.osr.entries, 2, "stats: {second_stats:?}");
        assert_eq!(second_stats.osr.continuations, 2, "stats: {second_stats:?}");
        assert_eq!(second_stats.osr.deopts, 0, "stats: {second_stats:?}");
    }

    #[test]
    fn context_owned_jit_osr_survives_forced_gc_around_cache_entry() {
        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit) { Math.abs(limit); let total = 0.5; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
            ),
            None,
            &mut context,
        )
        .expect("parse definition")
        .evaluate(&mut context)
        .expect("define function");

        let evaluate_once = |context: &mut Context| {
            crate::Script::parse(crate::Source::from_bytes("once(3)"), None, context)
                .expect("parse call")
                .evaluate(context)
                .expect("evaluate call")
        };

        boa_gc::force_collect();
        assert_eq!(evaluate_once(&mut context).as_number(), Some(3.5));
        let cold = context.jit_stats().expect("JIT was enabled");
        assert_eq!(cold.osr.compilations, 1, "stats: {cold:?}");
        assert_eq!(cold.osr.entries, 1, "stats: {cold:?}");

        boa_gc::force_collect();
        assert_eq!(evaluate_once(&mut context).as_number(), Some(3.5));
        let cached = context.jit_stats().expect("JIT was enabled");
        assert_eq!(cached.osr.compilations, 1, "stats: {cached:?}");
        assert_eq!(cached.osr.entries, 2, "stats: {cached:?}");

        boa_gc::force_collect();
        assert_eq!(evaluate_once(&mut context).as_number(), Some(3.5));
        let after_return = context.jit_stats().expect("JIT was enabled");
        assert_eq!(after_return.osr.compilations, 1, "stats: {after_return:?}");
        assert_eq!(after_return.osr.entries, 3, "stats: {after_return:?}");
        assert_eq!(after_return.osr.deopts, 0, "stats: {after_return:?}");
    }

    #[test]
    fn context_owned_jit_osr_preserves_nested_frames_and_recursion_limit() {
        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit) { Math.abs(limit); let total = 0; for (let i = 0; i < limit; i++) { total = total + i; } return total; } function descend(depth) { return depth ? descend(depth - 1) : once(3); }",
            ),
            None,
            &mut context,
        )
        .expect("parse definitions")
        .evaluate(&mut context)
        .expect("define functions");

        let nested =
            crate::Script::parse(crate::Source::from_bytes("descend(3)"), None, &mut context)
                .expect("parse nested call");
        assert_eq!(
            nested
                .evaluate(&mut context)
                .expect("evaluate nested call")
                .as_i32(),
            Some(3)
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(stats.osr.compilations, 1, "stats: {stats:?}");
        assert_eq!(stats.osr.entries, 1, "stats: {stats:?}");
        assert_eq!(stats.osr.continuations, 1, "stats: {stats:?}");

        context.runtime_limits_mut().set_recursion_limit(2);
        let recursive =
            crate::Script::parse(crate::Source::from_bytes("descend(10)"), None, &mut context)
                .expect("parse recursive call");
        let error = recursive
            .evaluate(&mut context)
            .expect_err("recursion limit must remain enforced");
        let native = error
            .as_native()
            .expect("recursion overflow surfaces as a catchable native error");
        assert!(matches!(native.kind(), JsNativeErrorKind::Range));
        assert_eq!(native.message(), "Maximum call stack size exceeded");
        assert!(context.jit_enabled());
        assert_eq!(context.vm.frames.len(), 1);
    }

    #[test]
    fn context_owned_jit_keeps_below_threshold_loop_interpreted() {
        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 4,
        });
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit) { Math.abs(limit); let total = 0; for (let i = 0; i < limit; i++) { total = total + i; } return total; } once(3)",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        assert_eq!(
            script.evaluate(&mut context).expect("evaluate").as_i32(),
            Some(3)
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(stats.osr.cache_requests, 3, "stats: {stats:?}");
        assert_eq!(stats.osr.hotness_crossings, 0, "stats: {stats:?}");
        assert_eq!(stats.osr.compile_attempts, 0, "stats: {stats:?}");
        assert_eq!(stats.osr.entries, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_caches_distinct_i32_and_f64_osr_variants() {
        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        let definition = crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit, start) { Math.abs(limit); let total = start; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
            ),
            None,
            &mut context,
        )
        .expect("parse definition");
        definition.evaluate(&mut context).expect("define function");

        for (source, expected) in [("once(2, 0)", 1.0), ("once(2, 0.5)", 1.5)] {
            let call = crate::Script::parse(crate::Source::from_bytes(source), None, &mut context)
                .expect("parse call");
            assert_eq!(
                call.evaluate(&mut context).expect("evaluate").as_number(),
                Some(expected)
            );
        }
        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(stats.osr.hotness_crossings, 2, "stats: {stats:?}");
        assert_eq!(stats.osr.compile_attempts, 2, "stats: {stats:?}");
        assert_eq!(stats.osr.compilations, 2, "stats: {stats:?}");
        assert_eq!(stats.osr.entries, 2, "stats: {stats:?}");
        assert_eq!(stats.osr.continuations, 2, "stats: {stats:?}");
        assert_eq!(stats.osr.entry_rejections, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_nonnumeric_frame_reuses_boxed_and_retains_typed_osr() {
        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        let definition = crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit, start) { Math.abs(limit); let total = start; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
            ),
            None,
            &mut context,
        )
        .expect("parse definition");
        definition.evaluate(&mut context).expect("define function");

        for (source, expected) in [
            ("once(2, 0)", JsValue::new(1)),
            ("once(2, 'x')", JsValue::new(js_string!("x01"))),
            ("once(2, 0)", JsValue::new(1)),
        ] {
            let call = crate::Script::parse(crate::Source::from_bytes(source), None, &mut context)
                .expect("parse call");
            assert_eq!(call.evaluate(&mut context).expect("evaluate"), expected);
        }
        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(stats.osr.compile_attempts, 1, "stats: {stats:?}");
        assert_eq!(stats.osr.compilations, 1, "stats: {stats:?}");
        assert_eq!(stats.osr.entries, 3, "stats: {stats:?}");
        assert_eq!(stats.osr.continuations, 2, "stats: {stats:?}");
        assert_eq!(stats.osr.entry_rejections, 1, "stats: {stats:?}");
        assert_eq!(stats.osr.deopts, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_replays_osr_i32_overflow_in_interpreter() {
        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit) { Math.abs(limit); let total = 2147483646; for (let i = 0; i < limit; i++) { total = total + 1; } return total; } once(2)",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        assert_eq!(
            script.evaluate(&mut context).expect("evaluate").as_number(),
            Some(2_147_483_648.0)
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(stats.osr.compilations, 1, "stats: {stats:?}");
        assert_eq!(stats.osr.entries, 1, "stats: {stats:?}");
        assert_eq!(stats.osr.deopts, 1, "stats: {stats:?}");
        assert_eq!(stats.osr.continuations, 0, "stats: {stats:?}");
        assert_eq!(stats.deopts, 1, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_osr_preserves_untouched_registers_across_overflow_deopt() {
        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit, tag) { Math.abs(limit); let total = 2147483646; for (let i = 0; i < limit; i++) { total = total + 1; } return tag; } once(2, 'keep')",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        assert_eq!(
            script.evaluate(&mut context).expect("evaluate"),
            JsValue::new(js_string!("keep")),
            "an integer-overflow deopt must not overwrite a register the region never defined"
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(stats.osr.compilations, 1, "stats: {stats:?}");
        assert_eq!(stats.osr.entries, 1, "stats: {stats:?}");
        assert_eq!(stats.osr.deopts, 1, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_propagates_osr_loop_limit() {
        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        context.runtime_limits_mut().set_loop_iteration_limit(1);
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit) { Math.abs(limit); let total = 0; for (let i = 0; i < limit; i++) { total = total + i; } return total; } once(10)",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let error = script
            .evaluate(&mut context)
            .expect_err("native OSR loop must enforce the runtime limit");
        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(stats.osr.compilations, 1, "stats: {stats:?}");
        assert_eq!(stats.osr.entries, 1, "stats: {stats:?}");
        assert_eq!(stats.osr.continuations, 0, "stats: {stats:?}");
        assert_eq!(stats.osr.deopts, 0, "stats: {stats:?}");
    }

    #[derive(Debug)]
    struct OsrBudgetObservation {
        outcome: Result<JsValue, crate::JsError>,
        remaining: usize,
        stats_before: Option<JitStats>,
        stats_after: Option<JitStats>,
        diagnostics_before: Option<JitDiagnosticSnapshot>,
        diagnostics_after: Option<JitDiagnosticSnapshot>,
    }

    fn evaluate_osr_budget_case(
        definition: &str,
        call: &str,
        budget: usize,
        jit: bool,
        cache_hit: bool,
    ) -> OsrBudgetObservation {
        let mut context = Context::builder().jit(jit).build().unwrap();
        if jit {
            context.enable_jit_diagnostics(JitDiagnosticLimits::default());
            context.set_jit_thresholds(JitThresholds {
                function_entries: u32::MAX,
                loop_backedges: 1,
            });
        }
        crate::Script::parse(crate::Source::from_bytes(definition), None, &mut context)
            .expect("parse definition")
            .evaluate(&mut context)
            .expect("evaluate definition");

        if cache_hit {
            let prime = crate::Script::parse(crate::Source::from_bytes(call), None, &mut context)
                .expect("parse cache primer");
            context.set_instruction_budget(10_000);
            prime
                .evaluate(&mut context)
                .expect("prime the budgeted loop artifact");
            if jit {
                let stats = context.jit_stats().expect("JIT was enabled");
                assert_eq!(stats.osr.compilations, 1, "primer stats: {stats:?}");
                assert_eq!(stats.osr.entries, 1, "primer stats: {stats:?}");
            }
        }

        let stats_before = context.jit_stats();
        let diagnostics_before = context.jit_diagnostic_snapshot();
        let target = crate::Script::parse(crate::Source::from_bytes(call), None, &mut context)
            .expect("parse budgeted call");
        context.set_instruction_budget(budget);
        let outcome = target.evaluate(&mut context);
        OsrBudgetObservation {
            outcome,
            remaining: context
                .instruction_budget_remaining()
                .expect("the test installed a finite budget"),
            stats_before,
            stats_after: context.jit_stats(),
            diagnostics_before,
            diagnostics_after: context.jit_diagnostic_snapshot(),
        }
    }

    fn osr_exit_count(
        snapshot: &JitDiagnosticSnapshot,
        entry_pc: u32,
        pc: u32,
        kind: JitDiagnosticExitKind,
        reason: JitExitReason,
    ) -> u64 {
        snapshot
            .exit_records
            .iter()
            .find(|record| {
                record.entry_pc == entry_pc
                    && record.pc == pc
                    && record.kind == kind
                    && record.reason == reason
            })
            .map_or(0, |record| record.count)
    }

    #[derive(Clone, Copy)]
    enum OsrReplayOpcode {
        Add,
        Sub,
        Mul,
        Inc,
    }

    impl OsrReplayOpcode {
        fn matches(self, instruction: &Instruction) -> bool {
            matches!(
                (self, instruction),
                (Self::Add, Instruction::Add { .. })
                    | (Self::Sub, Instruction::Sub { .. })
                    | (Self::Mul, Instruction::Mul { .. })
                    | (Self::Inc, Instruction::Inc { .. })
            )
        }
    }

    fn assert_osr_budget_sweep(
        definition: &str,
        call: &str,
        replay_opcode: Option<OsrReplayOpcode>,
    ) {
        let code = first_function_code(definition);
        let (header_pc, backedge_pc) = canonical_loop(&code);
        let plan = native::plan_loop_region(
            &code,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::I32,
            true,
            true,
        )
        .expect("budget sweep must use the first scheduler-reachable shape");
        assert!(
            InstructionIterator::new(&code.bytecode).any(|(pc, _, instruction)| {
                (header_pc..backedge_pc).contains(&(pc as u32))
                    && matches!(instruction, Instruction::IncrementLoopIteration)
            }),
            "the loop body has an iteration charge"
        );
        let replay_pcs = replay_opcode.map_or_else(Vec::new, |opcode| {
            InstructionIterator::new(&code.bytecode)
                .filter_map(|(pc, _, instruction)| {
                    opcode.matches(&instruction).then_some(pc as u32)
                })
                .collect::<Vec<_>>()
        });
        assert_eq!(replay_pcs.is_empty(), replay_opcode.is_none());
        let resume_pc = plan.exits[0].resume_pc;

        let generous = 10_000;
        let baseline = evaluate_osr_budget_case(definition, call, generous, false, false);
        assert!(baseline.outcome.is_ok(), "baseline: {baseline:?}");
        let consumed = generous - baseline.remaining;
        assert!(consumed > 0);

        let mut mode_boundaries = Vec::new();
        for cache_hit in [false, true] {
            let mut saw_native_success = false;
            let mut first_entry_budget = None;
            let mut first_continuation_budget = None;
            let mut first_deopt_budget = None;
            let mut budget_exit_pcs = std::collections::BTreeSet::new();
            for budget in 0..=consumed.saturating_add(1) {
                let interpreted =
                    evaluate_osr_budget_case(definition, call, budget, false, cache_hit);
                let native = evaluate_osr_budget_case(definition, call, budget, true, cache_hit);
                assert_eq!(
                    native.outcome, interpreted.outcome,
                    "outcome mismatch at budget {budget}, cache_hit={cache_hit}"
                );
                assert_eq!(
                    native.remaining, interpreted.remaining,
                    "remaining-budget mismatch at budget {budget}, cache_hit={cache_hit}"
                );

                let before = native.stats_before.expect("JIT was enabled");
                let after = native.stats_after.expect("JIT was enabled");
                assert_eq!(
                    after.osr.compilations - before.osr.compilations,
                    u64::from(!cache_hit && after.osr.entries > before.osr.entries),
                    "compile/entry mismatch at budget {budget}, cache_hit={cache_hit}: {after:?}"
                );
                let entry_delta = after.osr.entries - before.osr.entries;
                assert!(entry_delta <= 1, "stats: {after:?}");
                if entry_delta == 1 {
                    first_entry_budget.get_or_insert(budget);
                    saw_native_success |= native.outcome.is_ok();
                }

                let diagnostics_before = native
                    .diagnostics_before
                    .as_ref()
                    .expect("JIT diagnostics were enabled");
                let diagnostics_after = native
                    .diagnostics_after
                    .as_ref()
                    .expect("JIT diagnostics were enabled");
                assert_eq!(diagnostics_after.dropped_exit_records, 0);
                for record in diagnostics_after.exit_records.iter().filter(|record| {
                    record.entry_pc == header_pc
                        && record.kind == JitDiagnosticExitKind::Budget
                        && record.reason == JitExitReason::RuntimeLimit
                }) {
                    let before_count = osr_exit_count(
                        diagnostics_before,
                        header_pc,
                        record.pc,
                        record.kind,
                        record.reason,
                    );
                    if record.count > before_count {
                        assert_eq!(record.count - before_count, 1);
                        budget_exit_pcs.insert(record.pc);
                    }
                }

                let continuation_delta = osr_exit_count(
                    diagnostics_after,
                    header_pc,
                    resume_pc,
                    JitDiagnosticExitKind::Continuation,
                    JitExitReason::LoopExit,
                ) - osr_exit_count(
                    diagnostics_before,
                    header_pc,
                    resume_pc,
                    JitDiagnosticExitKind::Continuation,
                    JitExitReason::LoopExit,
                );
                assert_eq!(
                    continuation_delta,
                    after.osr.continuations - before.osr.continuations
                );
                if continuation_delta == 1 {
                    first_continuation_budget.get_or_insert(budget);
                }

                let deopt_delta = replay_pcs
                    .iter()
                    .map(|pc| {
                        osr_exit_count(
                            diagnostics_after,
                            header_pc,
                            *pc,
                            JitDiagnosticExitKind::Deopt,
                            JitExitReason::IntegerOverflow,
                        ) - osr_exit_count(
                            diagnostics_before,
                            header_pc,
                            *pc,
                            JitDiagnosticExitKind::Deopt,
                            JitExitReason::IntegerOverflow,
                        )
                    })
                    .sum::<u64>();
                assert_eq!(deopt_delta, after.osr.deopts - before.osr.deopts);
                if deopt_delta == 1 {
                    first_deopt_budget.get_or_insert(budget);
                }
            }
            let entry_budget = first_entry_budget.expect("the sweep must reach OSR entry");
            assert!(entry_budget > 0);
            assert!(
                budget_exit_pcs.contains(&header_pc),
                "the first native header/poll must expose its exact budget PC, cache_hit={cache_hit}"
            );
            assert!(
                saw_native_success,
                "the sweep must cross the normal OSR continuation, cache_hit={cache_hit}"
            );
            if replay_opcode.is_some() {
                assert!(
                    replay_pcs.iter().any(|pc| budget_exit_pcs.contains(pc)),
                    "the replaying arithmetic opcode must expose its budget PC"
                );
                assert!(first_continuation_budget.is_none());
                assert!(first_deopt_budget.is_some());
            } else {
                let expected_pcs = plan
                    .instruction_pcs
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>();
                assert_eq!(budget_exit_pcs, expected_pcs);
                assert!(first_continuation_budget.is_some());
                assert!(first_deopt_budget.is_none());
            }
            mode_boundaries.push((entry_budget, first_continuation_budget, first_deopt_budget));
        }
        assert_eq!(
            mode_boundaries[0], mode_boundaries[1],
            "synchronous compilation must consume no JavaScript instructions"
        );
    }

    #[test]
    fn context_owned_jit_osr_matches_every_interpreter_instruction_budget() {
        assert_osr_budget_sweep(
            "function once(limit) { Math.abs(limit); let total = 0; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
            "once(3)",
            None,
        );
        assert_osr_budget_sweep(
            "function once(limit) { Math.abs(limit); let total = 2147483646; for (let i = 0; i < limit; i++) { total = total + 1; } return total; }",
            "once(2)",
            Some(OsrReplayOpcode::Add),
        );
        assert_osr_budget_sweep(
            "function once(limit) { Math.abs(limit); let total = -2147483647; for (let i = 0; i < limit; i++) { total = total - 1; } return total; }",
            "once(2)",
            Some(OsrReplayOpcode::Sub),
        );
        assert_osr_budget_sweep(
            "function once(limit) { Math.abs(limit); let total = 1073741823; for (let i = 0; i < limit; i++) { total = total * 2; } return total; }",
            "once(2)",
            Some(OsrReplayOpcode::Mul),
        );
        assert_osr_budget_sweep(
            "function once(limit) { Math.abs(limit); let total = 2147483646; for (let i = 0; i < limit; i++) { total++; } return total; }",
            "once(2)",
            Some(OsrReplayOpcode::Inc),
        );
    }

    #[derive(Debug)]
    struct OsrLoopLimitObservation {
        outcome: Result<JsValue, crate::JsError>,
        stats_before: Option<JitStats>,
        stats_after: Option<JitStats>,
        diagnostics_before: Option<JitDiagnosticSnapshot>,
        diagnostics_after: Option<JitDiagnosticSnapshot>,
    }

    fn evaluate_osr_loop_limit_case(
        definition: &str,
        call: &str,
        limit: u64,
        jit: bool,
        cache_hit: bool,
    ) -> OsrLoopLimitObservation {
        let mut context = Context::builder().jit(jit).build().unwrap();
        if jit {
            context.enable_jit_diagnostics(JitDiagnosticLimits::default());
            context.set_jit_thresholds(JitThresholds {
                function_entries: u32::MAX,
                loop_backedges: 1,
            });
        }
        crate::Script::parse(crate::Source::from_bytes(definition), None, &mut context)
            .expect("parse definition")
            .evaluate(&mut context)
            .expect("evaluate definition");

        if cache_hit {
            crate::Script::parse(crate::Source::from_bytes(call), None, &mut context)
                .expect("parse cache primer")
                .evaluate(&mut context)
                .expect("prime the loop artifact");
        }

        let stats_before = context.jit_stats();
        let diagnostics_before = context.jit_diagnostic_snapshot();
        context.runtime_limits_mut().set_loop_iteration_limit(limit);
        let outcome = crate::Script::parse(crate::Source::from_bytes(call), None, &mut context)
            .expect("parse limited call")
            .evaluate(&mut context);
        OsrLoopLimitObservation {
            outcome,
            stats_before,
            stats_after: context.jit_stats(),
            diagnostics_before,
            diagnostics_after: context.jit_diagnostic_snapshot(),
        }
    }

    #[test]
    fn context_owned_jit_osr_matches_interpreter_loop_limits() {
        let definition = "function once(limit) { Math.abs(limit); let total = 0; for (let i = 0; i < limit; i++) { total = total + i; } return total; }";
        let call = "once(3)";
        let code = first_function_code(definition);
        let (header_pc, backedge_pc) = canonical_loop(&code);
        let loop_limit_pc = InstructionIterator::new(&code.bytecode)
            .find_map(|(pc, _, instruction)| {
                ((header_pc..backedge_pc).contains(&(pc as u32))
                    && matches!(
                        instruction,
                        Instruction::IncrementLoopIteration | Instruction::PureReaderLoopIteration
                    ))
                .then_some(pc as u32 + 1)
            })
            .expect("loop-iteration failure PC");

        for cache_hit in [false, true] {
            for limit in 0..=4 {
                let interpreted =
                    evaluate_osr_loop_limit_case(definition, call, limit, false, cache_hit);
                let native = evaluate_osr_loop_limit_case(definition, call, limit, true, cache_hit);
                assert_eq!(
                    native.outcome, interpreted.outcome,
                    "loop-limit outcome mismatch at limit {limit}, cache_hit={cache_hit}"
                );

                let before = native.stats_before.expect("JIT was enabled");
                let after = native.stats_after.expect("JIT was enabled");
                let entry_delta = after.osr.entries - before.osr.entries;
                assert_eq!(
                    entry_delta,
                    u64::from(limit > 0),
                    "loop-limit entry mismatch at limit {limit}, cache_hit={cache_hit}: {after:?}"
                );

                let diagnostics_before = native
                    .diagnostics_before
                    .as_ref()
                    .expect("JIT diagnostics were enabled");
                let diagnostics_after = native
                    .diagnostics_after
                    .as_ref()
                    .expect("JIT diagnostics were enabled");
                assert_eq!(diagnostics_after.dropped_exit_records, 0);
                let runtime_limit_delta = osr_exit_count(
                    diagnostics_after,
                    header_pc,
                    loop_limit_pc,
                    JitDiagnosticExitKind::Budget,
                    JitExitReason::RuntimeLimit,
                ) - osr_exit_count(
                    diagnostics_before,
                    header_pc,
                    loop_limit_pc,
                    JitDiagnosticExitKind::Budget,
                    JitExitReason::RuntimeLimit,
                );
                assert_eq!(
                    runtime_limit_delta,
                    u64::from((1..3).contains(&limit)),
                    "loop-limit exit mismatch at limit {limit}, cache_hit={cache_hit}: {diagnostics_after:?}"
                );
            }
        }
    }

    #[test]
    fn context_owned_jit_osr_keeps_budget_modes_in_distinct_cache_variants() {
        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit) { Math.abs(limit); let total = 0; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
            ),
            None,
            &mut context,
        )
        .expect("parse definition")
        .evaluate(&mut context)
        .expect("evaluate definition");

        let evaluate = |context: &mut Context| {
            crate::Script::parse(crate::Source::from_bytes("once(3)"), None, context)
                .expect("parse call")
                .evaluate(context)
                .expect("evaluate call")
        };

        assert_eq!(evaluate(&mut context).as_i32(), Some(3));
        let unbudgeted = context.jit_stats().expect("JIT was enabled");
        assert_eq!(unbudgeted.osr.compilations, 1, "stats: {unbudgeted:?}");
        assert_eq!(unbudgeted.osr.entries, 1, "stats: {unbudgeted:?}");

        context.set_instruction_budget(1_000);
        assert_eq!(evaluate(&mut context).as_i32(), Some(3));
        let budgeted = context.jit_stats().expect("JIT was enabled");
        assert_eq!(budgeted.osr.compilations, 2, "stats: {budgeted:?}");
        assert_eq!(budgeted.osr.entries, 2, "stats: {budgeted:?}");
        assert!(
            context
                .instruction_budget_remaining()
                .is_some_and(|left| left < 1_000),
            "the budgeted variant must charge the original bytecodes"
        );

        context.clear_instruction_budget();
        assert_eq!(evaluate(&mut context).as_i32(), Some(3));
        let reused = context.jit_stats().expect("JIT was enabled");
        assert_eq!(reused.osr.compilations, 2, "stats: {reused:?}");
        assert_eq!(reused.osr.entries, 3, "stats: {reused:?}");

        context
            .with_jit_backend(|backend| {
                assert_eq!(backend.loop_cache.len(), 2);
                let mut budget_modes = backend
                    .loop_cache
                    .keys()
                    .map(|key| key.budgeted)
                    .collect::<Vec<_>>();
                budget_modes.sort_unstable();
                assert_eq!(budget_modes, [false, true]);
            })
            .expect("JIT was enabled");
    }

    fn evaluate_source(context: &mut Context, source: &str) -> JsValue {
        crate::Script::parse(crate::Source::from_bytes(source), None, context)
            .expect("parse")
            .evaluate(context)
            .expect("evaluate")
    }

    /// Uses every state of the loop table for loops of other code.
    fn fill_loop_table(context: &mut Context) {
        context
            .with_jit_backend_mut(|backend| {
                for code_id in 0..MAX_LOOP_REGION_STATES as u64 {
                    backend.observe_loop_region(loop_key(u64::MAX - code_id, 10));
                }
                assert_eq!(backend.loop_regions.len(), MAX_LOOP_REGION_STATES);
            })
            .expect("JIT was enabled");
    }

    #[test]
    fn a_loop_at_the_start_of_a_script_leaves_the_scheduler_when_the_loop_table_is_full() {
        let mut context = Context::default();
        context.enable_jit();
        fill_loop_table(&mut context);
        evaluate_source(&mut context, "globalThis.left = 100000");

        // The loop branches back to the first instruction of the script.
        evaluate_source(&mut context, "while (true) { if (left-- <= 0) break; }");

        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(stats.saturated_loop_backedges, 0, "stats: {stats:?}");
    }

    #[cfg(not(feature = "trace"))]
    #[test]
    fn a_builtin_calls_a_small_hot_function_as_the_interpreter_does() {
        let source = "const rows = []; \
            for (let i = 0; i < 2000; i++) rows.push({ id: (i * 7919) % 2003 }); \
            rows.sort((a, b) => b.id - a.id); \
            rows[0].id * 4000 + rows[1999].id";
        let mut interpreter = Context::default();
        interpreter.disable_jit();
        let expected = evaluate_source(&mut interpreter, source);

        let mut context = Context::default();
        context.enable_jit();
        assert_eq!(evaluate_source(&mut context, source), expected);

        // The comparator has no call and is too small for an entry into
        // compiled code. Once the JIT has decided that, `sort` enters each
        // call with a frame alone.
        assert!(
            context.vm.direct_host_calls > 10_000,
            "direct host calls: {}",
            context.vm.direct_host_calls
        );
    }

    #[cfg(not(feature = "trace"))]
    #[test]
    fn a_builtin_enters_a_compiled_callback_with_a_frame_alone() {
        let source = "const rows = []; \
            for (let i = 0; i < 4000; i++) rows.push((i * 7919) % 2003); \
            let total = 0; \
            rows.forEach((value) => { total += value & 3; }); \
            total";
        let mut interpreter = Context::default();
        interpreter.disable_jit();
        let expected = evaluate_source(&mut interpreter, source);

        let mut context = Context::default();
        context.enable_jit();
        assert_eq!(evaluate_source(&mut context, source), expected);

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_entries > 3000, "stats: {stats:?}");
        assert!(
            context.vm.direct_host_calls > 3000,
            "direct host calls: {}",
            context.vm.direct_host_calls
        );
    }

    #[test]
    fn a_hot_loop_enters_the_boxed_tier_when_the_loop_table_is_full() {
        let mut context = Context::default();
        context.enable_jit();
        fill_loop_table(&mut context);

        let sum = evaluate_source(
            &mut context,
            "function sum(limit) { const box = { total: 0 }; for (let i = 0; i < limit; i++) { box.total = (box.total + i) | 0; } return box.total; } sum(100000)",
        );

        assert_eq!(sum.as_i32(), Some(704_982_704));
        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(stats.native_entries, 1, "stats: {stats:?}");
    }

    #[test]
    fn loops_of_cold_code_use_no_state_of_the_loop_table() {
        let mut context = Context::default();
        context.enable_jit();

        for index in 0..2 * MAX_LOOP_REGION_STATES {
            evaluate_source(
                &mut context,
                &format!("for (let i = 0; i < 3; i++) {{ globalThis.cold{index} = i; }}"),
            );
        }
        context
            .with_jit_backend(|backend| assert_eq!(backend.loop_regions.len(), 0))
            .expect("JIT was enabled");

        let sum = evaluate_source(
            &mut context,
            "function sum(limit) { let total = 0; for (let i = 0; i < limit; i++) { total = (total + i) | 0; } return total; } sum(100000)",
        );
        assert_eq!(sum.as_i32(), Some(704_982_704));
        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(
            stats.osr.suppressions.region_capacity, 0,
            "stats: {stats:?}"
        );
        assert!(
            stats.native_entries + stats.osr.entries > 0,
            "stats: {stats:?}"
        );
    }

    #[test]
    fn context_owned_jit_enters_boxed_one_shot_loop() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit) { let total = 0; for (let i = 0; i < limit; i++) { total = (total + i) | 0; } return total; } once(1024)",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        assert_eq!(
            script.evaluate(&mut context).expect("evaluate").as_i32(),
            Some(523_776)
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(stats.compilations, 1, "stats: {stats:?}");
        assert_eq!(stats.native_entries, 1, "stats: {stats:?}");
        assert_eq!(stats.loop_backedges, 256, "stats: {stats:?}");
        assert_eq!(stats.hotness_threshold_crossings, 1, "stats: {stats:?}");
        assert_eq!(stats.saturated_loop_backedges, 0, "stats: {stats:?}");
        assert_eq!(stats.dormant_loop_frames, 0, "stats: {stats:?}");
    }

    #[test]
    fn jit_diagnostics_retain_exact_interpreter_prefix_before_boxed_entry() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit) { let total = 0; for (let i = 0; i < limit; i++) { total = (total + i) | 0; } return total; } once(1024)",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        assert_eq!(
            script.evaluate(&mut context).expect("evaluate").as_i32(),
            Some(523_776)
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert_eq!(stats.loop_backedges, 256, "stats: {stats:?}");
        assert_eq!(stats.hotness_threshold_crossings, 1, "stats: {stats:?}");
        assert_eq!(stats.saturated_loop_backedges, 0, "stats: {stats:?}");
        assert_eq!(stats.dormant_loop_frames, 0, "stats: {stats:?}");

        let snapshot = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics enabled");
        assert_eq!(snapshot.loop_records.len(), 1, "snapshot: {snapshot:?}");
        let record = &snapshot.loop_records[0];
        assert_eq!(record.backedges, 256, "record: {record:?}");
        assert_eq!(record.hotness_crossings, 1, "record: {record:?}");
        assert_eq!(record.closed_entry_backedges, 0, "record: {record:?}");
        assert!(record.static_osr_candidate, "record: {record:?}");
        assert_eq!(record.static_osr_blocker, None, "record: {record:?}");
        assert_eq!(record.first_blocking_opcode, None);
        assert_eq!(record.first_blocking_pc, None);
        assert!(record.region_instructions > 0, "record: {record:?}");
        assert_eq!(snapshot.dropped_loop_observations, 0);
    }

    #[test]
    fn jit_loop_diagnostics_record_interpreted_prefix_before_osr() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit) { let total = 0.5; for (let i = 0; i < limit; i++) { total = total + i; } return total; } once(1024)",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        assert_eq!(
            script.evaluate(&mut context).expect("evaluate").as_number(),
            Some(523_776.5)
        );
        let snapshot = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics enabled");
        assert_eq!(snapshot.loop_records.len(), 1, "snapshot: {snapshot:?}");
        let record = &snapshot.loop_records[0];
        assert_eq!(record.backedges, 256, "record: {record:?}");
        assert_eq!(record.hotness_crossings, 1, "record: {record:?}");
        assert!(record.static_osr_candidate, "record: {record:?}");
        assert_eq!(record.static_osr_blocker, None, "record: {record:?}");
        assert_eq!(record.first_blocking_opcode, None, "record: {record:?}");
        assert!(record.region_instructions > 0, "record: {record:?}");
        assert_eq!(snapshot.osr.compilations, 1, "snapshot: {snapshot:?}");
        assert_eq!(snapshot.osr.entries, 1, "snapshot: {snapshot:?}");
        assert_eq!(snapshot.osr.continuations, 1, "snapshot: {snapshot:?}");
        assert_eq!(snapshot.osr.deopts, 0, "snapshot: {snapshot:?}");

        let serialized = serde_json::to_string(&snapshot).expect("serialize diagnostics");
        assert!(!serialized.contains("once"));
    }

    #[test]
    fn jit_loop_planner_proves_fractional_live_in_and_path_specific_exit() {
        let code = first_function_code(
            "function once(limit) { let total = 0.5; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
        );
        let (header_pc, backedge_pc) = canonical_loop(&code);
        let plan = native::plan_loop_region(
            &code,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::F64,
            true,
            false,
        )
        .expect("selected loop must have a complete static plan");

        assert_eq!(
            plan.key,
            JitCacheKey::loop_region(
                code.debug_id,
                header_pc,
                backedge_pc,
                JitOsrRepresentation::F64,
                true,
                false,
            )
        );
        assert_eq!(
            plan.entry,
            vec![
                native::LoopEntryValue {
                    register: 1,
                    representation: JitOsrRepresentation::F64,
                    source: native::LoopEntrySource::VmRegister,
                },
                native::LoopEntryValue {
                    register: 2,
                    representation: JitOsrRepresentation::F64,
                    source: native::LoopEntrySource::VmRegister,
                },
                native::LoopEntryValue {
                    register: 4,
                    representation: JitOsrRepresentation::F64,
                    source: native::LoopEntrySource::VmRegister,
                },
            ]
        );
        assert_eq!(plan.exits.len(), 1);
        assert_eq!(
            plan.exits[0].materialize,
            vec![native::LoopExitValue {
                register: 1,
                source: native::LoopExitSource::NativeValue,
            }]
        );
        assert!(plan.exits[0].from_pc >= header_pc);
        assert!(plan.exits[0].from_pc < backedge_pc);
        assert!(plan.exits[0].resume_pc > backedge_pc);
        assert_eq!(plan.instruction_pcs.first(), Some(&header_pc));
        assert_eq!(plan.instruction_pcs.last(), Some(&backedge_pc));
        assert!(
            !plan.requires_f64,
            "the artifact chooses F64 from live state, not a region-local constant"
        );

        let integer_key = native::plan_loop_region(
            &code,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::I32,
            true,
            false,
        )
        .expect("representation is selected by the later guarded-state slice")
        .key;
        assert_ne!(integer_key, plan.key);
    }

    #[test]
    fn jit_loop_planner_rejects_unmodelled_region_operations() {
        let code = first_function_code(
            "function divided(limit) { let total = 1; for (let i = 1; i < limit; i++) { total = total / i; } return total; }",
        );
        let (header_pc, backedge_pc) = canonical_loop(&code);
        assert_eq!(
            native::plan_loop_region(
                &code,
                header_pc,
                backedge_pc,
                JitOsrRepresentation::F64,
                false,
                false,
            )
            .err(),
            Some(native::LoopPlanRejection::UnsupportedRegionOpcode)
        );
    }

    #[test]
    fn jit_loop_planner_preserves_untouched_exit_values_in_vm_registers() {
        let code = first_function_code(
            "function preserve(limit, result) { for (let i = 0; i < limit; i++) {} return result; }",
        );
        let (header_pc, backedge_pc) = canonical_loop(&code);
        let plan = native::plan_loop_region(
            &code,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::I32,
            false,
            false,
        )
        .expect("empty numeric loop has a provable exit map");

        let preserved = plan.exits[0]
            .materialize
            .iter()
            .find(|value| value.source == native::LoopExitSource::PreservedVmValue)
            .expect("the returned argument is untouched by the native region");
        assert!(
            plan.entry
                .iter()
                .all(|entry| entry.register != preserved.register),
            "an untouched exit-only register must not be loaded into native state"
        );
    }

    /// The budget-exhaustion and loop-iteration-limit exits raise engine errors,
    /// so their frame state is not observable from JavaScript. They share the
    /// planner's per-instruction write-back set with the integer-overflow deopt,
    /// so the set itself is asserted here.
    #[test]
    fn jit_loop_planner_excludes_untouched_registers_from_mid_region_exits() {
        let code = first_function_code(
            "function preserve(limit, result) { let total = 0; for (let i = 0; i < limit; i++) { total = total + i; } return result; }",
        );
        let (header_pc, backedge_pc) = canonical_loop(&code);
        let plan = native::plan_loop_region(
            &code,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::I32,
            true,
            false,
        )
        .expect("numeric loop has a provable exit map");

        let preserved = plan.exits[0]
            .materialize
            .iter()
            .find(|value| value.source == native::LoopExitSource::PreservedVmValue)
            .expect("the returned argument is untouched by the native region");
        assert_eq!(plan.available.len(), plan.instruction_pcs.len());
        for (index, registers) in plan.available.iter().enumerate() {
            assert!(
                !registers.contains(&preserved.register),
                "a mid-region exit at index {index} must leave register {} in the VM frame: {registers:?}",
                preserved.register
            );
        }
        assert!(
            plan.available.iter().any(|registers| !registers.is_empty()),
            "the induction and accumulator registers must still be written back"
        );
    }

    #[test]
    fn jit_loop_planner_rejects_i32_for_region_float_constants() {
        let code = first_function_code(
            "function fractional(limit) { let total = 0; for (let i = 0; i < limit; i++) { total = 0.5; } return total; }",
        );
        let (header_pc, backedge_pc) = canonical_loop(&code);
        assert_eq!(
            native::plan_loop_region(
                &code,
                header_pc,
                backedge_pc,
                JitOsrRepresentation::I32,
                false,
                false,
            )
            .err(),
            Some(native::LoopPlanRejection::RepresentationMismatch)
        );
    }

    #[test]
    fn jit_loop_compiler_materializes_fractional_continuation_without_scheduler_wiring() {
        let code = first_function_code(
            "function once(limit) { let total = 0.5; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
        );
        let (header_pc, backedge_pc) = canonical_loop(&code);
        let plan = native::plan_loop_region(
            &code,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::F64,
            false,
            false,
        )
        .expect("selected loop plan");
        let mut backend = JitBackend::new();
        backend.set_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        assert_eq!(
            backend.observe_loop_region(plan.key),
            LoopRegionAction::Compile
        );
        assert!(backend.compile_loop_region(&code, &plan));
        let cached = backend
            .compiled_loop_entry_for_test(plan.key)
            .expect("compiled loop cache entry");
        assert_eq!(cached.header_pc, header_pc);
        assert_eq!(cached.resume_pc, plan.exits[0].resume_pc);
        assert!(cached.compiled.code_bytes > 0);

        let mut context = Context::default();
        push_loop_test_frame(&mut context, code.clone());
        context.vm.frame_mut().pc = header_pc;
        context.vm.set_register(1, JsValue::new(0.5));
        context.vm.set_register(2, JsValue::new(10));
        context.vm.set_register(4, JsValue::new(0));
        context.active_jit_backend_id = backend.id();
        let status = (cached.compiled.entry)(&raw mut context);
        context.active_jit_backend_id = 0;

        assert_eq!(
            JitExit::decode(status),
            Some(JitExit {
                kind: JitExitKind::Continuation,
                reason: JitExitReason::LoopExit,
                pc: plan.exits[0].resume_pc,
            })
        );
        assert_eq!(context.vm.frame().pc, plan.exits[0].resume_pc);
        assert_eq!(context.vm.get_register(1).as_number(), Some(45.5));
        // OSR starts at the update, after the first body already ran.
        assert_eq!(context.vm.frame().loop_iteration_count, 9);

        context.vm.pop_frame();
        assert_eq!(backend.stats().osr.compilations, 1);
        assert_eq!(backend.stats().osr.code_bytes, cached.compiled.code_bytes);
    }

    #[test]
    fn jit_loop_compiler_entry_guards_are_pre_effect_and_strict() {
        let code = first_function_code(
            "function once(limit) { let total = 0.5; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
        );
        let (header_pc, backedge_pc) = canonical_loop(&code);
        let plan = native::plan_loop_region(
            &code,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::F64,
            false,
            false,
        )
        .expect("selected loop plan");
        let mut backend = JitBackend::new();
        backend.set_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        assert_eq!(
            backend.observe_loop_region(plan.key),
            LoopRegionAction::Compile
        );
        assert!(backend.compile_loop_region(&code, &plan));
        let entry = backend
            .compiled_loop_entry_for_test(plan.key)
            .expect("compiled loop")
            .compiled
            .entry;

        let mut context = Context::default();
        push_loop_test_frame(&mut context, code.clone());
        context.vm.frame_mut().pc = header_pc;
        context
            .vm
            .set_register(1, JsValue::new(js_string!("not a number")));
        context.vm.set_register(2, JsValue::new(10));
        context.vm.set_register(4, JsValue::new(0));

        context.active_jit_backend_id = backend.id().wrapping_add(1);
        let status = entry(&raw mut context);
        context.active_jit_backend_id = 0;
        assert_eq!(
            JitExit::decode(status),
            Some(JitExit {
                kind: JitExitKind::EntryRejected,
                reason: JitExitReason::EntryGuard,
                pc: header_pc,
            })
        );

        context.vm.frame_mut().pc = header_pc + 1;
        context.active_jit_backend_id = backend.id();
        let status = entry(&raw mut context);
        context.active_jit_backend_id = 0;
        context.vm.frame_mut().pc = header_pc;
        assert_eq!(
            JitExit::decode(status),
            Some(JitExit {
                kind: JitExitKind::EntryRejected,
                reason: JitExitReason::EntryGuard,
                pc: header_pc,
            })
        );

        let original_code = context.vm.frame().code_block.clone();
        context.vm.frame_mut().set_code_block(first_function_code(
            "function different(limit) { let total = 0.5; for (let i = 0; i < limit; i++) { total = total - i; } return total; }",
        ));
        context.active_jit_backend_id = backend.id();
        let status = entry(&raw mut context);
        context.active_jit_backend_id = 0;
        context.vm.frame_mut().set_code_block(original_code);
        assert_eq!(
            JitExit::decode(status),
            Some(JitExit {
                kind: JitExitKind::EntryRejected,
                reason: JitExitReason::EntryGuard,
                pc: header_pc,
            })
        );
        assert_eq!(context.vm.frame().loop_iteration_count, 0);
        assert!(context.vm.get_register(1).is_string());

        context.active_jit_backend_id = backend.id();
        let status = entry(&raw mut context);
        context.active_jit_backend_id = 0;
        assert_eq!(
            JitExit::decode(status),
            Some(JitExit {
                kind: JitExitKind::EntryRejected,
                reason: JitExitReason::ArgumentType,
                pc: header_pc,
            })
        );
        assert_eq!(context.vm.frame().pc, header_pc);
        assert_eq!(context.vm.frame().loop_iteration_count, 0);
        assert!(context.vm.get_register(1).is_string());

        context.vm.set_register(1, JsValue::new(0.5));
        context.set_instruction_budget(100);
        context.active_jit_backend_id = backend.id();
        let status = entry(&raw mut context);
        context.active_jit_backend_id = 0;
        assert_eq!(
            JitExit::decode(status),
            Some(JitExit {
                kind: JitExitKind::EntryRejected,
                reason: JitExitReason::EntryGuard,
                pc: header_pc,
            })
        );
        assert_eq!(context.instruction_budget_remaining(), Some(100));
        assert_eq!(context.vm.frame().loop_iteration_count, 0);
        context.vm.pop_frame();
    }

    #[test]
    fn jit_loop_compiler_budget_and_overflow_replay_preserve_native_state() {
        let code = first_function_code(
            "function once(limit) { let total = 0; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
        );
        let (header_pc, backedge_pc) = canonical_loop(&code);
        let plan = native::plan_loop_region(
            &code,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::I32,
            true,
            false,
        )
        .expect("integer loop plan");
        let add_pc = InstructionIterator::new(&code.bytecode)
            .find_map(|(pc, _, instruction)| {
                matches!(instruction, Instruction::Add { .. }).then_some(pc as u32)
            })
            .expect("add instruction");
        let mut backend = JitBackend::new();
        backend.set_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        assert_eq!(
            backend.observe_loop_region(plan.key),
            LoopRegionAction::Compile
        );
        assert!(backend.compile_loop_region(&code, &plan));
        let entry = backend
            .compiled_loop_entry_for_test(plan.key)
            .expect("compiled loop")
            .compiled
            .entry;

        let mut context = Context::default();
        push_loop_test_frame(&mut context, code.clone());
        context.vm.frame_mut().pc = header_pc;
        context.vm.set_register(1, JsValue::new(i32::MAX));
        context.vm.set_register(2, JsValue::new(2));
        context.vm.set_register(4, JsValue::new(0));
        context.set_instruction_budget(100);
        context.active_jit_backend_id = backend.id();
        let status = entry(&raw mut context);
        context.active_jit_backend_id = 0;
        assert_eq!(
            JitExit::decode(status),
            Some(JitExit {
                kind: JitExitKind::Deopt,
                reason: JitExitReason::IntegerOverflow,
                pc: add_pc,
            })
        );
        assert_eq!(context.vm.frame().pc, add_pc);
        assert_eq!(context.vm.get_register(1).as_i32(), Some(i32::MAX));
        assert_eq!(context.vm.get_register(4).as_i32(), Some(1));
        assert_eq!(context.instruction_budget_remaining(), Some(97));
        context.vm.pop_frame();

        let mut successful = Context::default();
        push_loop_test_frame(&mut successful, code.clone());
        successful.vm.frame_mut().pc = header_pc;
        successful.vm.set_register(1, JsValue::new(0));
        successful.vm.set_register(2, JsValue::new(10));
        successful.vm.set_register(4, JsValue::new(0));
        successful.set_instruction_budget(100);
        successful.active_jit_backend_id = backend.id();
        let status = entry(&raw mut successful);
        successful.active_jit_backend_id = 0;
        assert_eq!(
            JitExit::decode(status),
            Some(JitExit {
                kind: JitExitKind::Continuation,
                reason: JitExitReason::LoopExit,
                pc: plan.exits[0].resume_pc,
            })
        );
        assert_eq!(successful.vm.get_register(1).as_i32(), Some(45));
        assert_eq!(successful.instruction_budget_remaining(), Some(44));
        successful.vm.pop_frame();

        let mut exhausted = Context::default();
        push_loop_test_frame(&mut exhausted, code);
        exhausted.vm.frame_mut().pc = header_pc;
        exhausted.vm.set_register(1, JsValue::new(0));
        exhausted.vm.set_register(2, JsValue::new(10));
        exhausted.vm.set_register(4, JsValue::new(0));
        exhausted.set_instruction_budget(3);
        exhausted.active_jit_backend_id = backend.id();
        let status = entry(&raw mut exhausted);
        exhausted.active_jit_backend_id = 0;
        assert_eq!(status, JIT_BREAK_BIT);
        assert_eq!(
            exhausted.vm.jit_exit_pending,
            Some(JitExit {
                kind: JitExitKind::Budget,
                reason: JitExitReason::RuntimeLimit,
                pc: add_pc,
            })
        );
        assert_eq!(exhausted.vm.frame().pc, add_pc);
        assert_eq!(exhausted.vm.get_register(1).as_i32(), Some(0));
        assert_eq!(exhausted.vm.get_register(4).as_i32(), Some(1));
        assert_eq!(exhausted.instruction_budget_remaining(), Some(0));
        assert!(exhausted.vm.jit_pending.is_some());
        exhausted.vm.pop_frame();
    }

    #[test]
    fn jit_loop_compiler_deopts_i32_multiplication_that_would_produce_negative_zero() {
        let code = first_function_code(
            "function once(limit, factor) { let total = 0; for (let i = 0; i < limit; i++) { total = total * factor; } return total; }",
        );
        let (header_pc, backedge_pc) = canonical_loop(&code);
        let plan = native::plan_loop_region(
            &code,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::I32,
            false,
            false,
        )
        .expect("integer multiplication loop plan");
        let mut loop_register = None;
        let mut limit_register = None;
        let mut total_register = None;
        let mut factor_register = None;
        let mut multiply_pc = None;
        for (pc, _, instruction) in InstructionIterator::new(&code.bytecode) {
            if pc < header_pc as usize || pc > backedge_pc as usize {
                continue;
            }
            match instruction {
                Instruction::Inc { src, .. } => loop_register = Some(usize::from(src)),
                Instruction::JumpIfNotLessThan { rhs, .. } => {
                    limit_register = Some(usize::from(rhs));
                }
                Instruction::Mul { lhs, rhs, .. } => {
                    total_register = Some(usize::from(lhs));
                    factor_register = Some(usize::from(rhs));
                    multiply_pc = Some(pc as u32);
                }
                _ => {}
            }
        }
        let loop_register = loop_register.expect("loop register");
        let limit_register = limit_register.expect("limit register");
        let total_register = total_register.expect("total register");
        let factor_register = factor_register.expect("factor register");
        let multiply_pc = multiply_pc.expect("multiply pc");

        let mut backend = JitBackend::new();
        backend.set_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        assert_eq!(
            backend.observe_loop_region(plan.key),
            LoopRegionAction::Compile
        );
        assert!(backend.compile_loop_region(&code, &plan));
        let entry = backend
            .compiled_loop_entry_for_test(plan.key)
            .expect("compiled loop")
            .compiled
            .entry;

        let mut context = Context::default();
        push_loop_test_frame(&mut context, code);
        context.vm.frame_mut().pc = header_pc;
        for value in &plan.entry {
            context
                .vm
                .set_register(value.register as usize, JsValue::new(0));
        }
        context.vm.set_register(limit_register, JsValue::new(2));
        context.vm.set_register(factor_register, JsValue::new(-1));
        context.active_jit_backend_id = backend.id();
        let status = entry(&raw mut context);
        context.active_jit_backend_id = 0;
        assert_eq!(
            JitExit::decode(status),
            Some(JitExit {
                kind: JitExitKind::Deopt,
                reason: JitExitReason::IntegerOverflow,
                pc: multiply_pc,
            })
        );
        assert_eq!(context.vm.get_register(total_register).as_i32(), Some(0));
        assert_eq!(context.vm.get_register(loop_register).as_i32(), Some(1));
        context.vm.pop_frame();
    }

    #[test]
    fn jit_loop_compiler_revalidation_failure_is_terminal_and_uncached() {
        let code = first_function_code(
            "function once(limit) { let total = 0.5; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
        );
        let (header_pc, backedge_pc) = canonical_loop(&code);
        let mut plan = native::plan_loop_region(
            &code,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::F64,
            false,
            false,
        )
        .expect("selected loop plan");
        let key = plan.key;
        plan.instruction_pcs[0] = plan.instruction_pcs[0].saturating_add(1);

        let mut backend = JitBackend::new();
        backend.set_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        assert_eq!(backend.observe_loop_region(key), LoopRegionAction::Compile);
        assert!(!backend.compile_loop_region(&code, &plan));
        assert!(backend.compiled_loop_entry_for_test(key).is_none());
        assert_eq!(backend.observe_loop_region(key), LoopRegionAction::Closed);
        assert!(matches!(
            backend.loop_regions.get(&key),
            Some(LoopRegionState {
                kind: LoopRegionStateKind::Rejected {
                    reason: JitOsrRejectionReason::Lowering,
                },
                ..
            })
        ));
        assert_eq!(backend.stats().osr.compile_attempts, 1);
        assert_eq!(backend.stats().osr.compilations, 0);
        assert_eq!(backend.stats().osr.code_bytes, 0);
        assert_eq!(backend.stats().osr.rejections.lowering, 1);
    }

    #[test]
    fn jit_loop_scheduler_rejects_status_outside_cached_metadata() {
        let code = first_function_code(
            "function once(limit) { let total = 0.5; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
        );
        let (header_pc, backedge_pc) = canonical_loop(&code);
        let plan = native::plan_loop_region(
            &code,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::F64,
            false,
            false,
        )
        .expect("selected loop plan");
        let mut backend = JitBackend::new();
        backend.set_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        assert_eq!(
            backend.observe_loop_region(plan.key),
            LoopRegionAction::Compile
        );
        assert!(backend.compile_loop_region(&code, &plan));
        backend
            .loop_cache
            .get_mut(&plan.key)
            .expect("compiled cache entry")
            .resume_pc = plan.exits[0].resume_pc.saturating_add(1);

        let mut context = Context::default();
        push_loop_test_frame(&mut context, code);
        context.vm.frame_mut().pc = header_pc;
        context.vm.set_register(1, JsValue::new(0.5));
        context.vm.set_register(2, JsValue::new(2));
        context.vm.set_register(4, JsValue::new(0));
        context.active_jit_backend_id = backend.id();
        assert_eq!(
            backend.invoke_loop_region(plan.key, &mut context),
            JitLoopScheduleAction::Invalid
        );
        context.active_jit_backend_id = 0;
        context.vm.pop_frame();
        assert!(backend.is_compromised());
    }

    #[test]
    fn context_owned_jit_disables_backend_after_invalid_osr_metadata() {
        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        crate::Script::parse(
            crate::Source::from_bytes(
                "function once(limit) { Math.abs(limit); let total = 0.5; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
            ),
            None,
            &mut context,
        )
        .expect("parse definition")
        .evaluate(&mut context)
        .expect("define function");

        let evaluate_once = |context: &mut Context| {
            crate::Script::parse(crate::Source::from_bytes("once(3)"), None, context)
                .expect("parse call")
                .evaluate(context)
        };
        assert_eq!(
            evaluate_once(&mut context)
                .expect("prime loop artifact")
                .as_number(),
            Some(3.5)
        );
        context
            .with_jit_backend_mut(|backend| {
                assert_eq!(backend.loop_cache.len(), 1);
                backend
                    .loop_cache
                    .values_mut()
                    .next()
                    .expect("cached loop artifact")
                    .resume_pc += 1;
            })
            .expect("JIT backend");

        let error = evaluate_once(&mut context).expect_err("invalid metadata must abort JIT");
        assert!(matches!(
            error.as_engine(),
            Some(EngineError::Panic(error))
                if error.message() == "invalid JIT loop exit metadata"
        ));
        assert!(!context.jit_enabled());
        assert_eq!(context.active_jit_backend_id, 0);
        assert!(context.vm.jit_pending.is_none());
        assert!(context.vm.jit_exit_pending.is_none());
        assert_eq!(context.vm.frames.len(), 1);

        assert_eq!(
            evaluate_once(&mut context)
                .expect("continue in interpreter after backend removal")
                .as_number(),
            Some(3.5)
        );
    }

    #[test]
    fn context_owned_jit_contains_every_malformed_osr_status_class() {
        type FakeLoopEntry = extern "C" fn(*mut Context) -> u64;

        let cases: &[(&str, FakeLoopEntry)] = &[
            ("untagged status", malformed_loop_untagged),
            ("unknown exit kind", malformed_loop_unknown_kind),
            ("unknown exit reason", malformed_loop_unknown_reason),
            ("return exit", malformed_loop_return),
            ("call exit", malformed_loop_call),
            ("completion exit", malformed_loop_completion),
            ("budget exit", malformed_loop_budget),
            ("bad entry rejection", malformed_loop_entry_rejected),
            ("bad continuation", malformed_loop_continuation),
            ("bad deopt", malformed_loop_deopt),
            (
                "break without pending state",
                malformed_loop_break_without_pending,
            ),
            (
                "break without completion",
                malformed_loop_break_without_completion,
            ),
            ("break without exit", malformed_loop_break_without_exit),
            (
                "break with mismatched exit",
                malformed_loop_break_mismatched_exit,
            ),
        ];

        for &(label, fake_entry) in cases {
            let mut context = Context::default();
            context.enable_jit();
            context.set_jit_thresholds(JitThresholds {
                function_entries: u32::MAX,
                loop_backedges: 1,
            });
            crate::Script::parse(
                crate::Source::from_bytes(
                    "function once(limit) { Math.abs(limit); let total = 0.5; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
                ),
                None,
                &mut context,
            )
            .unwrap_or_else(|error| panic!("{label}: parse definition: {error}"))
            .evaluate(&mut context)
            .unwrap_or_else(|error| panic!("{label}: define function: {error}"));

            let evaluate_once = |context: &mut Context| {
                crate::Script::parse(crate::Source::from_bytes("once(3)"), None, context)
                    .expect("parse call")
                    .evaluate(context)
            };
            assert_eq!(
                evaluate_once(&mut context)
                    .unwrap_or_else(|error| panic!("{label}: prime loop artifact: {error}"))
                    .as_number(),
                Some(3.5),
                "{label}"
            );
            context
                .with_jit_backend_mut(|backend| {
                    assert_eq!(backend.loop_cache.len(), 1, "{label}");
                    backend
                        .loop_cache
                        .values_mut()
                        .next()
                        .expect("cached loop artifact")
                        .compiled
                        .entry = fake_entry;
                })
                .expect("JIT backend");

            let error = match evaluate_once(&mut context) {
                Ok(value) => {
                    panic!("{label}: malformed status must abort JIT, returned {value:?}")
                }
                Err(error) => error,
            };
            assert!(
                matches!(
                    error.as_engine(),
                    Some(EngineError::Panic(error))
                        if error.message() == "invalid JIT loop exit metadata"
                ),
                "{label}: {error}"
            );
            assert!(!context.jit_enabled(), "{label}");
            assert_eq!(context.active_jit_backend_id, 0, "{label}");
            assert!(context.vm.jit_pending.is_none(), "{label}");
            assert!(context.vm.jit_exit_pending.is_none(), "{label}");
            assert_eq!(context.vm.frames.len(), 1, "{label}");

            assert_eq!(
                evaluate_once(&mut context)
                    .unwrap_or_else(|error| panic!("{label}: interpreter recovery: {error}"))
                    .as_number(),
                Some(3.5),
                "{label}"
            );
        }
    }

    #[test]
    fn jit_loop_compiler_requires_the_exact_hot_observed_key() {
        let code = first_function_code(
            "function once(limit) { let total = 0; for (let i = 0; i < limit; i++) { total = total + i; } return total; }",
        );
        let (header_pc, backedge_pc) = canonical_loop(&code);
        let plan = native::plan_loop_region(
            &code,
            header_pc,
            backedge_pc,
            JitOsrRepresentation::I32,
            false,
            false,
        )
        .expect("integer loop plan");
        let mut backend = JitBackend::new();
        backend.set_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 2,
        });

        assert_eq!(
            backend.observe_loop_region(plan.key),
            LoopRegionAction::Cold
        );
        assert!(!backend.compile_loop_region(&code, &plan));
        assert!(backend.compiled_loop_entry_for_test(plan.key).is_none());
        assert_eq!(backend.stats().osr.compile_attempts, 0);
        assert_eq!(backend.stats().osr.compilations, 0);
        assert_eq!(backend.stats().osr.code_bytes, 0);
    }

    #[test]
    fn jit_loop_region_state_is_bounded_without_forgetting_exact_keys() {
        let mut backend = JitBackend::new();
        backend.enable_diagnostics(JitDiagnosticLimits::default());
        backend.set_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 2,
        });

        for code_id in 0..MAX_LOOP_REGION_STATES as u64 {
            assert_eq!(
                backend.observe_loop_region(loop_key(code_id, 10)),
                LoopRegionAction::Cold
            );
        }
        assert_eq!(backend.loop_regions.len(), MAX_LOOP_REGION_STATES);

        let retained = loop_key(0, 10);
        assert_eq!(
            backend.observe_loop_region(retained),
            LoopRegionAction::Compile,
            "a full table must not suppress an already-retained exact key"
        );
        assert_eq!(
            backend.observe_loop_region(loop_key(999, 10)),
            LoopRegionAction::Suppressed(JitOsrSuppressionReason::RegionCapacity)
        );
        assert_eq!(backend.loop_regions.len(), MAX_LOOP_REGION_STATES);

        assert!(backend.reject_loop_region(retained, JitOsrRejectionReason::InvalidControlFlow));
        assert_eq!(
            backend.observe_loop_region(retained),
            LoopRegionAction::Closed
        );
        assert_eq!(backend.loop_regions.len(), MAX_LOOP_REGION_STATES);

        let counters = backend.stats().osr;
        assert_eq!(counters.cache_requests, 67);
        assert_eq!(counters.cache_hits, 2);
        assert_eq!(counters.cache_misses, 65);
        assert_eq!(counters.hotness_crossings, 1);
        assert_eq!(counters.suppressions.region_capacity, 1);
        assert_eq!(counters.rejections.invalid_control_flow, 1);
        assert_eq!(
            backend.diagnostic_snapshot().expect("diagnostics").osr,
            counters
        );
    }

    #[test]
    fn context_owned_jit_loop_state_is_bounded_through_production_scheduler() {
        use std::fmt::Write as _;

        let mut context = Context::default();
        context.enable_jit();
        context.set_jit_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });

        let mut definitions = String::new();
        for index in 0..=MAX_LOOP_REGION_STATES {
            write!(
                definitions,
                "function bounded{index}(limit) {{ Math.abs(limit); let total = 0; for (let i = 0; i < limit; i++) {{ total = total + i; }} return total; }}"
            )
            .expect("write source");
        }
        let script =
            crate::Script::parse(crate::Source::from_bytes(&definitions), None, &mut context)
                .expect("parse definitions");
        let top_level = script.codeblock(&mut context).expect("compile definitions");
        let function_codes = top_level
            .global_fns
            .iter()
            .map(|binding| {
                top_level
                    .constant_function(binding.function_index as usize)
                    .clone()
            })
            .collect::<Vec<_>>();
        assert_eq!(function_codes.len(), MAX_LOOP_REGION_STATES + 1);
        for (index, code) in function_codes.iter().enumerate() {
            assert_eq!(
                code.name().to_std_string_escaped(),
                format!("bounded{index}")
            );
        }
        script
            .evaluate(&mut context)
            .expect("define bounded functions");

        let evaluate = |index: usize, context: &mut Context| {
            let call = format!("bounded{index}(3)");
            crate::Script::parse(crate::Source::from_bytes(&call), None, context)
                .expect("parse bounded call")
                .evaluate(context)
                .expect("evaluate bounded call")
        };
        for index in 0..MAX_LOOP_REGION_STATES {
            assert_eq!(evaluate(index, &mut context).as_i32(), Some(3));
        }

        let suppressed_code_id = function_codes[MAX_LOOP_REGION_STATES].debug_id;
        let before_suppressed = context
            .with_jit_backend(|backend| {
                assert_eq!(backend.loop_regions.len(), MAX_LOOP_REGION_STATES);
                assert_eq!(backend.loop_plans.len(), MAX_LOOP_REGION_STATES);
                assert_eq!(backend.loop_cache.len(), MAX_LOOP_REGION_STATES);
                assert!(backend.loop_regions.values().all(|state| matches!(
                    state,
                    LoopRegionState {
                        kind: LoopRegionStateKind::Ready,
                        ..
                    }
                )));
                assert!(
                    backend
                        .loop_regions
                        .keys()
                        .all(|key| key.code_id != suppressed_code_id)
                );
                backend.stats()
            })
            .expect("JIT backend");
        assert_eq!(
            evaluate(MAX_LOOP_REGION_STATES, &mut context).as_i32(),
            Some(3)
        );
        let after_suppressed = context
            .with_jit_backend(|backend| {
                assert_eq!(backend.loop_regions.len(), MAX_LOOP_REGION_STATES);
                assert_eq!(backend.loop_plans.len(), MAX_LOOP_REGION_STATES);
                assert_eq!(backend.loop_cache.len(), MAX_LOOP_REGION_STATES);
                assert!(
                    backend
                        .loop_regions
                        .keys()
                        .all(|key| key.code_id != suppressed_code_id)
                );
                backend.stats()
            })
            .expect("JIT backend");
        assert_eq!(
            after_suppressed.osr.suppressions.region_capacity
                - before_suppressed.osr.suppressions.region_capacity,
            1
        );
        assert_eq!(
            after_suppressed.osr.compilations,
            before_suppressed.osr.compilations
        );
        // The loop that got no region enters the boxed tier.
        assert_eq!(
            after_suppressed.osr.entries,
            before_suppressed.osr.entries + 1
        );
        assert_eq!(
            after_suppressed.compilations,
            before_suppressed.compilations + 1
        );

        assert_eq!(evaluate(0, &mut context).as_i32(), Some(3));
        let reused = context.jit_stats().expect("JIT was enabled");
        assert_eq!(reused.osr.compilations, after_suppressed.osr.compilations);
        assert_eq!(reused.osr.entries, after_suppressed.osr.entries + 1);
        assert_eq!(reused.osr.cache_hits, after_suppressed.osr.cache_hits + 1);
    }

    #[test]
    fn jit_loop_region_circuit_breakers_suppress_only_future_new_sites() {
        let mut slow = JitBackend::new();
        slow.enable_diagnostics(JitDiagnosticLimits::default());
        slow.set_thresholds(JitThresholds {
            function_entries: u32::MAX,
            loop_backedges: 1,
        });
        let retained = loop_key(1, 10);
        assert_eq!(
            slow.observe_loop_region(retained),
            LoopRegionAction::Compile
        );
        slow.record_loop_compile_attempt();
        assert!(slow.record_loop_compile_result(false, 64, COMPILE_ATTEMPT_SAFETY_NS + 1));
        assert_eq!(
            slow.observe_loop_region(loop_key(2, 10)),
            LoopRegionAction::Suppressed(JitOsrSuppressionReason::CompileTime)
        );
        assert!(slow.loop_regions.contains_key(&retained));
        assert!(!slow.loop_regions.contains_key(&loop_key(2, 10)));
        assert_eq!(slow.stats().osr.compile_attempts, 1);
        assert_eq!(slow.stats().osr.compilations, 0);
        assert_eq!(
            slow.stats().osr.compile_time_ns,
            COMPILE_ATTEMPT_SAFETY_NS + 1
        );
        assert_eq!(slow.stats().osr.code_bytes, 0);
        assert_eq!(slow.stats().osr.suppressions.compile_time, 1);
        assert_eq!(slow.stats().resources.slow_attempt, 1);

        let mut work = JitBackend::new();
        work.stats.resources.compile_work_units = MAX_COMPILER_IR_INSTRUCTIONS;
        let unseen = loop_key(3, 10);
        assert_eq!(
            work.observe_loop_region(unseen),
            LoopRegionAction::Suppressed(JitOsrSuppressionReason::CompileWork)
        );
        assert!(!work.loop_regions.contains_key(&unseen));
        assert_eq!(work.stats().osr.suppressions.compile_work, 1);
        assert_eq!(work.stats().resources.compile_work, 1);

        let mut bytes = JitBackend::new();
        assert!(!bytes.record_loop_compile_result(true, MAX_LOOP_CODE_BYTES + 1, 1));
        assert_eq!(
            bytes.observe_loop_region(loop_key(3, 10)),
            LoopRegionAction::Suppressed(JitOsrSuppressionReason::CodeBytes)
        );
        assert!(bytes.loop_regions.is_empty());
        assert_eq!(bytes.stats().osr.compilations, 0);
        assert_eq!(bytes.stats().osr.code_bytes, 0);
        assert_eq!(bytes.stats().osr.suppressions.code_bytes, 1);
        assert_eq!(bytes.stats().resources.payload_overrun_retirements, 1);
        assert_eq!(bytes.stats().resources.code_bytes, 1);
    }

    #[test]
    fn jit_loop_diagnostics_observe_boxed_loop_prefix_and_respect_zero_cap() {
        let source = "function blocked(limit) { let total = 0; for (let i = 0; i < limit; i++) { total = (total + i) & 255; } return total; } let answer = 0; for (let call = 0; call < 40; call++) answer = blocked(10); answer";
        let run = |loop_records| {
            let mut context = Context::default();
            context.enable_jit_diagnostics(JitDiagnosticLimits {
                loop_records,
                ..JitDiagnosticLimits::default()
            });
            let script =
                crate::Script::parse(crate::Source::from_bytes(source), None, &mut context)
                    .expect("parse");
            assert_eq!(
                script.evaluate(&mut context).expect("evaluate").as_i32(),
                Some(45)
            );
            context
                .jit_diagnostic_snapshot()
                .expect("diagnostics enabled")
        };

        let retained = run(8);
        let blocked = retained
            .loop_records
            .iter()
            .find(|record| record.hotness_crossings == 1)
            .expect("boxed callee loop record");
        assert_eq!(blocked.backedges, 256, "record: {blocked:?}");
        assert_eq!(blocked.closed_entry_backedges, 0, "record: {blocked:?}");
        assert_eq!(retained.dropped_loop_observations, 0);

        let zero = run(0);
        assert_eq!(zero.loop_records.len(), 0);
        assert_eq!(zero.dropped_loop_observations, 296);
    }

    #[test]
    fn jit_interpreted_storage_diagnostics_are_exact_bounded_and_source_free() {
        let source = "function readStorage(object, array, key) { let total = 0; for (let index = 0; index < 4; index++) { total += object.distinctive_private_storage_name; total += array[index]; total += object[key]; total += array.length; } return total; } readStorage({ distinctive_private_storage_name: 3 }, [1, 2, 3, 4], 'distinctive_private_storage_name')";
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(crate::Source::from_bytes(source), None, &mut context)
            .expect("parse");
        assert_eq!(
            script.evaluate(&mut context).expect("evaluate").as_i32(),
            Some(50)
        );

        let snapshot = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics enabled");
        let record = |kind| {
            snapshot
                .storage_records
                .iter()
                .find(|record| record.kind == kind)
                .unwrap_or_else(|| panic!("missing {kind:?} record: {snapshot:?}"))
        };

        let named = record(JitStorageSiteKind::Named);
        assert_eq!(named.executions, 4, "record: {named:?}");
        assert_eq!(named.inline_cache_hits, 3, "record: {named:?}");
        assert_eq!(named.inline_cache_misses, 1, "record: {named:?}");
        assert_eq!(named.inline_cache_not_applicable, 0, "record: {named:?}");

        let dense = record(JitStorageSiteKind::Dense);
        assert_eq!(dense.executions, 4, "record: {dense:?}");
        assert_eq!(dense.inline_cache_hits, 3, "record: {dense:?}");
        assert_eq!(dense.inline_cache_misses, 1, "record: {dense:?}");
        assert_eq!(dense.inline_cache_not_applicable, 0, "record: {dense:?}");

        let computed = record(JitStorageSiteKind::Computed);
        assert_eq!(computed.executions, 4, "record: {computed:?}");
        assert_eq!(computed.inline_cache_hits, 0, "record: {computed:?}");
        assert_eq!(computed.inline_cache_misses, 0, "record: {computed:?}");
        assert_eq!(
            computed.inline_cache_not_applicable, 4,
            "record: {computed:?}"
        );

        let length = record(JitStorageSiteKind::Length);
        assert_eq!(length.executions, 4, "record: {length:?}");
        assert_eq!(length.inline_cache_hits, 0, "record: {length:?}");
        assert_eq!(length.inline_cache_misses, 0, "record: {length:?}");
        assert_eq!(length.inline_cache_not_applicable, 4, "record: {length:?}");

        assert_eq!(snapshot.storage_records.len(), 4, "snapshot: {snapshot:?}");
        assert_eq!(snapshot.dropped_storage_observations, 0);
        let serialized = serde_json::to_string(&snapshot).expect("serialize diagnostics");
        assert!(!serialized.contains("distinctive_private_storage_name"));
    }

    #[test]
    fn jit_storage_diagnostics_observe_denied_dormant_frames_and_respect_zero_cap() {
        let source = "function blocked(object) { return object.distinctive_private_dormant_storage | 0; } const object = { distinctive_private_dormant_storage: 7 }; let answer = 0; for (let call = 0; call < 40; call++) answer = blocked(object); answer";
        let run = |storage_records| {
            let mut context = Context::default();
            context.enable_jit_diagnostics(JitDiagnosticLimits {
                storage_records,
                ..JitDiagnosticLimits::default()
            });
            let script =
                crate::Script::parse(crate::Source::from_bytes(source), None, &mut context)
                    .expect("parse");
            assert_eq!(
                script.evaluate(&mut context).expect("evaluate").as_i32(),
                Some(7)
            );
            context
                .jit_diagnostic_snapshot()
                .expect("diagnostics enabled")
        };

        let retained = run(8);
        assert_eq!(retained.storage_records.len(), 1, "snapshot: {retained:?}");
        let named = &retained.storage_records[0];
        assert_eq!(named.kind, JitStorageSiteKind::Named);
        assert_eq!(named.executions, 40, "record: {named:?}");
        assert_eq!(named.inline_cache_hits, 39, "record: {named:?}");
        assert_eq!(named.inline_cache_misses, 1, "record: {named:?}");

        let zero = run(0);
        assert!(zero.storage_records.is_empty(), "snapshot: {zero:?}");
        assert_eq!(zero.dropped_storage_observations, 40);
        let serialized = serde_json::to_string(&retained).expect("serialize diagnostics");
        assert!(!serialized.contains("distinctive_private_dormant_storage"));
    }

    #[test]
    fn context_owned_jit_runs_native_integer_loop() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum(n) { let total = 0; for (let i = 0; i < n; i++) { total = total + i; } return total; } let answer = 0; for (let j = 0; j < 80; j++) { answer = sum(10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(45));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
    }

    #[test]
    fn wrapping_affine_range_matches_naive_i32_iterations() {
        let cases = [
            (-17, 1_000, i32::MAX - 7, -3, 7),
            (0, 10_000, 0, 3, 7),
            (19, 276, i32::MIN + 11, 0, -91),
            (-300, -43, -1, 1, i32::MIN),
            (42, 42, 123, -1, 5),
            (42, -1, 123, -1, 5),
        ];

        for (start, end, initial, multiplier, offset) in cases {
            let mut expected = initial;
            for index in start..end {
                expected = expected.wrapping_add(index);
                expected = expected.wrapping_mul(multiplier);
                expected = expected.wrapping_sub(offset);
            }
            assert_eq!(
                native::wrapping_affine_range_i32(start, end, initial, multiplier, offset),
                expected,
                "start={start}, end={end}, initial={initial}, multiplier={multiplier}, offset={offset}"
            );
        }
    }

    #[test]
    fn context_owned_jit_bulk_reduces_wrapping_affine_integer_loop() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "const affineStart = -17; let affineLimit = 1000; const affineInitial = 2147483640; function affineRun() { let accumulator = affineInitial; for (let index = affineStart; index < affineLimit; index++) { accumulator = (accumulator + index) | 0; accumulator = (accumulator * -3) | 0; accumulator = (accumulator - 7) | 0; } return accumulator; } let affineAnswer = 0; for (let warmup = 0; warmup < 80; warmup++) { affineAnswer = affineRun(); } affineAnswer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        let expected = native::wrapping_affine_range_i32(-17, 1_000, 2_147_483_640, -3, 7);
        assert_eq!(result.as_i32(), Some(expected));

        boa_gc::force_collect();
        let after_gc =
            crate::Script::parse(crate::Source::from_bytes("affineRun()"), None, &mut context)
                .expect("parse after GC");
        assert_eq!(
            after_gc
                .evaluate(&mut context)
                .expect("evaluate after GC")
                .as_i32(),
            Some(expected)
        );

        let no_iterations = crate::Script::parse(
            crate::Source::from_bytes("affineLimit = -100; affineRun()"),
            None,
            &mut context,
        )
        .expect("parse empty range");
        assert_eq!(
            no_iterations
                .evaluate(&mut context)
                .expect("evaluate empty range")
                .as_i32(),
            Some(2_147_483_640),
            "an initially false loop must preserve its accumulator"
        );

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(
            diagnostics.native_storage.affine_range_hits > 0,
            "diagnostics: {diagnostics:?}"
        );
        assert_eq!(
            diagnostics.native_storage.affine_iterations,
            diagnostics.native_storage.affine_range_hits * 1_017,
            "one range must represent every source iteration: {diagnostics:?}"
        );
    }

    #[test]
    fn context_owned_jit_affine_reduction_preserves_loop_body_effects() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "const effectAffineLimit = 10; function affineWithEffects() { let accumulator = 1; let effects = 0; for (let index = 0; index < effectAffineLimit; index++) { accumulator = (accumulator + index) | 0; accumulator = (accumulator * 3) | 0; accumulator = (accumulator - 7) | 0; effects = (effects + 1) | 0; } return accumulator + effects; } let effectAffineAnswer = 0; for (let warmup = 0; warmup < 80; warmup++) { effectAffineAnswer = affineWithEffects(); } effectAffineAnswer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        let expected = native::wrapping_affine_range_i32(0, 10, 1, 3, 7) + 10;
        assert_eq!(result.as_i32(), Some(expected));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert_eq!(
            diagnostics.native_storage.affine_range_hits, 0,
            "effectful loop bodies must retain ordinary iteration: {diagnostics:?}"
        );
    }

    #[test]
    fn context_owned_jit_runs_native_floating_point_loop() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum(n) { let total = 0.5; for (let i = 0; i < n; i++) { total = total + 0.25; } return total; } let answer = 0; for (let j = 0; j < 80; j++) { answer = sum(10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_number(), Some(3.0));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_loads_typed_array_elements_without_leaving() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let result = context
            .eval(crate::Source::from_bytes(
                "function sum(values, n) { let total = 0; for (let i = 0; i < n; i++) { total = total + values[i]; } return total; } let values = new Int32Array([1, 2, 3]); let answer = 0; for (let j = 0; j < 80; j++) { answer = sum(values, 3); } answer",
            ))
            .expect("evaluate");
        assert_eq!(result.as_i32(), Some(6));

        let diagnostics = context.jit_diagnostic_snapshot().expect("JIT was enabled");
        let storage = diagnostics.native_storage;
        assert!(storage.dense_loads > 0, "{diagnostics:?}");
        assert_eq!(storage.dense_guard_misses, 0, "{diagnostics:?}");
    }

    #[test]
    fn context_owned_jit_runs_native_dense_integer_array_load() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum(values, n) { let total = 0; for (let i = 0; i < n; i++) { total = total + values[i]; } return total; } let values = [1, 2, 3]; let answer = 0; for (let j = 0; j < 80; j++) { answer = sum(values, 3); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(6));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
    }

    #[test]
    fn backedge_heat_alone_does_not_promote_scalar_or_kernel_loops() {
        use crate::vm::JitAdmissionState::{Allowed, AllowedBoxed, AllowedKernelLoop};

        let mut backend = JitBackend::new();
        backend.thresholds.loop_backedges = 1;
        for (body, state) in [
            // A cold IC alone cannot justify an early dense integer specialization.
            ("sum = (sum + values[i]) | 0;", AllowedKernelLoop),
            ("sum = (sum + i) | 0;", Allowed),
            ("sum = (sum + add(i)) | 0;", AllowedKernelLoop),
            ("sum = (sum + values[i + 1]) | 0;", AllowedKernelLoop),
            ("sum = (sum + values[i & 1]) | 0;", AllowedBoxed),
        ] {
            let code = first_function_code(&format!(
                "const values = [1, 2]; const n = 2;
                 function run() {{
                     let sum = 0;
                     for (let i = 0; i < n; i++) {{ {body} }}
                     return sum;
                 }}"
            ));
            assert!(backend.admit_function_entry(&code));
            backend.thresholds.function_entries = 32;
            assert!(!backend.is_function_hot(&code));
            code.record_jit_loop_backedge(backend.id);
            assert_eq!(code.jit_admission(backend.id), state, "{body}");
            assert_eq!(
                backend.is_function_hot(&code),
                state == AllowedBoxed,
                "{body}"
            );
            backend.thresholds.function_entries = u32::MAX;
            assert!(!backend.is_function_hot(&code));
        }
    }

    #[test]
    fn calls_outside_a_loop_do_not_trigger_early_inlining() {
        let mut backend = JitBackend::new();
        let code = first_function_code(
            "function run(n) {
                let sum = f(n);
                for (let i = 0; i < n; ++i) sum = (sum + i) | 0;
                return f(sum);
            }",
        );
        assert!(backend.admit_function_entry(&code));
        assert_eq!(
            code.jit_admission(backend.id),
            crate::vm::JitAdmissionState::Allowed
        );
    }

    #[test]
    fn indexed_reads_outside_a_loop_do_not_request_a_kernel() {
        let mut backend = JitBackend::new();
        let code = first_function_code(
            "function run(values, n) {
                let sum = values[0];
                for (let i = 0; i < n; ++i) sum = (sum + i) | 0;
                return sum + values[n];
            }",
        );
        assert!(backend.admit_function_entry(&code));
        assert_eq!(
            code.jit_admission(backend.id),
            crate::vm::JitAdmissionState::Allowed
        );
    }

    fn indexed_sum_context(values: &str) -> Context {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        context
            .eval(crate::Source::from_bytes(&format!(
                "const values = {values}; const n = values.length;
                 function sum() {{
                     let checksum = 0;
                     for (let r = 0; r < 1500; r++) {{
                         let s = 0;
                         for (let i = 0; i < n; i++) s = (s + values[i]) | 0;
                         checksum = (checksum + s) | 0;
                     }}
                     return checksum;
                 }}"
            )))
            .unwrap();
        context
    }

    #[test]
    fn hot_indexed_sum_keeps_non_integer_arrays_on_the_boxed_path() {
        let mut context = indexed_sum_context("[1.5, 2.5]");
        let result = context
            .eval(crate::Source::from_bytes("sum() + sum()"))
            .unwrap();
        assert_eq!(result.as_i32(), Some(9000));
        let stats = context.jit_diagnostic_snapshot().unwrap();
        assert_eq!(stats.osr.entries, 2);
        assert_eq!(stats.native_storage.dense_guard_misses, 0);
    }

    #[test]
    fn hot_indexed_sum_fuses_on_second_call_and_resumes_at_holes() {
        let mut context = indexed_sum_context("[2147483647, 1, 7, -2]");
        for _ in 0..2 {
            let result = context.eval(crate::Source::from_bytes("sum()")).unwrap();
            assert_eq!(result.as_i32(), Some(7500));
        }
        let storage = context.jit_diagnostic_snapshot().unwrap().native_storage;
        assert_eq!(storage.dense_guard_hits, 1500);
        assert_eq!(storage.dense_loads, 6000);

        let result = context
            .eval(crate::Source::from_bytes(
                "delete values[2];
                 let reads = 0;
                 Object.setPrototypeOf(values, { get 2() { reads++; return 9; } });
                 sum() + reads",
            ))
            .unwrap();
        assert_eq!(result.as_i32(), Some(12000));
    }

    #[test]
    fn hot_indexed_ranges_can_stop_inside_one_fused_loop() {
        use crate::{Source, vm::clock_probe};
        use std::time::{Duration, Instant};

        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        context
            .eval(Source::from_bytes(
                "const n = 16384;
                 const values = [];
                 for (let i = 0; i < n; i++) values[i] = i;
                 const needle = n - 1;
                 function sum() {
                     let s = 0;
                     for (let i = 0; i < n; i++) s = (s + values[i]) | 0;
                     return s;
                 }
                 function find() {
                     let found = 0;
                     for (let i = 0; i < values.length; i++) {
                         if (values[i] === needle) { found += i; break; }
                     }
                     return found;
                 }",
            ))
            .unwrap();

        for (call, expected) in [("sum()", 134_209_536), ("find()", 16_383)] {
            let evaluate = |context: &mut Context| context.eval(Source::from_bytes(call));
            assert_eq!(evaluate(&mut context).unwrap().as_i32(), Some(expected));
            let before = context.jit_diagnostic_snapshot().unwrap().native_storage;
            assert_eq!(evaluate(&mut context).unwrap().as_i32(), Some(expected));
            let after = context.jit_diagnostic_snapshot().unwrap().native_storage;
            assert_eq!(after.dense_loads - before.dense_loads, 16_384, "{call}");

            let poll = clock_probe::wait_for_jit_loop();
            clock_probe::start(Some(4));
            context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(10)));
            let result = evaluate(&mut context);
            clock_probe::finish();
            context.replace_execution_deadline(None);
            poll.try_recv()
                .expect("must poll inside the compiled range");
            assert_eq!(
                result.unwrap_err().as_engine(),
                Some(&EngineError::ExecutionDeadlineExceeded)
            );
            assert_eq!(evaluate(&mut context).unwrap().as_i32(), Some(expected));
        }
    }

    #[test]
    fn context_owned_jit_bulk_sums_dense_integer_array() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "const bulkValues = [2147483647, 1, 7, -2]; const bulkLength = 4; function bulkSum(runs) { let checksum = 0; for (let run = 0; run < runs; run++) { let sum = 0; for (let index = 0; index < bulkLength; index++) { sum = (sum + bulkValues[index]) | 0; } checksum = (checksum + sum) | 0; } return checksum; } let answer = 0; for (let warmup = 0; warmup < 80; warmup++) { answer = bulkSum(10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(50));

        boa_gc::force_collect();
        let after_gc =
            crate::Script::parse(crate::Source::from_bytes("bulkSum(10)"), None, &mut context)
                .expect("parse after GC");
        let result = after_gc.evaluate(&mut context).expect("evaluate after GC");
        assert_eq!(result.as_i32(), Some(50));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.native_storage.dense_guard_hits > 0);
        assert_eq!(diagnostics.native_storage.dense_guard_misses, 0);
        assert_eq!(
            diagnostics.native_storage.dense_loads,
            diagnostics.native_storage.dense_guard_hits * 4,
            "one range guard should cover four dense values: {diagnostics:?}"
        );
    }

    #[test]
    fn context_owned_jit_bulk_integer_sum_deopts_before_observable_coercion() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let setup = crate::Script::parse(
            crate::Source::from_bytes(
                "const mutableBulkValues = [1, 2, 3]; const mutableBulkLength = 3; function mutableBulkSum(runs) { let checksum = 0; for (let run = 0; run < runs; run++) { let sum = 0; for (let index = 0; index < mutableBulkLength; index++) { sum = (sum + mutableBulkValues[index]) | 0; } checksum = (checksum + sum) | 0; } return checksum; } let warm = 0; for (let warmup = 0; warmup < 80; warmup++) { warm = mutableBulkSum(10); } warm",
            ),
            None,
            &mut context,
        )
        .expect("parse setup");
        let result = setup.evaluate(&mut context).expect("evaluate setup");
        assert_eq!(result.as_i32(), Some(60));
        let warm_storage = context.jit_diagnostic_snapshot().unwrap().native_storage;
        assert!(warm_storage.dense_guard_hits > 0);
        assert_eq!(warm_storage.dense_loads, warm_storage.dense_guard_hits * 3);

        let changed = crate::Script::parse(
            crate::Source::from_bytes(
                "let coercions = 0; mutableBulkValues[1] = { valueOf() { coercions += 1; return 4; } }; const changed = mutableBulkSum(1); changed * 10 + coercions",
            ),
            None,
            &mut context,
        )
        .expect("parse changed storage");
        let result = changed
            .evaluate(&mut context)
            .expect("evaluate changed storage");
        assert_eq!(result.as_i32(), Some(81));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.deopts >= 1, "stats: {stats:?}");
        let diagnostics = context.jit_diagnostic_snapshot().unwrap();
        assert!(diagnostics.native_storage.dense_guard_misses > warm_storage.dense_guard_misses);
        assert!(
            diagnostics
                .exit_records
                .iter()
                .any(|exit| exit.reason == JitExitReason::DenseElement)
        );
    }

    #[test]
    fn context_owned_jit_indexed_sum_preserves_loop_body_effects() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "const effectValues = [1, 2, 3]; const effectLength = 3; function sumWithEffects(runs) { let checksum = 0; let effects = 0; for (let run = 0; run < runs; run++) { let sum = 0; for (let index = 0; index < effectLength; index++) { sum = (sum + effectValues[index]) | 0; effects += 1; } checksum = (checksum + sum) | 0; } return checksum + effects; } let answer = 0; for (let warmup = 0; warmup < 80; warmup++) { answer = sumWithEffects(10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(90));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.native_storage.dense_guard_hits > 0);
        assert_eq!(
            diagnostics.native_storage.dense_loads, diagnostics.native_storage.dense_guard_hits,
            "effectful loop bodies must retain one guard per load: {diagnostics:?}"
        );
    }

    #[test]
    fn context_owned_jit_preserves_dense_integer_payload_bits() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function read(values, index, n) { let result = 0; for (let i = 0; i < n; i++) { result = values[index]; } return result; } let values = [-2147483648, -1, 0, 2147483647]; let answer = 0; for (let j = 0; j < 80; j++) { answer = read(values, 0, 3); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(i32::MIN));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_runs_native_dense_floating_array_load() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum(values, n) { let total = 0.5; for (let i = 0; i < n; i++) { total = total + values[i]; } return total; } let values = [1.25, 2.5, 3.75]; let answer = 0; for (let j = 0; j < 80; j++) { answer = sum(values, 3); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_number(), Some(8.0));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_preserves_dense_floating_nan() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function read(values, n) { let result = 0.5; for (let i = 0; i < n; i++) { result = values[0]; } return result; } let values = [NaN]; let answer = 0; for (let j = 0; j < 80; j++) { answer = read(values, 3); } answer !== answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_boolean(), Some(true));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_deopts_dense_floating_load_on_hole() {
        let mut context = Context::default();
        context.enable_jit();

        let setup = crate::Script::parse(
            crate::Source::from_bytes(
                "function sumFloat(values, n) { let total = 0.5; for (let i = 0; i < n; i++) { total = total + values[i]; } return total; } let floatValues = [1.25, 2.5]; let warm = 0; for (let i = 0; i < 80; i++) { warm = sumFloat(floatValues, 2); } warm",
            ),
            None,
            &mut context,
        )
        .expect("parse setup");
        setup.evaluate(&mut context).expect("setup");

        let hole = crate::Script::parse(
            crate::Source::from_bytes(
                "delete floatValues[0]; let result = sumFloat(floatValues, 2); result !== result",
            ),
            None,
            &mut context,
        )
        .expect("parse hole case");
        let result = hole.evaluate(&mut context).expect("evaluate hole case");
        assert_eq!(result.as_boolean(), Some(true));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.deopts >= 1, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_runs_native_monomorphic_property_load() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum(object, n) { let total = 0; for (let i = 0; i < n; i++) { total = total + object.value; } return total; } let object = { value: 3 }; let answer = 0; for (let j = 0; j < 80; j++) { answer = sum(object, 10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(30));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_runs_native_monomorphic_length_load() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function sumLength(object, n) { let total = 0; for (let i = 0; i < n; i++) { total = total + object.length; } return total; } let object = { length: 3 }; let answer = 0; for (let j = 0; j < 80; j++) { answer = sumLength(object, 10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(30));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_deopts_intrinsic_array_length_to_interpreter() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function sumLength(array, n) { let total = 0; for (let i = 0; i < n; i++) { total = total + array.length; } return total; } let array = [1, 2, 3]; let answer = 0; for (let j = 0; j < 80; j++) { answer = sumLength(array, 10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(30));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert!(stats.deopts >= 1, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_scans_readonly_indexed_objects() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "const list = { length: 3 }; const first = {}; const needle = {}; const last = {}; Object.defineProperty(list, 0, { value: first, enumerable: true, configurable: true }); Object.defineProperty(list, 1, { value: needle, enumerable: true, configurable: true }); Object.defineProperty(list, 2, { value: last, enumerable: true, configurable: true }); function find(list, needle, runs) { let checksum = 0; for (let run = 0; run < runs; run++) { for (let index = 0; index < list.length; index++) { if (list[index] === needle) { checksum += index; break; } } } return checksum; } let answer = 0; for (let warmup = 0; warmup < 80; warmup++) { answer = find(list, needle, 10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(10));

        boa_gc::force_collect();
        let after_gc = crate::Script::parse(
            crate::Source::from_bytes("find(list, needle, 10)"),
            None,
            &mut context,
        )
        .expect("parse after GC");
        let result = after_gc.evaluate(&mut context).expect("evaluate after GC");
        assert_eq!(result.as_i32(), Some(10));

        let no_match = crate::Script::parse(
            crate::Source::from_bytes("const missing = {}; find(list, missing, 10)"),
            None,
            &mut context,
        )
        .expect("parse no-match scan");
        let result = no_match
            .evaluate(&mut context)
            .expect("evaluate no-match scan");
        assert_eq!(result.as_i32(), Some(0));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.native_storage.dense_guard_hits > 0);
        assert!(
            diagnostics.native_storage.dense_loads > diagnostics.native_storage.dense_guard_hits,
            "one guarded scan should cover multiple indexed loads: {diagnostics:?}"
        );
        assert_eq!(
            diagnostics.native_storage.dense_guard_hits,
            diagnostics.native_storage.named_loads
        );
    }

    #[test]
    fn hot_indexed_scan_promotes_after_osr_and_polls_after_late_interrupt_attachment() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        context
            .eval(crate::Source::from_bytes(
                "const list = {length: 64};
                 for (let i = 0; i < list.length; i++) {
                     Object.defineProperty(list, i, {value: {index: i}, configurable: true});
                 }
                 const needle = list[50];
                 function find() {
                     let checksum = 0;
                     for (let r = 0; r < 100; r++) {
                         for (let i = 0; i < list.length; i++) {
                             if (list[i] === needle) { checksum += i; break; }
                         }
                     }
                     return checksum;
                 }",
            ))
            .unwrap();
        let find = |context: &mut Context| {
            let result = context.eval(crate::Source::from_bytes("find()")).unwrap();
            assert_eq!(result.as_i32(), Some(5000));
        };
        find(&mut context);
        let first = context.jit_diagnostic_snapshot().unwrap();
        assert_eq!(first.osr.entries, 1);
        assert_eq!(first.native_storage.dense_loads, 0);

        boa_gc::force_collect();
        find(&mut context);
        let second = context.jit_diagnostic_snapshot().unwrap();
        assert_eq!(second.osr.entries, first.osr.entries);
        assert_eq!(second.native_storage.dense_guard_hits, 100);
        assert_eq!(second.native_storage.dense_loads, 5100);

        let _handle = context.interrupt_handle();
        let poll = crate::vm::clock_probe::wait_for_jit_loop();
        find(&mut context);
        poll.try_recv()
            .expect("bulk scans must consume the JIT countdown");
        let third = context.jit_diagnostic_snapshot().unwrap();
        assert_eq!(third.native_storage.dense_loads, 10200);

        let result = context
            .eval(crate::Source::from_bytes(
                "let reads = 0;
                 Object.defineProperty(list, 17, {get() { reads++; return needle; }});
                 find() + reads",
            ))
            .unwrap();
        assert_eq!(result.as_i32(), Some(1800));
    }

    #[test]
    fn context_owned_jit_bulk_scans_global_readonly_indexed_objects() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "const globalList = { length: 3 }; const globalFirst = {}; const globalSecond = {}; const globalNeedle = {}; Object.defineProperty(globalList, 0, { value: globalFirst, enumerable: true, configurable: true }); Object.defineProperty(globalList, 1, { value: globalSecond, enumerable: true, configurable: true }); Object.defineProperty(globalList, 2, { value: globalNeedle, enumerable: true, configurable: true }); function globalFind(runs) { let checksum = 0; for (let run = 0; run < runs; run++) { for (let index = 0; index < globalList.length; index++) { if (globalList[index] === globalNeedle) { checksum += index; break; } } } return checksum; } let answer = 0; for (let warmup = 0; warmup < 80; warmup++) { answer = globalFind(10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(20));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.native_storage.named_loads > 0);
        assert_eq!(
            diagnostics.native_storage.dense_guard_hits,
            diagnostics.native_storage.named_loads
        );
        assert_eq!(
            diagnostics.native_storage.dense_loads,
            diagnostics.native_storage.named_loads * 3,
            "the global scan should enter its helper once per three values: {diagnostics:?}"
        );
    }

    #[test]
    fn context_owned_jit_readonly_indexed_scan_preserves_non_match_effects() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "const list = { length: 3 }; const first = {}; const second = {}; const needle = {}; Object.defineProperty(list, 0, { value: first, configurable: true }); Object.defineProperty(list, 1, { value: second, configurable: true }); Object.defineProperty(list, 2, { value: needle, configurable: true }); function findWithEffects(list, needle, runs) { let checksum = 0; for (let run = 0; run < runs; run++) { for (let index = 0; index < list.length; index++) { if (list[index] === needle) { checksum += index; break; } checksum += 100; } } return checksum; } let answer = 0; for (let warmup = 0; warmup < 80; warmup++) { answer = findWithEffects(list, needle, 10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(2020));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_deopts_readonly_indexed_scan_after_shape_change() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "const list = { length: 3 }; const first = {}; const needle = {}; const last = {}; Object.defineProperty(list, 0, { value: first, enumerable: true, configurable: true }); Object.defineProperty(list, 1, { value: needle, enumerable: true, configurable: true }); Object.defineProperty(list, 2, { value: last, enumerable: true, configurable: true }); function find(list, needle, runs) { let checksum = 0; for (let run = 0; run < runs; run++) { for (let index = 0; index < list.length; index++) { if (list[index] === needle) { checksum += index; break; } } } return checksum; } for (let warmup = 0; warmup < 80; warmup++) { find(list, needle, 10); } let getterCalls = 0; Object.defineProperty(list, 1, { get() { if (this !== list) throw new Error('incorrect receiver'); getterCalls += 1; return first; }, configurable: true }); Object.defineProperty(list, 2, { value: needle }); find(list, needle, 10) * 100 + getterCalls",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(2010));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert!(stats.deopts >= 1, "stats: {stats:?}");
        let diagnostics = context.jit_diagnostic_snapshot().unwrap();
        assert!(
            diagnostics.native_storage.dense_loads > diagnostics.native_storage.dense_guard_hits
        );
        assert!(
            diagnostics
                .exit_records
                .iter()
                .any(|exit| exit.reason == JitExitReason::DenseElement)
        );
    }

    #[test]
    fn context_owned_jit_deopts_readonly_indexed_scan_on_observable_length() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "const lengthList = { length: 3 }; const lengthFirst = {}; const lengthNeedle = {}; const lengthLast = {}; Object.defineProperty(lengthList, 0, { value: lengthFirst, enumerable: true, configurable: true }); Object.defineProperty(lengthList, 1, { value: lengthNeedle, enumerable: true, configurable: true }); Object.defineProperty(lengthList, 2, { value: lengthLast, enumerable: true, configurable: true }); function findWithLength(list, needle, runs) { let checksum = 0; for (let run = 0; run < runs; run++) { for (let index = 0; index < list.length; index++) { if (list[index] === needle) { checksum += index; break; } } } return checksum; } for (let warmup = 0; warmup < 80; warmup++) { findWithLength(lengthList, lengthNeedle, 10); } let lengthGets = 0; Object.defineProperty(lengthList, 'length', { get() { lengthGets += 1; return 3; }, configurable: true }); findWithLength(lengthList, lengthNeedle, 10); lengthGets",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(20));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.deopts >= 1, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_preserves_named_integer_payload_bits() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function read(object, n) { let result = 0; for (let i = 0; i < n; i++) { result = object.value; } return result; } let object = { value: -2147483648 }; let answer = 0; for (let j = 0; j < 80; j++) { answer = read(object, 3); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(i32::MIN));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_preserves_named_floating_nan() {
        let mut context = Context::default();
        context.enable_jit();
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function read(object, n) { let result = 0.5; for (let i = 0; i < n; i++) { result = object.value; } return result; } let object = { value: NaN }; let answer = 0; for (let j = 0; j < 80; j++) { answer = read(object, 3); } answer !== answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_boolean(), Some(true));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_deopts_named_floating_load_on_shape_mismatch() {
        let mut context = Context::default();
        context.enable_jit();
        let setup = crate::Script::parse(
            crate::Source::from_bytes(
                "function readFloat(object, n) { let result = 0.5; for (let i = 0; i < n; i++) { result = object.value; } return result; } let floatObject = { value: 1.25 }; let warm = 0; for (let j = 0; j < 80; j++) { warm = readFloat(floatObject, 3); } warm",
            ),
            None,
            &mut context,
        )
        .expect("parse setup");
        setup.evaluate(&mut context).expect("setup");

        let changed = crate::Script::parse(
            crate::Source::from_bytes("floatObject.extra = 1; readFloat(floatObject, 3)"),
            None,
            &mut context,
        )
        .expect("parse changed shape");
        let result = changed
            .evaluate(&mut context)
            .expect("evaluate changed shape");
        assert_eq!(result.as_number(), Some(1.25));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.deopts >= 1, "stats: {stats:?}");
    }

    #[test]
    fn diagnostic_native_storage_artifacts_count_guard_hits_misses_and_loads() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function named(object, n) { let total = 0; for (let i = 0; i < n; i++) total += object.distinctive_private_native_name; return total; } function dense(values, n) { let total = 0; for (let i = 0; i < n; i++) total += values[i]; return total; } let object = { distinctive_private_native_name: 3 }; let values = [1, 2, 3]; let namedAnswer = 0; let denseAnswer = 0; for (let j = 0; j < 80; j++) { namedAnswer = named(object, 10); denseAnswer = dense(values, 3); } object.extra = 1; namedAnswer = named(object, 10); values[1] = 2.5; denseAnswer = dense(values, 3); namedAnswer === 30 && denseAnswer === 6.5",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        assert_eq!(
            script
                .evaluate(&mut context)
                .expect("evaluate")
                .as_boolean(),
            Some(true)
        );
        let snapshot = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics enabled");
        let native = snapshot.native_storage;
        assert!(native.named_guard_hits > 0, "snapshot: {snapshot:?}");
        assert!(native.named_guard_misses > 0, "snapshot: {snapshot:?}");
        assert_eq!(native.named_loads, native.named_guard_hits);
        assert!(native.dense_guard_hits > 0, "snapshot: {snapshot:?}");
        assert!(native.dense_guard_misses > 0, "snapshot: {snapshot:?}");
        assert_eq!(native.dense_loads, native.dense_guard_hits);
        assert_eq!(
            context.vm.jit_native_storage,
            JitNativeStorageRecord::default(),
            "per-entry scratch counters must be merged and cleared"
        );
        let serialized = serde_json::to_string(&snapshot).expect("serialize diagnostics");
        assert!(!serialized.contains("distinctive_private_native_name"));
    }

    #[test]
    fn diagnostic_native_storage_uses_a_separate_cache_variant() {
        let mut context = Context::default();
        context.enable_jit();
        let warm = crate::Script::parse(
            crate::Source::from_bytes(
                "function sumObject(object, n) { let total = 0; for (let i = 0; i < n; i++) total += object.value; return total; } let cachedObject = { value: 3 }; let answer = 0; for (let j = 0; j < 80; j++) answer = sumObject(cachedObject, 10); answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");
        assert_eq!(
            warm.evaluate(&mut context).expect("evaluate").as_i32(),
            Some(30)
        );
        let production_compilations = context.jit_stats().expect("JIT enabled").compilations;
        assert_eq!(
            context.vm.jit_native_storage,
            JitNativeStorageRecord::default(),
            "production helpers must not update diagnostic scratch counters"
        );

        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let diagnostic = crate::Script::parse(
            crate::Source::from_bytes("sumObject(cachedObject, 10)"),
            None,
            &mut context,
        )
        .expect("parse diagnostic call");
        assert_eq!(
            diagnostic
                .evaluate(&mut context)
                .expect("evaluate diagnostic call")
                .as_i32(),
            Some(30)
        );
        let diagnostic_stats = context.jit_stats().expect("JIT enabled");
        assert_eq!(
            diagnostic_stats.compilations,
            production_compilations + 1,
            "diagnostics must compile a distinct artifact"
        );
        let snapshot = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics enabled");
        assert_eq!(snapshot.native_storage.named_guard_hits, 10);
        assert_eq!(snapshot.native_storage.named_guard_misses, 0);
        assert_eq!(snapshot.native_storage.named_loads, 10);

        context.disable_jit_diagnostics();
        let production_again = crate::Script::parse(
            crate::Source::from_bytes("sumObject(cachedObject, 10)"),
            None,
            &mut context,
        )
        .expect("parse production call");
        assert_eq!(
            production_again
                .evaluate(&mut context)
                .expect("evaluate production call")
                .as_i32(),
            Some(30)
        );
        assert_eq!(
            context.jit_stats().expect("JIT enabled").compilations,
            diagnostic_stats.compilations,
            "disabling diagnostics must reuse the production artifact"
        );
        assert_eq!(
            context.vm.jit_native_storage,
            JitNativeStorageRecord::default()
        );
    }

    #[test]
    fn context_owned_jit_deopts_numeric_type_and_overflow_guards() {
        let mut context = Context::default();
        enable_jit_without_admission_floor(&mut context);
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function add(left, right) { return left + right; } function subtract(left, right) { return left - right; } function multiply(left, right) { return left * right; } let value = 0; for (let i = 0; i < 80; i++) { value = add(i, 1); } for (let i = 0; i < 80; i++) { value = subtract(i, 1); } for (let i = 0; i < 80; i++) { value = multiply(i, 1); } let overflow = add(2147483647, 1); let text = add(\"x\", \"y\"); let negativeZero = subtract(-0, 0); let negativeZeroProduct = multiply(0, -1); (overflow === 2147483648 && text === \"xy\" && Object.is(negativeZero, -0) && Object.is(negativeZeroProduct, -0)) ? 1 : 0",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(1));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.deopts >= 4, "stats: {stats:?}");
    }

    #[test]
    fn jit_exit_diagnostics_are_exact_bounded_and_opt_in() {
        let mut context = Context::default();
        enable_jit_without_admission_floor(&mut context);
        let warmup = crate::Script::parse(
            crate::Source::from_bytes(
                "function add(left, right) { return left + right; } let warm = 0; for (let i = 0; i < 80; i++) { warm = add(i, 1); } warm",
            ),
            None,
            &mut context,
        )
        .expect("parse warmup");
        warmup.evaluate(&mut context).expect("warm up");
        assert_eq!(context.jit_diagnostic_snapshot(), None);

        enable_jit_diagnostics_without_admission_floor(
            &mut context,
            JitDiagnosticLimits {
                compile_records: 0,
                admission_records: 0,
                exit_records: 1,
                call_records: 0,
                loop_records: 0,
                storage_records: 0,
            },
        );
        let overflow = crate::Script::parse(
            crate::Source::from_bytes("add(2147483647, 1)"),
            None,
            &mut context,
        )
        .expect("parse overflow");
        let result = overflow.evaluate(&mut context).expect("evaluate overflow");
        assert_eq!(result.as_number(), Some(2_147_483_648.0));

        let text = crate::Script::parse(
            crate::Source::from_bytes("add('x', 'y')"),
            None,
            &mut context,
        )
        .expect("parse type mismatch");
        let result = text.evaluate(&mut context).expect("evaluate type mismatch");
        assert_eq!(
            result
                .as_string()
                .map(|value| value.to_std_string_escaped())
                .as_deref(),
            Some("xy")
        );

        let snapshot = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert_eq!(snapshot.compile_records.len(), 0);
        assert_eq!(snapshot.exit_records.len(), 1, "snapshot: {snapshot:?}");
        let exit = snapshot.exit_records[0];
        assert_eq!(exit.kind, JitDiagnosticExitKind::Deopt);
        assert_eq!(exit.reason, JitExitReason::IntegerOverflow);
        assert_eq!(exit.count, 1);
        assert!(
            snapshot.dropped_exit_records >= 1,
            "the distinct argument-type exit must be counted as dropped: {snapshot:?}"
        );

        context.disable_jit_diagnostics();
        assert_eq!(context.jit_diagnostic_snapshot(), None);
    }

    #[test]
    fn jit_return_diagnostic_reports_caller_resume_pc() {
        let mut context = Context::default();
        enable_jit_without_admission_floor(&mut context);
        let warmup = crate::Script::parse(
            crate::Source::from_bytes(
                "function add(left, right) { return left + right; } let warm = 0; for (let i = 0; i < 80; i++) { warm = add(i, 1); } warm",
            ),
            None,
            &mut context,
        )
        .expect("parse warmup");
        warmup.evaluate(&mut context).expect("warm up");

        enable_jit_diagnostics_without_admission_floor(
            &mut context,
            JitDiagnosticLimits::default(),
        );
        let call = crate::Script::parse(
            crate::Source::from_bytes("let answer = add(20, 22); answer"),
            None,
            &mut context,
        )
        .expect("parse nested call");
        let result = call.evaluate(&mut context).expect("evaluate nested call");
        assert_eq!(result.as_i32(), Some(42));

        let snapshot = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        let return_exit = snapshot
            .exit_records
            .iter()
            .find(|record| record.reason == JitExitReason::Return)
            .expect("native return was recorded");
        assert_eq!(return_exit.kind, JitDiagnosticExitKind::Return);
        assert_ne!(
            return_exit.pc, 0,
            "nested native return must identify the caller resume PC"
        );
    }

    #[test]
    fn context_owned_jit_charges_native_loop_limit() {
        let mut context = Context::default();
        context.enable_jit();

        let definition = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum(n) { let total = 0; for (let i = 0; i < n; i++) { total = total + i; } return total; }",
            ),
            None,
            &mut context,
        )
        .expect("parse definition");
        definition.evaluate(&mut context).expect("define");

        let warmup = crate::Script::parse(
            crate::Source::from_bytes(
                "let warm = 0; for (let i = 0; i < 80; i++) { warm = sum(10); } warm",
            ),
            None,
            &mut context,
        )
        .expect("parse warmup");
        warmup.evaluate(&mut context).expect("warm up");
        let unmetered_compilations = context.jit_stats().expect("JIT was enabled").compilations;

        context.runtime_limits_mut().set_loop_iteration_limit(3);
        let limited =
            crate::Script::parse(crate::Source::from_bytes("sum(10)"), None, &mut context)
                .expect("parse limited call");
        let error = limited
            .evaluate(&mut context)
            .expect_err("native loop must enforce the runtime limit");

        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(
            stats.compilations,
            unmetered_compilations + 1,
            "changing loop-accounting mode must compile a distinct guarded artifact: {stats:?}"
        );
    }

    #[test]
    fn context_owned_jit_bulk_indexed_sum_preserves_loop_limit() {
        let mut context = Context::default();
        context.enable_jit();
        let definition = crate::Script::parse(
            crate::Source::from_bytes(
                "const meteredBulkValues = [1, 2, 3]; const meteredBulkLength = 3; function meteredBulkSum(runs) { let checksum = 0; for (let run = 0; run < runs; run++) { let sum = 0; for (let index = 0; index < meteredBulkLength; index++) { sum = (sum + meteredBulkValues[index]) | 0; } checksum = (checksum + sum) | 0; } return checksum; } for (let warmup = 0; warmup < 80; warmup++) { meteredBulkSum(10); }",
            ),
            None,
            &mut context,
        )
        .expect("parse definition");
        definition.evaluate(&mut context).expect("warm up");
        let unmetered_compilations = context.jit_stats().expect("JIT was enabled").compilations;

        context.runtime_limits_mut().set_loop_iteration_limit(3);
        let limited = crate::Script::parse(
            crate::Source::from_bytes("meteredBulkSum(2)"),
            None,
            &mut context,
        )
        .expect("parse limited call");
        let error = limited
            .evaluate(&mut context)
            .expect_err("bulk indexed sum must preserve every loop charge");

        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(
            stats.compilations,
            unmetered_compilations + 1,
            "loop metering must compile a distinct unfused artifact: {stats:?}"
        );
    }

    #[test]
    fn context_owned_jit_affine_reduction_preserves_loop_limit() {
        let mut context = Context::default();
        context.enable_jit();
        let definition = crate::Script::parse(
            crate::Source::from_bytes(
                "const meteredAffineLimit = 10; function meteredAffine() { let accumulator = 1; for (let index = 0; index < meteredAffineLimit; index++) { accumulator = (accumulator + index) | 0; accumulator = (accumulator * 3) | 0; accumulator = (accumulator - 7) | 0; } return accumulator; } let meteredAffineWarm = 0; for (let warmup = 0; warmup < 80; warmup++) { meteredAffineWarm = meteredAffine(); }",
            ),
            None,
            &mut context,
        )
        .expect("parse definition");
        definition.evaluate(&mut context).expect("warm up");
        let unmetered_compilations = context.jit_stats().expect("JIT was enabled").compilations;

        context.runtime_limits_mut().set_loop_iteration_limit(3);
        let limited = crate::Script::parse(
            crate::Source::from_bytes("meteredAffine()"),
            None,
            &mut context,
        )
        .expect("parse limited call");
        let error = limited
            .evaluate(&mut context)
            .expect_err("affine reduction must preserve every loop charge");

        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(
            stats.compilations,
            unmetered_compilations + 1,
            "loop metering must compile a distinct unfused artifact: {stats:?}"
        );
    }

    fn warmed_sum_context(jit: bool) -> Context {
        let mut context = Context::builder().jit(jit).build().unwrap();
        if jit {
            context.enable_jit();
        }

        let definition = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum(n) { let total = 0; for (let i = 0; i < n; i++) { total = total + i; } return total; }",
            ),
            None,
            &mut context,
        )
        .expect("parse definition");
        definition.evaluate(&mut context).expect("define");

        let warmup = crate::Script::parse(
            crate::Source::from_bytes(
                "let warm = 0; for (let i = 0; i < 80; i++) { warm = sum(10); } warm",
            ),
            None,
            &mut context,
        )
        .expect("parse warmup");
        warmup.evaluate(&mut context).expect("warm up");

        context
    }

    fn evaluate_with_instruction_budget(
        context: &mut Context,
        source: &str,
        budget: usize,
    ) -> Result<JsValue, crate::JsError> {
        context.set_instruction_budget(budget);
        let script = crate::Script::parse(crate::Source::from_bytes(source), None, context)
            .expect("parse budgeted script");
        script.evaluate(context)
    }

    #[test]
    fn context_owned_jit_readonly_indexed_scan_preserves_instruction_budget() {
        let prepare = |jit: bool| {
            let mut context = Context::builder().jit(jit).build().unwrap();
            if jit {
                context.enable_jit();
            }
            let script = crate::Script::parse(
                crate::Source::from_bytes(
                    "const budgetList = { length: 3 }; const budgetFirst = {}; const budgetNeedle = {}; const budgetLast = {}; Object.defineProperty(budgetList, 0, { value: budgetFirst, enumerable: true, configurable: true }); Object.defineProperty(budgetList, 1, { value: budgetNeedle, enumerable: true, configurable: true }); Object.defineProperty(budgetList, 2, { value: budgetLast, enumerable: true, configurable: true }); function budgetFind(runs) { let checksum = 0; for (let run = 0; run < runs; run++) { for (let index = 0; index < budgetList.length; index++) { if (budgetList[index] === budgetNeedle) { checksum += index; break; } } } return checksum; } for (let warmup = 0; warmup < 80; warmup++) { budgetFind(10); }",
                ),
                None,
                &mut context,
            )
            .expect("parse warmup");
            script.evaluate(&mut context).expect("warm up");
            context
        };

        let mut interpreter = prepare(false);
        let mut context = prepare(true);
        let before = context.jit_stats().expect("JIT was enabled");
        let expected = evaluate_with_instruction_budget(&mut interpreter, "budgetFind(10)", 10_000)
            .expect("interpreter scan");
        let result = evaluate_with_instruction_budget(&mut context, "budgetFind(10)", 10_000)
            .expect("native scan");

        assert_eq!(result, expected);
        assert_eq!(
            context.instruction_budget_remaining(),
            interpreter.instruction_budget_remaining()
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(
            stats.native_entries > before.native_entries,
            "stats: {stats:?}"
        );
        assert_eq!(stats.deopts, before.deopts, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_bulk_indexed_sum_preserves_instruction_budget() {
        let prepare = |jit: bool| {
            let mut context = Context::builder().jit(jit).build().unwrap();
            if jit {
                context.enable_jit();
            }
            let script = crate::Script::parse(
                crate::Source::from_bytes(
                    "const budgetBulkValues = [1, 2, 3]; const budgetBulkLength = 3; function budgetBulkSum(runs) { let checksum = 0; for (let run = 0; run < runs; run++) { let sum = 0; for (let index = 0; index < budgetBulkLength; index++) { sum = (sum + budgetBulkValues[index]) | 0; } checksum = (checksum + sum) | 0; } return checksum; } for (let warmup = 0; warmup < 80; warmup++) { budgetBulkSum(10); }",
                ),
                None,
                &mut context,
            )
            .expect("parse warmup");
            script.evaluate(&mut context).expect("warm up");
            context
        };

        let mut interpreter = prepare(false);
        let mut context = prepare(true);
        let before = context.jit_stats().expect("JIT was enabled");
        let expected =
            evaluate_with_instruction_budget(&mut interpreter, "budgetBulkSum(10)", 10_000)
                .expect("interpreter sum");
        let result = evaluate_with_instruction_budget(&mut context, "budgetBulkSum(10)", 10_000)
            .expect("native sum");

        assert_eq!(result, expected);
        assert_eq!(
            context.instruction_budget_remaining(),
            interpreter.instruction_budget_remaining()
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(
            stats.native_entries > before.native_entries,
            "stats: {stats:?}"
        );
        assert_eq!(stats.deopts, before.deopts, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_affine_reduction_preserves_instruction_budget() {
        let prepare = |jit: bool| {
            let mut context = Context::builder().jit(jit).build().unwrap();
            if jit {
                context.enable_jit();
            }
            let script = crate::Script::parse(
                crate::Source::from_bytes(
                    "const budgetAffineLimit = 10; function budgetAffine() { let accumulator = 1; for (let index = 0; index < budgetAffineLimit; index++) { accumulator = (accumulator + index) | 0; accumulator = (accumulator * 3) | 0; accumulator = (accumulator - 7) | 0; } return accumulator; } let budgetAffineWarm = 0; for (let warmup = 0; warmup < 80; warmup++) { budgetAffineWarm = budgetAffine(); }",
                ),
                None,
                &mut context,
            )
            .expect("parse warmup");
            script.evaluate(&mut context).expect("warm up");
            context
        };

        let mut interpreter = prepare(false);
        let mut context = prepare(true);
        let before = context.jit_stats().expect("JIT was enabled");
        let expected = evaluate_with_instruction_budget(&mut interpreter, "budgetAffine()", 10_000)
            .expect("interpreter affine loop");
        let result = evaluate_with_instruction_budget(&mut context, "budgetAffine()", 10_000)
            .expect("native affine loop");

        assert_eq!(result, expected);
        assert_eq!(
            context.instruction_budget_remaining(),
            interpreter.instruction_budget_remaining()
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(
            stats.native_entries > before.native_entries,
            "stats: {stats:?}"
        );
        assert_eq!(stats.deopts, before.deopts, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_runs_native_entry_with_instruction_budget() {
        let mut interpreter = warmed_sum_context(false);
        let mut context = warmed_sum_context(true);
        let before = context.jit_stats().expect("JIT was enabled");

        let expected = evaluate_with_instruction_budget(&mut interpreter, "sum(100)", 10_000)
            .expect("interpreter sum");
        let result =
            evaluate_with_instruction_budget(&mut context, "sum(100)", 10_000).expect("native sum");

        assert_eq!(result, expected);
        assert_eq!(
            context.instruction_budget_remaining(),
            interpreter.instruction_budget_remaining()
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(
            stats.native_entries > before.native_entries,
            "stats: {stats:?}"
        );
        assert_eq!(
            stats.deopts, before.deopts,
            "a finite budget must not force a guard deopt: {stats:?}"
        );
    }

    #[test]
    fn context_owned_jit_exhausts_instruction_budget_in_native_code() {
        let mut interpreter = warmed_sum_context(false);
        let mut context = warmed_sum_context(true);
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let before = context.jit_stats().expect("JIT was enabled");

        let expected_error = evaluate_with_instruction_budget(&mut interpreter, "sum(100)", 20)
            .expect_err("the interpreter budget must stop execution");
        let error = evaluate_with_instruction_budget(&mut context, "sum(100)", 20)
            .expect_err("the finite instruction budget must stop execution");

        assert_eq!(error, expected_error);
        assert_eq!(error.as_engine(), Some(&EngineError::NoInstructionsRemain));
        assert_eq!(context.instruction_budget_remaining(), Some(0));
        assert_eq!(
            context.instruction_budget_remaining(),
            interpreter.instruction_budget_remaining()
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(
            stats.native_entries > before.native_entries,
            "stats: {stats:?}"
        );
        assert_eq!(
            stats.deopts, before.deopts,
            "budget exhaustion must be a completion, not a guard deopt: {stats:?}"
        );
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.exit_records.iter().any(|record| {
            record.kind == JitDiagnosticExitKind::Budget
                && record.reason == JitExitReason::RuntimeLimit
        }));
    }

    #[test]
    fn context_owned_jit_refunds_budget_before_guard_deopt() {
        let prepare = |jit: bool| {
            let mut context = Context::builder().jit(jit).build().unwrap();
            if jit {
                enable_jit_without_admission_floor(&mut context);
            }
            let script = crate::Script::parse(
                crate::Source::from_bytes(
                    "function add(a, b) { return a + b; } let warm = 0; for (let i = 0; i < 80; i++) { warm = add(i, 1); } warm",
                ),
                None,
                &mut context,
            )
            .expect("parse warmup");
            script.evaluate(&mut context).expect("warm up");
            context
        };

        let mut interpreter = prepare(false);
        let mut context = prepare(true);
        let before = context.jit_stats().expect("JIT was enabled");
        let source = "[add(2147483647, 1), add('x', 'y')].join(',')";

        let expected = evaluate_with_instruction_budget(&mut interpreter, source, 1_000)
            .expect("interpreter guarded calls");
        let result = evaluate_with_instruction_budget(&mut context, source, 1_000)
            .expect("JIT guarded calls");

        assert_eq!(result, expected);
        assert_eq!(
            context.instruction_budget_remaining(),
            interpreter.instruction_budget_remaining(),
            "guard deopts must not double-charge the current bytecode"
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.deopts >= before.deopts + 2, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_preserves_exception_propagation_through_call() {
        let mut context = Context::default();
        enable_jit_without_admission_floor(&mut context);
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function fail() { throw new Error(\"boom\"); } function apply(function_value) { return function_value(); } let caught = 0; for (let i = 0; i < 80; i++) { try { apply(fail); } catch (error) { if (error.message === \"boom\") { caught++; } } } caught",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(80));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_continues_nested_ordinary_calls() {
        let mut context = Context::default();
        enable_jit_without_admission_floor(&mut context);
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function leaf(value) { return value + 1; } function middle(value) { return leaf(value) + 1; } function apply(function_value, value) { return function_value(value); } let answer = 0; for (let i = 0; i < 80; i++) { answer = apply(middle, 40); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(42));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
        assert_eq!(stats.scheduler_call_exits, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_continues_after_exception_caught_in_callee() {
        let mut context = Context::default();
        enable_jit_without_admission_floor(&mut context);
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function guarded(value) { try { throw new Error(\"expected\"); } catch (error) { return error.message === \"expected\" ? value + 1 : 0; } } function apply(function_value, value) { return function_value(value); } let answer = 0; for (let i = 0; i < 80; i++) { answer = apply(guarded, 41); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(42));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
        assert_eq!(stats.scheduler_call_exits, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_preserves_call_continuation_budget() {
        let prepare = |jit: bool| {
            let mut context = Context::builder().jit(jit).build().unwrap();
            if jit {
                enable_jit_without_admission_floor(&mut context);
            }
            let script = crate::Script::parse(
                crate::Source::from_bytes(
                    "function add(left, right) { return left + right; } function apply(function_value, left, right) { return function_value(left, right); } let warm = 0; for (let i = 0; i < 80; i++) { warm = apply(add, 20, 22); } warm",
                ),
                None,
                &mut context,
            )
            .expect("parse warmup");
            script.evaluate(&mut context).expect("warm up");
            context
        };

        let mut interpreter = prepare(false);
        let mut context = prepare(true);
        let before = context.jit_stats().expect("JIT was enabled");

        let expected =
            evaluate_with_instruction_budget(&mut interpreter, "apply(add, 20, 22)", 1_000)
                .expect("interpreter call");
        let result = evaluate_with_instruction_budget(&mut context, "apply(add, 20, 22)", 1_000)
            .expect("native call continuation");

        assert_eq!(result, expected);
        assert_eq!(result.as_i32(), Some(42));
        assert_eq!(
            context.instruction_budget_remaining(),
            interpreter.instruction_budget_remaining(),
            "the compiled caller and interpreted callee must each charge their own bytecodes once"
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(
            stats.native_entries > before.native_entries,
            "stats: {stats:?}"
        );
        assert_eq!(stats.deopts, before.deopts, "stats: {stats:?}");
        assert_eq!(stats.scheduler_call_exits, 0, "stats: {stats:?}");

        let expected_error =
            evaluate_with_instruction_budget(&mut interpreter, "apply(add, 20, 22)", 12)
                .expect_err("the interpreter budget must expire in the call");
        let error = evaluate_with_instruction_budget(&mut context, "apply(add, 20, 22)", 12)
            .expect_err("the JIT budget must expire in the call");

        assert_eq!(error, expected_error);
        assert_eq!(error.as_engine(), Some(&EngineError::NoInstructionsRemain));
        assert_eq!(context.instruction_budget_remaining(), Some(0));
        assert_eq!(
            context.instruction_budget_remaining(),
            interpreter.instruction_budget_remaining()
        );
        let exhausted_stats = context.jit_stats().expect("JIT was enabled");
        assert!(
            exhausted_stats.native_entries > stats.native_entries,
            "stats: {exhausted_stats:?}"
        );
    }

    #[test]
    fn context_owned_jit_preserves_recursion_limit() {
        let mut context = Context::default();
        context.enable_jit();

        let definition = crate::Script::parse(
            crate::Source::from_bytes(
                "function recurse(n) { if (n === 0) { return 0; } return 1 + recurse(n - 1); }",
            ),
            None,
            &mut context,
        )
        .expect("parse definition");
        definition.evaluate(&mut context).expect("define");

        let warmup = crate::Script::parse(
            crate::Source::from_bytes(
                "let warm = 0; for (let i = 0; i < 80; i++) { warm = recurse(10); } warm",
            ),
            None,
            &mut context,
        )
        .expect("parse warmup");
        warmup.evaluate(&mut context).expect("warm up");

        context.runtime_limits_mut().set_recursion_limit(8);
        let limited = crate::Script::parse(
            crate::Source::from_bytes("recurse(100)"),
            None,
            &mut context,
        )
        .expect("parse limited recursion");
        let error = limited
            .evaluate(&mut context)
            .expect_err("native recursion must enforce the runtime limit");

        let native = error
            .as_native()
            .expect("recursion overflow surfaces as a catchable native error");
        assert!(matches!(native.kind(), JsNativeErrorKind::Range));
        assert_eq!(native.message(), "Maximum call stack size exceeded");
    }

    #[test]
    fn context_owned_jit_deopts_dense_load_on_hole() {
        let mut context = Context::default();
        context.enable_jit();

        let setup = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum(values, n) { let total = 0; for (let i = 0; i < n; i++) { total = total + values[i]; } return total; } let values = [1, 2, 3]; let warm = 0; for (let i = 0; i < 80; i++) { warm = sum(values, 3); } warm",
            ),
            None,
            &mut context,
        )
        .expect("parse setup");
        setup.evaluate(&mut context).expect("setup");

        let hole = crate::Script::parse(
            crate::Source::from_bytes(
                "delete values[1]; let result = sum(values, 3); result !== result",
            ),
            None,
            &mut context,
        )
        .expect("parse hole case");
        let result = hole.evaluate(&mut context).expect("evaluate hole case");
        assert_eq!(result.as_boolean(), Some(true));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.deopts >= 1, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_survives_forced_gc_around_property_guard() {
        let mut context = Context::default();
        enable_jit_without_admission_floor(&mut context);

        let setup = crate::Script::parse(
            crate::Source::from_bytes(
                "function read(object) { return object.value; } let object = { value: 3 }; let warm = 0; for (let i = 0; i < 80; i++) { warm = read(object); } warm",
            ),
            None,
            &mut context,
        )
        .expect("parse setup");
        setup.evaluate(&mut context).expect("setup");

        boa_gc::force_collect();

        let after_gc = crate::Script::parse(
            crate::Source::from_bytes("read(object)"),
            None,
            &mut context,
        )
        .expect("parse after GC");
        let result = after_gc.evaluate(&mut context).expect("evaluate after GC");
        assert_eq!(result.as_i32(), Some(3));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_dispatches_native_ordinary_function_call() {
        let mut context = Context::default();
        enable_jit_diagnostics_without_admission_floor(
            &mut context,
            JitDiagnosticLimits::default(),
        );
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function add(left, right) { return left + right; } function apply(function_value, left, right) { return function_value(left, right); } let answer = 0; for (let i = 0; i < 80; i++) { answer = apply(add, 20, 22); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(42));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.scheduler_call_exits, 0, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.exit_records.iter().all(|record| {
            record.kind != JitDiagnosticExitKind::Call || record.reason != JitExitReason::Scheduler
        }));
    }

    #[test]
    fn context_owned_jit_continues_after_non_ordinary_call() {
        let mut context = Context::default();
        enable_jit_without_admission_floor(&mut context);
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function add(left, right) { return left + right; } function apply(function_value, left, right) { return function_value(left, right); } let answer = 0; for (let i = 0; i < 80; i++) { answer = answer + apply(add, 20, 22); } answer = answer + apply(Math.max, 5, 4); answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(3365));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_continues_different_ordinary_call_target() {
        let mut context = Context::default();
        enable_jit_without_admission_floor(&mut context);
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function add(left, right) { return left + right; } function subtract(left, right) { return left - right; } function apply(function_value, left, right) { return function_value(left, right); } let answer = 0; for (let i = 0; i < 80; i++) { answer = answer + apply(add, 20, 22); } answer = answer + apply(subtract, 20, 22); answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(3358));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
        assert_eq!(stats.scheduler_call_exits, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_continues_boxed_method_load_and_call() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let setup = crate::Script::parse(
            crate::Source::from_bytes(
                "class Counter { constructor() { this.value = 0; } increment(amount) { this.value = this.value + amount; return this.value; } } function advance(counter, count) { let last = 0; for (let index = 0; index < count; index++) { last = counter.increment(1); } return last; } let counter = new Counter(); let answer = 0; for (let index = 0; index < 80; index++) { answer = advance(counter, 3); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse setup");

        let result = setup.evaluate(&mut context).expect("evaluate setup");
        assert_eq!(result.as_i32(), Some(240));

        boa_gc::force_collect();

        let after_gc = crate::Script::parse(
            crate::Source::from_bytes("advance(counter, 3)"),
            None,
            &mut context,
        )
        .expect("parse after GC");
        let result = after_gc.evaluate(&mut context).expect("evaluate after GC");
        assert_eq!(result.as_i32(), Some(243));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
        assert_eq!(stats.scheduler_call_exits, 0, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.native_storage.named_guard_hits > 0);
        assert_eq!(
            diagnostics.native_storage.named_loads,
            diagnostics.native_storage.named_guard_hits
        );
    }

    #[test]
    fn context_owned_jit_deopts_property_shape_mismatch_to_interpreter() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        context.set_jit_thresholds(JitThresholds {
            function_entries: 32,
            loop_backedges: u32::MAX,
        });
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum(object, n) { let total = 0; for (let i = 0; i < n; i++) { total = total + object.value; } return total; } let first = { value: 3 }; let second = { value: 4, extra: 1 }; let answer = 0; for (let i = 0; i < 40; i++) { answer = answer + sum(first, 10); } for (let i = 0; i < 40; i++) { answer = answer + sum(second, 10); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(2800));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.deopts >= 1, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.exit_records.iter().any(|record| {
            record.kind == JitDiagnosticExitKind::Deopt
                && record.reason == JitExitReason::NamedProperty
        }));
    }

    /// A guard exit reached on a path that branched around a register's native
    /// definition must leave that register alone: the Cranelift variable holds
    /// no value on this path, and writing one back replaces the object the VM
    /// frame still owns with a numeric zero.
    #[test]
    fn context_owned_jit_preserves_branch_skipped_registers_across_guard_deopt() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function pick(subject, iterations, value) { let width = subject.b; for (let i = 0; i < iterations; i++) { subject = 1; } let doubled = value + value; return subject; } \
                 let shape = { b: 7 }; let warm = 0; \
                 for (let i = 0; i < 200; i++) { warm = pick(shape, 0, 1); } \
                 pick(shape, 0, 2147483647) === shape",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        assert_eq!(
            script.evaluate(&mut context).expect("evaluate"),
            JsValue::new(true),
            "the overflow deopt must not overwrite a register whose only native definition was skipped"
        );
        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(
            stats.native_compilations >= 1,
            "the guarded shape must still reach the native tier: {stats:?}"
        );
        assert!(stats.deopts >= 1, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.exit_records.iter().any(|record| {
            record.kind == JitDiagnosticExitKind::Deopt
                && record.reason == JitExitReason::IntegerOverflow
        }));
    }

    #[test]
    fn context_owned_jit_bitor_matches_number_to_int32_edges() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function bitOr(left, right) { let result = 0; for (let index = 0; index < 2; index++) { result = left | right; } return result; } function multiplyOr(left, right) { let result = 0; for (let index = 0; index < 2; index++) { result = (left * right) | 0; } return result; } let warm = 0; for (let index = 0; index < 80; index++) { warm = bitOr(index, 0) + multiplyOr(index, 3); } [bitOr(2147483648, 0), bitOr(-2147483649, 0), bitOr(1.9, 0), bitOr(-0, 0), bitOr(NaN, 0), bitOr(Infinity, 0), bitOr(9007199254740992, 0), multiplyOr(2147483647, 2147483647)].join(',')",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(
            result
                .as_string()
                .expect("string result")
                .to_std_string_escaped(),
            "-2147483648,2147483647,1,0,0,0,0,0"
        );

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 2, "stats: {stats:?}");
        assert!(stats.native_entries >= 2, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.compile_records.iter().any(|record| {
            record.outcome == JitCompileOutcome::Native
                && record.first_blocking_opcode.is_none()
                && record.native_backward_branches > 0
        }));
    }

    #[test]
    fn context_owned_jit_bitxor_matches_number_semantics() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let setup = crate::Script::parse(
            crate::Source::from_bytes(
                "function bitXor(left, right) { let result = 0; for (let index = 0; index < 2; index++) { result = left ^ right; } return result; } let warm = 0; for (let index = 0; index < 80; index++) { warm = bitXor(index, 7); } warm",
            ),
            None,
            &mut context,
        )
        .expect("parse setup");
        setup.evaluate(&mut context).expect("warm up");

        boa_gc::force_collect();

        let cases = crate::Script::parse(
            crate::Source::from_bytes(
                "let calls = 0; let coercible = { valueOf() { calls++; return 5.9; } }; let mixedThrows = false; try { bitXor(1n, 2); } catch (error) { mixedThrows = error instanceof TypeError; } [bitXor(2147483648, -1), bitXor(Infinity, 7), bitXor(coercible, 3), calls, String(bitXor(5n, 3n)), mixedThrows].join(',')",
            ),
            None,
            &mut context,
        )
        .expect("parse cases");
        let result = cases.evaluate(&mut context).expect("evaluate cases");
        assert_eq!(
            result
                .as_string()
                .expect("string result")
                .to_std_string_escaped(),
            "2147483647,7,6,2,6,true"
        );

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert!(stats.deopts >= 3, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.compile_records.iter().any(|record| {
            record.outcome == JitCompileOutcome::Native
                && record.first_blocking_opcode.is_none()
                && record.native_backward_branches > 0
        }));
    }

    #[test]
    fn context_owned_jit_bitor_replays_non_number_coercions() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let setup = crate::Script::parse(
            crate::Source::from_bytes(
                "function bitOr(left, right) { let result = 0; for (let index = 0; index < 2; index++) { result = left | right; } return result; } let warm = 0; for (let index = 0; index < 80; index++) { warm = bitOr(index, 0); } warm",
            ),
            None,
            &mut context,
        )
        .expect("parse setup");
        setup.evaluate(&mut context).expect("warm up");

        boa_gc::force_collect();

        let coercions = crate::Script::parse(
            crate::Source::from_bytes(
                "let calls = 0; let coercible = { valueOf() { calls++; return 5.9; } }; let mixedThrows = false; try { bitOr(1n, 2); } catch (error) { mixedThrows = error instanceof TypeError; } [bitOr('3', 0), bitOr(coercible, 0), calls, String(bitOr(1n, 2n)), mixedThrows].join(',')",
            ),
            None,
            &mut context,
        )
        .expect("parse coercions");
        let result = coercions
            .evaluate(&mut context)
            .expect("evaluate coercions");
        assert_eq!(
            result
                .as_string()
                .expect("string result")
                .to_std_string_escaped(),
            "3,5,2,3,true"
        );

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert!(stats.deopts >= 4, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.exit_records.iter().any(|record| {
            record.kind == JitDiagnosticExitKind::Deopt
                && record.reason == JitExitReason::ArgumentType
        }));
    }

    #[test]
    fn context_owned_jit_bitwise_number_guards_preserve_instruction_budget() {
        for (name, warmup, call) in [
            (
                "BitOr",
                "function bitOr(left, right) { let result = 0; for (let index = 0; index < 2; index++) { result = left | right; } return result; } let warm = 0; for (let index = 0; index < 80; index++) { warm = bitOr(index, 0); } warm",
                "bitOr('7', 2)",
            ),
            (
                "BitXor",
                "function bitXor(left, right) { let result = 0; for (let index = 0; index < 2; index++) { result = left ^ right; } return result; } let warm = 0; for (let index = 0; index < 80; index++) { warm = bitXor(index, 0); } warm",
                "bitXor('7', 2)",
            ),
        ] {
            let prepare = |jit: bool| {
                let mut context = Context::builder().jit(jit).build().unwrap();
                if jit {
                    context.enable_jit();
                }
                let script =
                    crate::Script::parse(crate::Source::from_bytes(warmup), None, &mut context)
                        .expect("parse warmup");
                script.evaluate(&mut context).expect("warm up");
                context
            };

            let mut interpreter = prepare(false);
            let mut context = prepare(true);
            let expected = evaluate_with_instruction_budget(&mut interpreter, call, 1_000)
                .expect("interpreter coercion");
            let result = evaluate_with_instruction_budget(&mut context, call, 1_000)
                .expect("JIT coercion fallback");

            assert_eq!(result, expected, "{name}");
            assert_eq!(
                context.instruction_budget_remaining(),
                interpreter.instruction_budget_remaining(),
                "{name} argument fallback must not double-charge its entry guard"
            );
        }
    }

    #[test]
    fn context_owned_jit_bitor_matches_interpreter_sequence() {
        let prepare = |jit: bool| {
            let mut context = Context::builder().jit(jit).build().unwrap();
            if jit {
                context.enable_jit();
            }
            let script = crate::Script::parse(
                crate::Source::from_bytes(
                    "function churn(seed, count) { let state = seed; let checksum = 0; for (let index = 0; index < count; index++) { state = state * -1.75 + index * 0.125; let converted = state | 0; checksum = (checksum + converted) | 0; state = converted / 3.25; } return checksum; } let warm = 0; for (let index = 0; index < 80; index++) { warm = churn(0.25, 8); } warm",
                ),
                None,
                &mut context,
            )
            .expect("parse warmup");
            script.evaluate(&mut context).expect("warm up");
            context
        };

        let source = "[churn(0.1, 257), churn(-0.1, 257), churn(2147483647.75, 257), churn(-2147483648.75, 257), churn(4294967297.5, 257), churn(9007199254740992, 257), churn(-9007199254740992, 257)].join(',')";
        let mut interpreter = prepare(false);
        let mut context = prepare(true);
        let expected =
            crate::Script::parse(crate::Source::from_bytes(source), None, &mut interpreter)
                .expect("parse interpreter sequence")
                .evaluate(&mut interpreter)
                .expect("evaluate interpreter sequence");
        let result = crate::Script::parse(crate::Source::from_bytes(source), None, &mut context)
            .expect("parse JIT sequence")
            .evaluate(&mut context)
            .expect("evaluate JIT sequence");

        assert_eq!(result, expected);
        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_reads_current_global_declarative_binding() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "let limit = 4; function sum() { let total = 0.5; for (let i = 0; i < limit; i++) { total = total + 1.5; } return total; } let warm = 0; for (let i = 0; i < 80; i++) { warm = sum(); } let before = sum(); limit = 2; before + ',' + sum()",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(
            result
                .as_string()
                .expect("string result")
                .to_std_string_escaped(),
            "6.5,3.5"
        );

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.compile_records.iter().any(|record| {
            record.outcome == JitCompileOutcome::Native
                && record.first_blocking_opcode.is_none()
                && record.native_backward_branches > 0
        }));
    }

    #[test]
    fn context_owned_jit_reads_current_global_object_function_binding() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        // These leaves deliberately miss the VM's affine proof, keeping the
        // canonical loop on the native global-call binding path.
        let setup = crate::Script::parse(
            crate::Source::from_bytes(
                "function increment(value) { return (value + 1) | 0; } function decrement(value) { return (value - 1) | 0; } function run(value, count) { for (let index = 0; index < count; index++) { value = increment(value); } return value; } let answer = 0; for (let index = 0; index < 80; index++) { answer = run(0, 3); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse setup");

        let result = setup.evaluate(&mut context).expect("evaluate setup");
        assert_eq!(result.as_i32(), Some(3));

        boa_gc::force_collect();

        let replacement = crate::Script::parse(
            crate::Source::from_bytes("increment = decrement; run(10, 3)"),
            None,
            &mut context,
        )
        .expect("parse replacement");
        let result = replacement
            .evaluate(&mut context)
            .expect("evaluate replacement");
        assert_eq!(result.as_i32(), Some(7));

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert_eq!(stats.deopts, 0, "stats: {stats:?}");
        assert_eq!(stats.scheduler_call_exits, 0, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.compile_records.iter().any(|record| {
            record.outcome == JitCompileOutcome::Native
                && record.first_blocking_opcode.is_none()
                && record.native_call_instructions > 0
        }));
    }

    #[test]
    fn native_global_reads_follow_lexical_shadowing_after_property_deletion() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let warm = context
            .eval(crate::Source::from_bytes(
                r#"
                globalThis.limit = 4;
                function sum() {
                    let total = 0;
                    for (let index = 0; index < limit; index++) total += 2;
                    return total;
                }
                let answer = 0;
                for (let i = 0; i < 80; i++) answer = sum();
                delete globalThis.limit;
                answer
            "#,
            ))
            .unwrap();
        assert_eq!(warm, JsValue::new(8));
        let stats = context.jit_stats().unwrap();
        assert!(stats.native_entries > 0, "{stats:?}");
        let shadowed = context
            .eval(crate::Source::from_bytes(
                r#"
                let limit = 2;
                globalThis.limit = 4;
                for (let i = 0; i < 80; ++i) answer = sum();
                answer
                "#,
            ))
            .unwrap();
        assert_eq!(shadowed, JsValue::new(4));
    }

    #[test]
    fn context_owned_jit_reads_current_numeric_global_object_binding() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "var limit = 4; function sum() { let total = 0; for (let index = 0; index < limit; index++) { total = total + 2; } return total; } let answer = 0; for (let index = 0; index < 80; index++) { answer = sum(); } let before = sum(); limit = 2; let current = sum(); limit = '3'; before + ',' + current + ',' + sum()",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(
            result
                .as_string()
                .expect("string result")
                .to_std_string_escaped(),
            "8,4,6"
        );

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_compilations >= 1, "stats: {stats:?}");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert!(stats.deopts >= 1, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.exit_records.iter().any(|record| {
            record.kind == JitDiagnosticExitKind::Deopt
                && record.reason == JitExitReason::BindingRead
        }));
    }

    #[test]
    fn context_owned_jit_replays_global_object_accessor_and_missing_binding() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let setup = crate::Script::parse(
            crate::Source::from_bytes(
                "globalThis.dynamicValue = 2; function sum(count) { let total = 0; for (let index = 0; index < count; index++) { total = total + dynamicValue; } return total; } let answer = 0; for (let index = 0; index < 80; index++) { answer = sum(3); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse setup");
        let result = setup.evaluate(&mut context).expect("evaluate setup");
        assert_eq!(result.as_i32(), Some(6));

        let accessor = crate::Script::parse(
            crate::Source::from_bytes(
                "let getterCalls = 0; Object.defineProperty(globalThis, 'dynamicValue', { configurable: true, get() { getterCalls++; return 3; } }); let value = sum(2); value + ',' + getterCalls",
            ),
            None,
            &mut context,
        )
        .expect("parse accessor");
        let result = accessor.evaluate(&mut context).expect("evaluate accessor");
        assert_eq!(
            result
                .as_string()
                .expect("string result")
                .to_std_string_escaped(),
            "6,2"
        );

        let missing = crate::Script::parse(
            crate::Source::from_bytes("delete globalThis.dynamicValue; sum(1)"),
            None,
            &mut context,
        )
        .expect("parse missing binding");
        let error = missing
            .evaluate(&mut context)
            .expect_err("the deleted binding must throw");
        assert_eq!(
            error.as_native().map(crate::JsNativeError::kind),
            Some(&JsNativeErrorKind::Reference)
        );

        let inherited = crate::Script::parse(
            crate::Source::from_bytes(
                "let globalPrototype = Object.getPrototypeOf(globalThis); globalPrototype.dynamicValue = 4; let first = sum(2); globalPrototype.dynamicValue = 5; first + ',' + sum(2)",
            ),
            None,
            &mut context,
        )
        .expect("parse inherited binding");
        let result = inherited
            .evaluate(&mut context)
            .expect("evaluate inherited binding");
        assert_eq!(
            result
                .as_string()
                .expect("string result")
                .to_std_string_escaped(),
            "8,10"
        );

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert!(stats.deopts >= 2, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_global_object_guard_refunds_instruction_budget() {
        let prepare = |jit: bool| {
            let mut context = Context::builder().jit(jit).build().unwrap();
            if jit {
                context.enable_jit();
            }
            let definition = crate::Script::parse(
                crate::Source::from_bytes(
                    "var limit = 4; function sum() { let total = 0; for (let index = 0; index < limit; index++) { total = total + 2; } return total; } let warm = 0; for (let index = 0; index < 80; index++) { warm = sum(); } warm",
                ),
                None,
                &mut context,
            )
            .expect("parse definition");
            definition.evaluate(&mut context).expect("warm up");
            context
        };

        let mut interpreter = prepare(false);
        let mut context = prepare(true);
        let expected =
            evaluate_with_instruction_budget(&mut interpreter, "limit = '2'; sum()", 1_000)
                .expect("interpreter binding fallback");
        let result = evaluate_with_instruction_budget(&mut context, "limit = '2'; sum()", 1_000)
            .expect("JIT binding fallback");

        assert_eq!(result, expected);
        assert_eq!(
            context.instruction_budget_remaining(),
            interpreter.instruction_budget_remaining(),
            "global-object guard fallback must not double-charge GetNameGlobal"
        );
    }

    #[test]
    fn context_owned_jit_deopts_mismatched_global_binding_read() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "let limit = 4; function sum() { let total = 0.5; for (let i = 0; i < limit; i++) { total = total + 1.5; } return total; } let warm = 0; for (let i = 0; i < 80; i++) { warm = sum(); } let before = sum(); limit = '1'; before + ',' + sum()",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(
            result
                .as_string()
                .expect("string result")
                .to_std_string_escaped(),
            "6.5,2"
        );

        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
        assert!(stats.deopts >= 1, "stats: {stats:?}");
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.exit_records.iter().any(|record| {
            record.kind == JitDiagnosticExitKind::Deopt
                && record.reason == JitExitReason::BindingRead
        }));
    }

    #[test]
    fn context_owned_jit_replays_tdz_binding_read() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        context.set_jit_thresholds(JitThresholds {
            function_entries: 1,
            loop_backedges: 1,
        });
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "function sum() { let total = 0.5; for (let i = 0; i < limit; i++) { total = total + 1.5; } return total; } sum(); let limit = 2;",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let error = script
            .evaluate(&mut context)
            .expect_err("TDZ read must throw after native guard fallback");
        assert_eq!(
            error.as_native().map(crate::JsNativeError::kind),
            Some(&JsNativeErrorKind::Reference)
        );

        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.exit_records.iter().any(|record| {
            record.kind == JitDiagnosticExitKind::Deopt
                && record.reason == JitExitReason::BindingRead
        }));
    }

    #[test]
    fn context_owned_jit_binding_read_survives_forced_gc() {
        let mut context = Context::default();
        context.enable_jit();
        let setup = crate::Script::parse(
            crate::Source::from_bytes(
                "let holder = { value: 3 }; let limit = 10; function sum() { let total = 0; for (let i = 0; i < limit; i++) { total = total + holder.value; } return total; } let warm = 0; for (let i = 0; i < 80; i++) { warm = sum(); } warm",
            ),
            None,
            &mut context,
        )
        .expect("parse setup");
        setup.evaluate(&mut context).expect("warm up");

        boa_gc::force_collect();

        let call = crate::Script::parse(crate::Source::from_bytes("sum()"), None, &mut context)
            .expect("parse call");
        let result = call.evaluate(&mut context).expect("evaluate after GC");
        assert_eq!(result.as_i32(), Some(30));
        let stats = context.jit_stats().expect("JIT was enabled");
        assert!(stats.native_entries >= 1, "stats: {stats:?}");
    }

    #[test]
    fn context_owned_jit_binding_guard_refunds_instruction_budget() {
        let prepare = |jit: bool| {
            let mut context = Context::builder().jit(jit).build().unwrap();
            if jit {
                context.enable_jit();
            }
            let definition = crate::Script::parse(
                crate::Source::from_bytes(
                    "let limit = 4; function sum() { let total = 0.5; for (let i = 0; i < limit; i++) { total = total + 1.5; } return total; } let warm = 0; for (let i = 0; i < 80; i++) { warm = sum(); } warm",
                ),
                None,
                &mut context,
            )
            .expect("parse definition");
            definition.evaluate(&mut context).expect("warm up");
            context
        };

        let mut interpreter = prepare(false);
        let mut context = prepare(true);
        let expected =
            evaluate_with_instruction_budget(&mut interpreter, "limit = '2'; sum()", 1_000)
                .expect("interpreter binding fallback");
        let result = evaluate_with_instruction_budget(&mut context, "limit = '2'; sum()", 1_000)
            .expect("JIT binding fallback");

        assert_eq!(result, expected);
        assert_eq!(
            context.instruction_budget_remaining(),
            interpreter.instruction_budget_remaining(),
            "binding guard fallback must not double-charge GetName"
        );
    }

    #[test]
    fn context_owned_jit_executes_direct_eval_binding_scope() {
        let mut context = Context::default();
        context.enable_jit_diagnostics(JitDiagnosticLimits::default());
        let script = crate::Script::parse(
            crate::Source::from_bytes(
                "let limit = 3; function sum() { eval(''); let total = 0; for (let index = 0; index < limit; index++) { total = total + 2; } return total; } let answer = 0; for (let index = 0; index < 80; index++) { answer = sum(); } answer",
            ),
            None,
            &mut context,
        )
        .expect("parse");

        let result = script.evaluate(&mut context).expect("evaluate");
        assert_eq!(result.as_i32(), Some(6));
        let diagnostics = context
            .jit_diagnostic_snapshot()
            .expect("diagnostics were enabled");
        assert!(diagnostics.admission_records.iter().any(|record| {
            record.allowed
                && record.reason == JitAdmissionReason::AllowedBackwardBranch
                && record.native_call_instructions > 0
                && record.first_blocking_opcode.is_none()
        }));
    }

    #[test]
    fn context_owned_jit_global_binding_reads_are_realm_scoped() {
        let evaluate = |limit: i32| {
            let mut context = Context::default();
            context.enable_jit();
            let source = format!(
                "let limit = {limit}; function sum() {{ let total = 0; for (let index = 0; index < limit; index++) {{ total = total + 2; }} return total; }} let answer = 0; for (let index = 0; index < 80; index++) {{ answer = sum(); }} answer"
            );
            let script = crate::Script::parse(
                crate::Source::from_bytes(source.as_bytes()),
                None,
                &mut context,
            )
            .expect("parse");
            let result = script.evaluate(&mut context).expect("evaluate");
            let stats = context.jit_stats().expect("JIT was enabled");
            assert!(stats.native_compilations >= 1, "stats: {stats:?}");
            assert!(stats.native_entries >= 1, "stats: {stats:?}");
            result.as_i32().expect("integer result")
        };

        assert_eq!(evaluate(2), 4);
        assert_eq!(evaluate(5), 10);
    }

    #[test]
    fn jit_exit_round_trip() {
        for (kind, pc) in [
            (JitExitKind::Deopt, 0),
            (JitExitKind::Return, 17),
            (JitExitKind::Call, u32::MAX),
            (JitExitKind::Completion, 42),
            (JitExitKind::Budget, 99),
            (JitExitKind::EntryRejected, 101),
            (JitExitKind::Continuation, 103),
        ] {
            let status = JitExit::encode_with_reason(kind, JitExitReason::Unknown, pc);
            assert_eq!(
                JitExit::decode(status),
                Some(JitExit {
                    kind,
                    reason: JitExitReason::Unknown,
                    pc,
                })
            );
        }

        let status =
            JitExit::encode_with_reason(JitExitKind::Deopt, JitExitReason::IntegerOverflow, 31);
        assert_eq!(
            JitExit::decode(status),
            Some(JitExit {
                kind: JitExitKind::Deopt,
                reason: JitExitReason::IntegerOverflow,
                pc: 31,
            })
        );

        let continuation =
            JitExit::encode_with_reason(JitExitKind::Continuation, JitExitReason::LoopExit, 47);
        assert_eq!(
            JitExit::decode(continuation),
            Some(JitExit {
                kind: JitExitKind::Continuation,
                reason: JitExitReason::LoopExit,
                pc: 47,
            })
        );

        assert_eq!(JitExit::decode(7), None);
        assert_eq!(JitExit::decode(JIT_BREAK_BIT), None);
    }

    /// Run `src` through both the interpreter and the JIT and assert identical
    /// `i32` results. Exercises the explicit JIT execution and
    /// deopt-to-interpreter hand-off across program shapes; the tiered tests
    /// below separately cover native loops, property reads, and calls.
    fn assert_jit_matches_interp(src: &str, expected: i32) {
        let mut c1 = Context::default();
        let s1 =
            crate::Script::parse(crate::Source::from_bytes(src), None, &mut c1).expect("parse");
        let interp = s1.evaluate(&mut c1).expect("interpret");

        let mut c2 = Context::default();
        let s2 =
            crate::Script::parse(crate::Source::from_bytes(src), None, &mut c2).expect("parse");
        let mut backend = JitBackend::new();
        let jit = s2.evaluate_jit(&mut c2, &mut backend).expect("jit");

        assert_eq!(
            interp.as_i32(),
            Some(expected),
            "interpreter result for: {src}"
        );
        assert_eq!(jit.as_i32(), Some(expected), "jit result for: {src}");
    }

    #[test]
    fn jit_deopt_handoff_across_shapes() {
        // Loop (backward jumps).
        assert_jit_matches_interp("let s = 0; for (let i = 0; i < 10; i++) { s += i; } s", 45);
        // Conditional (forward jumps).
        assert_jit_matches_interp("let x = 7; let y = x > 5 ? 100 : 1; y", 100);
        // Nested calls + recursion.
        assert_jit_matches_interp(
            "function fib(n){ return n < 2 ? n : fib(n-1) + fib(n-2); } fib(10)",
            55,
        );
        // While loop accumulating.
        assert_jit_matches_interp("let n = 0, t = 0; while (n < 100) { t += n; n++; } t", 4950);
    }

    /// Honest first JIT perf measurement on a hot ordinary-function loop. Run with:
    /// `cargo test -p boa_engine --features jit --release jit_loop_perf -- --ignored --nocapture`
    #[test]
    #[ignore = "perf measurement; run manually with --release --nocapture"]
    fn jit_loop_perf() {
        let src = "function sum(n) { var total = 0; for (var i = 0; i < n; i++) { total = total + i; } return total; } var answer = 0; for (var j = 0; j < 1000; j++) { answer = answer + sum(1000); } answer";

        let time = |jit: bool| -> (i32, std::time::Duration, Option<JitStats>) {
            let mut c = Context::builder().jit(jit).build().unwrap();
            let script =
                crate::Script::parse(crate::Source::from_bytes(src), None, &mut c).unwrap();
            if jit {
                c.enable_jit();
            }
            // Warm up compilation/caches by evaluating once via the chosen path.
            drop(script.evaluate(&mut c).unwrap());
            let start = Instant::now();
            let v = script.evaluate(&mut c).unwrap();
            (v.as_i32().unwrap_or(0), start.elapsed(), c.jit_stats())
        };

        let (vi, ti, _) = time(false);
        let (vj, tj, stats) = time(true);
        assert_eq!(vi, vj, "jit and interpreter must agree");
        eprintln!(
            "jit_loop_perf: interpreter={:?} jit={:?} ratio={:.3} stats={stats:?} (result={vi})",
            ti,
            tj,
            tj.as_secs_f64() / ti.as_secs_f64()
        );
    }

    /// Dense-load counterpart to `jit_loop_perf`. Run with:
    /// `cargo test -p boa_engine --features jit --release jit_dense_load_perf -- --ignored --nocapture`
    #[test]
    #[ignore = "perf measurement; run manually with --release --nocapture"]
    fn jit_dense_load_perf() {
        let src = "function sum(values, n) { var total = 0; for (var i = 0; i < n; i++) { total = total + values[i]; } return total; } var values = new Array(1000); for (var k = 0; k < 1000; k++) { values[k] = k; } var answer = 0; for (var j = 0; j < 1000; j++) { answer = answer + sum(values, 1000); } answer";

        let time = |jit: bool| -> (i32, std::time::Duration, Option<JitStats>) {
            let mut context = Context::builder().jit(jit).build().unwrap();
            let script = crate::Script::parse(crate::Source::from_bytes(src), None, &mut context)
                .expect("parse dense-load benchmark");
            if jit {
                context.enable_jit();
            }
            drop(
                script
                    .evaluate(&mut context)
                    .expect("warm dense-load benchmark"),
            );
            let start = Instant::now();
            let value = script
                .evaluate(&mut context)
                .expect("measure dense-load benchmark");
            (
                value.as_i32().unwrap_or_default(),
                start.elapsed(),
                context.jit_stats(),
            )
        };

        let (interpreter_value, interpreter_time, _) = time(false);
        let (jit_value, jit_time, stats) = time(true);
        assert_eq!(interpreter_value, 499_500_000);
        assert_eq!(jit_value, interpreter_value);
        eprintln!(
            "jit_dense_load_perf: interpreter={interpreter_time:?} jit={jit_time:?} ratio={:.3} stats={stats:?}",
            jit_time.as_secs_f64() / interpreter_time.as_secs_f64()
        );
    }

    /// Floating dense-load counterpart to `jit_loop_perf`. Run with:
    /// `cargo test -p boa_engine --features jit --release jit_dense_f64_load_perf -- --ignored --nocapture`
    #[test]
    #[ignore = "perf measurement; run manually with --release --nocapture"]
    fn jit_dense_f64_load_perf() {
        let src = "function sum(values, n) { var total = 0.5; for (var i = 0; i < n; i++) { total = total + values[i]; } return total; } var values = new Array(1000); for (var k = 0; k < 1000; k++) { values[k] = k + 0.25; } var answer = 0.5; for (var j = 0; j < 1000; j++) { answer = answer + sum(values, 1000); } answer";

        let time = |jit: bool| -> (f64, std::time::Duration, Option<JitStats>) {
            let mut context = Context::builder().jit(jit).build().unwrap();
            let script = crate::Script::parse(crate::Source::from_bytes(src), None, &mut context)
                .expect("parse dense floating-load benchmark");
            if jit {
                context.enable_jit();
            }
            drop(
                script
                    .evaluate(&mut context)
                    .expect("warm dense floating-load benchmark"),
            );
            let start = Instant::now();
            let value = script
                .evaluate(&mut context)
                .expect("measure dense floating-load benchmark");
            (
                value.as_number().unwrap_or_default(),
                start.elapsed(),
                context.jit_stats(),
            )
        };

        let (interpreter_value, interpreter_time, _) = time(false);
        let (jit_value, jit_time, stats) = time(true);
        assert_eq!(interpreter_value.to_bits(), 499_750_500.5_f64.to_bits());
        assert_eq!(jit_value.to_bits(), interpreter_value.to_bits());
        eprintln!(
            "jit_dense_f64_load_perf: interpreter={interpreter_time:?} jit={jit_time:?} ratio={:.3} stats={stats:?}",
            jit_time.as_secs_f64() / interpreter_time.as_secs_f64()
        );
    }

    /// Named-load counterpart to `jit_loop_perf`. Run with:
    /// `cargo test -p boa_engine --features jit --release jit_named_load_perf -- --ignored --nocapture`
    #[test]
    #[ignore = "perf measurement; run manually with --release --nocapture"]
    fn jit_named_load_perf() {
        let src = "function sum(object, n) { var total = 0; for (var i = 0; i < n; i++) { total = total + object.value; } return total; } var object = { value: 499 }; var answer = 0; for (var j = 0; j < 1000; j++) { answer = answer + sum(object, 1000); } answer";

        let time = |jit: bool| -> (i32, std::time::Duration, Option<JitStats>) {
            let mut context = Context::builder().jit(jit).build().unwrap();
            let script = crate::Script::parse(crate::Source::from_bytes(src), None, &mut context)
                .expect("parse named-load benchmark");
            if jit {
                context.enable_jit();
            }
            drop(
                script
                    .evaluate(&mut context)
                    .expect("warm named-load benchmark"),
            );
            let start = Instant::now();
            let value = script
                .evaluate(&mut context)
                .expect("measure named-load benchmark");
            (
                value.as_i32().unwrap_or_default(),
                start.elapsed(),
                context.jit_stats(),
            )
        };

        let (interpreter_value, interpreter_time, _) = time(false);
        let (jit_value, jit_time, stats) = time(true);
        assert_eq!(interpreter_value, 499_000_000);
        assert_eq!(jit_value, interpreter_value);
        eprintln!(
            "jit_named_load_perf: interpreter={interpreter_time:?} jit={jit_time:?} ratio={:.3} stats={stats:?}",
            jit_time.as_secs_f64() / interpreter_time.as_secs_f64()
        );
    }

    /// Floating named-load counterpart to `jit_loop_perf`. Run with:
    /// `cargo test -p boa_engine --features jit --release jit_named_f64_load_perf -- --ignored --nocapture`
    #[test]
    #[ignore = "perf measurement; run manually with --release --nocapture"]
    fn jit_named_f64_load_perf() {
        let src = "function sum(object, n) { var total = 0.5; for (var i = 0; i < n; i++) { total = total + object.value; } return total; } var object = { value: 499.25 }; var answer = 0.5; for (var j = 0; j < 1000; j++) { answer = answer + sum(object, 1000); } answer";

        let time = |jit: bool| -> (f64, std::time::Duration, Option<JitStats>) {
            let mut context = Context::builder().jit(jit).build().unwrap();
            let script = crate::Script::parse(crate::Source::from_bytes(src), None, &mut context)
                .expect("parse named floating-load benchmark");
            if jit {
                context.enable_jit();
            }
            drop(
                script
                    .evaluate(&mut context)
                    .expect("warm named floating-load benchmark"),
            );
            let start = Instant::now();
            let value = script
                .evaluate(&mut context)
                .expect("measure named floating-load benchmark");
            (
                value.as_number().unwrap_or_default(),
                start.elapsed(),
                context.jit_stats(),
            )
        };

        let (interpreter_value, interpreter_time, _) = time(false);
        let (jit_value, jit_time, stats) = time(true);
        assert_eq!(interpreter_value.to_bits(), 499_250_500.5_f64.to_bits());
        assert_eq!(jit_value.to_bits(), interpreter_value.to_bits());
        eprintln!(
            "jit_named_f64_load_perf: interpreter={interpreter_time:?} jit={jit_time:?} ratio={:.3} stats={stats:?}",
            jit_time.as_secs_f64() / interpreter_time.as_secs_f64()
        );
    }

    #[test]
    fn jit_drives_real_context() {
        let mut context = Context::default();
        let mut backend = JitBackend::new();
        let thunk = backend.compile_ctx_thunk(probe_push);

        // Run the JIT-compiled native code against the real Context.
        let reported = thunk(std::ptr::from_mut(&mut context));

        // The JIT'd code called our helper (returns the sentinel)...
        assert_eq!(reported, 42);
        // ...and the helper mutated the real VM stack (value is observable).
        let top = context.vm.stack.pop();
        assert_eq!(top.as_i32(), Some(7));
    }

    #[cfg(all(
        target_pointer_width = "64",
        not(feature = "jsvalue-enum"),
        not(feature = "trace")
    ))]
    #[test]
    fn interpreted_eval_nested_eval_callbacks_and_match_lengths_retain_jit() {
        use crate::Source;
        use std::time::{Duration, Instant};

        // 1. Hot function inside `(0, eval)(...)`, nested `(0, eval)("(0, eval)(...)")`,
        //    and throwing/catching exceptions across `eval` all compile and enter JIT.
        let mut ctx = Context::builder().jit(true).build().unwrap();
        configure_for_tests(&mut ctx, true);
        let result = ctx
            .eval(Source::from_bytes(
                r#"
                const single = (0, eval)(`
                    function sum(n) {
                        let s = 0;
                        for (let i = 0; i < n; i++) s += i;
                        return s;
                    }
                    sum(100) + sum(100);
                `);
                const nested = (0, eval)(`
                    (0, eval)('function mul(a, b) { let r = 0; for (let i = 0; i < b; i++) r += a; return r; } mul(7, 50) + mul(7, 50);')
                `);
                let caught = '';
                try {
                    (0, eval)(`
                        (0, eval)('throw new TypeError("across-eval")')
                    `);
                } catch (e) {
                    caught = e.message;
                }
                const afterCatch = (0, eval)(`
                    function post(n) { let s = 0; for (let i = 0; i < n; i++) s += 2; return s; }
                    post(40) + post(40);
                `);
                `${single}:${nested}:${caught}:${afterCatch}`
                "#,
            ))
            .expect("eval JIT test must succeed");
        assert_eq!(
            result,
            JsValue::from(js_string!("9900:700:across-eval:160"))
        );
        let stats = ctx.jit_stats().expect("JIT stats");
        assert!(
            stats.native_entries > 0,
            "hot functions inside (0, eval) must enter JIT: {stats:?}"
        );

        // 2. Cold top-level script calling Array.prototype.map works under finite
        //    loop_iteration_limit and an execution deadline, and still enforces tiny limits.
        let mut cb_ctx = Context::builder().jit(true).build().unwrap();
        configure_for_tests(&mut cb_ctx, true);
        cb_ctx
            .runtime_limits_mut()
            .set_loop_iteration_limit(100_000_000);
        cb_ctx.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(60)));
        let mapped = cb_ctx
            .eval(Source::from_bytes(
                r#"
                const dense = Array.from({ length: 512 }, (_, i) => i);
                function plus(x, i) { return x + i + 1; }
                const small = [0, 1, 2, 3];
                for (let i = 0; i < 64; ++i) small.map(plus);
                const out = dense.map(plus);
                out[0] + out[511];
                "#,
            ))
            .expect("cold top-level map must succeed");
        assert_eq!(mapped, JsValue::new(1024));
        let cb_stats = cb_ctx.jit_stats().expect("JIT stats");
        assert!(
            cb_stats.optimizing.compile_time_ns > 0,
            "Array.prototype.map from cold top-level script must compile callback kernel: {cb_stats:?}"
        );

        cb_ctx.runtime_limits_mut().set_loop_iteration_limit(10);
        let err = cb_ctx
            .eval(Source::from_bytes("dense.map(plus)"))
            .expect_err("tiny loop limit must reject dense.map");
        assert_eq!(
            err.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );

        // 3. Fused Counted and MatchLengths RegExp loops run when invoked through `(0, eval)`
        //    under finite loop_iteration_limit and still enforce tiny limits.
        let mut re_ctx = Context::builder().jit(true).build().unwrap();
        configure_for_tests(&mut re_ctx, false);
        re_ctx
            .runtime_limits_mut()
            .set_loop_iteration_limit(100_000_000);
        crate::builtins::regexp::fused::COUNTED_BATCHES.set(0);
        let matched_len = re_ctx
            .eval(Source::from_bytes(
                r#"
                function countMatches(text) {
                    const re = /[a-z]+/g;
                    let m;
                    let total = 0;
                    while ((m = re.exec(text)) !== null) {
                        total += m[0].length;
                    }
                    return total;
                }
                function countedExec(n) {
                    const re = /abc/g;
                    for (let i = 0; i < n; i++) {
                        re.exec("xxabcyy");
                    }
                    return re.lastIndex;
                }
                const s = 'alpha 123 beta 456 gamma '.repeat(20);
                (0, eval)(
                    "countMatches(s) + countMatches(s) + countMatches(s) + countedExec(20) + countedExec(20) + countedExec(20)"
                );
                "#,
            ))
            .expect("RegExp loops invoked through (0, eval) must succeed");
        assert_eq!(matched_len, JsValue::new(840));
        assert!(
            crate::builtins::regexp::fused::COUNTED_BATCHES.get() > 0,
            "Counted fused RegExp loop must run through (0, eval) under finite loop_iteration_limit"
        );
        let re_stats = re_ctx.jit_stats().expect("JIT stats");
        assert!(
            re_stats.native_entries > 0,
            "RegExp functions invoked through (0, eval) must enter JIT: {re_stats:?}"
        );

        re_ctx.runtime_limits_mut().set_loop_iteration_limit(5);
        let re_err = re_ctx
            .eval(Source::from_bytes("countMatches('a b c d e f g h i j')"))
            .expect_err("tiny loop limit must abort MatchLengths");
        assert_eq!(
            re_err.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[test]
    fn host_callback_disable_jit_and_reenable_inside_compiled_direct_call_and_eval() {
        use crate::{NativeFunction, Source, property::Attribute, realm::RealmJitState};

        // Case 1: Host callback invoked from a compiled direct callee calls `disable_jit()`.
        let mut ctx = Context::builder().jit(true).build().unwrap();
        configure_for_tests(&mut ctx, false);
        let disable_only = NativeFunction::from_fn_ptr(|_, _, context| {
            context.disable_jit();
            Ok(JsValue::new(10))
        })
        .to_js_function(ctx.realm());
        ctx.register_global_property(js_string!("disableOnly"), disable_only, Attribute::all())
            .unwrap();

        let out = ctx
            .eval(Source::from_bytes(
                r#"
                function inner(trigger) {
                    let s = 1;
                    for (let i = 0; i < 4; i++) s += i;
                    return trigger ? s + disableOnly() : s;
                }
                function outer(trigger) {
                    let a = inner(false);
                    let b = inner(trigger);
                    return a + b;
                }
                // Warm up both `outer` and `inner` so `outer -> inner` uses direct call.
                outer(false);
                outer(false);
                outer(true);
                "#,
            ))
            .expect("disable_jit() from direct compiled callee must not panic");
        assert_eq!(out, JsValue::new(24));
        assert!(!ctx.jit_enabled());
        assert_eq!(ctx.active_jit_backend_id, 0);
        assert!(ctx.active_jit_realm_addr.is_null());
        assert!(matches!(
            *ctx.realm().jit_state().borrow(),
            RealmJitState::Uninitialized
        ));

        // Case 2: Host callback calls `disable_jit(); enable_jit(); eval(...)` both
        // directly from a direct compiled callee and via `(0, eval)(...)`.
        let mut ctx = Context::builder().jit(true).build().unwrap();
        configure_for_tests(&mut ctx, false);
        let disable_enable_eval = NativeFunction::from_fn_ptr(|_, _, context| {
            context.disable_jit();
            context.enable_jit();
            context.eval(Source::from_bytes("20 + 22"))
        })
        .to_js_function(ctx.realm());
        ctx.register_global_property(
            js_string!("disableEnableEval"),
            disable_enable_eval,
            Attribute::all(),
        )
        .unwrap();

        let out = ctx
            .eval(Source::from_bytes(
                r#"
                function inner(mode) {
                    let s = 0;
                    for (let i = 0; i < 4; i++) s += i;
                    if (mode === 1) return s + disableEnableEval();
                    if (mode === 2) return s + (0, eval)("disableEnableEval()");
                    return s;
                }
                function outer(mode) {
                    return inner(0) + inner(mode);
                }
                outer(0);
                outer(0);
                outer(1) + outer(2);
                "#,
            ))
            .expect("disable_jit(); enable_jit(); eval() inside compiled direct call must succeed");
        assert_eq!(out, JsValue::new(108));
        assert!(
            ctx.jit_enabled(),
            "re-enabled JIT must remain enabled after outer backend retires cleanly"
        );
        assert_eq!(ctx.active_jit_backend_id, 0);
        assert!(ctx.active_jit_realm_addr.is_null());
        assert!(
            !matches!(*ctx.realm().jit_state().borrow(), RealmJitState::CheckedOut),
            "realm must never stay CheckedOut after check-in"
        );
        let after = ctx
            .eval(Source::from_bytes(
                "function fresh(n) { let s = 0; for (let i = 0; i < n; i++) s += i; return s; } fresh(10) + fresh(10);",
            ))
            .expect("execution after disable/enable cycle must succeed");
        assert_eq!(after, JsValue::new(90));
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[test]
    fn host_callback_panic_caught_by_catch_unwind_restores_jit_state_and_cross_realm() {
        use crate::{NativeFunction, Source, property::Attribute, realm::RealmJitState};

        // 1. Same-realm panic inside a checked-out JIT backend (including nested
        //    `eval` via `with_native_call` and a warmed-up compiled leaf entry).
        let mut ctx = Context::builder().jit(true).build().unwrap();
        ctx.set_jit_thresholds(JitThresholds {
            function_entries: 4,
            loop_backedges: 16,
        });
        let boom = NativeFunction::from_fn_ptr(|_, _, _| -> crate::JsResult<JsValue> {
            panic!("intentional host panic inside JIT scheduler");
        })
        .to_js_function(ctx.realm());
        ctx.register_global_property(js_string!("boom"), boom, Attribute::all())
            .unwrap();

        ctx.eval(Source::from_bytes(
            r#"
            function leaf(x) { return x + 1; }
            function warm(n) {
                let s = 0;
                for (let i = 0; i < n; i++) s += leaf(i);
                return s;
            }
            for (let k = 0; k < 10; k++) warm(4);
            "#,
        ))
        .expect("warmup must succeed");
        assert!(
            ctx.jit_stats().expect("JIT stats").native_entries > 0,
            "warmup must compile and enter JIT before testing panic unwind"
        );

        // Unwind directly through `run_checked_out_jit_backend` -> `with_native_runtime`
        // -> `(0, eval)` (`with_native_call` + `NativeRuntimeScope`).
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(ctx.eval(Source::from_bytes("(0, eval)('boom()')")));
        }));
        assert!(panicked.is_err(), "host panic must unwind");
        assert_eq!(
            ctx.active_jit_backend_id, 0,
            "active_jit_backend_id must be reset to 0 after panic unwind"
        );
        assert!(ctx.active_jit_realm_addr.is_null());
        assert!(
            !matches!(*ctx.realm().jit_state().borrow(), RealmJitState::CheckedOut),
            "realm must not remain wedged in CheckedOut after panic unwind"
        );
        // Subsequent execution invoking the previously-compiled leaf must not UAF/crash.
        let recovered = ctx
            .eval(Source::from_bytes("leaf(41) + warm(4)"))
            .expect("execution after caught panic must succeed cleanly");
        assert_eq!(recovered, JsValue::new(52));

        // 2. Cross-realm panic inside a foreign realm checked out via
        //    `run_cross_realm_until_depth`.
        let foreign = ctx.create_realm().unwrap();
        let parent = ctx.enter_realm(foreign.clone());
        let foreign_boom = NativeFunction::from_fn_ptr(|_, _, _| -> crate::JsResult<JsValue> {
            panic!("intentional cross-realm host panic inside JIT scheduler");
        })
        .to_js_function(ctx.realm());
        ctx.register_global_property(js_string!("foreignBoom"), foreign_boom, Attribute::all())
            .unwrap();
        let foreign_fn = ctx
            .eval(Source::from_bytes(
                r#"
                function foreignLeaf(x) { return x + 2; }
                function foreignWarm(n) {
                    let s = 0;
                    for (let i = 0; i < n; i++) s += foreignLeaf(i);
                    return s;
                }
                function foreignRun(shouldPanic) {
                    if (shouldPanic) foreignBoom();
                    return foreignLeaf(4);
                }
                for (let k = 0; k < 10; k++) foreignWarm(4);
                foreignRun;
                "#,
            ))
            .expect("foreign warmup must succeed");
        ctx.enter_realm(parent);
        ctx.register_global_property(js_string!("foreignRun"), foreign_fn, Attribute::all())
            .unwrap();

        let parent_realm = ctx.realm().clone();
        let cross_panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(ctx.eval(Source::from_bytes("foreignRun(true)")));
        }));
        assert!(
            cross_panicked.is_err(),
            "cross-realm host panic must unwind"
        );
        assert_eq!(ctx.active_jit_backend_id, 0);
        assert!(ctx.active_jit_realm_addr.is_null());
        assert!(!matches!(
            *parent_realm.jit_state().borrow(),
            RealmJitState::CheckedOut
        ));
        assert!(!matches!(
            *foreign.jit_state().borrow(),
            RealmJitState::CheckedOut
        ));
        // Subsequent execution invoking the previously-compiled foreign leaf must not UAF/crash.
        let after_cross = ctx
            .eval(Source::from_bytes("foreignRun(false) + foreignLeaf(40)"))
            .expect("post-cross-realm-panic execution must succeed cleanly");
        assert_eq!(after_cross, JsValue::new(48));
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[test]
    fn nested_retire_and_interpret_stops_retiring_backend_compiled_execution() {
        use crate::{NativeFunction, Source, property::Attribute};

        thread_local! {
            static OBSERVED_ACTIVE_IDS: Cell<(u64, u64)> = const { Cell::new((u64::MAX, u64::MAX)) };
        }

        for via_eval in [false, true] {
            let mut ctx = Context::builder().jit(true).build().unwrap();
            configure_for_tests(&mut ctx, false);

            OBSERVED_ACTIVE_IDS.set((u64::MAX, u64::MAX));
            let probe_mid = NativeFunction::from_fn_ptr(|_, _, context| {
                OBSERVED_ACTIVE_IDS
                    .with(|ids| ids.set((context.active_jit_backend_id, ids.get().1)));
                Ok(JsValue::new(1))
            })
            .to_js_function(ctx.realm());
            let probe_outer = NativeFunction::from_fn_ptr(|_, _, context| {
                OBSERVED_ACTIVE_IDS
                    .with(|ids| ids.set((ids.get().0, context.active_jit_backend_id)));
                Ok(JsValue::new(2))
            })
            .to_js_function(ctx.realm());
            ctx.register_global_property(js_string!("probeMid"), probe_mid, Attribute::all())
                .unwrap();
            ctx.register_global_property(js_string!("probeOuter"), probe_outer, Attribute::all())
                .unwrap();

            ctx.eval(Source::from_bytes(
                r#"
                function afterLeaf(x) { return x + 10; }
                function trigger(a, b) {
                    let s = a + b;
                    for (let i = 0; i < 4; i++) s += i;
                    return s;
                }
                function mid(doRetire, viaEval) {
                    let res = 0;
                    if (doRetire) {
                        if (viaEval) {
                            res = (0, eval)("function inEval(x, y) { let t = x + y; for (let i = 0; i < 4; i++) t += i; return t; } inEval(3, 4) + inEval(5, 6);");
                        } else {
                            res = trigger(3, 4) + trigger(5, 6);
                        }
                        res += probeMid() + afterLeaf(1);
                    } else {
                        res = afterLeaf(1);
                    }
                    return res;
                }
                function outer(doRetire, viaEval) {
                    let a = mid(false, viaEval);
                    let b = mid(doRetire, viaEval);
                    let c = doRetire ? probeOuter() + afterLeaf(2) : 0;
                    return a + b + c;
                }
                // Warm up `afterLeaf`, `mid`, and `outer` so `outer -> mid` is compiled.
                outer(false, false);
                outer(false, false);
                "#,
            ))
            .expect("warmup must succeed");

            // Force the next compilation attempt (inside `trigger` or `inEval`)
            // to retire the backend via a module failure.
            ctx.with_jit_backend_mut(|backend| {
                backend.set_thresholds(JitThresholds {
                    function_entries: 1,
                    loop_backedges: u32::MAX,
                });
                backend.admission_min_straight_line_instructions = 0;
                backend.fail_next_module_stage_for_test(JitModuleFailureStage::NativeDefine);
            })
            .expect("checked-in JIT backend");

            let leaf_entries_before = ctx.vm.native_leaf_entries();
            let result = ctx
                .eval(Source::from_bytes(if via_eval {
                    "outer(true, true)"
                } else {
                    "outer(true, false)"
                }))
                .expect("nested RetireAndInterpret must finish accurately in interpreter");
            // Expected:
            // a = afterLeaf(1) = 11
            // inEval/trigger: (3+4+6) + (5+6+6) = 13 + 17 = 30
            // b = 30 + probeMid(1) + afterLeaf(1)=11 => 42
            // c = probeOuter(2) + afterLeaf(2)=12 => 14
            // total = 11 + 42 + 14 = 67
            assert_eq!(result, JsValue::new(67), "via_eval={via_eval}");
            assert_eq!(
                OBSERVED_ACTIVE_IDS.get(),
                (0, 0),
                "active_jit_backend_id must be 0 immediately after nested RetireAndInterpret (via_eval={via_eval})"
            );
            assert!(
                !ctx.jit_enabled(),
                "retiring backend must retire the realm (via_eval={via_eval})"
            );
            assert_eq!(
                ctx.vm.native_leaf_entries(),
                leaf_entries_before,
                "prepared leaves of a retiring backend must not run after nested RetireAndInterpret (via_eval={via_eval})"
            );
            assert_eq!(ctx.active_jit_backend_id, 0);
            assert!(ctx.active_jit_realm_addr.is_null());
        }
    }
}

/// Tracing uses the baseline instruction handlers to observe every opcode.
/// Only the inline baseline path emits optimizing call sites.
#[cfg(all(test, target_pointer_width = "64", not(feature = "jsvalue-enum")))]
pub(crate) fn assert_hot_call_tier(stats: &JitStats, optimizing: bool) {
    let expect_optimized = optimizing && !cfg!(feature = "trace");
    assert!(stats.native_entries > 0, "no native calls: {stats:?}");
    assert_eq!(
        stats.optimizing.compiled > 0,
        expect_optimized,
        "unexpected optimizing compilations: {stats:?}"
    );
    assert_eq!(
        stats.optimizing.entries > 0,
        expect_optimized,
        "unexpected optimizing entries: {stats:?}"
    );
}

/// Makes `context` compile every function and loop at once, with the optimizing tier on or off.
#[cfg(all(test, target_pointer_width = "64", not(feature = "jsvalue-enum")))]
pub(crate) fn configure_for_tests(context: &mut Context, optimizing: bool) {
    context.with_jit_backend_mut(|backend| {
        backend.optimizing = if optimizing {
            baseline::OptimizingTier::new(8, true)
        } else {
            None
        };
    });
    context.set_jit_thresholds(JitThresholds {
        function_entries: 1,
        loop_backedges: 1,
    });
}

#[cfg(all(test, target_pointer_width = "64", not(feature = "jsvalue-enum")))]
pub(crate) fn set_optimizing_loop_threshold_for_tests(context: &mut Context, threshold: u32) {
    context.with_jit_backend_mut(|backend| {
        if let Some(tier) = backend.optimizing.as_mut() {
            tier.set_loop_threshold(threshold);
        }
    });
}

#[cfg(all(
    test,
    target_pointer_width = "64",
    not(feature = "jsvalue-enum"),
    not(feature = "trace")
))]
mod preemption_tests;

#[cfg(all(test, not(feature = "trace")))]
mod background_tests;
