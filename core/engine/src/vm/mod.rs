//! Boa's ECMAScript Virtual Machine
//!
//! The Virtual Machine (VM) handles generating instructions, then executing them.
//! This module will provide an instruction set for the AST to use, various traits,
//! plus an interpreter to execute those instructions

use crate::{
    Context, JsError, JsExpect, JsNativeError, JsObject, JsResult, JsString, JsValue, Module,
    builtins::{
        iterable::IteratorRecord,
        promise::{PromiseCapability, ResolvingFunctions},
    },
    environments::EnvironmentStack,
    error::RuntimeLimitError,
    object::JsFunction,
    realm::Realm,
    script::Script,
    vm::opcode::OPCODE_HANDLERS_BUDGET,
    vm::shadow_stack::ErrorStack,
};
use boa_gc::{Finalize, Gc, Trace, custom_trace};
use shadow_stack::ShadowStack;
use std::{future::Future, ops::ControlFlow, path::Path, pin::Pin, task};

#[cfg(not(feature = "trace"))]
use crate::builtins::function::OrdinaryFunction;
#[cfg(feature = "trace")]
use crate::sys::time::Instant as TraceInstant;
#[cfg(any(feature = "jit", feature = "trace"))]
use crate::vm::opcode::OPCODE_HANDLERS;

#[allow(unused_imports)]
pub(crate) use opcode::{Instruction, InstructionIterator, Opcode};

#[cfg(not(feature = "trace"))]
pub(crate) use call_frame::{CompactActiveRunnable, FrameHandle};

pub(crate) use {
    call_frame::{CallFrameFlags, ColdFrameState},
    code_block::{
        CodeBlockFlags, Constant, Handler, compiled_function, create_function_object,
        create_function_object_fast,
    },
    completion_record::CompletionRecord,
    inline_cache::{DefinitionCache, ElementIC, IndexedKind, InlineCaches},
};

pub use runtime_limits::RuntimeLimits;
pub use {
    call_frame::{CallFrame, GeneratorResumeKind},
    code_block::CodeBlock,
    source_info::{NativeSourceInfo, SourcePath},
};

pub(crate) use call_frame::{BindingReference, ResultPlace};

#[cfg(not(feature = "trace"))]
pub(crate) use code_block::CallEntry;
pub(crate) use code_block::{GlobalFunctionBinding, PureNumericLoopCache};
#[cfg(feature = "jit")]
pub(crate) use code_block::{JitAdmissionState, JitLeafEntryCache, JitTieringCache};

mod call_frame;
mod code_block;
mod completion_record;
mod inline_cache;
#[cfg(test)]
pub(crate) use inline_cache::CACHED_FIELD_DEFINITIONS;
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
pub(crate) use inline_cache::read_data_through_chain;
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
pub(crate) use inline_cache::{
    CachedRead, InlineCache, NATIVE_INHERITED_CACHE_WAYS, NativeInheritedCache,
    NativeInheritedCachedSlot, NativeInheritedSlot, NativeMissingSlot, NativeNamedSlot,
    NativeOwnCache, NativeOwnSlot, NativeOwnSnapshot, NativeWriteTransition,
    read_cached_through_chain, write_cached_through_chain,
};
mod native_work;
pub(crate) use native_work::NATIVE_WORK_CHUNK;
#[cfg(test)]
mod native_work_tests;
mod prepaid;
mod pure_reader;
mod runtime_limits;

pub(crate) mod opcode;
pub(crate) mod shadow_stack;
pub(crate) mod source_info;

#[cfg(feature = "arith-instrument")]
pub(crate) mod arith_instrument;

#[cfg(feature = "flowgraph")]
pub mod flowgraph;

#[cfg(test)]
mod tests;

/// The most levels of nested data that a native algorithm recurses over, like the
/// levels of arrays in an array that `JSON.stringify` writes.
pub(crate) const MAX_NESTED_DATA_DEPTH: usize = 10_000;

/// The interpreter reads the clock for the execution deadline at one dispatch
/// out of this many.
const CLOCK_READ_INTERVAL: u8 = 128;

/// The most instructions that one fused run charges with
/// [`Context::try_charge_fused_instructions`] or
/// [`Context::charge_fused_instructions`] after the dispatch that started it.
/// The longest is a run of call operands: 16 operands of up to 4 instructions.
const LARGEST_SOFT_RUN: usize = 64;

/// The most bytecode instructions that run between two reads of the clock.
///
/// A read is due after [`CLOCK_READ_INTERVAL`] instructions, and every
/// dispatch reads the clock once it is due. A fused run may end after the
/// point where the read is due, but only when it starts before that point.
/// After such a run the countdown is zero, so no other fused run starts and
/// the next dispatch reads. At worst the read dispatch and 126 instructions
/// use the countdown down to 1, and then a run of [`LARGEST_SOFT_RUN`]
/// instructions follows the next dispatch.
pub(crate) const MAX_INSTRUCTIONS_BETWEEN_CLOCK_READS: usize =
    CLOCK_READ_INTERVAL as usize - 1 + LARGEST_SOFT_RUN;

// The documentation of `Context::replace_execution_deadline` states this limit.
const _: () = assert!(MAX_INSTRUCTIONS_BETWEEN_CLOCK_READS == 191);

/// Countdown refill for JIT preemption checks when neither an execution
/// deadline nor an interrupt handle is active.
#[cfg(feature = "jit")]
pub(crate) const JIT_PREEMPTION_IDLE_COUNTDOWN: i32 = 1 << 20;

/// Countdown refill for JIT preemption checks when an execution deadline or
/// interrupt handle is active.
#[cfg(feature = "jit")]
pub(crate) const JIT_PREEMPTION_ACTIVE_COUNTDOWN: i32 = 4_096;

#[cfg(test)]
#[cfg_attr(
    feature = "trace",
    allow(
        dead_code,
        reason = "the tests of fused runs under metering need a build without the trace feature"
    )
)]
pub(crate) mod clock_probe;

/// Interpreter fast paths disabled individually by differential tests.
#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct DisabledFastPaths {
    #[cfg(not(feature = "trace"))]
    pub(crate) fused_register_returns: bool,
    #[cfg(not(feature = "trace"))]
    pub(crate) direct_forwarded_apply: bool,
    pub(crate) leaves: bool,
}

/// Virtual Machine.
#[derive(Debug)]
pub struct Vm {
    /// The call frame stack.
    ///
    /// The current frame is always the last element. A dummy frame is always
    /// present at position 0 so the stack is never empty.
    pub(crate) frames: Vec<CallFrame>,

    /// Cached pointer to the current (top-of-stack) call frame.
    ///
    /// Updated by [`Self::push_frame`] / [`Self::pop_frame`] so that
    /// [`Self::frame`] / [`Self::frame_mut`] can avoid the
    /// `frames.last().unwrap_unchecked()` chain on every opcode dispatch
    /// (load `frames.ptr`, load `frames.len`, compute address) and read
    /// the frame address with a single pointer load instead.
    ///
    /// SAFETY: must always point inside `frames` and never be null. The
    /// `frames` `Vec` always contains at least the dummy frame pushed in
    /// [`Self::new`]. Push/pop re-derive the pointer from
    /// `frames.last_mut()` after the mutation so it survives any Vec
    /// reallocation.
    pub(crate) current_frame_ptr: std::ptr::NonNull<CallFrame>,

    pub(crate) stack: Stack,

    pub(crate) return_value: JsValue,

    /// Recycled cold frame state from an earlier frame. All fields are cleared
    /// before storing here so this holds no GC references.
    spare_cold: Option<Box<ColdFrameState>>,

    /// When an error is thrown, the pending exception is set.
    ///
    /// If we throw an empty exception ([`None`]), this means that `return()` was called on a generator,
    /// propagating though the exception handlers and executing the finally code (if any).
    ///
    /// See [`ReThrow`](crate::vm::Opcode::ReThrow) and [`ReThrow`](crate::vm::Opcode::Exception) opcodes.
    ///
    /// This eliminates the conversion between [`crate::JsNativeError`] and [`crate::JsValue`] if not needed.
    pub(crate) pending_exception: Option<JsError>,
    pub(crate) runtime_limits: RuntimeLimits,

    /// Number of nested host calls that re-enter the VM via `Context::run()`.
    ///
    /// This is incremented by high-level host entry points such as
    /// [`JsObject::call`](crate::object::JsObject::call) and
    /// [`JsObject::construct`](crate::object::JsObject::construct).
    ///
    /// It also counts the native functions that call another native function
    /// without entering the VM, and the steps of native algorithms that
    /// recurse through objects, like the internal methods of a proxy.
    pub(crate) host_call_depth: usize,

    /// Number of steps of native algorithms that are active and that recurse
    /// over the nesting of data, see [`Context::nested_data`].
    pub(crate) nested_data_depth: usize,

    pub(crate) shadow_stack: ShadowStack,

    /// Original `this` value passed when a built-in constructor is invoked via `[[Call]]`
    /// (e.g. `Intl.DateTimeFormat.call(obj)`), used by `ChainDateTimeFormat` / `ChainNumberFormat`.
    pub(crate) native_constructor_this: Option<JsValue>,

    /// Where a JIT opcode shim stashes the [`CompletionRecord`] when an op
    /// returns `ControlFlow::Break` (the value can't cross the C ABI by return).
    /// The JIT trampoline retrieves it after a shim reports the break status.
    #[cfg(feature = "jit")]
    #[allow(
        dead_code,
        reason = "consumed by the JIT compiler (JIT-1, in progress)"
    )]
    pub(crate) jit_pending: Option<CompletionRecord>,

    /// Detailed reason for a native break status. This is separate from
    /// `jit_pending` so the completion record remains the single semantic
    /// payload crossing the generated-code ABI.
    #[cfg(feature = "jit")]
    pub(crate) jit_exit_pending: Option<crate::jit::JitExit>,

    /// Prepared leaf entries reached directly from native callers across
    /// active realms in this context.
    #[cfg(feature = "jit")]
    jit_native_leaf_entries: u64,

    /// Per-entry scratch counters updated only by diagnostic native helper
    /// variants and merged into the owning backend immediately after return.
    #[cfg(feature = "jit")]
    pub(crate) jit_native_storage: crate::jit::JitNativeStorageRecord,

    #[cfg(feature = "trace")]
    pub(crate) trace: bool,
    #[cfg(feature = "trace")]
    pub(crate) current_frame: Option<*const CallFrame>,

    #[cfg(test)]
    pub(crate) pure_reader_loop_reductions: u64,

    #[cfg(test)]
    pub(crate) pure_reader_loop_calls_elided: u64,

    #[cfg(all(test, not(feature = "trace")))]
    pub(crate) short_method_calls: u64,
    #[cfg(all(test, not(feature = "trace")))]
    pub(crate) direct_calls_reusing_arguments: u64,
    #[cfg(all(test, not(feature = "trace")))]
    pub(crate) direct_constructs: u64,
    #[cfg(all(test, not(feature = "trace")))]
    pub(crate) direct_host_calls: u64,
    #[cfg(all(test, not(feature = "trace")))]
    pub(crate) fused_register_returns: u64,
    #[cfg(all(test, feature = "jit", not(feature = "trace")))]
    pub(crate) boxed_register_hits: u64,
    #[cfg(all(test, feature = "jit", not(feature = "trace")))]
    pub(crate) boxed_register_misses: u64,
    #[cfg(all(test, feature = "jit", not(feature = "trace")))]
    pub(crate) boxed_reused_argument_frames: u64,
    #[cfg(all(test, feature = "jit", not(feature = "trace")))]
    pub(crate) boxed_prepared_forward_calls: u64,
    #[cfg(all(test, feature = "jit", not(feature = "trace")))]
    pub(crate) boxed_forwarded_apply_calls: u64,

    #[cfg(all(test, feature = "jit"))]
    pub(crate) boxed_instanceof_hits: u64,

    #[cfg(all(test, not(feature = "trace")))]
    pub(crate) prepared_forward_calls: u64,

    /// The guarded native apply entry consumes the caller's frame arguments.
    #[cfg(not(feature = "trace"))]
    pub(crate) forward_apply_arguments: bool,

    #[cfg(all(test, not(feature = "trace")))]
    pub(crate) forwarded_apply_calls: u64,
    #[cfg(all(test, not(feature = "trace")))]
    pub(crate) forwarded_initializer_calls: u64,
    /// Forwarded `apply` calls that the entry made without the native `apply`.
    #[cfg(all(test, not(feature = "trace")))]
    pub(crate) direct_forwarded_apply_calls: u64,

    #[cfg(test)]
    pub(crate) pure_affine_loop_reductions: u64,

    #[cfg(test)]
    pub(crate) pure_affine_loop_calls_elided: u64,

    #[cfg(test)]
    pub(crate) pure_property_write_loop_reductions: u64,

    #[cfg(test)]
    pub(crate) pure_property_write_loop_iterations_elided: u64,

    #[cfg(test)]
    pub(crate) pure_property_write_loop_writes_elided: u64,

    #[cfg(test)]
    pub(crate) pure_method_loop_reductions: u64,

    #[cfg(test)]
    pub(crate) pure_method_loop_calls_elided: u64,

    #[cfg(test)]
    pub(crate) pure_global_affine_loop_reductions: u64,

    #[cfg(test)]
    pub(crate) pure_global_affine_loop_calls_elided: u64,

    #[cfg(test)]
    pub(crate) pure_indexed_reader_loop_reductions: u64,

    #[cfg(test)]
    pub(crate) pure_indexed_reader_loop_calls_elided: u64,

    #[cfg(test)]
    pub(crate) pure_closure_affine_loop_reductions: u64,

    #[cfg(test)]
    pub(crate) pure_closure_affine_loop_calls_elided: u64,

    #[cfg(test)]
    pub(crate) pure_numeric_loop_reductions: u64,

    #[cfg(test)]
    pub(crate) pure_numeric_loop_iterations_elided: u64,

    #[cfg(test)]
    pub(crate) pure_numeric_loop_cache_hits: u64,

    #[cfg(test)]
    pub(crate) native_builtin_fast_calls: u64,

    /// Calls from bytecode that ran a native function without its `[[Call]]` method.
    #[cfg(test)]
    pub(crate) direct_native_calls: u64,

    /// The reads of a variable that a run of call operands appended to the stack.
    #[cfg(all(test, not(feature = "trace")))]
    pub(crate) binding_operand_reads: std::cell::Cell<u64>,

    /// The reads of a property of a primitive that its inline cache or its prototype chain
    /// served.
    #[cfg(test)]
    pub(crate) primitive_reads: std::cell::Cell<u64>,
    #[cfg(test)]
    pub(crate) getter_reads: std::cell::Cell<u64>,

    /// The calls of `map` and `filter` that built their result without `ArraySpeciesCreate`.
    #[cfg(test)]
    pub(crate) pristine_species_results: std::cell::Cell<u64>,

    #[cfg(test)]
    pub(crate) disabled: DisabledFastPaths,

    #[cfg(test)]
    pub(crate) emotion_hash_fast_calls: u64,
}

/// The start offset of a call and its place on the stack.
#[derive(Clone, Copy, Debug)]
struct FrameSlots {
    pc: u32,
    fp: u32,
    rp: u32,
    argument_count: u32,
    this_offset: u32,
}

/// The stack holds the [`JsValue`]s for the calling convention and registers.
///
/// The stack is persistent across frames.
/// It's addressing is relative to the frame pointer (`fp`) in each [`CallFrame`].
///
/// The stack stores the following elements:
/// - The function prologue
///   - The `this` value of the function
///   - The function object itself
/// - The arguments of the function
/// - The register file for the frame
/// - Some manually pushed values like the return value of a function.
///
/// ```text
///  Stack: | this | func | arg1 | ... | argN | reg0 | reg1 | ... | regK |
///           ▲                                  ▲
///           └─ fp                              └─ rp
/// ```
#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) struct Stack {
    stack: Vec<JsValue>,
}

impl Stack {
    /// Creates a new stack with the given capacity.
    fn new(capacity: usize) -> Self {
        Self {
            stack: Vec::with_capacity(capacity),
        }
    }

    /// Return the number of live value-stack slots.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.stack.len()
    }

    /// Shifts the top `count` slots (`[this, callee, arg0..argN]`) down to
    /// `frame_pointer`, dropping the caller frame's dead slots in between.
    #[inline]
    pub(crate) fn shift_tail_call_frame(&mut self, frame_pointer: usize, count: usize) {
        let tail_start = self.stack.len() - count;
        if tail_start > frame_pointer {
            self.stack.drain(frame_pointer..tail_start);
        }
    }

    /// Release the values at and after `len`.
    #[inline]
    fn truncate(&mut self, len: usize) {
        let end = self.stack.len();
        if len >= end {
            return;
        }
        // SAFETY: The values from `len` to `end` are initialized. The shorter
        // length keeps the vector from dropping them again.
        unsafe {
            self.stack.set_len(len);
            let values = self.stack.as_ptr();
            for index in len..end {
                values.add(index).read().release();
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn truncate_slow(&mut self, len: usize) {
        self.truncate(len);
    }

    #[cold]
    #[inline(never)]
    fn reserve_slow(&mut self, additional: usize) {
        self.stack.reserve(additional);
    }

    /// Append `undefined` values until the stack has `len` values.
    #[inline]
    fn extend_to(&mut self, len: usize) {
        let start = self.stack.len();
        if len > self.stack.capacity() {
            self.reserve_slow(len - start);
        }
        let values = self.stack.as_mut_ptr();
        for index in start..len {
            // SAFETY: The reservation above covers every index up to `len`.
            unsafe { values.add(index).write(JsValue::undefined()) };
        }
        // SAFETY: Every value up to `len` is initialized.
        unsafe { self.stack.set_len(len.max(start)) };
    }

    /// Push the registers of a call after its arguments.
    #[inline]
    fn push_registers(&mut self, code: &CodeBlock, argument_count: u32) -> FrameSlots {
        let rp = self.stack.len() as u32;
        self.extend_to((rp + code.register_count) as usize);
        FrameSlots {
            pc: 0,
            fp: rp - argument_count - CallFrame::FUNCTION_PROLOGUE,
            rp,
            argument_count,
            this_offset: 0,
        }
    }

    /// Turn a call's incoming argument slots into its parameter registers.
    ///
    /// The slots `[this, function, argument 0, ...]` become the registers of the callee,
    /// and `this` and the function move behind them:
    /// `[undefined, undefined, parameter 0, ..., other registers..., this, function]`.
    #[inline]
    fn reuse_arguments(&mut self, code: &CodeBlock, argument_count: u32) -> FrameSlots {
        let header_size = CallFrame::FUNCTION_PROLOGUE as usize;
        let argument_count = argument_count as usize;
        let parameter_length = code.parameter_length as usize;
        let register_count = code.register_count as usize;
        let prologue_end = code.argument_prologue_end;
        let start = self.stack.len() - argument_count - header_size;

        // These calls have no arguments object or rest parameter. The compiler
        // places the parameter registers immediately after the two header slots.
        // The compiler guarantees this. The unsafe code below depends on it, so the check
        // stays in release builds. It costs two instructions.
        assert!(register_count >= header_size + parameter_length);
        let filled = if argument_count > parameter_length {
            self.truncate_slow(start + header_size + parameter_length);
            parameter_length
        } else {
            argument_count
        };
        let end = start + register_count + header_size;
        if end > self.stack.capacity() {
            self.reserve_slow(end - self.stack.len());
        }
        // SAFETY: The reservation covers every slot up to `end`. The slots from
        // `start` to `start + header_size + filled` are initialized, and the fill
        // below initializes the rest up to `end`. The length covers a slot only
        // after it holds a value. `header_size + filled <= register_count`, so the
        // two slots after the registers are not part of the fill.
        unsafe {
            let base = self.stack.as_mut_ptr().add(start);
            let this = base.read();
            let function = base.add(1).read();
            for index in header_size + filled..register_count {
                base.add(index).write(JsValue::undefined());
            }
            base.write(JsValue::undefined());
            base.add(1).write(JsValue::undefined());
            base.add(register_count).write(this);
            base.add(register_count + 1).write(function);
            self.stack.set_len(end);
        }

        FrameSlots {
            pc: prologue_end,
            fp: start as u32,
            rp: start as u32,
            argument_count: filled as u32,
            this_offset: register_count as u32,
        }
    }

    /// Get a register value by index, relative to the given frame's `rp`.
    pub(crate) fn get_register(&self, frame: &CallFrame, index: usize) -> Option<&JsValue> {
        self.stack.get(frame.rp as usize + index)
    }

    /// Set a register value by index, relative to the given frame's `rp`.
    pub(crate) fn set_register(&mut self, frame: &CallFrame, index: usize, value: JsValue) {
        self.stack[frame.rp as usize + index] = value;
    }

    /// Truncate the stack to the given frame.
    pub(crate) fn truncate_to_frame(&mut self, frame: &CallFrame) {
        self.stack.truncate(frame.frame_pointer());
    }

    /// Remove the operands of the given frame, and everything above them.
    pub(crate) fn truncate_to_operands(&mut self, frame: &CallFrame) {
        // `this` and the function come before the registers, or after them if
        // the frame reuses its arguments.
        let registers_end = frame.rp as usize + frame.code_block().register_count as usize;
        self.truncate(registers_end.max(frame.function_index() + 1));
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn frame_operands(&self, frame: &CallFrame) -> &[JsValue] {
        let registers_end = frame.rp as usize + frame.code_block().register_count as usize;
        &self.stack[registers_end.max(frame.function_index() + 1)..]
    }

    /// Split the stack at the given frame.
    pub(crate) fn split_off_frame(&mut self, frame: &CallFrame) -> Self {
        let frame_pointer = frame.frame_pointer();
        Self {
            stack: self.stack.split_off(frame_pointer),
        }
    }

    /// Get the `this` value of the given frame.
    // Inlined into every opcode handler that reads `this`, which are hot.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn get_this(&self, frame: &CallFrame) -> JsValue {
        self.stack[frame.this_index()].clone()
    }

    #[cfg(feature = "jit")]
    pub(crate) fn frame_this(&self, frame: &CallFrame) -> &JsValue {
        &self.stack[frame.this_index()]
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn frame_function(&self, frame: &CallFrame) -> &JsValue {
        &self.stack[frame.function_index()]
    }

    /// Set the `this` value of the given frame.
    pub(crate) fn set_this(&mut self, frame: &CallFrame, this: JsValue) {
        self.stack[frame.this_index()] = this;
    }

    /// Get the function object of the given frame.
    pub(crate) fn get_function(&self, frame: &CallFrame) -> Option<JsObject> {
        if let Some(object) = self.stack[frame.function_index()].as_object() {
            return Some(object.clone());
        }
        None
    }

    /// Get the function arguments of the given frame.
    pub(crate) fn get_arguments(&self, frame: &CallFrame) -> &[JsValue] {
        &self.stack[frame.arguments_range()]
    }

    /// Get a single function argument of the given frame by index.
    pub(crate) fn get_argument(&self, frame: &CallFrame, index: usize) -> Option<&JsValue> {
        self.get_arguments(frame).get(index)
    }

    /// Get the rest arguments of the given frame.
    pub(crate) fn pop_rest_arguments(&mut self, frame: &CallFrame) -> Option<Vec<JsValue>> {
        let argument_count = frame.argument_count as usize;
        let param_count = frame.code_block().parameter_length as usize;
        if argument_count < param_count {
            return None;
        }
        let args_start = frame.fp as usize + CallFrame::FUNCTION_PROLOGUE as usize;
        let args_end = args_start + argument_count;
        let rest_count = argument_count - param_count + 1;

        Some(
            self.stack
                .drain((args_end - rest_count)..args_end)
                .collect(),
        )
    }

    /// Push a value on the stack.
    pub(crate) fn push<T>(&mut self, value: T)
    where
        T: Into<JsValue>,
    {
        self.stack.push(value.into());
    }

    /// Pop a value off the stack.
    ///
    /// # Panics
    ///
    /// If there is nothing to pop, then this will panic.
    #[track_caller]
    pub(crate) fn pop(&mut self) -> JsValue {
        self.stack.pop().expect("stack was empty")
    }

    /// Pop an integer from the operand stack without mutating it when the top
    /// value is not an integer. Native `PopIntoRegister` lowering uses this to
    /// guard before handing control back to the interpreter.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_pop_i32(&mut self) -> Option<i32> {
        let value = self.stack.last().and_then(JsValue::as_i32)?;
        self.stack.pop();
        Some(value)
    }

    /// Check whether the operand stack top is a JavaScript number without
    /// consuming it. Native numeric lowering uses this as a pre-mutation guard.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_top_is_number(&self) -> bool {
        self.stack.last().is_some_and(JsValue::is_number)
    }

    /// Pop a JavaScript number as an `f64`, preserving the stack on failure.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_pop_f64(&mut self) -> Option<f64> {
        let value = self.stack.last().and_then(JsValue::as_number)?;
        self.stack.pop();
        Some(value)
    }

    /// Pop the function arguments according to the calling convention.
    /// This will pop the last `argument_count` values from the stack.
    pub(crate) fn calling_convention_pop_arguments(
        &mut self,
        argument_count: usize,
    ) -> Vec<JsValue> {
        let index = self.stack.len() - argument_count;
        self.stack.split_off(index)
    }

    /// Move a pending call out of the stack: return its `this` value and its function, and
    /// put its arguments in `arguments`. The values move without a change of their
    /// reference counts.
    ///
    /// # Panics
    ///
    /// Panics if `argument_count` is more than `N`, or if the stack holds no such call.
    #[inline]
    pub(crate) fn calling_convention_take_call<const N: usize>(
        &mut self,
        argument_count: usize,
        arguments: &mut arrayvec::ArrayVec<JsValue, N>,
    ) -> (JsValue, JsValue) {
        assert!(argument_count <= N && arguments.is_empty());
        let start = self
            .stack
            .len()
            .checked_sub(argument_count + 2)
            .expect("invalid calling convention call record");
        // SAFETY: The slots from `start` to the end are initialized values of the stack.
        // Setting the length first gives up the stack's ownership of them, so each one
        // moves to exactly one new owner: `this`, `function` or `arguments`, which has
        // room for `argument_count` values and was empty. Nothing can panic between the
        // two steps.
        unsafe {
            let record = self.stack.as_ptr().add(start);
            self.stack.set_len(start);
            let this = std::ptr::read(record);
            let function = std::ptr::read(record.add(1));
            // One step for each place in `arguments`, because a copy of a length known only
            // at run time calls `memmove`.
            let target = arguments.as_mut_ptr();
            for index in 0..N {
                if index < argument_count {
                    target
                        .add(index)
                        .write(std::ptr::read(record.add(2 + index)));
                }
            }
            arguments.set_len(argument_count);
            (this, function)
        }
    }

    /// Push the function arguments according to the calling convention.
    /// This will push the given values onto the stack.
    pub(crate) fn calling_convention_push_arguments(&mut self, values: &[JsValue]) {
        self.stack.extend_from_slice(values);
    }

    #[cfg(not(feature = "trace"))]
    pub(crate) fn calling_convention_copy_arguments(&mut self, arguments: std::ops::Range<usize>) {
        self.stack.extend_from_within(arguments);
    }

    /// Get the function object at the top of the stack according to the calling convention.
    #[track_caller]
    pub(crate) fn calling_convention_get_function(&self, argument_count: usize) -> &JsValue {
        let index = self.stack.len() - 1 - argument_count;
        self.stack
            .get(index)
            .expect("invalid calling convention function index")
    }

    /// Get the `this` value for a pending call without consuming its stack
    /// record.
    #[track_caller]
    pub(crate) fn calling_convention_get_this(&self, argument_count: usize) -> &JsValue {
        let index = self.stack.len() - 2 - argument_count;
        self.stack
            .get(index)
            .expect("invalid calling convention this index")
    }

    /// Get the arguments of a pending call without consuming its stack record.
    #[track_caller]
    pub(crate) fn calling_convention_get_arguments(&self, argument_count: usize) -> &[JsValue] {
        &self.stack[self.stack.len() - argument_count..]
    }

    /// Get one argument for a pending call without consuming its stack record.
    #[track_caller]
    pub(crate) fn calling_convention_get_argument(
        &self,
        argument_count: usize,
        argument: usize,
    ) -> Option<&JsValue> {
        if argument >= argument_count {
            return None;
        }
        let index = self.stack.len() - argument_count + argument;
        self.stack.get(index)
    }

    /// Replace a complete pending-call record (`this`, function, arguments)
    /// with its result.
    #[track_caller]
    pub(crate) fn calling_convention_complete_fast_call(
        &mut self,
        argument_count: usize,
        result: JsValue,
    ) {
        let record_start = self.stack.len() - argument_count - 2;
        self.truncate(record_start);
        self.stack.push(result);
    }

    /// Set the function object value at the top of the stack according to the calling convention.
    #[track_caller]
    pub(crate) fn calling_convention_set_function(
        &mut self,
        argument_count: usize,
        function: JsValue,
    ) {
        let index = self.stack.len() - 1 - argument_count;
        self.stack[index] = function;
    }

    /// Set the `this` value at the top of the stack according to the calling convention.
    #[track_caller]
    pub(crate) fn calling_convention_set_this(&mut self, argument_count: usize, function: JsValue) {
        let index = self.stack.len() - 2 - argument_count;
        self.stack[index] = function;
    }

    /// Insert the function arguments at the top of the stack according to the calling convention.
    /// This will insert the given values at the position of the function arguments.
    pub(crate) fn calling_convention_insert_arguments(
        &mut self,
        existing_argument_count: usize,
        arguments: &[JsValue],
    ) {
        let index = self.stack.len() - existing_argument_count;
        self.stack.splice(index..index, arguments.iter().cloned());
    }

    #[cfg(feature = "trace")]
    const MAX_VALUE_LEN: usize = 18;
    #[cfg(feature = "trace")]
    const MAX_STACK_WIDTH: usize = 68;

    #[cfg(feature = "trace")]
    fn raw_value(value: &JsValue) -> String {
        match value {
            v if v.is_callable() => "func".to_string(),
            v if v.is_object() => "obj".to_string(),
            v if v.is_undefined() => "und".to_string(),
            v if v.is_null() => "null".to_string(),
            v => v.display().to_string(),
        }
    }

    #[cfg(feature = "trace")]
    fn truncate_display(val: &str) -> String {
        if val.len() <= Self::MAX_VALUE_LEN {
            return val.to_string();
        }
        let mut end = Self::MAX_VALUE_LEN - 2;
        while !val.is_char_boundary(end) && end > 0 {
            end -= 1;
        }
        format!("{}..", &val[..end])
    }

    #[cfg(feature = "trace")]
    fn display_trace(&self, frame: &CallFrame, frame_count: usize) -> String {
        let total = self.stack.len();
        if total == 0 {
            return "[ <empty> ]".to_string();
        }

        let mut groups: Vec<(String, usize, Option<usize>)> = Vec::new();
        let mut force_truncate = false;

        // Lazily group values to avoid eagerly evaluating `raw_value` for the entire stack.
        for (idx, v) in self.stack.iter().enumerate().rev() {
            let is_frame = frame.frame_pointer() == idx;
            let raw = Self::raw_value(v);

            if !is_frame
                && let Some(last) = groups.last_mut()
                && last.0 == raw
                && last.2.is_none()
            {
                last.1 += 1;
            } else {
                let marker = if is_frame { Some(frame_count) } else { None };
                groups.push((raw, 1, marker));

                // If groups is large enough to mathematically guarantee overflowing the display width,
                // we can stop evaluating to save instruction budget / time.
                if groups.len() > Self::MAX_STACK_WIDTH / 2 {
                    force_truncate = true;
                    break;
                }
            }
        }

        let mut string = String::from("[ ");
        let mut truncated = force_truncate;
        let suffix = format!(".. ({total} total) ]");

        for (i, (val, count, marker)) in groups.iter().enumerate() {
            let display_val = Self::truncate_display(val);
            let part = if *count > 1 {
                format!("{display_val} (x{count})")
            } else {
                display_val
            };

            let separator = if let Some(fc) = marker {
                format!(" |{fc}|")
            } else if i + 1 < groups.len() {
                ",".to_string()
            } else {
                String::new()
            };

            let addition = format!("{part}{separator} ");
            if string.len() + addition.len() + suffix.len() > Self::MAX_STACK_WIDTH {
                truncated = true;
                break;
            }
            string.push_str(&addition);
        }

        if truncated {
            string.push_str(&suffix);
        } else {
            string.push(']');
        }
        string
    }
}

/// Active runnable in the current vm context.
#[derive(Debug, Clone, Finalize)]
pub enum ActiveRunnable {
    /// A [**Script Record**](https://tc39.es/ecma262/#sec-script-records)
    Script(Script),
    /// A [**Source Text Module Record**](https://tc39.es/ecma262/#sec-source-text-module-records).
    Module(Module),
}

unsafe impl Trace for ActiveRunnable {
    custom_trace!(this, mark, {
        match this {
            Self::Script(script) => mark(script),
            Self::Module(module) => mark(module),
        }
    });
}

impl ActiveRunnable {
    /// Gets the path of the runnable, if it has one.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        match self {
            Self::Script(script) => script.path(),
            Self::Module(module) => module.path(),
        }
    }
}

impl Vm {
    /// Creates a new virtual machine.
    pub(crate) fn new(realm: Realm) -> Self {
        let mut frames = Vec::with_capacity(16);
        frames.push(CallFrame::new(
            Gc::new(CodeBlock::new(JsString::default(), 0, true)),
            None,
            EnvironmentStack::new(),
            realm,
        ));
        // SAFETY: we just pushed the dummy frame, so `last_mut()` is `Some`.
        let current_frame_ptr =
            std::ptr::NonNull::from(unsafe { frames.last_mut().unwrap_unchecked() });
        Self {
            frames,
            current_frame_ptr,
            stack: Stack::new(1024),
            return_value: JsValue::undefined(),
            spare_cold: None,
            pending_exception: None,
            runtime_limits: RuntimeLimits::default(),
            host_call_depth: 0,
            nested_data_depth: 0,
            shadow_stack: ShadowStack::default(),
            native_constructor_this: None,
            #[cfg(feature = "jit")]
            jit_pending: None,
            #[cfg(feature = "jit")]
            jit_exit_pending: None,
            #[cfg(feature = "jit")]
            jit_native_leaf_entries: 0,
            #[cfg(feature = "jit")]
            jit_native_storage: crate::jit::JitNativeStorageRecord::default(),
            #[cfg(feature = "trace")]
            trace: false,
            #[cfg(feature = "trace")]
            current_frame: None,
            #[cfg(test)]
            pure_reader_loop_reductions: 0,
            #[cfg(test)]
            pure_reader_loop_calls_elided: 0,
            #[cfg(all(test, not(feature = "trace")))]
            short_method_calls: 0,
            #[cfg(all(test, not(feature = "trace")))]
            direct_calls_reusing_arguments: 0,
            #[cfg(all(test, not(feature = "trace")))]
            direct_constructs: 0,
            #[cfg(all(test, not(feature = "trace")))]
            direct_host_calls: 0,
            #[cfg(all(test, not(feature = "trace")))]
            fused_register_returns: 0,
            #[cfg(all(test, feature = "jit", not(feature = "trace")))]
            boxed_register_hits: 0,
            #[cfg(all(test, feature = "jit", not(feature = "trace")))]
            boxed_register_misses: 0,
            #[cfg(all(test, feature = "jit", not(feature = "trace")))]
            boxed_reused_argument_frames: 0,
            #[cfg(all(test, feature = "jit", not(feature = "trace")))]
            boxed_prepared_forward_calls: 0,
            #[cfg(all(test, feature = "jit", not(feature = "trace")))]
            boxed_forwarded_apply_calls: 0,
            #[cfg(all(test, feature = "jit"))]
            boxed_instanceof_hits: 0,
            #[cfg(all(test, not(feature = "trace")))]
            prepared_forward_calls: 0,
            #[cfg(not(feature = "trace"))]
            forward_apply_arguments: false,
            #[cfg(all(test, not(feature = "trace")))]
            forwarded_apply_calls: 0,
            #[cfg(all(test, not(feature = "trace")))]
            forwarded_initializer_calls: 0,
            #[cfg(all(test, not(feature = "trace")))]
            direct_forwarded_apply_calls: 0,
            #[cfg(test)]
            pure_affine_loop_reductions: 0,
            #[cfg(test)]
            pure_affine_loop_calls_elided: 0,
            #[cfg(test)]
            pure_property_write_loop_reductions: 0,
            #[cfg(test)]
            pure_property_write_loop_iterations_elided: 0,
            #[cfg(test)]
            pure_property_write_loop_writes_elided: 0,
            #[cfg(test)]
            pure_method_loop_reductions: 0,
            #[cfg(test)]
            pure_method_loop_calls_elided: 0,
            #[cfg(test)]
            pure_global_affine_loop_reductions: 0,
            #[cfg(test)]
            pure_global_affine_loop_calls_elided: 0,
            #[cfg(test)]
            pure_indexed_reader_loop_reductions: 0,
            #[cfg(test)]
            pure_indexed_reader_loop_calls_elided: 0,
            #[cfg(test)]
            pure_closure_affine_loop_reductions: 0,
            #[cfg(test)]
            pure_closure_affine_loop_calls_elided: 0,
            #[cfg(test)]
            pure_numeric_loop_reductions: 0,
            #[cfg(test)]
            pure_numeric_loop_iterations_elided: 0,
            #[cfg(test)]
            pure_numeric_loop_cache_hits: 0,
            #[cfg(test)]
            native_builtin_fast_calls: 0,
            #[cfg(test)]
            direct_native_calls: 0,
            #[cfg(all(test, not(feature = "trace")))]
            binding_operand_reads: std::cell::Cell::new(0),
            #[cfg(test)]
            primitive_reads: std::cell::Cell::new(0),
            #[cfg(test)]
            getter_reads: std::cell::Cell::new(0),
            #[cfg(test)]
            pristine_species_results: std::cell::Cell::new(0),
            #[cfg(test)]
            disabled: DisabledFastPaths::default(),
            #[cfg(test)]
            emotion_hash_fast_calls: 0,
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn record_native_leaf_entry(&mut self, _backend_id: u64) {
        self.jit_native_leaf_entries = self.jit_native_leaf_entries.saturating_add(1);
    }

    #[cfg(feature = "jit")]
    pub(crate) const fn native_leaf_entries(&self) -> u64 {
        self.jit_native_leaf_entries
    }

    #[cfg(feature = "jit")]
    pub(crate) const fn reset_native_leaf_entries(&mut self) {
        self.jit_native_leaf_entries = 0;
    }

    #[track_caller]
    #[inline]
    pub(crate) fn set_register(&mut self, index: usize, value: JsValue) {
        let rp = self.frame().rp as usize;
        debug_assert!(
            rp + index < self.stack.stack.len(),
            "register index out of bounds: rp {rp}, index {index}, stack len {}",
            self.stack.stack.len()
        );
        // SAFETY: Register indices are determined by the bytecode compiler and are
        // guaranteed to be within the register bounds for well-formed bytecode. The
        // debug_assert above catches any compiler bugs during development.
        unsafe {
            self.stack
                .stack
                .get_unchecked_mut(rp + index)
                .overwrite(value);
        }
    }

    #[track_caller]
    #[inline]
    pub(crate) fn get_register(&self, index: usize) -> &JsValue {
        let rp = self.frame().rp as usize;
        debug_assert!(
            rp + index < self.stack.stack.len(),
            "register index out of bounds: rp {rp}, index {index}, stack len {}",
            self.stack.stack.len()
        );
        // SAFETY: Register indices are determined by the bytecode compiler and are
        // guaranteed to be within the register bounds for well-formed bytecode. The
        // debug_assert above catches any compiler bugs during development.
        unsafe { self.stack.stack.get_unchecked(rp + index) }
    }

    /// Address of the current traced register window. An opcode handler can
    /// grow or replace the value stack, so generated code refreshes this
    /// pointer after every handler it continues from.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_registers(&mut self) -> *mut JsValue {
        let rp = self.frame().rp as usize;
        self.stack.stack.as_mut_ptr().wrapping_add(rp)
    }

    #[cfg(feature = "jit")]
    pub(crate) fn jit_push_register_pair<const FIRST: bool, const SECOND: bool>(
        &mut self,
        first: usize,
        second: usize,
    ) {
        let first = if FIRST {
            self.take_register(first)
        } else {
            self.get_register(first).clone()
        };
        let second = if SECOND {
            self.take_register(second)
        } else {
            self.get_register(second).clone()
        };
        self.stack.stack.reserve(2);
        self.stack.stack.push(first);
        self.stack.stack.push(second);
    }

    /// Takes the value from a register, replacing it with `undefined`.
    ///
    /// Use this instead of `get_register().clone()` when the register value is
    /// consumed and won't be read again, to avoid unnecessary Gc refcount increments.
    #[track_caller]
    #[inline]
    pub(crate) fn take_register(&mut self, index: usize) -> JsValue {
        let rp = self.frame().rp as usize;
        debug_assert!(
            rp + index < self.stack.stack.len(),
            "register index out of bounds: rp {rp}, index {index}, stack len {}",
            self.stack.stack.len()
        );
        // SAFETY: Register indices are determined by the bytecode compiler and are
        // guaranteed to be within the register bounds for well-formed bytecode. The
        // debug_assert above catches any compiler bugs during development.
        unsafe { std::mem::take(self.stack.stack.get_unchecked_mut(rp + index)) }
    }

    /// Set the promise capability for the current frame.
    #[track_caller]
    pub(crate) fn set_promise_capability(
        &mut self,
        promise_capability: PromiseCapability,
    ) -> JsResult<()> {
        #[cfg(debug_assertions)]
        {
            if !self.frame().code_block().is_async() {
                return Err(crate::error::PanicError::new(
                    "only async functions and modules with a top-level-await \
                    can have a promise capability",
                )
                .into());
            }
        }

        let rp = self.frame().rp as usize;
        self.stack.stack[rp + CallFrame::PROMISE_CAPABILITY_PROMISE_REGISTER_INDEX] =
            promise_capability.promise.into();
        self.stack.stack[rp + CallFrame::PROMISE_CAPABILITY_RESOLVE_REGISTER_INDEX] =
            promise_capability.functions.resolve.into();
        self.stack.stack[rp + CallFrame::PROMISE_CAPABILITY_REJECT_REGISTER_INDEX] =
            promise_capability.functions.reject.into();

        Ok(())
    }

    /// Get the promise capability for the current frame.
    #[track_caller]
    pub(crate) fn get_promise_capability(&self) -> JsResult<PromiseCapability> {
        #[cfg(debug_assertions)]
        if !self.frame().code_block().is_async() {
            return Err(crate::error::PanicError::new(
                "cannot get promise capability from non-async code",
            )
            .into());
        }

        let rp = self.frame().rp as usize;
        let promise = self
            .stack
            .stack
            .get(rp + CallFrame::PROMISE_CAPABILITY_PROMISE_REGISTER_INDEX)
            .and_then(JsValue::as_object)
            .js_expect("registers must have a promise capability")?;
        let resolve = self
            .stack
            .stack
            .get(rp + CallFrame::PROMISE_CAPABILITY_RESOLVE_REGISTER_INDEX)
            .and_then(JsValue::as_object)
            .and_then(JsFunction::from_object)
            .js_expect("registers must have a resolve function")?;
        let reject = self
            .stack
            .stack
            .get(rp + CallFrame::PROMISE_CAPABILITY_REJECT_REGISTER_INDEX)
            .and_then(JsValue::as_object)
            .and_then(JsFunction::from_object)
            .js_expect("registers must have a reject function")?;

        Ok(PromiseCapability {
            promise,
            functions: ResolvingFunctions { resolve, reject },
        })
    }

    /// Get the async generator object for the current frame.
    #[track_caller]
    pub(crate) fn async_generator_object(&self) -> Option<JsObject> {
        if !self.frame().code_block().is_async_generator() {
            return None;
        }

        let rp = self.frame().rp as usize;
        self.stack
            .stack
            .get(rp + CallFrame::ASYNC_GENERATOR_OBJECT_REGISTER_INDEX)
            .expect("registers must have an async generator object")
            .as_object()
    }

    /// Retrieves the VM frame.
    ///
    /// NOTE: When you need a `&CallFrame` alongside a mutable borrow of another
    /// `Vm` field (e.g. `stack`), use `self.vm.frames.last().expect("frame must exist")` instead
    /// so that the borrow checker can split the borrows.
    #[track_caller]
    #[inline]
    pub(crate) fn frame(&self) -> &CallFrame {
        // SAFETY: `current_frame_ptr` is established in `Vm::new` and re-derived
        // by every `push_frame` / `pop_frame`, so it always points to a live
        // entry inside `frames`.
        unsafe { self.current_frame_ptr.as_ref() }
    }

    /// Retrieves the VM frame mutably.
    ///
    /// NOTE: When you need a `&mut CallFrame` alongside a mutable borrow of another
    /// `Vm` field (e.g. `stack`), use `self.vm.frames.last_mut().expect("frame must exist")` instead
    /// so that the borrow checker can split the borrows.
    #[track_caller]
    #[inline]
    pub(crate) fn frame_mut(&mut self) -> &mut CallFrame {
        // SAFETY: same invariant as `frame`. The `&mut self` receiver
        // guarantees we don't alias any other live `&CallFrame` borrow
        // derived from this pointer.
        unsafe { self.current_frame_ptr.as_mut() }
    }

    pub(crate) fn push_frame(&mut self, mut frame: CallFrame) {
        // NOTE: We need to check if we already pushed the registers,
        //       since generator-like functions push the same call
        //       frame with pre-built stack and registers (fp and rp already set).
        if !frame.registers_already_pushed() {
            let slots = self
                .stack
                .push_registers(&frame.code_block, frame.argument_count);
            frame.fp = slots.fp;
            frame.rp = slots.rp;
        }

        self.install_frame(frame);
    }

    /// Use the incoming argument slots as the local parameter registers.
    pub(crate) fn push_frame_reusing_arguments(&mut self, mut frame: CallFrame) {
        let slots = self
            .stack
            .reuse_arguments(&frame.code_block, frame.argument_count);
        frame.pc = slots.pc;
        frame.fp = slots.fp;
        frame.rp = slots.rp;
        frame.argument_count = slots.argument_count;
        frame.this_offset = slots.this_offset;
        self.install_frame(frame);
    }

    #[cold]
    #[inline(never)]
    fn reserve_frames_slow(&mut self) {
        self.frames.reserve(1);
    }

    /// Enter a call to code that [enters directly](CodeBlock::enters_directly).
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) fn push_direct_frame(
        &mut self,
        function: &OrdinaryFunction,
        argument_count: usize,
        reuse_arguments: bool,
        flags: CallFrameFlags,
        result_place: ResultPlace,
    ) {
        let code = &function.code;
        let argument_count = argument_count as u32;
        let slots = if reuse_arguments && code.argument_prologue_end != 0 {
            #[cfg(test)]
            {
                self.direct_calls_reusing_arguments += 1;
            }
            self.stack.reuse_arguments(code, argument_count)
        } else {
            self.stack.push_registers(code, argument_count)
        };

        self.start_frame();
        // Reserving first lets the frame be built in its place, with no copy.
        let depth = self.frames.len();
        if depth == self.frames.capacity() {
            self.reserve_frames_slow();
        }
        let env_fp = function.environments.len() as u32;
        // SAFETY:
        // - The capacity covers the new frame, which is initialized before the length includes it.
        // - Every caller of `push_direct_frame` keeps the callee `OrdinaryFunction` strongly rooted
        //   on `vm.stack[frame.function_index()]` for the entire lifetime of this frame; `discard_frame`
        //   pops this frame BEFORE `vm.stack` is truncated, and `exit_early` / `pop_frame` / `Clone`
        //   materialize all borrowed handles first.
        // - When `function.script_or_module` is `None`, the borrowed `active_runnable` comes from
        //   an ancestor frame that remains on `vm.frames` for the entire lifetime of this frame.
        // - `Vm::frames` is declared before `Vm::stack`, so `Vm::drop` drops frames while the stack
        //   is still alive, and `CallFrame::drop` skips dropping borrowed handles.
        unsafe {
            let active_runnable = if let Some(runnable) = &function.script_or_module {
                CompactActiveRunnable::borrow_from_option_ref(Some(runnable))
            } else {
                self.frame().active_runnable.borrow_copy()
            };
            let slot = self.frames.as_mut_ptr().add(depth);
            slot.write(CallFrame {
                code_block: FrameHandle::borrow_copy(code),
                pc: slots.pc,
                fp: slots.fp,
                argument_count: slots.argument_count,
                env_fp,
                rp: slots.rp,
                this_offset: slots.this_offset,
                result_place,
                cold: None,
                loop_iteration_count: 0,
                pure_loop_guard_misses: 0,
                active_runnable: FrameHandle::new(active_runnable),
                environments: FrameHandle::borrow_copy(&function.environments),
                realm: FrameHandle::borrow_copy(function.realm()),
                flags: flags | CallFrameFlags::BORROWED_ALL,
            });
            self.frames.set_len(depth + 1);
            self.current_frame_ptr = std::ptr::NonNull::new_unchecked(slot);
        }
    }

    fn install_frame(&mut self, mut frame: CallFrame) {
        // Keep carrying the last active runnable in case the current callframe
        // yields.
        if frame.active_runnable.is_none() {
            let current = self.frame();
            frame.set_active_runnable((*current.active_runnable).clone());
        }
        self.start_frame();
        self.add_frame(frame);
    }

    /// Start a call from the current frame.
    #[inline]
    fn start_frame(&mut self) {
        // Each function call starts with an implicit `undefined` return value.
        self.return_value.overwrite(JsValue::undefined());
    }

    /// Make `frame` the current frame.
    #[allow(
        clippy::inline_always,
        reason = "builds the frame in its place in the frame stack"
    )]
    #[inline(always)]
    fn add_frame(&mut self, frame: CallFrame) {
        // Reserving first leaves no unwinding path that needs a copy of the frame.
        let depth = self.frames.len();
        if depth == self.frames.capacity() {
            self.reserve_frames_slow();
        }
        // The current frame pointer follows the storage, which the reservation
        // can move.
        // SAFETY: The capacity covers the new frame, which is initialized
        // before the length includes it.
        unsafe {
            let slot = self.frames.as_mut_ptr().add(depth);
            slot.write(frame);
            self.frames.set_len(depth + 1);
            self.current_frame_ptr = std::ptr::NonNull::new_unchecked(slot);
        }
    }

    pub(crate) fn push_frame_with_stack(
        &mut self,
        frame: CallFrame,
        this: JsValue,
        function: JsValue,
    ) {
        self.stack.push(this);
        self.stack.push(function);

        self.push_frame(frame);
    }

    /// Restores a previously popped `EXIT_EARLY` frame without altering the value stack
    /// or accumulator, used when a tail call from an `EXIT_EARLY` frame completes natively
    /// or throws before entering a new JavaScript frame.
    #[inline]
    pub(crate) fn restore_exit_frame(&mut self, frame: CallFrame) {
        self.add_frame(frame);
    }

    pub(crate) fn pop_frame(&mut self) -> Option<CallFrame> {
        // Don't pop the dummy frame (index 0).
        if self.frames.len() <= 1 {
            return None;
        }
        let mut popped = self.frames.pop()?;
        // Any frame leaving `Vm::frames` must own all of its GC handles, because
        // the caller may truncate the stack or move the frame into GC-managed storage.
        popped.materialize_borrowed();
        // After popping, the previous frame is the new tip. Re-derive
        // `current_frame_ptr` so subsequent `frame()` calls see it.
        // SAFETY: the length check above guarantees `frames` still has at
        // least the dummy frame, so `last_mut()` is `Some`.
        self.current_frame_ptr =
            std::ptr::NonNull::from(unsafe { self.frames.last_mut().unwrap_unchecked() });
        Some(popped)
    }

    /// Clears and saves a frame's cold state for reuse by a later frame.
    #[cold]
    #[inline(never)]
    fn recycle_cold(&mut self, mut cold: Box<ColdFrameState>) {
        cold.iterators.clear();
        cold.binding_stack.clear();
        cold.disposable_resources = None;
        self.spare_cold = Some(cold);
    }

    /// Returns the current frame's cold state, recycling `spare_cold` if available.
    #[inline]
    fn current_cold_mut(&mut self) -> &mut ColdFrameState {
        // SAFETY: `current_frame_ptr` points to the active frame inside `self.frames`,
        // which is disjoint from `self.spare_cold`.
        let frame = unsafe { self.current_frame_ptr.as_mut() };
        frame
            .cold
            .get_or_insert_with(|| self.spare_cold.take().unwrap_or_default())
    }

    /// Pop a frame that has run to its end, or was left by an error. The next frame that
    /// needs cold state can reuse its allocation.
    pub(crate) fn pop_finished_frame(&mut self) -> Option<()> {
        if self.frames.len() <= 1 {
            return None;
        }
        self.discard_frame();
        Some(())
    }

    /// Save the reference of a binding that the current frame assigns later.
    #[inline]
    pub(crate) fn push_binding_reference(&mut self, binding: BindingReference) {
        self.current_cold_mut().binding_stack.push(binding);
    }

    /// Push an active iterator onto the current frame's iterator stack.
    #[inline]
    pub(crate) fn push_iterator(&mut self, iterator: IteratorRecord) {
        self.current_cold_mut().iterators.push(iterator);
    }

    /// Drop the current frame in place after an ordinary return.
    #[inline]
    fn discard_frame(&mut self) {
        let depth = self.frames.len();
        assert!(depth > 1, "cannot discard the dummy frame");
        // SAFETY: The current frame pointer points to the last of the frames.
        // The frames are contiguous, and the dummy frame below this one makes
        // the previous slot a frame. The shorter length keeps the vector from
        // dropping this frame again.
        unsafe {
            let slot = self.current_frame_ptr.as_ptr();
            let frame = &mut *slot;
            self.frames.set_len(depth - 1);
            self.current_frame_ptr = std::ptr::NonNull::new_unchecked(slot.sub(1));
            if frame.flags.contains(CallFrameFlags::BORROWED_ALL) && frame.cold.is_none() {
                return;
            }
            self.discard_frame_slow(slot);
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn discard_frame_slow(&mut self, slot: *mut CallFrame) {
        // SAFETY: `slot` points to the frame just excluded from `self.frames`.
        unsafe {
            let cold = (*slot).cold.take();
            std::ptr::drop_in_place(slot);
            if let Some(cold) = cold {
                self.recycle_cold(cold);
            }
        }
    }

    /// Store a call's result and skip the instructions that would collect it.
    #[inline]
    pub(crate) fn deliver_result(&mut self, place: ResultPlace, value: JsValue) {
        self.frame_mut().pc += place.collector_width();
        match place {
            ResultPlace::STACK => self.stack.push(value),
            ResultPlace::DISCARD => value.release(),
            ResultPlace::ACCUMULATOR => self.set_return_value(value),
            register => self.set_register(register.to_bits() as usize, value),
        }
    }

    /// Handles an exception thrown at position `pc`.
    ///
    /// Returns `true` if the exception was handled, `false` otherwise.
    #[inline]
    pub(crate) fn handle_exception_at(&mut self, pc: u32) -> bool {
        let frame = self.frame_mut();
        let Some((_, handler)) = frame.code_block().find_handler(pc) else {
            return false;
        };

        let catch_address = handler.handler();
        let environment_sp = frame.env_fp + handler.environment_count;
        let statement = handler.statement;

        // Go to handler location.
        frame.pc = u32::from(catch_address);

        self.frame_mut()
            .truncate_environments(environment_sp as usize);

        // The calls that the error left have not removed their values, and
        // neither have the expressions of this frame that it interrupted.
        if statement {
            let frame = self.frames.last().expect("frame must exist");
            self.stack.truncate_to_operands(frame);
        }

        true
    }

    pub(crate) fn get_return_value(&self) -> JsValue {
        self.return_value.clone()
    }

    pub(crate) fn set_return_value(&mut self, value: JsValue) {
        self.return_value.overwrite(value);
    }

    pub(crate) fn take_return_value(&mut self) -> JsValue {
        std::mem::take(&mut self.return_value)
    }
}

#[allow(clippy::print_stdout)]
#[cfg(feature = "trace")]
impl Context {
    const COLUMN_WIDTH: usize = 26;
    const TIME_COLUMN_WIDTH: usize = Self::COLUMN_WIDTH / 2;
    const OPCODE_COLUMN_WIDTH: usize = Self::COLUMN_WIDTH;
    const OPERAND_COLUMN_WIDTH: usize = Self::COLUMN_WIDTH;
    const NUMBER_OF_COLUMNS: usize = 4;

    pub(crate) fn trace_call_frame(&self) {
        let frame = self.vm.frame();
        let msg = if self.vm.frames.is_empty() {
            " VM Start ".to_string()
        } else {
            format!(
                " Call Frame '{}'{} ",
                frame.code_block().name().to_std_string_escaped(),
                if frame.code_block().name().is_empty() {
                    format!(" [anon#{}]", frame.code_block().debug_id)
                } else {
                    String::new()
                }
            )
        };

        // Only print a functions compiled output if it has not been printed already
        if !frame.code_block.traced.get() {
            println!("{}", *frame.code_block);
            frame.code_block.traced.set(true);
        }
        println!(
            "{msg:-^width$}",
            width = Self::COLUMN_WIDTH * Self::NUMBER_OF_COLUMNS - 10
        );
        println!(
            "{:<TIME_COLUMN_WIDTH$} {:<OPCODE_COLUMN_WIDTH$} {:<OPERAND_COLUMN_WIDTH$} Stack\n",
            "Time",
            "Opcode",
            "Operands",
            TIME_COLUMN_WIDTH = Self::TIME_COLUMN_WIDTH,
            OPCODE_COLUMN_WIDTH = Self::OPCODE_COLUMN_WIDTH,
            OPERAND_COLUMN_WIDTH = Self::OPERAND_COLUMN_WIDTH,
        );
    }

    fn trace_execute_instruction<F>(
        &mut self,
        f: F,
        opcode: Opcode,
    ) -> ControlFlow<CompletionRecord>
    where
        F: FnOnce(&mut Context, Opcode) -> ControlFlow<CompletionRecord>,
    {
        if self.vm.current_frame != Some(self.vm.frame()) {
            println!();
            self.trace_call_frame();
            self.vm.current_frame = Some(self.vm.frame());
        }
        let frame = self.vm.frame();
        let (instruction, _) = frame
            .code_block
            .bytecode
            .next_instruction(frame.pc as usize);
        let operands = self
            .vm
            .frame()
            .code_block()
            .instruction_operands(&instruction);

        let instant = TraceInstant::now();
        let result = self.execute_instruction(f, opcode);
        let duration = instant.elapsed();

        let stack = self
            .vm
            .stack
            .display_trace(self.vm.frame(), self.vm.frames.len() - 1);

        println!(
            "{:<TIME_COLUMN_WIDTH$} {:<OPCODE_COLUMN_WIDTH$} {operands:<OPERAND_COLUMN_WIDTH$} {stack}",
            format!("{}μs", duration.as_micros()),
            opcode.as_str(),
            TIME_COLUMN_WIDTH = Self::TIME_COLUMN_WIDTH,
            OPCODE_COLUMN_WIDTH = Self::OPCODE_COLUMN_WIDTH,
            OPERAND_COLUMN_WIDTH = Self::OPERAND_COLUMN_WIDTH,
        );

        result
    }
}

#[cfg(feature = "jit")]
enum InterpreterJitControl {
    Continue,
    Reschedule,
    Break(CompletionRecord),
}

#[cfg(feature = "jit")]
enum JitRunOutcome {
    Completed(CompletionRecord),
    ReachedCaller,
    RetireAndInterpret,
}

#[cfg(feature = "jit")]
struct SavedActiveJitState {
    backend_id: u64,
    realm_addr: *const (),
    collects_feedback: bool,
    observes_interpreted_sites: bool,
    config_id: Option<u64>,
}

#[cfg(feature = "jit")]
impl SavedActiveJitState {
    fn capture(context: &Context) -> Self {
        Self {
            backend_id: context.active_jit_backend_id,
            realm_addr: context.active_jit_realm_addr,
            collects_feedback: context.collects_jit_feedback,
            observes_interpreted_sites: context.active_jit_observes_interpreted_sites,
            config_id: context.jit_config_id(),
        }
    }

    fn restore(self, context: &mut Context) {
        if self.backend_id != 0
            && context.jit_config_id() == self.config_id
            && crate::jit::native_runtime_allows_restore(context, self.backend_id)
        {
            context.active_jit_backend_id = self.backend_id;
            context.active_jit_realm_addr = self.realm_addr;
            context.collects_jit_feedback = self.collects_feedback;
            context.active_jit_observes_interpreted_sites = self.observes_interpreted_sites;
        } else {
            context.active_jit_backend_id = 0;
            context.active_jit_realm_addr = std::ptr::null();
            context.collects_jit_feedback = if self.backend_id == 0 {
                if context.jit_config_id() == self.config_id {
                    self.collects_feedback
                } else {
                    context.jit_config.is_some()
                }
            } else {
                false
            };
            #[cfg(test)]
            let default_observes = clock_probe::canonical_dispatch();
            #[cfg(not(test))]
            let default_observes = false;
            context.active_jit_observes_interpreted_sites = if self.backend_id == 0 {
                self.observes_interpreted_sites
            } else {
                default_observes
            };
        }
    }
}

#[cfg(feature = "jit")]
struct ActiveJitStateGuard<'a> {
    context: &'a mut Context,
    outer: Option<SavedActiveJitState>,
}

#[cfg(feature = "jit")]
impl<'a> ActiveJitStateGuard<'a> {
    fn enter_interpreter(context: &'a mut Context) -> Self {
        let outer = SavedActiveJitState::capture(context);
        context.clear_active_jit_state();
        Self {
            context,
            outer: Some(outer),
        }
    }
}

#[cfg(feature = "jit")]
impl Drop for ActiveJitStateGuard<'_> {
    fn drop(&mut self) {
        if let Some(outer) = self.outer.take() {
            outer.restore(self.context);
        }
    }
}

#[cfg(all(feature = "jit", test))]
struct TestObservationGuard<'a> {
    context: &'a mut Context,
    outer_observation: bool,
}

#[cfg(all(feature = "jit", test))]
impl<'a> TestObservationGuard<'a> {
    fn enter(context: &'a mut Context, observes: bool) -> Self {
        let outer_observation =
            std::mem::replace(&mut context.active_jit_observes_interpreted_sites, observes);
        Self {
            context,
            outer_observation,
        }
    }
}

#[cfg(all(feature = "jit", test))]
impl Drop for TestObservationGuard<'_> {
    fn drop(&mut self) {
        self.context.active_jit_observes_interpreted_sites = self.outer_observation;
    }
}

#[cfg(feature = "jit")]
struct CheckedOutBackendGuard<'a> {
    context: &'a mut Context,
    realm: &'a Realm,
    backend: Option<Box<crate::jit::JitBackend>>,
    stats_before: crate::jit::JitStats,
    checked_out_config_id: Option<u64>,
    outer: Option<SavedActiveJitState>,
}

#[cfg(feature = "jit")]
impl<'a> CheckedOutBackendGuard<'a> {
    fn enter(
        context: &'a mut Context,
        realm: &'a Realm,
        realm_addr: *const (),
        backend: Box<crate::jit::JitBackend>,
    ) -> Self {
        let stats_before = backend.stats();
        let checked_out_config_id = context.jit_config_id();
        let outer = SavedActiveJitState::capture(context);
        context.active_jit_backend_id = backend.id();
        context.active_jit_realm_addr = realm_addr;
        context.collects_jit_feedback = true;
        context.active_jit_observes_interpreted_sites = backend.observes_interpreted_sites();
        Self {
            context,
            realm,
            backend: Some(backend),
            stats_before,
            checked_out_config_id,
            outer: Some(outer),
        }
    }

    fn run_with_backend(&mut self, caller_depth: usize) -> JitRunOutcome {
        let Self {
            context, backend, ..
        } = self;
        context.run_with_jit_backend(
            backend.as_deref_mut().expect("checked-out JIT backend"),
            caller_depth,
        )
    }

    fn finish_completed(mut self) {
        if let Some(outer) = self.outer.take() {
            outer.restore(self.context);
        }
        if let Some(backend) = self.backend.take() {
            if backend.should_retire_for_context(self.context) {
                let retired_stats = backend.stats();
                let retires_realm = backend.retires_realm();
                drop(backend);
                self.context.checkin_realm_jit_backend(
                    self.realm,
                    None,
                    &self.stats_before,
                    Some(&retired_stats),
                    self.checked_out_config_id,
                    retires_realm,
                );
            } else {
                self.context.checkin_realm_jit_backend(
                    self.realm,
                    Some(backend),
                    &self.stats_before,
                    None,
                    self.checked_out_config_id,
                    false,
                );
            }
        }
    }

    fn finish_retire(mut self) {
        if let Some(outer) = self.outer.take() {
            outer.restore(self.context);
        }
        if let Some(backend) = self.backend.take() {
            debug_assert!(backend.should_retire_for_context(self.context));
            let retired_stats = backend.stats();
            let retires_realm = backend.retires_realm();
            drop(backend);
            self.context.checkin_realm_jit_backend(
                self.realm,
                None,
                &self.stats_before,
                Some(&retired_stats),
                self.checked_out_config_id,
                retires_realm,
            );
        }
    }
}

#[cfg(feature = "jit")]
impl Drop for CheckedOutBackendGuard<'_> {
    fn drop(&mut self) {
        if let Some(outer) = self.outer.take() {
            outer.restore(self.context);
        }
        if let Some(backend) = self.backend.take() {
            // Unwinding on panic: drop the checked-out backend cleanly and
            // transition `RealmJitState::CheckedOut` out so the realm is never
            // left wedged or pointing at a dropped `JitModule`.
            let retires_realm = backend.retires_realm();
            drop(backend);
            self.context.checkin_realm_jit_backend(
                self.realm,
                None,
                &self.stats_before,
                None,
                self.checked_out_config_id,
                retires_realm,
            );
        }
    }
}

impl Context {
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn execute_instruction<F>(&mut self, f: F, opcode: Opcode) -> ControlFlow<CompletionRecord>
    where
        F: FnOnce(&mut Context, Opcode) -> ControlFlow<CompletionRecord>,
    {
        f(self, opcode)
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn execute_one<F>(&mut self, f: F, opcode: Opcode) -> ControlFlow<CompletionRecord>
    where
        F: FnOnce(&mut Context, Opcode) -> ControlFlow<CompletionRecord>,
    {
        if let Err(error) = self.consume_instruction_budget() {
            // Instruction-budget exhaustion is an uncatchable engine error,
            // but it still has to take the ordinary error-unwind path. Returning
            // it directly leaves every nested frame and its registers on the VM
            // stack; a later Context::eval then starts on that stale state and
            // can dispatch unrelated property calls with corrupted operands.
            return self.handle_error(error.into());
        }

        #[cfg(feature = "trace")]
        if self.vm.trace || self.vm.frame().code_block.traceable() {
            self.trace_execute_instruction(f, opcode)
        } else {
            self.execute_instruction(f, opcode)
        }

        #[cfg(not(feature = "trace"))]
        self.execute_instruction(f, opcode)
    }

    /// Execute a boxed native instruction at its bytecode PC using the shared
    /// interpreter handler. A plain PC is returned only within the same frame.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn jit_execute_operation<const CHECK_BUDGET: bool>(
        &mut self,
        pc: u32,
        opcode: Opcode,
        handler: impl FnOnce(&mut Self, usize) -> ControlFlow<CompletionRecord>,
    ) -> u64 {
        self.jit_execute_operation_with_call::<CHECK_BUDGET>(
            pc,
            opcode,
            handler,
            |ctx, depth, pc, _| ctx.jit_finish_call(depth, pc),
        )
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn jit_execute_operation_with_call<const CHECK_BUDGET: bool>(
        &mut self,
        pc: u32,
        opcode: Opcode,
        handler: impl FnOnce(&mut Self, usize) -> ControlFlow<CompletionRecord>,
        enter_callee: impl FnOnce(&mut Self, usize, u32, u64) -> u64,
    ) -> u64 {
        use crate::jit::{JIT_BREAK_BIT, JitExit, JitExitKind, JitExitReason};

        let depth = self.vm.frames.len();
        let code_id = self.vm.frame().code_block.debug_id;
        if opcode == Opcode::Call && self.active_jit_observes_interpreted_sites {
            crate::jit::with_native_backend(self, |context, backend| {
                context.observe_jit_interpreted_site(backend, opcode, pc);
            });
        }
        let flow =
            if CHECK_BUDGET && (cfg!(feature = "trace") || self.requires_execution_checkpoints()) {
                self.vm.frame_mut().pc = pc;
                self.execute_one(|context, _| handler(context, pc as usize), opcode)
            } else {
                handler(self, pc as usize)
            };
        if let ControlFlow::Break(record) = flow {
            self.vm.jit_exit_pending = Some(JitExit {
                kind: JitExitKind::Completion,
                reason: if record.is_throw_completion() {
                    JitExitReason::Exception
                } else {
                    JitExitReason::Return
                },
                pc,
            });
            self.vm.jit_pending = Some(record);
            return JIT_BREAK_BIT;
        }

        let is_tail_call = matches!(
            opcode,
            Opcode::CallTail
                | Opcode::CallTailSpread
                | Opcode::CallTailEval
                | Opcode::CallTailEvalSpread
        );
        match self.vm.frames.len().cmp(&depth) {
            std::cmp::Ordering::Greater => enter_callee(self, depth, pc, code_id),
            std::cmp::Ordering::Equal if is_tail_call && self.vm.frame().pc <= pc => {
                JitExit::encode_with_reason(JitExitKind::Return, JitExitReason::Return, pc)
            }
            std::cmp::Ordering::Equal
                if self.vm.frame().code_block.debug_id == code_id
                    && self.vm.pending_exception.is_none() =>
            {
                u64::from(self.vm.frame().pc)
            }
            _ if opcode == Opcode::Return || is_tail_call => {
                JitExit::encode_with_reason(JitExitKind::Return, JitExitReason::Return, pc)
            }
            _ => JitExit::encode_with_reason(JitExitKind::Call, JitExitReason::Exception, pc),
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn clear_active_jit_state(&mut self) {
        self.active_jit_backend_id = 0;
        self.active_jit_realm_addr = std::ptr::null();
        self.collects_jit_feedback = false;
        #[cfg(test)]
        {
            self.active_jit_observes_interpreted_sites = clock_probe::canonical_dispatch();
        }
        #[cfg(not(test))]
        {
            self.active_jit_observes_interpreted_sites = false;
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn jit_finish_call(&mut self, depth: usize, call_pc: u32) -> u64 {
        let caller = &self.vm.frames[depth - 1];
        let (code_id, next) = (caller.code_block.debug_id, caller.pc);
        let result = if self.active_jit_backend_id == 0 {
            self.run_interpreter_until_frame_depth(depth)
        } else if self.vm.frame().realm.addr() == self.active_jit_realm_addr {
            crate::jit::with_native_backend(self, |context, backend| {
                backend
                    .with_native_call(|backend| {
                        let outcome = context.run_native_callee(backend, depth);
                        if backend.should_retire_for_context(context) {
                            context.clear_active_jit_state();
                        }
                        match outcome {
                            JitRunOutcome::Completed(record) => Some(ControlFlow::Break(record)),
                            JitRunOutcome::ReachedCaller => Some(ControlFlow::Continue(())),
                            JitRunOutcome::RetireAndInterpret => {
                                context.clear_active_jit_state();
                                None
                            }
                        }
                    })
                    .flatten()
            })
            .flatten()
            .unwrap_or_else(|| self.run_interpreter_until_frame_depth(depth))
        } else {
            self.run_cross_realm_until_depth(depth)
        };
        self.jit_call_result(depth, code_id, call_pc, next, result)
    }

    #[cfg(feature = "jit")]
    pub(crate) fn jit_finish_direct_call(
        &mut self,
        depth: usize,
        code_id: u64,
        call_pc: u32,
        next: u32,
        status: u64,
    ) -> u64 {
        use crate::jit::{JitExit, JitExitKind, JitExitReason};

        let returned =
            JitExit::encode_with_reason(JitExitKind::Return, JitExitReason::Return, next);
        if status == returned && self.jit_call_reached_caller(depth, code_id, next) {
            return if self.active_jit_backend_id == 0 {
                JitExit::encode_with_reason(JitExitKind::Deopt, JitExitReason::EntryGuard, next)
            } else {
                u64::from(next)
            };
        }

        let result = match crate::jit::with_native_backend(self, |context, backend| {
            backend.record_scheduler_call_exit(status);
            let outcome = match context.resume_from_jit_status(backend, status) {
                ControlFlow::Break(record) => JitRunOutcome::Completed(record),
                ControlFlow::Continue(()) if context.vm.frames.len() <= depth => {
                    JitRunOutcome::ReachedCaller
                }
                ControlFlow::Continue(()) => context.run_with_jit_backend(backend, depth),
            };
            if backend.should_retire_for_context(context) {
                context.clear_active_jit_state();
            }
            match outcome {
                JitRunOutcome::Completed(record) => Some(ControlFlow::Break(record)),
                JitRunOutcome::ReachedCaller => Some(ControlFlow::Continue(())),
                JitRunOutcome::RetireAndInterpret => {
                    context.clear_active_jit_state();
                    None
                }
            }
        }) {
            Some(Some(result)) => result,
            Some(None) => self.run_interpreter_until_frame_depth(depth),
            None => match self.resume_from_jit_status_without_backend(status) {
                ControlFlow::Break(record) => ControlFlow::Break(record),
                ControlFlow::Continue(()) if self.vm.frames.len() <= depth => {
                    ControlFlow::Continue(())
                }
                ControlFlow::Continue(()) => self.run_interpreter_until_frame_depth(depth),
            },
        };
        self.jit_call_result(depth, code_id, call_pc, next, result)
    }

    #[cfg(feature = "jit")]
    pub(crate) fn jit_call_result(
        &mut self,
        depth: usize,
        code_id: u64,
        call_pc: u32,
        next: u32,
        result: ControlFlow<CompletionRecord>,
    ) -> u64 {
        use crate::jit::{JIT_BREAK_BIT, JitExit, JitExitKind, JitExitReason};

        match result {
            ControlFlow::Continue(()) if self.jit_call_reached_caller(depth, code_id, next) => {
                if self.active_jit_backend_id == 0 {
                    JitExit::encode_with_reason(JitExitKind::Deopt, JitExitReason::EntryGuard, next)
                } else {
                    u64::from(next)
                }
            }
            ControlFlow::Continue(()) => {
                JitExit::encode_with_reason(JitExitKind::Call, JitExitReason::Exception, call_pc)
            }
            ControlFlow::Break(record) => {
                self.vm.jit_exit_pending = Some(JitExit {
                    kind: JitExitKind::Completion,
                    reason: JitExitReason::Exception,
                    pc: call_pc,
                });
                self.vm.jit_pending = Some(record);
                JIT_BREAK_BIT
            }
        }
    }

    #[cfg(feature = "jit")]
    fn jit_call_reached_caller(&self, depth: usize, code_id: u64, next: u32) -> bool {
        self.vm.frames.len() == depth
            && self.vm.frame().code_block.debug_id == code_id
            && self.vm.frame().pc == next
            && self.vm.pending_exception.is_none()
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn consume_instruction_budget(&mut self) -> Result<(), crate::error::EngineError> {
        if !self.requires_execution_checkpoints() {
            return Ok(());
        }
        if self.prepaid_instructions != 0 {
            self.prepaid_instructions -= 1;
            return Ok(());
        }
        self.check_execution_deadline()?;
        if let Some(remaining) = &mut self.instruction_budget_remaining {
            if *remaining == 0 {
                return Err(crate::error::EngineError::NoInstructionsRemain);
            }
            *remaining -= 1;
        }
        Ok(())
    }

    /// Charge a statically proven bytecode range in one operation.
    #[inline]
    pub(crate) fn consume_instruction_budget_batch(
        &mut self,
        count: usize,
    ) -> Result<(), crate::error::EngineError> {
        self.give_back_prepaid_instructions();
        self.check_execution_deadline()?;
        if let Some(remaining) = &mut self.instruction_budget_remaining {
            if *remaining < count {
                *remaining = 0;
                return Err(crate::error::EngineError::NoInstructionsRemain);
            }
            *remaining -= count;
        }
        Ok(())
    }

    /// Charge an instruction run that fits the remaining allowance. A run may
    /// pass the point where the next clock read is due, as long as the clock
    /// has not been due since the dispatch that started it. The next dispatch
    /// then reads the clock, or the handler does with [`Self::read_clock_if_due`]
    /// before a step that can take long. A miss leaves both counters untouched.
    ///
    /// Between two clock reads the interpreter runs at most
    /// [`MAX_INSTRUCTIONS_BETWEEN_CLOCK_READS`] instructions.
    #[inline]
    pub(crate) fn try_charge_fused_instructions(&mut self, count: u8) -> bool {
        debug_assert!(usize::from(count) <= LARGEST_SOFT_RUN);
        // Prepaid instructions come first, because they are the next ones.
        // They end before the next clock read.
        let prepaid = self.prepaid_instructions;
        if prepaid >= u32::from(count) {
            self.prepaid_instructions = prepaid - u32::from(count);
            return true;
        }
        let rest = count - prepaid as u8;
        let has_deadline = self.execution_deadline.is_some();
        if has_deadline && prepaid == 0 && self.execution_deadline_check_countdown == 0 {
            return false;
        }
        if let Some(remaining) = &mut self.instruction_budget_remaining {
            let Some(left) = remaining.checked_sub(usize::from(rest)) else {
                return false;
            };
            *remaining = left;
        }
        #[cfg(test)]
        if has_deadline && self.execution_deadline_check_countdown < rest {
            clock_probe::late_run();
        }
        if has_deadline {
            self.execution_deadline_check_countdown =
                self.execution_deadline_check_countdown.saturating_sub(rest);
        }
        self.prepaid_instructions = 0;
        true
    }

    /// Whether a regular or boxed call can start with its arguments in parameter registers.
    /// Specialized entries and calls still collecting feedback need the original stack layout.
    #[inline]
    pub(crate) fn can_reuse_call_arguments<const BOXED: bool>(&mut self, code: &CodeBlock) -> bool {
        if cfg!(feature = "trace") || code.argument_prologue_end == 0 {
            return false;
        }
        #[cfg(feature = "jit")]
        if BOXED
            && !self.active_jit_observes_interpreted_sites
            && !self.requires_exact_instruction_budget()
            && self.runtime_limits().loop_iteration_limit() == u64::MAX
            && matches!(
                code.jit_ready_entry(self.active_jit_backend_id),
                Some(crate::jit::CompiledEntry::Boxed(_))
            )
        {
            #[cfg(all(test, not(feature = "trace")))]
            {
                self.vm.boxed_reused_argument_frames += 1;
            }
            return true;
        }
        !self.collects_jit_feedback() && !self.requires_execution_checkpoints()
    }

    /// Whether a call can start after the instructions that move the incoming
    /// arguments into parameter registers, which the call skips.
    ///
    /// Under a budget or deadline, the call charges the skipped instructions. If they do not
    /// fit before the instruction limit and the next deadline check, the callee runs them.
    #[cfg(not(feature = "trace"))]
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn try_charge_argument_prologue(&mut self, code: &CodeBlock) -> bool {
        if !self.requires_execution_checkpoints() {
            return true;
        }
        // Prepaid instructions come first, as in `try_charge_fused_instructions`.
        let count = code.argument_prologue_instructions;
        if count <= self.prepaid_instructions {
            self.prepaid_instructions -= count;
            return true;
        }
        self.charge_argument_prologue(code)
    }

    #[cfg(not(feature = "trace"))]
    #[inline(never)]
    fn charge_argument_prologue(&mut self, code: &CodeBlock) -> bool {
        u8::try_from(code.argument_prologue_instructions)
            .is_ok_and(|count| self.try_charge_fused_instructions(count))
    }

    /// Charge the canonical instructions of a callee that ran without a frame.
    /// Returns `false`, and charges nothing, when they do not fit before the
    /// instruction limit, or when the clock read is already due.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) fn try_charge_callee_instructions(&mut self, count: u8) -> bool {
        !self.requires_execution_checkpoints() || self.try_charge_fused_instructions(count)
    }

    /// Maximum additional canonical instructions that a run may charge with
    /// [`Self::charge_fused_instructions`]: the remaining instruction budget,
    /// capped at 255, or none when the clock read is already due.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) fn fused_instruction_allowance(&self) -> u8 {
        if self.clock_read_is_due() {
            return 0;
        }
        match self.instruction_budget_remaining {
            Some(remaining) => {
                u8::try_from(remaining.saturating_add(self.prepaid_instructions as usize))
                    .unwrap_or(u8::MAX)
            }
            None => u8::MAX,
        }
    }

    /// Charge `count` additional canonical instructions proven to fit within
    /// [`Self::fused_instruction_allowance`]. When the run passes the point
    /// where the next clock read is due, the next dispatch reads it.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) fn charge_fused_instructions(&mut self, count: u8) {
        debug_assert!(usize::from(count) <= LARGEST_SOFT_RUN);
        let prepaid = self.prepaid_instructions.min(u32::from(count));
        self.prepaid_instructions -= prepaid;
        let rest = count - prepaid as u8;
        #[cfg(test)]
        if self.execution_deadline.is_some() && self.execution_deadline_check_countdown < rest {
            clock_probe::late_run();
        }
        if let Some(remaining) = &mut self.instruction_budget_remaining {
            debug_assert!(*remaining >= usize::from(rest));
            *remaining -= usize::from(rest);
        }
        if self.execution_deadline.is_some() {
            self.execution_deadline_check_countdown =
                self.execution_deadline_check_countdown.saturating_sub(rest);
        }
    }

    /// Whether the next dispatch reads the clock.
    #[cfg(not(feature = "trace"))]
    #[inline]
    fn clock_read_is_due(&self) -> bool {
        self.execution_deadline_check_countdown == 0
            && self.prepaid_instructions == 0
            && self.execution_deadline.is_some()
    }

    /// Reads the clock now when the next dispatch would. A handler that goes
    /// on to a step that can take long, such as a call into a built-in, calls
    /// this after a fused run, so that the clock is read before that step.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) fn read_clock_if_due(&mut self) -> Result<(), crate::error::EngineError> {
        if self.clock_read_is_due() {
            return self.check_execution_deadline();
        }
        Ok(())
    }

    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn check_execution_deadline(&mut self) -> Result<(), crate::error::EngineError> {
        let Some(deadline) = self.execution_deadline else {
            return Ok(());
        };
        if self.execution_deadline_check_countdown > 0 {
            self.execution_deadline_check_countdown -= 1;
            return Ok(());
        }

        self.read_clock(deadline)
    }

    /// Reads the clock for the deadline, and the flag of the interrupt handle.
    /// Out of line, so that the dispatch keeps only the countdown.
    #[inline(never)]
    fn read_clock(
        &mut self,
        deadline: std::time::Instant,
    ) -> Result<(), crate::error::EngineError> {
        self.execution_deadline_check_countdown = CLOCK_READ_INTERVAL - 1;
        if self
            .interrupt
            .as_ref()
            .is_some_and(crate::context::InterruptHandle::is_interrupted)
        {
            // The next dispatch checks again, so every run stops until the
            // flag is cleared.
            self.execution_deadline_check_countdown = 0;
            return Err(crate::error::EngineError::Interrupted);
        }
        #[cfg(test)]
        if let Some(expired) = clock_probe::read(self.instruction_budget_remaining) {
            return if expired {
                Err(crate::error::EngineError::ExecutionDeadlineExceeded)
            } else {
                Ok(())
            };
        }
        if self.requested_deadline.is_some() && std::time::Instant::now() >= deadline {
            return Err(crate::error::EngineError::ExecutionDeadlineExceeded);
        }
        Ok(())
    }

    /// Cold preemption check invoked by JIT code when `preemption_countdown <= 0`.
    ///
    /// Performs no JS execution or GC allocations so all unboxed JIT values and
    /// borrowed `JsObject` handles remain valid across an `Ok(())` return.
    #[cfg(feature = "jit")]
    #[inline(never)]
    pub(crate) fn check_jit_preemption(&mut self) -> Result<(), crate::error::EngineError> {
        if self.execution_deadline.is_none() {
            self.preemption_countdown = JIT_PREEMPTION_IDLE_COUNTDOWN;
            return Ok(());
        }
        #[cfg(test)]
        clock_probe::jit_poll();
        if self
            .interrupt
            .as_ref()
            .is_some_and(crate::context::InterruptHandle::is_interrupted)
        {
            self.preemption_countdown = 0;
            self.execution_deadline_check_countdown = 0;
            return Err(crate::error::EngineError::Interrupted);
        }
        #[cfg(test)]
        if let Some(expired) = clock_probe::read(self.instruction_budget_remaining) {
            return if expired {
                self.preemption_countdown = 0;
                self.execution_deadline_check_countdown = 0;
                Err(crate::error::EngineError::ExecutionDeadlineExceeded)
            } else {
                self.preemption_countdown = JIT_PREEMPTION_ACTIVE_COUNTDOWN;
                Ok(())
            };
        }
        if let Some(deadline) = self.requested_deadline
            && std::time::Instant::now() >= deadline
        {
            self.preemption_countdown = 0;
            self.execution_deadline_check_countdown = 0;
            return Err(crate::error::EngineError::ExecutionDeadlineExceeded);
        }
        self.preemption_countdown = JIT_PREEMPTION_ACTIVE_COUNTDOWN;
        Ok(())
    }

    /// Checks that `count` native iterations fit within the current frame's
    /// remaining loop limit without consuming them.
    #[inline]
    pub(crate) fn check_loop_iterations(&self, count: u64) -> JsResult<()> {
        let max = self.vm.runtime_limits.loop_iteration_limit();
        let previous_iteration_count = self.vm.frame().loop_iteration_count;

        // Keep `u64::MAX` as the documented disabled sentinel. For finite
        // limits, subtraction avoids overflowing while checking a batch.
        if max != u64::MAX && count > max.saturating_sub(previous_iteration_count) {
            return Err(RuntimeLimitError::LoopIteration.into());
        }

        Ok(())
    }

    /// Charges `count` native iterations against the current frame's loop limit.
    ///
    /// Bytecode loops call this through `IncrementLoopIteration`; built-ins use
    /// it directly when their implementation performs work proportional to a
    /// web-controlled length.
    #[inline]
    pub(crate) fn consume_loop_iterations(&mut self, count: u64) -> JsResult<()> {
        self.check_loop_iterations(count)?;

        let frame = self.vm.frame_mut();
        frame.loop_iteration_count = frame.loop_iteration_count.wrapping_add(count);
        Ok(())
    }

    /// Prepare an error that the running native function returns, before the function leaves
    /// the shadow stack: the error gets the current realm, and the backtrace of
    /// [`Context::native_function_backtrace`].
    #[cold]
    #[inline(never)]
    pub(crate) fn native_function_threw(&self, err: JsError) -> JsError {
        let mut err = err.inject_realm(self.realm().clone());
        self.native_function_backtrace(&mut err);
        err
    }

    /// Give an error that the running native function made itself the backtrace of the stack
    /// as it is now, before the function leaves the shadow stack, so that the backtrace names
    /// the function. Other errors keep their backtrace.
    #[cold]
    #[inline(never)]
    pub(crate) fn native_function_backtrace(&self, err: &mut JsError) {
        err.complete_backtrace(|position| {
            self.vm.shadow_stack.take_in_native(
                &self.vm.frames,
                self.vm.runtime_limits.backtrace_limit(),
                position,
            )
        });
    }

    pub(crate) fn capture_error_backtrace(&self, err: &mut JsError) {
        if err.backtrace.is_none() {
            err.backtrace = Some(
                self.vm
                    .shadow_stack
                    .take(&self.vm.frames, self.vm.runtime_limits.backtrace_limit()),
            );
        }
    }

    pub(crate) fn handle_error(&mut self, mut err: JsError) -> ControlFlow<CompletionRecord> {
        // Capture the backtrace early, before any exception handler check,
        // so that errors caught by internal handlers (e.g. async module
        // evaluation) still carry source position information.
        self.capture_error_backtrace(&mut err);

        // If we hit the execution step limit, bubble up the error to the
        // (Rust) caller instead of trying to handle as an exception.
        if !err.is_catchable() {
            let mut frame = None;
            let mut env_fp = self.vm.frame().environments.len();
            loop {
                if self.vm.frame().exit_early() {
                    break;
                }

                env_fp = self.vm.frame().env_fp as usize;

                let Some(f) = self.vm.pop_frame() else {
                    break;
                };
                frame = Some(f);
            }
            self.vm.frame_mut().truncate_environments(env_fp);
            if let Some(frame) = frame {
                self.vm.stack.truncate_to_frame(&frame);
            }
            return ControlFlow::Break(CompletionRecord::Throw(err));
        }

        if let Some(native) = err.as_native_mut()
            && let ErrorStack::Position(position) = &mut native.stack.0
        {
            let backtrace = self.vm.shadow_stack.take_and_push(
                &self.vm.frames,
                self.vm.runtime_limits.backtrace_limit(),
                position.clone(),
            );
            native.stack.0 = ErrorStack::Backtrace(backtrace);
        }

        // Note: -1 because we increment after fetching the opcode.
        let pc = self.vm.frame().pc.saturating_sub(1);
        if self.vm.handle_exception_at(pc) {
            self.vm.pending_exception = Some(err);
            return ControlFlow::Continue(());
        }

        // Inject realm before crossing the function boundary
        let err = err.inject_realm(self.realm().clone());

        self.vm.pending_exception = Some(err);
        self.handle_throw()
    }

    fn handle_return(&mut self) -> ControlFlow<CompletionRecord> {
        let result = self.vm.take_return_value();
        self.handle_return_value(result)
    }

    /// Return `result` from the current frame. The accumulator holds no value afterwards.
    #[inline]
    pub(crate) fn handle_return_value(&mut self, result: JsValue) -> ControlFlow<CompletionRecord> {
        let frame = self.vm.frame();
        let exit_early = frame.exit_early();
        let frame_pointer = frame.frame_pointer();
        let result_place = frame.result_place;
        if exit_early {
            self.vm.frame_mut().materialize_borrowed();
            self.vm.stack.stack.truncate(frame_pointer);
            return ControlFlow::Break(CompletionRecord::Return(result));
        }
        if result_place != ResultPlace::STACK {
            // Pop the frame before truncating the stack so borrowed handles
            // never outlive the callee object rooted at `stack[function_index]`.
            self.vm.discard_frame();
            self.vm.stack.truncate(frame_pointer);
            self.deliver_call_result(result_place, result);
            return ControlFlow::Continue(());
        }

        // The return value takes the place of the callee's frame.
        self.vm.discard_frame();
        self.vm.stack.truncate(frame_pointer);
        self.vm.stack.push(result);
        ControlFlow::Continue(())
    }

    /// Fast return path for fused interpreter return handlers.
    ///
    /// Writes `exit_early_pc` only when exiting early, avoiding both the dead `pc` store
    /// and the 40-byte `ControlFlow<CompletionRecord>` return buffer on ordinary JS returns.
    #[cfg(not(feature = "trace"))]
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn return_from_interpreter(
        &mut self,
        result: JsValue,
        exit_early_pc: u32,
        completion: &mut Option<CompletionRecord>,
    ) -> bool {
        let frame = self.vm.frame();
        if frame.exit_early() {
            return self.return_exit_early_cold(result, exit_early_pc, completion);
        }
        let frame_pointer = frame.frame_pointer();
        let result_place = frame.result_place;
        // Pop the frame before truncating the stack so borrowed handles
        // never outlive the callee object rooted at `stack[function_index]`.
        self.vm.discard_frame();
        self.vm.stack.truncate(frame_pointer);
        if result_place == ResultPlace::STACK {
            self.vm.stack.push(result);
        } else {
            self.deliver_call_result(result_place, result);
        }
        false
    }

    #[cfg(not(feature = "trace"))]
    #[cold]
    #[inline(never)]
    fn return_exit_early_cold(
        &mut self,
        result: JsValue,
        exit_early_pc: u32,
        completion: &mut Option<CompletionRecord>,
    ) -> bool {
        let frame = self.vm.frame_mut();
        frame.pc = exit_early_pc;
        let frame_pointer = frame.frame_pointer();
        frame.materialize_borrowed();
        self.vm.stack.truncate(frame_pointer);
        *completion = Some(CompletionRecord::Return(result));
        true
    }

    /// Store a planned result when its collecting instructions can be skipped.
    /// Otherwise the interpreter picks it up at the original continuation.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn deliver_call_result(&mut self, place: ResultPlace, value: JsValue) {
        let count = if place == ResultPlace::ACCUMULATOR {
            2
        } else {
            1
        };
        if self.requires_execution_checkpoints() && !self.try_charge_fused_instructions(count) {
            self.vm.stack.push(value);
        } else {
            self.vm.deliver_result(place, value);
        }
    }

    /// Perform the normal VM return transition for generated code.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_handle_return(&mut self) -> u64 {
        let result = self.handle_return();
        let pc = self.vm.frame().pc;
        match result {
            ControlFlow::Continue(()) => crate::jit::JitExit::encode_with_reason(
                crate::jit::JitExitKind::Return,
                crate::jit::JitExitReason::Return,
                pc,
            ),
            ControlFlow::Break(record) => {
                self.vm.jit_exit_pending = Some(crate::jit::JitExit {
                    kind: crate::jit::JitExitKind::Return,
                    reason: crate::jit::JitExitReason::Return,
                    pc,
                });
                self.vm.jit_pending = Some(record);
                crate::jit::JIT_BREAK_BIT
            }
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn jit_handle_error(&mut self, error: JsError) -> u64 {
        use crate::jit::{JIT_BREAK_BIT, JitExit, JitExitKind, JitExitReason};

        let pc = self.vm.frame().pc;
        match self.handle_error(error) {
            ControlFlow::Continue(()) => {
                JitExit::encode_with_reason(JitExitKind::Call, JitExitReason::Exception, pc)
            }
            ControlFlow::Break(record) => {
                self.vm.jit_exit_pending = Some(JitExit {
                    kind: JitExitKind::Completion,
                    reason: JitExitReason::Exception,
                    pc,
                });
                self.vm.jit_pending = Some(record);
                JIT_BREAK_BIT
            }
        }
    }

    /// Unwind the VM for an uncatchable JIT preemption error (`Interrupted` or
    /// `ExecutionDeadlineExceeded`) and return `JIT_BREAK_BIT`.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_handle_preemption(
        &mut self,
        error: crate::error::EngineError,
        pc: u32,
    ) -> u64 {
        use crate::jit::{JIT_BREAK_BIT, JitExit, JitExitKind, JitExitReason};

        self.vm.frame_mut().pc = pc;
        match self.handle_error(error.into()) {
            ControlFlow::Break(record) => {
                self.vm.jit_exit_pending = Some(JitExit {
                    kind: JitExitKind::Budget,
                    reason: JitExitReason::RuntimeLimit,
                    pc,
                });
                self.vm.jit_pending = Some(record);
                JIT_BREAK_BIT
            }
            ControlFlow::Continue(()) => {
                unreachable!("preemption errors are uncatchable")
            }
        }
    }

    fn handle_yield(&mut self) -> ControlFlow<CompletionRecord> {
        let result = self.vm.take_return_value();
        if self.vm.frame().exit_early() {
            return ControlFlow::Break(CompletionRecord::Normal(result));
        }

        self.vm.stack.push(result);
        self.vm.pop_frame().expect("frame must exist");
        ControlFlow::Continue(())
    }

    fn handle_throw(&mut self) -> ControlFlow<CompletionRecord> {
        if self
            .vm
            .pending_exception
            .as_ref()
            .is_some_and(|err| err.backtrace.is_none())
        {
            let limit = self.vm.runtime_limits.backtrace_limit();
            let backtrace = self.vm.shadow_stack.take(&self.vm.frames, limit);
            self.vm
                .pending_exception
                .as_mut()
                .expect("pending exception must exist")
                .backtrace = Some(backtrace);
        }

        let mut env_fp = self.vm.frame().env_fp;
        if self.vm.frame().exit_early() {
            self.vm.frame_mut().materialize_borrowed();
            self.vm.frame_mut().truncate_environments(env_fp as usize);
            let frame = self.vm.frames.last().expect("frame must exist");
            self.vm.stack.truncate_to_frame(frame);
            return ControlFlow::Break(CompletionRecord::Throw(
                self.vm
                    .pending_exception
                    .take()
                    .expect("Err must exist for a CompletionType::Throw"),
            ));
        }

        let mut frame = self.vm.pop_frame().expect("frame must exist");

        loop {
            env_fp = self.vm.frame().env_fp;
            let pc = self.vm.frame().pc;
            let exit_early = self.vm.frame().exit_early();

            if self.vm.handle_exception_at(pc) {
                return ControlFlow::Continue(());
            }

            if exit_early {
                return ControlFlow::Break(CompletionRecord::Throw(
                    self.vm
                        .pending_exception
                        .take()
                        .expect("Err must exist for a CompletionType::Throw"),
                ));
            }

            let Some(f) = self.vm.pop_frame() else {
                break;
            };
            frame = f;
        }
        self.vm.frame_mut().truncate_environments(env_fp as usize);
        self.vm.stack.truncate_to_frame(&frame);
        ControlFlow::Continue(())
    }

    /// Runs the current frame to completion, yielding to the caller each time `budget`
    /// "clock cycles" have passed.
    #[allow(clippy::future_not_send)]
    pub(crate) async fn run_async_with_budget(&mut self, budget: u32) -> CompletionRecord {
        let mut runtime_budget: u32 = budget;

        while let Some(byte) = self
            .vm
            .frame()
            .code_block
            .bytecode
            .canonical_bytes()
            .get(self.vm.frame().pc as usize)
        {
            let opcode = Opcode::decode(*byte);

            match self.execute_one(
                |context, opcode| {
                    let frame = context.vm.frame();
                    let pc = frame.pc as usize;

                    OPCODE_HANDLERS_BUDGET[opcode as usize](context, pc, &mut runtime_budget)
                },
                opcode,
            ) {
                ControlFlow::Continue(()) => {}
                ControlFlow::Break(value) => return value,
            }

            if runtime_budget == 0 {
                runtime_budget = budget;
                yield_now().await;
            }
        }

        CompletionRecord::Throw(JsError::from_native(JsNativeError::error()))
    }

    /// Run the current frame using only the bytecode interpreter.
    pub(crate) fn run_interpreter(&mut self) -> CompletionRecord {
        match self.run_interpreter_while(|_| true) {
            ControlFlow::Break(record) => record,
            ControlFlow::Continue(()) => unreachable!("the interpreter has no frame boundary"),
        }
    }

    /// Runs the interpreter loop while `should_continue` holds. With an
    /// instruction budget or a deadline, and when no native code can run
    /// inside the loop, it pays for dispatches in batches.
    #[inline]
    fn run_interpreter_while(
        &mut self,
        should_continue: impl Fn(&Self) -> bool,
    ) -> ControlFlow<CompletionRecord> {
        #[cfg(not(feature = "trace"))]
        if self.uses_prepaid_instructions() {
            let result = self.run_interpreter_loop::<true>(should_continue);
            self.give_back_prepaid_instructions();
            return result;
        }
        self.run_interpreter_loop::<false>(should_continue)
    }

    /// Whether the interpreter loop pays for dispatches in advance. The
    /// tests of metering with dispatch of one canonical instruction at a time
    /// charge each dispatch.
    #[cfg(not(feature = "trace"))]
    #[inline]
    fn uses_prepaid_instructions(&self) -> bool {
        #[cfg(test)]
        if clock_probe::canonical_dispatch() {
            return false;
        }
        self.requires_execution_checkpoints()
    }

    #[inline]
    fn run_interpreter_loop<const PREPAID: bool>(
        &mut self,
        should_continue: impl Fn(&Self) -> bool,
    ) -> ControlFlow<CompletionRecord> {
        #[cfg(not(feature = "trace"))]
        let mut completion = None;

        while should_continue(self) {
            let frame = self.vm.frame();
            let pc = frame.pc;
            #[cfg(feature = "trace")]
            let Some(&byte) = frame.code_block.bytecode.canonical_bytes().get(pc as usize) else {
                return ControlFlow::Break(CompletionRecord::Throw(JsError::from_native(
                    JsNativeError::error(),
                )));
            };
            #[cfg(not(feature = "trace"))]
            let Some((&byte, operands)) = frame
                .code_block
                .bytecode
                .interpreter_bytes()
                .get(pc as usize..)
                .and_then(<[u8]>::split_first)
            else {
                return ControlFlow::Break(CompletionRecord::Throw(JsError::from_native(
                    JsNativeError::error(),
                )));
            };
            let opcode = Opcode::decode(byte);

            #[cfg(feature = "trace")]
            if let ControlFlow::Break(value) = self.execute_one(
                |context, opcode| OPCODE_HANDLERS[opcode as usize](context, pc as usize),
                opcode,
            ) {
                return ControlFlow::Break(value);
            }

            #[cfg(not(feature = "trace"))]
            {
                let operands = std::ptr::NonNull::from(operands);
                if PREPAID && self.prepaid_instructions != 0 {
                    self.prepaid_instructions -= 1;
                } else if let Err(error) = if PREPAID {
                    self.refill_prepaid_instructions()
                } else {
                    self.consume_instruction_budget()
                } {
                    // Route limit errors through ordinary frame unwinding.
                    if let ControlFlow::Break(record) = self.handle_error(error.into()) {
                        return ControlFlow::Break(record);
                    }
                    continue;
                }
                // SAFETY: The current frame owns the bytecode. A successful budget
                // check leaves that frame in place, and handlers decode before running
                // any operation that can change frames.
                if unsafe { opcode.dispatch_interpreter(self, pc, operands, &mut completion) } {
                    return ControlFlow::Break(
                        completion.expect("a completed opcode must provide its record"),
                    );
                }
            }
        }

        ControlFlow::Continue(())
    }

    #[cfg(all(feature = "jit", not(feature = "trace")))]
    #[inline]
    fn dispatch_interpreter_image(
        &mut self,
        opcode: Opcode,
        pc: u32,
        operands: std::ptr::NonNull<[u8]>,
        completion: &mut Option<CompletionRecord>,
    ) -> bool {
        if let Err(error) = self.consume_instruction_budget() {
            if let ControlFlow::Break(record) = self.handle_error(error.into()) {
                *completion = Some(record);
                return true;
            }
            return false;
        }
        // SAFETY: the current frame retains the image until the handler
        // has decoded its operands. A successful budget check leaves that frame in place.
        unsafe { opcode.dispatch_interpreter(self, pc, operands, completion) }
    }

    #[cfg(feature = "jit")]
    #[inline]
    fn scheduler_bytecode<const OBSERVE_SITES: bool>(code: &CodeBlock) -> &[u8] {
        #[cfg(not(feature = "trace"))]
        if !OBSERVE_SITES {
            return code.bytecode.interpreter_bytes();
        }
        code.bytecode.canonical_bytes()
    }

    #[cfg(feature = "jit")]
    #[inline]
    fn dispatch_scheduler_opcode<const OBSERVE_SITES: bool>(
        &mut self,
        backend: &mut crate::jit::JitBackend,
        opcode: Opcode,
        pc: u32,
        #[cfg(not(feature = "trace"))] operands: std::ptr::NonNull<[u8]>,
        completion: &mut Option<CompletionRecord>,
    ) -> bool {
        #[cfg(not(feature = "trace"))]
        if !OBSERVE_SITES {
            return if opcode.exposes_native_runtime() {
                backend.with_native_runtime(self, |context| {
                    context.dispatch_interpreter_image(opcode, pc, operands, completion)
                })
            } else {
                self.dispatch_interpreter_image(opcode, pc, operands, completion)
            };
        }
        if OBSERVE_SITES {
            self.observe_jit_interpreted_site(backend, opcode, pc);
        }
        let flow = if opcode.exposes_native_runtime() {
            backend.with_native_runtime(self, |context| {
                context.execute_one(
                    |context, opcode| OPCODE_HANDLERS[opcode as usize](context, pc as usize),
                    opcode,
                )
            })
        } else {
            self.execute_one(
                |context, opcode| OPCODE_HANDLERS[opcode as usize](context, pc as usize),
                opcode,
            )
        };
        if let ControlFlow::Break(record) = flow {
            *completion = Some(record);
            return true;
        }
        false
    }

    /// Run a scheduler-owned interpreter frame to its next frame transition.
    #[cfg(feature = "jit")]
    pub(crate) fn run_interpreter_until_frame_change(
        &mut self,
        frame_depth: usize,
    ) -> ControlFlow<CompletionRecord> {
        self.run_interpreter_while(|ctx| ctx.vm.frames.len() == frame_depth)
    }

    /// Follow interpreter calls until control reaches the native caller.
    #[cfg(feature = "jit")]
    pub(crate) fn run_interpreter_until_frame_depth(
        &mut self,
        caller_depth: usize,
    ) -> ControlFlow<CompletionRecord> {
        self.run_interpreter_while(|ctx| ctx.vm.frames.len() > caller_depth)
    }

    #[cfg(feature = "jit")]
    fn run_interpreter_until_frame_change_with_jit(
        &mut self,
        frame_depth: usize,
        backend: &mut crate::jit::JitBackend,
    ) -> ControlFlow<CompletionRecord> {
        if backend.observes_interpreted_sites() {
            return self
                .run_interpreter_until_frame_change_with_backend::<true>(frame_depth, backend);
        }
        if self.vm.frame().jit_osr_closed() {
            return backend.with_native_runtime(self, |context| {
                context.run_interpreter_while(|ctx| {
                    ctx.vm.frames.len() == frame_depth && ctx.active_jit_backend_id != 0
                })
            });
        }
        self.run_interpreter_until_frame_change_with_backend::<false>(frame_depth, backend)
    }

    /// Run a scheduler-owned interpreter frame while checking only explicit PC
    /// decreases for loop OSR. The const diagnostic mode gives production a
    /// branch-free pre-op path; otherwise a runtime diagnostics check on every
    /// bytecode materially regresses large denied workloads.
    #[cfg(feature = "jit")]
    fn run_interpreter_until_frame_change_with_backend<const OBSERVE_SITES: bool>(
        &mut self,
        frame_depth: usize,
        backend: &mut crate::jit::JitBackend,
    ) -> ControlFlow<CompletionRecord> {
        let mut completion = None;
        while self.vm.frames.len() == frame_depth {
            let frame = self.vm.frame();
            let pc = frame.pc;
            let code_id = frame.code_block.debug_id;
            let Some((&byte, operands)) =
                Self::scheduler_bytecode::<OBSERVE_SITES>(&frame.code_block)
                    .get(pc as usize..)
                    .and_then(<[u8]>::split_first)
            else {
                return ControlFlow::Break(CompletionRecord::Throw(JsError::from_native(
                    JsNativeError::error(),
                )));
            };
            let opcode = Opcode::decode(byte);
            let can_observe_loop_backedge =
                crate::jit::JitBackend::can_observe_loop_backedge_opcode(opcode);
            #[cfg(not(feature = "trace"))]
            let operands = std::ptr::NonNull::from(operands);
            #[cfg(feature = "trace")]
            let _ = operands;
            if self.dispatch_scheduler_opcode::<OBSERVE_SITES>(
                backend,
                opcode,
                pc,
                #[cfg(not(feature = "trace"))]
                operands,
                &mut completion,
            ) {
                return ControlFlow::Break(completion.expect("scheduler completion"));
            }
            if self.active_jit_backend_id == 0 || backend.should_retire_for_context(self) {
                return ControlFlow::Continue(());
            }

            let observed_backedge =
                if can_observe_loop_backedge && self.vm.frames.len() == frame_depth {
                    let frame = self.vm.frame();
                    (frame.pc < pc
                        && frame.code_block.debug_id == code_id
                        && crate::jit::JitBackend::is_observed_loop_backedge(
                            frame.code_block.as_ref(),
                            pc,
                            frame.pc,
                        ))
                    .then_some(frame.pc)
                } else {
                    None
                };
            if let Some(next_pc) = observed_backedge {
                let code = self.vm.frame().code_block.clone();
                if self.vm.frame().jit_osr_closed() {
                    if OBSERVE_SITES {
                        backend.record_closed_loop_backedge(&code, next_pc, pc);
                    }
                } else {
                    backend.record_loop_backedge(&code, next_pc, pc);
                    match self.schedule_jit_loop_backedge(backend, &code, next_pc, pc) {
                        InterpreterJitControl::Continue => {}
                        InterpreterJitControl::Reschedule => return ControlFlow::Continue(()),
                        InterpreterJitControl::Break(record) => {
                            return ControlFlow::Break(record);
                        }
                    }
                }
            }
        }

        ControlFlow::Continue(())
    }

    #[cfg(feature = "jit")]
    fn schedule_jit_loop_backedge(
        &mut self,
        backend: &mut crate::jit::JitBackend,
        code: &CodeBlock,
        header_pc: u32,
        backedge_pc: u32,
    ) -> InterpreterJitControl {
        use crate::jit::{JIT_BREAK_BIT, JitExit, JitExitKind, JitLoopScheduleAction};

        let action = backend.schedule_loop_backedge(code, header_pc, backedge_pc, self);
        if action == JitLoopScheduleAction::Boxed && code.is_ordinary() {
            if !backend.is_hot(code) {
                return InterpreterJitControl::Continue;
            }
            if backend.admit_function_entry(code) {
                if backend.awaits_boxed_entry(code, self) {
                    return InterpreterJitControl::Continue;
                }
                // Boxed OSR runs the rest of the function and can pop this
                // frame, so close the original frame before invoking it.
                self.vm.frame_mut().mark_jit_osr_closed();
                self.vm.frame_mut().mark_jit_entry_attempted();
                if let Some(status) = backend.invoke_boxed_loop(code, self, header_pc) {
                    if status & JIT_BREAK_BIT != 0 {
                        return match self.vm.jit_pending.take() {
                            Some(record) => InterpreterJitControl::Break(record),
                            None => self.invalid_jit_loop_metadata(backend),
                        };
                    }
                    if let Some(exit) = JitExit::decode(status)
                        && exit.kind == JitExitKind::Deopt
                    {
                        self.vm.frame_mut().pc = exit.pc;
                        backend.record_deopt();
                    }
                    return InterpreterJitControl::Reschedule;
                }
            }
        }

        match action {
            JitLoopScheduleAction::Cold => InterpreterJitControl::Continue,
            JitLoopScheduleAction::Closed
            | JitLoopScheduleAction::Boxed
            | JitLoopScheduleAction::Resume => {
                self.vm.frame_mut().mark_jit_osr_closed();
                InterpreterJitControl::Reschedule
            }
            JitLoopScheduleAction::Break => {
                self.vm.frame_mut().mark_jit_osr_closed();
                let Some(record) = self.vm.jit_pending.take() else {
                    return self.invalid_jit_loop_metadata(backend);
                };
                self.vm.jit_exit_pending = None;
                InterpreterJitControl::Break(record)
            }
            JitLoopScheduleAction::Invalid => self.invalid_jit_loop_metadata(backend),
        }
    }

    #[cfg(feature = "jit")]
    fn invalid_jit_loop_metadata(
        &mut self,
        backend: &mut crate::jit::JitBackend,
    ) -> InterpreterJitControl {
        self.vm.frame_mut().mark_jit_osr_closed();
        self.vm.jit_pending = None;
        self.vm.jit_exit_pending = None;
        backend.mark_compromised();
        let error = crate::error::PanicError::new("invalid JIT loop exit metadata").into();
        match self.handle_error(error) {
            ControlFlow::Break(record) => InterpreterJitControl::Break(record),
            ControlFlow::Continue(()) => unreachable!("engine errors are uncatchable"),
        }
    }

    #[cfg(feature = "jit")]
    fn observe_jit_interpreted_site(
        &self,
        backend: &mut crate::jit::JitBackend,
        opcode: Opcode,
        pc: u32,
    ) {
        let observe_call =
            backend.observes_call_sites() && matches!(opcode, Opcode::Call | Opcode::CallTail);
        let observe_storage = backend.observes_storage_sites()
            && matches!(
                opcode,
                Opcode::GetLengthProperty
                    | Opcode::GetPropertyByName
                    | Opcode::GetPropertyByNameWithThis
                    | Opcode::GetPropertyByValue
                    | Opcode::GetPropertyByValuePush
            );
        if !observe_call && !observe_storage {
            return;
        }

        let (instruction, _) = self
            .vm
            .frame()
            .code_block
            .bytecode
            .next_instruction(pc as usize);
        let code = self.vm.frame().code_block.clone();

        match instruction {
            Instruction::Call { argument_count } | Instruction::CallTail { argument_count }
                if observe_call =>
            {
                backend.observe_call_site(&code, pc, self, usize::from(argument_count));
            }
            Instruction::GetLengthProperty { .. } if observe_storage => {
                backend.observe_storage_site(
                    &code,
                    pc,
                    crate::jit::JitStorageSiteKind::Length,
                    None,
                );
            }
            Instruction::GetPropertyByName {
                value, ic_index, ..
            }
            | Instruction::GetPropertyByNameWithThis {
                value, ic_index, ..
            } if observe_storage => {
                let inline_cache_hit = self
                    .vm
                    .get_register(usize::from(value))
                    .as_object_borrowed()
                    .map(|object| {
                        let object = object.borrow();
                        code.ic[usize::from(ic_index)].get(object.shape()).is_some()
                    });
                backend.observe_storage_site(
                    &code,
                    pc,
                    crate::jit::JitStorageSiteKind::Named,
                    inline_cache_hit,
                );
            }
            Instruction::GetPropertyByValue {
                key,
                object,
                ic_index,
                ..
            }
            | Instruction::GetPropertyByValuePush {
                key,
                object,
                ic_index,
                ..
            } if observe_storage => {
                let key = self.vm.get_register(usize::from(key));
                let object = self.vm.get_register(usize::from(object));
                let observation = match (key.variant(), object.as_object_borrowed()) {
                    (crate::value::JsVariant::Integer32(index), Some(object)) if index >= 0 => {
                        let object = object.borrow();
                        let hit = code.element_ic[usize::from(ic_index)]
                            .matches(object.shape())
                            .is_some()
                            && object
                                .properties()
                                .get_indexed_data_property(index as u32)
                                .is_some();
                        (crate::jit::JitStorageSiteKind::Dense, Some(hit))
                    }
                    _ => (crate::jit::JitStorageSiteKind::Computed, None),
                };
                backend.observe_storage_site(&code, pc, observation.0, observation.1);
            }
            _ => {}
        }
    }

    /// Whether the active JIT backend has decided that a call of `code` from
    /// the interpreter stays in the interpreter: a hot function with no call
    /// that is too small to be worth an entry into compiled code. The JIT has
    /// no more to learn from such a call.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn jit_leaves_to_interpreter(&self, code: &CodeBlock) -> bool {
        self.active_jit_backend_id != 0
            && matches!(
                code.jit_admission(self.active_jit_backend_id),
                JitAdmissionState::DeniedLeaf | JitAdmissionState::DeniedSmall
            )
    }

    /// Whether the active JIT backend has compiled code that a call of `code`
    /// enters.
    #[cfg(all(feature = "jit", not(feature = "trace")))]
    #[inline]
    pub(crate) fn jit_has_entry(&self, code: &CodeBlock) -> bool {
        self.active_jit_backend_id != 0
            && code.jit_ready_entry(self.active_jit_backend_id).is_some()
    }

    #[cfg(feature = "jit")]
    pub(crate) fn run(&mut self) -> CompletionRecord {
        if self.jit_config.is_none() {
            #[cfg(test)]
            {
                let guard = TestObservationGuard::enter(self, clock_probe::canonical_dispatch());
                return guard.context.run_interpreter();
            }
            #[cfg(not(test))]
            return self.run_interpreter();
        }
        // Native code reads and changes the budget directly.
        self.give_back_prepaid_instructions();
        if self.jit_leaves_to_interpreter(&self.vm.frame().code_block) {
            return self.run_interpreter_without_active_jit();
        }
        let realm_addr = self.vm.frame().realm.addr();
        if self.active_jit_backend_id != 0 && realm_addr == self.active_jit_realm_addr {
            if let Some(record) = crate::jit::with_native_backend(self, |context, backend| {
                backend
                    .with_native_call(|backend| {
                        let outcome = context.run_native_callee(backend, 0);
                        if backend.should_retire_for_context(context) {
                            context.clear_active_jit_state();
                        }
                        match outcome {
                            JitRunOutcome::Completed(record) => Some(record),
                            JitRunOutcome::ReachedCaller => {
                                unreachable!("host call has no scheduler boundary")
                            }
                            JitRunOutcome::RetireAndInterpret => {
                                context.clear_active_jit_state();
                                None
                            }
                        }
                    })
                    .flatten()
            })
            .flatten()
            {
                return record;
            }
            return self.run_interpreter_without_active_jit();
        }
        let realm = self.vm.frame().realm.clone();
        let Some(backend) = self.checkout_realm_jit_backend(&realm) else {
            return self.run_interpreter_without_active_jit();
        };
        self.run_checked_out_jit_backend(&realm, realm_addr, backend)
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn run_interpreter_without_active_jit(&mut self) -> CompletionRecord {
        let guard = ActiveJitStateGuard::enter_interpreter(self);
        guard.context.run_interpreter()
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn run_checked_out_jit_backend(
        &mut self,
        realm: &Realm,
        realm_addr: *const (),
        backend: Box<crate::jit::JitBackend>,
    ) -> CompletionRecord {
        let mut guard = CheckedOutBackendGuard::enter(self, realm, realm_addr, backend);
        let outcome = guard.run_with_backend(0);
        match outcome {
            JitRunOutcome::Completed(record) => {
                guard.finish_completed();
                record
            }
            JitRunOutcome::RetireAndInterpret => {
                guard.finish_retire();
                self.run_interpreter_without_active_jit()
            }
            JitRunOutcome::ReachedCaller => unreachable!("root JIT run has no caller boundary"),
        }
    }

    #[cfg(feature = "jit")]
    #[cold]
    #[inline(never)]
    fn run_cross_realm_until_depth(
        &mut self,
        caller_depth: usize,
    ) -> ControlFlow<CompletionRecord> {
        let realm = self.vm.frame().realm.clone();
        let realm_addr = realm.addr();
        let Some(backend) = self.checkout_realm_jit_backend(&realm) else {
            let guard = ActiveJitStateGuard::enter_interpreter(self);
            return guard
                .context
                .run_interpreter_until_frame_depth(caller_depth);
        };

        let mut guard = CheckedOutBackendGuard::enter(self, &realm, realm_addr, backend);
        let outcome = guard.run_with_backend(caller_depth);
        match outcome {
            JitRunOutcome::Completed(record) => {
                guard.finish_completed();
                ControlFlow::Break(record)
            }
            JitRunOutcome::ReachedCaller => {
                guard.finish_completed();
                ControlFlow::Continue(())
            }
            JitRunOutcome::RetireAndInterpret => {
                guard.finish_retire();
                let interp_guard = ActiveJitStateGuard::enter_interpreter(self);
                interp_guard
                    .context
                    .run_interpreter_until_frame_depth(caller_depth)
            }
        }
    }

    #[cfg(not(feature = "jit"))]
    pub(crate) fn run(&mut self) -> CompletionRecord {
        self.run_interpreter()
    }

    #[cfg(feature = "jit")]
    fn run_native_callee(
        &mut self,
        backend: &mut crate::jit::JitBackend,
        caller_depth: usize,
    ) -> JitRunOutcome {
        debug_assert_eq!(self.vm.frame().realm.addr(), self.active_jit_realm_addr);
        if let Some(status) = backend.invoke_ready_callee(self) {
            if let ControlFlow::Break(record) = self.resume_from_jit_status(backend, status) {
                return JitRunOutcome::Completed(record);
            }
            if self.vm.frames.len() <= caller_depth {
                return JitRunOutcome::ReachedCaller;
            }
        }
        self.run_with_jit_backend(backend, caller_depth)
    }

    #[cfg(feature = "jit")]
    fn resume_from_jit_status_without_backend(
        &mut self,
        status: u64,
    ) -> ControlFlow<CompletionRecord> {
        use crate::jit::{JIT_BREAK_BIT, JitExit, JitExitKind, JitExitReason};

        if status & JIT_BREAK_BIT != 0 {
            return ControlFlow::Break(
                self.vm
                    .jit_pending
                    .take()
                    .expect("native completion record"),
            );
        }
        if JitExit::has_status(status, JitExitKind::Return, JitExitReason::Return) {
            return ControlFlow::Continue(());
        }
        match JitExit::decode(status) {
            Some(JitExit {
                kind: JitExitKind::Completion | JitExitKind::Budget,
                ..
            }) => {
                return ControlFlow::Break(
                    self.vm
                        .jit_pending
                        .take()
                        .expect("native completion record"),
                );
            }
            Some(JitExit {
                kind: JitExitKind::Deopt,
                pc,
                ..
            }) => {
                self.vm.frame_mut().pc = pc;
            }
            Some(JitExit {
                kind: JitExitKind::EntryRejected | JitExitKind::Continuation,
                ..
            }) => {
                return ControlFlow::Break(CompletionRecord::Throw(JsNativeError::error().into()));
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }

    #[cfg(feature = "jit")]
    fn resume_from_jit_status(
        &mut self,
        backend: &mut crate::jit::JitBackend,
        status: u64,
    ) -> ControlFlow<CompletionRecord> {
        use crate::jit::{JIT_BREAK_BIT, JitExit, JitExitKind, JitExitReason};

        if status & JIT_BREAK_BIT != 0 {
            return ControlFlow::Break(
                self.vm
                    .jit_pending
                    .take()
                    .expect("native completion record"),
            );
        }
        if JitExit::has_status(status, JitExitKind::Return, JitExitReason::Return) {
            return ControlFlow::Continue(());
        }
        let exit = JitExit::decode(status);
        match exit {
            Some(JitExit {
                kind: JitExitKind::Completion | JitExitKind::Budget,
                ..
            }) => {
                return ControlFlow::Break(
                    self.vm
                        .jit_pending
                        .take()
                        .expect("native completion record"),
                );
            }
            Some(JitExit {
                kind: JitExitKind::Deopt,
                pc,
                ..
            }) => {
                self.vm.frame_mut().pc = pc;
                backend.record_deopt();
            }
            Some(JitExit {
                kind: JitExitKind::EntryRejected | JitExitKind::Continuation,
                ..
            }) => {
                return ControlFlow::Break(CompletionRecord::Throw(JsNativeError::error().into()));
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }

    #[cfg(feature = "jit")]
    fn run_with_jit_backend(
        &mut self,
        backend: &mut crate::jit::JitBackend,
        caller_depth: usize,
    ) -> JitRunOutcome {
        if backend.observes_interpreted_sites() {
            self.run_jit_scheduler::<true>(backend, caller_depth)
        } else {
            self.run_jit_scheduler::<false>(backend, caller_depth)
        }
    }

    #[cfg(feature = "jit")]
    fn run_jit_scheduler<const OBSERVE_SITES: bool>(
        &mut self,
        backend: &mut crate::jit::JitBackend,
        caller_depth: usize,
    ) -> JitRunOutcome {
        let mut completion = None;
        'scheduler: loop {
            if self.vm.frames.len() <= caller_depth {
                return JitRunOutcome::ReachedCaller;
            }
            if self.active_jit_backend_id == 0 || backend.should_retire_for_context(self) {
                return JitRunOutcome::RetireAndInterpret;
            }
            let frame = self.vm.frame();
            if frame.realm.addr() != self.active_jit_realm_addr {
                let cross_depth = self.vm.frames.len() - 1;
                if let ControlFlow::Break(record) = self.run_cross_realm_until_depth(cross_depth) {
                    return JitRunOutcome::Completed(record);
                }
                continue 'scheduler;
            }
            let admission = frame.code_block.jit_admission(backend.id());
            let admission_denied = matches!(
                admission,
                JitAdmissionState::Denied
                    | JitAdmissionState::DeniedLeaf
                    | JitAdmissionState::DeniedSmall
                    | JitAdmissionState::DeniedNoLoop
                    | JitAdmissionState::Suppressed
            );
            let entry_code = if frame.jit_entry_counted() {
                None
            } else {
                self.vm.frame_mut().mark_jit_entry_counted();
                backend.record_function_entry(self.vm.frame().code_block.as_ref());
                (!admission_denied).then(|| self.vm.frame().code_block.clone())
            };

            // The initial compiled entry starts at PC zero and runs the whole
            // CodeBlock until it returns, breaks, or deopts. Never restart it
            // after a deopt at a later PC; the interpreter is the continuation.
            if admission_denied {
                self.vm.frame_mut().mark_jit_entry_attempted();
                if matches!(
                    admission,
                    JitAdmissionState::DeniedNoLoop | JitAdmissionState::Suppressed
                ) {
                    self.vm.frame_mut().mark_jit_osr_closed();
                }
            } else if self.vm.frame().pc == 0 && !self.vm.frame().jit_entry_attempted() {
                let code = entry_code.unwrap_or_else(|| self.vm.frame().code_block.clone());
                if backend.is_function_hot(&code) {
                    self.vm.frame_mut().mark_jit_entry_attempted();
                    if !backend.admit_function_entry(&code) {
                        backend.prepare_call_free_entry(&code, self);
                        continue;
                    }
                    let Some(status) = backend.invoke_cached_entry(&code, self) else {
                        continue;
                    };

                    if let ControlFlow::Break(record) = self.resume_from_jit_status(backend, status)
                    {
                        return JitRunOutcome::Completed(record);
                    }
                    continue 'scheduler;
                }
            }

            if self.vm.frame().jit_entry_attempted() {
                let frame_depth = self.vm.frames.len();
                if let ControlFlow::Break(value) =
                    self.run_interpreter_until_frame_change_with_jit(frame_depth, backend)
                {
                    return JitRunOutcome::Completed(value);
                }
                continue 'scheduler;
            }

            // This frame's entry decision is still open. Keep control until a
            // frame transition, a backward edge makes it hot, or a backward
            // edge reaches PC zero. Once a hot nonzero-PC frame proves that a
            // return to zero cannot enter compiled code, the scheduler marks
            // the decision closed and hands it to the dormant interpreter
            // path above.
            loop {
                let frame = self.vm.frame();
                let old_pc = frame.pc;
                let old_code_id = frame.code_block.debug_id;
                let old_frame_depth = self.vm.frames.len();
                let Some((&byte, operands)) =
                    Self::scheduler_bytecode::<OBSERVE_SITES>(&frame.code_block)
                        .get(old_pc as usize..)
                        .and_then(<[u8]>::split_first)
                else {
                    return JitRunOutcome::Completed(CompletionRecord::Throw(
                        JsError::from_native(JsNativeError::error()),
                    ));
                };
                let opcode = Opcode::decode(byte);
                #[cfg(not(feature = "trace"))]
                let operands = std::ptr::NonNull::from(operands);
                #[cfg(feature = "trace")]
                let _ = operands;
                if self.dispatch_scheduler_opcode::<OBSERVE_SITES>(
                    backend,
                    opcode,
                    old_pc,
                    #[cfg(not(feature = "trace"))]
                    operands,
                    &mut completion,
                ) {
                    return JitRunOutcome::Completed(completion.expect("scheduler completion"));
                }
                if self.active_jit_backend_id == 0 || backend.should_retire_for_context(self) {
                    continue 'scheduler;
                }

                if self.vm.frames.len() != old_frame_depth {
                    if self.vm.frames.len() == old_frame_depth + 1
                        && self.vm.frame().realm.addr() == self.active_jit_realm_addr
                        && self.vm.frame().code_block.jit_admission(backend.id())
                            == JitAdmissionState::DeniedLeaf
                    {
                        self.vm.frame_mut().mark_jit_entry_counted();
                        self.vm.frame_mut().mark_jit_entry_attempted();
                        backend.record_function_entry(self.vm.frame().code_block.as_ref());
                        if let ControlFlow::Break(value) = self
                            .run_interpreter_until_frame_change_with_jit(
                                old_frame_depth + 1,
                                backend,
                            )
                        {
                            return JitRunOutcome::Completed(value);
                        }
                        if self.vm.frames.len() == old_frame_depth {
                            continue;
                        }
                    }
                    continue 'scheduler;
                }

                if self.vm.frame().code_block.debug_id == old_code_id
                    && crate::jit::JitBackend::is_observed_loop_backedge(
                        self.vm.frame().code_block.as_ref(),
                        old_pc,
                        self.vm.frame().pc,
                    )
                {
                    let header_pc = self.vm.frame().pc;
                    if self.vm.frame().jit_loop_hotness_saturated() {
                        let code = self.vm.frame().code_block.clone();
                        backend.record_saturated_loop_backedge(&code, header_pc, old_pc);
                    } else {
                        let code = self.vm.frame().code_block.clone();
                        if backend.record_loop_backedge(&code, header_pc, old_pc) {
                            self.vm.frame_mut().mark_jit_loop_hotness_saturated();
                        }
                    }

                    let code = self.vm.frame().code_block.clone();
                    if !self.vm.frame().jit_osr_closed() {
                        match self.schedule_jit_loop_backedge(backend, &code, header_pc, old_pc) {
                            InterpreterJitControl::Continue => {}
                            InterpreterJitControl::Reschedule => {
                                if self.vm.frames.len() == old_frame_depth
                                    && self.vm.frame().jit_loop_hotness_saturated()
                                    && !backend.observes_loop_backedges()
                                    && !backend.can_enter_from_branch_to_start(&code)
                                {
                                    self.vm.frame_mut().mark_jit_entry_attempted();
                                    backend.record_dormant_loop_frame();
                                }
                                continue 'scheduler;
                            }
                            InterpreterJitControl::Break(record) => {
                                return JitRunOutcome::Completed(record);
                            }
                        }
                    }

                    if self.vm.frame().jit_loop_hotness_saturated()
                        && self.vm.frame().jit_osr_closed()
                        && !backend.observes_loop_backedges()
                        && !backend.can_enter_from_branch_to_start(&code)
                    {
                        self.vm.frame_mut().mark_jit_entry_attempted();
                        backend.record_dormant_loop_frame();
                        continue 'scheduler;
                    }

                    if self.vm.frame().pc == 0 && !self.vm.frame().jit_entry_attempted() {
                        continue 'scheduler;
                    }
                }
            }
        }
    }

    /// Checks if we haven't exceeded the defined runtime limits.
    pub(crate) fn check_runtime_limits(&self) -> JsResult<()> {
        // Call-depth and value-stack overflow surface as a *catchable*
        // `RangeError`, matching V8/JSC/SpiderMonkey: pages deliberately probe
        // the maximum call depth with unbounded self-recursion wrapped in
        // `try`/`catch` (device-fingerprinting SDKs among them), and an
        // uncatchable error would tear down their whole task instead. Depth
        // stays bounded either way — catching the error cannot deepen the
        // stack — so the embedder-safety property of the limit is unchanged.
        // Loop-iteration and instruction budgets remain uncatchable engine
        // errors: those exist to stop runaway work, not to mirror engine
        // behavior the web observes.
        //
        // The interpreter and the optimizing JIT share the weighted depth
        // calculation in `RuntimeLimits::recursion_depth`.
        if self.exceeds_runtime_limits() {
            return Err(JsNativeError::range()
                .with_message("Maximum call stack size exceeded")
                .into());
        }

        Ok(())
    }

    /// Enters one more level of a native algorithm that calls itself through the objects
    /// that it visits, like the internal methods of a proxy that has another proxy as its
    /// target. Native code that does not run the interpreter does not push frames, so
    /// the level counts like a host call.
    ///
    /// Fails with a catchable `RangeError` if the call depth is over its limit. Pair it
    /// with [`Context::leave_native_nesting`].
    #[inline]
    pub(crate) fn enter_native_nesting(&mut self) -> JsResult<()> {
        self.check_runtime_limits()?;
        self.vm.host_call_depth += 1;
        Ok(())
    }

    /// Leaves a level that [`Context::enter_native_nesting`] entered.
    #[inline]
    pub(crate) fn leave_native_nesting(&mut self) {
        self.vm.host_call_depth = self.vm.host_call_depth.saturating_sub(1);
    }

    /// Runs the current frame like [`Context::run`], as one more nested host call if a native
    /// function is running.
    ///
    /// Use it where the host starts the interpreter and it may be inside the interpreter
    /// already, like when it evaluates a script. A run that no native function started, like
    /// the first one on a context, does not nest in anything, so it does not count.
    #[inline]
    pub(crate) fn run_counted(&mut self) -> CompletionRecord {
        self.with_host_call(self.vm.shadow_stack.runs_native_function(), Self::run)
    }

    /// Runs the current frame like [`Context::run`], as one more nested host call.
    ///
    /// Use it where code that the interpreter runs starts the interpreter, like `eval` does,
    /// so that the nesting counts in the call depth limit. The caller checks the limit before
    /// it changes any state.
    #[inline]
    pub(crate) fn run_nested(&mut self) -> CompletionRecord {
        self.with_host_call(true, Self::run)
    }

    /// Charge a nested host call and make space for its native frames.
    /// The depth budget determines when JavaScript sees a `RangeError`. It
    /// cannot guarantee enough native stack on a small thread or in a debug
    /// build. Keep the ordinary, non-recursive entry free of stack probes.
    #[inline]
    pub(crate) fn with_host_call<R>(&mut self, nested: bool, f: impl FnOnce(&mut Self) -> R) -> R {
        if !nested {
            return f(self);
        }
        let depth = self.vm.host_call_depth;
        self.vm.host_call_depth = depth + 1;
        let result = boa_ast::stack::maybe_grow(|| f(self));
        self.vm.host_call_depth = depth;
        result
    }

    /// Runs `f` as one more level of a native algorithm that recurses over the
    /// nesting of data, like `JSON.stringify` of nested arrays. The recursion
    /// continues on a new native stack segment when the current one is nearly
    /// used up. Fails with a catchable `RangeError` when the nesting is more than
    /// [`MAX_NESTED_DATA_DEPTH`] levels deep.
    pub(crate) fn nested_data<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> JsResult<R>,
    ) -> JsResult<R> {
        if self.vm.nested_data_depth >= MAX_NESTED_DATA_DEPTH {
            return Err(JsNativeError::range()
                .with_message("Maximum call stack size exceeded")
                .into());
        }
        self.vm.nested_data_depth += 1;
        let result = boa_ast::stack::maybe_grow(|| f(self));
        self.vm.nested_data_depth -= 1;
        result
    }

    #[cold]
    #[inline(never)]
    fn host_recursion_depth(&self, frames: usize) -> usize {
        self.vm
            .runtime_limits
            .recursion_depth(frames, self.vm.host_call_depth)
    }

    /// Whether a new frame would exceed the call depth or the value stack limit.
    #[inline]
    pub(crate) fn exceeds_runtime_limits(&self) -> bool {
        self.exceeds_runtime_limits_after_push(0)
    }

    /// Check a call before materializing its operands on the value stack.
    #[inline]
    fn exceeds_runtime_limits_after_push(&self, operands: usize) -> bool {
        // Subtract 1 to exclude the dummy frame at index 0.
        let frames = self.vm.frames.len() - 1;
        // Most calls run no host call, which charges nothing.
        let recursion_depth = if self.vm.host_call_depth == 0 {
            frames
        } else {
            self.host_recursion_depth(frames)
        };
        self.vm.runtime_limits.recursion_limit() <= recursion_depth
            || self.vm.runtime_limits.stack_size_limit()
                <= self.vm.stack.stack.len().saturating_add(operands)
    }

    /// Whether a call to code that [enters directly](CodeBlock::enters_directly)
    /// can skip the general checks.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) fn allows_direct_entry(&self) -> bool {
        !self.observes_interpreter_instructions() && !self.exceeds_runtime_limits()
    }
}

/// Yields once to the executor.
fn yield_now() -> impl Future<Output = ()> {
    struct YieldNow(bool);

    impl Future for YieldNow {
        type Output = ();

        fn poll(mut self: Pin<&mut Self>, cx: &mut task::Context<'_>) -> task::Poll<Self::Output> {
            if self.0 {
                task::Poll::Ready(())
            } else {
                self.0 = true;
                cx.waker().wake_by_ref();
                task::Poll::Pending
            }
        }
    }

    YieldNow(false)
}
