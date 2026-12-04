//! `CallFrame`
//!
//! This module will provides everything needed to implement the `CallFrame`

use super::ActiveRunnable;
use crate::{
    JsValue,
    builtins::{iterable::IteratorRecord, resource_management::DisposableResourceStack},
    bytecompiler::Register,
    environments::EnvironmentStack,
    module::Module,
    realm::Realm,
    script::Script,
    vm::{CodeBlock, SourcePath},
};
use boa_ast::Position;
use boa_ast::scope::BindingLocator;
use boa_gc::{Finalize, Gc, Trace, custom_trace};
use boa_string::JsString;
use thin_vec::ThinVec;

bitflags::bitflags! {
    /// Flags associated with a [`CallFrame`].
    #[derive(Debug, Default, Clone, Copy)]
    pub(crate) struct CallFrameFlags: u8 {
        /// When we return from this [`CallFrame`] to stop execution and
        /// return from [`crate::Context::run()`], and leave the remaining [`CallFrame`]s unchanged.
        const EXIT_EARLY = 0b0000_0001;

        /// Was this [`CallFrame`] created from the `__construct__()` internal object method?
        const CONSTRUCT = 0b0000_0010;

        /// Does this [`CallFrame`] need to push registers on [`Vm::push_frame()`].
        const REGISTERS_ALREADY_PUSHED = 0b0000_0100;

        /// If the `this` value has been cached.
        const THIS_VALUE_CACHED = 0b0000_1000;

        /// The JIT tier has counted this frame's entry for hotness purposes.
        #[cfg(feature = "jit")]
        const JIT_ENTRY_COUNTED = 0b0001_0000;

        /// The JIT tier has attempted the native entry for this frame.
        #[cfg(feature = "jit")]
        const JIT_ENTRY_ATTEMPTED = 0b0010_0000;

        /// This frame has observed that its code block is already hot, so
        /// later nonzero-PC backedges need only update aggregate counters.
        #[cfg(feature = "jit")]
        const JIT_LOOP_HOTNESS_SATURATED = 0b0100_0000;

        /// This frame has completed its one loop-OSR decision. The flag is
        /// independent of PC-zero entry admission and CodeBlock hotness so a
        /// rejected or completed OSR attempt cannot disturb either policy.
        #[cfg(feature = "jit")]
        const JIT_OSR_CLOSED = 0b1000_0000;
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct CallFrameLocation {
    pub function_name: JsString,
    pub path: SourcePath,
    pub position: Option<Position>,
}

/// A binding captured before evaluating an assignment's right-hand side.
///
/// Global references can use the inline cache associated with the bytecode
/// site. Dynamic references retain the resolved locator because a `with` or
/// direct `eval` may have changed the active environment chain.
#[derive(Clone, Debug)]
pub(crate) enum BindingReference {
    Global { ic_index: u32 },
    Locator(BindingLocator),
}

/// The place in the caller that receives a frame's result.
///
/// Each place other than the stack stands for the instructions that would
/// collect the result from the stack, so delivering it also skips them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResultPlace(u32);

impl ResultPlace {
    pub(crate) const STACK: Self = Self(u32::MAX);
    pub(crate) const DISCARD: Self = Self(u32::MAX - 1);
    pub(crate) const ACCUMULATOR: Self = Self(u32::MAX - 2);

    #[cfg(not(feature = "trace"))]
    pub(crate) const fn register(index: u32) -> Self {
        Self(index)
    }

    #[cfg(not(feature = "trace"))]
    pub(crate) const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    pub(crate) const fn to_bits(self) -> u32 {
        self.0
    }
}

/// Cold per-frame state allocated lazily only when a frame uses iterators,
/// binding references, or explicit resource management (`using`).
#[derive(Clone, Debug, Default, Finalize, Trace)]
// SAFETY: Empty finalizer; fields manage their own drops.
#[boa_gc(unsafe_no_drop)]
pub(crate) struct ColdFrameState {
    /// Iterators and their `[[Done]]` flags that must be closed when an abrupt completion is thrown.
    pub(crate) iterators: ThinVec<IteratorRecord>,

    /// The stack of bindings being updated.
    // SAFETY: `BindingReference` only contains `BindingLocator` data, which does not require tracing.
    #[unsafe_ignore_trace]
    pub(crate) binding_stack: ThinVec<BindingReference>,

    /// Lexically scoped resources owned by this invocation.
    pub(crate) disposable_resources: Option<Box<DisposableResourceStack>>,
}

/// Pointer-sized representation of `Option<ActiveRunnable>`.
///
/// Encoding:
/// - `0`: `None`
/// - non-zero with bit 0 == `0`: `Some(ActiveRunnable::Script(_))`
/// - non-zero with bit 0 == `1`: `Some(ActiveRunnable::Module(_))`
#[repr(transparent)]
pub(crate) struct CompactActiveRunnable(usize);

impl CompactActiveRunnable {
    pub(crate) const NONE: Self = Self(0);
    const MODULE_TAG: usize = 1;

    /// Converts an `Option<ActiveRunnable>` into its compact tagged representation.
    #[inline]
    pub(crate) fn from_option(runnable: Option<ActiveRunnable>) -> Self {
        match runnable {
            None => Self::NONE,
            Some(ActiveRunnable::Script(script)) => Self(script.into_raw_addr()),
            Some(ActiveRunnable::Module(module)) => {
                Self(module.into_raw_addr() | Self::MODULE_TAG)
            }
        }
    }

    /// Clones from an `Option<&ActiveRunnable>` into a compact representation.
    #[inline]
    pub(crate) fn from_option_ref(runnable: Option<&ActiveRunnable>) -> Self {
        match runnable {
            None => Self::NONE,
            Some(ActiveRunnable::Script(script)) => Self(script.clone().into_raw_addr()),
            Some(ActiveRunnable::Module(module)) => {
                Self(module.clone().into_raw_addr() | Self::MODULE_TAG)
            }
        }
    }

    /// Returns `true` if no runnable is stored.
    #[inline]
    pub(crate) const fn is_none(&self) -> bool {
        self.0 == 0
    }

    /// Clones the stored runnable as an `Option<ActiveRunnable>`.
    #[inline]
    pub(crate) fn to_option(&self) -> Option<ActiveRunnable> {
        let raw = self.0;
        if raw == 0 {
            None
        } else if raw & Self::MODULE_TAG == 0 {
            // SAFETY: `raw` is a live `Script` `GcBox` address owned by `self`.
            Some(ActiveRunnable::Script(unsafe {
                Script::with_raw_ref(raw, Clone::clone)
            }))
        } else {
            // SAFETY: `raw & !MODULE_TAG` is a live `Module` `GcBox` address owned by `self`.
            Some(ActiveRunnable::Module(unsafe {
                Module::with_raw_ref(raw & !Self::MODULE_TAG, Clone::clone)
            }))
        }
    }

    /// Returns `true` if `self` refers to the same runnable record as `other`.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn same_as(&self, other: Option<&ActiveRunnable>) -> bool {
        let other_bits = match other {
            None => 0,
            Some(ActiveRunnable::Script(script)) => script.raw_addr(),
            Some(ActiveRunnable::Module(module)) => module.raw_addr() | Self::MODULE_TAG,
        };
        self.0 == other_bits
    }
}

impl Clone for CompactActiveRunnable {
    #[inline]
    fn clone(&self) -> Self {
        let raw = self.0;
        if raw == 0 {
            Self::NONE
        } else if raw & Self::MODULE_TAG == 0 {
            // SAFETY: `raw` is a live `Script` `GcBox` address owned by `self`.
            Self(unsafe { Script::with_raw_ref(raw, |s| s.clone().into_raw_addr()) })
        } else {
            // SAFETY: `raw & !MODULE_TAG` is a live `Module` `GcBox` address owned by `self`.
            Self(
                unsafe { Module::with_raw_ref(raw & !Self::MODULE_TAG, |m| m.clone().into_raw_addr()) }
                    | Self::MODULE_TAG,
            )
        }
    }
}

impl Drop for CompactActiveRunnable {
    #[inline]
    fn drop(&mut self) {
        let raw = self.0;
        if raw != 0 {
            if raw & Self::MODULE_TAG == 0 {
                // SAFETY: `self` owns this `Script` handle and will not use `raw` again.
                drop(unsafe { Script::from_raw_addr(raw) });
            } else {
                // SAFETY: `self` owns this `Module` handle and will not use `raw` again.
                drop(unsafe { Module::from_raw_addr(raw & !Self::MODULE_TAG) });
            }
        }
    }
}

impl std::fmt::Debug for CompactActiveRunnable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.to_option().fmt(f)
    }
}

impl Finalize for CompactActiveRunnable {}

unsafe impl Trace for CompactActiveRunnable {
    custom_trace!(this, mark, {
        let raw = this.0;
        if raw != 0 {
            if raw & Self::MODULE_TAG == 0 {
                // SAFETY: `raw` is a live `Script` `GcBox` address owned by `this`.
                unsafe {
                    Script::with_raw_ref(raw, |script| mark(script));
                }
            } else {
                // SAFETY: `raw & !MODULE_TAG` is a live `Module` `GcBox` address owned by `this`.
                unsafe {
                    Module::with_raw_ref(raw & !Self::MODULE_TAG, |module| mark(module));
                }
            }
        }
    });
}

/// A `CallFrame` holds the state of a function call.
#[derive(Clone, Debug, Finalize, Trace)]
// SAFETY: The frame has an empty finalizer and its fields manage their own drops.
#[boa_gc(unsafe_no_drop)]
pub struct CallFrame {
    pub(crate) code_block: Gc<CodeBlock>,
    pub(crate) pc: u32,
    /// The start of this frame's data on the stack.
    pub(crate) fp: u32,
    pub(crate) argument_count: u32,
    pub(crate) env_fp: u32,

    /// The register pointer, points to the start of this frame's registers on the stack.
    pub(crate) rp: u32,

    /// The receiver's offset from the frame pointer.
    pub(crate) this_offset: u32,

    // SAFETY: `ResultPlace` holds no garbage-collected values.
    #[unsafe_ignore_trace]
    pub(crate) result_place: ResultPlace,

    /// Cold per-frame containers (iterators, binding stack, disposable resources).
    pub(crate) cold: Option<Box<ColdFrameState>>,

    /// How many iterations a loop has done.
    pub(crate) loop_iteration_count: u64,

    /// Interpreter range-summary guards suppressed for this invocation after
    /// a stable miss such as an accessor or exotic target.
    pub(crate) pure_loop_guard_misses: u8,

    /// `[[ScriptOrModule]]`
    pub(crate) active_runnable: CompactActiveRunnable,

    /// \[\[Environment\]\]
    pub(crate) environments: EnvironmentStack,

    /// \[\[Realm\]\]
    pub(crate) realm: Realm,

    // SAFETY: Nothing in `CallFrameFlags` requires tracing, so this is safe.
    #[unsafe_ignore_trace]
    pub(crate) flags: CallFrameFlags,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<CallFrame>() == 96);

/// ---- `CallFrame` public API ----
impl CallFrame {
    /// Retrieves the [`CodeBlock`] of this call frame.
    #[inline]
    #[must_use]
    pub const fn code_block(&self) -> &Gc<CodeBlock> {
        &self.code_block
    }

    /// Retrieves a tuple of `(`[`JsString`]`, `[`SourcePath`]`, `[`Position`]`)` to know the
    /// location of the call frame.
    #[inline]
    #[must_use]
    pub fn position(&self) -> CallFrameLocation {
        let source_info = &self.code_block.source_info;
        CallFrameLocation {
            function_name: source_info.function_name().clone(),
            path: source_info.map().path().clone(),
            position: source_info.map().find(self.pc),
        }
    }
}

/// ---- `CallFrame` creation methods ----
impl CallFrame {
    pub(crate) const FUNCTION_PROLOGUE: u32 = 2;
    pub(crate) const UNDEFINED_REGISTER_INDEX: usize = 0;
    pub(crate) const PROMISE_CAPABILITY_PROMISE_REGISTER_INDEX: usize = 1;
    pub(crate) const PROMISE_CAPABILITY_RESOLVE_REGISTER_INDEX: usize = 2;
    pub(crate) const PROMISE_CAPABILITY_REJECT_REGISTER_INDEX: usize = 3;
    pub(crate) const ASYNC_GENERATOR_OBJECT_REGISTER_INDEX: usize = 4;

    pub(crate) fn undefined_register() -> Register {
        Register::persistent(Self::UNDEFINED_REGISTER_INDEX as u32)
    }

    pub(crate) fn promise_capability_promise_register() -> Register {
        Register::persistent(Self::PROMISE_CAPABILITY_PROMISE_REGISTER_INDEX as u32)
    }

    pub(crate) fn promise_capability_resolve_register() -> Register {
        Register::persistent(Self::PROMISE_CAPABILITY_RESOLVE_REGISTER_INDEX as u32)
    }

    pub(crate) fn promise_capability_reject_register() -> Register {
        Register::persistent(Self::PROMISE_CAPABILITY_REJECT_REGISTER_INDEX as u32)
    }

    pub(crate) fn async_generator_object_register() -> Register {
        Register::persistent(Self::ASYNC_GENERATOR_OBJECT_REGISTER_INDEX as u32)
    }

    /// Creates a new `CallFrame` with the provided `CodeBlock`.
    pub(crate) fn new(
        code_block: Gc<CodeBlock>,
        active_runnable: Option<ActiveRunnable>,
        environments: EnvironmentStack,
        realm: Realm,
    ) -> Self {
        Self::with_compact_runnable(
            code_block,
            CompactActiveRunnable::from_option(active_runnable),
            environments,
            realm,
        )
    }

    /// Creates a new `CallFrame` with an already-compact `active_runnable`.
    #[inline]
    pub(crate) fn with_compact_runnable(
        code_block: Gc<CodeBlock>,
        active_runnable: CompactActiveRunnable,
        environments: EnvironmentStack,
        realm: Realm,
    ) -> Self {
        Self {
            pc: 0,
            fp: 0,
            env_fp: 0,
            argument_count: 0,
            rp: 0,
            this_offset: 0,
            result_place: ResultPlace::STACK,
            cold: None,
            code_block,
            loop_iteration_count: 0,
            pure_loop_guard_misses: 0,
            active_runnable,
            environments,
            realm,
            flags: CallFrameFlags::empty(),
        }
    }

    /// Updates a `CallFrame`'s `argument_count` field with the value provided.
    pub(crate) fn with_argument_count(mut self, count: u32) -> Self {
        self.argument_count = count;
        self
    }

    /// Updates a `CallFrame`'s `env_fp` field with the value provided.
    pub(crate) fn with_env_fp(mut self, env_fp: u32) -> Self {
        self.env_fp = env_fp;
        self
    }

    /// Updates a `CallFrame`'s `flags` field with the value provided.
    pub(crate) fn with_flags(mut self, flags: CallFrameFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Whether compiled binding locators are valid without a runtime lookup.
    #[inline]
    pub(crate) fn binding_locators_stable(&self) -> bool {
        self.environments
            .current_declarative_ref(self.realm.environment())
            .is_some_and(|env| !env.with() && !env.poisoned())
    }

    /// Clones this frame's `[[ScriptOrModule]]`.
    #[inline]
    pub(crate) fn active_runnable(&self) -> Option<ActiveRunnable> {
        self.active_runnable.to_option()
    }

    /// Returns `true` if this frame's `[[ScriptOrModule]]` matches `other`.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn same_active_runnable(&self, other: Option<&ActiveRunnable>) -> bool {
        self.active_runnable.same_as(other)
    }

    /// Returns or lazily allocates this frame's cold state.
    #[inline]
    pub(crate) fn cold_mut(&mut self) -> &mut ColdFrameState {
        self.cold.get_or_insert_with(Box::default)
    }

    /// Returns the slice of active iterators on this frame.
    #[inline]
    pub(crate) fn iterators(&self) -> &[IteratorRecord] {
        self.cold.as_deref().map_or(&[], |c| c.iterators.as_slice())
    }

    /// Pops the top iterator record from this frame, if any.
    #[inline]
    pub(crate) fn pop_iterator(&mut self) -> Option<IteratorRecord> {
        self.cold.as_deref_mut()?.iterators.pop()
    }

    /// Pops the top captured binding reference from this frame, if any.
    #[inline]
    pub(crate) fn pop_binding_reference(&mut self) -> Option<BindingReference> {
        self.cold.as_deref_mut()?.binding_stack.pop()
    }

    /// The resources of this frame's lexical scopes.
    pub(crate) fn disposable_resources(&mut self) -> &mut DisposableResourceStack {
        self.cold_mut().disposable_resources.get_or_insert_default()
    }

    /// Returns the index of `this` in the stack.
    pub(crate) fn this_index(&self) -> usize {
        self.fp as usize + self.this_offset as usize
    }

    /// Returns the index of the function in the stack.
    pub(crate) fn function_index(&self) -> usize {
        self.this_index() + 1
    }

    /// Returns the range of the arguments in the stack.
    pub(crate) fn arguments_range(&self) -> std::ops::Range<usize> {
        let start = self.fp as usize + Self::FUNCTION_PROLOGUE as usize;
        start..start + self.argument_count as usize
    }

    /// Returns the frame pointer of this `CallFrame`.
    pub(crate) fn frame_pointer(&self) -> usize {
        self.fp as usize
    }

    /// Does this have the [`CallFrameFlags::EXIT_EARLY`] flag.
    pub(crate) fn exit_early(&self) -> bool {
        self.flags.contains(CallFrameFlags::EXIT_EARLY)
    }

    /// Set the [`CallFrameFlags::EXIT_EARLY`] flag.
    pub(crate) fn set_exit_early(&mut self, early_exit: bool) {
        self.flags.set(CallFrameFlags::EXIT_EARLY, early_exit);
    }

    /// Does this have the [`CallFrameFlags::CONSTRUCT`] flag.
    pub(crate) fn construct(&self) -> bool {
        self.flags.contains(CallFrameFlags::CONSTRUCT)
    }

    /// Does this [`CallFrame`] need to push registers on [`super::Vm::push_frame()`].
    pub(crate) fn registers_already_pushed(&self) -> bool {
        self.flags
            .contains(CallFrameFlags::REGISTERS_ALREADY_PUSHED)
    }

    /// Does this [`CallFrame`] have a cached `this` value.
    ///
    /// The cached value is placed in the `this` position.
    pub(crate) fn has_this_value_cached(&self) -> bool {
        self.flags.contains(CallFrameFlags::THIS_VALUE_CACHED)
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn mark_this_value_cached(&mut self) {
        self.flags.insert(CallFrameFlags::THIS_VALUE_CACHED);
    }

    /// Whether the optional JIT runtime has counted this frame entry.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_entry_counted(&self) -> bool {
        self.flags.contains(CallFrameFlags::JIT_ENTRY_COUNTED)
    }

    /// Mark this frame as counted by the optional JIT runtime.
    #[cfg(feature = "jit")]
    pub(crate) fn mark_jit_entry_counted(&mut self) {
        self.flags.insert(CallFrameFlags::JIT_ENTRY_COUNTED);
    }

    /// Whether the optional JIT runtime has closed this frame's native-entry
    /// decision. A failed entry must not restart at bytecode PC zero after a
    /// deoptimization, and a hot nonzero-PC frame that cannot branch to zero
    /// can remain on dormant interpreter dispatch.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_entry_attempted(&self) -> bool {
        self.flags.contains(CallFrameFlags::JIT_ENTRY_ATTEMPTED)
    }

    /// Mark this frame's native-entry decision as closed.
    #[cfg(feature = "jit")]
    pub(crate) fn mark_jit_entry_attempted(&mut self) {
        self.flags.insert(CallFrameFlags::JIT_ENTRY_ATTEMPTED);
    }

    /// Whether this frame can skip further code-block hotness mutations.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_loop_hotness_saturated(&self) -> bool {
        self.flags
            .contains(CallFrameFlags::JIT_LOOP_HOTNESS_SATURATED)
    }

    /// Mark this frame's code-block hotness as saturated.
    #[cfg(feature = "jit")]
    pub(crate) fn mark_jit_loop_hotness_saturated(&mut self) {
        self.flags
            .insert(CallFrameFlags::JIT_LOOP_HOTNESS_SATURATED);
    }

    /// Whether this frame has closed its single loop-OSR decision.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_osr_closed(&self) -> bool {
        self.flags.contains(CallFrameFlags::JIT_OSR_CLOSED)
    }

    /// Close this frame's loop-OSR decision without changing PC-zero entry or
    /// `CodeBlock` hotness state.
    #[cfg(feature = "jit")]
    pub(crate) fn mark_jit_osr_closed(&mut self) {
        self.flags.insert(CallFrameFlags::JIT_OSR_CLOSED);
    }
}

/// Indicates how a generator function that has been called/resumed should return.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum GeneratorResumeKind {
    #[default]
    Normal = 0,
    Throw,
    Return,
}

impl From<GeneratorResumeKind> for JsValue {
    fn from(value: GeneratorResumeKind) -> Self {
        Self::new(value as u8)
    }
}

impl JsValue {
    /// Convert value to [`GeneratorResumeKind`].
    ///
    /// # Panics
    ///
    /// If not a integer type or not in the range `0..=2`.
    #[track_caller]
    pub(crate) fn to_generator_resume_kind(&self) -> GeneratorResumeKind {
        if let Some(value) = self.as_i32() {
            match value {
                0 => return GeneratorResumeKind::Normal,
                1 => return GeneratorResumeKind::Throw,
                2 => return GeneratorResumeKind::Return,
                _ => unreachable!("generator kind must be an integer between 1..=2, got {value}"),
            }
        }

        unreachable!("generator kind must be an integer type")
    }
}
