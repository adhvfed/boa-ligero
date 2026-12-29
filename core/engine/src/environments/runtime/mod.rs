use std::cell::Cell;

use crate::{Context, JsNativeError, JsResult, JsString, JsSymbol, JsValue, object::JsObject};
use boa_ast::scope::{BindingLocator, BindingLocatorScope, Scope};
use boa_gc::{Finalize, Gc, MarkCursor, Trace, Tracer};

thread_local! {
    /// Monotonic per-thread counter incremented whenever any environment is
    /// poisoned (`eval`), an object (`with`) environment is created, or a
    /// declarative binding buffer is resized or cleared.
    ///
    /// Used by JIT `CapturedSlotsCache` and clean-realm binding guards so
    /// ordinary property mutations and VM-to-JIT entries never invalidate
    /// closure binding slot caches or force `binding_env_poison_flag` calls.
    static ENV_LAYOUT_GEN: Cell<u64> = const { Cell::new(1) };
}

/// Returns the current thread's monotonic environment layout/poison generation.
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[inline]
pub(crate) fn env_layout_gen() -> u64 {
    ENV_LAYOUT_GEN.with(Cell::get)
}

/// Returns a stable pointer to the current thread's environment layout generation.
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[inline]
pub(crate) fn env_layout_gen_ptr() -> *const u64 {
    ENV_LAYOUT_GEN.with(|cell| cell.as_ptr().cast_const())
}

/// Advances the current thread's environment layout/poison generation.
#[inline]
pub(crate) fn bump_env_layout_gen() {
    ENV_LAYOUT_GEN.with(|cell| {
        let next = cell.get().wrapping_add(1);
        cell.set(if next == 0 { 1 } else { next });
    });
}

mod declarative;
mod private;

use self::declarative::{CompactBindings, ModuleEnvironment};
pub(crate) use self::{
    declarative::{
        DeclarativeEnvironment, DeclarativeEnvironmentKind, FunctionEnvironment, FunctionSlots,
        LexicalEnvironment, ThisBindingStatus,
    },
    private::{
        PRIVATE_KIND_ACCESSOR, PRIVATE_KIND_FIELD, PRIVATE_KIND_METHOD, PrivateEnvironment,
        PrivateNameCache, PrivateNameKind, ResolvedPrivateName,
    },
};

/// The message of the `ReferenceError` for a read or a write of the binding `name` before its
/// declaration ran.
pub(crate) fn uninitialized_binding_message(name: &JsString) -> JsString {
    JsString::from(format!(
        "Cannot access '{}' before initialization",
        name.to_std_string_escaped()
    ))
}

/// The error for a read of `locator`, resolved at run time, that found no value. A property of
/// the global object does not exist. Any other binding exists, so it is not initialized yet.
pub(crate) fn missing_binding_error(locator: &BindingLocator) -> JsNativeError {
    let message = if locator.is_global() {
        format!("{} is not defined", locator.name().to_std_string_escaped())
    } else {
        uninitialized_binding_message(locator.name()).to_std_string_escaped()
    };
    JsNativeError::reference().with_message(message)
}

/// A node for an object (`with`) environment in the environment chain.
///
/// Declarative environments store their parent directly inside [`DeclarativeEnvironment`] so
/// pushing a lexical or function environment allocates only one GC box instead of two.
#[derive(Clone, Debug, Finalize)]
pub(super) struct ObjectEnvironmentNode {
    /// Always `Environment::Object(JsObject)`.
    env: Environment,
    parent: EnvironmentParent,
}

// SAFETY: Traces and finalizes `env` and `parent`. Both hold only `Gc`/`JsObject` handles with
// no non-GC resources to drop during sweep.
unsafe impl Trace for ObjectEnvironmentNode {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: Forwarding trace to `env` and `parent`.
        unsafe {
            Trace::trace(&self.env, tracer);
            Trace::trace(&self.parent, tracer);
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: Forwarding trace_non_roots to `env` and `parent`.
        unsafe {
            Trace::trace_non_roots(&self.env);
            Trace::trace_non_roots(&self.parent);
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        Trace::run_finalizer(&self.env);
        Trace::run_finalizer(&self.parent);
    }

    #[inline]
    unsafe fn finalize_and_drop_in_sweep(this: *mut Self, cascade: &boa_gc::CascadeSink) {
        // SAFETY: Caller guarantees single sweep pass under `!finalizer_safe()`.
        let this = unsafe { &*this };
        // Under `!finalizer_safe()`, `Gc::drop` is a no-op; decrementing refcounts is sufficient.
        match &this.env {
            Environment::Declarative(env) => cascade.finalize_gc(env),
            Environment::Object(obj) => obj.finalize_with_cascade(cascade),
        }
        this.parent.finalize_with_cascade(cascade);
    }
}

/// A link in the persistent environment chain.
///
/// Layout (16 bytes via niche optimization on [`Environment`]'s discriminant):
/// - `None`: bottom of the chain (the global environment lives in `Realm`).
/// - `Declarative(Environment)`: always `Environment::Declarative(Gc<DeclarativeEnvironment>)`,
///   storing `Environment` directly so `EnvironmentStack::get` returns `&Environment` without
///   allocating a separate wrapper node.
/// - `Object(Gc<ObjectEnvironmentNode>)`: rare `with` object environment wrapper.
#[derive(Clone, Debug, Finalize)]
pub(super) enum EnvironmentParent {
    None,
    Declarative(Environment),
    Object(Gc<ObjectEnvironmentNode>),
}

const _: () = assert!(size_of::<EnvironmentParent>() == size_of::<Environment>());

// SAFETY: Traces and finalizes the active `Gc`/`JsObject` handle.
unsafe impl Trace for EnvironmentParent {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: Forwarding trace to active variant.
        unsafe {
            match self {
                Self::None => {}
                Self::Declarative(env) => Trace::trace(env, tracer),
                Self::Object(node) => Trace::trace(node, tracer),
            }
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: Forwarding trace_non_roots to active variant.
        unsafe {
            match self {
                Self::None => {}
                Self::Declarative(env) => Trace::trace_non_roots(env),
                Self::Object(node) => Trace::trace_non_roots(node),
            }
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        match self {
            Self::None => {}
            Self::Declarative(env) => Trace::run_finalizer(env),
            Self::Object(node) => Trace::run_finalizer(node),
        }
    }

    #[inline]
    unsafe fn finalize_and_drop_in_sweep(this: *mut Self, cascade: &boa_gc::CascadeSink) {
        // SAFETY: Caller guarantees single sweep pass under `!finalizer_safe()`.
        // Under `!finalizer_safe()`, `Gc::drop`/`JsObject::drop` are no-ops; decrementing
        // refcounts via `cascade` is sufficient.
        unsafe { &*this }.finalize_with_cascade(cascade);
    }
}

impl EnvironmentParent {
    /// Finalizes this parent link directly through `cascade`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) fn finalize_with_cascade(&self, cascade: &boa_gc::CascadeSink) {
        match self {
            Self::None => {}
            Self::Declarative(Environment::Declarative(env)) => cascade.finalize_gc(env),
            Self::Declarative(Environment::Object(obj)) => obj.finalize_with_cascade(cascade),
            Self::Object(node) => cascade.finalize_gc(node),
        }
    }

    /// Finalizes this parent link directly through a register-resident [`boa_gc::CascadeCursor`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) fn finalize_with_cascade_cursor(&self, cursor: &mut boa_gc::CascadeCursor<'_>) {
        match self {
            Self::None => {}
            Self::Declarative(Environment::Declarative(env)) => {
                cursor.finalize_likely_shared_gc(env);
            }
            Self::Declarative(Environment::Object(_)) => {
                // SAFETY: `EnvironmentParent::Declarative` is only constructed with
                // `Environment::Declarative(_)`.
                unsafe { std::hint::unreachable_unchecked() }
            }
            Self::Object(node) => cursor.finalize_likely_shared_gc(node),
        }
    }

    /// Marks this parent link without a mark-stack capacity check.
    ///
    /// # Safety
    ///
    /// Caller must ensure `cursor` has capacity for at least 1 entry.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) unsafe fn trace_unchecked(&self, cursor: &mut MarkCursor<'_>) {
        match self {
            Self::None => {}
            Self::Declarative(Environment::Declarative(env)) => {
                // SAFETY: Caller guarantees capacity for at least 1 entry.
                unsafe { cursor.enqueue_gc_unchecked(env) };
            }
            Self::Declarative(Environment::Object(_)) => {
                // SAFETY: `EnvironmentParent::Declarative` is only constructed with
                // `Environment::Declarative(_)`.
                unsafe { std::hint::unreachable_unchecked() }
            }
            Self::Object(node) => {
                // SAFETY: Caller guarantees capacity for at least 1 entry.
                unsafe { cursor.enqueue_gc_unchecked(node) };
            }
        }
    }

    /// Decrements non-root count on this parent link inline without extra `Environment` dispatch.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) unsafe fn trace_non_roots_inline(&self) {
        // SAFETY: Forwarding trace_non_roots to the active `Gc` pointer.
        unsafe {
            match self {
                Self::None => {}
                Self::Declarative(Environment::Declarative(env)) => Trace::trace_non_roots(env),
                Self::Declarative(Environment::Object(_)) => std::hint::unreachable_unchecked(),
                Self::Object(node) => Trace::trace_non_roots(node),
            }
        }
    }

    #[inline]
    fn env(&self) -> Option<&Environment> {
        match self {
            Self::None => None,
            Self::Declarative(env) => Some(env),
            Self::Object(node) => Some(&node.env),
        }
    }

    #[inline]
    fn parent(&self) -> &Self {
        match self {
            Self::None => &Self::None,
            Self::Declarative(Environment::Declarative(decl)) => decl.parent(),
            Self::Declarative(Environment::Object(_)) => {
                // SAFETY: `EnvironmentParent::Declarative` is only constructed with
                // `Environment::Declarative(_)`.
                unsafe { std::hint::unreachable_unchecked() }
            }
            Self::Object(node) => &node.parent,
        }
    }
}

/// A node in the private environment chain.
///
/// A private environment always has the same outer environments. Keeping them in
/// the same persistent shape as the ordinary environment chain makes cloning
/// an [`EnvironmentStack`] independent of the number of private environments
/// it contains.
#[derive(Clone, Debug, Trace, Finalize)]
struct PrivateEnvironmentNode {
    environment: Gc<PrivateEnvironment>,
    parent: Option<Gc<PrivateEnvironmentNode>>,
}

/// Wrapper combining the ordinary environment tip with an active private environment chain.
///
/// Only allocated when code executes inside a class with `#private` elements; normal JS code
/// never allocates this node.
#[derive(Clone, Debug, Trace, Finalize)]
struct EnvironmentStackWithPrivate {
    tip: EnvironmentParent,
    private_tip: Gc<PrivateEnvironmentNode>,
}

/// Top of an [`EnvironmentStack`] (16 bytes via niche optimization on [`Environment`]).
///
/// Keeps `size_of::<EnvironmentStack>() == 24` (preserving `size_of::<CallFrame>() == 96`)
/// while eliminating the separate `EnvironmentNode` GC allocation on every lexical, function,
/// and module environment push.
#[derive(Clone, Debug, Finalize)]
enum EnvironmentStackTip {
    None,
    Declarative(Environment),
    Object(Gc<ObjectEnvironmentNode>),
    WithPrivate(Gc<EnvironmentStackWithPrivate>),
}

const _: () = assert!(size_of::<EnvironmentStackTip>() == size_of::<Environment>());

// SAFETY: Traces and finalizes the active `Gc`/`JsObject` handle.
unsafe impl Trace for EnvironmentStackTip {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: Forwarding trace to active variant.
        unsafe {
            match self {
                Self::None => {}
                Self::Declarative(env) => Trace::trace(env, tracer),
                Self::Object(node) => Trace::trace(node, tracer),
                Self::WithPrivate(wp) => Trace::trace(wp, tracer),
            }
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: Forwarding trace_non_roots to active variant.
        unsafe { self.trace_non_roots_inline() };
    }

    #[inline]
    fn run_finalizer(&self) {
        match self {
            Self::None => {}
            Self::Declarative(env) => Trace::run_finalizer(env),
            Self::Object(node) => Trace::run_finalizer(node),
            Self::WithPrivate(wp) => Trace::run_finalizer(wp),
        }
    }

    #[inline]
    unsafe fn finalize_and_drop_in_sweep(this: *mut Self, cascade: &boa_gc::CascadeSink) {
        // SAFETY: Caller guarantees single sweep pass under `!finalizer_safe()`.
        match unsafe { &*this } {
            Self::None => {}
            Self::Declarative(Environment::Declarative(env)) => cascade.finalize_gc(env),
            Self::Declarative(Environment::Object(obj)) => obj.finalize_with_cascade(cascade),
            Self::Object(node) => cascade.finalize_gc(node),
            Self::WithPrivate(wp) => cascade.finalize_gc(wp),
        }
    }
}

impl EnvironmentStackTip {
    #[allow(clippy::inline_always)]
    #[inline(always)]
    unsafe fn trace_unchecked(&self, cursor: &mut MarkCursor<'_>) {
        match self {
            Self::None => {}
            Self::Declarative(Environment::Declarative(env)) => {
                // SAFETY: Caller guarantees capacity for at least 1 entry.
                unsafe { cursor.enqueue_gc_unchecked(env) };
            }
            Self::Declarative(Environment::Object(_)) => {
                // SAFETY: `EnvironmentStackTip::Declarative` is only constructed with
                // `Environment::Declarative(_)`.
                unsafe { std::hint::unreachable_unchecked() }
            }
            Self::Object(node) => {
                // SAFETY: Caller guarantees capacity for at least 1 entry.
                unsafe { cursor.enqueue_gc_unchecked(node) };
            }
            Self::WithPrivate(wp) => {
                // SAFETY: Caller guarantees capacity for at least 1 entry.
                unsafe { cursor.enqueue_gc_unchecked(wp) };
            }
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    unsafe fn trace_non_roots_inline(&self) {
        // SAFETY: Forwarding trace_non_roots to the active `Gc` pointer.
        unsafe {
            match self {
                Self::None => {}
                Self::Declarative(Environment::Declarative(env)) => Trace::trace_non_roots(env),
                Self::Declarative(Environment::Object(_)) => std::hint::unreachable_unchecked(),
                Self::Object(node) => Trace::trace_non_roots(node),
                Self::WithPrivate(wp) => Trace::trace_non_roots(wp),
            }
        }
    }

    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn finalize_with_cascade_cursor(&self, cursor: &mut boa_gc::CascadeCursor<'_>) {
        match self {
            Self::None => {}
            Self::Declarative(Environment::Declarative(env)) => cursor.finalize_gc(env),
            Self::Declarative(Environment::Object(_)) => {
                // SAFETY: `EnvironmentStackTip::Declarative` is only constructed with
                // `Environment::Declarative(_)`.
                unsafe { std::hint::unreachable_unchecked() }
            }
            Self::Object(node) => cursor.finalize_gc(node),
            Self::WithPrivate(wp) => cursor.finalize_gc(wp),
        }
    }

    #[inline]
    fn from_parent(parent: EnvironmentParent) -> Self {
        match parent {
            EnvironmentParent::None => Self::None,
            EnvironmentParent::Declarative(env) => Self::Declarative(env),
            EnvironmentParent::Object(node) => Self::Object(node),
        }
    }

    #[cold]
    #[inline(never)]
    fn with_private(tip: EnvironmentParent, private_tip: Gc<PrivateEnvironmentNode>) -> Self {
        // SAFETY: `EnvironmentStackWithPrivate` holds only `Gc`/`JsObject` handles and cannot
        // resurrect.
        Self::WithPrivate(unsafe {
            Gc::new_non_resurrecting(EnvironmentStackWithPrivate { tip, private_tip })
        })
    }

    #[inline]
    fn from_parent_and_private(
        parent: EnvironmentParent,
        private_tip: Option<Gc<PrivateEnvironmentNode>>,
    ) -> Self {
        match private_tip {
            None => Self::from_parent(parent),
            Some(private_tip) => Self::with_private(parent, private_tip),
        }
    }

    #[inline]
    fn env(&self) -> Option<&Environment> {
        match self {
            Self::None => None,
            Self::Declarative(env) => Some(env),
            Self::Object(node) => Some(&node.env),
            Self::WithPrivate(wp) => wp.tip.env(),
        }
    }

    #[inline]
    fn parent(&self) -> &EnvironmentParent {
        match self {
            Self::None => &EnvironmentParent::None,
            Self::Declarative(Environment::Declarative(decl)) => decl.parent(),
            Self::Declarative(Environment::Object(_)) => {
                // SAFETY: `EnvironmentStackTip::Declarative` is only constructed with
                // `Environment::Declarative(_)`.
                unsafe { std::hint::unreachable_unchecked() }
            }
            Self::Object(node) => &node.parent,
            Self::WithPrivate(wp) => wp.tip.parent(),
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::needless_pass_by_value)]
    fn take_parent_with_private(
        wp: Gc<EnvironmentStackWithPrivate>,
    ) -> (EnvironmentParent, Option<Gc<PrivateEnvironmentNode>>) {
        (wp.tip.clone(), Some(wp.private_tip.clone()))
    }

    #[inline]
    fn take_parent(&mut self) -> (EnvironmentParent, Option<Gc<PrivateEnvironmentNode>>) {
        match std::mem::replace(self, Self::None) {
            Self::None => (EnvironmentParent::None, None),
            Self::Declarative(env) => (EnvironmentParent::Declarative(env), None),
            Self::Object(node) => (EnvironmentParent::Object(node), None),
            Self::WithPrivate(wp) => Self::take_parent_with_private(wp),
        }
    }

    #[inline]
    fn private_tip(&self) -> Option<&PrivateEnvironmentNode> {
        match self {
            Self::WithPrivate(wp) => Some(&wp.private_tip),
            _ => None,
        }
    }
}

/// The environment stack holds all environments at runtime.
///
/// Implemented as an intrusive persistent singly-linked chain: each [`DeclarativeEnvironment`]
/// holds its parent link directly (only `with` object environments allocate an
/// [`ObjectEnvironmentNode`]). Cloning is O(1) — a single reference-count bump on the tip
/// pointer plus a scalar `depth` copy.
///
/// The global declarative environment is NOT stored here — it lives in the
/// [`crate::realm::Realm`] and is accessed via `frame.realm.environment()`.
/// This avoids a `Gc` clone on every function call.
#[derive(Clone, Debug, Finalize)]
pub(crate) struct EnvironmentStack {
    /// The tip (most recently pushed) environment in the chain.
    tip: EnvironmentStackTip,

    /// Number of environments in the chain (not counting global).
    depth: u32,
}

// SAFETY: Traces and finalizes `tip`; `depth` is a primitive `u32`.
unsafe impl Trace for EnvironmentStack {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: Forwarding trace to `tip`.
        unsafe { Trace::trace(&self.tip, tracer) };
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: Forwarding trace_non_roots to `tip`.
        unsafe { self.tip.trace_non_roots_inline() };
    }

    #[inline]
    fn run_finalizer(&self) {
        Trace::run_finalizer(&self.tip);
    }

    #[inline]
    unsafe fn finalize_and_drop_in_sweep(this: *mut Self, cascade: &boa_gc::CascadeSink) {
        // SAFETY: Caller guarantees single sweep pass under `!finalizer_safe()`.
        unsafe {
            <EnvironmentStackTip as Trace>::finalize_and_drop_in_sweep(
                &raw mut (*this).tip,
                cascade,
            );
        }
    }
}

impl EnvironmentStack {
    /// Byte offset of `depth` for JIT empty-environment checks on ordinary functions.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const JIT_DEPTH_OFFSET: usize = std::mem::offset_of!(Self, depth);

    /// Marks the tip environment without a mark-stack capacity check.
    ///
    /// # Safety
    ///
    /// Caller must ensure `cursor` has capacity for at least 1 entry.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn trace_unchecked(&self, cursor: &mut MarkCursor<'_>) {
        // SAFETY: Forwarded to caller's contract.
        unsafe { self.tip.trace_unchecked(cursor) };
    }

    /// Decrements non-root count on the tip environment inline.
    ///
    /// # Safety
    ///
    /// Must only be called as part of GC non-root tracing.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn trace_non_roots_inline(&self) {
        // SAFETY: Forwarded to caller's contract.
        unsafe { self.tip.trace_non_roots_inline() };
    }

    /// Finalizes the tip environment through a register-resident [`boa_gc::CascadeCursor`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn finalize_with_cascade_cursor(&self, cursor: &mut boa_gc::CascadeCursor<'_>) {
        self.tip.finalize_with_cascade_cursor(cursor);
    }
}

const _: () = assert!(size_of::<EnvironmentStack>() == 24);

/// Saved environment state for `pop_to_global` / `restore_from_saved`.
/// Used by indirect `eval` and `Function.prototype.toString` recompilation.
pub(crate) struct SavedEnvironments {
    tip: EnvironmentParent,
    depth: u32,
}

/// A runtime environment.
#[derive(Clone, Debug, Finalize)]
pub(crate) enum Environment {
    Declarative(Gc<DeclarativeEnvironment>),
    Object(JsObject),
}

// SAFETY: Traces and finalizes the active `Gc`/`JsObject` handle.
unsafe impl Trace for Environment {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: Forwarding trace to active variant.
        unsafe {
            match self {
                Self::Declarative(env) => Trace::trace(env, tracer),
                Self::Object(obj) => Trace::trace(obj, tracer),
            }
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: Forwarding trace_non_roots to active variant.
        unsafe {
            match self {
                Self::Declarative(env) => Trace::trace_non_roots(env),
                Self::Object(obj) => Trace::trace_non_roots(obj),
            }
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        match self {
            Self::Declarative(env) => Trace::run_finalizer(env),
            Self::Object(obj) => Trace::run_finalizer(obj),
        }
    }
}

impl Environment {
    /// Returns the declarative environment if it is one.
    #[inline]
    pub(crate) const fn as_declarative(&self) -> Option<&Gc<DeclarativeEnvironment>> {
        match self {
            Self::Declarative(env) => Some(env),
            Self::Object(_) => None,
        }
    }
}

impl EnvironmentStack {
    /// Create a new environment stack.
    pub(crate) fn new() -> Self {
        Self {
            tip: EnvironmentStackTip::None,
            depth: 0,
        }
    }

    /// Gets the next outer function environment.
    pub(crate) fn outer_function_environment(&self) -> Option<(Gc<DeclarativeEnvironment>, Scope)> {
        for (env, _) in self.iter_from_tip() {
            if let Some(decl) = env.as_declarative()
                && let Some(function_env) = decl.kind().as_function()
            {
                return Some((decl.clone(), function_env.compile().clone()));
            }
        }
        None
    }

    /// Save all current environments and clear the stack.
    /// Used by indirect eval and `Function.prototype.toString` recompilation.
    pub(crate) fn pop_to_global(&mut self) -> SavedEnvironments {
        let (tip, private_tip) = self.tip.take_parent();
        if let Some(private_tip) = private_tip {
            self.tip = EnvironmentStackTip::with_private(EnvironmentParent::None, private_tip);
        }
        SavedEnvironments {
            tip,
            depth: std::mem::replace(&mut self.depth, 0),
        }
    }

    /// Restore environments from a previous `pop_to_global` call.
    pub(crate) fn restore_from_saved(&mut self, saved: SavedEnvironments) {
        let (_, private_tip) = self.tip.take_parent();
        self.tip = EnvironmentStackTip::from_parent_and_private(saved.tip, private_tip);
        self.depth = saved.depth;
    }

    /// Get the number of current environments (not counting global).
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.depth as usize
    }

    #[cold]
    #[inline(never)]
    fn get_slow_parent(mut current: &EnvironmentParent, mut rem: usize) -> Option<&Environment> {
        while rem > 1 {
            current = current.parent();
            rem -= 1;
        }
        current.env()
    }

    #[cold]
    #[inline(never)]
    fn get_slow_tip(&self, steps: usize) -> Option<&Environment> {
        if steps == 0 {
            return self.tip.env();
        }
        Self::get_slow_parent(self.tip.parent(), steps)
    }

    /// Get the environment at the given absolute index (0-based from root).
    ///
    /// Index 0 is the deepest (first pushed) environment in the chain.
    /// Index `len() - 1` is the tip (most recently pushed).
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn get(&self, index: usize) -> Option<&Environment> {
        let depth = self.depth as usize;
        if index >= depth {
            return None;
        }
        let steps = depth - 1 - index;
        if let EnvironmentStackTip::Declarative(env) = &self.tip {
            if steps == 0 {
                return Some(env);
            }
            let Environment::Declarative(decl) = env else {
                // SAFETY: `EnvironmentStackTip::Declarative` is only constructed with
                // `Environment::Declarative(_)`.
                unsafe { std::hint::unreachable_unchecked() }
            };
            let mut decl = decl;
            let mut rem = steps;
            loop {
                match decl.parent() {
                    EnvironmentParent::Declarative(parent_env) => {
                        rem -= 1;
                        if rem == 0 {
                            return Some(parent_env);
                        }
                        let Environment::Declarative(parent_decl) = parent_env else {
                            // SAFETY: `EnvironmentParent::Declarative` is only constructed with
                            // `Environment::Declarative(_)`.
                            unsafe { std::hint::unreachable_unchecked() }
                        };
                        decl = parent_decl;
                    }
                    other => return Self::get_slow_parent(other, rem),
                }
            }
        }
        self.get_slow_tip(steps)
    }

    /// Iterate from tip (most recent) toward root (oldest).
    /// Yields `(&Environment, absolute_index)`.
    fn iter_from_tip(&self) -> EnvironmentChainIter<'_> {
        EnvironmentChainIter {
            current: IterCursor::Tip(&self.tip),
            index: self.depth,
        }
    }

    /// Truncate current environments to the given depth.
    pub(crate) fn truncate(&mut self, len: usize) {
        if self.depth as usize <= len {
            return;
        }
        let mut steps = self.depth as usize - len;
        let private_tip = match &self.tip {
            EnvironmentStackTip::WithPrivate(wp) => Some(wp.private_tip.clone()),
            _ => None,
        };
        let mut next = self.tip.parent();
        steps -= 1;
        while steps > 0 {
            next = next.parent();
            steps -= 1;
        }
        let next = next.clone();
        self.tip = EnvironmentStackTip::from_parent_and_private(next, private_tip);
        self.depth = len as u32;
    }

    /// `GetThisEnvironment`
    ///
    /// Returns the environment that currently provides a `this` biding.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-getthisenvironment
    pub(crate) fn get_this_environment<'a>(
        &'a self,
        global: &'a Gc<DeclarativeEnvironment>,
    ) -> &'a DeclarativeEnvironmentKind {
        for (env, _) in self.iter_from_tip() {
            if let Some(decl) = env.as_declarative().filter(|decl| decl.has_this_binding()) {
                return decl.kind();
            }
        }

        global.kind()
    }

    /// `GetThisBinding`
    ///
    /// Returns the current `this` binding of the environment.
    /// Note: If the current environment is the global environment, this function returns `Ok(None)`.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function-environment-records-getthisbinding
    pub(crate) fn get_this_binding(&self) -> JsResult<Option<JsValue>> {
        for (env, _) in self.iter_from_tip() {
            if let Environment::Declarative(decl) = env
                && let Some(this) = decl.get_this_binding()?
            {
                return Ok(Some(this));
            }
        }

        Ok(None)
    }

    /// Returns the NaN-boxed `JsValue` bits of the live lexical `this` binding
    /// for a `ThisMode::Lexical` function, falling back to `global_this` when no
    /// enclosing function or module environment provides one.
    ///
    /// Returns `None` when the enclosing function environment has an
    /// uninitialized `this` binding (a derived constructor before `super()`),
    /// signaling the JIT to deopt so the interpreter throws `ReferenceError`.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_this_binding_bits(&self, global_this: &JsObject) -> Option<u64> {
        for (env, _) in self.iter_from_tip() {
            if let Environment::Declarative(decl) = env {
                match decl.kind() {
                    DeclarativeEnvironmentKind::Lexical(_)
                    | DeclarativeEnvironmentKind::Global(_) => {}
                    DeclarativeEnvironmentKind::Module(_) => {
                        return Some(JsValue::undefined().jit_bits());
                    }
                    DeclarativeEnvironmentKind::Function(func) => {
                        if let core::ops::ControlFlow::Break(binding) = func.jit_this_binding_bits()
                        {
                            return binding;
                        }
                    }
                }
            }
        }
        Some(JsValue::from(global_this.clone()).jit_bits())
    }

    /// Push a new object environment on the environments stack.
    pub(crate) fn push_object(&mut self, object: JsObject) {
        bump_env_layout_gen();
        let env = Environment::Object(object);
        let mut private_tip = None;
        // SAFETY: `ObjectEnvironmentNode` holds only `Gc`/`JsObject` handles and cannot resurrect;
        // `init` runs after arena allocation and writes a complete `ObjectEnvironmentNode` without
        // panicking or collecting.
        let node = unsafe {
            Gc::new_init(true, |dst: *mut ObjectEnvironmentNode| {
                let (parent, priv_tip) = self.tip.take_parent();
                private_tip = priv_tip;
                dst.write(ObjectEnvironmentNode { env, parent });
            })
        };
        self.tip = EnvironmentStackTip::from_parent_and_private(
            EnvironmentParent::Object(node),
            private_tip,
        );
        self.depth += 1;
    }

    /// Push a lexical environment on the environments stack and return it's index.
    #[inline]
    pub(crate) fn push_lexical(
        &mut self,
        bindings_count: u32,
        global: &Gc<DeclarativeEnvironment>,
    ) -> u32 {
        let (poisoned, with) = self.compute_poisoned_with(global);

        let index = self.depth;
        let non_resurrecting = !cfg!(feature = "jsvalue-enum");
        let count = bindings_count as usize;
        let bytes = count.saturating_mul(size_of::<JsValue>());
        let mut private_tip = None;

        let gc = if count > 0
            && count <= CompactBindings::MAX_INLINE_BINDINGS
            && Gc::<DeclarativeEnvironment>::fits_trailing_bytes(bytes)
        {
            // SAFETY: `fits_trailing_bytes(bytes)` holds, we write a complete
            // `DeclarativeEnvironment` before wrapping `gc_box` without panicking or collecting,
            // and `non_resurrecting` holds whenever `jsvalue-enum` is disabled.
            unsafe {
                let (gc_box, dst, storage) =
                    Gc::<DeclarativeEnvironment>::alloc_with_trailing_bytes_uninit(
                        bytes,
                        non_resurrecting,
                    );
                let (parent, priv_tip) = self.tip.take_parent();
                private_tip = priv_tip;
                dst.write(DeclarativeEnvironment::new(
                    DeclarativeEnvironmentKind::Lexical(LexicalEnvironment::with_bindings(
                        CompactBindings::from_inline(storage, count),
                    )),
                    parent,
                    poisoned,
                    with,
                ));
                Gc::from_raw_box(gc_box)
            }
        } else {
            let bindings = CompactBindings::from_heap(bindings_count);
            // SAFETY: `init` runs after allocation and writes a complete `DeclarativeEnvironment`
            // without panicking or collecting.
            unsafe {
                Gc::new_init(non_resurrecting, |dst: *mut DeclarativeEnvironment| {
                    let (parent, priv_tip) = self.tip.take_parent();
                    private_tip = priv_tip;
                    dst.write(DeclarativeEnvironment::new(
                        DeclarativeEnvironmentKind::Lexical(LexicalEnvironment::with_bindings(
                            bindings,
                        )),
                        parent,
                        poisoned,
                        with,
                    ));
                })
            }
        };
        self.set_declarative_tip(gc, private_tip);
        self.depth += 1;

        index
    }

    #[inline]
    fn set_declarative_tip(
        &mut self,
        gc: Gc<DeclarativeEnvironment>,
        private_tip: Option<Gc<PrivateEnvironmentNode>>,
    ) {
        self.tip = match private_tip {
            None => EnvironmentStackTip::Declarative(Environment::Declarative(gc)),
            Some(private_tip) => EnvironmentStackTip::with_private(
                EnvironmentParent::Declarative(Environment::Declarative(gc)),
                private_tip,
            ),
        };
    }

    /// Push a function environment on the environments stack.
    ///
    /// With `declares_variables`, the environment starts out poisoned, and so do
    /// all environments pushed above it. A sloppy direct `eval` in the function
    /// can add variables to this environment at any time, and a closure that is
    /// created before the `eval` must still find them.
    #[inline]
    pub(crate) fn push_function(
        &mut self,
        scope: Scope,
        function_slots: FunctionSlots,
        declares_variables: bool,
        global: &Gc<DeclarativeEnvironment>,
    ) {
        let num_bindings = scope.num_bindings_non_local();

        let (poisoned, with) = self.compute_poisoned_with(global);
        let poisoned = poisoned || declares_variables;
        let non_resurrecting = !cfg!(feature = "jsvalue-enum");
        let count = num_bindings as usize;
        let bytes = count.saturating_mul(size_of::<JsValue>());
        let mut private_tip = None;

        let gc =
            if count > 0
                && count <= CompactBindings::MAX_INLINE_BINDINGS
                && Gc::<DeclarativeEnvironment>::fits_trailing_bytes(bytes)
            {
                // SAFETY: `fits_trailing_bytes(bytes)` holds, we write a complete
                // `DeclarativeEnvironment` before wrapping `gc_box` without panicking or collecting,
                // and `non_resurrecting` holds whenever `jsvalue-enum` is disabled.
                unsafe {
                    let (gc_box, dst, storage) =
                        Gc::<DeclarativeEnvironment>::alloc_with_trailing_bytes_uninit(
                            bytes,
                            non_resurrecting,
                        );
                    let (parent, priv_tip) = self.tip.take_parent();
                    private_tip = priv_tip;
                    dst.write(DeclarativeEnvironment::new(
                        DeclarativeEnvironmentKind::Function(FunctionEnvironment::with_bindings(
                            CompactBindings::from_inline(storage, count),
                            function_slots,
                            scope,
                        )),
                        parent,
                        poisoned,
                        with,
                    ));
                    Gc::from_raw_box(gc_box)
                }
            } else {
                let bindings = CompactBindings::from_heap(num_bindings);
                // SAFETY: `init` runs after allocation and writes a complete `DeclarativeEnvironment`
                // without panicking or collecting.
                unsafe {
                    Gc::new_init(non_resurrecting, |dst: *mut DeclarativeEnvironment| {
                        let (parent, priv_tip) = self.tip.take_parent();
                        private_tip = priv_tip;
                        dst.write(DeclarativeEnvironment::new(
                            DeclarativeEnvironmentKind::Function(
                                FunctionEnvironment::with_bindings(bindings, function_slots, scope),
                            ),
                            parent,
                            poisoned,
                            with,
                        ));
                    })
                }
            };
        self.set_declarative_tip(gc, private_tip);
        self.depth += 1;
    }

    /// Push a module environment on the environments stack.
    pub(crate) fn push_module(&mut self, scope: Scope) {
        let num_bindings = scope.num_bindings_non_local();
        let non_resurrecting = !cfg!(feature = "jsvalue-enum");
        let module_env = ModuleEnvironment::new(num_bindings, scope);
        let mut private_tip = None;
        // SAFETY: `init` runs after allocation and writes a complete `DeclarativeEnvironment`
        // without panicking or collecting.
        let gc = unsafe {
            Gc::new_init(non_resurrecting, |dst: *mut DeclarativeEnvironment| {
                let (parent, priv_tip) = self.tip.take_parent();
                private_tip = priv_tip;
                dst.write(DeclarativeEnvironment::new(
                    DeclarativeEnvironmentKind::Module(module_env),
                    parent,
                    false,
                    false,
                ));
            })
        };
        self.set_declarative_tip(gc, private_tip);
        self.depth += 1;
    }

    #[cold]
    #[inline(never)]
    fn pop_empty_panic() -> ! {
        panic!("cannot pop empty environment chain")
    }

    #[cold]
    #[inline(never)]
    fn must_be_declarative_panic() -> ! {
        panic!("must be declarative environment")
    }

    #[cold]
    #[inline(never)]
    fn pop_slow(&mut self) {
        let private_tip = match &self.tip {
            EnvironmentStackTip::WithPrivate(wp) => Some(wp.private_tip.clone()),
            _ => None,
        };
        let next = self.tip.parent().clone();
        self.tip = EnvironmentStackTip::from_parent_and_private(next, private_tip);
    }

    /// Pop environment from the environments stack.
    #[inline]
    pub(crate) fn pop(&mut self) {
        if self.depth == 0 {
            Self::pop_empty_panic();
        }
        self.depth -= 1;
        if let EnvironmentStackTip::Declarative(Environment::Declarative(decl)) = &self.tip {
            let next = EnvironmentStackTip::from_parent(decl.parent().clone());
            self.tip = next;
            return;
        }
        self.pop_slow();
    }

    /// Get the most outer environment.
    #[inline]
    pub(crate) fn current_declarative_ref<'a>(
        &'a self,
        global: &'a Gc<DeclarativeEnvironment>,
    ) -> Option<&'a Gc<DeclarativeEnvironment>> {
        match &self.tip {
            EnvironmentStackTip::None => Some(global),
            EnvironmentStackTip::Declarative(Environment::Declarative(decl)) => Some(decl),
            EnvironmentStackTip::Declarative(Environment::Object(_)) => {
                // SAFETY: `EnvironmentStackTip::Declarative` is only constructed with
                // `Environment::Declarative(_)`.
                unsafe { std::hint::unreachable_unchecked() }
            }
            EnvironmentStackTip::Object(_) => None,
            EnvironmentStackTip::WithPrivate(wp) => match &wp.tip {
                EnvironmentParent::None => Some(global),
                EnvironmentParent::Declarative(Environment::Declarative(decl)) => Some(decl),
                EnvironmentParent::Declarative(Environment::Object(_)) => {
                    // SAFETY: `EnvironmentParent::Declarative` is only constructed with
                    // `Environment::Declarative(_)`.
                    unsafe { std::hint::unreachable_unchecked() }
                }
                EnvironmentParent::Object(_) => None,
            },
        }
    }

    /// Mark that there may be added bindings from the current environment to the next function
    /// environment.
    pub(crate) fn poison_until_last_function(&mut self, global: &Gc<DeclarativeEnvironment>) {
        for (env, _) in self.iter_from_tip() {
            if let Some(decl) = env.as_declarative() {
                decl.poison();
                if decl.is_function() {
                    return;
                }
            }
        }
        global.poison();
    }

    /// Poisons every declarative environment in this stack.
    pub(crate) fn poison_all(&self) {
        for (env, _) in self.iter_from_tip() {
            if let Some(decl) = env.as_declarative() {
                decl.poison();
            }
        }
    }

    /// Set the value of a lexical binding.
    ///
    /// # Panics
    ///
    /// Panics if the environment or binding index are out of range.
    #[inline]
    pub(crate) fn put_lexical_value(
        &mut self,
        environment: BindingLocatorScope,
        binding_index: u32,
        value: JsValue,
        global: &Gc<DeclarativeEnvironment>,
    ) {
        let env = match environment {
            BindingLocatorScope::GlobalObject | BindingLocatorScope::GlobalDeclarative => global,
            BindingLocatorScope::Stack(index) => match self
                .get(index as usize)
                .and_then(Environment::as_declarative)
            {
                Some(env) => env,
                None => Self::must_be_declarative_panic(),
            },
        };
        env.set(binding_index, value);
    }

    /// Set the value of a binding if it is uninitialized.
    ///
    /// # Panics
    ///
    /// Panics if the environment or binding index are out of range.
    #[inline]
    pub(crate) fn put_value_if_uninitialized(
        &mut self,
        environment: BindingLocatorScope,
        binding_index: u32,
        value: JsValue,
        global: &Gc<DeclarativeEnvironment>,
    ) {
        let env = match environment {
            BindingLocatorScope::GlobalObject | BindingLocatorScope::GlobalDeclarative => global,
            BindingLocatorScope::Stack(index) => match self
                .get(index as usize)
                .and_then(Environment::as_declarative)
            {
                Some(env) => env,
                None => Self::must_be_declarative_panic(),
            },
        };
        env.set_if_uninitialized(binding_index, value);
    }

    /// Push a private environment to the private environment stack.
    pub(crate) fn push_private(&mut self, environment: Gc<PrivateEnvironment>) {
        let (base_tip, parent) = self.tip.take_parent();
        // SAFETY: `PrivateEnvironmentNode` holds only `Gc` pointers and cannot resurrect.
        let new_priv = unsafe {
            Gc::new_non_resurrecting(PrivateEnvironmentNode {
                environment,
                parent,
            })
        };
        self.tip = EnvironmentStackTip::with_private(base_tip, new_priv);
    }

    /// Pop a private environment from the private environment stack.
    pub(crate) fn pop_private(&mut self) {
        if matches!(self.tip, EnvironmentStackTip::WithPrivate(_)) {
            let (base_tip, priv_tip) = self.tip.take_parent();
            let parent_priv = priv_tip.and_then(|node| node.parent.clone());
            self.tip = EnvironmentStackTip::from_parent_and_private(base_tip, parent_priv);
        }
    }

    /// `ResolvePrivateIdentifier ( privEnv, identifier )`, with the cache of the identifier in
    /// the running code block.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-resolve-private-identifier
    pub(crate) fn resolve_private_identifier_cached(
        &self,
        identifier: &JsString,
        cache: &PrivateNameCache,
    ) -> Option<ResolvedPrivateName> {
        let tip = self.tip.private_tip()?;
        let tip_id = tip.environment.id();
        if let Some((depth, slot)) = cache.get(tip_id) {
            let mut node = tip;
            for _ in 0..depth {
                node = node.parent.as_deref()?;
            }
            let resolved = node.environment.resolve(slot as usize);
            let (kind_tag, key_or_brand) = match resolved.kind {
                PrivateNameKind::Field => (PRIVATE_KIND_FIELD, resolved.key),
                PrivateNameKind::Method(_) => (PRIVATE_KIND_METHOD, resolved.brand),
                PrivateNameKind::Accessor { .. } => (PRIVATE_KIND_ACCESSOR, resolved.brand),
            };
            cache.set_resolved(tip_id, depth, slot, kind_tag, key_or_brand);
            return Some(resolved);
        }

        let mut current = Some(tip);
        let mut depth = 0;
        while let Some(node) = current {
            if let Some(slot) = node.environment.slot_of(identifier) {
                let resolved = node.environment.resolve(slot);
                let (kind_tag, key_or_brand) = match resolved.kind {
                    PrivateNameKind::Field => (PRIVATE_KIND_FIELD, resolved.key),
                    PrivateNameKind::Method(_) => (PRIVATE_KIND_METHOD, resolved.brand),
                    PrivateNameKind::Accessor { .. } => (PRIVATE_KIND_ACCESSOR, resolved.brand),
                };
                cache.set_resolved(tip_id, depth, slot as u32, kind_tag, key_or_brand);
                return Some(resolved);
            }
            current = node.parent.as_deref();
            depth += 1;
        }
        None
    }

    /// Resolves a private identifier's `(kind_tag, key_or_brand, depth, slot)` via `cache`,
    /// populating `cache` on a miss without cloning any `JsObject`.
    #[inline]
    pub(crate) fn resolve_private_fast(
        &self,
        identifier: &JsString,
        cache: &PrivateNameCache,
    ) -> Option<(u8, usize, u32, u32)> {
        let tip = self.tip.private_tip()?;
        let tip_id = tip.environment.id();
        if let Some(fast) = cache.get_fast(tip_id) {
            return Some(fast);
        }
        Self::resolve_private_fast_slow(tip, tip_id, identifier, cache)
    }

    #[cold]
    #[inline(never)]
    fn resolve_private_fast_slow(
        tip: &PrivateEnvironmentNode,
        tip_id: usize,
        identifier: &JsString,
        cache: &PrivateNameCache,
    ) -> Option<(u8, usize, u32, u32)> {
        if let Some((depth, slot)) = cache.get(tip_id) {
            let mut node = tip;
            for _ in 0..depth {
                node = node.parent.as_deref()?;
            }
            let (kind_tag, key_or_brand) = node.environment.resolve_kind_and_key(slot as usize);
            cache.set_resolved(tip_id, depth, slot, kind_tag, key_or_brand);
            return Some((kind_tag, key_or_brand, depth, slot));
        }

        let mut current = Some(tip);
        let mut depth = 0u32;
        while let Some(node) = current {
            if let Some(slot) = node.environment.slot_of(identifier) {
                let (kind_tag, key_or_brand) = node.environment.resolve_kind_and_key(slot);
                cache.set_resolved(tip_id, depth, slot as u32, kind_tag, key_or_brand);
                return Some((kind_tag, key_or_brand, depth, slot as u32));
            }
            current = node.parent.as_deref();
            depth += 1;
        }
        None
    }

    /// Returns the private method `JsObject` at `(depth, slot)` from the innermost private env.
    #[inline]
    pub(crate) fn resolve_private_method_at(&self, depth: u32, slot: u32) -> Option<JsObject> {
        let mut node = self.tip.private_tip()?;
        for _ in 0..depth {
            node = node.parent.as_deref()?;
        }
        node.environment.resolve_method(slot as usize)
    }

    /// Returns the raw NaN-boxed `JsValue` bits of the private method at `(depth, slot)` without
    /// bumping its reference count.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn resolve_private_method_jit_bits_at(&self, depth: u32, slot: u32) -> Option<u64> {
        let mut node = self.tip.private_tip()?;
        for _ in 0..depth {
            node = node.parent.as_deref()?;
        }
        node.environment.resolve_method_jit_bits(slot as usize)
    }

    /// The innermost private environment, which belongs to the class being defined.
    pub(crate) fn innermost_private_environment(&self) -> Option<&PrivateEnvironment> {
        self.tip.private_tip().map(|node| &*node.environment)
    }

    /// Return all private name descriptions in all private environments.
    pub(crate) fn private_name_descriptions(&self) -> Vec<&JsString> {
        let mut names = Vec::new();
        let mut current = self.tip.private_tip();
        while let Some(node) = current {
            for name in node.environment.descriptions() {
                if !names.contains(&name) {
                    names.push(name);
                }
            }
            current = node.parent.as_deref();
        }
        names
    }

    /// Indicate if the current environment stack has an object environment.
    pub(crate) fn has_object_environment(&self) -> bool {
        self.iter_from_tip()
            .any(|(env, _)| matches!(env, Environment::Object(_)))
    }

    /// Create an `EnvironmentStack` snapshot suitable for storing in a closure.
    ///
    /// With the linked-list implementation, this is just a clone since
    /// cloning is O(1) — a single ref-count bump on the tip pointer.
    #[inline]
    pub(crate) fn snapshot_for_closure(&self) -> EnvironmentStack {
        self.clone()
    }

    // ---- Private helpers ----

    /// Compute the `(poisoned, with)` flags for a new environment.
    #[inline]
    fn compute_poisoned_with(&self, global: &Gc<DeclarativeEnvironment>) -> (bool, bool) {
        match &self.tip {
            EnvironmentStackTip::None => (global.poisoned(), global.with()),
            EnvironmentStackTip::Declarative(Environment::Declarative(decl)) => {
                (decl.poisoned(), decl.with())
            }
            EnvironmentStackTip::Declarative(Environment::Object(_)) => {
                // SAFETY: `EnvironmentStackTip::Declarative` is only constructed with
                // `Environment::Declarative(_)`.
                unsafe { std::hint::unreachable_unchecked() }
            }
            EnvironmentStackTip::Object(_) => self.compute_poisoned_with_slow(global),
            EnvironmentStackTip::WithPrivate(wp) => match &wp.tip {
                EnvironmentParent::None => (global.poisoned(), global.with()),
                EnvironmentParent::Declarative(Environment::Declarative(decl)) => {
                    (decl.poisoned(), decl.with())
                }
                EnvironmentParent::Declarative(Environment::Object(_)) => {
                    // SAFETY: `EnvironmentParent::Declarative` is only constructed with
                    // `Environment::Declarative(_)`.
                    unsafe { std::hint::unreachable_unchecked() }
                }
                EnvironmentParent::Object(_) => self.compute_poisoned_with_slow(global),
            },
        }
    }

    #[cold]
    #[inline(never)]
    fn compute_poisoned_with_slow(&self, global: &Gc<DeclarativeEnvironment>) -> (bool, bool) {
        let environment = self
            .iter_from_tip()
            .find_map(|(env, _)| env.as_declarative())
            .unwrap_or(global);
        (environment.poisoned(), true)
    }
}

enum IterCursor<'a> {
    Tip(&'a EnvironmentStackTip),
    Parent(&'a EnvironmentParent),
}

/// Iterator from tip (most recent) toward root (oldest).
/// Yields `(&Environment, absolute_index)`.
struct EnvironmentChainIter<'a> {
    current: IterCursor<'a>,
    index: u32,
}

impl<'a> Iterator for EnvironmentChainIter<'a> {
    type Item = (&'a Environment, u32);

    fn next(&mut self) -> Option<Self::Item> {
        let (env, next) = match self.current {
            IterCursor::Tip(tip) => (tip.env()?, tip.parent()),
            IterCursor::Parent(parent) => (parent.env()?, parent.parent()),
        };
        self.index = self
            .index
            .checked_sub(1)
            .expect("iterator advanced past root");
        self.current = IterCursor::Parent(next);
        Some((env, self.index))
    }
}

impl Context {
    /// Returns `true` when [`Self::find_runtime_binding`] would take the
    /// early-return path — i.e. the active environment is a plain
    /// declarative environment with no `with` and no `eval`-induced
    /// poisoning. In that case the bytecode-resolved [`BindingLocator`]
    /// already points to the correct binding, so opcode handlers can skip
    /// cloning the locator (which costs a [`JsString`] refcount inc on
    /// every access).
    #[inline]
    pub(crate) fn binding_locator_stable(&self) -> bool {
        self.vm.frame().binding_locators_stable()
    }

    /// Resolve a stable declarative binding for direct reads and writes.
    /// A poisoned environment can redirect the lookup through `with` or `eval`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn stable_declarative_binding(
        &self,
        index: usize,
    ) -> Option<(&DeclarativeEnvironment, u32)> {
        if !self.binding_locator_stable() {
            return None;
        }
        let frame = self.vm.frame();
        let binding = &frame.code_block.bindings[index];
        let environment = match binding.scope() {
            BindingLocatorScope::Stack(index) => self.environment_expect(index).as_declarative()?,
            BindingLocatorScope::GlobalDeclarative => frame.realm.environment(),
            BindingLocatorScope::GlobalObject => return None,
        };
        Some((environment, binding.binding_index()))
    }

    /// Gets the corresponding runtime binding of the provided `BindingLocator`, modifying
    /// its indexes in place.
    ///
    /// This readjusts a `BindingLocator` to the correct binding if a `with` environment or
    /// `eval` call modified the compile-time bindings.
    ///
    /// Only use if the binding origin is unknown or comes from a `var` declaration. Lexical bindings
    /// are completely removed of runtime checks because the specification guarantees that runtime
    /// semantics cannot add or remove lexical bindings.
    #[inline]
    pub(crate) fn find_runtime_binding(&mut self, locator: &mut BindingLocator) -> JsResult<()> {
        let realm = &self.vm.frame().realm;
        if self.binding_locator_stable() {
            if locator.is_global()
                && realm.has_late_global_lex()
                && let Some(b) = realm.scope().get_binding(locator.name())
            {
                locator.set_scope(b.scope());
                locator.set_binding_index(b.binding_index());
            }
            // A variable can only be absent from the environment of a function
            // whose `eval` can declare variables. That environment and all
            // environments above it are poisoned from the start.
            debug_assert!(!self.is_absent_binding(locator));
            return Ok(());
        }

        self.find_runtime_binding_slow(locator)
    }

    #[cold]
    #[inline(never)]
    fn find_runtime_binding_slow(&mut self, locator: &mut BindingLocator) -> JsResult<()> {
        let mut max_index = self.vm.frame().environments.len() as u32;
        loop {
            let min_index = match locator.scope() {
                BindingLocatorScope::GlobalObject | BindingLocatorScope::GlobalDeclarative => 0,
                BindingLocatorScope::Stack(index) => index,
            };

            for index in (min_index..max_index).rev() {
                match self.environment_expect(index) {
                    Environment::Declarative(env) => {
                        if env.poisoned() {
                            if let Some(env) = env.kind().as_function()
                                && let Some(b) = env.compile().get_binding(locator.name())
                                && !env.is_absent_binding(b.binding_index())
                            {
                                locator.set_scope(b.scope());
                                locator.set_binding_index(b.binding_index());
                                return Ok(());
                            }
                        } else if !env.with() {
                            let realm = &self.vm.frame().realm;
                            if locator.is_global()
                                && (realm.environment().poisoned() || realm.has_late_global_lex())
                                && let Some(b) = realm.scope().get_binding(locator.name())
                            {
                                locator.set_scope(b.scope());
                                locator.set_binding_index(b.binding_index());
                            }
                            return Ok(());
                        }
                    }
                    Environment::Object(o) => {
                        let o = o.clone();
                        let key = locator.name().clone();
                        if o.has_property(key.clone(), self)? {
                            if let Some(unscopables) =
                                o.get(JsSymbol::unscopables(), self)?.as_object()
                                && unscopables.get(key.clone(), self)?.to_boolean()
                            {
                                continue;
                            }
                            locator.set_scope(BindingLocatorScope::Stack(index));
                            return Ok(());
                        }
                    }
                }
            }

            // The compiler resolved the name to a variable of a function, but
            // this call of the function may not have that variable. The name
            // then means the next variable outside of the function, and the
            // environments between the two can also have gained one.
            let BindingLocatorScope::Stack(index) = locator.scope() else {
                break;
            };
            let Environment::Declarative(env) = self.environment_expect(index) else {
                return Ok(());
            };
            let Some(function) = env.kind().as_function() else {
                return Ok(());
            };
            if !function.is_absent_binding(locator.binding_index()) {
                return Ok(());
            }

            let mut outer = function.compile().outer();
            let next = loop {
                let Some(scope) = outer else {
                    break None;
                };
                if let Some(binding) = scope.get_binding(locator.name()) {
                    break Some(binding);
                }
                outer = scope.outer();
            };
            if let Some(next) = next {
                locator.set_scope(next.scope());
                locator.set_binding_index(next.binding_index());
            } else {
                locator.set_scope(BindingLocatorScope::GlobalObject);
                locator.set_binding_index(0);
            }
            max_index = index;
        }

        let realm = &self.vm.frame().realm;
        if locator.is_global()
            && (realm.environment().poisoned() || realm.has_late_global_lex())
            && let Some(b) = realm.scope().get_binding(locator.name())
        {
            locator.set_scope(b.scope());
            locator.set_binding_index(b.binding_index());
        }

        Ok(())
    }

    /// Checks if the binding pointed by `locator` is initialized.
    ///
    /// # Panics
    ///
    /// Panics if the environment or binding index are out of range.
    pub(crate) fn is_initialized_binding(&mut self, locator: &BindingLocator) -> JsResult<bool> {
        match locator.scope() {
            BindingLocatorScope::GlobalObject => {
                let key = locator.name().clone();
                let obj = self.global_object();
                obj.has_property(key, self)
            }
            BindingLocatorScope::GlobalDeclarative => {
                let env = self.vm.frame().realm.environment();
                Ok(env.get(locator.binding_index()).is_some())
            }
            BindingLocatorScope::Stack(index) => match self.environment_expect(index) {
                Environment::Declarative(env) => Ok(env.get(locator.binding_index()).is_some()),
                Environment::Object(obj) => {
                    let key = locator.name().clone();
                    let obj = obj.clone();
                    obj.has_property(key, self)
                }
            },
        }
    }

    #[inline]
    pub(crate) fn is_absent_binding(&self, locator: &BindingLocator) -> bool {
        match locator.scope() {
            BindingLocatorScope::Stack(index) => matches!(
                self.environment_expect(index),
                Environment::Declarative(env) if env.is_absent_binding(locator.binding_index())
            ),
            BindingLocatorScope::GlobalObject | BindingLocatorScope::GlobalDeclarative => false,
        }
    }

    pub(crate) fn declare_absent_binding(&self, locator: &BindingLocator) {
        if let BindingLocatorScope::Stack(index) = locator.scope()
            && let Environment::Declarative(env) = self.environment_expect(index)
        {
            env.declare_absent_binding(locator.binding_index());
        }
    }

    #[cold]
    #[inline(never)]
    fn get_object_binding(
        &mut self,
        obj: &JsObject,
        locator: &BindingLocator,
    ) -> JsResult<Option<JsValue>> {
        let key = locator.name().clone();
        if obj.has_property(key.clone(), self)? {
            obj.get(key, self).map(Some)
        } else if self.vm.frame().code_block.strict() {
            // HasBinding already succeeded. A vanished object property is
            // a strict-mode error even when the caller is typeof.
            Err(JsNativeError::reference()
                .with_message(format!(
                    "{} is not defined",
                    locator.name().to_std_string_escaped()
                ))
                .into())
        } else {
            Ok(Some(JsValue::undefined()))
        }
    }

    #[cold]
    #[inline(never)]
    fn set_object_binding(
        &mut self,
        obj: &JsObject,
        locator: &BindingLocator,
        value: JsValue,
        strict: bool,
    ) -> JsResult<()> {
        let key = locator.name().clone();
        if !obj.has_property(key.clone(), self)? && strict {
            return Err(JsNativeError::reference()
                .with_message(format!("{} is not defined", key.to_std_string_escaped()))
                .into());
        }
        obj.set(key, value, strict, self)?;
        Ok(())
    }

    /// Get the value of a binding.
    ///
    /// # Panics
    ///
    /// Panics if the environment or binding index are out of range.
    #[inline]
    pub(crate) fn get_binding(&mut self, locator: &BindingLocator) -> JsResult<Option<JsValue>> {
        match locator.scope() {
            BindingLocatorScope::Stack(index) => match self.environment_expect(index) {
                Environment::Declarative(env) => Ok(env.get(locator.binding_index())),
                Environment::Object(obj) => {
                    let obj = obj.clone();
                    self.get_object_binding(&obj, locator)
                }
            },
            BindingLocatorScope::GlobalDeclarative => {
                let env = self.vm.frame().realm.environment();
                Ok(env.get(locator.binding_index()))
            }
            BindingLocatorScope::GlobalObject => {
                let key = locator.name().clone();
                let obj = self.global_object();
                obj.try_get(key, self)
            }
        }
    }

    /// Sets the value of a binding.
    ///
    /// # Panics
    ///
    /// Panics if the environment or binding index are out of range.
    #[inline]
    pub(crate) fn set_binding(
        &mut self,
        locator: &BindingLocator,
        value: JsValue,
        strict: bool,
    ) -> JsResult<()> {
        match locator.scope() {
            BindingLocatorScope::Stack(index) => match self.environment_expect(index) {
                Environment::Declarative(decl) => {
                    decl.set(locator.binding_index(), value);
                }
                Environment::Object(obj) => {
                    let obj = obj.clone();
                    self.set_object_binding(&obj, locator, value, strict)?;
                }
            },
            BindingLocatorScope::GlobalDeclarative => {
                let realm = &self.vm.frame().realm;
                let env = realm.environment();
                if (env.poisoned() || realm.has_late_global_lex())
                    && realm.scope().is_binding_mutable(locator.name()) == Some(false)
                {
                    return Err(JsNativeError::typ()
                        .with_message(format!(
                            "cannot mutate an immutable binding '{}'",
                            locator.name().to_std_string_escaped()
                        ))
                        .into());
                }
                env.set(locator.binding_index(), value);
            }
            BindingLocatorScope::GlobalObject => {
                let key = locator.name().clone();
                let obj = self.global_object();
                obj.set(key, value, strict, self)?;
            }
        }
        Ok(())
    }

    /// Deletes a binding if it exists.
    ///
    /// Returns `true` if the binding was deleted.
    ///
    /// # Panics
    ///
    /// Panics if the environment or binding index are out of range.
    pub(crate) fn delete_binding(&mut self, locator: &BindingLocator) -> JsResult<bool> {
        match locator.scope() {
            BindingLocatorScope::GlobalObject => {
                let key = locator.name().clone();
                let obj = self.global_object();
                obj.__delete__(&key.into(), &mut self.into())
            }
            BindingLocatorScope::GlobalDeclarative => Ok(false),
            BindingLocatorScope::Stack(index) => match self.environment_expect(index) {
                Environment::Declarative(env) => Ok(env.delete_binding(locator.binding_index())),
                Environment::Object(obj) => {
                    let key = locator.name().clone();
                    let obj = obj.clone();
                    obj.__delete__(&key.into(), &mut self.into())
                }
            },
        }
    }

    #[cold]
    #[inline(never)]
    fn environment_index_out_of_range() -> ! {
        panic!("environment index must be in range")
    }

    /// Return the environment at the given index.
    ///
    /// # Panics
    ///
    /// Panics if the `index` is out of range.
    #[inline]
    pub(crate) fn environment_expect(&self, index: u32) -> &Environment {
        match self.vm.frame().environments.get(index as usize) {
            Some(env) => env,
            None => Self::environment_index_out_of_range(),
        }
    }
}
