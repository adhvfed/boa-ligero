//! The ECMAScript context.

use std::any::Any;
use std::{
    cell::{Cell, Ref, RefCell, RefMut},
    rc::Rc,
    time::{Duration, Instant},
};

use boa_ast::StatementList;
use boa_interner::Interner;
use boa_parser::source::ReadChar;
pub use hooks::{DefaultHooks, HostHooks};
#[cfg(feature = "intl")]
pub use icu::IcuError;
use intrinsics::Intrinsics;
#[cfg(any(feature = "temporal", feature = "intl"))]
use temporal_rs::provider::TimeZoneProvider;
#[cfg(any(feature = "temporal", feature = "intl"))]
use timezone_provider::experimental_tzif::ZeroCompiledTzdbProvider;

use crate::job::Job;
use crate::js_error;
use crate::module::DynModuleLoader;
use crate::vm::{CodeBlock, RuntimeLimits, create_function_object_fast};
use crate::{
    HostDefined, JsNativeError, JsResult, JsString, JsValue, Source, builtins,
    class::{Class, ClassBuilder},
    job::{JobExecutor, JobExecutorMetrics, JobRunStatus, SimpleJobExecutor},
    js_string,
    module::{LazyDefaultModuleLoader, ModuleLoader},
    native_function::NativeFunction,
    object::{FunctionObjectBuilder, JsObject, shape::RootShape},
    optimizer::{Optimizer, OptimizerOptions, OptimizerStatistics},
    property::{Attribute, PropertyDescriptor, PropertyKey},
    realm::Realm,
    script::Script,
    vm::{ActiveRunnable, CallFrame, Vm},
};

use self::intrinsics::StandardConstructor;

pub mod time;
use crate::context::time::StdClock;
pub use time::Clock;

mod hooks;
#[cfg(feature = "intl")]
pub(crate) mod icu;
mod interrupt;
pub mod intrinsics;
pub use interrupt::InterruptHandle;

thread_local! {
    static CANNOT_BLOCK_COUNTER: Cell<u64> = const { Cell::new(0) };
    static DEFAULT_HOST_HOOKS: Rc<dyn HostHooks> = Rc::new(DefaultHooks);
    static DEFAULT_CLOCK: Rc<dyn Clock> = Rc::new(StdClock::new());
}

/// ECMAScript context. It is the primary way to interact with the runtime.
///
/// `Context`s constructed in a thread share the same runtime, therefore it
/// is possible to share objects from one context to another context, but they
/// have to be in the same thread.
///
/// # Examples
///
/// ## Execute Function of Script File
///
/// ```rust
/// use boa_engine::{
///     Context, Source, js_string,
///     object::ObjectInitializer,
///     property::{Attribute, PropertyDescriptor},
/// };
///
/// let script = r#"
///     function test(arg1) {
///         if(arg1 != null) {
///             return arg1.x;
///         }
///         return 112233;
///     }
/// "#;
///
/// let mut context = Context::default();
///
/// // Populate the script definition to the context.
/// context.eval(Source::from_bytes(script)).unwrap();
///
/// // Create an object that can be used in eval calls.
/// let arg = ObjectInitializer::new(&mut context)
///     .property(js_string!("x"), 12, Attribute::READONLY)
///     .build();
/// context
///     .register_global_property(js_string!("arg"), arg, Attribute::all())
///     .expect("property shouldn't exist");
///
/// let value = context.eval(Source::from_bytes("test(arg)")).unwrap();
///
/// assert_eq!(value.as_number(), Some(12.0))
/// ```
#[allow(
    clippy::struct_excessive_bools,
    reason = "each flag is an independent engine setting"
)]
pub struct Context {
    /// String interner in the context.
    ///
    /// A function compiled on its first call keeps a handle to the interner
    /// of the context that parsed it, because its syntax tree refers to that
    /// interner's symbols. It may be called from another context.
    interner: Rc<RefCell<Interner>>,

    /// Execute in strict mode,
    strict: bool,

    /// Number of instructions remaining before a forced exit.
    ///
    /// `None` leaves instruction accounting disabled, preserving the default
    /// behavior for embedders that do not need an execution budget.
    pub(crate) instruction_budget_remaining: Option<usize>,

    /// Optional realm-thread deadline for ECMAScript bytecode execution.
    /// Checked at bounded instruction intervals so clock reads do not happen
    /// for every bytecode.
    pub(crate) execution_deadline: Option<Instant>,
    /// The deadline that the embedder set. `execution_deadline` is this, or
    /// a time far ahead when there is an interrupt handle, so that the
    /// interrupt flag is checked where the clock is read.
    pub(crate) requested_deadline: Option<Instant>,
    /// The flag of [`Context::interrupt_handle`], once there is one.
    pub(crate) interrupt: Option<InterruptHandle>,
    pub(crate) execution_deadline_check_countdown: u8,
    /// Countdown for periodic JIT preemption checks (interrupt handle and
    /// execution deadline). Decremented at JIT function entries and loop
    /// backedges; when `<= 0`, a cold helper checks for preemption and refills
    /// the countdown.
    #[cfg(feature = "jit")]
    pub(crate) preemption_countdown: i32,
    /// Instructions that the metered interpreter loop has charged to the
    /// budget and the deadline countdown before it runs them. Zero outside
    /// that loop. The budget that remains is this plus
    /// `instruction_budget_remaining`.
    pub(crate) prepaid_instructions: u32,
    /// Units of native work charged since the budget was last charged for
    /// them. Below `WORK_UNITS_PER_INSTRUCTION`.
    pub(crate) native_work_carry: u8,
    /// The steps that regular expressions run before their steps are next
    /// charged as native work. Matches add up, so that a short match costs
    /// no charge of its own.
    pub(crate) regex_steps_left: isize,
    /// Whether an instruction budget or execution deadline is active.
    execution_checkpoints_required: bool,

    pub(crate) vm: Vm,

    /// Context-wide JIT configuration and cumulative stats. `None` when the
    /// Cranelift tier is disabled. Kept out-of-line so `Context` preserves its
    /// compact hot-path layout and cache locality.
    #[cfg(feature = "jit")]
    pub(crate) jit_config: Option<Box<ContextJitConfig>>,

    /// Backend generation currently driving `Context::run`. The realm's backend
    /// is temporarily checked out on the Rust stack while the scheduler
    /// executes, so opcode handlers use this token to reject stale admission
    /// decisions.
    #[cfg(feature = "jit")]
    pub(crate) active_jit_backend_id: u64,

    /// Raw address of the [`Realm`] owning [`Self::active_jit_backend_id`], or
    /// null when no realm backend is checked out.
    #[cfg(feature = "jit")]
    pub(crate) active_jit_realm_addr: *const (),

    /// Whether the active scheduler must retain per-opcode interpreter
    /// observations. Kept beside the backend token because the backend itself
    /// is temporarily checked out while opcode handlers run.
    #[cfg(feature = "jit")]
    pub(crate) active_jit_observes_interpreted_sites: bool,

    /// Whether opcode handlers should collect JIT feedback instead of taking
    /// interpreter-only shortcuts. True while JIT is enabled and not in an
    /// active-JIT-less interpreter fallback.
    #[cfg(feature = "jit")]
    pub(crate) collects_jit_feedback: bool,

    pub(crate) kept_alive: Vec<JsValue>,

    can_block: bool,

    #[cfg(any(feature = "temporal", feature = "intl"))]
    timezone_provider: Box<dyn TimeZoneProvider>,

    /// Intl data provider.
    #[cfg(feature = "intl")]
    intl_provider: icu::IntlProvider,

    host_hooks: Rc<dyn HostHooks>,

    clock: Rc<dyn Clock>,

    job_executor: Rc<dyn JobExecutor>,

    module_loader: Rc<dyn DynModuleLoader>,

    optimizer_options: OptimizerOptions,
    lazy_functions: bool,
    root_shape: RootShape,
    constructor_prototypes: std::cell::OnceCell<
        Box<crate::object::internal_methods::prototype::ConstructorPrototypeCache>,
    >,

    /// Unique identifier for each parser instance used during the context lifetime.
    parser_identifier: u32,

    data: HostDefined<dyn Any>,
}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("Context");

        debug
            .field("realm", &self.vm.frame().realm)
            .field("interner", &self.interner)
            .field("vm", &self.vm)
            .field("strict", &self.strict)
            .field("job_executor", &"JobExecutor")
            .field("hooks", &"HostHooks")
            .field("clock", &"Clock")
            .field("module_loader", &"ModuleLoader")
            .field("optimizer_options", &self.optimizer_options);

        #[cfg(feature = "intl")]
        debug.field("intl_provider", &self.intl_provider);

        // TODO: Support TimeZoneProvider debug names
        #[cfg(any(feature = "temporal", feature = "intl"))]
        debug.field("timezone_provider", &"TimeZoneProvider");

        debug.finish_non_exhaustive()
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if !self.can_block {
            CANNOT_BLOCK_COUNTER.set(CANNOT_BLOCK_COUNTER.get() - 1);
        }
    }
}

impl Default for Context {
    fn default() -> Self {
        ContextBuilder::default()
            .build()
            .expect("Building the default context should not fail")
    }
}

#[cfg(feature = "jit")]
pub(crate) struct ContextJitConfig {
    pub(crate) id: u64,
    pub(crate) thresholds: crate::jit::JitThresholds,
    pub(crate) thresholds_generation: u64,
    pub(crate) diagnostic_limits: Option<crate::jit::JitDiagnosticLimits>,
    pub(crate) diagnostics_generation: u64,
    pub(crate) stats: crate::jit::JitStats,
}

#[cfg(feature = "jit")]
impl ContextJitConfig {
    fn new() -> Self {
        let generation = next_jit_config_generation();
        Self {
            id: generation,
            thresholds: crate::jit::JitThresholds::default(),
            thresholds_generation: generation,
            diagnostic_limits: None,
            diagnostics_generation: generation,
            stats: crate::jit::JitStats::default(),
        }
    }
}

#[cfg(feature = "jit")]
fn next_jit_config_generation() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);
    NEXT_GENERATION.fetch_add(1, Ordering::Relaxed)
}

// ==== Public API ====
impl Context {
    pub(crate) fn constructor_prototypes(
        &self,
    ) -> &crate::object::internal_methods::prototype::ConstructorPrototypeCache {
        self.constructor_prototypes.get_or_init(Box::default)
    }

    /// Enable the Cranelift tier for this context.
    ///
    /// The tier is enabled when a context is created unless the embedder uses
    /// [`ContextBuilder::jit`] to opt out. Calling this after
    /// [`Self::disable_jit`] re-enables per-realm JIT backends. The context
    /// remains in interpreter mode when Cranelift does not support the host.
    #[cfg(feature = "jit")]
    pub fn enable_jit(&mut self) {
        if crate::jit::JitBackend::is_supported() {
            if self.jit_config.is_none() {
                self.jit_config = Some(Box::new(ContextJitConfig::new()));
            }
            self.collects_jit_feedback = true;
            self.realm().reset_jit_retired();
        }
    }

    /// Configure the hotness thresholds used by the Cranelift
    /// tier. This has no effect while the tier is disabled.
    #[cfg(feature = "jit")]
    pub fn set_jit_thresholds(&mut self, thresholds: crate::jit::JitThresholds) {
        let Some(config) = self.jit_config.as_deref_mut() else {
            return;
        };
        config.thresholds = thresholds;
        config.thresholds_generation = next_jit_config_generation();
        let (thresholds, thresholds_gen, diagnostic_limits, diagnostics_gen) = (
            config.thresholds,
            config.thresholds_generation,
            config.diagnostic_limits,
            config.diagnostics_generation,
        );
        let mut state = self.realm().jit_state().borrow_mut();
        if let crate::realm::RealmJitState::Active(backend) = &mut *state {
            backend.sync_context_config(
                thresholds,
                thresholds_gen,
                diagnostic_limits,
                diagnostics_gen,
            );
        }
    }

    /// Disable the Cranelift tier for this context and release the current
    /// realm's backend.
    #[cfg(feature = "jit")]
    pub fn disable_jit(&mut self) {
        crate::jit::mark_active_backend_disabled(self);
        self.jit_config = None;
        self.active_jit_backend_id = 0;
        self.active_jit_realm_addr = std::ptr::null();
        self.active_jit_observes_interpreted_sites = false;
        self.collects_jit_feedback = false;
        self.vm.reset_native_leaf_entries();
        self.realm().clear_jit_backend();
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn jit_config_id(&self) -> Option<u64> {
        self.jit_config.as_deref().map(|config| config.id)
    }

    /// Check whether this context has the Cranelift tier enabled for the
    /// current realm.
    #[cfg(feature = "jit")]
    #[must_use]
    pub fn jit_enabled(&self) -> bool {
        self.jit_config.is_some() && !self.realm().is_jit_retired()
    }

    /// Whether observations can feed an available or active native backend.
    #[inline]
    #[cfg_attr(
        not(feature = "jit"),
        expect(
            clippy::unused_self,
            reason = "without the JIT there is no backend to ask"
        )
    )]
    pub(crate) const fn collects_jit_feedback(&self) -> bool {
        #[cfg(feature = "jit")]
        {
            self.collects_jit_feedback
        }
        #[cfg(not(feature = "jit"))]
        {
            false
        }
    }

    /// Whether diagnostic observers need individual canonical instructions.
    #[cfg(all(not(feature = "trace"), any(feature = "jit", not(test))))]
    #[inline]
    #[cfg_attr(not(feature = "jit"), expect(clippy::unused_self))]
    pub(crate) const fn observes_interpreter_instructions(&self) -> bool {
        #[cfg(feature = "jit")]
        {
            self.active_jit_observes_interpreted_sites
        }
        #[cfg(not(feature = "jit"))]
        {
            false
        }
    }

    /// Whether diagnostic observers need individual canonical instructions.
    /// The tests of metering without the jit feature switch it on to compare
    /// fused runs with single dispatch.
    #[cfg(all(not(feature = "trace"), not(feature = "jit"), test))]
    #[inline]
    #[expect(clippy::unused_self)]
    pub(crate) fn observes_interpreter_instructions(&self) -> bool {
        crate::vm::clock_probe::canonical_dispatch()
    }

    /// Return a snapshot of the cumulative context JIT counters.
    #[cfg(feature = "jit")]
    #[must_use]
    pub fn jit_stats(&self) -> Option<crate::jit::JitStats> {
        if !self.jit_enabled() {
            return None;
        }
        let mut stats = self.jit_config.as_deref()?.stats;
        let leaf_entries = self.vm.native_leaf_entries();
        stats.native_leaf_entries = stats.native_leaf_entries.saturating_add(leaf_entries);
        stats.native_entries = stats.native_entries.saturating_add(leaf_entries);
        Some(stats)
    }

    /// Enable bounded, detailed diagnostics for the experimental JIT tier.
    ///
    /// This also enables the tier when it is not already active. Existing
    /// detailed records are cleared; aggregate [`crate::jit::JitStats`] are
    /// unchanged.
    #[cfg(feature = "jit")]
    pub fn enable_jit_diagnostics(&mut self, limits: crate::jit::JitDiagnosticLimits) {
        self.enable_jit();
        let Some(config) = self.jit_config.as_deref_mut() else {
            return;
        };
        config.diagnostic_limits = Some(limits);
        config.diagnostics_generation = next_jit_config_generation();
        let (thresholds, thresholds_gen, diagnostic_limits, diagnostics_gen) = (
            config.thresholds,
            config.thresholds_generation,
            config.diagnostic_limits,
            config.diagnostics_generation,
        );
        let mut state = self.realm().jit_state().borrow_mut();
        if let crate::realm::RealmJitState::Active(backend) = &mut *state {
            backend.sync_context_config(
                thresholds,
                thresholds_gen,
                diagnostic_limits,
                diagnostics_gen,
            );
        }
    }

    /// Disable detailed JIT diagnostics without disabling generated code.
    #[cfg(feature = "jit")]
    pub fn disable_jit_diagnostics(&mut self) {
        let Some(config) = self.jit_config.as_deref_mut() else {
            return;
        };
        config.diagnostic_limits = None;
        config.diagnostics_generation = next_jit_config_generation();
        let (thresholds, thresholds_gen, diagnostic_limits, diagnostics_gen) = (
            config.thresholds,
            config.thresholds_generation,
            config.diagnostic_limits,
            config.diagnostics_generation,
        );
        let mut state = self.realm().jit_state().borrow_mut();
        if let crate::realm::RealmJitState::Active(backend) = &mut *state {
            backend.sync_context_config(
                thresholds,
                thresholds_gen,
                diagnostic_limits,
                diagnostics_gen,
            );
        }
    }

    /// Return a clone of the bounded detailed JIT diagnostic snapshot for the
    /// current realm.
    #[cfg(feature = "jit")]
    #[must_use]
    pub fn jit_diagnostic_snapshot(&self) -> Option<crate::jit::JitDiagnosticSnapshot> {
        if !self.jit_enabled() {
            return None;
        }
        let diagnostic_limits = self.jit_config.as_deref()?.diagnostic_limits;
        let state = self.realm().jit_state().borrow();
        match &*state {
            crate::realm::RealmJitState::Active(backend) => backend.diagnostic_snapshot(),
            crate::realm::RealmJitState::Uninitialized => {
                diagnostic_limits.map(crate::jit::JitBackend::empty_diagnostic_snapshot)
            }
            crate::realm::RealmJitState::CheckedOut | crate::realm::RealmJitState::Retired => None,
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn checkout_realm_jit_backend(
        &mut self,
        realm: &Realm,
    ) -> Option<Box<crate::jit::JitBackend>> {
        let config = self.jit_config.as_deref()?;
        let (config_id, thresholds, thresholds_gen, diagnostic_limits, diagnostics_gen) = (
            config.id,
            config.thresholds,
            config.thresholds_generation,
            config.diagnostic_limits,
            config.diagnostics_generation,
        );
        let mut state = realm.jit_state().borrow_mut();
        match std::mem::take(&mut *state) {
            crate::realm::RealmJitState::Uninitialized => {
                drop(state);
                let mut backend = Box::new(crate::jit::JitBackend::try_new()?);
                backend.set_config_id(config_id);
                backend.sync_context_config(
                    thresholds,
                    thresholds_gen,
                    diagnostic_limits,
                    diagnostics_gen,
                );
                *realm.jit_state().borrow_mut() = crate::realm::RealmJitState::CheckedOut;
                Some(backend)
            }
            crate::realm::RealmJitState::Active(mut backend) => {
                backend.set_config_id(config_id);
                backend.sync_context_config(
                    thresholds,
                    thresholds_gen,
                    diagnostic_limits,
                    diagnostics_gen,
                );
                *state = crate::realm::RealmJitState::CheckedOut;
                Some(backend)
            }
            other @ (crate::realm::RealmJitState::CheckedOut
            | crate::realm::RealmJitState::Retired) => {
                *state = other;
                None
            }
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn checkin_realm_jit_backend(
        &mut self,
        realm: &Realm,
        backend: Option<Box<crate::jit::JitBackend>>,
        stats_before: &crate::jit::JitStats,
        retired_stats_after: Option<&crate::jit::JitStats>,
        checked_out_config_id: Option<u64>,
        retires_realm: bool,
    ) {
        let same_config =
            checked_out_config_id.is_some() && self.jit_config_id() == checked_out_config_id;
        if let Some(backend) = backend {
            let stats_after = backend.stats();
            if same_config && let Some(config) = self.jit_config.as_deref_mut() {
                config.stats.add_delta(stats_before, &stats_after);
                let mut state = realm.jit_state().borrow_mut();
                debug_assert!(matches!(*state, crate::realm::RealmJitState::CheckedOut));
                *state = crate::realm::RealmJitState::Active(backend);
            } else {
                let mut state = realm.jit_state().borrow_mut();
                if matches!(*state, crate::realm::RealmJitState::CheckedOut) {
                    *state = crate::realm::RealmJitState::Uninitialized;
                }
                drop(state);
                drop(backend);
            }
        } else {
            if same_config
                && let (Some(config), Some(stats_after)) =
                    (self.jit_config.as_deref_mut(), retired_stats_after)
            {
                config.stats.add_delta(stats_before, stats_after);
            }
            let mut state = realm.jit_state().borrow_mut();
            if matches!(*state, crate::realm::RealmJitState::CheckedOut) {
                *state = if retires_realm && same_config {
                    crate::realm::RealmJitState::Retired
                } else {
                    crate::realm::RealmJitState::Uninitialized
                };
            }
        }
    }

    #[cfg(all(test, feature = "jit"))]
    pub(crate) fn with_jit_backend<R>(
        &self,
        f: impl FnOnce(&crate::jit::JitBackend) -> R,
    ) -> Option<R> {
        self.jit_config.as_ref()?;
        let state = self.realm().jit_state().borrow();
        match &*state {
            crate::realm::RealmJitState::Active(backend) => Some(f(backend)),
            _ => None,
        }
    }

    #[cfg(all(test, feature = "jit"))]
    pub(crate) fn with_jit_backend_mut<R>(
        &mut self,
        f: impl FnOnce(&mut crate::jit::JitBackend) -> R,
    ) -> Option<R> {
        let config_id = self.jit_config_id()?;
        let realm = self.realm().clone();
        let mut backend = self.checkout_realm_jit_backend(&realm)?;
        let stats_before = backend.stats();
        let result = f(&mut backend);
        self.checkin_realm_jit_backend(
            &realm,
            Some(backend),
            &stats_before,
            None,
            Some(config_id),
            false,
        );
        Some(result)
    }

    /// Create a new [`ContextBuilder`] to specify the [`Interner`] and/or
    /// the icu data provider.
    #[must_use]
    pub fn builder() -> ContextBuilder {
        ContextBuilder::default()
    }

    /// Evaluates the given source by compiling down to bytecode, then interpreting the
    /// bytecode into a value.
    ///
    /// # Examples
    /// ```
    /// # use boa_engine::{Context, Source};
    /// let mut context = Context::default();
    ///
    /// let source = Source::from_bytes("1 + 3");
    /// let value = context.eval(source).unwrap();
    ///
    /// assert!(value.is_number());
    /// assert_eq!(value.as_number().unwrap(), 4.0);
    /// ```
    ///
    /// Note that this won't run any scheduled promise jobs; you need to call [`Context::run_jobs`]
    /// on the context or [`JobExecutor::run_jobs`] on the provided queue to run them.
    #[allow(clippy::unit_arg, dropping_copy_types)]
    pub fn eval<R: ReadChar>(&mut self, src: Source<'_, R>) -> JsResult<JsValue> {
        Script::parse(src, None, self)?.evaluate(self)
    }

    /// Parse JSON with the engine's builtin parser in the current realm.
    ///
    /// This does not consult author-modifiable `JSON` or `JSON.parse` globals
    /// and does not invoke a reviver. Syntax and execution-limit errors are
    /// returned to the embedding.
    pub fn parse_json(&mut self, text: &str) -> JsResult<JsValue> {
        builtins::json::Json::parse(&JsValue::undefined(), &[JsString::from(text).into()], self)
    }

    /// Applies optimizations to the [`StatementList`] inplace.
    pub fn optimize_statement_list(
        &mut self,
        statement_list: &mut StatementList,
    ) -> OptimizerStatistics {
        let interner = self.shared_interner();
        let mut interner = interner.borrow_mut();
        Optimizer::new(self.optimizer_options, &mut interner, self).apply(statement_list)
    }

    /// Applies optimizations to the statements of a script.
    ///
    /// When functions compile on their first call, this leaves those
    /// functions out and returns the optimizations they apply when they
    /// compile. Otherwise it returns no optimizations.
    pub(crate) fn optimize_script(
        &mut self,
        statement_list: &mut StatementList,
    ) -> OptimizerOptions {
        let options = self.optimizer_options;
        if options.is_empty() {
            return options;
        }
        let lazy_functions = self.lazy_functions;
        let interner = self.shared_interner();
        let mut interner = interner.borrow_mut();
        let mut optimizer = Optimizer::new(options, &mut interner, self);
        if lazy_functions {
            optimizer.apply_to_script(statement_list);
            options.difference(OptimizerOptions::STATISTICS)
        } else {
            optimizer.apply(statement_list);
            OptimizerOptions::empty()
        }
    }

    /// Register a global property.
    ///
    /// It will return an error if the property is already defined.
    ///
    /// # Example
    /// ```
    /// use boa_engine::{
    ///     Context, js_string,
    ///     object::ObjectInitializer,
    ///     property::{Attribute, PropertyDescriptor},
    /// };
    ///
    /// let mut context = Context::default();
    ///
    /// context
    ///     .register_global_property(
    ///         js_string!("myPrimitiveProperty"),
    ///         10,
    ///         Attribute::all(),
    ///     )
    ///     .expect("property shouldn't exist");
    ///
    /// let object = ObjectInitializer::new(&mut context)
    ///     .property(js_string!("x"), 0, Attribute::all())
    ///     .property(js_string!("y"), 1, Attribute::all())
    ///     .build();
    /// context
    ///     .register_global_property(
    ///         js_string!("myObjectProperty"),
    ///         object,
    ///         Attribute::all(),
    ///     )
    ///     .expect("property shouldn't exist");
    /// ```
    pub fn register_global_property<K, V>(
        &mut self,
        key: K,
        value: V,
        attribute: Attribute,
    ) -> JsResult<()>
    where
        K: Into<PropertyKey>,
        V: Into<JsValue>,
    {
        self.global_object().define_property_or_throw(
            key,
            PropertyDescriptor::builder()
                .value(value)
                .writable(attribute.writable())
                .enumerable(attribute.enumerable())
                .configurable(attribute.configurable()),
            self,
        )?;
        Ok(())
    }

    /// Register a global native callable.
    ///
    /// The function will be both `constructable` (call with `new <name>()`) and `callable` (call
    /// with `<name>()`).
    ///
    /// The function will be bound to the global object with `writable`, `non-enumerable`
    /// and `configurable` attributes. The same as when you create a function in JavaScript.
    ///
    /// # Note
    ///
    /// If you wish to only create the function object without binding it to the global object, you
    /// can use the [`FunctionObjectBuilder`] API.
    pub fn register_global_callable(
        &mut self,
        name: JsString,
        length: usize,
        body: NativeFunction,
    ) -> JsResult<()> {
        let function = FunctionObjectBuilder::new(self.realm(), body)
            .name(name.clone())
            .length(length)
            .constructor(true)
            .build();

        self.global_object().define_property_or_throw(
            name,
            PropertyDescriptor::builder()
                .value(function)
                .writable(true)
                .enumerable(false)
                .configurable(true),
            self,
        )?;
        Ok(())
    }

    /// Register a global native function that is not a constructor.
    ///
    /// The function will be bound to the global object with `writable`, `non-enumerable`
    /// and `configurable` attributes. The same as when you create a function in JavaScript.
    ///
    /// # Note
    ///
    /// The difference to [`Context::register_global_callable`] is, that the function will not be
    /// `constructable`. Usage of the function as a constructor will produce a `TypeError`.
    pub fn register_global_builtin_callable(
        &mut self,
        name: JsString,
        length: usize,
        body: NativeFunction,
    ) -> JsResult<()> {
        let function = FunctionObjectBuilder::new(self.realm(), body)
            .name(name.clone())
            .length(length)
            .constructor(false)
            .build();

        self.global_object().define_property_or_throw(
            name,
            PropertyDescriptor::builder()
                .value(function)
                .writable(true)
                .enumerable(false)
                .configurable(true),
            self,
        )?;
        Ok(())
    }

    /// Registers a global class `C` in the currently active realm.
    ///
    /// Errors if the class has already been registered.
    ///
    /// # Example
    /// ```ignore
    /// #[derive(Debug, Trace, Finalize)]
    /// struct MyClass;
    ///
    /// impl Class for MyClass {
    ///    // ...
    /// }
    ///
    /// context.register_global_class::<MyClass>()?;
    /// ```
    pub fn register_global_class<C: Class>(&mut self) -> JsResult<()> {
        if self.realm().has_class::<C>() {
            return Err(JsNativeError::typ()
                .with_message("cannot register a class twice")
                .into());
        }

        let mut class_builder = ClassBuilder::new::<C>(self);
        C::init(&mut class_builder)?;

        let class = class_builder.build();
        let property = PropertyDescriptor::builder()
            .value(class.constructor())
            .writable(C::ATTRIBUTES.writable())
            .enumerable(C::ATTRIBUTES.enumerable())
            .configurable(C::ATTRIBUTES.configurable());

        self.global_object()
            .define_property_or_throw(js_string!(C::NAME), property, self)?;
        self.realm().register_class::<C>(class);

        Ok(())
    }

    /// Removes the global class `C` from the currently active realm, returning the constructor
    /// and prototype of the class if `C` was registered.
    ///
    /// # Note
    ///
    /// This makes the constructor return an error on further calls, but note that this won't protect
    /// static properties from being accessed within variables that stored the constructor before being
    /// unregistered.  If you need that functionality, you can use a static accessor that first checks
    /// if the class is registered ([`Context::has_global_class`]) before returning the static value.
    ///
    /// # Example
    /// ```ignore
    /// #[derive(Debug, Trace, Finalize)]
    /// struct MyClass;
    ///
    /// impl Class for MyClass {
    ///    // ...
    /// }
    ///
    /// context.register_global_class::<MyClass>()?;
    /// // ... code
    /// context.unregister_global_class::<MyClass>()?;
    /// ```
    pub fn unregister_global_class<C: Class>(&mut self) -> JsResult<Option<StandardConstructor>> {
        self.global_object()
            .delete_property_or_throw(js_string!(C::NAME), self)?;
        Ok(self.realm().unregister_class::<C>())
    }

    /// Checks if the currently active realm has the global class `C` registered.
    #[must_use]
    pub fn has_global_class<C: Class>(&self) -> bool {
        self.realm().has_class::<C>()
    }

    /// Gets the constructor and prototype of the global class `C` if the currently active realm has
    /// that class registered.
    #[must_use]
    pub fn get_global_class<C: Class>(&self) -> Option<StandardConstructor> {
        self.realm().get_class::<C>()
    }

    /// Gets the string interner.
    ///
    /// # Panics
    ///
    /// Panics if the interner is borrowed mutably, through
    /// [`Self::interner_mut`].
    #[inline]
    #[must_use]
    pub fn interner(&self) -> Ref<'_, Interner> {
        self.interner.borrow()
    }

    /// Gets a mutable reference to the string interner.
    ///
    /// # Panics
    ///
    /// Panics if the interner is borrowed, which happens while a function of
    /// this context compiles on its first call from another context.
    #[inline]
    pub fn interner_mut(&mut self) -> RefMut<'_, Interner> {
        self.interner.borrow_mut()
    }

    /// Returns a handle to the string interner, for compiling functions after
    /// the script that contains them.
    pub(crate) fn shared_interner(&self) -> Rc<RefCell<Interner>> {
        self.interner.clone()
    }

    /// Returns the global object.
    #[inline]
    #[must_use]
    pub fn global_object(&self) -> JsObject {
        self.vm.frame().realm.global_object().clone()
    }

    /// Returns the currently active intrinsic constructors and objects.
    #[inline]
    #[must_use]
    pub fn intrinsics(&self) -> &Intrinsics {
        self.vm.frame().realm.intrinsics()
    }

    /// Returns the remaining instruction budget, or `None` if instruction
    /// accounting is disabled.
    #[inline]
    #[must_use]
    pub const fn instruction_budget_remaining(&self) -> Option<usize> {
        match self.instruction_budget_remaining {
            Some(remaining) => Some(remaining + self.prepaid_instructions as usize),
            None => None,
        }
    }

    /// Replaces the remaining instruction budget.
    ///
    /// The budget is shared by nested ECMAScript execution in this context.
    /// Embedders with long-lived contexts should reset it at the start of each
    /// independently bounded task.
    #[inline]
    pub const fn set_instruction_budget(&mut self, instruction_budget: usize) {
        self.instruction_budget_remaining = Some(instruction_budget);
        self.prepaid_instructions = 0;
        self.execution_checkpoints_required = true;
    }

    /// Disables instruction accounting for this context.
    #[inline]
    pub const fn clear_instruction_budget(&mut self) {
        self.instruction_budget_remaining = None;
        self.prepaid_instructions = 0;
        self.execution_checkpoints_required = self.execution_deadline.is_some();
        #[cfg(feature = "jit")]
        if self.execution_deadline.is_some() {
            self.preemption_countdown = 0;
        }
    }

    /// Returns the execution deadline last set with
    /// [`Self::replace_execution_deadline`], or `None` if no deadline is set.
    ///
    /// Reading the deadline preserves the interpreter and JIT check countdowns.
    /// The synthetic deadline used by [`Self::interrupt_handle`] stays private.
    #[inline]
    #[must_use]
    pub const fn requested_execution_deadline(&self) -> Option<Instant> {
        self.requested_deadline
    }

    /// Replaces the deadline checked during ECMAScript bytecode execution and
    /// returns the previous deadline. The next instruction checks immediately.
    /// Later checks occur every 128 instructions. A run of instructions that
    /// the interpreter fuses can end up to 63 instructions after the point
    /// where a check is due, and the check then follows it, so two checks are
    /// at most 191 instructions apart. Callers can
    /// restore a previous deadline after a bounded callback with the returned
    /// value.
    ///
    /// This deadline is cooperative: it is checked at VM instruction
    /// boundaries, at periodic JIT preemption points (function entries and loop
    /// backedges), and by the regular expression engine while it matches. It
    /// cannot interrupt other long-running native operations.
    #[inline]
    pub fn replace_execution_deadline(&mut self, deadline: Option<Instant>) -> Option<Instant> {
        let previous = std::mem::replace(&mut self.requested_deadline, deadline);
        self.set_effective_deadline();
        previous
    }

    /// Returns a handle that stops the script that this context runs, from
    /// any thread. See [`InterruptHandle`]. All calls return handles to the
    /// same flag.
    ///
    /// The flag is checked where the execution deadline is checked. Without a
    /// deadline or an instruction budget, the first call turns these checks
    /// on, which makes bytecode run about as fast as with a deadline.
    pub fn interrupt_handle(&mut self) -> InterruptHandle {
        if let Some(interrupt) = &self.interrupt {
            return interrupt.clone();
        }
        let interrupt = InterruptHandle::default();
        self.interrupt = Some(interrupt.clone());
        self.set_effective_deadline();
        interrupt
    }

    /// Sets the deadline that the interpreter checks: the requested one, or,
    /// with an interrupt handle, one so far ahead that only the interrupt flag
    /// stops the run.
    fn set_effective_deadline(&mut self) {
        self.give_back_prepaid_instructions();
        self.execution_deadline = self.requested_deadline.or_else(|| {
            self.interrupt.as_ref().map(|_| {
                let now = Instant::now();
                now.checked_add(Duration::from_hours(100 * 365 * 24))
                    .or_else(|| now.checked_add(Duration::from_hours(24)))
                    .unwrap_or(now)
            })
        });
        self.execution_deadline_check_countdown = 0;
        self.execution_checkpoints_required =
            self.execution_deadline.is_some() || self.instruction_budget_remaining.is_some();
        #[cfg(feature = "jit")]
        {
            self.preemption_countdown = if self.execution_deadline.is_some() {
                0
            } else {
                crate::vm::JIT_PREEMPTION_IDLE_COUNTDOWN
            };
        }
    }

    /// Returns whether bytecode execution has an active deadline.
    #[inline]
    #[must_use]
    pub(crate) const fn has_execution_deadline(&self) -> bool {
        self.execution_deadline.is_some()
    }

    /// Whether VM code must retain per-instruction accounting hooks (exact
    /// instruction budget or execution deadline / interrupt handle).
    #[inline]
    #[must_use]
    pub(crate) const fn requires_execution_checkpoints(&self) -> bool {
        self.execution_checkpoints_required
    }

    /// Whether JIT code must stay in exact per-instruction accounting mode.
    ///
    /// Execution deadlines and interrupt handles without an instruction budget
    /// use lightweight countdown preemption inside fast JIT code instead of
    /// disabling JIT optimizations.
    #[cfg(any(feature = "jit", not(feature = "trace")))]
    #[inline]
    #[must_use]
    pub(crate) const fn requires_exact_instruction_budget(&self) -> bool {
        self.instruction_budget_remaining.is_some()
    }

    /// Returns the amount of remaining instructions to be executed.
    ///
    /// This compatibility accessor is only available with the `fuzz` feature.
    /// An unlimited context reports `usize::MAX`.
    #[cfg(feature = "fuzz")]
    #[inline]
    #[must_use]
    pub fn instructions_remaining(&self) -> usize {
        self.instruction_budget_remaining().unwrap_or(usize::MAX)
    }

    /// Returns the currently active realm.
    #[inline]
    #[must_use]
    pub fn realm(&self) -> &Realm {
        &self.vm.frame().realm
    }

    /// Returns the realm that invoked the currently executing native function.
    ///
    /// Native functions execute in their defining realm. Host bindings that
    /// expose realm-specific wrappers can use this to identify the immediate
    /// caller instead. Nested native calls replace this value temporarily and
    /// restore it when they return, including when they throw. Outside a native
    /// call this returns `None`; it does not model an HTML incumbent realm.
    #[inline]
    #[must_use]
    pub fn native_caller_realm(&self) -> Option<&Realm> {
        self.vm.shadow_stack.native_caller_realm(&self.vm.frames)
    }

    /// Returns the realm that entered the current uninterrupted chain of native
    /// calls, never crossing a JavaScript frame.
    ///
    /// Unlike [`Self::native_caller_realm`], which reports the immediate caller's
    /// realm (so a cross-realm built-in such as `Reflect.get`, `Reflect.set`,
    /// `Function.prototype.call`, or `Object.assign` reports the built-in's realm
    /// to any nested native function or proxy trap it invokes), this returns the
    /// realm that initiated the current contiguous run of native calls.
    ///
    /// Any JavaScript frame (including ordinary callbacks, `eval` frames, and
    /// proper tail calls) starts a new boundary: while JavaScript executes above
    /// an outer native call this returns `None`, and any native call made from
    /// that JavaScript code reports that JavaScript frame's realm rather than
    /// the outer native chain's caller. This accessor is independent of
    /// [`RuntimeLimits::backtrace_limit`][crate::vm::RuntimeLimits::backtrace_limit]
    /// and performs no allocations.
    #[inline]
    #[must_use]
    pub fn native_entry_caller_realm(&self) -> Option<&Realm> {
        self.vm
            .shadow_stack
            .native_entry_caller_realm(&self.vm.frames)
    }

    /// Set the value of trace on the context
    #[cfg(feature = "trace")]
    #[inline]
    pub fn set_trace(&mut self, trace: bool) {
        self.vm.trace = trace;
    }

    /// Get optimizer options.
    #[inline]
    #[must_use]
    pub const fn optimizer_options(&self) -> OptimizerOptions {
        self.optimizer_options
    }
    /// Enable or disable optimizations
    #[inline]
    pub fn set_optimizer_options(&mut self, optimizer_options: OptimizerOptions) {
        self.optimizer_options = optimizer_options;
    }

    /// Returns whether functions nested in a script or module are compiled
    /// the first time they are called or constructed.
    #[inline]
    #[must_use]
    pub const fn lazy_functions(&self) -> bool {
        self.lazy_functions
    }

    /// Sets whether functions nested in a script or module are compiled the
    /// first time they are called or constructed, instead of with the script
    /// or module. On by default.
    ///
    /// Most functions in a page's scripts are never called during a load, so
    /// compiling lazily skips their compile. Each such function keeps its
    /// syntax tree until it is compiled.
    #[inline]
    pub fn set_lazy_functions(&mut self, lazy_functions: bool) {
        self.lazy_functions = lazy_functions;
    }

    /// Changes the strictness mode of the context.
    #[inline]
    pub fn strict(&mut self, strict: bool) {
        self.strict = strict;
    }

    /// Enqueues a [`Job`] on the [`JobExecutor`].
    #[inline]
    pub fn enqueue_job(&mut self, job: Job) {
        self.job_executor().enqueue_job(job, self);
    }

    /// Runs all the jobs with the provided job executor.
    #[inline]
    pub fn run_jobs(&mut self) -> JsResult<()> {
        self.job_executor().run_jobs(self)
    }

    /// Runs queued jobs without waiting for context-independent host futures.
    ///
    /// Pending detached jobs remain owned by the executor and can be resumed
    /// by calling this method again from the host event loop.
    #[inline]
    pub fn run_jobs_until_stalled(&mut self) -> JsResult<JobRunStatus> {
        self.job_executor().run_jobs_until_stalled(self)
    }

    /// Enable or disable opt-in measurements in the active job executor.
    ///
    /// The default executor avoids clock reads while this is disabled. Custom
    /// executors may ignore the request.
    #[inline]
    pub fn set_job_executor_profiling(&self, enabled: bool) {
        self.job_executor().set_profiling_enabled(enabled);
    }

    /// Return and reset accumulated measurements from the active job executor.
    ///
    /// Returns `None` when profiling is disabled or unsupported by a custom
    /// executor.
    #[inline]
    #[must_use]
    pub fn take_job_executor_metrics(&self) -> Option<JobExecutorMetrics> {
        self.job_executor().take_metrics()
    }

    /// Abstract operation [`ClearKeptObjects`][clear].
    ///
    /// Clears all objects maintained alive by calls to the [`AddToKeptObjects`][add] abstract
    /// operation, used within the [`WeakRef`][weak] constructor.
    ///
    /// [clear]: https://tc39.es/ecma262/multipage/executable-code-and-execution-contexts.html#sec-clear-kept-objects
    /// [add]: https://tc39.es/ecma262/multipage/executable-code-and-execution-contexts.html#sec-addtokeptobjects
    /// [weak]: https://tc39.es/ecma262/multipage/managing-memory.html#sec-weak-ref-objects
    #[inline]
    pub fn clear_kept_objects(&mut self) {
        self.kept_alive.clear();
    }

    /// Retrieves the current stack trace of the context.
    ///
    /// The stack trace is returned ordered with the most recent frames first.
    #[inline]
    pub fn stack_trace(&self) -> impl Iterator<Item = &CallFrame> {
        // The first frame is always a dummy frame (see `Vm` implementation for more details),
        // so skip the dummy frame and return the reversed list so that the most recent frames are first.
        self.vm.frames.iter().skip(1).rev()
    }

    /// The frames that run now, from the innermost to the outermost, with the native
    /// functions among them.
    ///
    /// A native function that calls this gets its own frame first, and then the frames
    /// of the JavaScript code that called it. Unlike [`Context::stack_trace`], the list has
    /// the native functions, and it has no more than
    /// [`RuntimeLimits::backtrace_limit`][crate::vm::RuntimeLimits::backtrace_limit] frames.
    /// See [`StackFrame`][crate::error::StackFrame] for what each frame holds.
    #[must_use]
    pub fn stack_frames(&self) -> Vec<crate::error::StackFrame> {
        self.vm
            .shadow_stack
            .take(&self.vm.frames, self.vm.runtime_limits.backtrace_limit())
            .stack_frames()
    }

    /// Replaces the currently active realm with `realm`, and returns the old realm.
    #[inline]
    pub fn enter_realm(&mut self, realm: Realm) -> Realm {
        self.vm.frame_mut().replace_realm(realm)
    }

    /// Create a new Realm with the default global bindings.
    pub fn create_realm(&mut self) -> JsResult<Realm> {
        let realm = Realm::create(self.host_hooks.as_ref(), &self.root_shape)?;

        let old_realm = self.enter_realm(realm);

        builtins::set_default_global_bindings(self)?;

        Ok(self.enter_realm(old_realm))
    }

    /// Get the [`RootShape`].
    #[inline]
    #[must_use]
    pub const fn root_shape(&self) -> &RootShape {
        &self.root_shape
    }

    /// Gets the host hooks.
    #[inline]
    #[must_use]
    pub fn host_hooks(&self) -> Rc<dyn HostHooks> {
        self.host_hooks.clone()
    }

    /// Gets the internal clock.
    #[inline]
    #[must_use]
    pub fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    /// Gets the current job executor, or `None` if the current job executor
    /// is not a `T`.
    #[inline]
    #[must_use]
    pub fn downcast_job_executor<T: 'static>(&self) -> Option<Rc<T>> {
        Rc::downcast(self.job_executor.clone()).ok()
    }

    /// Gets the current module loader, or `None` if the current module loader
    /// is not a `T`.
    #[must_use]
    pub fn downcast_module_loader<T: 'static>(&self) -> Option<Rc<T>> {
        Rc::downcast(self.module_loader.clone()).ok()
    }

    /// Get the [`RuntimeLimits`].
    #[inline]
    #[must_use]
    pub const fn runtime_limits(&self) -> RuntimeLimits {
        self.vm.runtime_limits
    }

    /// Set the [`RuntimeLimits`].
    #[inline]
    pub fn set_runtime_limits(&mut self, runtime_limits: RuntimeLimits) {
        self.vm.runtime_limits = runtime_limits;
    }

    /// Get a mutable reference to the [`RuntimeLimits`].
    #[inline]
    pub fn runtime_limits_mut(&mut self) -> &mut RuntimeLimits {
        &mut self.vm.runtime_limits
    }

    /// Returns `true` if this context can be suspended by an `Atomics.wait` call.
    #[inline]
    #[must_use]
    pub fn can_block(&self) -> bool {
        self.can_block
    }

    /// Gets a mutable reference to the inner [`HostDefined`] field.
    #[inline]
    pub fn host_defined_mut(&mut self) -> &mut HostDefined<dyn Any> {
        &mut self.data
    }

    /// Insert a type into the context-specific [`HostDefined`] field.
    #[inline]
    pub fn insert_data<T: Any>(&mut self, value: T) -> Option<Box<T>> {
        self.data.insert(value)
    }

    /// Check if the context-specific [`HostDefined`] has type T.
    #[inline]
    #[must_use]
    pub fn has_data<T: Any>(&self) -> bool {
        self.data.has::<T>()
    }

    /// Remove type T from the context-specific [`HostDefined`], if it exists.
    #[inline]
    pub fn remove_data<T: Any>(&mut self) -> Option<Box<T>> {
        self.data.remove::<T>()
    }

    /// Get type T from the context-specific [`HostDefined`], if it exists.
    #[inline]
    #[must_use]
    pub fn get_data<T: Any>(&self) -> Option<&T> {
        self.data.get::<T>()
    }
}

// ==== Private API ====

impl Context {
    /// Gets the current job executor.
    pub(crate) fn job_executor(&self) -> Rc<dyn JobExecutor> {
        self.job_executor.clone()
    }

    /// Gets the current module loader.
    pub(crate) fn module_loader(&self) -> Rc<dyn DynModuleLoader> {
        self.module_loader.clone()
    }

    /// Swaps the currently active realm with `realm`.
    pub(crate) fn swap_realm(&mut self, realm: &mut Realm) {
        self.vm.frame_mut().swap_realm(realm);
    }

    /// Increment and get the parser identifier.
    pub(crate) fn next_parser_identifier(&mut self) -> u32 {
        self.parser_identifier += 1;
        self.parser_identifier
    }

    /// `CanDeclareGlobalFunction ( N )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-candeclareglobalfunction
    pub(crate) fn can_declare_global_function(&mut self, name: &JsString) -> JsResult<bool> {
        // 1. Let ObjRec be envRec.[[ObjectRecord]].
        // 2. Let globalObject be ObjRec.[[BindingObject]].
        let global_object = self.realm().global_object().clone();

        // 3. Let existingProp be ? globalObject.[[GetOwnProperty]](N).
        let name = name.clone().into();
        let existing_prop = global_object.__get_own_property__(&name, &mut self.into())?;

        // 4. If existingProp is undefined, return ? IsExtensible(globalObject).
        let Some(existing_prop) = existing_prop else {
            return global_object.is_extensible(self);
        };

        // 5. If existingProp.[[Configurable]] is true, return true.
        if existing_prop.configurable() == Some(true) {
            return Ok(true);
        }

        // 6. If IsDataDescriptor(existingProp) is true and existingProp has attribute values { [[Writable]]: true, [[Enumerable]]: true }, return true.
        if existing_prop.is_data_descriptor()
            && existing_prop.writable() == Some(true)
            && existing_prop.enumerable() == Some(true)
        {
            return Ok(true);
        }

        // 7. Return false.
        Ok(false)
    }

    /// `CanDeclareGlobalVar ( N )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-candeclareglobalvar
    pub(crate) fn can_declare_global_var(&mut self, name: &JsString) -> JsResult<bool> {
        // 1. Let ObjRec be envRec.[[ObjectRecord]].
        // 2. Let globalObject be ObjRec.[[BindingObject]].
        let global_object = self.realm().global_object().clone();

        // 3. Let hasProperty be ? HasOwnProperty(globalObject, N).
        let has_property = global_object.has_own_property(name.clone(), self)?;

        // 4. If hasProperty is true, return true.
        if has_property {
            return Ok(true);
        }

        // 5. Return ? IsExtensible(globalObject).
        global_object.is_extensible(self)
    }

    /// `CreateGlobalVarBinding ( N, D )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-createglobalvarbinding
    pub(crate) fn create_global_var_binding(
        &mut self,
        name: JsString,
        configurable: bool,
    ) -> JsResult<()> {
        // 1. Let ObjRec be envRec.[[ObjectRecord]].
        // 2. Let globalObject be ObjRec.[[BindingObject]].
        let global_object = self.realm().global_object().clone();

        // 3. Let hasProperty be ? HasOwnProperty(globalObject, N).
        let has_property = global_object.has_own_property(name.clone(), self)?;

        // 4. Let extensible be ? IsExtensible(globalObject).
        let extensible = global_object.is_extensible(self)?;

        // 5. If hasProperty is false and extensible is true, then
        if !has_property && extensible {
            // a. Perform ? ObjRec.CreateMutableBinding(N, D).
            // b. Perform ? ObjRec.InitializeBinding(N, undefined).
            global_object.define_property_or_throw(
                name,
                PropertyDescriptor::builder()
                    .value(JsValue::undefined())
                    .writable(true)
                    .enumerable(true)
                    .configurable(configurable)
                    .build(),
                self,
            )?;
        }

        // 6. If envRec.[[VarNames]] does not contain N, then
        //     a. Append N to envRec.[[VarNames]].
        // 7. Return unused.
        Ok(())
    }

    /// `CreateGlobalFunctionBinding ( N, V, D )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-createglobalfunctionbinding
    pub(crate) fn create_global_function_binding(
        &mut self,
        name: JsString,
        function: JsObject,
        configurable: bool,
    ) -> JsResult<()> {
        // 1. Let ObjRec be envRec.[[ObjectRecord]].
        // 2. Let globalObject be ObjRec.[[BindingObject]].
        let global_object = self.realm().global_object().clone();

        // 3. Let existingProp be ? globalObject.[[GetOwnProperty]](N).
        let existing_prop =
            global_object.__get_own_property__(&name.clone().into(), &mut self.into())?;

        // 4. If existingProp is undefined or existingProp.[[Configurable]] is true, then
        let desc = if existing_prop.is_none()
            || existing_prop.and_then(|p| p.configurable()) == Some(true)
        {
            // a. Let desc be the PropertyDescriptor { [[Value]]: V, [[Writable]]: true, [[Enumerable]]: true, [[Configurable]]: D }.
            PropertyDescriptor::builder()
                .value(function.clone())
                .writable(true)
                .enumerable(true)
                .configurable(configurable)
                .build()
        }
        // 5. Else,
        else {
            // a. Let desc be the PropertyDescriptor { [[Value]]: V }.
            PropertyDescriptor::builder()
                .value(function.clone())
                .build()
        };

        // 6. Perform ? DefinePropertyOrThrow(globalObject, N, desc).
        global_object.define_property_or_throw(name.clone(), desc, self)?;

        // 7. Perform ? Set(globalObject, N, V, false).
        global_object.set(name, function, false, self)?;

        // 8. If envRec.[[VarNames]] does not contain N, then
        //     a. Append N to envRec.[[VarNames]].
        // 9. Return unused.
        Ok(())
    }

    /// `HasRestrictedGlobalProperty ( N )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-hasrestrictedglobalproperty
    pub(crate) fn has_restricted_global_property(&mut self, name: &JsString) -> JsResult<bool> {
        // 1. Let ObjRec be envRec.[[ObjectRecord]].
        // 2. Let globalObject be ObjRec.[[BindingObject]].
        let global_object = self.realm().global_object().clone();

        // 3. Let existingProp be ? globalObject.[[GetOwnProperty]](N).
        let name = name.clone().into();
        let existing_prop = global_object.__get_own_property__(&name, &mut self.into())?;

        // 4. If existingProp is undefined, return false.
        let Some(existing_prop) = existing_prop else {
            return Ok(false);
        };

        // 5. If existingProp.[[Configurable]] is true, return false.
        if existing_prop.configurable() == Some(true) {
            return Ok(false);
        }

        // 6. Return true.
        Ok(true)
    }

    /// Returns `true` if this context is in strict mode.
    pub(crate) const fn is_strict(&self) -> bool {
        self.strict
    }

    /// `9.4.1 GetActiveScriptOrModule ( )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-getactivescriptormodule
    #[must_use]
    pub fn get_active_script_or_module(&self) -> Option<ActiveRunnable> {
        // 1. If the execution context stack is empty, return null.
        // 2. Let ec be the topmost execution context on the execution context stack whose ScriptOrModule component is not null.
        // 3. If no such execution context exists, return null. Otherwise, return ec's ScriptOrModule.
        if let Some(active_runnable) = self.vm.frame().active_runnable() {
            return Some(active_runnable);
        }

        self.vm
            .frames
            .iter()
            .rev()
            .find_map(CallFrame::active_runnable)
    }

    /// Get `active function object`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#active-function-object
    pub(crate) fn active_function_object(&self) -> Option<JsObject> {
        if let Some(function) = self.vm.shadow_stack.active_native_function() {
            return Some(function.clone());
        }

        self.vm.stack.get_function(self.vm.frame())
    }

    /// Creates all globals required to evaluate `codeblock`.
    ///
    /// This is the common path of the instantiations:
    /// - `EvalDeclarationInstantiation ( body, varEnv, lexEnv, privateEnv, strict )`
    /// - `GlobalDeclarationInstantiation ( script, env )`
    fn create_globals(
        &mut self,
        codeblock: &CodeBlock,
        configurable_globals: bool,
    ) -> JsResult<()> {
        // 8. For each element d of varDeclarations, in reverse List order, do
        //    a. If d is not either a VariableDeclaration, a ForBinding, or a BindingIdentifier, then
        //       i. Assert: d is either a FunctionDeclaration, a GeneratorDeclaration, an AsyncFunctionDeclaration, or an AsyncGeneratorDeclaration.
        //       ii. NOTE: If there are multiple function declarations for the same name, the last declaration is used.
        //       iii. Let fn be the sole element of the BoundNames of d.
        for fun in codeblock.global_fns.iter().rev() {
            // ...
            // 1. Let fnDefinable be ? env.CanDeclareGlobalFunction(fn).
            // 2. If fnDefinable is false, throw a TypeError exception.
            let name = codeblock.constant_string(fun.name_index as usize);
            if !self.can_declare_global_function(&name)? {
                return Err(js_error!(TypeError: "cannot declare global function"));
            }
        }

        // 10. For each element d of varDeclarations, do
        for global_var in &codeblock.global_vars {
            // ...
            // a. Let vnDefinable be ? env.CanDeclareGlobalVar(vn).
            // b. If vnDefinable is false, throw a TypeError exception.
            let name = codeblock.constant_string(*global_var as usize);
            if !self.can_declare_global_var(&name)? {
                return Err(js_error!(TypeError: "cannot declare global variable"));
            }
        }

        // 16. For each Parse Node f of functionsToInitialize, do
        for fun in &codeblock.global_fns {
            // ...
            // c. Perform ? env.CreateGlobalFunctionBinding(fn, fo, false).
            let function = create_function_object_fast(
                codeblock.constant_function(fun.function_index as usize),
                self,
            );
            let name = codeblock.constant_string(fun.name_index as usize);
            self.create_global_function_binding(name, function, configurable_globals)?;
        }

        // 17. For each String vn of declaredVarNames, do
        for global_declared_var in &codeblock.global_vars {
            // a. Perform ? env.CreateGlobalVarBinding(vn, false).
            let name = codeblock.constant_string(*global_declared_var as usize);
            self.create_global_var_binding(name, configurable_globals)?;
        }

        Ok(())
    }

    /// `GlobalDeclarationInstantiation ( script, env )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-globaldeclarationinstantiation
    pub(crate) fn global_declaration_instantiation(
        &mut self,
        codeblock: &CodeBlock,
    ) -> JsResult<()> {
        // 3. For each element name of lexNames, do
        for global_lex in &codeblock.global_lexs {
            // c. Let hasRestrictedGlobal be ? env.HasRestrictedGlobalProperty(name).
            // d. If hasRestrictedGlobal is true, throw a SyntaxError exception.
            let name = codeblock.constant_string(*global_lex as usize);
            if self.has_restricted_global_property(&name)? {
                return Err(
                    js_error!(SyntaxError: "cannot redefine non-configurable global property"),
                );
            }
        }

        self.create_globals(codeblock, false)?;

        let had_script = self.realm().mark_script_evaluated();
        if had_script && !codeblock.global_lexs.is_empty() {
            let realm = self.realm().clone();
            realm.set_has_late_global_lex();

            let invalidate = |context: &Self| {
                realm.environment().poison();
                for frame in &context.vm.frames {
                    if *frame.realm == realm {
                        frame.environments.poison_all();
                    }
                }
            };
            // Invalidate before HasProperty can re-enter JS. A deleted property
            // can be restored with the same shape and value after shadowing.
            #[cfg(feature = "jit")]
            if codeblock.global_lexs.iter().any(|index| {
                realm.jit_depends_on_global(&codeblock.constant_string(*index as usize))
            }) {
                invalidate(self);
            }

            let global = realm.global_object();
            for global_lex in &codeblock.global_lexs {
                // Ask the objects themselves: an exotic object on the global's
                // prototype chain, such as a browser's named properties object,
                // is no reason to poison the realm for a name it lacks.
                let name = codeblock.constant_string(*global_lex as usize);
                if global.has_property(PropertyKey::from(name), self)? {
                    invalidate(self);
                    break;
                }
            }
        }

        Ok(())
    }

    /// `EvalDeclarationInstantiation ( body, varEnv, lexEnv, privateEnv, strict )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-evaldeclarationinstantiation
    pub(crate) fn eval_declaration_instantiation(&mut self, codeblock: &CodeBlock) -> JsResult<()> {
        self.create_globals(codeblock, true)
    }
}

impl Context {
    /// Creates a `ContextCleanupGuard` that executes some cleanup after being dropped.
    pub(crate) fn guard<F>(&mut self, cleanup: F) -> ContextCleanupGuard<'_, F>
    where
        F: FnOnce(&mut Context) + 'static,
    {
        ContextCleanupGuard::new(self, cleanup)
    }

    /// Get the Intl data provider.
    #[cfg(feature = "intl")]
    pub(crate) const fn intl_provider(&self) -> &icu::IntlProvider {
        &self.intl_provider
    }

    /// Get the Time Zone Provider
    #[cfg(any(feature = "temporal", feature = "intl"))]
    pub(crate) fn timezone_provider(&self) -> &dyn TimeZoneProvider {
        self.timezone_provider.as_ref()
    }
}

/// Builder for the [`Context`] type.
///
/// This builder allows custom initialization of the [`Interner`] within
/// the context.
#[derive(Default)]
pub struct ContextBuilder {
    interner: Option<Interner>,
    host_hooks: Option<Rc<dyn HostHooks>>,
    clock: Option<Rc<dyn Clock>>,
    job_executor: Option<Rc<dyn JobExecutor>>,
    module_loader: Option<Rc<dyn DynModuleLoader>>,
    can_block: bool,
    #[cfg(feature = "jit")]
    jit: Option<bool>,
    #[cfg(feature = "intl")]
    icu: Option<icu::IntlProvider>,
    #[cfg(any(feature = "temporal", feature = "intl"))]
    timezone_provider: Option<Box<dyn TimeZoneProvider>>,
    instruction_budget: Option<usize>,
}

impl std::fmt::Debug for ContextBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        #[derive(Clone, Copy, Debug)]
        struct JobExecutor;
        #[derive(Clone, Copy, Debug)]
        struct HostHooks;
        #[derive(Clone, Copy, Debug)]
        struct Clock;
        #[derive(Clone, Copy, Debug)]
        struct ModuleLoader;

        let mut out = f.debug_struct("ContextBuilder");

        out.field("interner", &self.interner)
            .field("host_hooks", &self.host_hooks.as_ref().map(|_| HostHooks))
            .field("clock", &self.clock.as_ref().map(|_| Clock))
            .field(
                "job_executor",
                &self.job_executor.as_ref().map(|_| JobExecutor),
            )
            .field(
                "module_loader",
                &self.module_loader.as_ref().map(|_| ModuleLoader),
            )
            .field("can_block", &self.can_block);

        #[cfg(feature = "jit")]
        out.field("jit", &self.jit.unwrap_or(true));

        #[cfg(feature = "intl")]
        out.field("icu", &self.icu);

        #[cfg(feature = "temporal")]
        out.field(
            "timezone_provider",
            &self.timezone_provider.as_ref().map(|_| "TimeZoneProvider"),
        );

        out.field("instruction_budget", &self.instruction_budget);

        out.finish()
    }
}

impl ContextBuilder {
    /// Creates a new [`ContextBuilder`] with a default empty [`Interner`]
    /// and a default `BoaProvider` if the `intl` feature is enabled.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Initializes the context [`Interner`] to the provided interner.
    ///
    /// This is useful when you want to initialize an [`Interner`] with
    /// a collection of words before parsing.
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn interner(mut self, interner: Interner) -> Self {
        self.interner = Some(interner);
        self
    }

    /// Provides a [`BufferProvider`] data provider to the [`Context`].
    ///
    /// This function is only available if the `intl` feature is enabled.
    ///
    /// # Additional considerations
    ///
    /// If the data was generated using `icu_datagen`, make sure that the deduplication strategy is
    /// not set to [`Maximal`]. Otherwise, `icu_datagen` will delete base locales such as "en" from
    /// the list of supported locales if the required data for "en" is the same as "und".
    /// We recommend [`RetainBaseLanguages`] as a nice default, which will only deduplicate locales
    /// if the deduplication target is not "und".
    ///
    /// # Errors
    ///
    /// This returns `Err` if the provided provider doesn't have the required locale information
    /// to construct common tools used through `Intl`. Note that this doesn't
    /// mean that the provider will successfully construct all `Intl` services; that check is made
    /// until the creation of an instance of a service.
    ///
    /// [`Maximal`]: https://docs.rs/icu_datagen/latest/icu_datagen/enum.DeduplicationStrategy.html#variant.Maximal
    /// [`RetainBaseLanguages`]: https://docs.rs/icu_datagen/latest/icu_datagen/enum.DeduplicationStrategy.html#variant.RetainBaseLanguages
    /// [`BufferProvider`]: icu_provider::buf::BufferProvider
    #[cfg(feature = "intl")]
    pub fn icu_buffer_provider<
        T: icu_provider::prelude::DynamicDryDataProvider<icu_provider::prelude::BufferMarker>
            + 'static,
    >(
        mut self,
        provider: T,
    ) -> Result<Self, IcuError> {
        self.icu = Some(icu::IntlProvider::try_new_buffer(provider));
        Ok(self)
    }

    /// Set the [`TimeZoneProvider`] that should be used to source
    /// time zone data.
    ///
    /// ## Default
    ///
    /// If no time zone provider is provided, a compiled time zone provider will be used
    /// which includes the time zone data in the binary. This may increase binary sizes
    /// by up to 200 Kb.
    #[cfg(any(feature = "temporal", feature = "intl"))]
    #[must_use]
    pub fn timezone_provider<T: TimeZoneProvider + 'static>(mut self, provider: T) -> Self {
        self.timezone_provider = Some(Box::new(provider));
        self
    }

    /// Initializes the [`HostHooks`] for the context.
    ///
    /// [`Host Hooks`]: https://tc39.es/ecma262/#sec-host-hooks-summary
    #[must_use]
    pub fn host_hooks<H: HostHooks + 'static>(mut self, host_hooks: Rc<H>) -> Self {
        self.host_hooks = Some(host_hooks);
        self
    }

    /// Initializes the [`Clock`] for the context.
    #[must_use]
    pub fn clock<C: Clock + 'static>(mut self, clock: Rc<C>) -> Self {
        self.clock = Some(clock);
        self
    }

    /// Initializes the [`JobExecutor`] for the context.
    #[must_use]
    pub fn job_executor<Q: JobExecutor + 'static>(mut self, job_executor: Rc<Q>) -> Self {
        self.job_executor = Some(job_executor);
        self
    }

    /// Initializes the [`ModuleLoader`] for the context.
    #[must_use]
    pub fn module_loader<M: ModuleLoader + 'static>(mut self, module_loader: Rc<M>) -> Self {
        self.module_loader = Some(module_loader);
        self
    }

    /// [`AgentCanSuspend ( )`][spec] aka `[[CanBlock]]`
    ///
    /// Defines if this context can be suspended by calls to the [`Atomics.wait`][wait] function.
    ///
    /// # Note
    ///
    /// By the specification, multiple agents cannot share the same thread if any of them has its
    /// `[[CanBlock]]` field set to true. The builder will verify at build time that all contexts on
    /// the current thread fulfill this requisite.
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-agentcansuspend
    /// [wait]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Atomics/wait
    #[must_use]
    pub const fn can_block(mut self, can_block: bool) -> Self {
        self.can_block = can_block;
        self
    }

    /// Selects whether the new context owns a Cranelift JIT backend.
    ///
    /// JIT is enabled by default when Boa is built with the `jit` feature.
    /// Passing `false` constructs an interpreter-only context without
    /// allocating a backend. On unsupported hosts, requesting JIT gracefully
    /// falls back to an interpreter-only context.
    #[cfg(feature = "jit")]
    #[must_use]
    pub const fn jit(mut self, enabled: bool) -> Self {
        self.jit = Some(enabled);
        self
    }

    /// Specifies the initial instruction budget for the [`Context`].
    ///
    /// The default is unlimited. The budget is shared by nested ECMAScript
    /// execution and is not reset automatically between evaluations.
    #[must_use]
    pub const fn instruction_budget(mut self, instruction_budget: usize) -> Self {
        self.instruction_budget = Some(instruction_budget);
        self
    }

    /// Specifies the number of instructions remaining to the [`Context`].
    ///
    /// This is a compatibility alias for [`Self::instruction_budget`] used by
    /// Boa's fuzz targets.
    #[cfg(feature = "fuzz")]
    #[must_use]
    pub const fn instructions_remaining(mut self, instructions_remaining: usize) -> Self {
        self.instruction_budget = Some(instructions_remaining);
        self
    }

    /// Builds a new [`Context`] with the provided parameters, and defaults
    /// all missing parameters to their default values.
    // TODO: try to use a custom error here, since most of the `JsError` APIs
    // require having a `Context` in the first place.
    pub fn build(self) -> JsResult<Context> {
        if self.can_block {
            if CANNOT_BLOCK_COUNTER.get() > 0 {
                return Err(JsNativeError::typ()
                    .with_message(
                        "a context that can block must be the only active context in its current thread",
                    )
                    .into());
            }
        } else {
            CANNOT_BLOCK_COUNTER.set(CANNOT_BLOCK_COUNTER.get() + 1);
        }

        #[cfg(feature = "jit")]
        let jit_enabled = self.jit.unwrap_or(true) && crate::jit::JitBackend::is_supported();

        let root_shape = RootShape::default();

        let host_hooks = self
            .host_hooks
            .unwrap_or_else(|| DEFAULT_HOST_HOOKS.with(Rc::clone));
        let clock = self.clock.unwrap_or_else(|| DEFAULT_CLOCK.with(Rc::clone));
        let realm = Realm::create(host_hooks.as_ref(), &root_shape)?;
        let vm = Vm::new(realm);

        let module_loader: Rc<dyn DynModuleLoader> = self
            .module_loader
            .unwrap_or_else(|| Rc::new(LazyDefaultModuleLoader::new()));

        let job_executor = self
            .job_executor
            .unwrap_or_else(|| Rc::new(SimpleJobExecutor::new()));

        let mut context = Context {
            interner: Rc::new(RefCell::new(self.interner.unwrap_or_default())),
            vm,
            #[cfg(feature = "jit")]
            jit_config: jit_enabled.then(|| Box::new(ContextJitConfig::new())),
            #[cfg(feature = "jit")]
            active_jit_backend_id: 0,
            #[cfg(feature = "jit")]
            active_jit_realm_addr: std::ptr::null(),
            #[cfg(feature = "jit")]
            active_jit_observes_interpreted_sites: false,
            #[cfg(feature = "jit")]
            collects_jit_feedback: jit_enabled,
            strict: false,
            #[cfg(any(feature = "temporal", feature = "intl"))]
            timezone_provider: if let Some(provider) = self.timezone_provider {
                provider
            } else {
                Box::new(ZeroCompiledTzdbProvider::default())
            },
            #[cfg(feature = "intl")]
            intl_provider: if let Some(icu) = self.icu {
                icu
            } else {
                cfg_if::cfg_if! {
                    if #[cfg(feature = "intl_bundled")] {
                        icu::IntlProvider::bundled()
                    } else {
                        return Err(JsNativeError::typ()
                            .with_message("missing Intl provider for context")
                            .into()
                        );
                    }
                }
            }
            .with_host_locale(host_hooks.default_locale()),
            instruction_budget_remaining: self.instruction_budget,
            execution_deadline: None,
            requested_deadline: None,
            interrupt: None,
            execution_deadline_check_countdown: 0,
            #[cfg(feature = "jit")]
            preemption_countdown: crate::vm::JIT_PREEMPTION_IDLE_COUNTDOWN,
            prepaid_instructions: 0,
            native_work_carry: 0,
            regex_steps_left: regress::STEP_CHECK_INTERVAL as isize,
            execution_checkpoints_required: self.instruction_budget.is_some(),
            kept_alive: Vec::new(),
            host_hooks,
            clock,
            job_executor,
            module_loader,
            optimizer_options: OptimizerOptions::OPTIMIZE_ALL,
            lazy_functions: true,
            root_shape,
            constructor_prototypes: std::cell::OnceCell::new(),
            parser_identifier: 0,
            can_block: self.can_block,
            data: HostDefined::default(),
        };

        builtins::set_default_global_bindings(&mut context)?;

        Ok(context)
    }
}

/// A cleanup guard for a [`Context`] that is executed when dropped.
#[derive(Debug)]
pub(crate) struct ContextCleanupGuard<'a, F>
where
    F: FnOnce(&mut Context) + 'static,
{
    context: &'a mut Context,
    cleanup: Option<F>,
}

impl<'a, F> ContextCleanupGuard<'a, F>
where
    F: FnOnce(&mut Context) + 'static,
{
    /// Creates a new `ContextCleanupGuard` from the current context and its cleanup operation.
    pub(crate) fn new(context: &'a mut Context, cleanup: F) -> Self {
        Self {
            context,
            cleanup: Some(cleanup),
        }
    }
}

/// Allocates a globally unique parser identifier for off-thread parsing
/// ([`crate::CompiledScript::parse`], [`crate::ParsedModule::parse`]) in the
/// upper half of the `u32` space so tagged template sites never collide with
/// per-[`Context`] identifiers or across separately parsed files.
pub(crate) fn next_off_thread_parser_identifier() -> u32 {
    static NEXT_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1 << 31);
    NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl<F> std::ops::Deref for ContextCleanupGuard<'_, F>
where
    F: FnOnce(&mut Context) + 'static,
{
    type Target = Context;

    fn deref(&self) -> &Self::Target {
        self.context
    }
}

impl<F> std::ops::DerefMut for ContextCleanupGuard<'_, F>
where
    F: FnOnce(&mut Context) + 'static,
{
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.context
    }
}

impl<F> Drop for ContextCleanupGuard<'_, F>
where
    F: FnOnce(&mut Context) + 'static,
{
    fn drop(&mut self) {
        if let Some(cleanup) = self.cleanup.take() {
            cleanup(self.context);
        }
    }
}

#[cfg(all(test, feature = "jit"))]
mod jit_defaults_tests {
    use super::{Context, ContextBuilder};
    use crate::jit::JitBackend;

    #[test]
    fn contexts_enable_jit_by_default_and_allow_explicit_opt_out() {
        let jit_available = JitBackend::try_new().is_some();
        assert_eq!(Context::default().jit_enabled(), jit_available);
        assert_eq!(
            ContextBuilder::new()
                .jit(true)
                .build()
                .unwrap()
                .jit_enabled(),
            jit_available
        );

        let mut interpreter = ContextBuilder::new().jit(false).build().unwrap();
        assert!(!interpreter.jit_enabled());

        interpreter.enable_jit();
        assert_eq!(interpreter.jit_enabled(), jit_available);
        interpreter.disable_jit();
        assert!(!interpreter.jit_enabled());
    }

    #[test]
    fn unsupported_hosts_remain_in_interpreter_mode() {
        assert!(JitBackend::try_new_with_isa_builder(Err("unsupported architecture")).is_none());
    }
}

#[cfg(test)]
mod native_caller_realm_tests {
    use super::Context;
    use crate::object::FunctionObjectBuilder;
    use crate::property::Attribute;
    use crate::{JsNativeError, JsValue, NativeFunction, Source, js_string};

    #[test]
    fn native_caller_realm_restores_nested_calls_and_errors() {
        let mut context = Context::default();
        let origin = context.realm().clone();
        let destination = context.create_realm().unwrap();
        assert!(context.native_caller_realm().is_none());
        assert!(context.native_entry_caller_realm().is_none());

        let inner = NativeFunction::from_copy_closure_with_captures(
            |_, args, (origin, destination), context| {
                assert_eq!(context.realm(), origin);
                assert_eq!(context.native_caller_realm(), Some(destination));
                assert_eq!(context.native_entry_caller_realm(), Some(origin));
                if args.first().is_some_and(JsValue::to_boolean) {
                    return Err(JsNativeError::typ().with_message("nested failure").into());
                }
                Ok(JsValue::undefined())
            },
            (origin.clone(), destination.clone()),
        )
        .to_js_function(&origin);
        let outer = NativeFunction::from_copy_closure_with_captures(
            |_, _, (origin, destination, inner), context| {
                assert_eq!(context.realm(), destination);
                assert_eq!(context.native_caller_realm(), Some(origin));
                assert_eq!(context.native_entry_caller_realm(), Some(origin));
                let active = context.active_function_object();
                for throws in [false, true] {
                    let result = inner.call(&JsValue::undefined(), &[throws.into()], context);
                    assert_eq!(result.is_err(), throws);
                    assert_eq!(context.realm(), destination);
                    assert_eq!(context.native_caller_realm(), Some(origin));
                    assert_eq!(context.native_entry_caller_realm(), Some(origin));
                    assert_eq!(context.active_function_object(), active);
                }
                Ok(JsValue::undefined())
            },
            (origin.clone(), destination.clone(), inner),
        );
        let outer = FunctionObjectBuilder::new(&destination, outer)
            .constructor(true)
            .build();
        context
            .register_global_property(js_string!("outer"), outer, Attribute::all())
            .unwrap();
        context
            .eval(Source::from_bytes("outer(); new outer();"))
            .unwrap();
        let failing = NativeFunction::from_copy_closure_with_captures(
            |_, _, (origin, destination), context| {
                assert_eq!(context.realm(), destination);
                assert_eq!(context.native_caller_realm(), Some(origin));
                assert_eq!(context.native_entry_caller_realm(), Some(origin));
                Err(JsNativeError::typ().with_message("outer failure").into())
            },
            (origin.clone(), destination.clone()),
        );
        let failing = FunctionObjectBuilder::new(&destination, failing)
            .constructor(true)
            .build();
        context
            .register_global_property(js_string!("failing"), failing, Attribute::all())
            .unwrap();
        context
            .eval(Source::from_bytes(
                "try { failing(); } catch {} try { new failing(); } catch {}",
            ))
            .unwrap();
        assert_eq!(context.realm(), &origin);
        assert!(context.native_caller_realm().is_none());
        assert!(context.native_entry_caller_realm().is_none());
        assert!(!context.vm.shadow_stack.runs_native_function());
    }
}
