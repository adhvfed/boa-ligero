//! Boa's implementation of ECMAScript's Scripts.
//!
//! This module contains the [`Script`] type, which represents a [**Script Record**][script].
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!
//! [spec]: https://tc39.es/ecma262/#sec-scripts
//! [script]: https://tc39.es/ecma262/#sec-script-records

use std::path::{Path, PathBuf};

use rustc_hash::FxHashMap;

use boa_ast::scope::Scope;
use boa_gc::{Finalize, Gc, GcRefCell, Trace};
use boa_parser::{Parser, Source, source::ReadChar};

use crate::{
    Context, HostDefined, JsResult, JsString, JsValue, Module, SpannedSourceText,
    bytecompiler::{ByteCompiler, global_declaration_instantiation_context},
    environments::EnvironmentStack,
    js_string,
    optimizer::{Optimizer, OptimizerOptions},
    realm::Realm,
    spanned_source_text::SourceText,
    vm::{ActiveRunnable, CallFrame, CallFrameFlags, CodeBlock},
};

pub use crate::compiled_script::CompiledScript;

/// ECMAScript's [**Script Record**][spec].
///
/// [spec]: https://tc39.es/ecma262/#sec-script-records
#[derive(Clone, Trace, Finalize)]
// SAFETY: `Script` has an empty finalizer and its `Gc<Inner>` field manages its own drop.
#[boa_gc(unsafe_no_drop)]
#[repr(transparent)]
pub struct Script {
    inner: Gc<Inner>,
}

impl std::fmt::Debug for Script {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Script")
            .field("realm", &self.inner.realm.addr())
            .field("phase", &self.inner.phase.borrow())
            .field("loaded_modules", &self.inner.loaded_modules)
            .finish()
    }
}

#[derive(Trace, Debug, Finalize)]
enum ScriptPhase {
    /// The syntax tree, and the optimizations that its functions apply when
    /// they compile on their first call.
    Ast(
        #[unsafe_ignore_trace] boa_ast::Script,
        #[unsafe_ignore_trace] OptimizerOptions,
    ),
    Codeblock(Gc<CodeBlock>),
}

#[derive(Trace, Finalize)]
struct Inner {
    realm: Realm,
    phase: GcRefCell<ScriptPhase>,
    source_text: SourceText,
    loaded_modules: GcRefCell<FxHashMap<JsString, Module>>,
    host_defined: HostDefined,
    path: Option<PathBuf>,
    shareable: bool,
}

impl Script {
    /// Creates a shareable [`Script`] directly from a pre-compiled [`CodeBlock`].
    pub(crate) fn from_compiled_codeblock(
        code: Gc<CodeBlock>,
        realm: Realm,
        source_text: SourceText,
        path: Option<PathBuf>,
    ) -> Self {
        Self {
            inner: Gc::new(Inner {
                realm,
                phase: GcRefCell::new(ScriptPhase::Codeblock(code)),
                source_text,
                loaded_modules: GcRefCell::default(),
                host_defined: HostDefined::default(),
                path,
                shareable: true,
            }),
        }
    }

    /// Consumes this `Script` and returns its aligned raw `GcBox` pointer address.
    #[inline]
    pub(crate) fn into_raw_addr(self) -> usize {
        const { assert!(align_of::<Inner>() >= 2) };
        let addr = Gc::into_raw(self.inner).as_ptr() as usize;
        debug_assert_eq!(addr & 1, 0);
        addr
    }

    /// Returns the raw `GcBox` pointer address of this `Script` without consuming it.
    #[cfg(any(
        not(feature = "trace"),
        all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        )
    ))]
    #[inline]
    pub(crate) fn raw_addr(&self) -> usize {
        // SAFETY: Both `Script` and `Gc<Inner>` are `#[repr(transparent)]` over `NonNull<GcBox<Inner>>`.
        let raw: usize = unsafe { std::ptr::read(std::ptr::from_ref(self).cast::<usize>()) };
        debug_assert_eq!(raw & 1, 0);
        raw
    }

    /// Reconstructs a `Script` from an address produced by [`Self::into_raw_addr`].
    ///
    /// # Safety
    ///
    /// `addr` must be a valid non-null address previously returned by [`Self::into_raw_addr`]
    /// or [`Self::raw_addr`] whose `GcBox` is still alive.
    #[inline]
    pub(crate) unsafe fn from_raw_addr(addr: usize) -> Self {
        debug_assert!(addr != 0 && addr & 1 == 0);
        // SAFETY: Caller guarantees `addr` is a valid `NonNull<GcBox<Inner>>` address.
        let ptr = unsafe { std::ptr::NonNull::new_unchecked(addr as *mut _) };
        Self {
            inner: unsafe { Gc::from_raw(ptr) },
        }
    }

    /// Borrows a `Script` from a raw address without affecting its refcount.
    ///
    /// # Safety
    ///
    /// `addr` must be a valid non-null address of a live `Script` `GcBox`.
    #[inline]
    pub(crate) unsafe fn with_raw_ref<R>(addr: usize, f: impl FnOnce(&Self) -> R) -> R {
        // SAFETY: `ManuallyDrop` ensures the reconstructed handle is never dropped.
        let script = std::mem::ManuallyDrop::new(unsafe { Self::from_raw_addr(addr) });
        f(&script)
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn same_record(&self, other: &Self) -> bool {
        Gc::ptr_eq(&self.inner, &other.inner)
    }

    /// Gets the realm of this script.
    #[must_use]
    pub fn realm(&self) -> &Realm {
        &self.inner.realm
    }

    /// Returns the [`ECMAScript specification`][spec] defined [`\[\[HostDefined\]\]`][`HostDefined`] field of the [`Module`].
    ///
    /// [spec]: https://tc39.es/ecma262/#script-record
    #[must_use]
    pub fn host_defined(&self) -> &HostDefined {
        &self.inner.host_defined
    }

    /// Gets the loaded modules of this script.
    pub(crate) fn loaded_modules(&self) -> &GcRefCell<FxHashMap<JsString, Module>> {
        &self.inner.loaded_modules
    }

    /// Abstract operation [`ParseScript ( sourceText, realm, hostDefined )`][spec].
    ///
    /// Parses the provided `src` as an ECMAScript script, returning an error if parsing fails.
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-parse-script
    pub fn parse<R: ReadChar>(
        src: Source<'_, R>,
        realm: Option<Realm>,
        context: &mut Context,
    ) -> JsResult<Self> {
        let path = src.path().map(Path::to_path_buf);
        let scope = context.realm().scope().clone();
        let (code, lazy_optimizations, source_text) = parse_script(src, &scope, context)?;

        Ok(Self {
            inner: Gc::new(Inner {
                realm: realm.unwrap_or_else(|| context.realm().clone()),
                phase: GcRefCell::new(ScriptPhase::Ast(code, lazy_optimizations)),
                source_text,
                loaded_modules: GcRefCell::default(),
                host_defined: HostDefined::default(),
                path,
                shareable: false,
            }),
        })
    }

    /// Parses and compiles a script whose compiled code can run in any realm
    /// of this context, see [`Script::with_realm`].
    ///
    /// The script is parsed against a new, empty global scope instead of the
    /// scope of a realm, so a name the script does not declare is looked up
    /// on the global object of the realm that runs it. A script that declares
    /// a global binding is refused, because compiled code would reach that
    /// binding by its slot in one realm's global environment.
    ///
    /// The returned script runs in the current realm.
    ///
    /// # Errors
    ///
    /// Returns a `SyntaxError` if the source does not parse, and an error if
    /// the script declares a `var`, `let`, `const`, `class` or function at its
    /// top level.
    pub fn parse_shareable<R: ReadChar>(
        src: Source<'_, R>,
        context: &mut Context,
    ) -> JsResult<Self> {
        let path = src.path().map(Path::to_path_buf);
        let scope = Scope::new_global();
        let (code, lazy_optimizations, source_text) = parse_script(src, &scope, context)?;
        let statements = code.statements();
        if !boa_ast::operations::lexically_declared_names(statements).is_empty()
            || !boa_ast::operations::var_declared_names(statements).is_empty()
            || !boa_ast::operations::annex_b_function_declarations_names(statements).is_empty()
        {
            return Err(crate::JsNativeError::typ()
                .with_message("a shareable script cannot declare global bindings")
                .into());
        }
        let code = compile_script(
            &code,
            lazy_optimizations,
            &scope,
            source_text.clone(),
            path.as_deref(),
            context,
        )?;
        Ok(Self {
            inner: Gc::new(Inner {
                realm: context.realm().clone(),
                phase: GcRefCell::new(ScriptPhase::Codeblock(code)),
                source_text,
                loaded_modules: GcRefCell::default(),
                host_defined: HostDefined::default(),
                path,
                shareable: true,
            }),
        })
    }

    /// Returns a script that runs the compiled code of this script in `realm`.
    ///
    /// Functions and objects that the returned script creates belong to
    /// `realm`. Both scripts share one code block, so a nested function that
    /// one realm compiles on its first call is compiled for every realm. The
    /// returned script has its own loaded modules and host defined field.
    ///
    /// # Errors
    ///
    /// Returns an error unless this script came from [`Script::parse_shareable`].
    pub fn with_realm(&self, realm: Realm) -> JsResult<Self> {
        if !self.inner.shareable {
            return Err(crate::JsNativeError::typ()
                .with_message("only a script from Script::parse_shareable can run in another realm")
                .into());
        }
        let phase = match &*self.inner.phase.borrow() {
            ScriptPhase::Codeblock(code) => ScriptPhase::Codeblock(code.clone()),
            ScriptPhase::Ast(..) => {
                unreachable!("a shareable script is compiled when it is parsed")
            }
        };
        Ok(Self {
            inner: Gc::new(Inner {
                realm,
                phase: GcRefCell::new(phase),
                source_text: self.inner.source_text.clone(),
                loaded_modules: GcRefCell::default(),
                host_defined: HostDefined::default(),
                path: self.inner.path.clone(),
                shareable: true,
            }),
        })
    }

    /// Compiles the codeblock of this script.
    ///
    /// This is a no-op if this has been called previously.
    pub fn codeblock(&self, context: &mut Context) -> JsResult<Gc<CodeBlock>> {
        let cb = {
            let mut phase = self.inner.phase.borrow_mut();
            let (source, lazy_optimizations) = match &mut *phase {
                ScriptPhase::Codeblock(codeblock) => return Ok(codeblock.clone()),
                ScriptPhase::Ast(source, lazy_optimizations) => (source, lazy_optimizations),
            };
            // Functions stopped compiling lazily after the script was parsed,
            // so the functions that the optimizer left out compile now.
            if !context.lazy_functions() && !lazy_optimizations.is_empty() {
                let interner = context.shared_interner();
                let mut interner = interner.borrow_mut();
                Optimizer::new(*lazy_optimizations, &mut interner, context)
                    .apply(source.statements_mut());
                *lazy_optimizations = OptimizerOptions::empty();
            }
            compile_script(
                source,
                *lazy_optimizations,
                self.inner.realm.scope(),
                self.get_source(),
                self.path(),
                context,
            )?
        };

        *self.inner.phase.borrow_mut() = ScriptPhase::Codeblock(cb.clone());

        Ok(cb)
    }

    /// Evaluates this script and returns its result.
    ///
    /// Note that this won't run any scheduled promise jobs; you need to call [`Context::run_jobs`]
    /// on the context or [`JobExecutor::run_jobs`] on the provided queue to run them.
    ///
    /// [`JobExecutor::run_jobs`]: crate::job::JobExecutor::run_jobs
    pub fn evaluate(&self, context: &mut Context) -> JsResult<JsValue> {
        context.check_runtime_limits()?;
        self.prepare_run(context)?;
        let record = context.run_counted();

        context.vm.pop_frame();

        record.consume()
    }

    /// Like [`Script::evaluate`], but runs the script through the experimental
    /// Cranelift JIT tier (`jit` feature). Native baseline lowering is used
    /// when the code block is eligible; the complete shim/interpreter path
    /// remains the fallback, so the result is identical to [`Script::evaluate`].
    #[cfg(feature = "jit")]
    pub fn evaluate_jit(
        &self,
        context: &mut Context,
        backend: &mut crate::jit::JitBackend,
    ) -> JsResult<JsValue> {
        self.prepare_run(context)?;
        let code = self.codeblock(context)?;
        let record = backend.run_codeblock(&code, context);

        context.vm.pop_frame();

        record.consume()
    }

    /// Evaluates this script and returns its result, periodically yielding to the executor
    /// in order to avoid blocking the current thread.
    ///
    /// This uses an implementation defined amount of "clock cycles" that need to pass before
    /// execution is suspended. See [`Script::evaluate_async_with_budget`] if you want to also
    /// customize this parameter.
    #[allow(clippy::future_not_send)]
    pub async fn evaluate_async(&self, context: &mut Context) -> JsResult<JsValue> {
        self.evaluate_async_with_budget(context, 256).await
    }

    /// Evaluates this script and returns its result, yielding to the executor each time `budget`
    /// number of "clock cycles" pass.
    ///
    /// Note that "clock cycle" is in quotation marks because we can't determine exactly how many
    /// CPU clock cycles a VM instruction will take, but all instructions have a "cost" associated
    /// with them that depends on their individual complexity. We'd recommend benchmarking with
    /// different budget sizes in order to find the ideal yielding time for your application.
    #[allow(clippy::future_not_send)]
    pub async fn evaluate_async_with_budget(
        &self,
        context: &mut Context,
        budget: u32,
    ) -> JsResult<JsValue> {
        self.prepare_run(context)?;

        let record = context.run_async_with_budget(budget).await;

        context.vm.pop_frame();

        record.consume()
    }

    fn prepare_run(&self, context: &mut Context) -> JsResult<()> {
        let codeblock = self.codeblock(context)?;

        let global_env = EnvironmentStack::new();
        // The `this` of global code is the global `this` of the realm, also in strict code.
        let this = self.inner.realm.global_this().clone().into();
        context.vm.push_frame_with_stack(
            CallFrame::new(
                codeblock.clone(),
                Some(ActiveRunnable::Script(self.clone())),
                global_env,
                self.inner.realm.clone(),
            )
            .with_env_fp(0)
            .with_flags(CallFrameFlags::EXIT_EARLY),
            this,
            JsValue::null(),
        );

        self.realm().resize_global_env();

        context
            .global_declaration_instantiation(&codeblock)
            .inspect_err(|_| {
                context.vm.pop_frame();
            })?;

        Ok(())
    }

    pub(super) fn path(&self) -> Option<&Path> {
        self.inner.path.as_deref()
    }

    pub(super) fn get_source(&self) -> SourceText {
        self.inner.source_text.clone()
    }
}

/// Parses `src` against `scope` and applies the context's optimizer.
///
/// Also returns the optimizations that the functions left out by the
/// optimizer apply when they compile, see [`Context::optimize_script`].
fn parse_script<R: ReadChar>(
    src: Source<'_, R>,
    scope: &Scope,
    context: &mut Context,
) -> JsResult<(boa_ast::Script, OptimizerOptions, SourceText)> {
    let mut parser = Parser::new(src);
    parser.set_identifier(context.next_parser_identifier());
    if context.is_strict() {
        parser.set_strict();
    }
    let (mut code, source) = parser.parse_script_with_source(scope, &mut context.interner_mut())?;
    let lazy_optimizations = context.optimize_script(code.statements_mut());
    Ok((code, lazy_optimizations, SourceText::new(source)))
}

/// Compiles the top level of `source`, whose global scope is `scope`.
fn compile_script(
    source: &boa_ast::Script,
    lazy_optimizations: OptimizerOptions,
    scope: &Scope,
    source_text: SourceText,
    path: Option<&Path>,
    context: &mut Context,
) -> JsResult<Gc<CodeBlock>> {
    let mut annex_b_function_names = Vec::new();

    global_declaration_instantiation_context(&mut annex_b_function_names, source, scope, context)?;

    let spanned_source_text = SpannedSourceText::new_source_only(source_text);
    let lazy_functions = context.lazy_functions().then(|| context.shared_interner());
    let interner = context.interner();

    let mut compiler = ByteCompiler::new(
        js_string!("<main>"),
        source.strict(),
        false,
        scope.clone(),
        scope.clone(),
        false,
        false,
        &interner,
        false,
        spanned_source_text,
        path.map(Path::to_owned).into(),
    );

    #[cfg(feature = "annex-b")]
    {
        compiler.annex_b_function_names = annex_b_function_names;
    }
    compiler.lazy_functions = lazy_functions;
    compiler.lazy_optimizations = lazy_optimizations;

    compiler.global_declaration_instantiation(source);
    compiler.compile_statement_list(source.statements(), true, false);

    Ok(Gc::new(compiler.finish()))
}
