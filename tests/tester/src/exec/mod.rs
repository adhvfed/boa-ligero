//! Execution module for the test runner.

use boa_runtime::test262 as js262;

use crate::{
    ExecutionOptions, Harness, Outcome, Phase, SpecEdition, Statistics, SuiteResult, Test,
    TestFlags, TestOutcomeResult, TestResult, TestSuite, VersionedStats, read::ErrorType,
};
use boa_engine::{
    Context, JsArgs, JsError, JsNativeErrorKind, JsResult, JsValue, Source,
    builtins::promise::PromiseState,
    js_str, js_string,
    module::{Module, SimpleModuleLoader, SyntheticModuleInitializer},
    native_function::NativeFunction,
    object::FunctionObjectBuilder,
    parser::source::ReadChar,
    property::Attribute,
    script::Script,
};
use colored::Colorize;
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use std::{cell::RefCell, eprintln, path::Path, rc::Rc};

use js262::WorkerHandles;

impl TestSuite {
    /// Runs the test suite.
    pub(crate) fn run(
        &self,
        harness: &Harness,
        verbose: u8,
        parallel: bool,
        max_edition: SpecEdition,
        execution_options: ExecutionOptions,
    ) -> SuiteResult {
        if verbose != 0 {
            println!("Suite {}:", self.path.display());
        }

        let suites: Vec<_> = if parallel {
            self.suites
                .par_iter()
                .map(|suite| suite.run(harness, verbose, parallel, max_edition, execution_options))
                .collect()
        } else {
            self.suites
                .iter()
                .map(|suite| suite.run(harness, verbose, parallel, max_edition, execution_options))
                .collect()
        };

        let tests: Vec<_> = if parallel {
            self.tests
                .par_iter()
                .filter(|test| test.edition <= max_edition)
                .map(|test| test.run(harness, verbose, execution_options))
                .collect()
        } else {
            self.tests
                .iter()
                .filter(|test| test.edition <= max_edition)
                .map(|test| test.run(harness, verbose, execution_options))
                .collect()
        };

        let mut features = FxHashSet::default();
        for test_iter in &*self.tests {
            features.extend(test_iter.features.iter().map(ToString::to_string));
        }

        if verbose != 0 {
            println!();
        }

        // Count passed tests and es specs
        let mut versioned_stats = VersionedStats::default();
        let mut es_next = Statistics::default();

        for test in &tests {
            match test.result {
                TestOutcomeResult::Passed => {
                    versioned_stats.apply(test.edition, |stats| {
                        stats.passed += 1;
                    });
                    es_next.passed += 1;
                }
                TestOutcomeResult::Ignored => {
                    versioned_stats.apply(test.edition, |stats| {
                        stats.ignored += 1;
                    });
                    es_next.ignored += 1;
                }
                TestOutcomeResult::Panic => {
                    versioned_stats.apply(test.edition, |stats| {
                        stats.panic += 1;
                    });
                    es_next.panic += 1;
                }
                TestOutcomeResult::Failed => {}
            }
            versioned_stats.apply(test.edition, |stats| {
                stats.total += 1;
            });
            es_next.total += 1;
        }

        // Count total tests
        for suite in &suites {
            versioned_stats += suite.versioned_stats;
            es_next += suite.stats;
            features.extend(suite.features.iter().cloned());
        }

        if verbose != 0 {
            println!(
                "Suite {} results: total: {}, passed: {}, ignored: {}, failed: {} {}, conformance: {:.2}%",
                self.path.display(),
                es_next.total,
                es_next.passed.to_string().green(),
                es_next.ignored.to_string().yellow(),
                (es_next.total - es_next.passed - es_next.ignored)
                    .to_string()
                    .red(),
                if es_next.panic == 0 {
                    String::new()
                } else {
                    format!("({})", format!("{} panics", es_next.panic).red())
                },
                (es_next.passed as f64 / es_next.total as f64) * 100.0
            );
        }
        SuiteResult {
            name: self.name.clone(),
            stats: es_next,
            versioned_stats,
            suites,
            tests,
            features,
        }
    }
}

impl Test {
    /// Runs the test.
    pub(crate) fn run(
        &self,
        harness: &Harness,
        verbose: u8,
        execution_options: ExecutionOptions,
    ) -> TestResult {
        if self.flags.contains(TestFlags::MODULE) || self.flags.contains(TestFlags::RAW) {
            return self.run_once(harness, false, verbose, execution_options);
        }

        if self
            .flags
            .contains(TestFlags::STRICT | TestFlags::NO_STRICT)
        {
            let r = self.run_once(harness, false, verbose, execution_options);
            if r.result != TestOutcomeResult::Passed {
                return r;
            }
            self.run_once(harness, true, verbose, execution_options)
        } else {
            self.run_once(
                harness,
                self.flags.contains(TestFlags::STRICT),
                verbose,
                execution_options,
            )
        }
    }

    /// Creates the test result from the outcome and message.
    fn create_result<S: Into<Box<str>>>(
        &self,
        outcome: TestOutcomeResult,
        text: S,
        strict: bool,
        verbosity: u8,
    ) -> TestResult {
        let result_text = text.into();

        if verbosity > 1 {
            println!(
                "`{}`{}: {}",
                self.path.display(),
                if strict { " (strict)" } else { "" },
                match outcome {
                    TestOutcomeResult::Passed => "Passed".green(),
                    TestOutcomeResult::Ignored => "Ignored".yellow(),
                    TestOutcomeResult::Failed => "Failed".red(),
                    TestOutcomeResult::Panic => "⚠ Panic ⚠".red(),
                }
            );
        } else {
            let symbol = match outcome {
                TestOutcomeResult::Passed => ".".green(),
                TestOutcomeResult::Ignored => "-".yellow(),
                TestOutcomeResult::Failed | TestOutcomeResult::Panic => "F".red(),
            };

            print!("{symbol}");
        }

        if verbosity > 2 {
            println!(
                "`{}`{}: result text\n{result_text}\n",
                self.path.display(),
                if strict { " (strict)" } else { "" },
            );
        }

        TestResult {
            name: self.name.clone(),
            edition: self.edition,
            result_text,
            result: outcome,
        }
    }

    /// Runs the test once, in strict or non-strict mode
    fn run_once(
        &self,
        harness: &Harness,
        strict: bool,
        verbosity: u8,
        execution_options: ExecutionOptions,
    ) -> TestResult {
        let Ok(source) = Source::from_filepath(&self.path) else {
            return self.create_result(
                TestOutcomeResult::Failed,
                "Could not read test file",
                strict,
                verbosity,
            );
        };

        if self.ignored {
            return self.create_result(TestOutcomeResult::Ignored, "", strict, verbosity);
        }

        if verbosity > 1 {
            println!(
                "`{}`{}: starting",
                self.path.display(),
                if strict { " (strict mode)" } else { "" }
            );
        }

        let result = std::panic::catch_unwind(|| match self.expected_outcome {
            Outcome::Positive => {
                let (ref mut context, async_result, mut handles) =
                    match self.create_context(harness, execution_options) {
                        Ok(r) => r,
                        Err(e) => return (false, e),
                    };

                // TODO: timeout
                let value = if self.is_module() {
                    let module = match parse_module_and_register(source, &self.path, context) {
                        Ok(module) => module,
                        Err(err) => return (false, format!("Uncaught {err}")),
                    };

                    let promise = module.load_link_evaluate(context);

                    if let Err(err) = context.run_jobs() {
                        return (false, format!("Uncaught {err}"));
                    }

                    match promise.state() {
                        PromiseState::Pending => {
                            return (false, "module should have been executed".to_string());
                        }
                        PromiseState::Fulfilled(v) => v,
                        PromiseState::Rejected(err) => {
                            let output = JsError::from_opaque(err.clone())
                                .try_native(context)
                                .map_or_else(
                                    |_| format!("Uncaught {}", err.display()),
                                    |err| {
                                        format!(
                                            "Uncaught {err}{}",
                                            err.cause().map_or_else(String::new, |cause| format!(
                                                "\n  caused by {cause}"
                                            ))
                                        )
                                    },
                                );

                            return (false, output);
                        }
                    }
                } else {
                    context.strict(strict);
                    match context.eval(source) {
                        Ok(v) => v,
                        Err(err) => return (false, format!("Uncaught {err}")),
                    }
                };

                if let Err(err) = context.run_jobs() {
                    return (false, format!("Uncaught {err}"));
                }

                if self.flags.contains(TestFlags::ASYNC)
                    && let Some(message) = async_result.failure()
                {
                    return (false, message);
                }

                for result in handles.join_all() {
                    match result {
                        js262::WorkerResult::Err(msg) => return (false, msg),
                        js262::WorkerResult::Panic(msg) => panic!("Worker thread panicked: {msg}"),
                        js262::WorkerResult::Ok => {}
                    }
                }

                (true, value.display().to_string())
            }
            Outcome::Negative {
                phase: Phase::Parse,
                error_type,
            } => {
                assert_eq!(
                    error_type,
                    ErrorType::SyntaxError,
                    "non-SyntaxError parsing/early error found in {}",
                    self.path.display()
                );

                let context = &mut execution_options
                    .configure(Context::builder())
                    .build()
                    .expect("cannot fail with default global object");
                #[cfg(feature = "jit")]
                execution_options.apply_jit_threshold(context);

                if self.is_module() {
                    match Module::parse(source, None, context) {
                        Ok(_) => (false, "ModuleItemList parsing should fail".to_owned()),
                        Err(e) => (true, format!("Uncaught {e}")),
                    }
                } else {
                    context.strict(strict);
                    match Script::parse(source, None, context) {
                        Ok(_) => (false, "StatementList parsing should fail".to_owned()),
                        Err(e) => (true, format!("Uncaught {e}")),
                    }
                }
            }
            Outcome::Negative {
                phase: Phase::Resolution,
                error_type,
            } => {
                let context = &mut match self.create_context(harness, execution_options) {
                    Ok(r) => r,
                    Err(e) => return (false, e),
                }
                .0;

                let module = match parse_module_and_register(source, &self.path, context) {
                    Ok(module) => module,
                    Err(err) => return (false, format!("Uncaught {err}")),
                };

                let promise = module.load(context);

                if let Err(err) = context.run_jobs() {
                    return (false, format!("Uncaught {err}"));
                }

                match promise.state() {
                    PromiseState::Pending => {
                        return (false, "module didn't try to load".to_string());
                    }
                    PromiseState::Fulfilled(_) => {
                        // Try to link to see if the resolution error shows there.
                    }
                    PromiseState::Rejected(err) => {
                        let err = JsError::from_opaque(err);
                        return (
                            is_error_type(&err, error_type, context),
                            format!("Uncaught {err}"),
                        );
                    }
                }

                if let Err(err) = module.link(context) {
                    (
                        is_error_type(&err, error_type, context),
                        format!("Uncaught {err}"),
                    )
                } else {
                    (false, "module resolution didn't fail".to_string())
                }
            }
            Outcome::Negative {
                phase: Phase::Runtime,
                error_type,
            } => {
                let (ref mut context, _async_result, mut handles) =
                    match self.create_context(harness, execution_options) {
                        Ok(r) => r,
                        Err(e) => return (false, e),
                    };

                let error = if self.is_module() {
                    let module = match parse_module_and_register(source, &self.path, context) {
                        Ok(module) => module,
                        Err(err) => return (false, format!("Uncaught {err}")),
                    };

                    let promise = module.load(context);

                    if let Err(err) = context.run_jobs() {
                        return (false, format!("Uncaught {err}"));
                    }

                    match promise.state() {
                        PromiseState::Pending => {
                            return (false, "module didn't try to load".to_string());
                        }
                        PromiseState::Fulfilled(_) => {}
                        PromiseState::Rejected(err) => {
                            return (false, format!("Uncaught {}", err.display()));
                        }
                    }

                    if let Err(err) = module.link(context) {
                        return (false, format!("Uncaught {err}"));
                    }

                    let promise = match module.evaluate(context) {
                        Ok(p) => p,
                        Err(err) => return (false, format!("Uncaught {err}")),
                    };

                    if let Err(err) = context.run_jobs() {
                        return (false, format!("Uncaught {err}"));
                    }

                    match promise.state() {
                        PromiseState::Pending => {
                            return (false, "module didn't try to evaluate".to_string());
                        }
                        PromiseState::Fulfilled(val) => return (false, val.display().to_string()),
                        PromiseState::Rejected(err) => JsError::from_opaque(err),
                    }
                } else {
                    context.strict(strict);
                    let script = match Script::parse(source, None, context) {
                        Ok(code) => code,
                        Err(e) => return (false, format!("Uncaught {e}")),
                    };

                    match script.evaluate(context) {
                        Ok(_) => return (false, "Script execution should fail".to_owned()),
                        Err(e) => e,
                    }
                };

                for result in handles.join_all() {
                    match result {
                        js262::WorkerResult::Err(msg) => return (false, msg),
                        js262::WorkerResult::Panic(msg) => panic!("Worker thread panicked: {msg}"),
                        js262::WorkerResult::Ok => {}
                    }
                }

                (
                    is_error_type(&error, error_type, context),
                    format!("Uncaught {error}"),
                )
            }
        });

        let (result, result_text) = result.map_or_else(
            |_| {
                eprintln!("last panic was on test \"{}\"", self.path.display());
                (TestOutcomeResult::Panic, String::new())
            },
            |(res, text)| {
                if res {
                    (TestOutcomeResult::Passed, text)
                } else {
                    (TestOutcomeResult::Failed, text)
                }
            },
        );

        self.create_result(result, result_text, strict, verbosity)
    }

    /// Creates the context to run the test.
    fn create_context(
        &self,
        harness: &Harness,
        execution_options: ExecutionOptions,
    ) -> Result<(Context, AsyncResult, WorkerHandles), String> {
        let async_result = AsyncResult::default();
        let handles = WorkerHandles::new();
        let loader = Rc::new(
            SimpleModuleLoader::new(self.path.parent().expect("test should have a parent dir"))
                .expect("test path should be canonicalizable"),
        );
        let mut context = execution_options
            .configure(Context::builder())
            .module_loader(loader.clone())
            .can_block(!self.flags.contains(TestFlags::CAN_BLOCK_IS_FALSE))
            .build()
            .expect("cannot fail with default global object");
        #[cfg(feature = "jit")]
        execution_options.apply_jit_threshold(&mut context);

        context.set_optimizer_options(execution_options.optimizer_options);

        // Register the synthetic test262 `<module source>` module for source-phase-imports tests.
        let module_source_obj =
            Module::create_module_source_object(js_string!("ModuleSource"), &mut context);
        let module_source_mod = Module::synthetic_with_source(
            &[],
            SyntheticModuleInitializer::from_copy_closure(|_, _| Ok(())),
            module_source_obj,
            None,
            None,
            &mut context,
        );
        loader.insert(loader.root().join("<module source>"), module_source_mod);

        // Register the print() function.
        register_print_fn(&mut context, async_result.clone());

        // add the $262 object.
        let _js262 =
            js262::register_js262(handles.clone(), execution_options.console, &mut context);

        if execution_options.console {
            let console = boa_runtime::Console::init(&mut context);
            context
                .register_global_property(boa_runtime::Console::NAME, console, Attribute::all())
                .expect("the console builtin shouldn't exist");
        }

        if self.flags.contains(TestFlags::RAW) {
            return Ok((context, async_result, handles));
        }

        let assert = Source::from_reader(
            harness.assert.content.as_bytes(),
            Some(&harness.assert.path),
        );
        let sta = Source::from_reader(harness.sta.content.as_bytes(), Some(&harness.sta.path));

        context
            .eval(assert)
            .map_err(|e| format!("could not run assert.js:\n{e}"))?;
        context
            .eval(sta)
            .map_err(|e| format!("could not run sta.js:\n{e}"))?;

        if self.flags.contains(TestFlags::ASYNC) {
            let dph = Source::from_reader(
                harness.doneprint_handle.content.as_bytes(),
                Some(&harness.doneprint_handle.path),
            );
            context
                .eval(dph)
                .map_err(|e| format!("could not run doneprintHandle.js:\n{e}"))?;
        }

        for include_name in &self.includes {
            let include = harness
                .includes
                .get(include_name)
                .ok_or_else(|| format!("could not find the {include_name} include file."))?;
            let source = Source::from_reader(include.content.as_bytes(), Some(&include.path));
            context.eval(source).map_err(|e| {
                format!("could not run the harness `{include_name}`:\nUncaught {e}")
            })?;
        }

        Ok((context, async_result, handles))
    }
}

/// Returns `true` if `error` is a `target_type` error.
fn is_error_type(error: &JsError, target_type: ErrorType, context: &mut Context) -> bool {
    if let Ok(error) = error.try_native(context) {
        match error.kind() {
            JsNativeErrorKind::Syntax if target_type == ErrorType::SyntaxError => {}
            JsNativeErrorKind::Reference if target_type == ErrorType::ReferenceError => {}
            JsNativeErrorKind::Range if target_type == ErrorType::RangeError => {}
            JsNativeErrorKind::Type if target_type == ErrorType::TypeError => {}
            JsNativeErrorKind::Eval if target_type == ErrorType::EvalError => {}
            _ => return false,
        }
        true
    } else {
        error
            .as_opaque()
            .expect("try_native cannot fail if e is not opaque")
            .as_object()
            .and_then(|o| o.get(js_str!("constructor"), context).ok())
            .as_ref()
            .and_then(JsValue::as_object)
            .and_then(|o| o.get(js_str!("name"), context).ok())
            .as_ref()
            .and_then(JsValue::as_string)
            .is_some_and(|s| s == target_type.as_str())
    }
}

/// Registers the print function in the context.
fn register_print_fn(context: &mut Context, async_result: AsyncResult) {
    // We use `FunctionBuilder` to define a closure with additional captures.
    let js_function = FunctionObjectBuilder::new(
        context.realm(),
        // SAFETY: `AsyncResult` has only non-traceable captures, making this safe.
        unsafe {
            NativeFunction::from_closure(move |_, args, context| {
                let message = args
                    .get_or_undefined(0)
                    .to_string(context)?
                    .to_std_string_escaped();
                async_result.record(message);
                Ok(JsValue::undefined())
            })
        },
    )
    .name("print")
    .length(1)
    .build();

    context
        .register_global_property(
            js_str!("print"),
            js_function,
            Attribute::WRITABLE | Attribute::NON_ENUMERABLE | Attribute::CONFIGURABLE,
        )
        .expect("shouldn't fail with the default global");
}

/// Parses a module and registers it into the `ModuleLoader` of the context.
fn parse_module_and_register(
    source: Source<'_, impl ReadChar>,
    path: &Path,
    context: &mut Context,
) -> JsResult<Module> {
    let module = Module::parse(source, None, context)?;

    let path = path
        .canonicalize()
        .expect("test path should be canonicalizable");

    let loader = context
        .downcast_module_loader::<SimpleModuleLoader>()
        .expect("context must use a SimpleModuleLoader");

    loader.insert(path, module.clone());

    Ok(module)
}

/// The [Test262 async protocol] reserves two print messages for completion.
/// Other output, including SpiderMonkey test banners, is diagnostic only.
///
/// [Test262 async protocol]: https://github.com/tc39/test262/blob/main/INTERPRETING.md#flags
#[derive(Debug, Default)]
enum AsyncStatus {
    #[default]
    Pending,
    Complete,
    Failed(String),
}

#[derive(Debug, Default, Clone)]
struct AsyncResult(Rc<RefCell<AsyncStatus>>);

impl AsyncResult {
    fn record(&self, message: String) {
        let mut status = self.0.borrow_mut();
        if matches!(*status, AsyncStatus::Failed(_)) {
            return;
        }
        if message == "Test262:AsyncTestComplete" {
            *status = AsyncStatus::Complete;
        } else if message.starts_with("Test262:AsyncTestFailure:") {
            *status = AsyncStatus::Failed(message);
        }
    }

    fn failure(&self) -> Option<String> {
        match &*self.0.borrow() {
            AsyncStatus::Pending => {
                Some("async test did not print \"Test262:AsyncTestComplete\"".to_owned())
            }
            AsyncStatus::Complete => None,
            AsyncStatus::Failed(message) => Some(message.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn print_distinguishes_diagnostics_from_async_completion() {
        let mut context = Context::default();
        let result = AsyncResult::default();
        register_print_fn(&mut context, result.clone());
        context
            .eval(Source::from_bytes(
                "print('test banner'); print('Test262:AsyncTestComplete later')",
            ))
            .unwrap();
        assert!(result.failure().is_some());

        context
            .eval(Source::from_bytes(
                "print('Test262:AsyncTestComplete'); print('diagnostic')",
            ))
            .unwrap();
        assert_eq!(result.failure(), None);

        context
            .eval(Source::from_bytes(
                "print('Test262:AsyncTestFailure:Error: first');
             print('Test262:AsyncTestFailure:Error: second');
             print('Test262:AsyncTestComplete')",
            ))
            .unwrap();
        assert_eq!(
            result.failure().as_deref(),
            Some("Test262:AsyncTestFailure:Error: first")
        );
    }
}
