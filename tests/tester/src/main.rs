//! Test262 test runner
//!
//! This crate will run the full ECMAScript test suite (Test262) and report compliance of the
//! `boa` engine.
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
#![allow(
    clippy::too_many_lines,
    clippy::redundant_pub_crate,
    clippy::cast_precision_loss,
    clippy::print_stderr,
    clippy::print_stdout
)]

use std::{
    ops::{Add, AddAssign},
    path::{Path, PathBuf},
    process::Command,
};

use bitflags::bitflags;
use clap::{ArgAction, Parser, ValueHint};
use color_eyre::{
    Result,
    eyre::{WrapErr, bail, eyre},
};
use colored::Colorize;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{Unexpected, Visitor},
};

use boa_engine::{context::ContextBuilder, optimizer::OptimizerOptions};
use edition::SpecEdition;
use read::ErrorType;

use self::{
    read::{MetaData, Negative, TestFlag, read_harness, read_suite, read_test},
    results::{compare_results, write_json},
};

mod edition;
mod exec;
mod fixtures;
mod read;
mod results;

/// Effective engine execution mode used for every context in a test run.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum ExecutionMode {
    #[default]
    Interpreter,
    Jit,
}

impl std::fmt::Display for ExecutionMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Interpreter => f.write_str("interpreter"),
            Self::Jit => f.write_str("jit"),
        }
    }
}

/// Engine configuration shared by all main and worker contexts in a run.
#[derive(Clone, Copy, Debug)]
struct ExecutionOptions {
    optimizer_options: OptimizerOptions,
    console: bool,
    mode: ExecutionMode,
    #[cfg(feature = "jit")]
    jit_threshold: Option<u32>,
}

impl ExecutionOptions {
    #[cfg(feature = "jit")]
    fn apply_jit_threshold(self, context: &mut boa_engine::Context) {
        if let Some(threshold) = self.jit_threshold {
            context.set_jit_thresholds(boa_engine::jit::JitThresholds {
                function_entries: threshold,
                loop_backedges: threshold,
            });
        }
    }

    #[cfg(feature = "jit")]
    fn configure(self, builder: ContextBuilder) -> ContextBuilder {
        builder.jit(self.mode == ExecutionMode::Jit)
    }

    #[cfg(not(feature = "jit"))]
    fn configure(self, builder: ContextBuilder) -> ContextBuilder {
        debug_assert_eq!(self.mode, ExecutionMode::Interpreter);
        builder
    }
}

fn resolve_execution_mode(force_jit: bool, force_interpreter: bool) -> Result<ExecutionMode> {
    if force_jit && !cfg!(feature = "jit") {
        bail!("--jit requires building boa_tester with its `jit` feature");
    }

    if force_interpreter || !cfg!(feature = "jit") {
        Ok(ExecutionMode::Interpreter)
    } else {
        Ok(ExecutionMode::Jit)
    }
}

/// Structure that contains the configuration of the tester.
#[derive(Debug, Deserialize)]
struct Config {
    #[serde(default)]
    commit: String,
    fixture_update: Option<fixtures::Update>,
    #[serde(default)]
    ignored: Ignored,
}

impl Config {
    /// Get the `Test262` repository commit.
    pub(crate) fn commit(&self) -> &str {
        &self.commit
    }

    /// Get [`Ignored`] `Test262` tests and features.
    pub(crate) const fn ignored(&self) -> &Ignored {
        &self.ignored
    }
}

/// Structure to allow defining ignored tests, features and files that should
/// be ignored even when reading.
#[derive(Default, Debug, Deserialize)]
struct Ignored {
    #[serde(default)]
    tests: FxHashSet<Box<str>>,
    #[serde(default)]
    features: FxHashSet<Box<str>>,
    #[serde(default = "TestFlags::empty")]
    flags: TestFlags,
}

impl Ignored {
    /// Checks if the ignore list contains the given test in the list of
    /// tests to ignore.
    pub(crate) fn contains_test(&self, test_path: &Path) -> bool {
        let Some(test_path) = test_path.to_str() else {
            return false;
        };
        self.tests
            .iter()
            .any(|ignored| test_path.contains(&**ignored))
    }

    /// Checks if the ignore list contains the given feature name in the list
    /// of features to ignore.
    pub(crate) fn contains_feature(&self, feature: &str) -> bool {
        if self.features.contains(feature) {
            return true;
        }
        // Some features are an accessor instead of a simple feature name e.g. `Intl.DurationFormat`.
        // This ensures those are also ignored.
        feature
            .split('.')
            .next()
            .is_some_and(|feat| self.features.contains(feat))
    }

    pub(crate) const fn contains_any_flag(&self, flags: TestFlags) -> bool {
        flags.intersects(self.flags)
    }
}

/// Boa test262 tester
#[derive(Debug, Parser)]
#[command(author, version, about, name = "Boa test262 tester")]
enum Cli {
    /// Run the test suite.
    Run {
        /// Whether to show verbose output.
        #[arg(short, long, action = ArgAction::Count)]
        verbose: u8,

        /// Path to the Test262 suite.
        #[arg(
            long,
            value_hint = ValueHint::DirPath,
            conflicts_with = "test262_commit"
        )]
        test262_path: Option<PathBuf>,

        /// Override config's Test262 commit. To checkout the latest commit set this to "latest".
        #[arg(long)]
        test262_commit: Option<String>,

        /// Which specific test or test suite to run. Should be a path relative to the Test262 directory: e.g. "test/language/types/number"
        #[arg(short, long, default_value = "test", value_hint = ValueHint::AnyPath)]
        suite: PathBuf,

        /// Only run tests whose metadata contains this exact feature. The selected feature is
        /// included even when the config normally ignores it; all other ignore rules still apply.
        #[arg(long, value_name = "FEATURE")]
        feature: Option<String>,

        /// Exit unsuccessfully when the suite reports more than this many engine panics.
        #[arg(long, value_name = "COUNT")]
        max_panics: Option<usize>,

        /// Enable optimizations
        #[arg(long, short = 'O')]
        optimize: bool,

        /// Explicitly run with the JIT (the default in a default-feature build).
        #[arg(long, conflicts_with = "no_jit")]
        jit: bool,

        /// Override both JIT hotness thresholds for conformance stress runs.
        #[cfg(feature = "jit")]
        #[arg(long, requires = "jit", conflicts_with = "no_jit", value_name = "COUNT", value_parser = clap::value_parser!(u32).range(1..))]
        jit_threshold: Option<u32>,

        /// Run with the bytecode interpreter and do not create a JIT backend.
        #[arg(long, conflicts_with = "jit")]
        no_jit: bool,

        /// Optional output folder for the full results information.
        #[arg(short, long, value_hint = ValueHint::DirPath)]
        output: Option<PathBuf>,

        /// Execute tests serially
        #[arg(short, long)]
        disable_parallelism: bool,

        /// Path to a TOML file containing tester config.
        #[arg(short, long, default_value = "test262_config.toml", value_hint = ValueHint::FilePath)]
        config: PathBuf,

        /// Maximum ECMAScript edition to test for.
        #[arg(long)]
        edition: Option<SpecEdition>,

        /// Displays the conformance results per ECMAScript edition.
        #[arg(long)]
        versioned: bool,

        /// Injects the `Console` object into every context created.
        #[arg(long)]
        console: bool,
    },
    /// Compare two test suite results.
    Compare {
        /// Base results of the suite.
        #[arg(value_hint = ValueHint::FilePath)]
        base: PathBuf,

        /// New results to compare.
        #[arg(value_hint = ValueHint::FilePath)]
        new: PathBuf,

        /// Whether to use markdown output
        #[arg(short, long)]
        markdown: bool,
    },
}

const DEFAULT_TEST262_DIRECTORY: &str = "test262";

/// Program entry point.
fn main() -> Result<()> {
    color_eyre::install()?;

    match Cli::parse() {
        Cli::Run {
            verbose,
            test262_path,
            test262_commit,
            suite,
            feature,
            max_panics,
            output,
            optimize,
            jit,
            #[cfg(feature = "jit")]
            jit_threshold,
            no_jit,
            disable_parallelism,
            config: config_path,
            edition,
            versioned,
            console,
        } => {
            let mode = resolve_execution_mode(jit, no_jit)?;
            let config: Config = {
                let input = std::fs::read_to_string(&config_path).wrap_err_with(|| {
                    eyre!("could not read config file `{}`", config_path.display())
                })?;
                toml::from_str(&input)
                    .wrap_err_with(|| eyre!("invalid config file `{}`", config_path.display()))?
            };

            let checkout = fixtures::Checkout::prepare(
                &config,
                test262_path.as_deref(),
                test262_commit.as_deref(),
                verbose,
            )?;

            let execution_options = ExecutionOptions {
                optimizer_options: if optimize {
                    OptimizerOptions::OPTIMIZE_ALL
                } else {
                    OptimizerOptions::empty()
                },
                console,
                mode,
                #[cfg(feature = "jit")]
                jit_threshold,
            };

            run_test_suite(
                &config,
                verbose,
                !disable_parallelism,
                &checkout,
                suite.as_path(),
                feature.as_deref(),
                max_panics,
                output.as_deref(),
                edition.unwrap_or_default(),
                versioned,
                execution_options,
            )
        }
        Cli::Compare {
            base,
            new,
            markdown,
        } => compare_results(base.as_path(), new.as_path(), markdown),
    }
}

/// Resolve the revision in the suite itself, including linked and detached worktrees.
fn test262_revision(path: &Path, revision: &str, verbose: u8) -> Result<(String, String)> {
    // Otherwise Git may silently report the enclosing Boa checkout.
    if !path.join(".git").exists() {
        bail!("No Test262 Git checkout at {}", path.display());
    }
    if verbose > 1 {
        println!("Getting Test262 revision {revision}");
    }
    let result = Command::new("git")
        .arg("log")
        .args(["-n", "1"])
        .arg("--pretty=format:%H%x00%s")
        .arg(revision)
        .current_dir(path)
        .output()?;

    if !result.status.success() {
        bail!(
            "test262 getting commit hash and message failed with return code {:?}",
            result.status.code()
        );
    }

    let (hash, message) = std::str::from_utf8(&result.stdout)?
        .split_once('\0')
        .ok_or_else(|| eyre!("Invalid Git output for Test262 revision {revision}"))?;

    Ok((hash.into(), message.into()))
}

fn checkout_test262_commit(commit: &str, verbose: u8) -> Result<()> {
    if verbose != 0 {
        println!("Check out Test262 commit: {commit}...");
    }

    let result = Command::new("git")
        .arg("checkout")
        .arg("--detach")
        .arg(commit)
        .current_dir(DEFAULT_TEST262_DIRECTORY)
        .status()?;

    if !result.success() {
        bail!(
            "test262 commit {commit} checkout failed with return code: {:?}",
            result.code()
        );
    }

    Ok(())
}

fn clone_test262(commit: Option<&str>, verbose: u8) -> Result<()> {
    const TEST262_REPOSITORY: &str = "https://github.com/tc39/test262";

    let path = Path::new(DEFAULT_TEST262_DIRECTORY);

    if path.is_dir() {
        let (current_commit_hash, current_commit_message) =
            test262_revision(path, "HEAD", verbose)?;

        if let Some(commit) = commit
            && current_commit_hash == commit
        {
            return Ok(());
        }

        if verbose != 0 {
            println!("Fetching latest test262 commits...");
        }
        let result = Command::new("git")
            .arg("fetch")
            .current_dir(DEFAULT_TEST262_DIRECTORY)
            .status()?;

        if !result.success() {
            bail!(
                "Test262 fetching latest failed with return code {:?}",
                result.code()
            );
        }

        if let Some(commit) = commit {
            checkout_test262_commit(commit, verbose)?;
            return Ok(());
        }

        if verbose != 0 {
            println!("Checking latest Test262 with current HEAD...");
        }
        let (latest_commit_hash, latest_commit_message) =
            test262_revision(path, "origin/main", verbose)?;

        if current_commit_hash != latest_commit_hash {
            println!("Updating Test262 repository:");
            println!("    Current commit: {current_commit_hash} {current_commit_message}");
            println!("    Latest commit:  {latest_commit_hash} {latest_commit_message}");
            checkout_test262_commit(&latest_commit_hash, verbose)?;
        }

        return Ok(());
    }

    println!("Cloning test262...");
    let result = Command::new("git")
        .arg("clone")
        .arg(TEST262_REPOSITORY)
        .arg(DEFAULT_TEST262_DIRECTORY)
        .status()?;

    if !result.success() {
        bail!(
            "Cloning Test262 repository failed with return code {:?}",
            result.code()
        );
    }

    if let Some(commit) = commit {
        checkout_test262_commit(commit, verbose)?;
    }

    Ok(())
}

/// Runs the full test suite.
#[allow(clippy::too_many_arguments)]
fn run_test_suite(
    config: &Config,
    verbose: u8,
    parallel: bool,
    checkout: &fixtures::Checkout,
    suite: &Path,
    selected_feature: Option<&str>,
    max_panics: Option<usize>,
    output: Option<&Path>,
    edition: SpecEdition,
    versioned: bool,
    execution_options: ExecutionOptions,
) -> Result<()> {
    // Test262 exercises deeply nested parser and runtime paths. Rayon's default
    // worker stack is smaller than the main-thread stack on our supported
    // platforms, which can make the parallel runner abort even when the same
    // test completes serially. Keep this policy local to the tester so embedders
    // retain control over the threads on which Boa runs.
    const TEST262_WORKER_STACK_SIZE: usize = 8 * 1024 * 1024;

    let test262_path = checkout.path();
    if let Some(path) = output {
        if path.exists() {
            if !path.is_dir() {
                bail!("the output path must be a directory.");
            }
        } else {
            std::fs::create_dir_all(path).wrap_err("could not create the output directory")?;
        }
    }

    if verbose != 0 {
        println!("Execution mode: {}", execution_options.mode);
        println!("Loading the test suite...");
    }
    let harness = read_harness(test262_path).wrap_err("could not read harness")?;

    if suite.to_string_lossy().ends_with(".js") {
        let test = read_test(&test262_path.join(suite)).wrap_err_with(|| {
            let suite = suite.display();
            format!("could not read the test {suite}")
        })?;
        if let Some(selected_feature) = selected_feature
            && !test.features.contains(selected_feature)
        {
            bail!(
                "test `{}` does not declare selected feature `{}`",
                suite.display(),
                selected_feature
            );
        }

        if test.edition <= edition {
            if verbose != 0 {
                println!("Test loaded, starting...");
            }
            let result = test.run(&harness, verbose, execution_options);
            enforce_panic_limit(
                usize::from(result.result == TestOutcomeResult::Panic),
                max_panics,
            )?;
        } else {
            println!(
                "Minimum spec edition of test is bigger than the specified edition. Skipping."
            );
        }

        println!();
    } else {
        let suite = read_suite(
            &test262_path.join(suite),
            config.ignored(),
            false,
            selected_feature,
        )
        .wrap_err_with(|| {
            let suite = suite.display();
            format!("could not read the suite {suite}")
        })?;

        if verbose != 0 {
            println!("Test suite loaded, starting tests...");
        }
        let results = if parallel {
            rayon::ThreadPoolBuilder::new()
                .stack_size(TEST262_WORKER_STACK_SIZE)
                .build()
                .wrap_err("could not create the Test262 worker pool")?
                .install(|| suite.run(&harness, verbose, true, edition, execution_options))
        } else {
            suite.run(&harness, verbose, false, edition, execution_options)
        };
        if let Some(selected_feature) = selected_feature
            && results.stats.total == 0
        {
            bail!("no tests declare selected feature `{selected_feature}`");
        }

        if versioned {
            let mut table = comfy_table::Table::new();
            table.load_preset(comfy_table::presets::UTF8_HORIZONTAL_ONLY);
            table.set_header(vec![
                "Edition",
                "Total",
                "Passed",
                "Ignored",
                "Failed",
                "Panics",
                "Conformance",
            ]);
            for column in table.column_iter_mut().skip(1) {
                column.set_cell_alignment(comfy_table::CellAlignment::Right);
            }
            for (v, stats) in SpecEdition::all_editions()
                .filter(|v| *v <= edition)
                .map(|v| {
                    let stats = results.versioned_stats.get(v).unwrap_or(results.stats);
                    (v, stats)
                })
            {
                let Statistics {
                    total,
                    passed,
                    ignored,
                    panic,
                } = stats;
                let failed = stats.failed();
                table.add_row(vec![
                    v.to_string(),
                    total.to_string(),
                    passed.to_string(),
                    ignored.to_string(),
                    failed.to_string(),
                    panic.to_string(),
                    stats.conformance_text(),
                ]);
            }
            println!("\n\nResults\n");
            println!("{table}");
        } else {
            let Statistics {
                total,
                passed,
                ignored,
                panic,
            } = results.stats;
            println!("\n\nResults ({edition}, {}):", execution_options.mode);
            println!("Total tests: {total}");
            println!("Passed tests: {}", passed.to_string().green());
            println!("Ignored tests: {}", ignored.to_string().yellow());
            println!(
                "Failed tests: {} ({})",
                results.stats.failed().to_string().red(),
                format!("{panic} panics").red()
            );
            println!("Conformance: {}", results.stats.conformance_text());
        }

        let panic_count = results.stats.panic;
        if let Some(output) = output {
            write_json(results, output, verbose, checkout, execution_options.mode)
                .wrap_err("could not write the results to the output JSON file")?;
        }
        enforce_panic_limit(panic_count, max_panics)?;
    }

    Ok(())
}

fn enforce_panic_limit(panic_count: usize, max_panics: Option<usize>) -> Result<()> {
    if let Some(max_panics) = max_panics
        && panic_count > max_panics
    {
        bail!("test262 panic limit exceeded: observed {panic_count}, allowed {max_panics}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "jit")]
    use super::ExecutionOptions;
    use super::{Cli, ExecutionMode, enforce_panic_limit, resolve_execution_mode};
    #[cfg(feature = "jit")]
    use boa_engine::{Context, optimizer::OptimizerOptions};
    use clap::Parser;

    #[test]
    fn conformance_distinguishes_one_failure_from_a_perfect_run() {
        let mut stats = super::Statistics::default();
        assert_eq!(stats.conformance_text(), "n/a");
        stats.total = 54_110;
        stats.passed = stats.total - 1;
        assert_eq!(stats.conformance_text(), "99.998%");
        stats.passed += 1;
        assert_eq!(stats.conformance_text(), "100.000%");
    }

    #[test]
    fn panic_limit_is_optional_and_inclusive() {
        assert!(enforce_panic_limit(4, None).is_ok());
        assert!(enforce_panic_limit(4, Some(4)).is_ok());
        assert!(enforce_panic_limit(4, Some(3)).is_err());
    }

    #[test]
    fn jit_cli_modes_are_explicit_and_mutually_exclusive() {
        assert!(Cli::try_parse_from(["boa_tester", "run"]).is_ok());
        assert!(Cli::try_parse_from(["boa_tester", "run", "--jit"]).is_ok());
        assert!(Cli::try_parse_from(["boa_tester", "run", "--no-jit"]).is_ok());
        assert!(Cli::try_parse_from(["boa_tester", "run", "--jit", "--no-jit"]).is_err());
    }

    #[cfg(feature = "jit")]
    #[test]
    fn jit_threshold_requires_an_explicit_positive_jit_mode() {
        let run = |mode, threshold| {
            Cli::try_parse_from(["boa_tester", "run", mode, "--jit-threshold", threshold])
        };
        assert!(run("--jit", "1").is_ok());
        assert!(run("--jit", "0").is_err());
        assert!(run("--no-jit", "1").is_err());
        assert!(Cli::try_parse_from(["boa_tester", "run", "--jit-threshold", "1"]).is_err());
    }

    #[cfg(feature = "jit")]
    #[test]
    fn execution_mode_configures_context_at_construction() {
        assert_eq!(
            resolve_execution_mode(false, false).unwrap(),
            ExecutionMode::Jit
        );
        assert_eq!(
            resolve_execution_mode(false, true).unwrap(),
            ExecutionMode::Interpreter
        );

        for (mode, enabled) in [
            (ExecutionMode::Jit, true),
            (ExecutionMode::Interpreter, false),
        ] {
            let options = ExecutionOptions {
                optimizer_options: OptimizerOptions::empty(),
                console: false,
                mode,
                jit_threshold: None,
            };
            let context = options.configure(Context::builder()).build().unwrap();
            assert_eq!(context.jit_enabled(), enabled);
        }
    }

    #[cfg(not(feature = "jit"))]
    #[test]
    fn feature_disabled_tester_rejects_forced_jit() {
        assert!(resolve_execution_mode(true, false).is_err());
        assert_eq!(
            resolve_execution_mode(false, false).unwrap(),
            ExecutionMode::Interpreter
        );
    }
}

/// All the harness include files.
#[derive(Debug, Clone)]
struct Harness {
    assert: HarnessFile,
    sta: HarnessFile,
    doneprint_handle: HarnessFile,
    includes: FxHashMap<Box<str>, HarnessFile>,
}

#[derive(Debug, Clone)]
struct HarnessFile {
    content: Box<str>,
    path: Box<Path>,
}

/// Represents a test suite.
#[derive(Debug, Clone)]
struct TestSuite {
    name: Box<str>,
    path: Box<Path>,
    suites: Box<[TestSuite]>,
    tests: Box<[Test]>,
}

/// Represents a tests statistic
#[derive(Default, Debug, Copy, Clone, Serialize, Deserialize)]
struct Statistics {
    #[serde(rename = "t")]
    total: usize,
    #[serde(rename = "o")]
    passed: usize,
    #[serde(rename = "i")]
    ignored: usize,
    #[serde(rename = "p")]
    panic: usize,
}

impl Statistics {
    fn failed(self) -> usize {
        self.total - self.passed - self.ignored
    }

    fn conformance(self) -> Option<f64> {
        (self.total != 0).then(|| self.passed as f64 / self.total as f64 * 100.0)
    }

    /// Use enough decimal places to distinguish a single failing test from a
    /// perfect score, including in the full Test262 suite.
    fn precision(self) -> usize {
        self.total.max(1).ilog10().saturating_sub(1).max(2) as usize
    }

    fn conformance_text(self) -> String {
        self.conformance().map_or_else(
            || "n/a".to_owned(),
            |percent| format!("{percent:.*}%", self.precision()),
        )
    }
}

impl Add for Statistics {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self {
            total: self.total + rhs.total,
            passed: self.passed + rhs.passed,
            ignored: self.ignored + rhs.ignored,
            panic: self.panic + rhs.panic,
        }
    }
}

impl AddAssign for Statistics {
    fn add_assign(&mut self, rhs: Self) {
        self.total += rhs.total;
        self.passed += rhs.passed;
        self.ignored += rhs.ignored;
        self.panic += rhs.panic;
    }
}

/// Represents tests statistics separated by ECMAScript edition
#[derive(Default, Debug, Copy, Clone, Serialize)]
struct VersionedStats {
    es5: Statistics,
    es6: Statistics,
    es7: Statistics,
    es8: Statistics,
    es9: Statistics,
    es10: Statistics,
    es11: Statistics,
    es12: Statistics,
    es13: Statistics,
    es14: Statistics,
    es15: Statistics,
    es16: Statistics,
    es17: Statistics,
}

impl<'de> Deserialize<'de> for VersionedStats {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Inner {
            es5: Statistics,
            es6: Statistics,
            es7: Statistics,
            es8: Statistics,
            es9: Statistics,
            es10: Statistics,
            es11: Statistics,
            es12: Statistics,
            es13: Statistics,
            #[serde(default)]
            es14: Option<Statistics>,
            #[serde(default)]
            es15: Option<Statistics>,
            #[serde(default)]
            es16: Option<Statistics>,
            #[serde(default)]
            es17: Option<Statistics>,
        }

        let inner = Inner::deserialize(deserializer)?;

        let Inner {
            es5,
            es6,
            es7,
            es8,
            es9,
            es10,
            es11,
            es12,
            es13,
            es14,
            es15,
            es16,
            es17,
        } = inner;
        let es14 = es14.unwrap_or(es13);
        let es15 = es15.unwrap_or(es14);
        let es16 = es16.unwrap_or(es15);
        let es17 = es17.unwrap_or(es16);

        Ok(Self {
            es5,
            es6,
            es7,
            es8,
            es9,
            es10,
            es11,
            es12,
            es13,
            es14,
            es15,
            es16,
            es17,
        })
    }
}

impl VersionedStats {
    /// Applies `f` to all the statistics for which its edition is bigger or equal
    /// than `min_edition`.
    fn apply(&mut self, min_edition: SpecEdition, f: fn(&mut Statistics)) {
        for edition in SpecEdition::all_editions().filter(|&edition| min_edition <= edition) {
            if let Some(stats) = self.get_mut(edition) {
                f(stats);
            }
        }
    }

    /// Gets the statistics corresponding to `edition`, returning `None` if `edition`
    /// is `SpecEdition::ESNext`.
    const fn get(&self, edition: SpecEdition) -> Option<Statistics> {
        let stats = match edition {
            SpecEdition::ES5 => self.es5,
            SpecEdition::ES6 => self.es6,
            SpecEdition::ES7 => self.es7,
            SpecEdition::ES8 => self.es8,
            SpecEdition::ES9 => self.es9,
            SpecEdition::ES10 => self.es10,
            SpecEdition::ES11 => self.es11,
            SpecEdition::ES12 => self.es12,
            SpecEdition::ES13 => self.es13,
            SpecEdition::ES14 => self.es14,
            SpecEdition::ES15 => self.es15,
            SpecEdition::ES16 => self.es16,
            SpecEdition::ES17 => self.es17,
            SpecEdition::ESNext => return None,
        };
        Some(stats)
    }

    /// Gets a mutable reference to the statistics corresponding to `edition`, returning `None` if
    /// `edition` is `SpecEdition::ESNext`.
    fn get_mut(&mut self, edition: SpecEdition) -> Option<&mut Statistics> {
        let stats = match edition {
            SpecEdition::ES5 => &mut self.es5,
            SpecEdition::ES6 => &mut self.es6,
            SpecEdition::ES7 => &mut self.es7,
            SpecEdition::ES8 => &mut self.es8,
            SpecEdition::ES9 => &mut self.es9,
            SpecEdition::ES10 => &mut self.es10,
            SpecEdition::ES11 => &mut self.es11,
            SpecEdition::ES12 => &mut self.es12,
            SpecEdition::ES13 => &mut self.es13,
            SpecEdition::ES14 => &mut self.es14,
            SpecEdition::ES15 => &mut self.es15,
            SpecEdition::ES16 => &mut self.es16,
            SpecEdition::ES17 => &mut self.es17,
            SpecEdition::ESNext => return None,
        };
        Some(stats)
    }
}

impl Add for VersionedStats {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self {
            es5: self.es5 + rhs.es5,
            es6: self.es6 + rhs.es6,
            es7: self.es7 + rhs.es7,
            es8: self.es8 + rhs.es8,
            es9: self.es9 + rhs.es9,
            es10: self.es10 + rhs.es10,
            es11: self.es11 + rhs.es11,
            es12: self.es12 + rhs.es12,
            es13: self.es13 + rhs.es13,
            es14: self.es14 + rhs.es14,
            es15: self.es15 + rhs.es15,
            es16: self.es16 + rhs.es16,
            es17: self.es17 + rhs.es17,
        }
    }
}

impl AddAssign for VersionedStats {
    fn add_assign(&mut self, rhs: Self) {
        self.es5 += rhs.es5;
        self.es6 += rhs.es6;
        self.es7 += rhs.es7;
        self.es8 += rhs.es8;
        self.es9 += rhs.es9;
        self.es10 += rhs.es10;
        self.es11 += rhs.es11;
        self.es12 += rhs.es12;
        self.es13 += rhs.es13;
        self.es14 += rhs.es14;
        self.es15 += rhs.es15;
        self.es16 += rhs.es16;
        self.es17 += rhs.es17;
    }
}

/// Outcome of a test suite.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SuiteResult {
    #[serde(rename = "n")]
    name: Box<str>,
    #[serde(rename = "a")]
    stats: Statistics,
    #[serde(rename = "av", default)]
    versioned_stats: VersionedStats,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    #[serde(rename = "s")]
    suites: Vec<SuiteResult>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    #[serde(rename = "t")]
    tests: Vec<TestResult>,
    #[serde(skip_serializing_if = "FxHashSet::is_empty", default)]
    #[serde(rename = "f")]
    features: FxHashSet<String>,
}

/// Outcome of a test.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
struct TestResult {
    #[serde(rename = "n")]
    name: Box<str>,
    #[serde(rename = "v", default)]
    edition: SpecEdition,
    #[serde(skip)]
    result_text: Box<str>,
    #[serde(rename = "r")]
    result: TestOutcomeResult,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum TestOutcomeResult {
    #[serde(rename = "O")]
    Passed,
    #[serde(rename = "I")]
    Ignored,
    #[serde(rename = "F")]
    Failed,
    #[serde(rename = "P")]
    Panic,
}

/// Represents a test.
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct Test {
    name: Box<str>,
    path: Box<Path>,
    description: Box<str>,
    esid: Option<Box<str>>,
    edition: SpecEdition,
    flags: TestFlags,
    information: Box<str>,
    expected_outcome: Outcome,
    features: FxHashSet<Box<str>>,
    includes: FxHashSet<Box<str>>,
    locale: Locale,
    ignored: bool,
}

impl Test {
    /// Creates a new test.
    fn new<N, C>(name: N, path: C, metadata: MetaData) -> Result<Self>
    where
        N: Into<Box<str>>,
        C: Into<Box<Path>>,
    {
        let edition = SpecEdition::from_test_metadata(&metadata)
            .map_err(|feats| eyre!("test metadata contained unknown features: {feats:?}"))?;

        Ok(Self {
            edition,
            name: name.into(),
            description: metadata.description,
            esid: metadata.esid,
            flags: metadata.flags.into(),
            information: metadata.info,
            features: metadata.features.into_vec().into_iter().collect(),
            expected_outcome: Outcome::from(metadata.negative),
            includes: metadata.includes.into_vec().into_iter().collect(),
            locale: metadata.locale,
            path: path.into(),
            ignored: false,
        })
    }

    /// Sets the test as ignored.
    #[inline]
    fn set_ignored(&mut self) {
        self.ignored = true;
    }

    /// Checks if this is a module test.
    #[inline]
    const fn is_module(&self) -> bool {
        self.flags.contains(TestFlags::MODULE)
    }
}

/// An outcome for a test.
#[derive(Debug, Default, Clone)]
enum Outcome {
    #[default]
    Positive,
    Negative {
        phase: Phase,
        error_type: ErrorType,
    },
}

impl From<Option<Negative>> for Outcome {
    fn from(neg: Option<Negative>) -> Self {
        neg.map(|neg| Self::Negative {
            phase: neg.phase,
            error_type: neg.error_type,
        })
        .unwrap_or_default()
    }
}

bitflags! {
    #[derive(Debug, Clone, Copy)]
    struct TestFlags: u16 {
        const STRICT = 0b0_0000_0001;
        const NO_STRICT = 0b0_0000_0010;
        const MODULE = 0b0_0000_0100;
        const RAW = 0b0_0000_1000;
        const ASYNC = 0b0_0001_0000;
        const GENERATED = 0b0_0010_0000;
        const CAN_BLOCK_IS_FALSE = 0b0_0100_0000;
        const CAN_BLOCK_IS_TRUE = 0b0_1000_0000;
        const NON_DETERMINISTIC = 0b1_0000_0000;
    }
}

impl Default for TestFlags {
    fn default() -> Self {
        Self::STRICT | Self::NO_STRICT
    }
}

impl From<TestFlag> for TestFlags {
    fn from(flag: TestFlag) -> Self {
        match flag {
            TestFlag::OnlyStrict => Self::STRICT,
            TestFlag::NoStrict => Self::NO_STRICT,
            TestFlag::Module => Self::MODULE,
            TestFlag::Raw => Self::RAW,
            TestFlag::Async => Self::ASYNC,
            TestFlag::Generated => Self::GENERATED,
            TestFlag::CanBlockIsFalse => Self::CAN_BLOCK_IS_FALSE,
            TestFlag::CanBlockIsTrue => Self::CAN_BLOCK_IS_TRUE,
            TestFlag::NonDeterministic => Self::NON_DETERMINISTIC,
        }
    }
}

impl<T> From<T> for TestFlags
where
    T: AsRef<[TestFlag]>,
{
    fn from(flags: T) -> Self {
        let flags = flags.as_ref();
        if flags.is_empty() {
            Self::default()
        } else {
            let mut result = Self::empty();
            for flag in flags {
                result |= Self::from(*flag);
            }

            if !result.intersects(Self::default()) {
                result |= Self::default();
            }

            result
        }
    }
}

impl<'de> Deserialize<'de> for TestFlags {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct FlagsVisitor;

        impl<'de> Visitor<'de> for FlagsVisitor {
            type Value = TestFlags;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(formatter, "a sequence of flags")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut flags = TestFlags::empty();
                while let Some(elem) = seq.next_element::<TestFlag>()? {
                    flags |= elem.into();
                }
                Ok(flags)
            }
        }

        struct RawFlagsVisitor;

        impl Visitor<'_> for RawFlagsVisitor {
            type Value = TestFlags;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(formatter, "a flags number")
            }

            fn visit_u16<E>(self, v: u16) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                TestFlags::from_bits(v).ok_or_else(|| {
                    E::invalid_value(Unexpected::Unsigned(v.into()), &"a valid flag number")
                })
            }
        }

        if deserializer.is_human_readable() {
            deserializer.deserialize_seq(FlagsVisitor)
        } else {
            deserializer.deserialize_u16(RawFlagsVisitor)
        }
    }
}

/// Phase for an error.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Phase {
    Parse,
    Resolution,
    Runtime,
}

/// Locale information structure.
#[derive(Debug, Default, Clone, Deserialize)]
#[serde(transparent)]
#[allow(dead_code)]
struct Locale {
    locale: Box<[Box<str>]>,
}
