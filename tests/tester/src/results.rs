use crate::{ExecutionMode, Statistics, VersionedStats};

use super::SuiteResult;
use color_eyre::{Result, eyre::WrapErr};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    io::{self, BufReader, BufWriter, Write},
    path::Path,
};

/// Structure to store full result information.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct ResultInfo {
    #[serde(rename = "c")]
    commit: Box<str>,
    #[serde(flatten)]
    source: crate::fixtures::Source,
    #[serde(rename = "m", default)]
    mode: ExecutionMode,
    #[serde(rename = "r")]
    results: SuiteResult,
}

/// Structure to store full result information.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct ReducedResultInfo {
    #[serde(rename = "c")]
    commit: Box<str>,
    #[serde(flatten)]
    source: crate::fixtures::Source,
    #[serde(rename = "m", default)]
    mode: ExecutionMode,
    #[serde(rename = "a")]
    stats: Statistics,
    #[serde(rename = "av", default)]
    versioned_stats: VersionedStats,
}

impl From<ResultInfo> for ReducedResultInfo {
    /// Creates a new reduced suite result from a full suite result.
    fn from(info: ResultInfo) -> Self {
        Self {
            commit: info.commit,
            source: info.source,
            mode: info.mode,
            stats: info.results.stats,
            versioned_stats: info.results.versioned_stats,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct FeaturesInfo {
    #[serde(rename = "c")]
    commit: Box<str>,
    #[serde(flatten)]
    source: crate::fixtures::Source,
    #[serde(rename = "m", default)]
    mode: ExecutionMode,
    #[serde(rename = "n")]
    suite_name: Box<str>,
    #[serde(rename = "f")]
    features: FxHashSet<String>,
}

impl From<ResultInfo> for FeaturesInfo {
    fn from(info: ResultInfo) -> Self {
        Self {
            commit: info.commit,
            source: info.source,
            mode: info.mode,
            suite_name: info.results.name,
            features: info.results.features,
        }
    }
}

/// File name of the "latest results" JSON file.
const LATEST_FILE_NAME: &str = "latest.json";

/// File name of the "all results" JSON file.
const RESULTS_FILE_NAME: &str = "results.json";

/// File name of the "features" JSON file.
const FEATURES_FILE_NAME: &str = "features.json";

/// Writes the results of running the test suite to the given JSON output file.
///
/// It will append the results to the ones already present, in an array.
pub(crate) fn write_json(
    results: SuiteResult,
    output_dir: &Path,
    verbose: u8,
    checkout: &crate::fixtures::Checkout,
    mode: ExecutionMode,
) -> Result<()> {
    let mut branch = env::var("GITHUB_REF").unwrap_or_default();
    if branch.starts_with("refs/pull") {
        "pull".clone_into(&mut branch);
    }

    let output_dir = if branch.is_empty() {
        output_dir.to_path_buf()
    } else {
        let folder = output_dir.join(branch);
        fs::create_dir_all(&folder)?;
        folder
    };

    if verbose != 0 {
        println!("Writing the results to {}...", output_dir.display());
    }

    // Write the latest results.

    let latest = output_dir.join(LATEST_FILE_NAME);

    let new_results = ResultInfo {
        commit: env::var("GITHUB_SHA").unwrap_or_default().into_boxed_str(),
        source: checkout.source(verbose)?,
        mode,
        results,
    };

    let latest = BufWriter::new(fs::File::create(latest)?);
    serde_json::to_writer(latest, &new_results)?;

    // Write the full list of results, retrieving the existing ones first.

    let all_path = output_dir.join(RESULTS_FILE_NAME);

    let mut all_results: Vec<ReducedResultInfo> = if all_path.exists() {
        serde_json::from_reader(BufReader::new(fs::File::open(&all_path)?))?
    } else {
        Vec::new()
    };

    all_results.push(new_results.clone().into());

    let output = BufWriter::new(fs::File::create(&all_path)?);
    serde_json::to_writer(output, &all_results)?;

    if verbose != 0 {
        println!("Results written correctly");
    }

    // Write the full list of features, existing features go first.

    let features = output_dir.join(FEATURES_FILE_NAME);

    let mut all_features: Vec<FeaturesInfo> = if features.exists() {
        serde_json::from_reader(BufReader::new(fs::File::open(&features)?))?
    } else {
        Vec::new()
    };

    all_features.push(new_results.into());

    let features = BufWriter::new(fs::File::create(&features)?);
    serde_json::to_writer(features, &all_features)?;

    if verbose != 0 {
        println!("Features written correctly");
    }

    Ok(())
}

fn read_results(path: &Path) -> Result<ResultInfo> {
    let path = if path.is_dir() {
        path.join(LATEST_FILE_NAME)
    } else {
        path.to_owned()
    };
    let data = fs::read(&path).wrap_err_with(|| format!("Could not read {}", path.display()))?;
    let results: ResultInfo = serde_json::from_slice(&data)
        .wrap_err_with(|| format!("Could not parse {}", path.display()))?;
    let stats = results.results.stats;
    if stats.passed > stats.total || stats.ignored > stats.total - stats.passed {
        color_eyre::eyre::bail!("Invalid test counts in {}", path.display());
    }
    Ok(results)
}

/// Compares the results of two test suite runs.
pub(crate) fn compare_results(base: &Path, new: &Path, markdown: bool) -> Result<()> {
    let base = read_results(base)?;
    let new = read_results(new)?;
    let mut out = io::stdout().lock();
    match write_comparison(&mut out, &base, &new, markdown) {
        // A reader such as `head` may only need the summary table.
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        result => Ok(result?),
    }
}

fn count_text(count: usize, markdown: bool) -> String {
    let mut digits = count.to_string();
    if markdown {
        let mut index = digits.len();
        while index > 3 {
            index -= 3;
            digits.insert(index, ',');
        }
    }
    digits
}

fn count_change(before: usize, after: usize, markdown: bool) -> String {
    if before == after {
        return "0".to_owned();
    }
    let sign = if after > before { '+' } else { '-' };
    let change = count_text(after.abs_diff(before), markdown);
    let bold = if markdown { "**" } else { "" };
    format!("{bold}{sign}{change}{bold}")
}

fn conformance_change(base: Statistics, new: Statistics) -> String {
    let (Some(before), Some(after)) = (base.conformance(), new.conformance()) else {
        return "n/a".to_owned();
    };
    let change = after - before;
    if change.abs() < f64::EPSILON {
        return "0".to_owned();
    }
    let precision = base.precision().max(new.precision());
    format!("{change:+.precision$} pp")
}

fn write_comparison(
    out: &mut impl Write,
    base: &ResultInfo,
    new: &ResultInfo,
    markdown: bool,
) -> io::Result<()> {
    writeln!(out, "Execution modes: base={}, new={}", base.mode, new.mode)?;
    if base.source != new.source {
        writeln!(out, "Base test suite: {}", base.source)?;
        writeln!(out, "New test suite: {}", new.source)?;
    }

    let a = base.results.stats;
    let b = new.results.stats;
    if markdown {
        writeln!(
            out,
            "\n| Test result | main count | PR count | difference |"
        )?;
        writeln!(out, "| :---------: | :---------: | :------: | :--------: |")?;
    } else {
        writeln!(out, "Test262 conformance changes:")?;
        writeln!(out, "| Test result |   base   |   new    | difference |")?;
    }
    for (label, before, after) in [
        ("Total", a.total, b.total),
        ("Passed", a.passed, b.passed),
        ("Ignored", a.ignored, b.ignored),
        ("Failed", a.failed(), b.failed()),
        ("Panics", a.panic, b.panic),
    ] {
        writeln!(
            out,
            "| {label:<11} | {:>8} | {:>8} | {:>10} |",
            count_text(before, markdown),
            count_text(after, markdown),
            count_change(before, after, markdown)
        )?;
    }
    writeln!(
        out,
        "| Conformance | {:>8} | {:>8} | {:>10} |",
        a.conformance_text(),
        b.conformance_text(),
        conformance_change(a, b)
    )?;

    let diff = compute_result_diff(Path::new(""), &base.results, &new.results);
    for (label, tests) in [
        ("Fixed tests", diff.fixed),
        ("Broken tests", diff.broken),
        ("New panics", diff.new_panics),
        ("Fixed panics", diff.panic_fixes),
    ] {
        if tests.is_empty() {
            continue;
        }
        let heading = format!("{label} ({}):", tests.len());
        if markdown {
            writeln!(out, "\n<details><summary><b>{heading}</b></summary>\n\n```")?;
        } else {
            writeln!(out, "\n{heading}")?;
        }
        for test in tests {
            writeln!(out, "{test}")?;
        }
        if markdown {
            writeln!(out, "```\n</details>")?;
        }
    }
    Ok(())
}

/// Test differences.
#[derive(Debug, Clone, Default)]
struct ResultDiff {
    fixed: Vec<Box<str>>,
    broken: Vec<Box<str>>,
    new_panics: Vec<Box<str>>,
    panic_fixes: Vec<Box<str>>,
}

impl ResultDiff {
    /// Extends the diff with new results.
    fn extend(&mut self, new: Self) {
        self.fixed.extend(new.fixed);
        self.broken.extend(new.broken);
        self.new_panics.extend(new.new_panics);
        self.panic_fixes.extend(new.panic_fixes);
    }
}

/// Compares a base and a new result and returns the list of differences.
fn compute_result_diff(
    base: &Path,
    base_result: &SuiteResult,
    new_result: &SuiteResult,
) -> ResultDiff {
    use super::TestOutcomeResult;

    let mut final_diff = ResultDiff::default();

    // Directory iteration order varies between checkouts. Match siblings by
    // name and only build a display path when an outcome actually changes.
    let tests: FxHashMap<_, _> = new_result
        .tests
        .iter()
        .map(|test| (test.name.as_ref(), test.result))
        .collect();
    for test in &base_result.tests {
        let Some(&outcome) = tests.get(test.name.as_ref()) else {
            continue;
        };
        let changes = match (test.result, outcome) {
            (before, after) if before == after => continue,
            (TestOutcomeResult::Ignored, TestOutcomeResult::Failed) => continue,
            (_, TestOutcomeResult::Passed) => &mut final_diff.fixed,
            (TestOutcomeResult::Panic, _) => &mut final_diff.panic_fixes,
            (_, TestOutcomeResult::Failed) => &mut final_diff.broken,
            (_, TestOutcomeResult::Panic) => &mut final_diff.new_panics,
            _ => continue,
        };
        changes.push(
            format!(
                "test/{}.js (previously {:?})",
                base.join(test.name.as_ref()).display(),
                test.result
            )
            .into_boxed_str(),
        );
    }

    let suites: FxHashMap<_, _> = new_result
        .suites
        .iter()
        .map(|suite| (suite.name.as_ref(), suite))
        .collect();
    for suite in &base_result.suites {
        if let Some(new_suite) = suites.get(suite.name.as_ref()) {
            let path = base.join(suite.name.as_ref());
            final_diff.extend(compute_result_diff(&path, suite, new_suite));
        }
    }
    final_diff
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn both_formats_measure_the_change_from_base_to_new() {
        let base = Statistics {
            total: 54_110,
            passed: 54_109,
            ..Statistics::default()
        };
        let new = Statistics {
            total: 54_118,
            passed: 54_118,
            ..Statistics::default()
        };
        assert_eq!(conformance_change(base, new), "+0.002 pp");
        assert_eq!(conformance_change(new, base), "-0.002 pp");
        assert_eq!(conformance_change(base, base), "0");
        assert_eq!(conformance_change(Statistics::default(), new), "n/a");
        assert_eq!(count_change(base.failed(), new.failed(), true), "**-1**");
        assert_eq!(count_change(base.passed, new.passed, false), "+9");
        assert_eq!(count_change(0, 1_000_000, true), "**+1,000,000**");
    }

    #[test]
    fn compare_keeps_base_order_and_only_reports_changed_outcomes() {
        let read = |passed, tests| -> SuiteResult {
            serde_json::from_value(json!({
                "n": "String",
                "a": {"t": 3, "o": passed, "i": 0, "p": 0},
                "t": tests,
            }))
            .unwrap()
        };
        let before = read(
            1,
            json!([
                {"n":"lower", "r":"F"}, {"n":"same", "r":"O"}, {"n":"upper", "r":"F"}
            ]),
        );
        let after = read(
            3,
            json!([
                {"n":"upper", "r":"O"}, {"n":"lower", "r":"O"}, {"n":"same", "r":"O"}
            ]),
        );
        let diff = compute_result_diff(Path::new("String"), &before, &after);
        assert_eq!((diff.fixed.len(), diff.broken.len()), (2, 0));
        assert!(diff.fixed[0].contains("lower.js"));
        assert!(diff.fixed[1].contains("upper.js"));
    }
}
