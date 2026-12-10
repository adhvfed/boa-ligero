//! Checks Boa's JIT against its interpreter with generated programs.
//!
//! [`program`] writes a JavaScript program for a seed. [`check`] runs it in
//! the interpreter and in the JIT in several configurations. The two must
//! print the same text and end the same way. [`reduce`] makes a failing
//! program smaller.

mod generate;

use std::panic::{AssertUnwindSafe, catch_unwind};

use boa_engine::{Context, Script, Source, jit::JitThresholds};

/// The JavaScript program for one seed.
#[must_use]
pub fn program(seed: u64) -> String {
    generate::Generator::new(seed).program()
}

/// The limits an embedder puts on a run. Each makes the JIT compile other
/// code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limits {
    /// No limit.
    None,
    /// A handle that stops the run from another thread. Compiled code looks
    /// at its flag at function entries and at the end of each loop pass.
    Interrupt,
    /// An instruction budget and a loop iteration limit, both far above what
    /// a program uses. Compiled code counts every instruction.
    Metered,
}

/// One way to run a program.
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    /// The name in reports.
    pub name: &'static str,
    /// The hotness thresholds of the JIT: function entries, then backward
    /// branches. `None` runs the interpreter.
    pub thresholds: Option<(u32, u32)>,
    /// The limits of the run.
    pub limits: Limits,
}

/// The interpreter. Its result is the reference.
pub const INTERPRETER: Mode = Mode {
    name: "interpreter",
    thresholds: None,
    limits: Limits::None,
};

const DEFAULT: Option<(u32, u32)> = Some((64, 256));
const AT_ONCE: Option<(u32, u32)> = Some((1, 1));
const EARLY: Option<(u32, u32)> = Some((3, 5));

/// The JIT configurations that [`check`] compares with the interpreter.
pub const JIT_MODES: [Mode; 8] = [
    Mode {
        name: "jit",
        thresholds: DEFAULT,
        limits: Limits::None,
    },
    Mode {
        name: "jit, compile at once",
        thresholds: AT_ONCE,
        limits: Limits::None,
    },
    Mode {
        name: "jit, compile early",
        thresholds: EARLY,
        limits: Limits::None,
    },
    Mode {
        name: "jit, interrupt handle",
        thresholds: DEFAULT,
        limits: Limits::Interrupt,
    },
    Mode {
        name: "jit, interrupt handle, compile early",
        thresholds: EARLY,
        limits: Limits::Interrupt,
    },
    Mode {
        name: "jit, metered",
        thresholds: DEFAULT,
        limits: Limits::Metered,
    },
    Mode {
        name: "jit, metered, compile at once",
        thresholds: AT_ONCE,
        limits: Limits::Metered,
    },
    Mode {
        name: "jit, metered, compile early",
        thresholds: EARLY,
        limits: Limits::Metered,
    },
];

/// Runs `source` in `mode`. The result is the text the program printed, an
/// uncaught error, or a panic of the engine.
#[must_use]
pub fn run(source: &str, mode: Mode) -> String {
    run_with_use(source, mode).0
}

/// How much of the JIT one run used.
#[derive(Clone, Copy, Debug, Default)]
pub struct JitUse {
    /// Functions compiled.
    pub compilations: u64,
    /// Entries into compiled functions.
    pub entries: u64,
    /// Typed loops compiled.
    pub loop_compilations: u64,
    /// Entries into compiled code in the middle of a loop.
    pub loop_entries: u64,
    /// Times compiled code left for the interpreter.
    pub deopts: u64,
}

/// Like [`run`], and also says how much of the JIT the run used.
///
/// # Panics
///
/// When Boa cannot build a context.
#[must_use]
pub fn run_with_use(source: &str, mode: Mode) -> (String, JitUse) {
    let mut jit_use = JitUse::default();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let mut context = Context::builder()
            .jit(mode.thresholds.is_some())
            .build()
            .expect("a context");
        if let Some((function_entries, loop_backedges)) = mode.thresholds {
            context.set_jit_thresholds(JitThresholds {
                function_entries,
                loop_backedges,
            });
        }
        match mode.limits {
            Limits::None => {}
            Limits::Interrupt => {
                let _handle = context.interrupt_handle();
            }
            Limits::Metered => {
                context.set_instruction_budget(usize::MAX / 2);
                context
                    .runtime_limits_mut()
                    .set_loop_iteration_limit(u64::MAX / 2);
            }
        }
        let script = match Script::parse(Source::from_bytes(source), None, &mut context) {
            Ok(script) => script,
            Err(error) => return format!("does not parse: {error}"),
        };
        let printed = match script.evaluate(&mut context) {
            Ok(value) => value.as_string().map_or_else(
                || value.display().to_string(),
                |text| text.to_std_string_escaped(),
            ),
            Err(error) => format!("uncaught: {error}"),
        };
        if let Some(stats) = context.jit_stats() {
            jit_use = JitUse {
                compilations: stats.compilations,
                entries: stats.native_entries,
                loop_compilations: stats.osr.compilations,
                loop_entries: stats.osr.entries,
                deopts: stats.deopts + stats.osr.deopts,
            };
        }
        printed
    }));
    let printed = outcome.unwrap_or_else(|panic| {
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("no message");
        format!("the engine panicked: {message}")
    });
    (printed, jit_use)
}

/// A program that one JIT configuration runs differently from the
/// interpreter.
#[derive(Clone, Debug)]
pub struct Difference {
    /// The configuration that disagrees.
    pub mode: Mode,
    /// What the interpreter printed.
    pub expected: String,
    /// What the JIT printed.
    pub actual: String,
}

impl Difference {
    /// The first line that differs, as two lines of text.
    #[must_use]
    pub fn first_line(&self) -> String {
        let mut expected = self.expected.lines();
        let mut actual = self.actual.lines();
        let mut number = 1;
        loop {
            match (expected.next(), actual.next()) {
                (Some(left), Some(right)) if left == right => number += 1,
                (left, right) => {
                    return format!(
                        "line {number}\n  interpreter: {}\n  {}: {}",
                        left.unwrap_or("(nothing)"),
                        self.mode.name,
                        right.unwrap_or("(nothing)")
                    );
                }
            }
        }
    }
}

/// Runs `source` in the interpreter and in every JIT configuration. Returns
/// the first configuration that disagrees with the interpreter.
#[must_use]
pub fn check(source: &str) -> Option<Difference> {
    let expected = run(source, INTERPRETER);
    JIT_MODES.iter().find_map(|&mode| {
        let actual = run(source, mode);
        (actual != expected).then(|| Difference {
            mode,
            expected: expected.clone(),
            actual,
        })
    })
}

/// The most instructions that a candidate of [`reduce`] may run. A program
/// without one of its lines can have a loop that never ends.
const REDUCTION_INSTRUCTIONS: usize = 100_000_000;

/// Whether `source` parses and ends in the interpreter within
/// [`REDUCTION_INSTRUCTIONS`].
fn ends(source: &str) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        let mut context = Context::builder().jit(false).build().expect("a context");
        context.set_instruction_budget(REDUCTION_INSTRUCTIONS);
        let Ok(script) = Script::parse(Source::from_bytes(source), None, &mut context) else {
            return false;
        };
        drop(script.evaluate(&mut context));
        context
            .instruction_budget_remaining()
            .is_some_and(|left| left > 0)
    }))
    .unwrap_or(false)
}

/// Removes lines from a failing program while it still parses, still ends,
/// and `mode` still disagrees with the interpreter.
#[must_use]
pub fn reduce(source: &str, mode: Mode) -> String {
    let fails =
        |candidate: &str| ends(candidate) && run(candidate, mode) != run(candidate, INTERPRETER);
    let mut lines: Vec<&str> = source.lines().collect();
    let mut chunk = lines.len() / 2;
    while chunk > 0 {
        let mut start = 0;
        while start < lines.len() {
            let end = (start + chunk).min(lines.len());
            let mut candidate = lines.clone();
            candidate.drain(start..end);
            if fails(&candidate.join("\n")) {
                lines = candidate;
            } else {
                start = end;
            }
        }
        chunk /= 2;
    }
    lines.join("\n")
}
