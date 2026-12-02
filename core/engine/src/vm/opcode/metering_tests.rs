//! Test support for fused interpreter paths under instruction metering.
//!
//! A fused path runs several canonical instructions in one step. With an
//! instruction budget it must stop at the same instruction as the interpreter
//! that dispatches one instruction at a time, and leave the same budget behind.
//!
//! With an execution deadline, a fused run may end after the point where the
//! interpreter would have read the clock. The tests use a fake clock
//! ([`clock_probe`]), so that they count clock reads and do not depend on the
//! speed of the machine. Reads must stay at most
//! [`MAX_INSTRUCTIONS_BETWEEN_CLOCK_READS`] instructions apart, and a read that
//! comes late must not change the budget.

use std::time::{Duration, Instant};

use crate::{
    Context, JsResult, JsValue, NativeFunction, Source, js_string,
    vm::{LARGEST_SOFT_RUN, MAX_INSTRUCTIONS_BETWEEN_CLOCK_READS, clock_probe},
};

#[derive(Debug, PartialEq)]
pub(super) struct Outcome {
    completed: bool,
    value: Option<JsValue>,
    remaining: Option<usize>,
    /// The engine error that stopped the call, when there was one.
    stopped_by: Option<String>,
}

/// What a run did, and when it read the clock.
pub(super) struct Run {
    pub(super) outcome: Outcome,
    /// The instruction budget left at each clock read.
    reads: Vec<Option<usize>>,
    /// The fused runs that ended after the point where a read was due.
    late_runs: usize,
    /// The payments in advance of the interpreter loop.
    refills: usize,
    /// The instructions that the loop had paid for and gave back unspent.
    given_back: usize,
}

/// What a sweep of limits saw.
#[derive(Debug, Default)]
pub(super) struct Sweep {
    /// The longest distance between two clock reads, in instructions.
    pub(super) longest_distance: usize,
    /// The fused runs that ended after the point where a read was due.
    pub(super) late_runs: usize,
    /// The reads of the clock.
    pub(super) reads: usize,
    /// The payments in advance of the interpreter loop.
    pub(super) refills: usize,
    /// The instructions that the loop had paid for and gave back unspent.
    pub(super) given_back: usize,
}

#[derive(Clone, Copy)]
struct Limits {
    budget: usize,
    /// The deadline check countdown, and whether the deadline passes at the
    /// first clock read.
    deadline: Option<(u8, bool)>,
}

/// Registers `slowStep()`, which stands for a call that can take long, and
/// functions that read the budget (`remaining()`), change it (`setBudget(n)`,
/// `clearBudget()`), run nested code (`nestedEval(source)`) and change the
/// deadline while the script runs.
/// `expireDeadline()` makes it pass, `extendDeadline()` sets a far one and
/// `clearDeadline()` removes it. Each makes the next instruction read the clock.
pub(super) fn register_deadline_hooks(context: &mut Context) {
    let hooks: [(_, fn(&mut Context)); 3] = [
        (js_string!("expireDeadline"), |context| {
            context.replace_execution_deadline(Some(
                Instant::now()
                    .checked_sub(Duration::from_secs(1))
                    .expect("the clock is a second old"),
            ));
        }),
        (js_string!("extendDeadline"), |context| {
            context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(3600)));
        }),
        (js_string!("clearDeadline"), |context| {
            context.replace_execution_deadline(None);
        }),
    ];
    context
        .register_global_callable(
            js_string!("slowStep"),
            0,
            NativeFunction::from_copy_closure(|_, _, _| {
                clock_probe::assert_clock_read_since_late_run();
                Ok(JsValue::undefined())
            }),
        )
        .expect("the slow step registers");
    context
        .register_global_callable(
            js_string!("remaining"),
            0,
            NativeFunction::from_copy_closure(|_, _, context| {
                Ok(JsValue::new(
                    context
                        .instruction_budget_remaining()
                        .map_or(-1.0, |remaining| remaining as f64),
                ))
            }),
        )
        .expect("the budget reader registers");
    context
        .register_global_callable(
            js_string!("setBudget"),
            1,
            NativeFunction::from_copy_closure(|_, arguments, context| {
                let budget = arguments
                    .first()
                    .and_then(JsValue::as_number)
                    .unwrap_or(0.0);
                context.set_instruction_budget(budget as usize);
                Ok(JsValue::undefined())
            }),
        )
        .expect("the budget setter registers");
    context
        .register_global_callable(
            js_string!("clearBudget"),
            0,
            NativeFunction::from_copy_closure(|_, _, context| {
                context.clear_instruction_budget();
                Ok(JsValue::undefined())
            }),
        )
        .expect("the budget clearer registers");
    context
        .register_global_callable(
            js_string!("nestedEval"),
            1,
            NativeFunction::from_copy_closure(|_, arguments, context| {
                let source = arguments
                    .first()
                    .and_then(JsValue::as_string)
                    .map(|source| source.to_std_string_escaped())
                    .unwrap_or_default();
                context.eval(Source::from_bytes(&source))
            }),
        )
        .expect("the nested evaluator registers");
    for (name, hook) in hooks {
        context
            .register_global_callable(
                name,
                0,
                NativeFunction::from_copy_closure(move |_, _, context| {
                    hook(context);
                    Ok(JsValue::undefined())
                }),
            )
            .expect("the hook registers");
    }
}

/// Evaluates `call`, then runs the jobs that it queued.
pub(super) fn eval_and_run_jobs(context: &mut Context, call: &str) -> JsResult<JsValue> {
    let value = context.eval(Source::from_bytes(call))?;
    context.run_jobs()?;
    Ok(value)
}

/// Runs `call` after `setup` with the given limits. `canonical` makes the
/// interpreter dispatch one instruction at a time, and `warm` runs `call`
/// first without limits so that every cached plan is installed.
fn run(setup: &str, call: &str, limits: Limits, canonical: bool, warm: bool) -> Run {
    clock_probe::set_canonical_dispatch(false);
    #[cfg_attr(not(feature = "jit"), allow(unused_mut))]
    let mut context = Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();
    register_deadline_hooks(&mut context);
    context
        .eval(Source::from_bytes(setup))
        .expect("the setup script evaluates");
    if warm {
        for _ in 0..3 {
            // A hook in the script can end the warm-up call early.
            drop(eval_and_run_jobs(&mut context, call));
            context.replace_execution_deadline(None);
        }
    }
    clock_probe::set_canonical_dispatch(canonical);
    context.set_instruction_budget(limits.budget);
    if let Some((countdown, expired)) = limits.deadline {
        context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(3600)));
        context.execution_deadline_check_countdown = countdown;
        clock_probe::start(expired.then_some(1));
    }
    let result = eval_and_run_jobs(&mut context, call);
    assert_eq!(
        context.prepaid_instructions, 0,
        "no instruction is left prepaid after the call"
    );
    let clock_probe::Finished {
        reads,
        late_runs,
        refills,
        given_back,
    } = clock_probe::finish();
    let stopped_by = result
        .as_ref()
        .err()
        .map(|error| format!("{:?}", error.as_engine()));
    Run {
        outcome: Outcome {
            completed: result.is_ok(),
            value: result.ok(),
            remaining: context.instruction_budget_remaining(),
            stopped_by,
        },
        reads,
        late_runs,
        refills,
        given_back,
    }
}

/// Asserts that the clock was read often enough: the first read comes at most
/// `countdown` plus a run of fused instructions after the start, and every
/// other read at most [`MAX_INSTRUCTIONS_BETWEEN_CLOCK_READS`] after the one
/// before. Returns the longest distance, in instructions.
fn assert_reads_are_close(
    run: &Run,
    start: usize,
    end: Option<usize>,
    countdown: u8,
    what: &str,
) -> usize {
    let mut longest = 0;
    let mut previous = start;
    for (index, read) in run.reads.iter().enumerate() {
        let left = read.expect("a budget is set");
        let gap = previous - left;
        let allowed = if index == 0 {
            usize::from(countdown) + LARGEST_SOFT_RUN
        } else {
            MAX_INSTRUCTIONS_BETWEEN_CLOCK_READS
        };
        assert!(
            gap <= allowed,
            "{what}: read {index} came {gap} instructions late"
        );
        longest = longest.max(gap);
        previous = left;
    }
    if let Some(end) = end {
        // The run ended without a read that was due.
        let tail = previous - end;
        assert!(
            tail <= MAX_INSTRUCTIONS_BETWEEN_CLOCK_READS
                .max(usize::from(countdown) + LARGEST_SOFT_RUN),
            "{what}: {tail} instructions after the last read"
        );
        longest = longest.max(tail);
    }
    longest
}

/// Asserts that `call` stops at the same instruction with fused paths as with
/// canonical dispatch, for every instruction budget and for a sweep of
/// deadline countdowns, both from a cold start and after warm-up. Returns what
/// the sweep saw of the clock reads.
pub(super) fn assert_fused_matches_canonical(setup: &str, call: &str) -> Sweep {
    const LARGE: usize = 10_000_000;
    let unlimited = Limits {
        budget: LARGE,
        deadline: None,
    };
    let reference = run(setup, call, unlimited, true, true).outcome;
    assert!(reference.completed, "the call must complete: {reference:?}");
    let needed = LARGE - reference.remaining.expect("a budget is set");
    assert!(needed > 10, "the call must run several instructions");
    for warm in [false, true] {
        let fast = run(setup, call, unlimited, false, warm).outcome;
        assert_eq!(fast, reference, "unlimited run, warm={warm}");
    }

    let stride = needed / 600 + 1;
    let dense_from = needed.saturating_sub(40).max(1);
    let budgets = (1..dense_from)
        .step_by(stride)
        .chain(dense_from..=needed + 2);
    for budget in budgets {
        let limits = Limits {
            budget,
            deadline: None,
        };
        let canonical = run(setup, call, limits, true, true).outcome;
        for warm in [false, true] {
            let fast = run(setup, call, limits, false, warm).outcome;
            assert_eq!(fast, canonical, "budget={budget} warm={warm}");
        }
    }

    // A deadline that does not pass leaves the budget exact, however late the
    // clock is read.
    let mut sweep = Sweep::default();
    for countdown in 0..=130u8 {
        let limits = Limits {
            budget: LARGE,
            deadline: Some((countdown, false)),
        };
        let canonical = run(setup, call, limits, true, true);
        assert_eq!(canonical.outcome, reference, "countdown={countdown}");
        for warm in [false, true] {
            let fast = run(setup, call, limits, false, warm);
            assert_eq!(
                fast.outcome, canonical.outcome,
                "countdown={countdown} warm={warm}"
            );
            let what = format!("countdown={countdown} warm={warm}");
            let end = fast.outcome.remaining;
            sweep.longest_distance = sweep
                .longest_distance
                .max(assert_reads_are_close(&fast, LARGE, end, countdown, &what));
            sweep.late_runs += fast.late_runs;
            sweep.reads += fast.reads.len();
        }
    }

    // A deadline that has passed stops the call at the first clock read. With
    // fused paths that read can come after the one with canonical dispatch, by
    // at most the longest fused run, and the budget shows the difference.
    for countdown in 0..=130u8 {
        let limits = Limits {
            budget: LARGE,
            deadline: Some((countdown, true)),
        };
        let canonical = run(setup, call, limits, true, true).outcome;
        assert!(!canonical.completed || usize::from(countdown) >= needed);
        for warm in [false, true] {
            let fast = run(setup, call, limits, false, warm).outcome;
            // A call that ends within the late read completes instead.
            assert!(
                fast.completed || fast.stopped_by == canonical.stopped_by,
                "countdown={countdown} warm={warm}"
            );
            let (fast_left, canonical_left) = (
                fast.remaining.expect("a budget is set"),
                canonical.remaining.expect("a budget is set"),
            );
            assert!(
                fast_left <= canonical_left && canonical_left - fast_left <= LARGEST_SOFT_RUN,
                "countdown={countdown} warm={warm}: the budget left is {fast_left} with fused \
                 paths and {canonical_left} with canonical dispatch"
            );
        }
    }

    // A deadline that does not pass, together with a budget that runs out at
    // every instruction near the end.
    for budget in needed.saturating_sub(70)..=needed + 2 {
        for countdown in [0u8, 1, 2, 3, 5, 31, 32, 33, 100, 127] {
            let limits = Limits {
                budget,
                deadline: Some((countdown, false)),
            };
            let canonical = run(setup, call, limits, true, true).outcome;
            let fast = run(setup, call, limits, false, true).outcome;
            assert_eq!(fast, canonical, "budget={budget} countdown={countdown}");
        }
    }
    sweep
}

/// Asserts that the call stops at the same instruction for every budget from
/// zero to the cost of the whole call, and one more, with fused paths on and
/// off, from a cold start and after warm-up. A deadline that does not pass
/// is set as well, so that fused runs and clock reads meet the limit.
pub(super) fn assert_every_budget_matches(setup: &str, call: &str) -> Sweep {
    const LARGE: usize = 10_000_000;
    let unlimited = Limits {
        budget: LARGE,
        deadline: None,
    };
    let reference = run(setup, call, unlimited, true, true).outcome;
    let needed = LARGE - reference.remaining.expect("a budget is set");
    assert_budgets_match(setup, call, 0..=needed + 1)
}

/// Like [`assert_every_budget_matches`] for the given budgets. Use it when the
/// call changes the budget, so that its cost cannot be measured.
pub(super) fn assert_budgets_match(
    setup: &str,
    call: &str,
    budgets: impl Iterator<Item = usize>,
) -> Sweep {
    let mut sweep = Sweep::default();
    for budget in budgets {
        let countdown = u8::try_from(budget * 7 % 130).expect("below 130");
        for deadline in [None, Some((countdown, false))] {
            let limits = Limits { budget, deadline };
            let canonical = run(setup, call, limits, true, true).outcome;
            let warm_states: &[bool] = if deadline.is_none() {
                &[false, true]
            } else {
                &[true]
            };
            for &warm in warm_states {
                let fast = run(setup, call, limits, false, warm);
                sweep.late_runs += fast.late_runs;
                sweep.refills += fast.refills;
                sweep.given_back += fast.given_back;
                assert_eq!(
                    fast.outcome,
                    canonical,
                    "budget={budget} warm={warm} countdown={:?}",
                    deadline.map(|(countdown, _)| countdown)
                );
            }
        }
    }
    sweep
}

/// Runs `call` with a deadline that does not pass, counts the clock reads and
/// returns the longest distance between two of them, and the fused runs that
/// ended after the point where a read was due. The call must complete.
pub(super) fn clock_reads_of(setup: &str, call: &str, warm: bool, countdown: u8) -> Sweep {
    const LARGE: usize = 10_000_000;
    let limits = Limits {
        budget: LARGE,
        deadline: Some((countdown, false)),
    };
    let fast = run(setup, call, limits, false, warm);
    assert!(
        fast.outcome.completed,
        "the call must complete: {:?}",
        fast.outcome
    );
    Sweep {
        longest_distance: assert_reads_are_close(
            &fast,
            LARGE,
            fast.outcome.remaining,
            countdown,
            "unexpired deadline",
        ),
        late_runs: fast.late_runs,
        reads: fast.reads.len(),
        refills: fast.refills,
        given_back: fast.given_back,
    }
}

/// Runs `call` with a deadline that passes at the clock read with the given
/// number, counted from one. Returns the instructions run before the call
/// stopped, whether the deadline stopped it, and the number of reads.
pub(super) fn run_until_the_deadline_passes(
    setup: &str,
    call: &str,
    expires_at_read: usize,
    warm: bool,
) -> (usize, bool, usize) {
    const LARGE: usize = 10_000_000;
    clock_probe::set_canonical_dispatch(false);
    #[cfg_attr(not(feature = "jit"), allow(unused_mut))]
    let mut context = Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();
    register_deadline_hooks(&mut context);
    context
        .eval(Source::from_bytes(setup))
        .expect("the setup script evaluates");
    if warm {
        for _ in 0..3 {
            // A hook in the script can end the warm-up call early.
            drop(eval_and_run_jobs(&mut context, call));
            context.replace_execution_deadline(None);
        }
    }
    context.set_instruction_budget(LARGE);
    context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(3600)));
    clock_probe::start(Some(expires_at_read));
    let result = eval_and_run_jobs(&mut context, call);
    let reads = clock_probe::finish().reads;
    let stopped = result.as_ref().err().and_then(|error| error.as_engine())
        == Some(&crate::error::EngineError::ExecutionDeadlineExceeded);
    (
        LARGE
            - context
                .instruction_budget_remaining()
                .expect("a budget is set"),
        stopped,
        reads.len(),
    )
}

/// What the interpreter did on a metered call.
#[derive(Debug, Default)]
pub(super) struct Activity {
    /// The times the interpreter loop paid for dispatches in advance.
    pub(super) refills: usize,
    /// The calls that fused paths replaced: short methods, forwarded calls,
    /// forwarded initializers and forwarded `apply` wrappers.
    pub(super) fused_calls: u64,
}

/// Runs `call` three times, then once more with an instruction budget and a
/// deadline, with or without single dispatch, and reports how many fused
/// calls and payments in advance the last run made.
pub(super) fn activity_of(setup: &str, call: &str, canonical: bool) -> Activity {
    #[cfg_attr(not(feature = "jit"), allow(unused_mut))]
    let mut context = Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();
    clock_probe::set_canonical_dispatch(false);
    context
        .eval(Source::from_bytes(setup))
        .expect("the setup script evaluates");
    for _ in 0..3 {
        eval_and_run_jobs(&mut context, call).expect("the warm-up call evaluates");
    }
    let counts = |context: &Context| {
        let vm = &context.vm;
        vm.short_method_calls
            + vm.prepared_forward_calls
            + vm.forwarded_initializer_calls
            + vm.forwarded_apply_calls
    };
    let before = counts(&context);
    clock_probe::set_canonical_dispatch(canonical);
    context.set_instruction_budget(10_000_000);
    context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(3600)));
    clock_probe::start(None);
    eval_and_run_jobs(&mut context, call).expect("the metered call evaluates");
    let finished = clock_probe::finish();
    clock_probe::set_canonical_dispatch(false);
    Activity {
        refills: finished.refills,
        fused_calls: counts(&context) - before,
    }
}
