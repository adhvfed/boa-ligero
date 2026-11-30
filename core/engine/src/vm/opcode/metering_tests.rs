//! Test support for fused interpreter paths under instruction metering.
//!
//! A fused path runs several canonical instructions in one step. With an
//! instruction budget or an execution deadline it must stop at the same
//! instruction as the interpreter that dispatches one instruction at a time,
//! and leave the same budget and deadline countdown behind.

use std::time::{Duration, Instant};

use crate::{Context, JsValue, Source};

#[derive(Debug, PartialEq)]
struct Outcome {
    completed: bool,
    value: Option<JsValue>,
    remaining: Option<usize>,
    countdown: u8,
}

#[derive(Clone, Copy)]
struct Limits {
    budget: usize,
    /// The deadline check countdown, and whether the deadline has passed.
    deadline: Option<(u8, bool)>,
}

/// Runs `call` after `setup` with the given limits. `canonical` makes the
/// interpreter dispatch one instruction at a time, and `warm` runs `call`
/// first without limits so that every cached plan is installed.
fn run(setup: &str, call: &str, limits: Limits, canonical: bool, warm: bool) -> Outcome {
    let mut context = Context::default();
    context.disable_jit();
    context
        .eval(Source::from_bytes(setup))
        .expect("the setup script evaluates");
    if warm {
        for _ in 0..3 {
            context
                .eval(Source::from_bytes(call))
                .expect("the warm-up call evaluates");
        }
    }
    context.active_jit_observes_interpreted_sites = canonical;
    context.set_instruction_budget(limits.budget);
    if let Some((countdown, expired)) = limits.deadline {
        let deadline = if expired {
            Instant::now() - Duration::from_secs(1)
        } else {
            Instant::now() + Duration::from_secs(3600)
        };
        context.replace_execution_deadline(Some(deadline));
        context.execution_deadline_check_countdown = countdown;
    }
    let result = context.eval(Source::from_bytes(call));
    Outcome {
        completed: result.is_ok(),
        value: result.ok(),
        remaining: context.instruction_budget_remaining(),
        countdown: context.execution_deadline_check_countdown,
    }
}

/// Asserts that `call` stops at the same instruction with fused paths as with
/// canonical dispatch, for every instruction budget and for a sweep of
/// deadline countdowns, both from a cold start and after warm-up.
pub(super) fn assert_fused_matches_canonical(setup: &str, call: &str) {
    const LARGE: usize = 10_000_000;
    let unlimited = Limits {
        budget: LARGE,
        deadline: None,
    };
    let reference = run(setup, call, unlimited, true, true);
    assert!(reference.completed, "the call must complete: {reference:?}");
    let needed = LARGE - reference.remaining.expect("a budget is set");
    assert!(needed > 10, "the call must run several instructions");
    for warm in [false, true] {
        let fast = run(setup, call, unlimited, false, warm);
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
        let canonical = run(setup, call, limits, true, true);
        for warm in [false, true] {
            let fast = run(setup, call, limits, false, warm);
            assert_eq!(fast, canonical, "budget={budget} warm={warm}");
        }
    }

    for countdown in 0..=130u8 {
        for expired in [false, true] {
            let limits = Limits {
                budget: LARGE,
                deadline: Some((countdown, expired)),
            };
            let canonical = run(setup, call, limits, true, true);
            for warm in [false, true] {
                let fast = run(setup, call, limits, false, warm);
                assert_eq!(
                    fast, canonical,
                    "countdown={countdown} expired={expired} warm={warm}"
                );
            }
        }
    }

    for budget in needed.saturating_sub(70)..=needed + 2 {
        for countdown in [0u8, 1, 2, 3, 5, 31, 32, 33, 100, 127] {
            let limits = Limits {
                budget,
                deadline: Some((countdown, false)),
            };
            let canonical = run(setup, call, limits, true, true);
            let fast = run(setup, call, limits, false, true);
            assert_eq!(fast, canonical, "budget={budget} countdown={countdown}");
        }
    }
}
