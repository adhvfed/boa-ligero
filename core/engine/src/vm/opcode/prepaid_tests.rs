//! Tests of the instructions that the interpreter loop pays for in advance.
//!
//! The loop must stop at the same instruction, leave the same budget behind
//! and show the same budget to code that reads it, as one charge for each
//! dispatch. Every test runs the call with every instruction budget, with
//! single dispatch as the reference.

use super::metering_tests::{Sweep, assert_budgets_match, assert_every_budget_matches};

/// Runs the call with every budget and checks that the loop paid in advance.
fn assert_matches_and_pays_in_advance(setup: &str, call: &str) -> Sweep {
    let sweep = assert_every_budget_matches(setup, call);
    assert!(sweep.refills > 0, "the loop pays in advance: {call}");
    sweep
}

const LOOP: &str = r#"
    globalThis.total = function (n) {
        let sum = 0;
        for (let i = 0; i < n; i++) { sum += i * 3 - 1; }
        return sum;
    };
"#;

#[test]
fn a_loop_with_prepaid_instructions_stops_at_every_budget() {
    let sweep = assert_matches_and_pays_in_advance(LOOP, "total(25)");
    assert!(
        sweep.given_back > 0,
        "the loop gives back what it did not run"
    );
}

#[test]
fn code_that_reads_the_budget_sees_the_same_value_as_with_single_dispatch() {
    let setup = r#"
        globalThis.watch = function (n) {
            const seen = [];
            for (let i = 0; i < n; i++) {
                const a = i * 2;
                seen.push(remaining(), a + 1);
            }
            seen.push(remaining());
            return seen.join(",");
        };
    "#;
    assert_matches_and_pays_in_advance(setup, "watch(8)");
}

#[test]
fn a_budget_set_during_the_call_takes_effect_at_the_next_instruction() {
    let setup = r#"
        globalThis.reset = function (n, budget) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                sum += i;
                if (i === 3) { setBudget(budget); }
            }
            return sum + ":" + remaining();
        };
    "#;
    for budget in [0, 1, 7, 40, 100_000] {
        let call = format!("reset(12, {budget})");
        // The first budgets stop before and after the call that changes it.
        assert_budgets_match(setup, &call, (0..120).chain([150, 1_000]));
    }
}

#[test]
fn a_budget_cleared_during_the_call_ends_the_limit() {
    let setup = r#"
        globalThis.unlimited = function (n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                sum += i;
                if (i === 4) { clearBudget(); }
            }
            return sum + ":" + remaining();
        };
    "#;
    assert_budgets_match(setup, "unlimited(14)", (0..110).chain([200]));
}

#[test]
fn nested_code_shares_the_budget_with_the_call_that_runs_it() {
    let setup = r#"
        globalThis.nest = function (n) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                sum += nestedEval("(function () { let t = 0; for (let j = 0; j < 4; j++) { t += j; } return t + remaining() * 0; })()");
                sum += remaining() % 2;
            }
            return sum;
        };
    "#;
    assert_matches_and_pays_in_advance(setup, "nest(4)");
}

#[test]
fn generators_jobs_eval_and_exceptions_stop_at_every_budget() {
    let setup = r#"
        function* counter(n) { for (let i = 0; i < n; i++) { yield i * 2; } return "done"; }
        function thrower(i) { if (i % 2) { throw new Error("odd " + i); } return i; }
        globalThis.mixed = function (n) {
            let sum = 0;
            for (const value of counter(n)) { sum += value; }
            for (let i = 0; i < n; i++) {
                try { sum += thrower(i); } catch (error) { sum += error.message.length; }
            }
            sum += eval("1 + 2");
            sum += new Function("a", "return a * 3")(n);
            let chain = Promise.resolve(0);
            for (let i = 0; i < n; i++) { chain = chain.then((v) => v + i); }
            chain.then((v) => { globalThis.after = v; });
            return sum;
        };
    "#;
    assert_matches_and_pays_in_advance(setup, "mixed(3)");
}

#[test]
fn an_async_function_resumes_with_the_same_budget() {
    let setup = r#"
        globalThis.later = async function (n) {
            let sum = 0;
            for (let i = 0; i < n; i++) { sum += await Promise.resolve(i); }
            return sum;
        };
        globalThis.drive = function (n) { later(n).then((v) => { globalThis.result = v; }); return n; };
    "#;
    assert_matches_and_pays_in_advance(setup, "drive(3)");
}

#[test]
fn an_error_thrown_in_nested_code_leaves_the_budget_as_single_dispatch_does() {
    let setup = r#"
        globalThis.fails = function (n) {
            let caught = 0;
            for (let i = 0; i < n; i++) {
                try { nestedEval("(function () { let x = 1; throw new Error('inner'); })()"); } catch (e) { caught++; }
            }
            return caught + ":" + remaining();
        };
    "#;
    assert_matches_and_pays_in_advance(setup, "fails(3)");
}

#[test]
fn a_batch_charge_with_prepaid_instructions_pending_stops_at_every_budget() {
    // `JSON.parse` charges the values that it has read in batches of 128
    // (`consume_instruction_budget_batch`), with instructions of the loop
    // prepaid at the call. The sweep covers every budget around the points
    // where a batch no longer fits.
    let setup = r#"
        globalThis.text = JSON.stringify(Array.from({ length: 300 }, (_, i) => i * 3));
        globalThis.parseAll = function (n) {
            let total = 0;
            for (let i = 0; i < n; i++) {
                total += i * 2;
                total += JSON.parse(text).length;
                total += remaining() * 0;
            }
            return total;
        };
    "#;
    assert_matches_and_pays_in_advance(setup, "parseAll(2)");
}
