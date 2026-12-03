//! Tests of `with_step_check`, which lets the caller stop a long match.

use regress::{Regex, STEP_CHECK_INTERVAL, with_step_check};

/// 2^40 attempts without a check.
const PATTERN: &str = "(a+)+$";

fn text() -> String {
    format!("{}b", "a".repeat(40))
}

#[test]
fn a_check_that_returns_false_stops_the_match() {
    let regex = Regex::new(PATTERN).unwrap();
    let text = text();
    let mut calls = 0;
    let found = with_step_check(
        &mut |steps| {
            assert!(steps >= u64::from(STEP_CHECK_INTERVAL));
            calls += 1;
            calls < 3
        },
        || regex.find(&text),
    );
    assert!(found.is_none());
    assert_eq!(calls, 3);
}

#[test]
fn every_match_of_a_stopped_iterator_stops() {
    let regex = Regex::new(PATTERN).unwrap();
    let text = text();
    let mut calls = 0;
    with_step_check(
        &mut |_| {
            calls += 1;
            false
        },
        || {
            let mut matches = regex.find_iter(&text);
            assert!(matches.next().is_none());
            assert!(matches.next().is_none());
        },
    );
    assert_eq!(calls, 1);
}

#[test]
fn the_check_receives_every_step() {
    let regex = Regex::new("(a+)+$").unwrap();
    let text = format!("{}b", "a".repeat(12));
    let mut total = 0;
    let found = with_step_check(
        &mut |steps| {
            total += steps;
            true
        },
        || regex.find(&text),
    );
    assert!(found.is_none());
    // Each of the 2^12 ways to split the `a`s is at least one step.
    assert!(total > 1 << 12, "{total} steps");

    // Without a check, the same match finds the same result.
    assert!(regex.find(&text).is_none());
}

#[test]
fn a_match_inside_the_check_runs_without_it() {
    let regex = Regex::new(PATTERN).unwrap();
    let inner = Regex::new("a+").unwrap();
    let text = text();
    let mut calls = 0;
    with_step_check(
        &mut |_| {
            calls += 1;
            assert!(inner.find("aaa").is_some());
            calls < 2
        },
        || regex.find(&text),
    );
    assert_eq!(calls, 2);
}

#[test]
fn the_check_ends_with_its_scope() {
    let regex = Regex::new("(a+)+$").unwrap();
    let text = format!("{}b", "a".repeat(14));
    with_step_check(&mut |_| false, || ());
    assert!(regex.find(&text).is_none());
}
