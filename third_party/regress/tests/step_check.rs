//! Tests of the step check, which lets the caller stop a long match.
#![cfg(feature = "utf16")]

use std::cell::Cell;

use regress::{Regex, STEP_CHECK_INTERVAL, StepCheck};

/// 2^40 attempts without a check.
const PATTERN: &str = "(a+)+$";

const INTERVAL: isize = STEP_CHECK_INTERVAL as isize;

fn text(count: usize) -> Vec<u8> {
    let mut text = vec![b'a'; count];
    text.push(b'b');
    text
}

#[test]
fn a_check_that_returns_false_stops_the_match() {
    let regex = Regex::new(PATTERN).unwrap();
    let text = text(40);
    let mut steps_left = INTERVAL;
    let mut calls = 0;
    let mut check = |steps: u64| {
        assert!(steps > u64::from(STEP_CHECK_INTERVAL));
        calls += 1;
        calls < 3
    };
    let found = regex.find_at_latin1_checked(
        &text,
        0,
        StepCheck {
            steps_left: &mut steps_left,
            check: &mut check,
        },
    );
    assert!(found.is_none());
    assert_eq!(calls, 3);
}

#[test]
fn every_match_of_a_stopped_iterator_stops() {
    let regex = Regex::new(PATTERN).unwrap();
    let text = text(40);
    let mut steps_left = INTERVAL;
    let mut calls = 0;
    let mut check = |_| {
        calls += 1;
        false
    };
    let mut matches = regex.find_from_latin1_checked(
        &text,
        0,
        StepCheck {
            steps_left: &mut steps_left,
            check: &mut check,
        },
    );
    assert!(matches.next().is_none());
    assert!(matches.next().is_none());
    drop(matches);
    assert_eq!(calls, 1);
}

#[test]
fn short_matches_add_up_until_the_check_is_due() {
    let regex = Regex::new(PATTERN).unwrap();
    let text = text(12);
    let mut steps_left = INTERVAL;
    let reported = Cell::new(0);
    let mut check = |steps| {
        reported.set(reported.get() + steps);
        true
    };
    let mut matches = 0;
    while reported.get() == 0 {
        let found = regex
            .find_ranges_from_latin1_checked(
                &text,
                0,
                StepCheck {
                    steps_left: &mut steps_left,
                    check: &mut check,
                },
            )
            .next();
        assert!(found.is_none());
        matches += 1;
        assert!(matches < 1000, "the steps never reached the check");
    }
    // Each of the 2^12 ways to split the `a`s backtracks at least once.
    let reported = reported.get();
    assert!(reported > 1 << 12, "{reported} steps");
    assert!((0..=INTERVAL).contains(&steps_left), "{steps_left}");

    // Without a check, the same match finds the same result.
    assert!(regex.find_ranges_from_latin1(&text, 0).next().is_none());
}

#[test]
fn a_utf16_match_reports_its_steps() {
    let regex = Regex::new(PATTERN).unwrap();
    let text: Vec<u16> = text(14).into_iter().map(u16::from).collect();
    let mut steps_left = INTERVAL;
    let mut reported = 0;
    let mut check = |steps| {
        reported += steps;
        true
    };
    let found = regex.find_range_at_utf16_checked(
        &text,
        0,
        StepCheck {
            steps_left: &mut steps_left,
            check: &mut check,
        },
    );
    assert!(found.is_none());
    assert!(reported > 1 << 13, "{reported} steps");
}

const LEXER: &str = r#"\b(function|for|foo|if|in|else|while)\b|"(?:[^"\\]|\\.)*"|\b0x[0-9a-fA-F]+\b|\b\d+\b|//[^\n]*"#;

#[test]
fn dispatch_polls_inside_failed_searches_and_long_arms() {
    let regex = Regex::new(LEXER).unwrap();
    let n = 3 * INTERVAL as usize;
    for text in [
        " ".repeat(n),
        format!("//{}", "x".repeat(n)),
        format!("0x{}g", "f".repeat(n)),
        format!("\"{}\"", "\\\"".repeat(n)),
        format!("\"{}", "a".repeat(n)),
        "if ".repeat(n),
    ] {
        let mut steps_left = INTERVAL;
        let mut calls = 0;
        let mut check = |_| {
            calls += 1;
            false
        };
        let mut ranges = regex.find_ranges_from_latin1_preemptible(
            text.as_bytes(),
            0,
            StepCheck {
                steps_left: &mut steps_left,
                check: &mut check,
            },
        );
        let completed = ranges.by_ref().count();
        if text.starts_with("if ") {
            assert!((1..n).contains(&completed));
        } else {
            assert_eq!(completed, 0);
        }
        assert!(ranges.next().is_none());
        drop(ranges);
        assert_eq!(calls, 1, "{:.10}", text);
    }
}

#[test]
fn dispatch_resumes_inside_a_run_and_preserves_priority() {
    let regex = Regex::new(LEXER).unwrap();
    let text = format!(
        "if {} for 0xf 42 \"a\\\"b\" function in foo //hi\n",
        "1".repeat(11000)
    );
    let bytes = text.as_bytes();
    let mut wide: Vec<_> = text.encode_utf16().collect();
    wide[2] = 0xd800;
    for start in [0, 2, 3, 75, bytes.len(), bytes.len() + 1] {
        let mut steps_left = 2;
        let mut check = |_| true;
        let narrow = regex.find_ranges_from_latin1_preemptible(
            bytes,
            start,
            StepCheck {
                steps_left: &mut steps_left,
                check: &mut check,
            },
        );
        assert!(narrow.eq(regex.find_from_latin1(bytes, start).map(|m| m.range)));
        let ranges = regex.find_ranges_from_ucs2_preemptible(
            &wide,
            start,
            StepCheck {
                steps_left: &mut steps_left,
                check: &mut check,
            },
        );
        assert!(ranges.eq(regex.find_from_ucs2(&wide, start).map(|m| m.range)));
    }
}
