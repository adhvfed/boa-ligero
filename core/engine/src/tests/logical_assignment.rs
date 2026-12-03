//! A logical assignment (`&&=`, `||=`, `??=`) whose value an enclosing
//! assignment uses, as in `var a = q ??= new Q()`. When the target is found by
//! name at run time (global code, a function with a direct `eval`, a `with`
//! block), both assignments capture a reference to their target. A logical
//! assignment that short-circuits assigns nothing, and the enclosing assignment
//! must still assign its own target.
//!
//! `logical_assignment/cases.js` runs each operator, with a value that
//! short-circuits and one that does not, for each kind of target.
//! `logical_assignment/expected.txt` holds the results.

use crate::{Context, Source};

const CASES: &str = include_str!("logical_assignment/cases.js");
const EXPECTED: &str = include_str!("logical_assignment/expected.txt");

#[test]
fn a_logical_assignment_gives_its_value_to_an_enclosing_assignment() {
    let context = &mut Context::default();
    let result = context
        .eval(Source::from_bytes(CASES))
        .expect("the cases run without an error");
    let result = result
        .as_string()
        .expect("the cases end with a string")
        .to_std_string_escaped();
    assert_eq!(result.trim_end(), EXPECTED.trim_end());
}
