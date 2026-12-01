//! The flags of a property (writable, enumerable and configurable) must survive
//! changes to the other properties of the object.
//!
//! `property_flags/cases.js` has many small cases, with the results that Node
//! gives in `property_flags/expected.txt`. `property_flags/random.js` runs
//! random changes, and compares the object with a list of what each property
//! has to be.

use crate::{Context, Source, js_string};

const CASES: &str = include_str!("property_flags/cases.js");
const EXPECTED: &str = include_str!("property_flags/expected.txt");
const RANDOM: &str = include_str!("property_flags/random.js");

fn run(context: &mut Context, program: &str) -> String {
    context
        .eval(Source::from_bytes(program))
        .expect("the program evaluates");
    context
        .global_object()
        .get(js_string!("RESULT"), context)
        .expect("the program reports a result")
        .to_string(context)
        .expect("the result is text")
        .to_std_string_escaped()
}

/// A context for each mode: the interpreter, and the JIT if it is available.
fn contexts() -> Vec<(&'static str, Context)> {
    let mut interpreter = Context::default();
    #[cfg(feature = "jit")]
    interpreter.disable_jit();
    #[cfg_attr(not(feature = "jit"), allow(unused_mut))]
    let mut contexts = vec![("the interpreter", interpreter)];
    #[cfg(feature = "jit")]
    contexts.push((
        "the JIT",
        Context::builder().jit(true).build().expect("JIT context"),
    ));
    contexts
}

#[test]
fn flags_survive_changes_to_other_properties() {
    for (mode, mut context) in contexts() {
        let result = run(&mut context, CASES);
        for (line, expected) in result.lines().zip(EXPECTED.lines()) {
            assert_eq!(line, expected, "in {mode}");
        }
        assert_eq!(result.lines().count(), EXPECTED.lines().count());
    }
}

#[test]
fn random_changes_match_the_expected_properties() {
    for (mode, mut context) in contexts() {
        let program = format!("var ROUNDS = 400;\n{RANDOM}");
        assert_eq!(run(&mut context, &program), "no problems", "in {mode}");
    }
}
