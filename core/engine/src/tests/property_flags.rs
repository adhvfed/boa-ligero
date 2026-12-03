//! The flags of a property (writable, enumerable and configurable) must survive
//! changes to the other properties of the object.
//!
//! `property_flags/cases.js` has many small cases, with the results that Node
//! gives in `property_flags/expected.txt`. `property_flags/random.js` runs
//! random changes, and compares the object with a list of what each property
//! has to be. `property_flags/integrity.js` freezes, seals and prevents
//! extensions of many kinds of objects, with Node's results in
//! `property_flags/integrity_expected.txt`.

use crate::{Context, Source, js_string};

const CASES: &str = include_str!("property_flags/cases.js");
const EXPECTED: &str = include_str!("property_flags/expected.txt");
const RANDOM: &str = include_str!("property_flags/random.js");
const INTEGRITY: &str = include_str!("property_flags/integrity.js");
const INTEGRITY_EXPECTED: &str = include_str!("property_flags/integrity_expected.txt");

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

#[test]
fn freeze_seal_and_prevent_extensions_match_node() {
    for (mode, mut context) in contexts() {
        let result = run(&mut context, INTEGRITY);
        for (line, expected) in result.lines().zip(INTEGRITY_EXPECTED.lines()) {
            assert_eq!(line, expected, "in {mode}");
        }
        assert_eq!(result.lines().count(), INTEGRITY_EXPECTED.lines().count());
    }
}

#[test]
fn objects_frozen_from_one_shape_share_one_frozen_shape() {
    let context = &mut Context::default();
    context
        .eval(Source::from_bytes(
            "var make = () => ({ x: 1, y: 2, [Symbol.iterator]: 3 });
             var plain = make(), a = Object.freeze(make()), b = Object.freeze(make());
             var c = Object.seal(make()), d = Object.seal(make());",
        ))
        .expect("the program evaluates");
    let mut shape = |name: &str| {
        let object = context
            .global_object()
            .get(js_string!(name), context)
            .expect("the global exists");
        let object = object.as_object().expect("an object");
        let object = object.borrow();
        object.shape().clone()
    };
    let (plain, a, b, c, d) = (
        shape("plain"),
        shape("a"),
        shape("b"),
        shape("c"),
        shape("d"),
    );
    assert_eq!(a.to_addr_usize(), b.to_addr_usize());
    assert_eq!(c.to_addr_usize(), d.to_addr_usize());
    assert_ne!(a.to_addr_usize(), c.to_addr_usize());
    // One transition from the shape of the plain object.
    for shape in [&a, &c] {
        let previous = shape
            .as_shared()
            .and_then(|shape| shape.previous())
            .expect("a shared shape with a previous one");
        assert_eq!(previous.to_addr_usize(), plain.to_addr_usize());
    }
}
